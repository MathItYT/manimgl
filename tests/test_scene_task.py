"""
Background animations and scheduled calls, see manimlib/scene/scene_task.py, waiting for a word,
and putting a stretch of a sound through an effect, see SoundClip.process. Scenes here draw
nothing to a window nor write a movie: only their clocks and mobjects are looked at.
"""
from __future__ import annotations

import numpy as np
import pytest

from manimlib.animation.creation import ShowCreation
from manimlib.animation.fading import FadeOut
from manimlib.animation.transform import ApplyMethod
from manimlib.constants import RIGHT
from manimlib.mobject.geometry import Circle, Dot, Square
from manimlib.scene.scene import Scene
from manimlib.scene.sound import Sound
from manimlib.scene.sound_clip import SoundClip, process_stretch
from manimlib.scene.transcript import Transcript, Word

FPS = 10


def make_scene(skip: bool = False) -> Scene:
    scene = Scene(
        window=None,
        camera_config={"resolution": (160, 90), "fps": FPS},
        file_writer_config={"write_to_movie": False, "quiet": True},
        show_animation_progress=False,
        skip_animations=skip,
    )
    return scene


@pytest.fixture(params=[False, True], ids=["frames", "skipping"])
def scene(request):
    return make_scene(request.param)


def test_background_animation_runs_while_the_scene_goes_on(scene):
    dot = Dot()
    task = scene.play_background(ApplyMethod(dot.shift, 4 * RIGHT, run_time=2, rate_func=lambda t: t))
    assert dot in scene.mobjects
    scene.play(ShowCreation(Square()), run_time=1)
    # Halfway, while the square was drawn in the foreground
    assert dot.get_x() == pytest.approx(2.0, abs=1e-6)
    assert not task.done
    scene.wait(1.5)
    assert dot.get_x() == pytest.approx(4.0, abs=1e-6)
    assert task.done and scene.tasks == []


def test_task_wait_waits_for_its_end(scene):
    dot = Dot()
    task = scene.play_background(ApplyMethod(dot.shift, RIGHT, run_time=1.3))
    task.wait()
    assert scene.get_time() == pytest.approx(1.3, abs=1.0 / FPS)
    assert task.done


def test_each_animation_is_cleaned_up_at_its_own_end(scene):
    a, b = Circle(), Square()
    scene.add(a, b)
    scene.play_background(FadeOut(a, run_time=0.5), FadeOut(b, run_time=2))
    scene.wait(1)
    assert a not in scene.mobjects and b in scene.mobjects
    scene.wait(1.5)
    assert b not in scene.mobjects


def test_starting_later(scene):
    dot = Dot()
    task = scene.play_background(ApplyMethod(dot.shift, RIGHT, run_time=1), at=2.0)
    assert dot not in scene.mobjects
    scene.wait(1.0)
    assert dot.get_x() == 0
    scene.wait(1.5)
    assert task.begun and dot.get_x() == pytest.approx(0.5, abs=1e-6)


def test_cancel_and_finish(scene):
    a, b = Dot(), Dot()
    cancelled = scene.play_background(ApplyMethod(a.shift, RIGHT, run_time=2, rate_func=lambda t: t))
    finished = scene.play_background(ApplyMethod(b.shift, RIGHT, run_time=2))
    scene.wait(1)
    cancelled.cancel()
    finished.finish()
    scene.wait(2)
    assert a.get_x() == pytest.approx(0.5, abs=1e-6)
    assert b.get_x() == pytest.approx(1.0, abs=1e-6)


def test_calls_are_made_at_their_very_moment(scene):
    seen = []
    scene.schedule(0.73, lambda: seen.append(scene.get_time()))
    scene.schedule(0.25, lambda: seen.append(scene.get_time()))
    scene.play(ShowCreation(Square()), run_time=1)
    # In order, each reading its own time rather than the frame's
    assert seen == [pytest.approx(0.25), pytest.approx(0.73)]
    assert scene.get_time() == pytest.approx(1.0)
    # Already past: made at once
    scene.schedule(0.1, lambda: seen.append("now"))
    assert seen[-1] == "now"


def test_a_call_can_start_a_background_animation_but_not_play():
    scene = make_scene()
    dot = Dot()
    scene.schedule(0.5, lambda: scene.play_background(ApplyMethod(dot.shift, RIGHT, run_time=1, rate_func=lambda t: t)))
    scene.wait(1.0)
    # Begun at 0.5, half done at 1.0
    assert dot.get_x() == pytest.approx(0.5, abs=1e-6)
    scene.schedule(1.5, lambda: scene.play(ShowCreation(Square())))
    with pytest.raises(RuntimeError, match="play_background"):
        scene.wait(1.0)


def test_cancelled_call_is_not_made(scene):
    seen = []
    task = scene.schedule(0.5, lambda: seen.append(1))
    task.cancel()
    scene.wait(1)
    assert seen == []


def test_wait_until_takes_a_condition_too(scene):
    scene.wait_until(lambda: scene.get_time() >= 0.45, max_time=5)
    assert scene.get_time() == pytest.approx(0.5)


# Words

SAID = Transcript(
    [Word(t, s, e) for t, s, e in [
        (" es", 0.0, 0.3), (" la", 0.3, 0.5), (" clave.", 0.5, 1.0),
        (" Sí,", 1.5, 1.8), (" la", 1.8, 2.0), (" clave.", 2.0, 2.6),
    ]],
    "es", 2.6,
)


@pytest.fixture
def narrated(monkeypatch):
    monkeypatch.setattr("manimlib.scene.transcript.transcribe", lambda source, **o: SAID)
    scene = make_scene()
    clip = SoundClip(source="voice.wav", scene_start=1.0)
    scene._note_voice(clip, True)
    return scene, clip


def test_wait_for_word_waits_for_the_next_time_it_is_said(narrated):
    scene, clip = narrated
    assert scene.wait_for_word("clave") == pytest.approx(1.5)
    assert scene.get_time() == pytest.approx(1.5, abs=1.0 / FPS)
    scene.wait(0.2)
    assert scene.wait_for_word("clave") == pytest.approx(3.0)
    assert scene.time_of_word("la clave", end=True, occurrence=1) == pytest.approx(2.0)
    with pytest.raises(KeyError):
        scene.wait_for_word("clave")


def test_wait_for_word_needs_narration():
    with pytest.raises(ValueError, match="voice=True"):
        make_scene().wait_for_word("hola")


def test_clip_at_after(narrated):
    _, clip = narrated
    assert clip.at("clave", after=2.0) == pytest.approx(3.0)


# A stretch of a sound through an effect

def test_untouched_outside_the_stretch_and_crossfaded():
    rate = 8000
    sound = Sound.tone(220, 2.0, sample_rate=rate)
    out = process_stretch(sound, 0.5, 1.0, lambda s: s.gain(-120), crossfade=0.01)
    a, b = sound.samples[:, 0], out.samples[:, 0]
    assert len(out) == len(sound)
    np.testing.assert_allclose(b[:int(0.48 * rate)], a[:int(0.48 * rate)], atol=1e-6)
    np.testing.assert_allclose(b[int(1.02 * rate):], a[int(1.02 * rate):], atol=1e-6)
    assert np.abs(b[int(0.5 * rate):int(1.0 * rate)]).max() < 1e-4
    # Left alone, it adds back up to the sound as it was
    same = process_stretch(sound, 0.5, 1.0, lambda s: s)
    np.testing.assert_allclose(same.samples, sound.samples, atol=1e-6)


def test_a_tail_is_heard_over_what_follows():
    rate = 8000
    sound = Sound.tone(220, 1.0, sample_rate=rate)
    out = process_stretch(sound, 0.8, 1.0, lambda s: s.reverb(room=0.9, wet=0.5))
    assert out.duration > 2.0


def test_process_words_is_mixed_in(tmp_path, monkeypatch):
    pytest.importorskip("pydub")
    from manimlib.scene.scene_file_writer import SceneFileWriter
    monkeypatch.setattr("manimlib.scene.transcript.transcribe", lambda source, **o: SAID)

    class Clock:
        def get_time(self):
            return 4.0

    fw = object.__new__(SceneFileWriter)
    fw.scene = Clock()
    fw.audio_time_offset = 0.0
    fw.audio_events = []
    fw.sound_clips = []
    fw.init_audio()
    voice = fw.add_sound(Sound.tone(220, 3.0, sample_rate=44100).gain(-12), 1.0, scene_start=1.0, voice=True)
    before = np.array(fw.audio_segment.get_array_of_samples(), dtype=float)
    voice.process_words("clave", lambda s: s.gain(-120), occurrence=2, pad=0.0)
    fw.apply_sound_clip_changes()
    after = np.array(fw.audio_segment.get_array_of_samples(), dtype=float)
    rate = fw.audio_segment.frame_rate
    # "clave" the second time is 2.0 to 2.6 into the clip, which starts at 1.0
    quiet = after[int(3.05 * rate):int(3.55 * rate)]
    assert np.abs(quiet).max() < 50
    np.testing.assert_array_equal(after[:int(2.9 * rate)], before[:int(2.9 * rate)])
    # Nothing more to mix
    events = list(fw.audio_events)
    fw.apply_sound_clip_changes()
    assert fw.audio_events == events


def test_a_quiet_clip_takes_the_calls():
    clip = SoundClip(source=Sound.silence(1.0))
    assert clip.process(lambda s: s).process_words("x", lambda s: s) is clip


# For the browser: transcripts that go with the sound, and processing heard there

def test_a_transcript_beside_the_sound_is_used_instead_of_whisper(tmp_path, monkeypatch):
    from manimlib.scene import transcript as module
    wav = tmp_path / "voice.wav"
    Sound.tone(220, 1.0).save(str(wav))
    monkeypatch.setattr(module, "_cache_path", lambda key: str(tmp_path / f"{key}.json"))
    monkeypatch.setattr(module, "_model", lambda *a: pytest.fail("whisper should not run"))
    key, _ = module._source_key(str(wav))
    SAID.save(str(tmp_path / "voice.transcript.json"), source_sha256=key)
    assert module.transcript_file_for(str(wav)) == str(tmp_path / "voice.transcript.json")
    assert module.transcribe(str(wav), language="es").words == SAID.words


def test_a_transcript_of_other_audio_is_worked_out_anew(tmp_path, monkeypatch):
    from manimlib.scene import transcript as module
    wav = tmp_path / "voice.wav"
    Sound.tone(220, 1.0).save(str(wav))
    SAID.save(str(tmp_path / "voice.transcript.json"), source_sha256="something else")
    monkeypatch.setattr(module, "_cache_path", lambda key: str(tmp_path / f"{key}.json"))

    class Ran(Exception):
        pass

    def whisper(*a):
        raise Ran
    monkeypatch.setattr(module, "_model", whisper)
    with pytest.raises(Ran):
        module.transcribe(str(wav))
    # In the browser, used all the same
    from types import SimpleNamespace
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="emscripten"))
    assert module.transcribe(str(wav)).words == SAID.words


def test_in_the_browser_without_a_transcript_it_says_how_to_make_one(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from manimlib.scene import transcript as module
    wav = tmp_path / "voice.wav"
    Sound.tone(220, 1.0).save(str(wav))
    monkeypatch.setattr(module, "_cache_path", lambda key: str(tmp_path / f"{key}.json"))
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="emscripten"))
    with pytest.raises(RuntimeError, match=r"python -m manimlib.transcribe voice.wav"):
        module.transcribe(str(wav))


def test_the_command_writes_the_transcript_beside_the_sound(tmp_path, monkeypatch, capsys):
    from manimlib.scene import transcript as module
    wav = tmp_path / "voice.wav"
    Sound.tone(220, 1.0).save(str(wav))
    monkeypatch.setattr(module, "transcribe", lambda source, **o: SAID)
    from manimlib.transcribe import main
    main([str(wav), "--language", "es"])
    written = tmp_path / "voice.transcript.json"
    assert capsys.readouterr().out.strip() == str(written)
    assert Transcript.load(str(written)).words == SAID.words


def test_a_transcript_handed_over(tmp_path, monkeypatch):
    monkeypatch.setattr("manimlib.scene.transcript.transcribe", lambda *a, **o: pytest.fail("no"))
    path = SAID.save(str(tmp_path / "narration.json"))
    assert SoundClip(source="x.wav", scene_start=2.0, transcript=path).at("clave", occurrence=2) == pytest.approx(4.0)
    assert SoundClip(source="x.wav", transcript=SAID).at("sí") == pytest.approx(1.5)


def test_processing_is_heard_in_the_browser(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    registered = {}
    fake = ModuleType("manimlib.utils.browser_audio")
    fake.browser_audio = SimpleNamespace(register_wav=lambda key, data: registered.__setitem__(key, data))
    monkeypatch.setitem(sys.modules, "manimlib.utils.browser_audio", fake)

    class Page:
        time = 1.0
        _interactive_sound_events = [(0.0, "other.wav", 0.0)]

        def get_time(self):
            return self.time

    page = Page()
    voice = Sound.tone(220, 2.0, sample_rate=8000)
    clip = SoundClip(source=voice, scene_start=1.0)
    page._interactive_sound_events.append((1.0, "manimgl-sound-1", 0.0))
    clip.browser_scene, clip.browser_event = page, page._interactive_sound_events[-1]
    clip.process(lambda s: s.gain(-120), start=1.5, end=2.0)
    time, key, _ = page._interactive_sound_events[1]
    assert time == 1.0 and key in registered and page._interactive_sound_events[0][1] == "other.wav"
    heard = Sound.from_wav_bytes(registered[key]).samples[:, 0]
    assert np.abs(heard[int(0.6 * 8000):int(0.9 * 8000)]).max() < 1e-3
    assert np.abs(heard[:int(0.4 * 8000)]).max() > 0.1
    # Once it has begun playing, it is left as it is
    page.time = 1.2
    clip.process(lambda s: s.gain(-120))
    assert len(registered) == 1


def test_browser_code_waits_on_words_and_tasks():
    from manimlib.utils.browser_code_transform import transform_browser_source
    out = transform_browser_source(
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        task = self.play_background(FadeIn(Dot()))\n"
        "        self.wait_for_word('clave')\n"
        "        self.wait_until(3.0)\n"
        "        task.wait()\n"
    )
    assert "await self.wait_for_word_async('clave')" in out
    assert "await self.wait_until_async(3.0)" in out
    assert "await task.wait_async()" in out
    assert "await self.play_background" not in out
