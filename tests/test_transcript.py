"""
Transcripts, see datacut/scene/transcript.py: finding what is said and when, waiting for it, and
subtitles. All but the last test work on transcripts written out by hand; the last runs
faster-whisper itself, where it is installed, on a narration in the repository.
"""
from __future__ import annotations

import os
import time

import pytest

from datacut.scene.sound import Sound
from datacut.scene.sound_clip import SoundClip
from datacut.scene.transcript import Transcript, Word, cues_to_srt


def make(*spec) -> Transcript:
    """A transcript from (text, start, end) triples"""
    return Transcript([Word(t, s, e) for t, s, e in spec], "es", spec[-1][2] if spec else 0)


SAID = make(
    (" En", 0.0, 0.36), (" este", 0.36, 0.6), (" vídeo", 0.6, 0.9), (" ya", 0.9, 1.12),
    (" nos", 1.12, 1.24), (" meteremos", 1.24, 1.76), (" un", 1.76, 2.0), (" poco", 2.0, 2.26),
    (" a", 2.26, 2.42), (" la", 2.42, 2.48), (" matemática", 2.48, 3.08), (" más", 3.08, 3.32),
    (" densa.", 3.32, 3.8), (" Vamos", 4.08, 4.32), (" a", 4.32, 4.52), (" ver", 4.52, 4.68),
    (" la", 4.68, 4.8), (" matemática.", 4.8, 5.4),
)


def test_finds_words_regardless_of_case_accents_and_punctuation():
    assert SAID.at("matematica mas densa") == 2.48
    assert SAID.at("MATEMÁTICA, más densa!") == 2.48
    assert SAID.at("matemática más densa", end=True) == 3.8
    assert SAID.at("video") == 0.6


def test_occurrences_and_after():
    assert SAID.at("la matemática") == 2.42
    assert SAID.at("la matemática", occurrence=2) == 4.68
    assert SAID.at("matemática", after=3.0) == 4.8


def test_only_whole_words():
    # "a" is said, but not as the end of "poca" or the start of "ver"
    assert SAID.at("a") == 2.26
    with pytest.raises(KeyError):
        SAID.at("eteremos")


def test_a_word_heard_split_is_still_found():
    split = make((" mate", 0.0, 0.3), (" máticas", 0.3, 0.8), (" puras", 0.8, 1.2))
    assert split.at("matemáticas puras") == 0.0
    joined = make((" sobre", 0.0, 0.3), (" todo", 0.3, 0.5))
    assert joined.at("sobretodo") == 0.0


def test_not_found_says_what_was_said():
    with pytest.raises(KeyError) as info:
        SAID.at("probabilidad")
    assert "probabilidad" in str(info.value) and "matemática más densa" in str(info.value)
    with pytest.raises(KeyError):
        SAID.at("densa", occurrence=2)


def test_until_and_shifted():
    cut = SAID.until(3.0)
    assert cut.words[-1].text == " matemática" and cut.words[-1].end == 3.0
    later = SAID.shifted(10)
    assert later.at("vamos a ver") == pytest.approx(14.08)


def test_cues():
    # Broken where a line would pass 42 characters, and after the sentence
    assert SAID.cues(max_chars=42) == [
        (0.0, 2.42, "En este vídeo ya nos meteremos un poco a"),
        (2.42, 3.8, "la matemática más densa."),
        (4.08, 5.4, "Vamos a ver la matemática."),
    ]
    # At a pause longer than max_gap, here the 0.28s before "Vamos"
    wide = SAID.cues(max_chars=200, max_duration=60, max_gap=0.2)
    assert [c[2].split()[0] for c in wide] == ["En", "Vamos"]
    # And at max_duration
    for start, end, text in SAID.cues(max_chars=200, max_duration=1.0):
        assert end - start <= 1.0
    assert " ".join(c[2] for c in SAID.cues()) == SAID.text


def test_srt():
    srt = cues_to_srt([(0.0, 1.5, "Hola"), (61.25, 3723.004, "mundo")])
    assert srt == (
        "1\n00:00:00,000 --> 00:00:01,500\nHola\n\n"
        "2\n00:01:01,250 --> 01:02:03,004\nmundo\n"
    )


def test_json_round_trip():
    again = Transcript.from_json(SAID.to_json())
    assert again.words == SAID.words and again.language == "es"


# On a scene's clock

def test_clip_at_is_on_the_scene_clock(monkeypatch):
    monkeypatch.setattr("datacut.scene.transcript.transcribe", lambda source, **o: SAID)
    clip = SoundClip(source="overview1.wav", scene_start=12.0, transcription={"language": "es"})
    assert clip.at("matemática más densa") == pytest.approx(14.48)
    assert clip.at("densa", end=True) == pytest.approx(15.8)


def test_a_quiet_clip_knows_how_long_it_is(tmp_path, monkeypatch):
    # One handed back while nothing is written, as when skipping or previewing
    path = tmp_path / "n.wav"
    Sound.tone(440, 1.25).save(str(path))
    monkeypatch.setattr("datacut.utils.sounds.get_full_sound_file_path", lambda f: f)
    clip = SoundClip(source=str(path), scene_start=3.0)
    assert clip.is_null
    assert clip.duration == pytest.approx(1.25)
    assert clip.scene_end == pytest.approx(4.25)
    assert SoundClip(source=Sound.silence(2.0), scene_start=1.0).scene_end == pytest.approx(3.0)
    assert SoundClip(source=Sound.silence(0.5), loop=3).duration == pytest.approx(1.5)
    assert SoundClip().duration == 0.0


def test_options_reach_transcribe(monkeypatch):
    seen = []
    monkeypatch.setattr(
        "datacut.scene.transcript.transcribe",
        lambda source, **o: seen.append((source, o)) or SAID,
    )
    clip = SoundClip(source="x.wav", transcription={"language": "es", "model": "small"})
    clip.at("vídeo", model="medium")
    assert seen == [("x.wav", {"language": "es", "model": "medium"})]
    # Kept
    clip.at("vídeo", model="medium")
    assert len(seen) == 1


def test_wait_until():
    from datacut.scene.scene import Scene

    class Clock:
        time = 2.0
        waited = []

        class camera:
            fps = 30

        def get_time(self):
            return self.time

        def wait(self, duration, note=None):
            self.waited.append(duration)
            self.time += duration

    clock = Clock()
    Scene.wait_until(clock, 3.5)
    assert clock.waited == [1.5] and clock.time == 3.5
    Scene.wait_until(clock, 3.0)
    assert clock.waited == [1.5]


def test_subtitles_from_voices(tmp_path, monkeypatch):
    pytest.importorskip("pydub")
    from datacut.scene.scene_file_writer import SceneFileWriter
    monkeypatch.setattr("datacut.scene.transcript.transcribe", lambda source, **o: SAID)

    class Clock:
        def get_time(self):
            return 0.0

    fw = object.__new__(SceneFileWriter)
    fw.scene = Clock()
    fw.audio_time_offset = 0.0
    fw.audio_events = []
    fw.sound_clips = []
    fw.subtitle_options = {}
    fw.output_time = 20.0
    fw.init_audio()
    narration = Sound.silence(6.0)
    fw.add_sound(narration, 1.0, scene_start=1.0, voice=True)
    fw.add_sound(Sound.silence(6.0), 0.0, scene_start=0.0)
    cues = fw.get_subtitle_cues()
    assert cues[0][0] == pytest.approx(1.0)
    assert " ".join(c[2] for c in cues) == SAID.text
    fw.output_time = 4.0
    assert all(start < 4.0 and end <= 4.0 for start, end, _ in fw.get_subtitle_cues())


# Whisper itself

NARRATION = os.path.join(os.path.dirname(__file__), "..", "overview1.wav")


@pytest.mark.skipif(not os.path.exists(NARRATION), reason="needs overview1.wav")
def test_whisper_on_a_real_narration(tmp_path, monkeypatch):
    pytest.importorskip("faster_whisper")
    from datacut.scene import transcript as module
    monkeypatch.setattr(module, "_cache_path", lambda key: str(tmp_path / f"{key}.json"))
    t0 = time.perf_counter()
    first = module.transcribe(NARRATION, language="es", model="small")
    worked_out = time.perf_counter() - t0
    assert first.at("matemática más densa") == pytest.approx(2.48, abs=0.3)
    # Kept: the same, at once
    t0 = time.perf_counter()
    again = module.transcribe(NARRATION, language="es", model="small")
    assert time.perf_counter() - t0 < worked_out / 5
    assert again.words == first.words
    # The same audio as a Sound which was never a file is found by its samples instead
    sound = Sound.from_file(NARRATION)
    assert module.transcribe(sound, language="es", model="small").at("matemática") == pytest.approx(2.48, abs=0.3)


def test_default_model():
    from datacut.scene.transcript import DEFAULT_MODEL, transcribe
    import inspect
    assert DEFAULT_MODEL == "large-v3-turbo"
    assert inspect.signature(transcribe).parameters["model"].default == "large-v3-turbo"


def test_browser_asks_the_editor_to_transcribe(tmp_path, monkeypatch):
    """In the browser a sound without a transcript raises TranscriptionNeeded, which names it"""
    import json as _json
    import sys as _sys
    from datacut.scene import transcript as tr
    import wave
    path = tmp_path / "voice.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(bytes(16000))
    monkeypatch.setattr(_sys, "platform", "emscripten")
    try:
        tr.transcribe(str(path), language="es", model="small")
    except tr.TranscriptionNeeded as error:
        line = str(error).splitlines()[-1]
        assert line.startswith(tr.TranscriptionNeeded.MARKER)
        info = _json.loads(line[len(tr.TranscriptionNeeded.MARKER):])
        assert info["path"].endswith("voice.wav")
        assert info["language"] == "es" and info["model"] == "small"
        assert isinstance(error, RuntimeError)
    else:
        raise AssertionError("TranscriptionNeeded was not raised")
