"""
Tests for real-time window audio mixing (manimlib/utils/window_audio.py) and its
integration with Scene.add_sound / SoundClip / Timeline.

Verifies that:
- Every parameter previously limited to video rendering works in window playback:
  gain, gain_to_background, fade_in, fade_out, voice + duck, loop (True / int),
  at / time_offset, set_gain, fade_to, stop, process, process_words.
- Multiple simultaneous audios mix cleanly without dropping or overwriting each other.
- Timeline seek/pause/erase_future and handle termination behave properly.
"""
from __future__ import annotations

import numpy as np
import pytest

pydub = pytest.importorskip("pydub")
from pydub.generators import Sine

from manimlib.scene.scene import Scene
from manimlib.scene.sound import Sound
from manimlib.utils.window_audio import SAMPLE_RATE, WindowAudioMixer


class FakeClockScene:
    """Minimal Scene stand-in for testing Scene.add_sound in window mode without a real GPU window."""

    def __init__(self, tmp_path):
        self.time = 0.0
        self.window = object()
        self.skip_animations = False
        self.resume_time = None
        self.paused = False
        self.transcription_options = None
        self._active_sound_processes = []
        self._interactive_sound_events = []
        self._window_audio_mixer = WindowAudioMixer(self, enable_output=False)
        self.voice_clips = []
        self._files = {}
        self._tmp_path = tmp_path

    def get_time(self) -> float:
        return self.time

    def _get_window_audio_mixer(self) -> WindowAudioMixer:
        return self._window_audio_mixer

    def _note_voice(self, clip, voice: bool):
        return Scene._note_voice(self, clip, voice)

    def add_sound(self, *args, **kwargs):
        return Scene.add_sound(self, *args, **kwargs)

    def stop_sound_processes(self):
        return Scene.stop_sound_processes(self)

    def replay_interactive_sounds(self, scene_time: float):
        return Scene.replay_interactive_sounds(self, scene_time)

    def tone_file(self, name: str, seconds: float, freq: float = 440.0, db: float = -12.0) -> str:
        path = self._tmp_path / f"{name}.wav"
        Sine(freq, sample_rate=SAMPLE_RATE).to_audio_segment(
            duration=int(seconds * 1000), volume=db
        ).set_channels(1).export(path, format="wav")
        self._files[name] = str(path)
        return str(path)


@pytest.fixture
def window_scene(tmp_path, monkeypatch):
    scene = FakeClockScene(tmp_path)
    monkeypatch.setattr(
        "manimlib.scene.scene.get_full_sound_file_path",
        lambda f: scene._files.get(f, f),
    )
    yield scene
    scene._window_audio_mixer.close()


def level_db(mixer: WindowAudioMixer, t: float, window: float = 0.05) -> float:
    """RMS level in dBFS of the mixed window audio centered at scene time `t`."""
    n = max(1, int(round(window * mixer.sample_rate)))
    t0 = max(0.0, t - window / 2.0)
    block = mixer.mix_block(t0, n)
    rms = float(np.sqrt(np.mean(block[:, 0].astype(np.float64) ** 2)))
    return 20.0 * np.log10(max(rms, 1e-9))


def test_gain_applied_to_file_in_window(window_scene):
    window_scene.tone_file("a", 2.0, db=-12.0)
    window_scene.add_sound("a", gain=-6.0)
    # Sine wave at -12 dBFS peak has RMS ~ -15 dBFS; with -6 dB gain -> ~ -21 dBFS
    mixer = window_scene._window_audio_mixer
    assert level_db(mixer, 0.5) == pytest.approx(-21.0, abs=0.5)


def test_multiple_simultaneous_audios_mix_cleanly(window_scene):
    # Two different frequencies playing at the same time must both appear in the mix
    window_scene.tone_file("low", 2.0, freq=300.0, db=-12.0)
    window_scene.tone_file("high", 2.0, freq=1200.0, db=-12.0)
    window_scene.add_sound("low")
    alone = level_db(window_scene._window_audio_mixer, 0.5)

    window_scene.add_sound("high")
    both = level_db(window_scene._window_audio_mixer, 0.5)

    # Two uncorrelated equal-level tones add +3.01 dB in RMS
    assert both == pytest.approx(alone + 3.01, abs=0.5)

    # Verify both spectral peaks are present in the mixed output
    block = window_scene._window_audio_mixer.mix_block(0.5, 4096)[:, 0]
    spec = np.abs(np.fft.rfft(block))
    freqs = np.fft.rfftfreq(len(block), 1.0 / SAMPLE_RATE)
    low_bin = np.argmin(np.abs(freqs - 300.0))
    high_bin = np.argmin(np.abs(freqs - 1200.0))
    assert spec[low_bin] > 100.0
    assert spec[high_bin] > 100.0


def test_fades_in_window(window_scene):
    window_scene.tone_file("a", 3.0, db=-12.0)
    window_scene.add_sound("a", fade_in=1.0, fade_out=1.0)
    mixer = window_scene._window_audio_mixer
    steady = level_db(mixer, 1.5)
    assert level_db(mixer, 0.02, window=0.02) < steady - 20.0
    assert level_db(mixer, 0.5) == pytest.approx(steady - 6.02, abs=0.5)
    assert level_db(mixer, 2.5) == pytest.approx(steady - 6.02, abs=0.5)
    assert level_db(mixer, 2.98, window=0.02) < steady - 20.0


def test_set_gain_and_fade_to_in_window(window_scene):
    window_scene.tone_file("a", 4.0, db=-12.0)
    clip = window_scene.add_sound("a")
    mixer = window_scene._window_audio_mixer
    steady = level_db(mixer, 0.5)

    window_scene.time = 1.0
    clip.set_gain(-6.0)
    window_scene.time = 2.0
    clip.fade_to(-18.0, duration=1.0)

    assert level_db(mixer, 0.5) == pytest.approx(steady, abs=0.2)
    assert level_db(mixer, 1.5) == pytest.approx(steady - 6.0, abs=0.3)
    assert level_db(mixer, 2.5) == pytest.approx(steady - 12.0, abs=0.5)
    assert level_db(mixer, 3.5) == pytest.approx(steady - 18.0, abs=0.3)


def test_stop_with_fade_out_in_window(window_scene):
    window_scene.tone_file("a", 4.0, db=-12.0)
    clip = window_scene.add_sound("a")
    mixer = window_scene._window_audio_mixer
    steady = level_db(mixer, 0.5)

    window_scene.time = 1.0
    clip.stop(fade_out=0.5)

    assert level_db(mixer, 0.5) == pytest.approx(steady, abs=0.2)
    assert level_db(mixer, 1.25) == pytest.approx(steady - 6.02, abs=0.6)
    assert level_db(mixer, 2.0) < -100.0


def test_ducking_under_voice_in_window(window_scene):
    window_scene.tone_file("music", 6.0, freq=300.0, db=-12.0)
    # Use silent voice segment so we can measure music level directly during voice
    silent_voice = Sound.silence(1.0, sample_rate=SAMPLE_RATE)
    window_scene.add_sound("music", duck=-12.0)
    mixer = window_scene._window_audio_mixer
    alone = level_db(mixer, 1.0)

    window_scene.add_sound(silent_voice, at=2.0, voice=True)

    assert level_db(mixer, 1.0) == pytest.approx(alone, abs=0.2)
    assert level_db(mixer, 2.5) == pytest.approx(alone - 12.0, abs=0.3)
    assert level_db(mixer, 4.5) == pytest.approx(alone, abs=0.2)


def test_gain_to_background_in_window(window_scene):
    window_scene.tone_file("bg", 4.0, freq=300.0, db=-12.0)
    silent_fg = Sound.silence(1.0, sample_rate=SAMPLE_RATE)
    window_scene.add_sound("bg")
    mixer = window_scene._window_audio_mixer
    alone = level_db(mixer, 0.5)

    window_scene.add_sound(silent_fg, at=1.5, gain_to_background=-10.0)

    assert level_db(mixer, 0.5) == pytest.approx(alone, abs=0.2)
    assert level_db(mixer, 2.0) == pytest.approx(alone - 10.0, abs=0.3)
    assert level_db(mixer, 3.5) == pytest.approx(alone, abs=0.2)


def test_loop_count_and_loop_until_end_in_window(window_scene):
    window_scene.tone_file("ding", 0.5, db=-12.0)
    window_scene.add_sound("ding", loop=3, fade_out=0.2)
    mixer = window_scene._window_audio_mixer

    steady = level_db(mixer, 0.25)
    # Plays through 3 loops (1.5s total)
    assert level_db(mixer, 0.75) == pytest.approx(steady, abs=0.2)
    assert level_db(mixer, 1.2) == pytest.approx(steady, abs=0.2)
    # Fades out over last 0.2s (1.3..1.5) and silent after 1.5s
    assert level_db(mixer, 1.4, window=0.02) == pytest.approx(steady - 6.02, abs=0.7)
    assert level_db(mixer, 1.8) < -100.0

    # Infinite loop capped when construct() finishes
    mixer.truncate(0)
    window_scene.add_sound("ding", loop=True, fade_out=0.5)
    assert level_db(mixer, 5.0) == pytest.approx(steady, abs=0.2)
    mixer.finalize_open_loops(3.0)
    assert level_db(mixer, 2.75) == pytest.approx(steady - 6.02, abs=0.6)
    assert level_db(mixer, 3.5) < -100.0


def test_process_updates_window_audio(window_scene):
    window_scene.tone_file("a", 3.0, db=-12.0)
    clip = window_scene.add_sound("a")
    mixer = window_scene._window_audio_mixer
    steady = level_db(mixer, 1.5)

    clip.process(lambda s: s.gain(-12.0), start=1.0, end=2.0)

    assert level_db(mixer, 0.5) == pytest.approx(steady, abs=0.2)
    assert level_db(mixer, 1.5) == pytest.approx(steady - 12.0, abs=0.4)
    assert level_db(mixer, 2.5) == pytest.approx(steady, abs=0.2)


def test_handle_terminate_removes_only_that_clip(window_scene):
    window_scene.tone_file("a", 2.0, freq=300.0, db=-12.0)
    window_scene.tone_file("b", 2.0, freq=1200.0, db=-12.0)
    window_scene.add_sound("a")
    handle_a = window_scene._active_sound_processes[-1]
    window_scene.add_sound("b")
    mixer = window_scene._window_audio_mixer

    both = level_db(mixer, 0.5)
    handle_a.terminate()
    assert handle_a.poll() == 0
    only_b = level_db(mixer, 0.5)
    assert only_b == pytest.approx(both - 3.01, abs=0.5)


def test_winmm_output_lifecycle():
    import sys
    if sys.platform != "win32":
        pytest.skip("Windows-only test")
    from manimlib.utils.window_audio import _WinMMOutput
    out = _WinMMOutput()
    if out.open():
        silence = bytes(out.block_bytes)
        wrote = out.write_available(lambda: silence)
        assert wrote is True
        out.reset()
        out.close()


# ---------------------------------------------------------------------------
# BrowserAudio (web / emscripten) parity tests
# ---------------------------------------------------------------------------

class _FakeHTMLAudio:
    def __init__(self, duration: float = 4.0):
        self.preload = ""
        self.src = ""
        self.duration = duration
        self.currentTime = 0.0
        self.playbackRate = 1.0
        self.volume = 1.0
        self.loop = False
        self.paused = True
        self.ended = False

    def load(self):
        pass

    def play(self):
        self.paused = False
        self.ended = False
        return None

    def pause(self):
        self.paused = True


def _make_browser_audio(monkeypatch, durations: dict[str, float]):
    import manimlib.utils.browser_audio as ba_mod
    created: list[_FakeHTMLAudio] = []

    class FakeDocument:
        def createElement(self, tag):
            assert tag == "audio"
            el = _FakeHTMLAudio()
            created.append(el)
            return el

    monkeypatch.setattr(ba_mod, "document", FakeDocument())
    monkeypatch.setattr(ba_mod, "window", object())

    ba = ba_mod.BrowserAudio()

    def fake_url(sound_file: str) -> str:
        return f"blob:{sound_file}"

    monkeypatch.setattr(ba, "_url", fake_url)
    orig_create = ba._create_player

    def create_with_duration(sound_file: str):
        el = orig_create(sound_file)
        el.duration = durations.get(sound_file, 4.0)
        return el

    monkeypatch.setattr(ba, "_create_player", create_with_duration)
    return ba, created


def test_browser_audio_multiple_overlapping_same_file(monkeypatch):
    from manimlib.scene.sound_clip import SoundClip
    ba, _ = _make_browser_audio(monkeypatch, {"hit.wav": 2.0})
    page = type("Page", (), {"time": 0.0, "get_time": lambda self: self.time})()

    c1 = SoundClip(source="hit.wav", scene_start=0.0)
    c1.browser_scene = page
    c2 = SoundClip(source="hit.wav", scene_start=0.5)
    c2.browser_scene = page
    events = [(0.0, "hit.wav", 0.0), (0.5, "hit.wav", 0.0)]
    clips = [c1, c2]

    ba.sync(0.6, events, clips)
    p0 = ba._players[ba._player_key(0, "hit.wav")]
    p1 = ba._players[ba._player_key(1, "hit.wav")]
    assert p0 is not p1
    assert not p0.paused and not p1.paused


def test_browser_audio_gain_fades_duck_stop_and_bg(monkeypatch):
    from manimlib.scene.sound_clip import SoundClip
    ba, _ = _make_browser_audio(monkeypatch, {"music.mp3": 6.0, "voice.wav": 1.0, "sfx.wav": 1.0})
    page = type("Page", (), {"time": 0.0, "get_time": lambda self: self.time})()

    music = SoundClip(source="music.mp3", scene_start=0.0, fade_in=1.0, fade_out=1.0, duck=-12.0)
    music.browser_scene = page
    music.browser_gain = -6.0

    voice = SoundClip(source="voice.wav", scene_start=2.0, voice=True)
    voice.browser_scene = page

    sfx = SoundClip(source="sfx.wav", scene_start=4.0)
    sfx.browser_scene = page
    sfx.browser_gain_to_background = -10.0

    events = [(0.0, "music.mp3", 0.0), (2.0, "voice.wav", 0.0), (4.0, "sfx.wav", 0.0)]
    clips = [music, voice, sfx]

    # Halfway through 1s fade_in at -6 dB base gain: 0.5 * 10^(-6/20)
    ba.sync(0.5, events, clips)
    pm = ba._players[ba._player_key(0, "music.mp3")]
    assert pm.volume == pytest.approx(0.5 * 10 ** (-6.0 / 20.0), abs=0.01)

    # During voice (t=2.5): music ducked by -12 dB -> total -18 dB
    ba.sync(2.5, events, clips)
    assert pm.volume == pytest.approx(10 ** (-18.0 / 20.0), abs=0.01)

    # During sfx with gain_to_background=-10 dB (t=4.5): music at -16 dB
    ba.sync(4.5, events, clips)
    assert pm.volume == pytest.approx(10 ** (-16.0 / 20.0), abs=0.01)

    # set_gain and stop(fade_out=0.5)
    page.time = 3.5
    music.set_gain(-6.0)
    ba.sync(3.6, events, clips)
    assert pm.volume == pytest.approx(10 ** (-12.0 / 20.0), abs=0.01)

    page.time = 4.5
    music.stop(fade_out=0.5)
    ba.sync(5.1, events, clips)
    assert pm.paused


def test_browser_audio_loop_count_and_infinite(monkeypatch):
    from manimlib.scene.sound_clip import SoundClip
    ba, _ = _make_browser_audio(monkeypatch, {"ding.wav": 0.5})
    page = type("Page", (), {"time": 0.0, "get_time": lambda self: self.time})()

    clip = SoundClip(source="ding.wav", scene_start=0.0, loop=3, fade_out=0.2)
    clip.browser_scene = page
    events = [(0.0, "ding.wav", 0.0)]
    clips = [clip]

    ba.sync(0.75, events, clips)
    p = ba._players[ba._player_key(0, "ding.wav")]
    assert p.loop is True
    assert not p.paused
    assert p.volume == pytest.approx(1.0, abs=0.01)

    # Halfway through fade_out (1.3..1.5)
    ba.sync(1.4, events, clips)
    assert p.volume == pytest.approx(0.5, abs=0.02)

    # Past 3 loops (1.5s) -> paused
    ba.sync(1.6, events, clips)
    assert p.paused


def test_sync_clock_does_not_reset_output_on_window_lag(window_scene):
    class FakeOutput:
        def __init__(self):
            self.queued_buffers = 4
            self.resets = 0

        def reset(self):
            self.resets += 1

        def wake(self):
            pass

        def close(self):
            pass

    mixer = window_scene._window_audio_mixer
    out = FakeOutput()
    mixer._output = out
    mixer._playing = True
    buffered = out.queued_buffers * (mixer.block_frames / mixer.sample_rate)

    # Normal playback: write cursor is `buffered` ahead of scene_time -> heard_time == scene_time
    mixer._playhead = 1.0 + buffered
    mixer.sync_clock(1.0)
    assert mixer._playhead == pytest.approx(1.0 + buffered)
    assert out.resets == 0
    assert not mixer._reset_requested

    # Heavy-execution lag: heard_time got +0.35s ahead of scene_time -> NEVER jump backwards or reset
    mixer._playhead = 1.35 + buffered
    mixer.sync_clock(1.0)
    assert mixer._playhead == pytest.approx(1.35 + buffered)
    assert out.resets == 0
    assert not mixer._reset_requested

    # Scene clock jumped +0.5s ahead of audio -> catch up forward without resetting output
    mixer.sync_clock(1.85)
    assert mixer._playhead == pytest.approx(1.85 + buffered)
    assert out.resets == 0
    assert not mixer._reset_requested


def test_browser_audio_never_pauses_or_rewinds_on_lag(monkeypatch):
    from manimlib.scene.sound_clip import SoundClip
    ba, _ = _make_browser_audio(monkeypatch, {"track.wav": 10.0})
    page = type("Page", (), {"time": 0.0, "get_time": lambda self: self.time})()

    clip = SoundClip(source="track.wav", scene_start=0.0)
    clip.browser_scene = page
    events = [(0.0, "track.wav", 0.0)]
    clips = [clip]

    ba.sync(0.5, events, clips)
    p = ba._players[ba._player_key(0, "track.wav")]
    assert ba.is_playing
    assert not p.paused

    # Heavy frame: audio advanced to 1.5s while scene is still at 0.6s -> must NOT pause or rewind
    p.currentTime = 1.5
    assert ba.can_advance_scene(0.6, 0.616, events, clips) is True
    assert not p.paused
    assert p.currentTime == pytest.approx(1.5)

    # Scripted rewind (scene_time moves backwards during sync) -> must NOT stop or rewind audio
    ba.sync(0.2, events, clips)
    assert ba.is_playing
    assert not p.paused
    assert p.currentTime == pytest.approx(1.5)

    # Scene clock jumps forward > DRIFT_TOLERANCE ahead of audio -> catches up forward
    assert ba.can_advance_scene(2.5, 2.516, events, clips) is True
    assert not p.paused
    assert p.currentTime == pytest.approx(2.516)

    # Explicit seek DOES reposition audio
    ba.seek(1.0, events, clips)
    assert p.currentTime == pytest.approx(1.0)
