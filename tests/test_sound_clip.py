"""
Sounds as Scene.add_sound mixes them, see manimlib/scene/sound_clip.py: fades, changes of
volume, stopping early and ducking under narration, heard in the audio the file writer mixes.

Every sound here is a pure tone at a known level, so how loud the mix is at any moment says
exactly what was done to it.
"""
from __future__ import annotations

import numpy as np
import pytest

pydub = pytest.importorskip("pydub")
from pydub.generators import Sine

from manimlib.scene.scene_file_writer import SceneFileWriter
from manimlib.scene.sound_clip import SoundClip, gain_at


RATE = 44100


class Clock:
    """Stands in for a scene: all a file writer asks of one here is the time"""
    def __init__(self):
        self.time = 0.0

    def get_time(self):
        return self.time


@pytest.fixture
def writer(tmp_path, monkeypatch):
    clock = Clock()
    fw = object.__new__(SceneFileWriter)
    fw.scene = clock
    fw.audio_time_offset = 0.0
    fw.audio_events = []
    fw.sound_clips = []
    fw.init_audio()
    files = {}

    def tone(name, seconds, db=-12.0):
        path = tmp_path / f"{name}.wav"
        Sine(440, sample_rate=RATE).to_audio_segment(duration=int(seconds * 1000), volume=db) \
            .set_channels(1).export(path, format="wav")
        files[name] = str(path)
        return str(path)

    monkeypatch.setattr(
        "manimlib.scene.scene_file_writer.get_full_sound_file_path", lambda f: files.get(f, f)
    )
    fw.tone = tone
    return fw


def add(fw, name, at=0.0, **kwargs):
    return fw.add_sound(name, at, scene_start=at, **kwargs)


def level(fw, t, window=0.05):
    """How loud the mix is around t seconds, in decibels against full scale"""
    seg = fw.audio_segment
    samples = np.array(seg.get_array_of_samples(), dtype=float)
    samples = samples.reshape(-1, seg.channels)[:, 0]
    i = int(t * seg.frame_rate)
    w = int(window * seg.frame_rate)
    chunk = samples[max(i - w // 2, 0):i + w // 2]
    rms = np.sqrt(np.mean(chunk ** 2)) if len(chunk) else 0.0
    full = 2 ** (8 * seg.sample_width - 1)
    return 20 * np.log10(max(rms, 1e-9) / full)


def test_plain_sound_is_mixed_as_before(writer):
    writer.tone("a", 2.0)
    clip = add(writer, "a")
    # The very segment loaded, nothing done to it
    assert clip.event[1] is clip.raw
    mix = writer.audio_segment
    writer.apply_sound_clip_changes()
    assert writer.audio_segment is mix


def test_fades(writer):
    writer.tone("a", 3.0)
    add(writer, "a", fade_in=1.0, fade_out=1.0)
    steady = level(writer, 1.5)
    assert level(writer, 0.02) < steady - 20
    # Halfway through an even fade in amplitude is 6 decibels down
    assert level(writer, 0.5) == pytest.approx(steady - 6.02, abs=0.5)
    assert level(writer, 2.5) == pytest.approx(steady - 6.02, abs=0.5)
    assert level(writer, 2.98) < steady - 20


def test_set_gain_steps_and_ramps(writer):
    writer.tone("a", 4.0)
    clip = add(writer, "a")
    steady = level(writer, 0.5)
    writer.scene.time = 1.0
    clip.set_gain(-6)
    writer.scene.time = 2.0
    clip.set_gain(-18, duration=1.0)
    writer.apply_sound_clip_changes()
    assert level(writer, 0.5) == pytest.approx(steady, abs=0.2)
    assert level(writer, 1.5) == pytest.approx(steady - 6, abs=0.3)
    assert level(writer, 2.5) == pytest.approx(steady - 12, abs=0.5)
    assert level(writer, 3.5) == pytest.approx(steady - 18, abs=0.3)


def test_later_set_gain_drops_what_came_after(writer):
    writer.tone("a", 4.0)
    clip = add(writer, "a")
    writer.scene.time = 1.0
    clip.set_gain(-20, duration=2.0)
    writer.scene.time = 2.0
    # Halfway through that ramp, at -10, back up at once
    clip.set_gain(0)
    assert gain_at(clip.gain_keys, 1.99) == pytest.approx(-9.9, abs=1e-9)
    assert gain_at(clip.gain_keys, 2.0) == 0.0
    assert gain_at(clip.gain_keys, 2.5) == 0.0


def test_stop_cuts_it_short(writer):
    writer.tone("a", 4.0)
    other = writer.tone("b", 4.0)
    clip = add(writer, "a")
    writer.scene.time = 1.0
    clip.stop(fade_out=0.5)
    writer.apply_sound_clip_changes()
    assert clip.duration == pytest.approx(1.5)
    assert len(writer.audio_events[0][1]) == 1500
    assert level(writer, 2.5) < -100
    # A sound added after is untouched
    add(writer, "b", at=1.0)
    assert writer.audio_events[1][1] is writer.sound_clips[1].raw


def test_ducking_under_voice(writer):
    writer.tone("music", 6.0)
    writer.tone("voice", 1.0)
    music = add(writer, "music", duck=True)
    alone = level(writer, 1.0)
    add(writer, "voice", at=2.0, voice=True)
    writer.apply_sound_clip_changes()
    # The voice is a tone at the same pitch, so read the music where the voice is not,
    # and its own level from the gain ducking gave it
    assert level(writer, 1.0) == pytest.approx(alone, abs=0.2)
    assert level(writer, 5.0) == pytest.approx(alone, abs=0.2)
    clip_keys = music._applied_state[3]
    assert gain_at(clip_keys, 2.5) == pytest.approx(-12.0)
    assert gain_at(clip_keys, 1.8) == 0.0
    assert gain_at(clip_keys, 3.25) == pytest.approx(-6.0)


def test_ducking_runs_close_voices_together(writer):
    writer.tone("music", 6.0)
    writer.tone("voice", 1.0)
    music = add(writer, "music", duck=-9)
    add(writer, "voice", at=1.0, voice=True)
    add(writer, "voice", at=2.3, voice=True)
    writer.apply_sound_clip_changes()
    keys = music._applied_state[3]
    # 0.3 seconds apart, less than attack and release together: held down between them
    assert gain_at(keys, 2.15) == pytest.approx(-9.0)


def test_changes_applied_once(writer):
    writer.tone("a", 2.0)
    clip = add(writer, "a")
    writer.scene.time = 0.5
    clip.set_gain(-6)
    writer.apply_sound_clip_changes()
    mix = writer.audio_segment
    writer.apply_sound_clip_changes()
    assert writer.audio_segment is mix


def test_null_clip_takes_calls():
    clip = SoundClip()
    assert clip.set_gain(-6, 1).stop(1).fade_to(0) is clip
    assert clip.duration == 0.0


def test_loop_a_number_of_times(writer):
    writer.tone("ding", 0.5)
    clip = add(writer, "ding", loop=3)
    # Known when added, so mixed in then
    assert len(clip.event[1]) == 1500
    assert clip.duration == pytest.approx(1.5)
    steady = level(writer, 0.25)
    assert level(writer, 1.25) == pytest.approx(steady, abs=0.2)
    assert level(writer, 1.75) < -100


def test_loop_until_the_scene_ends(writer):
    writer.tone("bed", 1.0)
    clip = add(writer, "bed", loop=True, fade_out=1.0)
    # Until the scene is over, once through with no fade, since its end is not known
    assert len(clip.event[1]) == 1000
    steady = level(writer, 0.5)
    writer.scene.time = 5.0
    writer.apply_sound_clip_changes()
    assert clip.duration == pytest.approx(5.0)
    assert len(writer.audio_events[0][1]) == 5000
    assert level(writer, 3.5) == pytest.approx(steady, abs=0.2)
    # Its fade out over the scene's last second
    assert level(writer, 4.5) == pytest.approx(steady - 6.02, abs=0.5)


def test_loop_until_stopped(writer):
    writer.tone("bed", 1.0)
    clip = add(writer, "bed", loop=True)
    writer.scene.time = 3.0
    clip.stop(fade_out=0.5)
    writer.scene.time = 8.0
    writer.apply_sound_clip_changes()
    assert clip.duration == pytest.approx(3.5)
    assert len(writer.audio_events[0][1]) == 3500
    assert level(writer, 2.5) > -30
    assert level(writer, 4.0) < -100


def test_sounds_need_no_file(writer):
    from manimlib.scene.sound import Sound
    tone = Sound.tone(440, 1.0, volume=-12)
    clip = add(writer, tone, fade_out=0.5)
    assert clip.duration == pytest.approx(1.0)
    assert level(writer, 0.25) == pytest.approx(-15.01, abs=0.2)
    clip = add(writer, tone.to_segment(), at=2.0)
    assert writer.audio_segment.duration_seconds == pytest.approx(3.0)


def test_master_audio(writer):
    from manimlib.scene.sound import Sound
    add(writer, Sound.noise(3.0, "pink", volume=-30))
    writer.master_audio = lambda mix: mix.normalize_loudness(-14).limit(-1)
    rate, width = writer.audio_segment.frame_rate, writer.audio_segment.sample_width
    length = len(writer.audio_segment)
    writer.apply_master_audio()
    out = Sound.from_segment(writer.audio_segment)
    assert out.loudness() == pytest.approx(-14, abs=0.1)
    assert out.peak() <= -1 + 1e-3
    seg = writer.audio_segment
    assert (seg.frame_rate, seg.sample_width, len(seg)) == (rate, width, length)
