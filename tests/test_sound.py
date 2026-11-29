"""
Sound, the audio a scene can play without a file, and what it can be put through, see
manimlib/scene/sound.py; and sound effects from your own library, see manimlib/scene/sfx.py.

Each is checked against what it should do to a signal whose every property is known: a pure
tone's level and pitch, a constant's level through a compressor, a sine's measured loudness
against the figure BS.1770 gives for it.
"""
from __future__ import annotations

import numpy as np
import pytest

from manimlib.scene.sound import Sound

RATE = 44100


def tone_level(sound: Sound, frequency: float, start: float = 0.0, end: float | None = None) -> float:
    """How loud `frequency` is in a stretch of the sound's first channel, in decibels"""
    x = sound.slice(start, end).samples[:, 0].astype(np.float64)
    t = np.arange(len(x)) / sound.sample_rate
    amp = 2 * abs(np.mean(x * np.exp(-2j * np.pi * frequency * t)))
    return 20 * np.log10(max(amp, 1e-12))


def dominant_frequency(sound: Sound) -> float:
    x = sound.samples[:, 0]
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / sound.sample_rate)[np.argmax(spectrum)])


# Made from, and back out

def test_int16_round_trips_through_pydub_exactly():
    pydub = pytest.importorskip("pydub")
    data = np.array([[0, 1, -1, 32767, -32768, 1234]], dtype=np.int16).T
    sound = Sound.from_array(data)
    assert sound.channels == 1
    back = np.frombuffer(sound.to_segment().raw_data, dtype=np.int16)
    assert list(back) == [0, 1, -1, 32767, -32768, 1234]
    # Every value, not only these
    every = np.arange(-32768, 32768, dtype=np.int16)
    out = np.frombuffer(Sound.from_array(every).to_segment().raw_data, dtype=np.int16)
    np.testing.assert_array_equal(out, every)
    out = np.frombuffer(Sound.from_wav_bytes(Sound.from_array(every).to_wav_bytes()).to_wav_bytes()[44:], dtype="<i2")
    np.testing.assert_array_equal(out, every)
    again = Sound.from_segment(sound.to_segment())
    np.testing.assert_array_equal(again.to_segment().raw_data, sound.to_segment().raw_data)


def test_wav_bytes_round_trip():
    sound = Sound.tone(440, 0.1).pan(0.3)
    back = Sound.from_wav_bytes(sound.to_wav_bytes())
    assert back.channels == 2 and back.sample_rate == RATE and len(back) == len(sound)
    np.testing.assert_allclose(back.samples, sound.samples, atol=1 / 32768)


def test_from_array_scales_by_type():
    assert Sound.from_array(np.array([16384], dtype=np.int16)).samples[0, 0] == pytest.approx(0.5)
    assert Sound.from_array(np.array([128], dtype=np.uint8)).samples[0, 0] == pytest.approx(0.0)
    assert Sound.from_array(np.array([0.25])).samples[0, 0] == pytest.approx(0.25)


def test_tone_level_and_pitch():
    for waveform in ("sine", "square", "sawtooth", "triangle"):
        s = Sound.tone(440, 0.5, waveform, volume=-12)
        assert s.peak() == pytest.approx(-12, abs=0.05)
        assert dominant_frequency(s) == pytest.approx(440, abs=3)


def test_tone_sweep_goes_from_one_frequency_to_the_other():
    s = Sound.tone((200, 1600), 1.0)
    assert dominant_frequency(s.slice(0, 0.05)) == pytest.approx(200, rel=0.15)
    assert dominant_frequency(s.slice(0.95, 1.0)) == pytest.approx(1600, rel=0.1)


def test_noise_is_the_same_for_the_same_seed():
    a, b = Sound.noise(0.2, seed=3), Sound.noise(0.2, seed=3)
    np.testing.assert_array_equal(a.samples, b.samples)
    assert not np.array_equal(a.samples, Sound.noise(0.2, seed=4).samples)


def test_pink_noise_falls_three_decibels_an_octave():
    s = Sound.noise(4.0, "pink")
    x = s.samples[:, 0]
    power = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    band = lambda lo: power[(f >= lo) & (f < 2 * lo)].sum()
    # Equal power per octave
    assert 10 * np.log10(band(2000) / band(250)) == pytest.approx(0, abs=0.5)


# Putting together

def test_concatenate_overlay_and_repeat():
    a = Sound.tone(440, 0.5)
    b = Sound.tone(880, 0.25).pan(1)
    assert (a + b).duration == pytest.approx(0.75)
    assert (a + b).channels == 2
    assert (a * 3).duration == pytest.approx(1.5)
    mixed = a.overlay(b, at=0.4)
    assert mixed.duration == pytest.approx(0.65)
    assert a.then(b, gap=0.1).duration == pytest.approx(0.85)
    assert a.then(b, gap=-0.1).duration == pytest.approx(0.65)
    assert Sound.mix(a, b).duration == pytest.approx(0.5)


def test_overlay_resamples_the_other():
    a = Sound.tone(440, 0.5)
    b = Sound.tone(440, 0.5, sample_rate=22050)
    assert a.overlay(b).sample_rate == RATE
    assert len(a.overlay(b)) == len(a)


def test_slice_delay_extend_trim():
    s = Sound.silence(0.2) + Sound.tone(440, 0.3, volume=-6) + Sound.silence(0.5)
    assert s.slice(0.1, 0.3).duration == pytest.approx(0.2)
    assert s.delay(0.5).duration == pytest.approx(1.5)
    assert s.extend(0.5).duration == pytest.approx(1.5)
    assert s.trim_silence(padding=0).duration == pytest.approx(0.3, abs=0.001)


# Level

def test_normalize_and_gain():
    s = Sound.tone(440, 0.2, volume=-20)
    assert s.normalize(-3).peak() == pytest.approx(-3)
    assert s.gain(6).peak() == pytest.approx(-14, abs=1e-4)
    assert Sound.silence(0.1).normalize().peak() == -np.inf


def test_loudness_matches_bs1770():
    # A full scale 997Hz sine in one channel measures -3.01 LUFS
    s = Sound.tone(997, 3.0, volume=0)
    assert s.loudness() == pytest.approx(-3.01, abs=0.1)
    # In both channels of a stereo pair, twice the power
    assert s.to_stereo().loudness() == pytest.approx(0.0, abs=0.1)
    assert s.gain(-20).loudness() == pytest.approx(-23.01, abs=0.1)
    assert Sound.silence(1.0).loudness() == -np.inf


def test_normalize_loudness():
    s = Sound.noise(3.0, "pink", volume=-30)
    assert s.normalize_loudness(-16).loudness() == pytest.approx(-16, abs=0.05)


def test_limit_never_passes_the_ceiling_and_leaves_quiet_parts():
    quiet = Sound.tone(440, 1.0, volume=-20)
    spike = Sound.tone(440, 0.05, volume=3)
    s = quiet.overlay(spike, at=0.5)
    out = s.limit(-1)
    assert out.peak() <= -1 + 1e-6
    np.testing.assert_allclose(out.slice(0, 0.4).samples, s.slice(0, 0.4).samples)


def test_compress_brings_loud_parts_down_by_the_ratio():
    loud = Sound.tone(1000, 1.0, volume=-6)
    out = loud.compress(threshold=-18, ratio=4, attack=0.001, release=0.05)
    # 12 decibels over, brought to 3 over: down 9
    assert tone_level(out, 1000, 0.5, 0.9) == pytest.approx(-15, abs=0.3)
    quiet = Sound.tone(1000, 1.0, volume=-30)
    assert tone_level(quiet.compress(threshold=-18), 1000, 0.5) == pytest.approx(-30, abs=0.05)
    assert tone_level(quiet.compress(threshold=-18, makeup=6), 1000, 0.5) == pytest.approx(-24, abs=0.05)


# Shape in time

def test_fades_and_envelope():
    s = Sound.tone(440, 1.0, volume=0)
    assert abs(s.fade_in(0.5).samples[0, 0]) < 1e-6
    assert abs(s.fade_out(0.5).samples[-1, 0]) < 1e-6
    env = s.envelope(attack=0.1, decay=0.1, sustain=0.5, release=0.2)
    assert tone_level(env, 440, 0.4, 0.7) == pytest.approx(20 * np.log10(0.5), abs=0.1)
    assert abs(env.samples[-1, 0]) < 1e-3
    assert np.array_equal(s.reverse().samples, s.samples[::-1])


# Pitch, tone and effects

def test_speed_changes_pitch_and_length():
    s = Sound.tone(440, 1.0)
    fast = s.speed(2)
    assert fast.duration == pytest.approx(0.5, abs=0.001)
    assert dominant_frequency(fast) == pytest.approx(880, abs=4)
    assert s.resample(22050).duration == pytest.approx(1.0, abs=0.001)


def test_filters():
    s = Sound.tone(100, 1.0, volume=-6).overlay(Sound.tone(5000, 1.0, volume=-6))
    low = s.lowpass(500)
    assert tone_level(low, 100, 0.2) == pytest.approx(-6, abs=0.3)
    assert tone_level(low, 5000, 0.2) < -60
    high = s.highpass(1000)
    assert tone_level(high, 5000, 0.2) == pytest.approx(-6, abs=0.3)
    assert tone_level(high, 100, 0.2) < -60
    band = s.bandpass(80, 120)
    assert tone_level(band, 5000, 0.2) < -40


def test_eq():
    s = Sound.tone(40, 1.0, volume=-20).overlay(Sound.tone(8000, 1.0, volume=-20))
    boosted = s.low_shelf(200, 6)
    assert tone_level(boosted, 40, 0.3) == pytest.approx(-14, abs=0.3)
    assert tone_level(boosted, 8000, 0.3) == pytest.approx(-20, abs=0.3)
    bright = s.high_shelf(2000, -6)
    assert tone_level(bright, 8000, 0.3) == pytest.approx(-26, abs=0.3)
    mid = Sound.tone(1000, 1.0, volume=-20).peaking(1000, 9, q=2)
    assert tone_level(mid, 1000, 0.3) == pytest.approx(-11, abs=0.3)


def test_echo_reverb_saturate_bitcrush_pan():
    s = Sound.tone(440, 0.2, volume=-6)
    e = s.echo(delay=0.25, decay=0.5, repeats=2)
    assert e.duration == pytest.approx(0.7)
    assert tone_level(e, 440, 0.27, 0.43) == pytest.approx(-12, abs=0.3)
    r = s.reverb(room=0.6)
    assert r.duration > s.duration + 1
    assert r.slice(0.3, 0.6).rms() > -60
    assert np.max(np.abs(s.saturate(24).samples)) <= 1.0
    crushed = Sound.tone(440, 0.2, volume=0).bitcrush(bits=3)
    assert len(np.unique(crushed.samples)) <= 9
    left = s.pan(-1)
    assert left.channels == 2 and np.max(np.abs(left.samples[:, 1])) < 1e-6


# Sound effects, from your own library

@pytest.fixture
def library(tmp_path, monkeypatch):
    from manimlib.scene import sfx as module
    monkeypatch.setattr(module, "_REGISTRY", {})
    monkeypatch.setattr(module, "_DIRECTORIES", [])
    monkeypatch.setattr(module, "_FILE_CACHE", {})
    root = tmp_path / "sfx"
    (root / "memes").mkdir(parents=True)
    Sound.tone(500, 0.1).save(str(root / "click.wav"))
    Sound.tone(700, 0.2).save(str(root / "memes" / "fah.wav"))
    monkeypatch.setattr("manimlib.utils.directories.get_sfx_dir", lambda: str(root))
    return root


def test_effects_are_files_called_by_name(library):
    from manimlib.scene.sfx import sfx, sfx_names
    assert sfx("click").duration == pytest.approx(0.1)
    assert dominant_frequency(sfx("memes/fah")) == pytest.approx(700, abs=10)
    assert sfx_names() == ["click", "memes/fah"]
    # Read once
    assert sfx("click") is sfx("click")


def test_an_edited_file_is_read_again(library):
    import os, time
    from manimlib.scene.sfx import sfx
    first = sfx("click")
    Sound.tone(500, 0.3).save(str(library / "click.wav"))
    os.utime(library / "click.wav", (time.time() + 5, time.time() + 5))
    assert sfx("click").duration == pytest.approx(0.3)
    assert first.duration == pytest.approx(0.1)


def test_added_folders_come_first(library, tmp_path):
    from manimlib.scene.sfx import add_sfx_directory, sfx
    shared = tmp_path / "shared"
    shared.mkdir()
    Sound.tone(500, 0.4).save(str(shared / "click.wav"))
    Sound.tone(500, 0.5).save(str(shared / "ding.wav"))
    add_sfx_directory(str(shared))
    assert sfx("click").duration == pytest.approx(0.4)
    assert sfx("ding").duration == pytest.approx(0.5)
    assert sfx("memes/fah").duration == pytest.approx(0.2)


def test_registered_effects(library, tmp_path):
    from manimlib.scene.sfx import register_sfx, sfx, sfx_names
    sound = Sound.tone(300, 0.1)
    register_sfx("mine", sound)
    assert sfx("mine") is sound
    register_sfx("made", lambda pitch=1.0: Sound.tone(300 * pitch, 0.1))
    assert dominant_frequency(sfx("made", pitch=2)) == pytest.approx(600, abs=15)
    elsewhere = tmp_path / "x.wav"
    Sound.tone(500, 0.25).save(str(elsewhere))
    register_sfx("click", str(elsewhere))
    # A registered name before a file of that name
    assert sfx("click").duration == pytest.approx(0.25)
    assert {"mine", "made", "click", "memes/fah"} <= set(sfx_names())


def test_a_missing_effect_says_what_there_is(library):
    from manimlib.scene.sfx import sfx
    with pytest.raises(KeyError) as info:
        sfx("whoosh")
    message = str(info.value)
    assert "whoosh" in message and "click" in message and str(library) in message


def test_a_file_takes_no_parameters(library):
    from manimlib.scene.sfx import sfx
    with pytest.raises(TypeError):
        sfx("click", pitch=2)


def test_no_effects_are_made_up(library, monkeypatch, tmp_path):
    from manimlib.scene.sfx import sfx, sfx_names
    monkeypatch.setattr("manimlib.utils.directories.get_sfx_dir", lambda: str(tmp_path / "none"))
    assert sfx_names() == []
    with pytest.raises(KeyError):
        sfx("click")
