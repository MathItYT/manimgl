"""
Audio held in memory, which a scene can play without it ever being a file, and the processing
it can be put through.

    beep = Sound.tone(880, 0.2).fade_out(0.05)
    whoosh = Sound.noise(0.6, color="pink").bandpass(300, 3000).envelope(0.25, release=0.3)
    voice = Sound.from_file("overview1.wav").highpass(80).compress().normalize_loudness(-16)
    self.add_sound(beep)

A Sound never changes: every method hands back a new one. Samples are floats, full scale at
1.0, one column per channel, at `sample_rate` samples per second. Levels are in decibels,
against full scale where they are absolute (normalize, limit, a tone's volume).

Built on numpy and scipy alone, so it works wherever manimlib does, in the browser included;
reading files other than WAV, and mixing into a movie, go through pydub where it is.
"""
from __future__ import annotations

import atexit
import io
import os
import sys
import tempfile
import wave
from fractions import Fraction

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Sequence
    from pydub import AudioSegment

__all__ = ["Sound"]

DEFAULT_SAMPLE_RATE = 44100

_TEMP_FILES: list[str] = []


@atexit.register
def _remove_temp_files() -> None:
    for path in _TEMP_FILES:
        try:
            os.remove(path)
        except OSError:
            pass


def _db_to_amp(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _amp_to_db(amp: float) -> float:
    return 20.0 * np.log10(amp) if amp > 0 else -np.inf


class Sound(object):
    """Audio in memory, see the module's docstring"""

    def __init__(self, samples: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE):
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.ndim != 2:
            raise ValueError("Samples are one column per channel")
        self.samples: np.ndarray = samples
        self.sample_rate: int = int(sample_rate)

    # Made from

    @classmethod
    def from_array(cls, array: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> Sound:
        """
        From samples, one column per channel or a single run for one. Integers are read as
        full scale at their type's largest value, floats as full scale at 1.0.
        """
        array = np.asarray(array)
        if np.issubdtype(array.dtype, np.integer):
            info = np.iinfo(array.dtype)
            if info.min == 0:
                # Unsigned, silence at the middle
                array = (array.astype(np.float64) - (info.max + 1) / 2) / ((info.max + 1) / 2)
            else:
                array = array.astype(np.float64) / -float(info.min)
        return cls(array, sample_rate)

    @classmethod
    def from_segment(cls, segment: AudioSegment) -> Sound:
        """From a pydub AudioSegment"""
        if segment.sample_width == 3:
            segment = segment.set_sample_width(4)
        dtype = {1: np.int8, 2: np.int16, 4: np.int32}[segment.sample_width]
        data = np.frombuffer(segment.raw_data, dtype=dtype).reshape(-1, segment.channels)
        return cls(data.astype(np.float64) / -float(np.iinfo(dtype).min), segment.frame_rate)

    @classmethod
    def from_file(cls, file_name: str) -> Sound:
        """Read from a file, found as add_sound finds them"""
        from manimlib.utils.sounds import get_full_sound_file_path
        path = get_full_sound_file_path(file_name)
        if sys.platform != "emscripten":
            from pydub import AudioSegment
            return cls.from_segment(AudioSegment.from_file(path))
        if not str(path).lower().endswith(".wav"):
            raise ValueError("Only WAV files can be read into a Sound in the browser")
        with open(path, "rb") as file:
            return cls.from_wav_bytes(file.read())

    @classmethod
    def from_wav_bytes(cls, data: bytes) -> Sound:
        with wave.open(io.BytesIO(data), "rb") as wav:
            width = wav.getsampwidth()
            frames = wav.readframes(wav.getnframes())
            channels, rate = wav.getnchannels(), wav.getframerate()
        if width == 1:
            array = np.frombuffer(frames, dtype=np.uint8)
        elif width == 3:
            raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            array = (raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8)
                     | (raw[:, 2].astype(np.int32) << 16))
            array = np.where(array >= 1 << 23, array - (1 << 24), array) / float(1 << 23)
        else:
            array = np.frombuffer(frames, dtype={2: np.int16, 4: np.int32}[width])
        return cls.from_array(np.asarray(array).reshape(-1, channels), rate)

    @classmethod
    def silence(
        cls,
        duration: float,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = 1,
    ) -> Sound:
        return cls(np.zeros((int(round(duration * sample_rate)), channels)), sample_rate)

    @classmethod
    def tone(
        cls,
        frequency: float | tuple[float, float],
        duration: float,
        waveform: str = "sine",
        volume: float = -12.0,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> Sound:
        """
        A tone at `frequency` hertz, peaking at `volume` decibels. A pair of frequencies sweeps
        from the first to the second, evenly in pitch. `waveform` is sine, square, sawtooth or
        triangle.
        """
        n = int(round(duration * sample_rate))
        if isinstance(frequency, (tuple, list)):
            f0, f1 = (max(float(f), 1e-3) for f in frequency)
            freqs = f0 * (f1 / f0) ** (np.arange(n) / max(n - 1, 1))
        else:
            freqs = np.full(n, float(frequency))
        return cls.from_frequencies(freqs, waveform, volume, sample_rate)

    @classmethod
    def from_frequencies(
        cls,
        frequencies: np.ndarray,
        waveform: str = "sine",
        volume: float = -12.0,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> Sound:
        """A tone following a frequency, in hertz, given for every sample"""
        cycles = np.cumsum(np.asarray(frequencies, dtype=np.float64)) / sample_rate
        cycles -= cycles[0] if len(cycles) else 0
        frac = cycles % 1.0
        if waveform == "sine":
            wave_ = np.sin(2 * np.pi * cycles)
        elif waveform == "square":
            wave_ = np.where(frac < 0.5, 1.0, -1.0)
        elif waveform == "sawtooth":
            wave_ = 2 * frac - 1
        elif waveform == "triangle":
            wave_ = 1 - 4 * np.abs(frac - 0.5)
        else:
            raise ValueError(f"Unknown waveform {waveform!r}")
        return cls(wave_ * _db_to_amp(volume), sample_rate)

    @classmethod
    def noise(
        cls,
        duration: float,
        color: str = "white",
        volume: float = -12.0,
        seed: int | None = 0,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> Sound:
        """
        Noise peaking at `volume` decibels: white, pink (even power per octave) or brown
        (deeper still). The same `seed` gives the same noise, so that a scene renders the same
        each time; None for different noise every time.
        """
        n = int(round(duration * sample_rate))
        rng = np.random.default_rng(seed)
        white = rng.standard_normal(n)
        if color == "white" or n == 0:
            out = white
        elif color in ("pink", "brown"):
            spectrum = np.fft.rfft(white)
            f = np.fft.rfftfreq(n, 1 / sample_rate)
            f[0] = f[1] if len(f) > 1 else 1.0
            spectrum /= np.sqrt(f) if color == "pink" else f
            out = np.fft.irfft(spectrum, n)
        else:
            raise ValueError(f"Unknown noise color {color!r}")
        peak = np.max(np.abs(out)) if n else 0
        if peak > 0:
            out = out / peak
        return cls(out * _db_to_amp(volume), sample_rate)

    # What it is

    @property
    def channels(self) -> int:
        return self.samples.shape[1]

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    def __len__(self) -> int:
        return len(self.samples)

    def __repr__(self) -> str:
        return f"Sound({self.duration:.3f}s, {self.channels}ch, {self.sample_rate}Hz)"

    def peak(self) -> float:
        """The loudest sample, in decibels"""
        return _amp_to_db(float(np.max(np.abs(self.samples)))) if len(self) else -np.inf

    def rms(self) -> float:
        """The average power, in decibels"""
        return _amp_to_db(float(np.sqrt(np.mean(self.samples.astype(np.float64) ** 2)))) \
            if len(self) else -np.inf

    def loudness(self) -> float:
        """
        Integrated loudness in LUFS, as ITU-R BS.1770-4 measures it: K-weighted, in 400ms
        blocks overlapping by three quarters, gated at -70 LUFS and then 10 LU below the
        level of what passed. Each channel counts in full; a full scale 1kHz sine in one comes
        to -3.01. A sound shorter than one block is measured as one.
        """
        if len(self) == 0:
            return -np.inf
        x = self._k_weighted()
        rate = self.sample_rate
        block, step = int(0.4 * rate), int(0.1 * rate)
        if len(x) < block:
            powers = np.array([np.sum(np.mean(x ** 2, axis=0))])
        else:
            sq = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x ** 2, axis=0)])
            starts = np.arange(0, len(x) - block + 1, step)
            powers = np.sum((sq[starts + block] - sq[starts]) / block, axis=1)
        with np.errstate(divide="ignore"):
            levels = -0.691 + 10 * np.log10(powers)
        gated = powers[levels > -70]
        if len(gated) == 0:
            return -np.inf
        relative = -0.691 + 10 * np.log10(np.mean(gated)) - 10
        gated = powers[(levels > -70) & (levels > relative)]
        if len(gated) == 0:
            return -np.inf
        return float(-0.691 + 10 * np.log10(np.mean(gated)))

    def _k_weighted(self) -> np.ndarray:
        """The K-weighting filter of BS.1770: a high shelf around 1.5kHz, then a high pass"""
        from scipy.signal import lfilter
        rate = self.sample_rate
        x = self.samples.astype(np.float64)
        b, a = _shelf(rate, 1500.0, 4.0, 1 / np.sqrt(2), high=True)
        x = lfilter(b, a, x, axis=0)
        w0 = 2 * np.pi * 38.0 / rate
        alpha = np.sin(w0) / (2 * 0.5)
        cos = np.cos(w0)
        b = np.array([(1 + cos) / 2, -(1 + cos), (1 + cos) / 2])
        a = np.array([1 + alpha, -2 * cos, 1 - alpha])
        return lfilter(b / a[0], a / a[0], x, axis=0)

    # Putting together

    def _matched(self, other: Sound) -> Sound:
        """`other` at this one's sample rate, with as many channels as either has"""
        if other.sample_rate != self.sample_rate:
            other = other.resample(self.sample_rate)
        if other.channels < self.channels:
            other = Sound(np.repeat(other.samples[:, :1], self.channels, axis=1), other.sample_rate)
        return other

    def _with_channels(self, channels: int) -> Sound:
        if self.channels >= channels:
            return self
        return Sound(np.repeat(self.samples[:, :1], channels, axis=1), self.sample_rate)

    def __add__(self, other: Sound) -> Sound:
        """One after the other"""
        other = self._matched(other)
        me = self._with_channels(other.channels)
        return Sound(np.concatenate([me.samples, other.samples]), self.sample_rate)

    def __mul__(self, times: int) -> Sound:
        """Played `times` times over"""
        return Sound(np.tile(self.samples, (max(int(times), 0), 1)), self.sample_rate)

    def then(self, other: Sound, gap: float = 0.0) -> Sound:
        """Followed by `other`, `gap` seconds later, or overlapping it where `gap` is negative"""
        return self.overlay(other, at=self.duration + gap)

    def overlay(self, other: Sound, at: float = 0.0, gain: float = 0.0) -> Sound:
        """Both together, `other` coming in `at` seconds in, `gain` decibels louder"""
        other = self._matched(other)
        me = self._with_channels(other.channels)
        start = int(round(at * self.sample_rate))
        if start < 0:
            me, start = me.delay(-at), 0
        end = start + len(other)
        out = np.zeros((max(len(me), end), me.channels), dtype=np.float32)
        out[:len(me)] = me.samples
        out[start:end] += other.samples * _db_to_amp(gain)
        return Sound(out, self.sample_rate)

    @staticmethod
    def mix(*sounds: Sound) -> Sound:
        """All together, from the start"""
        out = sounds[0]
        for sound in sounds[1:]:
            out = out.overlay(sound)
        return out

    def slice(self, start: float = 0.0, end: float | None = None) -> Sound:
        """From `start` to `end` seconds in"""
        a = int(round(start * self.sample_rate))
        b = None if end is None else int(round(end * self.sample_rate))
        return Sound(self.samples[a:b], self.sample_rate)

    def delay(self, seconds: float) -> Sound:
        """With `seconds` of silence before it"""
        pad = np.zeros((int(round(seconds * self.sample_rate)), self.channels))
        return Sound(np.concatenate([pad, self.samples]), self.sample_rate)

    def extend(self, seconds: float) -> Sound:
        """With `seconds` of silence after it"""
        pad = np.zeros((int(round(seconds * self.sample_rate)), self.channels))
        return Sound(np.concatenate([self.samples, pad]), self.sample_rate)

    # Level

    def gain(self, db: float) -> Sound:
        return Sound(self.samples * _db_to_amp(db), self.sample_rate)

    def normalize(self, peak: float = -1.0) -> Sound:
        """Made louder or quieter for its loudest sample to sit at `peak` decibels"""
        current = self.peak()
        if not np.isfinite(current):
            return self
        return self.gain(peak - current)

    def normalize_loudness(self, target: float = -16.0) -> Sound:
        """
        Made louder or quieter to measure `target` LUFS, see loudness. Platforms aim at about
        -14 (YouTube, Spotify), podcasts at -16. Raising it may push peaks past full scale,
        which limit catches.
        """
        current = self.loudness()
        if not np.isfinite(current):
            return self
        return self.gain(target - current)

    def compress(
        self,
        threshold: float = -18.0,
        ratio: float = 4.0,
        attack: float = 0.01,
        release: float = 0.15,
        makeup: float = 0.0,
    ) -> Sound:
        """
        Evens out its level: whatever rises above `threshold` decibels is brought down to
        rise only 1/ratio as much, the reduction coming on over `attack` seconds and letting
        go over `release`, then all of it `makeup` decibels louder.
        """
        if len(self) == 0:
            return self
        rate = self.sample_rate
        block = 64
        n_blocks = -(-len(self) // block)
        level = np.abs(self.samples).max(axis=1)
        padded = np.zeros(n_blocks * block)
        padded[:len(level)] = level
        peaks = padded.reshape(n_blocks, block).max(axis=1)
        with np.errstate(divide="ignore"):
            db = 20 * np.log10(np.maximum(peaks, 1e-12))
        target = np.maximum(db - threshold, 0) * (1 - 1 / max(ratio, 1.0))
        dt = block / rate
        a_att = np.exp(-dt / max(attack, 1e-6))
        a_rel = np.exp(-dt / max(release, 1e-6))
        reduction = np.empty(n_blocks)
        state = 0.0
        for i, t in enumerate(target):
            coef = a_att if t > state else a_rel
            state = coef * state + (1 - coef) * t
            reduction[i] = state
        centers = (np.arange(n_blocks) + 0.5) * block
        per_sample = np.interp(np.arange(len(self)), centers, reduction)
        gain = 10.0 ** ((makeup - per_sample) / 20.0)
        return Sound(self.samples * gain[:, None], rate)

    def limit(self, ceiling: float = -1.0, lookahead: float = 0.005) -> Sound:
        """
        Kept from ever going past `ceiling` decibels, by turning it down just as much as it
        needs, starting `lookahead` seconds ahead of each peak and easing off as long after,
        rather than clipping it.
        """
        if len(self) == 0:
            return self
        from scipy.ndimage import minimum_filter1d, uniform_filter1d
        c = _db_to_amp(ceiling)
        level = np.abs(self.samples).max(axis=1).astype(np.float64)
        needed = np.minimum(1.0, c / np.maximum(level, 1e-12))
        w = max(int(lookahead * self.sample_rate), 1)
        # Each sample's gain an average over a span within which every gain is low enough
        # for it, so that the average is too
        gain = minimum_filter1d(needed, size=2 * w + 1, mode="nearest")
        gain = uniform_filter1d(gain, size=w + 1, mode="nearest")
        gain = np.minimum(gain, needed)
        return Sound(np.clip(self.samples * gain[:, None], -c, c), self.sample_rate)

    # Shape in time

    def fade_in(self, duration: float) -> Sound:
        n = min(int(round(duration * self.sample_rate)), len(self))
        out = self.samples.copy()
        if n > 0:
            out[:n] *= np.linspace(0, 1, n, endpoint=False)[:, None]
        return Sound(out, self.sample_rate)

    def fade_out(self, duration: float) -> Sound:
        n = min(int(round(duration * self.sample_rate)), len(self))
        out = self.samples.copy()
        if n > 0:
            out[-n:] *= np.linspace(1, 0, n)[:, None]
        return Sound(out, self.sample_rate)

    def envelope(
        self,
        attack: float = 0.0,
        decay: float = 0.0,
        sustain: float = 1.0,
        release: float = 0.0,
    ) -> Sound:
        """
        Shaped as an instrument's note is: rising from silence over `attack` seconds, falling
        over `decay` to `sustain` (a fraction of full), held there, and falling to silence over
        its last `release` seconds.
        """
        rate = self.sample_rate
        n = len(self)
        t = np.arange(n) / rate
        shape = np.full(n, float(sustain))
        if decay > 0:
            in_decay = (t >= attack) & (t < attack + decay)
            shape[in_decay] = 1 - (1 - sustain) * (t[in_decay] - attack) / decay
        if attack > 0:
            shape[t < attack] = t[t < attack] / attack
        elif decay <= 0:
            shape[:] = sustain
        if release > 0:
            end = n / rate
            shape *= np.clip((end - t) / release, 0, 1)
        return Sound(self.samples * shape[:, None], rate)

    def decay(self, time_constant: float) -> Sound:
        """Dying away, down to about a third every `time_constant` seconds"""
        t = np.arange(len(self)) / self.sample_rate
        return Sound(self.samples * np.exp(-t / max(time_constant, 1e-6))[:, None], self.sample_rate)

    def reverse(self) -> Sound:
        return Sound(self.samples[::-1], self.sample_rate)

    def trim_silence(self, threshold: float = -50.0, padding: float = 0.01) -> Sound:
        """Without what is quieter than `threshold` decibels at either end, but `padding` seconds"""
        loud = np.flatnonzero(np.abs(self.samples).max(axis=1) > _db_to_amp(threshold))
        if len(loud) == 0:
            return self.slice(0, 0)
        pad = int(round(padding * self.sample_rate))
        return Sound(self.samples[max(loud[0] - pad, 0):loud[-1] + 1 + pad], self.sample_rate)

    # Pitch and speed

    def resample(self, sample_rate: int) -> Sound:
        """The same sound at another sample rate"""
        if sample_rate == self.sample_rate or len(self) == 0:
            return Sound(self.samples, sample_rate)
        from scipy.signal import resample_poly
        ratio = Fraction(int(sample_rate), self.sample_rate)
        out = resample_poly(self.samples, ratio.numerator, ratio.denominator, axis=0)
        return Sound(out, sample_rate)

    def speed(self, factor: float) -> Sound:
        """Played `factor` times as fast, higher in pitch with it, as a tape sped up is"""
        if factor == 1 or len(self) == 0:
            return self
        from scipy.signal import resample_poly
        ratio = Fraction(1 / float(factor)).limit_denominator(1000)
        out = resample_poly(self.samples, ratio.numerator, ratio.denominator, axis=0)
        return Sound(out, self.sample_rate)

    # Tone

    def _filtered(self, sos: np.ndarray) -> Sound:
        from scipy.signal import sosfilt
        return Sound(sosfilt(sos, self.samples.astype(np.float64), axis=0), self.sample_rate)

    def lowpass(self, cutoff: float, order: int = 4) -> Sound:
        """Without what is above `cutoff` hertz"""
        from scipy.signal import butter
        return self._filtered(butter(order, cutoff, "lowpass", fs=self.sample_rate, output="sos"))

    def highpass(self, cutoff: float, order: int = 4) -> Sound:
        """Without what is below `cutoff` hertz"""
        from scipy.signal import butter
        return self._filtered(butter(order, cutoff, "highpass", fs=self.sample_rate, output="sos"))

    def bandpass(self, low: float, high: float, order: int = 2) -> Sound:
        """With only what is between `low` and `high` hertz"""
        from scipy.signal import butter
        return self._filtered(
            butter(order, [low, high], "bandpass", fs=self.sample_rate, output="sos")
        )

    def _biquad(self, b: np.ndarray, a: np.ndarray) -> Sound:
        from scipy.signal import lfilter
        return Sound(lfilter(b, a, self.samples.astype(np.float64), axis=0), self.sample_rate)

    def low_shelf(self, frequency: float, gain: float, q: float = 0.707) -> Sound:
        """What is below about `frequency` hertz made `gain` decibels louder (a bass boost)"""
        return self._biquad(*_shelf(self.sample_rate, frequency, gain, q, high=False))

    def high_shelf(self, frequency: float, gain: float, q: float = 0.707) -> Sound:
        """What is above about `frequency` hertz made `gain` decibels louder"""
        return self._biquad(*_shelf(self.sample_rate, frequency, gain, q, high=True))

    def peaking(self, frequency: float, gain: float, q: float = 1.0) -> Sound:
        """What is around `frequency` hertz made `gain` decibels louder, narrower for larger q"""
        A = 10 ** (gain / 40)
        w0 = 2 * np.pi * frequency / self.sample_rate
        alpha = np.sin(w0) / (2 * q)
        cos = np.cos(w0)
        b = np.array([1 + alpha * A, -2 * cos, 1 - alpha * A])
        a = np.array([1 + alpha / A, -2 * cos, 1 - alpha / A])
        return self._biquad(b / a[0], a / a[0])

    # Effects

    def echo(self, delay: float = 0.25, decay: float = 0.5, repeats: int = 3) -> Sound:
        """Heard again every `delay` seconds, `decay` times as loud each time, `repeats` times"""
        step = int(round(delay * self.sample_rate))
        out = np.zeros((len(self) + step * repeats, self.channels))
        for k in range(repeats + 1):
            out[k * step:k * step + len(self)] += self.samples * decay ** k
        return Sound(out, self.sample_rate)

    def reverb(self, room: float = 0.5, damping: float = 0.5, wet: float = 0.3) -> Sound:
        """
        As if in a room, larger and ringing longer for `room` up to 1, duller for `damping` up
        to 1, `wet` the share of what is heard that is the room. Lengthened to let it ring out.
        """
        rate = self.sample_rate
        room = float(np.clip(room, 0, 1))
        feedback = 0.7 + 0.28 * room
        tail = 0.5 + 3.0 * room
        x = self.extend(tail).samples.astype(np.float64)
        scale = rate / 44100 * (0.6 + 0.8 * room)
        wet_sum = np.zeros_like(x)
        for ms in (29.7, 37.1, 41.1, 43.7):
            wet_sum += _comb(x, max(int(ms * 44.1 * scale), 1), feedback)
        wet_sig = wet_sum / 4
        for ms, g in ((5.0, 0.7), (1.7, 0.7)):
            wet_sig = _allpass(wet_sig, max(int(ms * 44.1 * scale), 1), g)
        out = Sound(wet_sig, rate)
        if damping > 0:
            out = out.lowpass(min(max(20000 * (1 - damping) ** 2, 800), 0.45 * rate), order=1)
        return Sound(x * (1 - wet) + out.samples * wet, rate)

    def saturate(self, drive: float = 12.0, mix: float = 1.0) -> Sound:
        """Driven `drive` decibels into soft clipping, warm or crunchy, `mix` of it heard"""
        k = _db_to_amp(drive)
        driven = np.tanh(self.samples * k) / np.tanh(k)
        return Sound(self.samples * (1 - mix) + driven * mix, self.sample_rate)

    def bitcrush(self, bits: int = 8, downsample: int = 1) -> Sound:
        """Lo-fi: rounded to `bits` bits, and each sample held for `downsample` of them"""
        levels = 2 ** (max(int(bits), 1) - 1)
        out = np.round(self.samples * levels) / levels
        if downsample > 1:
            held = out[::downsample]
            out = np.repeat(held, downsample, axis=0)[:len(self)]
        return Sound(out, self.sample_rate)

    # Channels

    def to_mono(self) -> Sound:
        return Sound(self.samples.mean(axis=1), self.sample_rate)

    def to_stereo(self) -> Sound:
        if self.channels == 2:
            return self
        return Sound(np.repeat(self.to_mono().samples, 2, axis=1), self.sample_rate)

    def pan(self, position: float) -> Sound:
        """Placed from left (-1) to right (1), keeping its power wherever it is put"""
        angle = (float(np.clip(position, -1, 1)) + 1) * np.pi / 4
        mono = self.to_mono().samples[:, 0]
        return Sound(np.stack([mono * np.cos(angle), mono * np.sin(angle)], axis=1), self.sample_rate)

    # Out

    def to_segment(self, sample_width: int = 2) -> AudioSegment:
        """As a pydub AudioSegment, `sample_width` bytes a sample"""
        from pydub import AudioSegment
        dtype = {1: np.int8, 2: np.int16, 4: np.int32}[sample_width]
        info = np.iinfo(dtype)
        # Read in at full scale on the most negative value, so written out the same way, for
        # any integer sample to come back exactly as it went in
        data = np.clip(np.round(self.samples.astype(np.float64) * -float(info.min)), info.min, info.max)
        return AudioSegment(
            data=data.astype(dtype).tobytes(),
            sample_width=sample_width,
            frame_rate=self.sample_rate,
            channels=self.channels,
        )

    def to_wav_bytes(self) -> bytes:
        """As a 16-bit WAV file"""
        data = np.clip(np.round(self.samples.astype(np.float64) * 32768), -32768, 32767)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(self.channels)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate)
            wav.writeframes(data.astype("<i2").tobytes())
        return buffer.getvalue()

    def save(self, path: str) -> str:
        """Written to a WAV file at `path`"""
        with open(path, "wb") as file:
            file.write(self.to_wav_bytes())
        return path

    def temp_file(self) -> str:
        """A WAV file of it, for what can only play files, removed when Python exits"""
        path = getattr(self, "_temp_path", None)
        if path is None or not os.path.exists(path):
            fd, path = tempfile.mkstemp(suffix=".wav", prefix="manimgl_sound_")
            os.close(fd)
            self.save(path)
            _TEMP_FILES.append(path)
            self._temp_path = path
        return path


def _shelf(rate: int, frequency: float, gain: float, q: float, high: bool):
    """A shelving biquad, as Robert Bristow-Johnson's cookbook has it, normalized"""
    A = 10 ** (gain / 40)
    w0 = 2 * np.pi * frequency / rate
    alpha = np.sin(w0) / (2 * q)
    cos = np.cos(w0)
    s = 2 * np.sqrt(A) * alpha
    sign = 1 if high else -1
    b = np.array([
        A * ((A + 1) + sign * (A - 1) * cos + s),
        -2 * sign * A * ((A - 1) + sign * (A + 1) * cos),
        A * ((A + 1) + sign * (A - 1) * cos - s),
    ])
    a = np.array([
        (A + 1) - sign * (A - 1) * cos + s,
        2 * sign * ((A - 1) - sign * (A + 1) * cos),
        (A + 1) - sign * (A - 1) * cos - s,
    ])
    return b / a[0], a / a[0]


def _comb(x: np.ndarray, delay: int, feedback: float) -> np.ndarray:
    """y[n] = x[n] + feedback * y[n - delay], a delay's worth at a time"""
    y = x.copy()
    for start in range(delay, len(y), delay):
        end = min(start + delay, len(y))
        y[start:end] += feedback * y[start - delay:end - delay]
    return y


def _allpass(x: np.ndarray, delay: int, g: float) -> np.ndarray:
    """y[n] = -g x[n] + x[n - delay] + g y[n - delay], a delay's worth at a time"""
    y = -g * x
    y[delay:] += x[:-delay]
    for start in range(delay, len(y), delay):
        end = min(start + delay, len(y))
        y[start:end] += g * y[start - delay:end - delay]
    return y
