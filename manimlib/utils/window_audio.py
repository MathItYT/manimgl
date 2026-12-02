"""
Real-time multi-track audio mixer for Manim's interactive preview window.

Mixes all SoundClips added to a Scene in software (float32 stereo at 44100 Hz) and streams
the result to a single audio output device, so that:

- Multiple overlapping sounds mix cleanly without device contention or startup drift.
- Every parameter and live SoundClip operation supported by movie rendering works in the
  window too: gain, gain_to_background, fade_in, fade_out, voice + duck, loop (True / int),
  set_gain, fade_to, stop, process, process_words, and at / time_offset.
- Seeking, pausing, timeline scrubbing, hot reload, and stopping respond immediately.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from manimlib.scene.sound_clip import (
    SILENT_DB,
    combine_gain_keys,
    duck_keys_for,
)

if TYPE_CHECKING:
    from pydub import AudioSegment
    from manimlib.scene.scene import Scene
    from manimlib.scene.sound_clip import SoundClip


SAMPLE_RATE = 44100
CHANNELS = 2
BLOCK_FRAMES = 1024  # ~23.2 ms per audio block at 44100 Hz
NUM_BUFFERS = 8      # ~185 ms ring buffer to absorb heavy-frame GIL spikes without underruns
DRIFT_TOLERANCE = 0.25  # Only catch up forward if scene clock jumps > 250 ms ahead


def _segment_to_stereo_float32(seg: AudioSegment, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Convert any pydub AudioSegment to a contiguous (N, 2) float32 array in [-1, 1]."""
    if seg.frame_rate != sample_rate:
        seg = seg.set_frame_rate(sample_rate)
    if seg.channels != CHANNELS:
        seg = seg.set_channels(CHANNELS)
    if seg.sample_width == 3:
        seg = seg.set_sample_width(4)
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}[seg.sample_width]
    raw = np.frombuffer(seg.raw_data, dtype=dtype)
    if len(raw) == 0:
        return np.zeros((0, CHANNELS), dtype=np.float32)
    samples = raw.reshape(-1, CHANNELS).astype(np.float32)
    scale = float(-np.iinfo(dtype).min)
    samples /= scale
    return np.ascontiguousarray(samples, dtype=np.float32)


class _ClipEntry:
    """Internal mixer state for one SoundClip."""

    __slots__ = (
        "clip",
        "gain_to_background",
        "samples",
        "edits_count",
        "duck_keys",
        "combined_keys",
        "removed",
    )

    def __init__(
        self,
        clip: SoundClip,
        samples: np.ndarray,
        gain_to_background: float | None = None,
    ):
        self.clip = clip
        self.gain_to_background = gain_to_background
        self.samples = samples
        self.edits_count = len(clip.edits)
        self.duck_keys: list[tuple[float, float]] = []
        self.combined_keys: list[tuple[float, float]] = []
        self.removed = False


class _MixerClipHandle:
    """
    Lightweight process-like handle stored in Scene._active_sound_processes so callers
    like VideoMobject can poll() or terminate() an individual sound without spawning OS
    subprocesses.
    """

    def __init__(self, mixer: WindowAudioMixer, entry: _ClipEntry):
        self._mixer = mixer
        self._entry = entry
        self._terminated = False

    def poll(self) -> int | None:
        if self._terminated or self._entry.removed:
            return 0
        if not self._mixer.is_playing:
            return 0
        return None

    def terminate(self) -> None:
        if not self._terminated:
            self._terminated = True
            self._mixer.remove_entry(self._entry)

    def kill(self) -> None:
        self.terminate()


# ---------------------------------------------------------------------------
# Audio Output Backends
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    class _WAVEFORMATEX(ctypes.Structure):
        _fields_ = [
            ("wFormatTag", ctypes.c_uint16),
            ("nChannels", ctypes.c_uint16),
            ("nSamplesPerSec", ctypes.c_uint32),
            ("nAvgBytesPerSec", ctypes.c_uint32),
            ("nBlockAlign", ctypes.c_uint16),
            ("wBitsPerSample", ctypes.c_uint16),
            ("cbSize", ctypes.c_uint16),
        ]

    class _WAVEHDR(ctypes.Structure):
        _fields_ = [
            ("lpData", ctypes.c_char_p),
            ("dwBufferLength", ctypes.c_uint32),
            ("dwBytesRecorded", ctypes.c_uint32),
            ("dwUser", ctypes.c_void_p),
            ("dwFlags", ctypes.c_uint32),
            ("dwLoops", ctypes.c_uint32),
            ("lpNext", ctypes.c_void_p),
            ("reserved", ctypes.c_void_p),
        ]

    _WAVE_FORMAT_PCM = 1
    _WAVE_MAPPER = 0xFFFFFFFF
    _CALLBACK_EVENT = 0x00050000
    _WHDR_DONE = 0x00000001
    _WHDR_PREPARED = 0x00000002
    _MMSYSERR_NOERROR = 0


class _WinMMOutput:
    """Low-latency Windows waveOut PCM output using ctypes (no external dependencies)."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        block_frames: int = BLOCK_FRAMES,
        num_buffers: int = NUM_BUFFERS,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_frames = block_frames
        self.num_buffers = num_buffers
        self.block_bytes = block_frames * channels * 2  # int16

        self._winmm = ctypes.windll.winmm
        self._kernel32 = ctypes.windll.kernel32
        self._configure_signatures()

        self._hwo = ctypes.c_void_p(0)
        self._event = None
        self._buffers: list[ctypes.Array] = []
        self._headers: list[_WAVEHDR] = []
        self._opened = False

    def _configure_signatures(self) -> None:
        self._kernel32.CreateEventW.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p,
        ]
        self._kernel32.CreateEventW.restype = ctypes.c_void_p
        self._kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self._kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        self._kernel32.SetEvent.argtypes = [ctypes.c_void_p]
        self._kernel32.SetEvent.restype = ctypes.c_int
        self._kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        self._kernel32.CloseHandle.restype = ctypes.c_int

        self._winmm.waveOutOpen.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32,
            ctypes.POINTER(_WAVEFORMATEX),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        self._winmm.waveOutOpen.restype = ctypes.c_uint32
        self._winmm.waveOutPrepareHeader.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32,
        ]
        self._winmm.waveOutPrepareHeader.restype = ctypes.c_uint32
        self._winmm.waveOutUnprepareHeader.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32,
        ]
        self._winmm.waveOutUnprepareHeader.restype = ctypes.c_uint32
        self._winmm.waveOutWrite.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_WAVEHDR), ctypes.c_uint32,
        ]
        self._winmm.waveOutWrite.restype = ctypes.c_uint32
        self._winmm.waveOutReset.argtypes = [ctypes.c_void_p]
        self._winmm.waveOutReset.restype = ctypes.c_uint32
        self._winmm.waveOutClose.argtypes = [ctypes.c_void_p]
        self._winmm.waveOutClose.restype = ctypes.c_uint32

    def open(self) -> bool:
        if self._opened:
            return True
        self._event = self._kernel32.CreateEventW(None, False, False, None)
        if not self._event:
            return False
        wfx = _WAVEFORMATEX(
            wFormatTag=_WAVE_FORMAT_PCM,
            nChannels=self.channels,
            nSamplesPerSec=self.sample_rate,
            nAvgBytesPerSec=self.sample_rate * self.channels * 2,
            nBlockAlign=self.channels * 2,
            wBitsPerSample=16,
            cbSize=0,
        )
        res = self._winmm.waveOutOpen(
            ctypes.byref(self._hwo),
            _WAVE_MAPPER,
            ctypes.byref(wfx),
            self._event,
            0,
            _CALLBACK_EVENT,
        )
        if res != _MMSYSERR_NOERROR:
            self._kernel32.CloseHandle(self._event)
            self._event = None
            return False

        self._buffers = []
        self._headers = []
        for _ in range(self.num_buffers):
            buf = ctypes.create_string_buffer(self.block_bytes)
            hdr = _WAVEHDR()
            hdr.lpData = ctypes.cast(buf, ctypes.c_char_p)
            hdr.dwBufferLength = self.block_bytes
            hdr.dwFlags = 0
            self._winmm.waveOutPrepareHeader(
                self._hwo, ctypes.byref(hdr), ctypes.sizeof(_WAVEHDR),
            )
            # Mark as done so the pump loop knows it is free to fill
            hdr.dwFlags |= _WHDR_DONE
            self._buffers.append(buf)
            self._headers.append(hdr)
        self._opened = True
        return True

    @property
    def queued_buffers(self) -> int:
        if not self._opened:
            return 0
        return sum(1 for hdr in self._headers if not (hdr.dwFlags & _WHDR_DONE))

    def write_available(self, fill_fn) -> bool:
        """Fill any finished waveOut buffers via fill_fn() -> bytes. Returns True if any written."""
        if not self._opened:
            return False
        wrote = False
        for buf, hdr in zip(self._buffers, self._headers):
            if hdr.dwFlags & _WHDR_DONE:
                pcm = fill_fn()
                if pcm is None:
                    break
                ctypes.memmove(buf, pcm, min(len(pcm), self.block_bytes))
                hdr.dwFlags &= ~_WHDR_DONE
                res = self._winmm.waveOutWrite(
                    self._hwo, ctypes.byref(hdr), ctypes.sizeof(_WAVEHDR),
                )
                if res != _MMSYSERR_NOERROR:
                    hdr.dwFlags |= _WHDR_DONE
                    break
                wrote = True
        return wrote

    def wait(self, timeout_ms: int = 25) -> None:
        if self._event:
            self._kernel32.WaitForSingleObject(self._event, timeout_ms)

    def wake(self) -> None:
        if self._event:
            self._kernel32.SetEvent(self._event)

    def reset(self) -> None:
        if self._opened:
            self._winmm.waveOutReset(self._hwo)
            for hdr in self._headers:
                hdr.dwFlags |= _WHDR_DONE

    def close(self) -> None:
        if not self._opened:
            return
        self._opened = False
        self._winmm.waveOutReset(self._hwo)
        for hdr in self._headers:
            if hdr.dwFlags & _WHDR_PREPARED:
                self._winmm.waveOutUnprepareHeader(
                    self._hwo, ctypes.byref(hdr), ctypes.sizeof(_WAVEHDR),
                )
        self._winmm.waveOutClose(self._hwo)
        self._hwo = ctypes.c_void_p(0)
        self._buffers.clear()
        self._headers.clear()
        if self._event:
            self._kernel32.CloseHandle(self._event)
            self._event = None


class _FFplayPipeOutput:
    """Cross-platform fallback audio output streaming raw s16le PCM to ffplay stdin."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        block_frames: int = BLOCK_FRAMES,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_frames = block_frames
        self._proc: subprocess.Popen | None = None
        self._wake_event = threading.Event()

    @property
    def queued_buffers(self) -> int:
        return 1 if (self._proc is not None and self._proc.poll() is None) else 0

    def open(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        if shutil.which("ffplay") is None:
            return False
        cmd = [
            "ffplay",
            "-nodisp",
            "-loglevel", "quiet",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-probesize", "32",
            "-analyzeduration", "0",
            "-f", "s16le",
            "-ar", str(self.sample_rate),
            "-ch_layout", "stereo" if self.channels == 2 else "mono",
            "-i", "pipe:0",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except OSError:
            self._proc = None
            return False

    def write_available(self, fill_fn) -> bool:
        if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
            return False
        pcm = fill_fn()
        if pcm is None:
            return False
        try:
            self._proc.stdin.write(pcm)
            self._proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            self.close()
            return False

    def wait(self, timeout_ms: int = 20) -> None:
        self._wake_event.wait(timeout_ms / 1000.0)
        self._wake_event.clear()

    def wake(self) -> None:
        self._wake_event.set()

    def reset(self) -> None:
        self.close()

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            if proc.poll() is None:
                proc.terminate()


def _create_default_output():
    if sys.platform == "win32":
        return _WinMMOutput()
    return _FFplayPipeOutput()


# ---------------------------------------------------------------------------
# Real-time Software Mixer
# ---------------------------------------------------------------------------

class WindowAudioMixer:
    """
    Software audio mixer bound to a Scene's preview window.

    Can be driven either by its background audio thread (in live window playback) or
    synchronously via `mix_block(t_start, n_frames)` (for deterministic unit tests).
    """

    def __init__(
        self,
        scene: Scene,
        sample_rate: int = SAMPLE_RATE,
        block_frames: int = BLOCK_FRAMES,
        enable_output: bool = True,
    ):
        self.scene = scene
        self.sample_rate = sample_rate
        self.block_frames = block_frames
        self._enable_output = enable_output

        self._lock = threading.RLock()
        self._entries: list[_ClipEntry] = []
        self._playing = False
        self._closed = False
        self._reset_requested = False
        self._playhead = 0.0
        self._output = None
        self._thread: threading.Thread | None = None

    @property
    def is_playing(self) -> bool:
        return self._playing and not self._closed

    @property
    def clips(self) -> list[SoundClip]:
        with self._lock:
            return [e.clip for e in self._entries if not e.removed]

    def has_clips(self) -> bool:
        with self._lock:
            return any(not e.removed for e in self._entries)

    def add_clip(
        self,
        clip: SoundClip,
        gain_to_background: float | None = None,
        start_playback: bool = True,
    ) -> _MixerClipHandle:
        """Register a SoundClip for real-time mixing and return a process-like handle."""
        seg = clip.edited()
        samples = _segment_to_stereo_float32(seg, self.sample_rate) if seg is not None else np.zeros((0, CHANNELS), dtype=np.float32)
        entry = _ClipEntry(clip, samples, gain_to_background=gain_to_background)
        with self._lock:
            self._entries.append(entry)
            self._recompute_envelopes_locked()
            if start_playback and not self._playing and not self._closed:
                self._playhead = float(self.scene.get_time())
                self._playing = True
                self._ensure_thread_locked()
        return _MixerClipHandle(self, entry)

    def mark_dirty(self, clip: SoundClip) -> None:
        """Called by SoundClip when set_gain, stop, process, etc. mutate it."""
        with self._lock:
            for entry in self._entries:
                if entry.clip is clip and not entry.removed:
                    if len(clip.edits) != entry.edits_count:
                        seg = clip.edited()
                        entry.samples = (
                            _segment_to_stereo_float32(seg, self.sample_rate)
                            if seg is not None
                            else np.zeros((0, CHANNELS), dtype=np.float32)
                        )
                        entry.edits_count = len(clip.edits)
                    break
            self._recompute_envelopes_locked()

    def remove_entry(self, entry: _ClipEntry) -> None:
        with self._lock:
            entry.removed = True
            self._recompute_envelopes_locked()

    def truncate(self, count: int) -> None:
        """Keep only the first `count` clip entries (for timeline.erase_future)."""
        with self._lock:
            del self._entries[count:]
            self._recompute_envelopes_locked()

    def finalize_open_loops(self, scene_time: float) -> None:
        """
        Once construct() finishes, cap any loop=True clip without an explicit stop()
        at `scene_time` so it stops cleanly and its fade_out is known for timeline replay.
        """
        with self._lock:
            changed = False
            for entry in self._entries:
                if entry.removed:
                    continue
                clip = entry.clip
                if clip.loops_until_end and clip.loop_until is None:
                    clip.loop_until = max(0.0, scene_time - clip.scene_start)
                    changed = True
            if changed:
                self._recompute_envelopes_locked()

    def _recompute_envelopes_locked(self) -> None:
        voices = [
            e.clip for e in self._entries
            if not e.removed and e.clip.voice and not e.clip.is_null
        ]
        for entry in self._entries:
            if entry.removed:
                continue
            clip = entry.clip
            duck = duck_keys_for(clip, voices) if clip.duck_gain is not None else []
            entry.duck_keys = duck
            entry.combined_keys = combine_gain_keys(clip.gain_keys, duck)

    # Playback control

    def _buffered_seconds_locked(self) -> float:
        if self._output is None:
            return 0.0
        return self._output.queued_buffers * (self.block_frames / self.sample_rate)

    def play_from(self, scene_time: float) -> None:
        """Start or seek playback to `scene_time` immediately."""
        with self._lock:
            if self._closed:
                return
            self._playhead = float(scene_time)
            self._playing = True
            self._reset_requested = True
            self._ensure_thread_locked()
            if self._output is not None:
                self._output.wake()

    def sync_clock(self, scene_time: float) -> None:
        """
        Keep the mixer aligned when the scene clock jumps forward, without ever jumping
        audio backwards or resetting the hardware stream during heavy execution.
        """
        with self._lock:
            if not self._playing or self._closed or self._output is None:
                return
            buffered = self._buffered_seconds_locked()
            heard_time = self._playhead - buffered
            if scene_time - heard_time > DRIFT_TOLERANCE:
                self._playhead = float(scene_time) + buffered

    def stop(self) -> None:
        """Pause playback and flush queued audio buffers immediately."""
        with self._lock:
            self._playing = False
            self._reset_requested = True
            if self._output is not None:
                self._output.wake()

    def close(self) -> None:
        """Shut down the background audio thread and release the audio device."""
        with self._lock:
            self._playing = False
            self._closed = True
            output = self._output
            thread = self._thread
        if output is not None:
            output.wake()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=0.5)
        if output is not None:
            output.close()
        with self._lock:
            self._output = None
            self._thread = None

    def _ensure_thread_locked(self) -> None:
        if not self._enable_output or self._closed:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._audio_loop,
            name="manimgl-window-audio",
            daemon=True,
        )
        self._thread.start()

    def _audio_loop(self) -> None:
        if sys.platform == "win32":
            try:
                k32 = ctypes.windll.kernel32
                k32.GetCurrentThread.restype = ctypes.c_void_p
                k32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
                k32.SetThreadPriority.restype = ctypes.c_int
                # THREAD_PRIORITY_HIGHEST (2) so heavy 3D/OpenGL frames don't starve audio
                k32.SetThreadPriority(k32.GetCurrentThread(), 2)
            except Exception:
                pass
        output = _create_default_output()
        if not output.open():
            return
        with self._lock:
            if self._closed:
                output.close()
                return
            self._output = output

        try:
            while True:
                with self._lock:
                    if self._closed:
                        break
                    playing = self._playing
                    do_reset = self._reset_requested
                    self._reset_requested = False

                if do_reset:
                    output.reset()

                if not playing:
                    output.wait(25)
                    continue

                if not output.open():
                    time.sleep(0.025)
                    continue

                def _next_block() -> bytes | None:
                    with self._lock:
                        if not self._playing or self._closed:
                            return None
                        t0 = self._playhead
                        self._playhead += self.block_frames / self.sample_rate
                        block = self._mix_block_locked(t0, self.block_frames)
                    out = np.clip(block, -1.0, 1.0)
                    return np.round(out * 32767.0).astype(np.int16).tobytes()

                wrote = output.write_available(_next_block)
                if not wrote:
                    output.wait(15)
        finally:
            output.close()
            with self._lock:
                if self._output is output:
                    self._output = None

    # Core mixing math (mirrors SoundClip.processed + SceneFileWriter.add_audio_segment)

    def mix_block(self, t_start: float, n_frames: int) -> np.ndarray:
        """
        Render `n_frames` stereo float32 samples starting at `t_start` on the scene clock.
        """
        with self._lock:
            return self._mix_block_locked(t_start, n_frames)

    def _mix_block_locked(self, t_start: float, n_frames: int) -> np.ndarray:
        mix = np.zeros((n_frames, CHANNELS), dtype=np.float64)
        if not self._entries or n_frames <= 0:
            return mix.astype(np.float32)

        rate = float(self.sample_rate)
        t = t_start + np.arange(n_frames, dtype=np.float64) / rate

        for entry in self._entries:
            if entry.removed:
                continue
            samples = entry.samples
            n_src = len(samples)
            if n_src == 0:
                continue

            clip = entry.clip
            src_len = n_src / rate
            ct = t - clip.scene_start
            if ct[-1] < 0.0:
                continue

            # Determine clip end time (mirrors SoundClip.full_length / processed)
            if clip.loop is True:
                if clip.stop_at is not None:
                    full_len = max(clip.stop_at, src_len)
                    end_t = clip.stop_at
                elif clip.loop_until is not None:
                    full_len = max(clip.loop_until, 0.0)
                    end_t = full_len
                else:
                    full_len = np.inf
                    end_t = np.inf
            elif clip.loop:
                full_len = src_len * clip.loop
                end_t = min(full_len, clip.stop_at) if clip.stop_at is not None else full_len
            else:
                full_len = src_len
                end_t = min(full_len, clip.stop_at) if clip.stop_at is not None else full_len

            if ct[0] >= end_t:
                continue

            active = (ct >= 0.0) & (ct < end_t)
            if not active.any():
                continue

            ct_a = ct[active]
            idx = np.floor(ct_a * rate).astype(np.int64)
            if clip.loop:
                idx = idx % n_src
            else:
                idx = np.clip(idx, 0, n_src - 1)
            chunk = samples[idx].astype(np.float64, copy=False)

            # Determine fade_out (mirrors SoundClip.processed)
            fade_out = clip.fade_out
            if clip.stop_at is not None and clip.stop_at <= full_len:
                fade_out = clip.stop_fade
            elif clip.loops_until_end and clip.loop_until is None:
                fade_out = 0.0

            keys = entry.combined_keys
            if keys or clip.fade_in > 0.0 or (fade_out > 0.0 and np.isfinite(end_t)):
                scale = np.ones(len(ct_a), dtype=np.float64)
                if keys:
                    times = np.array([k[0] for k in keys], dtype=np.float64)
                    gains = np.array([k[1] for k in keys], dtype=np.float64)
                    for i in range(1, len(times)):
                        if times[i] <= times[i - 1]:
                            times[i] = np.nextafter(times[i - 1], np.inf)
                    db = np.interp(ct_a, times, gains)
                    db[ct_a < times[0]] = 0.0
                    db = np.maximum(db, SILENT_DB)
                    scale *= 10.0 ** (db / 20.0)
                if clip.fade_in > 0.0:
                    scale *= np.clip(ct_a / clip.fade_in, 0.0, 1.0)
                if fade_out > 0.0 and np.isfinite(end_t):
                    scale *= np.clip((end_t - ct_a) / fade_out, 0.0, 1.0)
                chunk = chunk * scale[:, None]

            if entry.gain_to_background is not None:
                mix[active] *= 10.0 ** (entry.gain_to_background / 20.0)
            mix[active] += chunk

        return mix.astype(np.float32)
