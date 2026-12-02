"""Browser audio backend using HTMLAudioElement/Web APIs.

Audio is aligned to the scene clock by pausing whichever side is ahead. Active
audio is never hard-seeked to correct drift; its media clock is allowed to catch
up while scene rendering is held, or audio is paused while the scene catches up.

Supports all SoundClip parameters and live mutations: gain, gain_to_background,
fade_in, fade_out, voice + duck, loop (True / int), set_gain, fade_to, stop,
and simultaneous overlapping playback of multiple sounds (including the same file).
"""
from __future__ import annotations

import math
import os

from manimlib.scene.sound_clip import (
    SILENT_DB,
    combine_gain_keys,
    duck_keys_for,
    gain_at,
)

try:
    from js import document, window
except ImportError:
    document = None
    window = None


def _clip_bounds(clip, src_len: float | None) -> tuple[float, float]:
    """Return (full_len, end_t) in clip-local seconds, mirroring SoundClip.processed()."""
    if clip is None:
        d = src_len if (src_len is not None and src_len > 0) else math.inf
        return d, d

    if clip.loop is True:
        if clip.stop_at is not None:
            full_len = max(clip.stop_at, src_len or 0.0)
            end_t = clip.stop_at
        elif clip.loop_until is not None:
            full_len = max(clip.loop_until, 0.0)
            end_t = full_len
        else:
            full_len = math.inf
            end_t = math.inf
    elif clip.loop:
        if src_len is not None and src_len > 0:
            full_len = src_len * clip.loop
        else:
            full_len = math.inf
        end_t = min(full_len, clip.stop_at) if clip.stop_at is not None else full_len
    else:
        full_len = src_len if (src_len is not None and src_len > 0) else math.inf
        end_t = min(full_len, clip.stop_at) if clip.stop_at is not None else full_len
    return full_len, end_t


class BrowserAudio:
    DRIFT_TOLERANCE = 0.25

    def __init__(self) -> None:
        # Keyed by per-event player key (or sound_file for manual play/preload)
        self._players: dict[str, object] = {}
        self._sources: dict[str, str] = {}
        self._last_scene_time: float | None = None

    @property
    def is_playing(self) -> bool:
        for audio in self._players.values():
            if not bool(getattr(audio, "paused", True)) and not bool(getattr(audio, "ended", False)):
                return True
        return False

    def _url(self, sound_file: str) -> str:
        if sound_file in self._sources:
            return self._sources[sound_file]

        # Browser assets live in Pyodide's MEMFS, not at an HTTP URL.
        from manimlib.utils.sounds import get_full_sound_file_path
        from js import Blob, URL, Uint8Array

        path = get_full_sound_file_path(sound_file)
        mime_types = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
            ".aac": "audio/aac",
            ".flac": "audio/flac",
        }
        mime = mime_types.get(
            os.path.splitext(str(path))[1].lower(),
            "application/octet-stream",
        )
        with open(path, "rb") as file:
            data = file.read()
        buffer = Uint8Array.new(len(data))
        buffer.assign(data)
        blob = Blob.new([buffer], {"type": mime})
        url = str(URL.createObjectURL(blob))
        self._sources[sound_file] = url
        return url

    def register_wav(self, key: str, data: bytes) -> None:
        """Makes a sound held in memory, as WAV bytes, playable under `key`"""
        if key not in self._sources:
            from js import Blob, URL, Uint8Array
            buffer = Uint8Array.new(len(data))
            buffer.assign(data)
            blob = Blob.new([buffer], {"type": "audio/wav"})
            self._sources[key] = str(URL.createObjectURL(blob))
        self.register(key)

    def _create_player(self, sound_file: str):
        audio = document.createElement("audio")
        audio.preload = "auto"
        audio.src = self._url(sound_file)
        audio.load()
        try:
            attach_for_recording = getattr(
                window, "__manimAttachAudioForRecording", None
            )
            if attach_for_recording is not None:
                attach_for_recording(audio)
        except Exception:
            # Audio must still work if the editor has no recorder integration.
            pass
        return audio

    def register(self, sound_file: str) -> None:
        # Ensure blob URL is cached; preload a default player if none exists yet.
        self._url(sound_file)
        if sound_file not in self._players:
            self._players[sound_file] = self._create_player(sound_file)

    def _player_key(self, event_index: int, sound_file: str) -> str:
        return f"ev:{event_index}:{sound_file}"

    def _get(self, sound_file: str, player_key: str | None = None):
        key = sound_file if player_key is None else player_key
        if key in self._players:
            return self._players[key]
        # Reuse the preloaded player for the first event of this sound_file if unused
        if player_key is not None and sound_file in self._players:
            preloaded = self._players.pop(sound_file)
            self._players[key] = preloaded
            return preloaded
        audio = self._create_player(sound_file)
        self._players[key] = audio
        return audio

    @staticmethod
    def _audio_duration(audio) -> float | None:
        try:
            d = float(audio.duration)
        except (TypeError, ValueError):
            return None
        if math.isfinite(d) and d > 0.0:
            return d
        return None

    @staticmethod
    def _mark_play_rejected(audio, error) -> None:
        """Remember when browser policy prevents an audio element from playing."""
        setattr(audio, "manimPlayRejected", True)

    @staticmethod
    def _play_at(audio, offset: float) -> None:
        """Start a newly activated scene sound at its one-time start offset."""
        audio.currentTime = max(0.0, float(offset))
        audio.playbackRate = 1.0
        setattr(audio, "manimPlayRejected", False)
        promise = audio.play()
        if promise is not None:
            promise.catch(lambda error: BrowserAudio._mark_play_rejected(audio, error))

    @staticmethod
    def _resume(audio) -> None:
        """Resume an audio element without changing its current media position."""
        if bool(audio.ended):
            return
        setattr(audio, "manimPlayRejected", False)
        promise = audio.play()
        if promise is not None:
            promise.catch(lambda error: BrowserAudio._mark_play_rejected(audio, error))

    @staticmethod
    def _sync_paused(audio) -> bool:
        return bool(getattr(audio, "manimSyncPaused", False))

    @staticmethod
    def _set_sync_paused(audio, value: bool) -> None:
        setattr(audio, "manimSyncPaused", bool(value))

    def _reset(self) -> None:
        for audio in self._players.values():
            audio.pause()
            audio.playbackRate = 1.0
            audio.currentTime = 0.0
            audio.loop = False
            self._set_sync_paused(audio, False)
            setattr(audio, "manimPlayRejected", False)
            setattr(audio, "manimEventKey", "")

    @staticmethod
    def _clip_for(clips, index: int):
        if clips is None or index >= len(clips):
            return None
        return clips[index]

    def _apply_volumes(self, scene_time: float, events, clips=None) -> None:
        """Apply gain, fades, set_gain/fade_to, ducking, and gain_to_background."""
        if not clips:
            return

        # Populate source lengths from loaded HTMLAudioElements so duck_keys_for works for mp3/ogg too
        bounds: list[tuple[float, float, float | None]] = []
        voices = []
        for i, (event_time, sound_file, _duration) in enumerate(events):
            clip = self._clip_for(clips, i)
            audio = (
                self._players.get(self._player_key(i, sound_file))
                or self._players.get(sound_file)
            )
            src_len = self._audio_duration(audio) if audio is not None else None
            if clip is not None:
                if src_len is not None and getattr(clip, "_source_length", None) is None:
                    clip._source_length = src_len
                elif src_len is None and getattr(clip, "_source_length", None) is not None:
                    src_len = clip._source_length
                elif src_len is None and hasattr(clip.source, "duration"):
                    src_len = float(clip.source.duration)
                    clip._source_length = src_len
                if clip.voice and src_len is not None:
                    voices.append(clip)
            full_len, end_t = _clip_bounds(clip, src_len)
            bounds.append((full_len, end_t, src_len))

        for i, (event_time, sound_file, _duration) in enumerate(events):
            clip = self._clip_for(clips, i)
            if clip is None:
                continue
            audio = self._players.get(self._player_key(i, sound_file))
            if audio is None:
                continue
            ct = float(scene_time) - float(event_time)
            full_len, end_t, _src_len = bounds[i]
            if ct < 0.0 or ct >= end_t:
                continue

            # Base gain (Sound objects already baked gain into their WAV bytes)
            base_db = 0.0 if getattr(clip, "browser_gain_baked", False) else float(getattr(clip, "browser_gain", 0.0))
            duck_keys = duck_keys_for(clip, voices) if clip.duck_gain is not None else []
            keys = combine_gain_keys(clip.gain_keys, duck_keys)
            db = base_db + gain_at(keys, ct)

            # Apply gain_to_background from any later currently-active clip
            for j in range(i + 1, len(events)):
                later_clip = self._clip_for(clips, j)
                if later_clip is None:
                    continue
                g_bg = getattr(later_clip, "browser_gain_to_background", None)
                if g_bg is None:
                    continue
                later_ct = float(scene_time) - float(events[j][0])
                _later_full, later_end, _ = bounds[j]
                if 0.0 <= later_ct < later_end:
                    db += float(g_bg)

            scale = 0.0 if db <= SILENT_DB else 10.0 ** (db / 20.0)

            if clip.fade_in > 0.0:
                scale *= min(max(ct / clip.fade_in, 0.0), 1.0)

            fade_out = clip.fade_out
            if clip.stop_at is not None and (clip.loop is True or clip.stop_at <= full_len):
                fade_out = clip.stop_fade
            elif clip.loops_until_end and clip.loop_until is None:
                fade_out = 0.0
            if fade_out > 0.0 and math.isfinite(end_t):
                scale *= min(max((end_t - ct) / fade_out, 0.0), 1.0)

            audio.volume = min(max(scale, 0.0), 1.0)

    def _start_active(self, scene_time: float, events, clips=None) -> None:
        for event_index, (event_time, sound_file, _duration) in enumerate(events):
            offset = float(scene_time) - float(event_time)
            if offset < 0.0:
                continue

            clip = self._clip_for(clips, event_index)
            player_key = self._player_key(event_index, sound_file)
            audio = self._get(sound_file, player_key=player_key)
            src_len = self._audio_duration(audio)
            if clip is not None and src_len is not None and getattr(clip, "_source_length", None) is None:
                clip._source_length = src_len

            _full_len, end_t = _clip_bounds(clip, src_len)
            should_loop = bool(clip is not None and (clip.loop is True or (isinstance(clip.loop, int) and clip.loop > 1)))
            audio.loop = should_loop

            if offset >= end_t:
                if not bool(audio.paused):
                    audio.pause()
                continue

            # A player is positioned once when its scene event becomes active.
            # Repeated sync calls must not reset currentTime: that used to cut
            # speech and made the sound jump whenever the scene clock drifted.
            event_key = f"{event_index}:{float(event_time):.9f}:{sound_file}"
            active_key = str(getattr(audio, "manimEventKey", ""))
            if not should_loop and bool(audio.ended) and active_key == event_key:
                continue
            if active_key != event_key:
                audio.pause()
                setattr(audio, "manimEventKey", event_key)
                self._set_sync_paused(audio, False)
                start_offset = (offset % src_len) if (should_loop and src_len is not None and src_len > 0) else offset
                self._play_at(audio, start_offset)
            elif self._sync_paused(audio):
                # can_advance_scene() resumes this player when the scene catches
                # up to its media clock. Do not start it here and defeat the gate.
                continue
            elif bool(audio.paused):
                # Resume an unexpectedly paused, still-active element in place.
                self._resume(audio)

        self._apply_volumes(scene_time, events, clips)

    def can_advance_scene(
        self,
        scene_time: float,
        proposed_time: float,
        events,
        clips=None,
    ) -> bool:
        """
        Keep active browser audio started and aligned when the scene clock jumps forward,
        without ever pausing or rewinding audio during heavy frames (mirroring WindowAudioMixer).
        """
        scene_time = float(scene_time)
        proposed_time = float(proposed_time)
        self._start_active(scene_time, events, clips)
        tolerance = self.DRIFT_TOLERANCE

        for event_index, (event_time, sound_file, _duration) in enumerate(events):
            event_time = float(event_time)
            if proposed_time < event_time:
                continue

            player_key = self._player_key(event_index, sound_file)
            audio = self._players.get(player_key)
            if audio is None or bool(audio.ended):
                continue

            if bool(getattr(audio, "manimPlayRejected", False)):
                continue

            event_key = f"{event_index}:{event_time:.9f}:{sound_file}"
            if str(getattr(audio, "manimEventKey", "")) != event_key:
                continue

            media_duration = self._audio_duration(audio)
            try:
                media_time = float(audio.currentTime)
            except (TypeError, ValueError):
                continue

            clip = self._clip_for(clips, event_index)
            _full_len, end_t = _clip_bounds(clip, media_duration)
            offset = proposed_time - event_time
            if offset >= end_t:
                if not bool(audio.paused):
                    audio.pause()
                continue

            # Clear any legacy sync-pause state so audio never stays stuck paused
            if self._sync_paused(audio):
                self._set_sync_paused(audio, False)
                if bool(audio.paused):
                    self._resume(audio)

            # Only catch up forward if the scene clock jumped significantly ahead of audio
            # (e.g. tab hidden or skipped frames). Never pause or jump backwards on heavy frames.
            if clip is not None and clip.loop and media_duration is not None and media_duration > 0:
                expected = offset % media_duration
                forward_gap = (expected - media_time) % media_duration
                if tolerance < forward_gap < media_duration - tolerance:
                    audio.currentTime = expected
            else:
                if offset - media_time > tolerance:
                    audio.currentTime = offset

            if bool(audio.paused):
                self._resume(audio)

        return True

    def play(self, sound_file: str, offset: float = 0.0) -> None:
        audio = self._get(sound_file)
        audio.pause()
        setattr(audio, "manimEventKey", "manual")
        self._set_sync_paused(audio, False)
        self._play_at(audio, offset)

    def seek(self, scene_time: float, events, clips=None) -> None:
        """Explicitly reset audio for a user-requested timeline reposition."""
        self._reset()
        self._start_active(float(scene_time), events, clips)
        self._last_scene_time = float(scene_time)

    def sync(self, scene_time: float, events, clips=None) -> None:
        """Activate scene sounds and update envelopes without resetting active playback."""
        scene_time = float(scene_time)
        self._start_active(scene_time, events, clips)
        self._last_scene_time = scene_time

    def stop_all(self) -> None:
        self._reset()
        self._last_scene_time = None


browser_audio = BrowserAudio()
