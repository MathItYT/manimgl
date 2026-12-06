from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Media & Shaders'

from collections import OrderedDict
from fractions import Fraction
import asyncio
import atexit
import os
import platform
import tempfile
if __import__('sys').platform != 'emscripten':
    import threading
    import av
else:
    threading = None
    av = None
import numpy as np
from PIL import Image

from manimlib.constants import FRAME_HEIGHT, FRAME_WIDTH
from manimlib.event_handler import EVENT_DISPATCHER
from manimlib.mobject.types.image_mobject import ImageMobject
from manimlib.renderer.gpu import Gpu
from manimlib.renderer.texture import BrowserVideoTexture
from manimlib.renderer.texture import LayeredPixels
from manimlib.renderer.texture import Texture
from manimlib.renderer.texture import stack_view
from manimlib.renderer.uniform_block import COMMON_UNIFORMS
from manimlib.renderer.uniform_block import uniform_block_dtype
from manimlib.utils.images import get_full_video_path
from manimlib.utils.rate_functions import linear
from manimlib.typing import Duration, UnsignedFloat, UnsignedInt
from manimlib.typing import init_redirect

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import SceneClass, VideoPath
    from typing import Self, Tuple
    from manimlib.scene.scene import Scene


_TEMP_AUDIO_FILES: list[str] = []

# Which embedded scene a worker thread is running the construct of, so that a scene stepped
# from there knows which one it is shown by, see SceneVideoSource.capture_frame
_STEPPING_SOURCE = threading.local() if threading is not None else None


def _audio_goes_nowhere(scene) -> bool:
    """
    Whether sound added to this scene's own track can never be heard. A scene embedded in
    another keeps a track only so that a render without a window can mix it into the track
    of the scene showing it, and so on up. Once the outermost of them is shown in a window,
    sound is played live as it happens instead, see SceneVideoSource.flush_sound_events, and
    nothing ever reads those tracks, so mixing into them, which copies the whole track for
    every sound, is only time taken out of the frame.
    """
    source = getattr(scene, "_scene_video_source", None)
    return source is not None and source.heard_live()


def _cleanup_temp_audio_files() -> None:
    for path in _TEMP_AUDIO_FILES:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass


atexit.register(_cleanup_temp_audio_files)


def _export_audio_segment_wav(segment) -> str:
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="manimgl_vid_audio_")
    os.close(fd)
    segment.export(path, format="wav")
    _TEMP_AUDIO_FILES.append(path)
    return path


def _scale_audio_segment_speed(segment, speed: float):
    if segment is None:
        return None
    speed = float(speed)
    if speed == 0.0:
        return None
    if speed < 0.0:
        segment = segment.reverse()
        speed = abs(speed)
    if abs(speed - 1.0) < 1e-6:
        return segment
    new_rate = max(1, int(round(segment.frame_rate * speed)))
    return (
        segment._spawn(segment.raw_data, overrides={"frame_rate": new_rate})
        .set_frame_rate(segment.frame_rate)
    )


def _add_tracked_sound(
    scene,
    sound_file: str,
    time_offset: float,
    gain: float | None,
    gain_to_background: float | None,
    tracked_fw_events: list,
    tracked_processes: list,
) -> None:
    prev_proc_len = len(getattr(scene, "_active_sound_processes", []))
    prev_ev_len = len(getattr(getattr(scene, "file_writer", None), "audio_events", []))
    scene.add_sound(
        sound_file,
        time_offset=time_offset,
        gain=gain,
        gain_to_background=gain_to_background,
    )
    if scene.window is not None:
        procs = getattr(scene, "_active_sound_processes", [])
        if len(procs) > prev_proc_len:
            tracked_processes.append(procs[-1])
    else:
        evs = getattr(getattr(scene, "file_writer", None), "audio_events", [])
        if len(evs) > prev_ev_len:
            tracked_fw_events.extend(evs[prev_ev_len:])


def _stop_video_audio_in_scene(
    scene,
    tracked_fw_events: list,
    tracked_processes: list,
) -> None:
    if scene.window is not None:
        for proc in tracked_processes:
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        return

    fw = getattr(scene, "file_writer", None)
    if fw is None or not hasattr(fw, "audio_events") or not tracked_fw_events:
        return

    cutoff = scene.get_time()
    tracked_ids = {id(ev) for ev in tracked_fw_events}
    new_events = []
    changed = False
    for ev in fw.audio_events:
        if id(ev) not in tracked_ids:
            new_events.append(ev)
            continue
        ev_time, seg, gain_bg = ev
        if ev_time >= cutoff - 1e-6:
            changed = True
            continue
        elapsed_ms = int(round((cutoff - ev_time) * 1000))
        if elapsed_ms < len(seg):
            new_events.append((ev_time, seg[:elapsed_ms], gain_bg))
            changed = True
        else:
            new_events.append(ev)

    if not changed:
        return

    fw.audio_events = new_events
    fw.includes_sound = False
    if hasattr(fw, "create_audio_segment"):
        fw.create_audio_segment()
    for ev_time, seg, gain_bg in fw.audio_events:
        fw.add_audio_segment(seg, ev_time - fw.audio_time_offset, gain_bg)


def _scale_audio_segment_by_envelope(seg, ev_time: float, envelope: list[tuple[float, float]]):
    if not envelope:
        return seg
    n_frames = int(seg.frame_count())
    if n_frames <= 0:
        return seg

    # Collapse duplicate timestamps so the latest value at any timestamp wins
    merged: list[tuple[float, float]] = []
    for t, v in envelope:
        t = float(t)
        v = float(np.clip(v, 0.0, 1.0))
        if merged and abs(t - merged[-1][0]) < 1e-6:
            merged[-1] = (t, v)
        else:
            merged.append((t, v))

    if not merged:
        return seg

    env_t = np.array([p[0] for p in merged], dtype=np.float64)
    env_v = np.array([p[1] for p in merged], dtype=np.float64)
    if np.allclose(env_v, 1.0):
        return seg

    samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
    samples = samples.reshape((n_frames, seg.channels))
    sample_times = ev_time + np.arange(n_frames, dtype=np.float64) / float(seg.frame_rate)
    gains = np.interp(sample_times, env_t, env_v, left=env_v[0], right=env_v[-1])
    samples *= gains[:, None]

    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(seg.sample_width, np.int16)
    info = np.iinfo(dtype)
    scaled = np.clip(np.rint(samples), info.min, info.max).astype(dtype)
    return seg._spawn(scaled.tobytes())


def _apply_all_opacity_envelopes_to_file_writer(fw) -> None:
    entries = getattr(fw, "_video_audio_envelopes", None)
    if not entries or not hasattr(fw, "audio_events"):
        return

    for mob in entries:
        if getattr(mob, "is_scene", False) and getattr(mob, "_scene_source", None) is not None:
            mob._scene_source.commit_headless_audio_runs(fw.scene, cutoff_at_sink=False)

    event_map: dict[int, list[tuple[float, float]]] = {}
    for mob in entries:
        if not getattr(mob, "_sync_volume_with_opacity", False):
            continue
        envelope = getattr(mob, "_audio_opacity_envelope", None)
        if not envelope:
            continue
        tracked = (
            mob._scene_source._tracked_fw_events
            if mob.is_scene
            else mob._audio_tracked_fw_events
        )
        for ev in tracked:
            event_map[id(ev)] = envelope

    if not event_map:
        return

    new_events = []
    for ev in fw.audio_events:
        env = event_map.get(id(ev))
        if env is None:
            new_events.append(ev)
        else:
            ev_time, seg, gain_bg = ev
            new_events.append((ev_time, _scale_audio_segment_by_envelope(seg, ev_time, env), gain_bg))

    fw.audio_events = new_events
    fw.includes_sound = False
    if hasattr(fw, "create_audio_segment"):
        fw.create_audio_segment()
    for ev_time, seg, gain_bg in fw.audio_events:
        fw.add_audio_segment(seg, ev_time - fw.audio_time_offset, gain_bg)


def _register_file_writer_envelope_hook(scene, mob) -> None:
    fw = getattr(scene, "file_writer", None)
    if fw is None:
        return
    if not hasattr(fw, "_video_audio_envelopes"):
        fw._video_audio_envelopes = []
    if mob not in fw._video_audio_envelopes:
        fw._video_audio_envelopes.append(mob)
    if not getattr(fw, "_video_audio_envelope_hooked", False) and hasattr(fw, "add_sound_to_video"):
        orig_add_sound_to_video = fw.add_sound_to_video

        def hooked_add_sound_to_video():
            _apply_all_opacity_envelopes_to_file_writer(fw)
            return orig_add_sound_to_video()

        fw.add_sound_to_video = hooked_add_sound_to_video
        fw._video_audio_envelope_hooked = True


# How many decoded frames one source keeps, where it has not read the whole video in
DEFAULT_CACHE_SIZE: int = 32

# Up to how many bytes of decoded frames a video is preloaded, held whole both in memory
# and on the gpu rather than read a frame at a time.
PRELOAD_LIMIT: int = 64_000_000


# Default FFmpeg input format for live video devices.
DEFAULT_DEVICE_FORMATS: dict[str, str] = {
    "Linux": "v4l2",
    "Darwin": "avfoundation",
    "Windows": "dshow",
}

# FFmpeg's built-in vp8/vp9 decoders ignore WebM/Matroska alpha side-data
# (BlockAdditional / alpha_mode=1) and output opaque yuv420p. Using libvpx /
# libvpx-vp9 decodes the alpha plane into yuva420p when present.
ALPHA_CAPABLE_DECODERS: dict[str, str] = {
    "vp8": "libvpx",
    "vp9": "libvpx-vp9",
}


class VideoSource(object):
    """
    One video source.

    A source can either represent a normal video file or a live capture
    device.

    Normal files are decoded on demand and may optionally be preloaded.

    Live devices are decoded continuously on a background thread. The
    render thread never waits for the device to produce another frame:
    only the most recently decoded frame is exposed.
    """

    _sources: dict[tuple, VideoSource] = {}

    @classmethod
    async def create_browser(cls, path: str) -> VideoSource:
        """Create a browser-backed video source from an Emscripten file."""
        if __import__("sys").platform != "emscripten":
            raise RuntimeError("create_browser() is only available in Pyodide.")
        from js import Blob, URL, Uint8Array, document, Promise
        mime_types = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime", ".ogv": "video/ogg", ".m4v": "video/mp4"}
        mime = mime_types.get(os.path.splitext(str(path))[1].lower(), "application/octet-stream")
        with open(path, "rb") as file:
            data = file.read()
        buffer = Uint8Array.new(len(data))
        buffer.assign(data)
        blob = Blob.new([buffer], {"type": mime})
        url = URL.createObjectURL(blob)
        video = document.createElement("video")
        video.preload = "auto"
        video.muted = True
        video.playsInline = True
        video.src = url
        if video.readyState < 1:
            await Promise.new(lambda resolve, reject: video.addEventListener("loadedmetadata", resolve, {"once": True}))
        if video.readyState < 2:
            await Promise.new(lambda resolve, reject: video.addEventListener("loadeddata", resolve, {"once": True}))
        source = cls(str(path), preload=False, browser_video=video, browser_url=url)
        await source._load_browser_frame(0)
        return source
    @classmethod
    def get(
        cls,
        path: str,
        preload: bool | None = None,
        *,
        live: bool = False,
        device_format: str | None = None,
        device_options: dict | None = None,
    ) -> VideoSource:
        """
        Get a shared source.

        Multiple VideoMobjects referring to the same source share decoding.
        This is particularly important for live devices: only one capture
        thread is created for a given device configuration.
        """
        options = device_options or {}

        try:
            options_key = tuple(sorted(options.items()))
            hash(options_key)
        except (TypeError, ValueError):
            # Device options are normally strings, but don't require every
            # possible PyAV option value to be hashable.
            options_key = repr(sorted(options.items(), key=lambda item: item[0]))

        key = (
            str(path),
            bool(live),
            device_format,
            options_key,
        )

        source = cls._sources.get(key)

        if source is None:
            source = cls._sources[key] = cls(
                path,
                preload,
                live=live,
                device_format=device_format,
                device_options=device_options,
            )
        elif preload and not source.preloaded and not source.live:
            source.read_all()

        return source

    @classmethod
    def close_all(cls) -> None:
        """
        Stop every live source and close every underlying container.

        This is mainly useful when shutting down a renderer or test process.
        """
        for source in list(cls._sources.values()):
            source.close()

        cls._sources.clear()
        SceneVideoSource.close_all()

    def __deepcopy__(self, memo: dict) -> VideoSource:
        """
        Sources are shared rather than copied.
        """
        return self

    def __init__(
        self,
        path: str,
        preload: bool | None = None,
        *,
        live: bool = False,
        device_format: str | None = None,
        device_options: dict | None = None,
        browser_video=None,
        browser_url: str | None = None,
    ):
        self.path = str(path)
        self.live = live

        self.container = None
        self.stream = None
        self.codec_context = None
        self._premultiplied: bool | None = None
        self.browser_video = browser_video
        self.browser_url = browser_url
        self.browser_canvas = None
        self.browser_context = None
        self._browser_latest_task = None
        self._browser_requested_index = -1
        self._browser_playing = False
        self._browser_playback_speed = 1.0
        self._browser_media_time = 0.0
        self._browser_capture_task = None
        self._browser_last_captured_time = -1.0

        # ------------------------------------------------------------------
        # Live capture state
        # ------------------------------------------------------------------

        self._capture_thread = None
        self._capture_stop = None
        self._frame_lock = None

        # These synchronization primitives only exist for native live capture.
        # Browser video files do not use Python threads.
        if self.live:
            if threading is None:
                raise RuntimeError(
                    "Live VideoMobject capture is not available in Pyodide."
                )
            self._capture_stop = threading.Event()
            self._frame_lock = threading.Lock()

        # Only the newest frame is retained.
        #
        # This is intentionally NOT a queue. If the camera produces frames
        # faster than Manim renders them, old frames are discarded rather
        # than accumulating latency.
        self._latest_frame: np.ndarray | None = None
        self._latest_index: int = -1
        self._browser_gpu_texture = False

        self._capture_error: Exception | None = None
        self._closed = False

        # ------------------------------------------------------------------
        # File state
        # ------------------------------------------------------------------

        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.decoder = None
        self.next_index = 0

        self.all_frames: np.ndarray | None = None
        self.preloaded = False

        if self.live:
            self._init_live(
                device_format=device_format,
                device_options=device_options,
            )
        elif self.browser_video is not None:
            self._init_browser()
        else:
            self._init_file(preload)

    # ======================================================================
    # Normal video files
    # ======================================================================

    def _init_browser(self) -> None:
        """Initialize an HTMLVideoElement-backed browser video source."""
        self.width = int(self.browser_video.videoWidth)
        self.height = int(self.browser_video.videoHeight)
        if self.width <= 0 or self.height <= 0:
            raise RuntimeError(f"Browser video {self.path!r} has no intrinsic dimensions.")
        # HTMLVideoElement does not expose the source frame rate directly.
        # It is detected asynchronously from requestVideoFrameCallback().
        self.frame_rate = Fraction(30, 1)
        duration = float(self.browser_video.duration)
        if not np.isfinite(duration) or duration <= 0:
            raise RuntimeError(f"Browser video {self.path!r} has an invalid duration: {duration!r}.")
        self.duration = duration
        self.num_frames = max(1, round(duration * float(self.frame_rate)))
        self.all_frames = None
        self.preloaded = False
        from js import document
        self.browser_canvas = document.createElement("canvas")
        self.browser_canvas.width = self.width
        self.browser_canvas.height = self.height
        self.browser_context = self.browser_canvas.getContext("2d")
        self._latest_frame = None
        self._latest_index = -1

    async def _detect_browser_frame_rate(self) -> None:
        """Browser playback uses the HTMLVideoElement clock; FPS is not required."""
        return

    async def _load_browser_frame(self, index: int) -> None:
        """Seek the HTMLVideoElement for an explicit frame request."""
        index = int(max(0, index))
        target = min(
            index / float(self.frame_rate),
            max(0.0, self.duration - 1e-6),
        )
        video = self.browser_video

        if abs(float(video.currentTime) - target) > 1e-6:
            from js import Promise
            video.currentTime = target
            await Promise.new(
                lambda resolve, reject: video.addEventListener(
                    "seeked", resolve, {"once": True}
                )
            )

        self._latest_index = index
        if not self._browser_gpu_texture:
            self._capture_browser_frame(index)

    def _capture_browser_frame(self, index: int | None = None) -> None:
        """Copy the frame currently presented by the HTMLVideoElement."""
        self.browser_context.drawImage(
            self.browser_video, 0, 0, self.width, self.height
        )
        image_data = self.browser_context.getImageData(
            0, 0, self.width, self.height
        )
        pixels = np.frombuffer(
            bytes(image_data.data.to_py()),
            dtype=np.uint8,
        ).reshape(self.height, self.width, 4).copy()

        self._latest_index = (
            self._latest_index + 1
            if index is None
            else int(index)
        )
        self._latest_frame = pixels
        self._browser_media_time = float(self.browser_video.currentTime)
        self._browser_last_captured_time = self._browser_media_time

    async def _capture_browser_playback_frame(self) -> None:
        """Capture the frame currently presented by the playing HTML video."""
        try:
            self._capture_browser_frame()
        finally:
            self._browser_capture_task = None

    def update_browser_playback(self) -> None:
        """Schedule a capture when the HTML video clock advances."""
        if not self._browser_playing or self.browser_video is None:
            return

        current_time = float(self.browser_video.currentTime)
        if current_time <= self._browser_last_captured_time + 1e-6:
            return

        self._browser_media_time = current_time
        self._latest_index = min(
            round(current_time * float(self.frame_rate)),
            self.num_frames - 1,
        )

        if not self._browser_gpu_texture:
            task = self._browser_capture_task
            if task is not None and not task.done():
                return
            self._browser_capture_task = asyncio.create_task(
                self._capture_browser_playback_frame()
            )
        else:
            self._browser_last_captured_time = current_time

    def set_browser_playback_speed(self, playback_speed: float) -> None:
        """Update playback speed on the underlying HTMLVideoElement."""
        speed = float(playback_speed)
        self._browser_playback_speed = speed
        video = self.browser_video
        if video is None:
            return
        if speed > 0:
            video.playbackRate = speed
            if self._browser_playing:
                video.play()
        else:
            video.pause()

    def start_browser_playback(self, time: float = 0.0, playback_speed: float = 1.0) -> None:
        """Start the HTMLVideoElement clock used by interactive playback."""
        video = self.browser_video
        if video is None:
            return

        self._browser_playback_speed = float(playback_speed)
        video.currentTime = min(
            max(0.0, float(time)),
            max(0.0, self.duration - 1e-6),
        )

        if not self._browser_playing:
            self._browser_playing = True
            self._browser_last_captured_time = float(video.currentTime)
            self._latest_index = min(
                round(float(video.currentTime) * float(self.frame_rate)),
                self.num_frames - 1,
            )

        if self._browser_playback_speed > 0:
            video.playbackRate = self._browser_playback_speed
            video.play()
        else:
            video.pause()

    def stop_browser_playback(self) -> None:
        """Pause browser video playback."""
        if self.browser_video is not None:
            self.browser_video.pause()
        self._browser_playing = False
        task = self._browser_capture_task
        if task is not None and not task.done():
            task.cancel()
        self._browser_capture_task = None

    def request_frame(self, index: int) -> None:
        """Seek the browser video for an explicit frame request."""
        if self.browser_video is None:
            return

        self._browser_requested_index = int(max(0, index))

        async def seek_latest():
            await self._load_browser_frame(self._browser_requested_index)

        task = self._browser_latest_task
        if task is None or task.done():
            self._browser_latest_task = asyncio.create_task(
                seek_latest()
            )

    def _select_video_stream(self):
        """Select the main video stream, skipping attached poster pictures when possible."""
        streams = list(self.container.streams.video)
        if not streams:
            raise RuntimeError(f"No video stream was found in {self.path!r}.")
        for stream in streams:
            disposition = getattr(stream, "disposition", 0)
            try:
                is_attached_pic = bool(disposition & av.stream.Disposition.attached_pic)
            except Exception:
                is_attached_pic = False
            if not is_attached_pic:
                return stream
        return streams[0]

    def _create_alpha_codec_context(self):
        """
        Create an explicit libvpx/libvpx-vp9 decoder context when needed so
        transparent VP8/VP9 videos (.webm, .mov, .mkv) retain their alpha plane.
        """
        if av is None or self.stream is None:
            return None
        src_ctx = self.stream.codec_context
        codec_name = getattr(src_ctx, "name", None)
        alt_decoder = ALPHA_CAPABLE_DECODERS.get(codec_name)
        if alt_decoder is None:
            return None
        try:
            ctx = av.Codec(alt_decoder, "r").create()
            if src_ctx.extradata:
                ctx.extradata = src_ctx.extradata
            if src_ctx.width:
                ctx.width = src_ctx.width
            if src_ctx.height:
                ctx.height = src_ctx.height
            if self.stream.time_base:
                ctx.pkt_timebase = self.stream.time_base
            ctx.thread_type = "AUTO"
            ctx.open()
            return ctx
        except Exception:
            return None

    def _decode_stream(self):
        """
        Yield decoded frames from the video stream, using the alpha-capable
        codec context when present.
        """
        if self.codec_context is not None:
            try:
                self.codec_context.flush_buffers()
            except Exception:
                pass
            for packet in self.container.demux(self.stream):
                try:
                    frames = self.codec_context.decode(packet)
                except EOFError:
                    break
                except Exception as exc:
                    if av is not None and isinstance(exc, av.error.EOFError):
                        break
                    raise
                for frame in frames:
                    yield frame
        else:
            for frame in self.container.decode(self.stream):
                yield frame

    def _init_file(self, preload: bool | None) -> None:
        if av is None:
            raise RuntimeError(
                "VideoMobject file decoding via PyAV/FFmpeg is not available in Pyodide. "
                "Use a browser HTMLVideoElement-backed video source instead."
            )
        self.container = av.open(self.path)
        self.stream = self._select_video_stream()
        self.stream.thread_type = "AUTO"
        self.codec_context = self._create_alpha_codec_context()

        self.width = self.stream.codec_context.width
        self.height = self.stream.codec_context.height

        self.frame_rate = Fraction(
            self.stream.average_rate
            or self.stream.guessed_rate
            or 30
        )

        self.num_frames = self.get_num_frames()
        self.duration = float(self.num_frames / self.frame_rate)

        self.all_frames = None
        self.preloaded = False

        if preload is None:
            preload = self.fits_at_once()

        if preload:
            self.read_all()

    # ======================================================================
    # Live video devices
    # ======================================================================

    def _init_live(
        self,
        *,
        device_format: str | None,
        device_options: dict | None,
    ) -> None:
        """
        Initialize a live capture device.

        Opening the container itself happens here, but decoding does not.
        All blocking frame acquisition occurs exclusively on the capture
        thread.
        """
        if av is None or threading is None:
            raise RuntimeError("Live VideoMobject capture is native-only; browser capture must use MediaDevices.")
        if device_format is None:
            device_format = DEFAULT_DEVICE_FORMATS.get(
                platform.system()
            )

        if device_format is None:
            raise RuntimeError(
                "Could not determine the video-device format for "
                f"{platform.system()!r}. Specify device_format explicitly."
            )

        options = dict(device_options or {})

        self.container = av.open(
            self.path,
            format=device_format,
            options=options,
        )

        if not self.container.streams.video:
            self.container.close()
            raise RuntimeError(
                f"No video stream was found in device {self.path!r}."
            )

        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"

        self.width = self.stream.codec_context.width
        self.height = self.stream.codec_context.height

        self.frame_rate = Fraction(
            self.stream.average_rate
            or self.stream.guessed_rate
            or 30
        )

        # A live device has no meaningful finite frame count or duration.
        self.num_frames = 1
        self.duration = float("inf")

        # Live sources are never preloaded.
        self.all_frames = None
        self.preloaded = False

        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name=f"VideoSource[{self.path}]",
            daemon=True,
        )

        self._capture_thread.start()

        import time as _time
        deadline = _time.perf_counter() + 0.5
        while self.latest_index < 0 and self._capture_error is None and _time.perf_counter() < deadline:
            _time.sleep(0.005)

    def _capture_loop(self) -> None:
        """
        Continuously decode the live source.

        This is the only method allowed to consume the device decoder.

        The important property is that there is no synchronization with the
        render loop. If the camera blocks waiting for its next frame, only
        this thread blocks.
        """
        index = 0

        try:
            for frame in self.container.decode(self.stream):
                if self._capture_stop.is_set():
                    break

                pixels = self.to_rgba(frame)

                # The conversion above may be relatively expensive, so the
                # lock is deliberately acquired only after conversion.
                with self._frame_lock:
                    self._latest_frame = pixels
                    self._latest_index = index

                index += 1

        except Exception as exc:
            if not self._capture_stop.is_set():
                self._capture_error = exc

        finally:
            self.decoder = None

    @property
    def latest_index(self) -> int:
        """
        Index of the most recently decoded frame.

        Browser-backed sources do not use the native capture lock.
        """
        if self.browser_video is not None:
            return self._latest_index

        with self._frame_lock:
            return self._latest_index

    def get_latest_frame(self) -> np.ndarray:
        """
        Return the newest frame immediately.

        This function NEVER waits for the capture device.

        Before the first frame arrives, a transparent blank frame is returned.
        """
        if self.browser_video is not None:
            pixels = self._latest_frame
        else:
            with self._frame_lock:
                pixels = self._latest_frame

        if pixels is None:
            return self.blank_frame()

        return pixels

    @property
    def capture_error(self) -> Exception | None:
        """
        Exception raised by the capture thread, if any.
        """
        return self._capture_error

    def close(self) -> None:
        """
        Stop capture and close the underlying PyAV container.

        This method is safe to call more than once.
        """
        if self._closed:
            return

        self._closed = True
        if self._capture_stop is not None:
            self._capture_stop.set()

        if self._browser_latest_task is not None and not self._browser_latest_task.done():
            self._browser_latest_task.cancel()

        thread = self._capture_thread

        if thread is not None and thread.is_alive():
            thread.join(timeout=0.25)

        if self.container is not None:
            try:
                self.container.close()
            except Exception:
                pass
        if self.browser_url is not None:
            try:
                from js import URL
                URL.revokeObjectURL(self.browser_url)
            except Exception:
                pass
            self.browser_url = None
        self.container = None

    # ======================================================================
    # Common source API
    # ======================================================================

    def get_num_frames(self) -> int:
        """
        Determine the number of frames of a normal video file.
        """
        if self.stream.frames:
            return self.stream.frames

        if self.stream.duration and self.stream.time_base:
            seconds = float(
                self.stream.duration * self.stream.time_base
            )

            return max(
                1,
                round(seconds * float(self.frame_rate)),
            )

        if self.container.duration:
            seconds = self.container.duration / av.time_base

            return max(
                1,
                round(seconds * float(self.frame_rate)),
            )

        count = sum(
            1
            for _ in self._decode_stream()
        )
        self.container.seek(0, stream=self.stream)
        return max(1, count)

    def fits_at_once(self) -> bool:
        """
        Whether the whole normal video can be held in memory.
        """
        return (
            self.num_frames
            * self.width
            * self.height
            * 4
            <= PRELOAD_LIMIT
        )

    def get_all_frames(self) -> np.ndarray:
        """
        Return every frame of a preloaded normal video.
        """
        if self.live:
            raise RuntimeError(
                "Live video sources cannot be preloaded."
            )

        if self.all_frames is None:
            self.read_all()

        return self.all_frames

    def read_all(self) -> None:
        """
        Decode an entire normal video into memory.
        """
        if self.live:
            raise RuntimeError(
                "Live video sources cannot be preloaded."
            )

        self.container.seek(
            0,
            stream=self.stream,
        )

        frames = [
            self.to_rgba(frame)
            for frame in self._decode_stream()
        ]

        # What was actually decoded is authoritative.
        self.num_frames = max(
            1,
            len(frames),
        )

        self.duration = float(
            self.num_frames / self.frame_rate
        )

        self.all_frames = np.stack(
            frames or [self.blank_frame()]
        )

        self.cache.clear()
        self.preloaded = True

    def blank_frame(self) -> np.ndarray:
        """
        Transparent frame with the source dimensions.
        """
        return np.zeros(
            (
                self.height,
                self.width,
                4,
            ),
            dtype=np.uint8,
        )

    def _detect_premultiplied(self, rgba: np.ndarray) -> bool | None:
        """
        Detect whether semi-transparent pixels in a frame carry premultiplied
        RGB values (matted with black) rather than straight RGB.
        """
        a = rgba[:, :, 3]
        semi = (a >= 16) & (a <= 235)
        if not np.any(semi):
            return None
        rgb = rgba[semi, :3].astype(np.float32)
        af = a[semi].astype(np.float32)
        luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        colored = luma > 4.0
        if int(np.sum(colored)) < 16:
            return None
        luma = luma[colored]
        af = af[colored]
        if float(np.mean(luma <= af + 5.0)) < 0.95:
            return False
        low = af < 100.0
        high = af > 150.0
        if np.any(low) and np.any(high):
            return float(np.mean(luma[low])) < 0.7 * float(np.mean(luma[high]))
        return True

    def to_rgba(self, frame) -> np.ndarray:
        """
        Convert a decoded PyAV frame into straight RGBA bytes.
        """
        rgba = frame.to_ndarray(format="rgba")
        alpha = rgba[:, :, 3]
        if np.all(alpha == 255):
            return rgba

        if not rgba.flags.writeable:
            rgba = rgba.copy()

        # Clear RGB in fully transparent pixels (fixes YUV/YUVA chroma bleed
        # such as green [0, 136, 0, 0] in ProRes 4444 .mov or subsampling
        # spillover in VP8/VP9 .webm).
        zero_mask = alpha == 0
        if np.any(zero_mask):
            rgba[zero_mask, :3] = 0

        if self._premultiplied is None:
            self._premultiplied = self._detect_premultiplied(rgba)

        if self._premultiplied:
            semi_mask = (alpha > 0) & (alpha < 255)
            if np.any(semi_mask):
                scale = 255.0 / alpha[semi_mask, np.newaxis].astype(np.float32)
                rgba[semi_mask, :3] = np.clip(
                    np.rint(rgba[semi_mask, :3].astype(np.float32) * scale),
                    0.0,
                    255.0,
                ).astype(np.uint8)

        return rgba

    # ======================================================================
    # Random/sequential decoding for normal files
    # ======================================================================

    def seek(self, index: int) -> None:
        """
        Seek to the keyframe at or before a requested frame.

        Not used by live sources.
        """
        if self.live:
            return

        time_base = (
            self.stream.time_base
            or Fraction(
                1,
                int(self.frame_rate),
            )
        )

        start_time = self.stream.start_time or 0
        offset = start_time + int(
            index
            / self.frame_rate
            / time_base
        )

        self.container.seek(
            offset,
            stream=self.stream,
            backward=True,
            any_frame=False,
        )

        self.decoder = self._decode_stream()

        self.next_index = None

    def get_frame(self, index: int) -> np.ndarray:
        """
        Get one frame.

        For live sources the requested index is intentionally ignored:
        the newest frame is always returned.
        """
        if self.live:
            if self._latest_frame is None:
                return self.blank_frame()
            return self._latest_frame

        if self.browser_video is not None:
            self._capture_browser_frame()
            return self._latest_frame

        if self.preloaded:
            return self.get_all_frames()[
                int(
                    np.clip(
                        index,
                        0,
                        self.num_frames - 1,
                    )
                )
            ]

        while True:
            index = int(
                np.clip(
                    index,
                    0,
                    self.num_frames - 1,
                )
            )

            pixels = self.cache.get(index)

            if pixels is not None:
                self.cache.move_to_end(index)
                return pixels

            pixels = self.read_up_to(index)

            if pixels is not None:
                return pixels

            if index == 0:
                return self.blank_frame()

            # The container claimed more frames than were actually
            # decodable.
            self.num_frames = index
            index -= 1

    def get_frame_deferred(self, index: int):
        """
        Like get_frame for a streamed file, but leave the conversion of the decoded frame
        to RGBA for later: what comes back is a callable returning the same pixels
        get_frame(index) would have. Decoding still happens now, in the same order and
        with the same effects (including on num_frames), only the conversion waits, so a
        frame that ends up never being drawn never pays for it.
        """
        while True:
            index = int(np.clip(index, 0, self.num_frames - 1))
            pixels = self.cache.get(index)
            if pixels is not None:
                self.cache.move_to_end(index)
                return lambda: pixels
            frame = self.read_up_to(index, convert=False)
            if frame is not None:
                if not isinstance(frame, tuple):
                    return lambda: frame
                at, decoded = frame
                converted = []

                def convert():
                    if not converted:
                        pixels = self.to_rgba(decoded)
                        self.remember(at, pixels)
                        if at != index:
                            self.remember(index, pixels)
                        converted.append(pixels)
                    return converted[0]
                return convert
            if index == 0:
                blank = self.blank_frame()
                return lambda: blank
            self.num_frames = index
            index -= 1

    def read_up_to(
        self,
        index: int,
        convert: bool = True,
    ) -> np.ndarray | None:
        """
        Decode forward until a requested frame is reached.

        For live sources this is never allowed to block. With convert=False, a frame
        whose conversion cannot depend on earlier ones (no alpha, so nothing to detect
        premultiplication from) comes back unconverted, as (index, frame).
        """
        if self.live:
            return self.get_latest_frame()

        if (
            self.decoder is None
            or self.next_index is None
            or index < self.next_index
        ):
            self.seek(index)

        for frame in self.decoder:
            at = self.index_of(frame)

            self.next_index = at + 1

            if at >= index:
                if not convert and not any(c.is_alpha for c in frame.format.components):
                    return at, frame
                pixels = self.to_rgba(frame)

                self.remember(
                    at,
                    pixels,
                )

                if at != index:
                    self.remember(
                        index,
                        pixels,
                    )

                return pixels

        self.decoder = None
        return None

    def index_of(self, frame) -> int:
        """
        Determine the frame number from its timestamp.
        """
        time_base = self.stream.time_base or getattr(frame, "time_base", None)
        if (
            frame.pts is None
            or time_base is None
        ):
            return self.next_index or 0

        start_time = self.stream.start_time or 0
        seconds = float(
            (frame.pts - start_time) * time_base
        )

        return max(
            0,
            round(
                seconds * float(self.frame_rate)
            ),
        )

    def remember(
        self,
        index: int,
        pixels: np.ndarray,
    ) -> None:
        """
        Put one decoded frame into the bounded cache.
        """
        self.cache[index] = pixels
        self.cache.move_to_end(index)

        while len(self.cache) > DEFAULT_CACHE_SIZE:
            self.cache.popitem(
                last=False
            )


class VideoFrames(LayeredPixels):
    """
    Frames belonging to a VideoMobject.

    A preloaded file has all frames on the GPU as layers.

    A normal streaming file keeps one GPU layer and replaces it when the
    requested frame changes.

    A live device also keeps one GPU layer, but its CPU-side frame comes from
    the latest frame published by VideoSource's capture thread.
    """

    def __init__(
        self,
        video: VideoSource,
        loaded: int = -1,
        layers: np.ndarray | None = None,
    ):
        self.video = video
        self.loaded = loaded

        if video.preloaded:
            super().__init__(
                video.get_all_frames(),
                key=video.path,
            )

        elif layers is not None:
            super().__init__(layers)

        else:
            super().__init__(
                video.blank_frame()[
                    np.newaxis
                ]
            )

    def realize(self, gpu) -> object:
        if (
            self.video.browser_video is not None
            and hasattr(gpu.queue, "copy_external_image_to_texture")
        ):
            self.video._browser_gpu_texture = True
            return BrowserVideoTexture(self, gpu)
        return super().realize(gpu)

    @property
    def preloaded(self) -> bool:
        """
        Whether all frames exist simultaneously as GPU layers.
        """
        return self.key is not None

    @property
    def live(self) -> bool:
        return self.video.live

    def copy(self) -> VideoFrames:
        """
        Preloaded stacks are shared.

        Streaming and live sources create a VideoFrames object referencing
        the same VideoSource but retain their own GPU layer.
        """
        if self.preloaded:
            return self

        return VideoFrames(
            self.video,
            self.loaded,
            self.layers,
        )

    def load(self, index: int) -> None:
        """
        Make a frame available for drawing.

        For live capture, the requested frame index is not authoritative.
        The device has its own clock, so we only upload when the capture
        thread has published a new frame.
        """
        if self.preloaded:
            return

        if self.video.browser_video is not None:
            latest_index = self.video.latest_index
            if latest_index < 0:
                return
            self.loaded = latest_index
            return

        if self.live or getattr(self.video, "is_scene", False):
            latest_index = self.video.latest_index
            if latest_index < 0 or latest_index == self.loaded:
                return
            pixels = self.video.get_frame(latest_index)
            self.loaded = latest_index
            self.set_layers(pixels[np.newaxis])
            return

        # Normal file streaming. The frame is decoded now but only converted when its
        # pixels are read, which a frame replaced before being drawn never is
        if index == self.loaded:
            return

        self.loaded = index
        self._pending = self.video.get_frame_deferred(index)
        self.version += 1

    @property
    def layers(self) -> np.ndarray:
        pending = self.__dict__.get("_pending")
        if pending is not None:
            self._pending = None
            self._layers = pending()[np.newaxis]
        return self._layers

    @layers.setter
    def layers(self, layers: np.ndarray) -> None:
        self._pending = None
        self._layers = layers

    def get_pixels(self, index: int) -> np.ndarray:
        """
        Return straight RGBA pixels of the requested frame.
        """
        return self.layers[
            index
            if self.preloaded
            else 0
        ]


class _InnerWindowProxy(object):
    """Minimal window proxy for forwarding input events to an embedded Scene."""

    is_closing: bool = False

    def __init__(self, scene):
        self.scene = scene

    def init_for_scene(self, scene) -> None:
        pass

    def is_key_pressed(self, key: int) -> bool:
        return key in EVENT_DISPATCHER.pressed_keys

    def get_size(self) -> tuple[int, int]:
        return self.scene.camera.get_pixel_shape()

    def has_undrawn_event(self) -> bool:
        return False

    def poll_events(self) -> None:
        pass

    def focus(self) -> None:
        pass

    def destroy(self) -> None:
        pass


class SceneVideoSource(object):
    """
    A frame source backed by a Manim Scene stepped incrementally by an updater.

    The scene's construct() runs in a lockstep worker thread that pauses at each
    dt step without pre-rendering the entire scene.
    All GPU rendering (camera.capture) happens on the main thread.
    """

    is_scene: bool = True
    live: bool = False
    browser_video = None
    preloaded: bool = False
    _sources: list[SceneVideoSource] = []

    @classmethod
    def close_all(cls) -> None:
        for source in list(cls._sources):
            source.close()
        cls._sources.clear()

    def __init__(
        self,
        scene,
        *,
        loop: bool = False,
        playback_speed: float = 1.0,
        camera_config: dict | None = None,
        scene_kwargs: dict | None = None,
    ):
        from manimlib.scene.scene import Scene

        if isinstance(scene, type) and issubclass(scene, Scene):
            self._scene_cls = scene
            initial_scene = None
        elif isinstance(scene, Scene):
            self._scene_cls = type(scene)
            initial_scene = scene
        else:
            raise TypeError(
                f"Expected a Scene subclass or Scene instance, got {type(scene)!r}"
            )

        self.loop = bool(loop)
        self.playback_speed = float(playback_speed)
        self._camera_config = dict(camera_config or {})
        self._scene_kwargs = dict(scene_kwargs or {})

        self._cond = threading.Condition() if threading is not None else None
        self._dt_budget: float = 0.0
        self._step_pending: bool = False
        self._finished: bool = False
        self._closed: bool = False
        self._paused: bool = False
        self._error: Exception | None = None
        self._thread = None
        self._has_non_zero_duration: bool = False
        self._total_time: float = 0.0
        self._interactive_animations: list[dict] = []
        self._pending_sound_events: list[tuple[str, float, float | None, float | None]] = []
        self._audio_sink_scene = None
        self._audio_gain: float | None = None
        self._audio_gain_to_background: float | None = None
        self._suppress_audio_flush: bool = False
        self._sliced_sound_cache: dict[tuple[str, int], str] = {}
        self._tracked_fw_events: list[tuple] = []
        self._tracked_processes: list = []
        self._audio_runs: list[dict] = []
        self._active_audio_run: dict | None = None

        self._latest_frame: np.ndarray | None = None
        self._latest_index: int = -1
        # Whether a frame is due but not yet drawn, see capture_frame, and the embedded scene
        # whose construct made this one, if it was made in one, see capture_depth
        self._capture_pending: bool = False
        self._shown_by = getattr(_STEPPING_SOURCE, "source", None) if _STEPPING_SOURCE else None

        self._scene = self._create_scene(initial_scene)
        self.width, self.height = self._scene.camera.get_pixel_shape()
        self.frame_rate = Fraction(self._scene.camera.fps)
        self.path = f"<scene:{self._scene_cls.__name__}>"

        import sys as _sys
        self._browser_mode: bool = (threading is None) or (_sys.platform == "emscripten")
        self._browser_task = None
        self._browser_wake = None
        self._browser_yield = None

        SceneVideoSource._sources.append(self)
        if not self._browser_mode:
            self._start_worker()
            self.advance(0.0)

    def __deepcopy__(self, memo: dict) -> SceneVideoSource:
        return self

    def __del__(self):
        self.close()

    @property
    def scene(self):
        return self._scene

    @property
    def latest_index(self) -> int:
        return self._latest_index

    @property
    def time(self) -> float:
        if self._scene is not None:
            return float(self._scene.time)
        return 0.0

    @property
    def duration(self) -> float:
        return self.time

    @property
    def num_frames(self) -> int:
        return max(1, round(self.time * float(self.frame_rate)) + 1)

    def blank_frame(self) -> np.ndarray:
        return np.zeros((self.height, self.width, 4), dtype=np.uint8)

    @property
    def gpu(self):
        if self._scene is not None:
            return self._scene.camera.gpu
        return None

    def get_frame(self, index: int) -> np.ndarray:
        if self._latest_frame is None:
            if self._scene is None:
                return self.blank_frame()
            self.ensure_captured()
            raw = self._scene.camera.get_frame_bytes()
            pixels = (
                np.frombuffer(raw, dtype=np.uint8)
                .reshape((self.height, self.width, 4))
                .copy()
            )
            rgb_max = pixels[..., :3].max(axis=-1)
            mask = rgb_max > pixels[..., 3]
            if np.any(mask):
                new_a = rgb_max[mask].astype(np.float32)
                pixels[mask, :3] = np.clip(
                    pixels[mask, :3].astype(np.float32) * (255.0 / new_a[:, None]),
                    0,
                    255,
                ).astype(np.uint8)
                pixels[mask, 3] = rgb_max[mask]
            self._latest_frame = pixels
        return self._latest_frame

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        if self._scene is not None:
            self._scene.paused = bool(paused)

    def _create_scene(self, initial_scene=None):
        from manimlib.scene.scene import EndScene

        if initial_scene is not None:
            scene = initial_scene
            scene.show_animation_progress = False
            scene.leave_progress_bars = False
            scene.file_writer.write_to_movie = False
            scene.file_writer.save_last_frame = False
            scene.file_writer.subdivide_output = False
            scene.file_writer.quiet = True
        else:
            fw_config = {
                "write_to_movie": False,
                "save_last_frame": False,
                "subdivide_output": False,
                "quiet": True,
            }
            scene_kw = dict(self._scene_kwargs)
            user_fw = scene_kw.pop("file_writer_config", None)
            if user_fw:
                fw_config = {**user_fw, **fw_config}
            cam_config = dict(self._camera_config)
            if "gpu" not in cam_config:
                shared_gpu = Gpu.current()
                if shared_gpu is not None:
                    cam_config["gpu"] = shared_gpu
            scene = self._scene_cls(
                window=None,
                camera_config=cam_config,
                file_writer_config=fw_config,
                show_animation_progress=False,
                leave_progress_bars=False,
                **scene_kw,
            )

        source = self
        orig_get_time_progression = scene.get_time_progression
        orig_draw_frame = scene.draw_frame
        orig_play = scene.play
        orig_wait = scene.wait
        orig_add_sound = scene.add_sound

        def hooked_get_time_progression(
            run_time: Duration,
            n_iterations: UnsignedInt | None = None,
            desc: str = "",
            override_skip_animations: bool = False,
        ):
            if threading is None or threading.current_thread() is not source._thread:
                return orig_get_time_progression(
                    run_time, n_iterations, desc, override_skip_animations
                )

            def _step_generator():
                if run_time <= 0:
                    return
                current_t = 0.0
                max_step = 1.0 / max(1.0, float(scene.camera.fps))
                while current_t < run_time - 1e-9:
                    with source._cond:
                        while not source._closed and (
                            not source._step_pending or source._dt_budget <= 1e-9
                        ):
                            if source._step_pending and source._dt_budget <= 1e-9:
                                source._step_pending = False
                                source._cond.notify_all()
                            source._cond.wait()
                        if source._closed:
                            raise EndScene()
                        step = min(source._dt_budget, run_time - current_t, max_step)
                        source._dt_budget -= step
                    current_t += step
                    source._has_non_zero_duration = True
                    yield min(current_t, run_time)

            return _step_generator()

        def hooked_draw_frame(dt: float = 0, force_draw: bool = False) -> None:
            if threading is not None and threading.current_thread() is source._thread:
                return
            if scene.window is not None:
                orig_draw_frame(dt, force_draw)

        def hooked_emit_frame() -> None:
            return

        def hooked_play(
            *proto_animations,
            run_time: Duration | None = None,
            rate_func=None,
            lag_ratio: float | None = None,
            register: bool = False,
        ):
            if threading is not None and threading.current_thread() is source._thread:
                return orig_play(
                    *proto_animations,
                    run_time=run_time,
                    rate_func=rate_func,
                    lag_ratio=lag_ratio,
                    register=False,
                )
            from manimlib.animation.animation import prepare_animation

            if len(proto_animations) == 0:
                return
            animations = list(map(prepare_animation, proto_animations))
            for anim in animations:
                anim.update_rate_info(run_time, rate_func, lag_ratio)
            total_run_time = float(run_time or scene.get_run_time(animations))
            scene.begin_animations(animations)
            if total_run_time <= 0:
                for anim in animations:
                    anim.interpolate(1.0)
                scene.finish_animations(animations)
            else:
                source._interactive_animations.append({
                    "animations": animations,
                    "run_time": total_run_time,
                    "elapsed": 0.0,
                })

        def hooked_wait(*args, **kwargs):
            kwargs.setdefault("register", False)
            return orig_wait(*args, **kwargs)

        def hooked_add_sound(
            sound_file: str,
            time_offset: float = 0,
            gain: float | None = None,
            gain_to_background: float | None = None,
        ):
            if not source.heard_live():
                orig_add_sound(sound_file, time_offset, gain, gain_to_background)
            sink = source._audio_sink_scene
            if sink is None or sink.window is not None:
                source._pending_sound_events.append((
                    sound_file,
                    scene.get_time() + float(time_offset),
                    gain,
                    gain_to_background,
                ))

        scene.get_time_progression = hooked_get_time_progression
        scene.draw_frame = hooked_draw_frame
        scene.emit_frame = hooked_emit_frame
        scene.play = hooked_play
        scene.wait = hooked_wait
        scene.add_sound = hooked_add_sound

        async def hooked_play_async(
            *proto_animations,
            run_time: Duration | None = None,
            rate_func=None,
            lag_ratio: float | None = None,
            **kwargs,
        ):
            from manimlib.animation.animation import prepare_animation_async
            if len(proto_animations) == 0:
                return
            animations = [await prepare_animation_async(a) for a in proto_animations]
            for anim in animations:
                anim.update_rate_info(run_time, rate_func, lag_ratio)
            total_run_time = float(run_time or scene.get_run_time(animations))
            scene.begin_animations(animations)
            fps = float(scene.camera.fps)
            if total_run_time <= 0:
                for anim in animations:
                    anim.interpolate(1.0)
                scene.finish_animations(animations)
                return
            async for step, current_t in source._browser_time_steps(total_run_time):
                alpha = min(1.0, current_t / total_run_time)
                for anim in animations:
                    anim.update_reference_mobjects(step, frame_rate=fps)
                    anim.interpolate(alpha)
                await scene.update_mobjects_async(step)
                scene.increment_time(step)
            scene.finish_animations(animations)

        async def hooked_wait_async(
            duration: Duration = 1.0,
            stop_condition=None,
            **kwargs,
        ):
            if duration <= 0:
                return
            async for step, _ in source._browser_time_steps(float(duration)):
                await scene.update_mobjects_async(step)
                scene.increment_time(step)
                if stop_condition is not None and stop_condition():
                    break

        scene.play_async = hooked_play_async
        scene.wait_async = hooked_wait_async
        scene._scene_video_source = self
        scene._scene_source_interactive_audio = bool(
            self._audio_sink_scene is not None and self._audio_sink_scene.window is not None
        )
        scene.paused = self._paused
        return scene

    def _run_construct(self, scene) -> None:
        from manimlib.scene.scene import EndScene

        if _STEPPING_SOURCE is not None:
            # Anything this scene's construct steps is shown by this scene
            _STEPPING_SOURCE.source = self
        try:
            scene._begin_build()
            scene.construct()
        except EndScene:
            pass
        except Exception as exc:
            self._error = exc
        finally:
            with self._cond:
                self._finished = True
                self._step_pending = False
                self._cond.notify_all()

    def _start_worker(self) -> None:
        if threading is None:
            raise RuntimeError("VideoMobject.from_scene requires threading.")
        self._finished = False
        self._error = None
        self._has_non_zero_duration = False
        scene = self._scene
        self._thread = threading.Thread(
            target=self._run_construct,
            args=(scene,),
            daemon=True,
        )
        self._thread.start()

    def _stop_worker(self) -> None:
        thread = self._thread
        if thread is None:
            return
        with self._cond:
            self._closed = True
            self._step_pending = False
            self._cond.notify_all()
        if thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=1.0)
        self._thread = None

    async def _browser_time_steps(self, duration: Duration):
        from manimlib.scene.scene import EndScene
        if duration <= 0:
            return
        current_t = 0.0
        max_step = 1.0 / max(1.0, float(self._scene.camera.fps))
        while current_t < duration - 1e-9:
            while not self._closed and (not self._step_pending or self._dt_budget <= 1e-9):
                if self._step_pending and self._dt_budget <= 1e-9:
                    self._step_pending = False
                    if self._browser_yield is not None:
                        self._browser_yield.set()
                self._browser_wake.clear()
                await self._browser_wake.wait()
            if self._closed:
                raise EndScene()
            step = min(self._dt_budget, duration - current_t, max_step)
            self._dt_budget -= step
            current_t += step
            self._has_non_zero_duration = True
            yield step, min(current_t, duration)

    async def _run_construct_async(self, scene) -> None:
        import inspect
        from manimlib.scene.scene import EndScene
        try:
            scene._begin_build()
            if hasattr(scene, "setup"):
                setup_res = scene.setup()
                if inspect.isawaitable(setup_res):
                    await setup_res
            res = scene.construct()
            if inspect.isawaitable(res):
                await res
        except EndScene:
            pass
        except Exception as exc:
            self._error = exc
        finally:
            self._finished = True
            self._step_pending = False
            if self._browser_yield is not None:
                self._browser_yield.set()

    async def start_browser_async(self) -> None:
        import asyncio
        self._finished = False
        self._error = None
        self._has_non_zero_duration = False
        self._browser_wake = asyncio.Event()
        self._browser_yield = asyncio.Event()
        self._browser_task = asyncio.create_task(self._run_construct_async(self._scene))
        await self.advance_async(0.0)

    async def _restart_scene_async(self) -> None:
        self._finalize_active_audio_run(cutoff_at_sink=True)
        if self._browser_task is not None and not self._browser_task.done():
            self._closed = True
            if self._browser_wake is not None:
                self._browser_wake.set()
            try:
                await self._browser_task
            except Exception:
                pass
        self._closed = False
        self._dt_budget = 0.0
        self._step_pending = False
        self._interactive_animations.clear()
        self._pending_sound_events.clear()
        self._scene = self._create_scene()
        await self.start_browser_async()

    async def advance_async(self, dt: float) -> None:
        if self._closed or self._paused:
            return
        remaining = max(0.0, float(dt))
        if remaining <= 1e-9 and self._latest_frame is not None:
            return
        self._total_time += remaining
        did_step = False
        if not self._finished or (self.loop and self._has_non_zero_duration and remaining > 1e-9):
            while True:
                if self._finished:
                    if self.loop and self._has_non_zero_duration and remaining > 1e-9:
                        await self._restart_scene_async()
                    else:
                        break
                self._dt_budget = remaining
                self._step_pending = True
                self._browser_yield.clear()
                self._browser_wake.set()
                await self._browser_yield.wait()
                consumed = remaining - self._dt_budget
                remaining = self._dt_budget
                self._dt_budget = 0.0
                if self._error is not None:
                    raise self._error
                if consumed > 1e-9:
                    did_step = True
                if remaining <= 1e-9 or (self._finished and not (self.loop and self._has_non_zero_duration)):
                    break
        if self._step_interactive_animations(dt):
            did_step = True
        if did_step or self._latest_index < 0:
            self.capture_frame()

    def _restart_scene(self) -> None:
        self._finalize_active_audio_run(cutoff_at_sink=True)
        self._stop_worker()
        self._closed = False
        self._dt_budget = 0.0
        self._step_pending = False
        self._interactive_animations.clear()
        self._pending_sound_events.clear()
        self._scene = self._create_scene()
        self._start_worker()
        # Advance 0.0 to position the restarted scene at t = 0
        with self._cond:
            self._dt_budget = 0.0
            self._step_pending = True
            self._cond.notify_all()
            while self._step_pending and not self._closed and not self._finished:
                self._cond.wait()
        if self._error is not None:
            raise self._error
        self._start_audio_run()

    def _step_interactive_animations(self, dt: float) -> bool:
        if not self._interactive_animations or dt <= 0:
            return False
        scene = self._scene
        fps = float(scene.camera.fps)
        max_step = 1.0 / max(1.0, fps)
        remaining = float(dt)
        changed = False
        while remaining > 1e-9 and self._interactive_animations:
            step = min(remaining, max_step)
            remaining -= step
            finished_entries = []
            for entry in list(self._interactive_animations):
                entry["elapsed"] += step
                alpha = min(1.0, entry["elapsed"] / entry["run_time"])
                for anim in entry["animations"]:
                    anim.update_reference_mobjects(step, frame_rate=fps)
                    anim.interpolate(alpha)
                if entry["elapsed"] >= entry["run_time"] - 1e-9:
                    finished_entries.append(entry)
            for entry in finished_entries:
                if entry in self._interactive_animations:
                    self._interactive_animations.remove(entry)
                    scene.finish_animations(entry["animations"])
            changed = True
        return changed

    def capture_frame(self) -> None:
        """
        Says the scene has a new frame. It is drawn once something is about to read it, so a
        scene stepped several times between two frames of whatever shows it is drawn once
        rather than once a step, see camera.flush_pending_captures.
        """
        if self._scene is None:
            return
        self._latest_frame = None
        self._latest_index += 1
        if not self._capture_pending:
            from manimlib.camera.camera import request_capture
            self._capture_pending = True
            request_capture(self)

    def heard_live(self) -> bool:
        """
        Whether the outermost embedded scene this one sits in plays its sound into a scene
        shown in a window, see _audio_goes_nowhere
        """
        outermost = self
        while outermost._shown_by is not None:
            outermost = outermost._shown_by
        sink = outermost._audio_sink_scene
        return sink is not None and sink.window is not None

    @property
    def capture_depth(self) -> int:
        """How many embedded scenes this one sits inside of"""
        depth = 0
        shown_by = self._shown_by
        while shown_by is not None:
            depth += 1
            shown_by = shown_by._shown_by
        return depth

    def render_pending_frame(self) -> None:
        if not self._capture_pending:
            return
        self._capture_pending = False
        if self._scene is None:
            return
        self._scene.camera.renderer.post_processor.time = self._scene.time
        self._scene.camera.capture(*self._scene.mobjects)

    def ensure_captured(self) -> None:
        """Draws the frame this scene has due, along with everything due before it"""
        if self._capture_pending:
            from manimlib.camera.camera import flush_pending_captures
            flush_pending_captures()

    def advance(self, dt: float) -> None:
        if self._browser_mode:
            return
        if self._closed or self._paused:
            return

        remaining = max(0.0, float(dt))
        if remaining <= 1e-9 and self._latest_frame is not None:
            return

        self._total_time += remaining
        did_step = False

        if not self._finished or (self.loop and self._has_non_zero_duration and remaining > 1e-9):
            while True:
                if self._finished:
                    if self.loop and self._has_non_zero_duration and remaining > 1e-9:
                        self._restart_scene()
                    else:
                        break

                with self._cond:
                    self._dt_budget = remaining
                    self._step_pending = True
                    self._cond.notify_all()
                    while self._step_pending and not self._finished and not self._closed:
                        self._cond.wait()
                    consumed = remaining - self._dt_budget
                    remaining = self._dt_budget
                    self._dt_budget = 0.0

                if self._error is not None:
                    raise self._error

                if consumed > 1e-9:
                    did_step = True

                if (
                    self._finished
                    and remaining > 1e-9
                    and self.loop
                    and self._has_non_zero_duration
                ):
                    self._restart_scene()
                    continue
                break
        elif remaining > 1e-9 and self._scene is not None and (
            self._scene.should_update_mobjects()
            or self._scene.has_vfx()
            or any(m.has_vfx() for m in self._scene.get_mobject_family_members())
        ):
            self._scene.increment_time(remaining)
            self._scene.update_mobjects(remaining)
            did_step = True

        if self._step_interactive_animations(dt):
            did_step = True

        if did_step or self._latest_frame is None:
            self.capture_frame()
        if not self._suppress_audio_flush:
            self.flush_sound_events()

    def _start_audio_run(self) -> None:
        sink = self._audio_sink_scene
        if sink is None or sink.window is not None or self._scene is None:
            return
        self._active_audio_run = {
            "start_sink": float(sink.get_time()),
            "start_sub": float(self.time),
            "sub_fw": self._scene.file_writer,
            "gain": self._audio_gain,
            "gain_to_background": self._audio_gain_to_background,
            "speed": self.playback_speed,
            "segment": None,
        }
        self._audio_runs.append(self._active_audio_run)

    def _finalize_active_audio_run(self, cutoff_at_sink: bool = False) -> None:
        run = self._active_audio_run
        self._active_audio_run = None
        if run is None:
            return
        sub_fw = run["sub_fw"]
        if sub_fw is None or not getattr(sub_fw, "includes_sound", False):
            return
        _apply_all_opacity_envelopes_to_file_writer(sub_fw)
        # The scene's own sounds as they are to be heard, faded, stopped and ducked
        if hasattr(sub_fw, "apply_sound_clip_changes"):
            sub_fw.apply_sound_clip_changes()
        seg = getattr(sub_fw, "audio_segment", None)
        if seg is None or len(seg) == 0:
            return
        speed = float(run.get("speed", self.playback_speed))
        if speed == 0.0:
            return
        start_ms = max(0, int(round(run["start_sub"] * 1000)))
        if start_ms >= len(seg):
            return
        if cutoff_at_sink and self._audio_sink_scene is not None:
            elapsed_sink = max(0.0, float(self._audio_sink_scene.get_time()) - run["start_sink"])
            end_ms = int(round((run["start_sub"] + elapsed_sink * abs(speed)) * 1000))
            sliced = seg[start_ms:end_ms]
        else:
            sliced = seg[start_ms:]
        if len(sliced) <= 0:
            return
        if run["gain"]:
            sliced = sliced.apply_gain(run["gain"])
        sliced = _scale_audio_segment_speed(sliced, speed)
        if sliced is None or len(sliced) <= 0:
            return
        run["segment"] = sliced

    def commit_headless_audio_runs(
        self,
        sink_scene,
        cutoff_at_sink: bool = False,
        envelope: list[tuple[float, float]] | None = None,
    ) -> None:
        if sink_scene is None or sink_scene.window is not None:
            return
        self._finalize_active_audio_run(cutoff_at_sink=cutoff_at_sink)
        if not self._audio_runs:
            return
        fw = getattr(sink_scene, "file_writer", None)
        if fw is None or getattr(sink_scene, "skip_animations", False):
            self._audio_runs.clear()
            return
        for run in self._audio_runs:
            seg = run.get("segment")
            if seg is None or len(seg) <= 0:
                continue
            scene_time = run["start_sink"] - getattr(fw, "audio_time_offset", 0.0)
            if envelope:
                seg = _scale_audio_segment_by_envelope(seg, scene_time, envelope)
            gain_bg = run["gain_to_background"]
            if hasattr(fw, "audio_events"):
                fw.audio_events.append((scene_time, seg, gain_bg))
                self._tracked_fw_events.append(fw.audio_events[-1])
            if not hasattr(fw, "audio_segment") and hasattr(fw, "create_audio_segment"):
                fw.create_audio_segment()
            fw.add_audio_segment(
                seg,
                scene_time - getattr(fw, "audio_time_offset", 0.0),
                gain_bg,
            )
        self._audio_runs.clear()

    def set_audio_scene(
        self,
        scene,
        gain: float | None = None,
        gain_to_background: float | None = None,
    ) -> None:
        self._audio_sink_scene = scene
        self._audio_gain = gain
        self._audio_gain_to_background = gain_to_background
        if self._scene is not None:
            self._scene._scene_source_interactive_audio = bool(
                scene is not None and scene.window is not None
            )
        if scene is not None:
            if scene.window is None:
                self._pending_sound_events.clear()
                self._audio_runs.clear()
                self._active_audio_run = None
                if self._scene is not None and getattr(self._scene.file_writer, "includes_sound", False):
                    fw = getattr(scene, "file_writer", None)
                    if fw is not None:
                        if not hasattr(fw, "audio_segment") and hasattr(fw, "create_audio_segment"):
                            fw.create_audio_segment()
                        fw.includes_sound = True
                self._start_audio_run()
            else:
                self.flush_sound_events(target_time=self.time)

    def remove_audio(self, envelope: list[tuple[float, float]] | None = None) -> None:
        sink = self._audio_sink_scene
        if sink is not None and sink.window is None:
            self.commit_headless_audio_runs(sink, cutoff_at_sink=True, envelope=envelope)
        self._audio_sink_scene = None
        self._pending_sound_events.clear()
        self._audio_runs.clear()
        self._active_audio_run = None
        if self._scene is not None:
            self._scene._scene_source_interactive_audio = False
        if sink is None:
            return
        if sink.window is not None:
            _stop_video_audio_in_scene(sink, self._tracked_fw_events, self._tracked_processes)
        self._tracked_fw_events.clear()
        self._tracked_processes.clear()

    def _get_sliced_sound_file(
        self,
        sound_file: str,
        start_ms: int,
        speed: float = 1.0,
    ) -> str | None:
        key = (sound_file, start_ms, round(float(speed), 6))
        if key in self._sliced_sound_cache:
            return self._sliced_sound_cache[key]
        try:
            from pydub import AudioSegment
            from manimlib.utils.sounds import get_full_sound_file_path
            seg = AudioSegment.from_file(get_full_sound_file_path(sound_file))
        except Exception:
            return None
        if start_ms >= len(seg):
            return None
        sliced = seg[start_ms:]
        sliced = _scale_audio_segment_speed(sliced, speed)
        if sliced is None or len(sliced) <= 0:
            return None
        wav_path = _export_audio_segment_wav(sliced)
        self._sliced_sound_cache[key] = wav_path
        return wav_path

    def flush_sound_events(self, target_time: float | None = None) -> None:
        sink = self._audio_sink_scene
        if sink is None:
            return
        if sink.window is None:
            if self._scene is not None and getattr(self._scene.file_writer, "includes_sound", False):
                fw = getattr(sink, "file_writer", None)
                if fw is not None:
                    if not hasattr(fw, "audio_segment") and hasattr(fw, "create_audio_segment"):
                        fw.create_audio_segment()
                    fw.includes_sound = True
            return
        if not self._pending_sound_events:
            return
        speed = float(self.playback_speed)
        if speed == 0.0:
            return
        events = list(self._pending_sound_events)
        self._pending_sound_events.clear()
        ref_time = self.time if target_time is None else float(target_time)
        for sound_file, event_time, ev_gain, ev_gain_bg in events:
            gain = self._audio_gain if self._audio_gain is not None else ev_gain
            gain_bg = (
                self._audio_gain_to_background
                if self._audio_gain_to_background is not None
                else ev_gain_bg
            )
            if target_time is not None and event_time < ref_time - 1e-6:
                start_ms = int(round((ref_time - event_time) * 1000))
                sliced_path = self._get_sliced_sound_file(sound_file, start_ms, speed=speed)
                if sliced_path is not None:
                    _add_tracked_sound(
                        sink,
                        sliced_path,
                        0.0,
                        gain,
                        gain_bg,
                        self._tracked_fw_events,
                        self._tracked_processes,
                    )
            else:
                offset = (event_time - ref_time) / abs(speed)
                if sink.get_time() + offset < 0:
                    offset = -sink.get_time()
                if abs(speed - 1.0) > 1e-6 or speed < 0:
                    scaled_path = self._get_sliced_sound_file(sound_file, 0, speed=speed)
                    if scaled_path is None:
                        continue
                    sound_to_play = scaled_path
                else:
                    sound_to_play = sound_file
                _add_tracked_sound(
                    sink,
                    sound_to_play,
                    offset,
                    gain,
                    gain_bg,
                    self._tracked_fw_events,
                    self._tracked_processes,
                )

    def set_time(self, time: float) -> None:
        target = max(0.0, float(time))
        current = self.time
        sink = self._audio_sink_scene
        is_headless_sink = sink is not None and sink.window is None
        if is_headless_sink:
            if (
                self._active_audio_run is not None
                and abs(float(sink.get_time()) - self._active_audio_run["start_sink"]) < 1e-6
                and target >= current - 1e-9
            ):
                pass
            else:
                self._finalize_active_audio_run(cutoff_at_sink=True)
        self._suppress_audio_flush = True
        try:
            if target < current - 1e-9:
                self._restart_scene()
                current = 0.0
            dt = target - current
            if dt > 1e-9:
                was_paused = self._paused
                self._paused = False
                try:
                    self.advance(dt)
                finally:
                    self._paused = was_paused
            elif self._latest_frame is None:
                self.capture_frame()
        finally:
            self._suppress_audio_flush = False
        if is_headless_sink:
            if self._active_audio_run is not None:
                self._active_audio_run["start_sub"] = float(self.time)
            else:
                self._start_audio_run()
        self.flush_sound_events(target_time=target)

    def close(self) -> None:
        self._closed = True
        if getattr(self, "_browser_wake", None) is not None:
            self._browser_wake.set()
        if getattr(self, "_browser_yield", None) is not None:
            self._browser_yield.set()
        task = getattr(self, "_browser_task", None)
        if task is not None and not task.done():
            task.cancel()
        self._browser_task = None
        self._stop_worker()
        if getattr(self, "_capture_pending", False):
            from manimlib.camera.camera import PENDING_CAPTURES
            self._capture_pending = False
            if self in PENDING_CAPTURES:
                PENDING_CAPTURES.remove(self)
        if self._scene is not None:
            try:
                self._scene.stop_sound_processes()
            except Exception:
                pass


class SceneGpuTexture(Texture):
    """GPU texture updated via direct GPU-to-GPU copy from the embedded scene's camera."""

    def __init__(self, source: SceneVideoFrames, gpu: Gpu):
        import wgpu

        self.gpu = gpu
        self.video = source.video
        self.width = int(self.video.width)
        self.height = int(self.video.height)
        self.copied_index = -1
        self.texture = gpu.device.create_texture(
            size=(self.width, self.height, 1),
            dimension=wgpu.TextureDimension.d2,
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        super().__init__(source, stack_view(self.texture))

    def accepts(self, source) -> bool:
        return (
            source is self.source
            and int(self.video.width) == self.width
            and int(self.video.height) == self.height
        )

    def refresh(self) -> None:
        latest = self.video.latest_index
        if latest < 0 or latest == self.copied_index:
            return
        self.video.ensure_captured()
        scene = self.video.scene
        if scene is None:
            return
        src_texture = scene.camera.color_texture
        if src_texture is None:
            return
        encoder = self.gpu.device.create_command_encoder()
        encoder.copy_texture_to_texture(
            {"texture": src_texture, "mip_level": 0, "origin": (0, 0, 0)},
            {"texture": self.texture, "mip_level": 0, "origin": (0, 0, 0)},
            (self.width, self.height, 1),
        )
        self.gpu.queue.submit([encoder.finish()])
        self.copied_index = latest


class SceneVideoFrames(VideoFrames):
    """VideoFrames that prefers zero-copy GPU texture transfer when sharing a Gpu."""

    def __init__(self, video: SceneVideoSource, loaded: int = -1, layers: np.ndarray | None = None):
        super().__init__(video, loaded=loaded, layers=layers)
        self._gpu_copied: bool | None = None

    def copy(self) -> SceneVideoFrames:
        copied = SceneVideoFrames(self.video, self.loaded, self.layers)
        copied._gpu_copied = self._gpu_copied
        return copied

    def realize(self, gpu) -> object:
        if self.video.gpu is gpu:
            self._gpu_copied = True
            return SceneGpuTexture(self, gpu)
        self._gpu_copied = False
        if self.loaded != self.video.latest_index:
            super().load(self.video.latest_index)
        return super().realize(gpu)

    def load(self, index: int) -> None:
        if self._gpu_copied is not False:
            latest_index = self.video.latest_index
            if latest_index >= 0:
                self.loaded = latest_index
            return
        super().load(index)

    def get_pixels(self, index: int) -> np.ndarray:
        return self.video.get_frame(index)


class _BrowserScenePlayback:
    """
    Plays a scene in a VideoMobject in the browser, where its steps are awaited. Called
    without awaiting, as the timeline replays frames on a seek, it only moves scene_time on,
    and the scene catches up in the background.
    """

    async def __call__(self, mob: "VideoMobject", dt: float) -> None:
        await mob.increment_time_async(dt)

    def sync_step(self, mob: "VideoMobject", dt: float) -> None:
        mob.scene_time = max(0.0, mob.scene_time + dt * mob.playback_speed)
        mob._schedule_scene_sync()


@init_redirect("VideoMobject.from_scene", label="Play a scene", exclude=("preload", "live", "device_format", "device_options", "_browser_source", "_scene_source"))
class VideoMobject(ImageMobject):
    """
    A video showing whichever frame set_time last selected.

    Normal files retain the original VideoMobject behavior.

    With live=True, filename identifies a capture device instead of a video
    file. Frames are acquired on a background thread and the render loop
    always uses the latest available frame.

    A live source therefore does NOT synchronize Manim's frame rate to the
    camera's frame rate.

    Example on Linux:

        VideoMobject(
            "/dev/video0",
            live=True,
            device_format="v4l2",
            device_options={
                "video_size": "1280x720",
                "framerate": "30",
            },
        )

    Example on macOS:

        VideoMobject(
            "0",
            live=True,
            device_format="avfoundation",
            device_options={
                "video_size": "1280x720",
                "framerate": "30",
            },
        )

    Example on Windows:

        VideoMobject(
            "video=Integrated Camera",
            live=True,
            device_format="dshow",
            device_options={
                "video_size": "1280x720",
                "framerate": "30",
            },
        )
    """

    shader_file: str = "video.wgsl"

    uniform_dtype: np.dtype = uniform_block_dtype(
        *COMMON_UNIFORMS,
        ("frame", 1),
        ("recover_alpha", 1),
    )

    def __init__(
        self,
        filename: Annotated[VideoPath, Example('"video.mp4"')],
        height: UnsignedFloat = 4.0,
        time: float = 0.0,
        loop: bool = False,
        playback_speed: float = 1.0,
        preload: bool | None = None,
        *,
        live: bool = False,
        device_format: str | None = None,
        device_options: dict | None = None,
        flip: bool = False,
        mirror: bool = False,
        flip_horizontal: bool = False,
        flip_vertical: bool = False,
        _browser_source: VideoSource | None = None,
        _scene_source: SceneVideoSource | None = None,
        **kwargs,
    ):
        self._scene_source = _scene_source
        # Where the scene it plays is on its own clock, see _on_state_restored
        self.scene_time: float = 0.0
        # Whether it plays, as saved states have it: their copies leave the playback out
        self.scene_playing: bool = False
        self._scene_sync_task = None
        self._playback_updater = None
        self._dispatching_event: bool = False
        self._audio_scene = None
        self._audio_gain: float | None = None
        self._audio_gain_to_background: float | None = None
        self._audio_last_video_time: float | None = None
        self._audio_last_scene_time: float | None = None
        self._audio_last_process = None
        self._audio_prev_fw_state = None
        self._audio_in_increment: bool = False
        self._audio_loop_index: int = 0
        self._audio_tracked_fw_events: list[tuple] = []
        self._audio_tracked_processes: list = []
        self._sync_volume_with_opacity: bool = False
        self._audio_opacity_envelope: list[tuple[float, float]] = []
        self._live_time_acc: float = 0.0
        self.loop = loop
        self._playback_speed: float = float(playback_speed)
        if not np.isfinite(self._playback_speed):
            raise ValueError(f"playback_speed must be finite, got {playback_speed!r}")
        if self._scene_source is not None:
            self._scene_source.playback_speed = self._playback_speed

        # Used by normal video files.
        self._preload = preload

        # Used by live capture.
        self.live = live
        self.device_format = device_format
        self.device_options = device_options
        self._browser_source = _browser_source

        super().__init__(
            filename,
            height=height,
            flip=flip,
            mirror=mirror,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical,
            **kwargs,
        )

        self.uniforms["recover_alpha"] = 1.0 if self.is_scene else 0.0
        self.set_time(time)

    def copy(self, deep: bool = False) -> Self:
        result = super().copy(deep=deep)
        result._audio_scene = None
        result._sync_volume_with_opacity = False
        result._audio_opacity_envelope = []
        result._audio_tracked_fw_events = []
        result._audio_tracked_processes = []
        if result.is_scene and result._playback_updater is not None:
            super(VideoMobject, result).remove_updater(result._playback_updater)
            result._playback_updater = None
        return result

    @property
    def loop(self) -> bool:
        return self._loop

    @loop.setter
    def loop(self, value: bool) -> None:
        self._loop = bool(value)
        if getattr(self, "_scene_source", None) is not None:
            self._scene_source.loop = self._loop

    @property
    def playback_speed(self) -> float:
        return self._playback_speed

    @playback_speed.setter
    def playback_speed(self, value: float) -> None:
        speed = float(value)
        if not np.isfinite(speed):
            raise ValueError(f"playback_speed must be finite, got {value!r}")
        prev_speed = getattr(self, "_playback_speed", 1.0)
        self._playback_speed = speed
        if getattr(self, "_scene_source", None) is not None:
            sink = self._scene_source._audio_sink_scene
            is_headless = sink is not None and sink.window is None
            if is_headless and abs(speed - prev_speed) > 1e-9:
                self._scene_source._finalize_active_audio_run(cutoff_at_sink=True)
                self._scene_source.playback_speed = speed
                if speed != 0.0:
                    self._scene_source._start_audio_run()
            else:
                self._scene_source.playback_speed = speed
            return
        if self.textures and self.source.browser_video is not None:
            self.source.set_browser_playback_speed(speed)
        if (
            self._audio_scene is not None
            and not self.live
            and not self._audio_in_increment
            and abs(speed - prev_speed) > 1e-9
        ):
            _stop_video_audio_in_scene(
                self._audio_scene,
                self._audio_tracked_fw_events,
                self._audio_tracked_processes,
            )
            self._audio_last_scene_time = None
            if speed != 0.0:
                self._trigger_video_audio(self.get_time())

    def set_playback_speed(self, playback_speed: float) -> Self:
        """Set the playback speed multiplier (e.g. 2.0 for 2x, 0.5 for half, 0.0 to pause, <0 for reverse)."""
        self.playback_speed = playback_speed
        return self

    @property
    def is_scene(self) -> bool:
        return self._scene_source is not None

    @property
    def scene(self):
        if self._scene_source is not None:
            return self._scene_source.scene
        return None

    @classmethod
    def from_scene(
        cls,
        scene: SceneClass,
        height: UnsignedFloat = 4.0,
        time: float = 0.0,
        loop: bool = False,
        playback_speed: float = 1.0,
        auto_play: bool = True,
        camera_config: dict | None = None,
        scene_kwargs: dict | None = None,
        flip: bool = False,
        mirror: bool = False,
        flip_horizontal: bool = False,
        flip_vertical: bool = False,
        **kwargs,
    ) -> Self:
        """Create a VideoMobject driven incrementally by a Manim Scene."""
        source = SceneVideoSource(
            scene,
            loop=loop,
            playback_speed=playback_speed,
            camera_config=camera_config,
            scene_kwargs=scene_kwargs,
        )
        mob = cls(
            source.path,
            height=height,
            time=time,
            loop=loop,
            playback_speed=playback_speed,
            flip=flip,
            mirror=mirror,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical,
            _scene_source=source,
            **kwargs,
        )
        mob._init_scene_event_listeners()
        if auto_play:
            mob.play_from(time)
        else:
            source.set_paused(True)
        return mob

    @classmethod
    async def from_scene_async(
        cls,
        scene: SceneClass,
        height: UnsignedFloat = 4.0,
        time: float = 0.0,
        loop: bool = False,
        playback_speed: float = 1.0,
        auto_play: bool = True,
        camera_config: dict | None = None,
        scene_kwargs: dict | None = None,
        flip: bool = False,
        mirror: bool = False,
        flip_horizontal: bool = False,
        flip_vertical: bool = False,
        **kwargs,
    ) -> Self:
        """Browser-safe asynchronous counterpart of VideoMobject.from_scene."""
        import sys as _sys
        if threading is not None and _sys.platform != "emscripten":
            return cls.from_scene(
                scene,
                height=height,
                time=time,
                loop=loop,
                playback_speed=playback_speed,
                auto_play=auto_play,
                camera_config=camera_config,
                scene_kwargs=scene_kwargs,
                flip=flip,
                mirror=mirror,
                flip_horizontal=flip_horizontal,
                flip_vertical=flip_vertical,
                **kwargs,
            )
        source = SceneVideoSource(
            scene,
            loop=loop,
            playback_speed=playback_speed,
            camera_config=camera_config,
            scene_kwargs=scene_kwargs,
        )
        await source.start_browser_async()
        mob = cls(
            source.path,
            height=height,
            time=time,
            loop=loop,
            playback_speed=playback_speed,
            flip=flip,
            mirror=mirror,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical,
            _scene_source=source,
            **kwargs,
        )
        mob._init_scene_event_listeners()
        if auto_play:
            mob.play_from(time)
        else:
            source.set_paused(True)
        return mob

    @classmethod
    async def create(cls, filename: str, **kwargs):
        """Asynchronously construct a browser-backed VideoMobject."""
        import sys
        if sys.platform != "emscripten":
            return cls(filename, **kwargs)
        path = str(get_full_video_path(filename))
        source = await VideoSource.create_browser(path)
        return cls(filename, _browser_source=source, **kwargs)
    # ======================================================================
    # Texture initialization
    # ======================================================================

    def init_texture(
        self,
        filename: str,
    ) -> VideoFrames:
        """
        Create the VideoFrames backing this mobject.
        """
        if self._scene_source is not None:
            return SceneVideoFrames(self._scene_source)

        if self.live:
            return VideoFrames(
                VideoSource.get(
                    str(filename),
                    preload=False,
                    live=True,
                    device_format=self.device_format,
                    device_options=self.device_options,
                )
            )

        path = str(get_full_video_path(filename))
        if self._browser_source is not None:
            return VideoFrames(self._browser_source)
        return VideoFrames(VideoSource.get(path, self._preload))

    # ======================================================================
    # Source properties
    # ======================================================================

    @property
    def frames(self) -> VideoFrames:
        return self.textures["Texture"]

    @property
    def source(self) -> VideoSource:
        return self.frames.video

    @property
    def video_path(self) -> str:
        return self.source.path

    @property
    def preloaded(self) -> bool:
        return self.frames.preloaded

    # ======================================================================
    # Current frame
    # ======================================================================

    @property
    def frame_index(self) -> int:
        """
        Which frame is currently displayed.

        For live sources this is the latest frame received from the device.
        """
        if self.source.live or self.is_scene:
            return max(
                0,
                self.source.latest_index,
            )

        index = round(
            float(
                self.uniforms["frame"]
            )
        )

        if self.loop:
            return (
                index
                % self.source.num_frames
            )

        return int(
            np.clip(
                index,
                0,
                self.source.num_frames - 1,
            )
        )

    def get_source_size(
        self,
    ) -> Tuple[int, int]:
        return (
            self.source.width,
            self.source.height,
        )

    # ======================================================================
    # Audio setup
    # ======================================================================

    def _get_source_audio_segment(self):
        if self.is_scene or self.live:
            return None
        source = self.source
        if getattr(source, "_audio_checked", False):
            return getattr(source, "_audio_segment", None)
        source._audio_checked = True
        source._audio_segment = None
        source._audio_wav_cache = {}
        path = getattr(source, "path", None)
        if not path or not os.path.exists(path):
            return None
        try:
            if av is not None:
                with av.open(path) as container:
                    if not container.streams.audio:
                        return None
            from pydub import AudioSegment
            seg = AudioSegment.from_file(path)
            if len(seg) > 0:
                source._audio_segment = seg
        except Exception:
            source._audio_segment = None
        return source._audio_segment

    def _get_audio_segment_from(self, start_time: float):
        seg = self._get_source_audio_segment()
        if seg is None:
            return None, 0
        speed = float(self._playback_speed)
        if speed == 0.0:
            return None, 0
        duration = seg.duration_seconds
        if duration <= 0:
            return None, 0
        t = float(start_time)
        if self.loop:
            t = t % duration
        if speed < 0:
            if t <= 1e-6:
                if not self.loop:
                    return None, 0
                t = duration
            end_ms = min(len(seg), max(0, int(round(t * 1000))))
            if end_ms <= 0:
                return None, 0
            sliced = seg[:end_ms]
            scaled = _scale_audio_segment_speed(sliced, speed)
            return scaled, end_ms
        if t < 0 or t >= duration - 1e-6:
            return None, 0
        start_ms = max(0, int(round(t * 1000)))
        if start_ms >= len(seg):
            return None, 0
        sliced = seg if start_ms == 0 else seg[start_ms:]
        scaled = _scale_audio_segment_speed(sliced, speed)
        return scaled, start_ms

    def _get_audio_wav_from(self, start_time: float) -> str | None:
        sliced, start_ms = self._get_audio_segment_from(start_time)
        if sliced is None:
            return None
        cache = self.source._audio_wav_cache
        key = (start_ms, round(float(self._playback_speed), 6))
        if key in cache and os.path.exists(cache[key]):
            return cache[key]
        wav_path = _export_audio_segment_wav(sliced)
        cache[key] = wav_path
        return wav_path

    @staticmethod
    def _audio_mix_goes_nowhere(scene) -> bool:
        """Whether this video's sound, added to scene, would only be mixed into a dead track"""
        interactive = scene.window is not None or getattr(scene, "_scene_source_interactive_audio", False)
        return not interactive and _audio_goes_nowhere(scene)

    def _trigger_video_audio(self, start_video_time: float, time_offset: float = 0.0) -> None:
        scene = self._audio_scene
        if scene is None or self.is_scene or self.live:
            return

        target_scene_time = scene.get_time() + float(time_offset)
        if target_scene_time < 0:
            time_offset = -scene.get_time()
            target_scene_time = 0.0

        interactive_audio = (
            scene.window is not None
            or getattr(scene, "_scene_source_interactive_audio", False)
        )
        if interactive_audio:
            wav_path = self._get_audio_wav_from(start_video_time)
            if wav_path is None:
                return
        else:
            if _audio_goes_nowhere(scene):
                return
            sliced, _ = self._get_audio_segment_from(start_video_time)
            if sliced is None:
                return

        # If replacing an audio event triggered at the exact same scene timestamp
        # (e.g. setup_audio() followed immediately by set_time() or play_from()),
        # undo the previous one cleanly.
        if (
            self._audio_last_scene_time is not None
            and abs(target_scene_time - self._audio_last_scene_time) < 1e-6
        ):
            if interactive_audio:
                proc = self._audio_last_process
                if proc is not None and proc.poll() is None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                if getattr(scene, "_interactive_sound_events", None):
                    scene._interactive_sound_events.pop()
            elif self._audio_prev_fw_state is not None:
                fw = scene.file_writer
                prev_inc, prev_seg, prev_ev_len = self._audio_prev_fw_state
                fw.includes_sound = prev_inc
                if prev_seg is not None:
                    fw.audio_segment = prev_seg
                if hasattr(fw, "audio_events"):
                    del fw.audio_events[prev_ev_len:]

        if not interactive_audio:
            fw = scene.file_writer
            self._audio_prev_fw_state = (
                getattr(fw, "includes_sound", False),
                getattr(fw, "audio_segment", None),
                len(getattr(fw, "audio_events", [])),
            )
            self._audio_last_process = None
            if not getattr(scene, "skip_animations", False):
                seg_to_add = sliced
                if self._audio_gain:
                    seg_to_add = seg_to_add.apply_gain(self._audio_gain)
                scene_time = target_scene_time - getattr(fw, "audio_time_offset", 0.0)
                if hasattr(fw, "audio_events"):
                    fw.audio_events.append((scene_time, seg_to_add, self._audio_gain_to_background))
                    self._audio_tracked_fw_events.append(fw.audio_events[-1])
                fw.add_audio_segment(
                    seg_to_add,
                    scene_time - getattr(fw, "audio_time_offset", 0.0),
                    self._audio_gain_to_background,
                )
        else:
            self._audio_prev_fw_state = None
            prev_proc_len = len(getattr(scene, "_active_sound_processes", []))
            scene.add_sound(
                wav_path,
                time_offset=time_offset,
                gain=self._audio_gain,
                gain_to_background=self._audio_gain_to_background,
            )
            procs = getattr(scene, "_active_sound_processes", [])
            if len(procs) > prev_proc_len:
                self._audio_last_process = procs[-1]
                self._audio_tracked_processes.append(procs[-1])

        self._audio_last_scene_time = target_scene_time
        self._audio_last_video_time = float(start_video_time)
        duration = self.get_duration()
        if duration > 0:
            self._audio_loop_index = int((float(start_video_time) + 1e-6) // duration)

    def _record_audio_opacity(self, opacity: float | None = None, step: bool = False) -> None:
        if not self._sync_volume_with_opacity or self._audio_scene is None:
            return
        t = float(self._audio_scene.get_time())
        op = float(np.clip(self.get_opacity() if opacity is None else opacity, 0.0, 1.0))
        env = self._audio_opacity_envelope
        if step and env and t > env[-1][0] + 1e-6:
            env.append((t, env[-1][1]))
        env.append((t, op))

    def get_opacity(self) -> float:
        return float(np.mean(self.data["opacity"][:, 0]))

    def set_opacity(self, opacity: float, recurse: bool = True):
        res = super().set_opacity(opacity, recurse=recurse)
        self._record_audio_opacity(step=True)
        return res

    def setup_audio(
        self,
        scene: Scene,
        gain: float | None = None,
        gain_to_background: float | None = None,
        sync_volume_with_opacity: bool = False,
    ) -> Self:
        """
        Attach this VideoMobject's audio (if any) to `scene`.

        Supports local video files and Scene-backed videos (`VideoMobject.from_scene`),
        including `loop=True` and `set_time(...)`.

        If `sync_volume_with_opacity=True`, audio amplitude scales linearly with
        the mobject's opacity (e.g. during `FadeIn`, `FadeOut`, or `set_opacity`).
        """
        self._audio_scene = scene
        self._audio_gain = gain
        self._audio_gain_to_background = gain_to_background
        self._sync_volume_with_opacity = bool(sync_volume_with_opacity)
        self._audio_opacity_envelope.clear()

        if self._sync_volume_with_opacity or self.is_scene:
            _register_file_writer_envelope_hook(scene, self)
        if self._sync_volume_with_opacity:
            self._record_audio_opacity()

        if self.is_scene:
            self._scene_source.set_audio_scene(
                scene,
                gain=gain,
                gain_to_background=gain_to_background,
            )
            return self

        if self.live or getattr(scene, "skip_animations", False):
            return self

        if self._audio_mix_goes_nowhere(scene):
            return self

        if self._get_source_audio_segment() is None:
            return self

        self._trigger_video_audio(self.get_time())
        return self

    def remove_audio(self) -> Self:
        """
        Detach this VideoMobject's audio from its scene and cut off any
        currently playing or future scheduled audio from this video.
        """
        envelope = list(self._audio_opacity_envelope) if self._sync_volume_with_opacity else None
        self._sync_volume_with_opacity = False
        self._audio_opacity_envelope.clear()
        if self.is_scene:
            self._scene_source.remove_audio(envelope=envelope)
            self._audio_scene = None
            return self

        scene = self._audio_scene
        self._audio_scene = None
        if scene is not None:
            _stop_video_audio_in_scene(
                scene,
                self._audio_tracked_fw_events,
                self._audio_tracked_processes,
            )
        self._audio_tracked_fw_events.clear()
        self._audio_tracked_processes.clear()
        self._audio_last_process = None
        self._audio_last_scene_time = None
        self._audio_last_video_time = None
        self._audio_prev_fw_state = None
        return self

    # ======================================================================
    # Time/frame control
    # ======================================================================

    def set_time(
        self,
        time: float,
    ):
        """
        Show the frame corresponding to a given time.

        For live sources, Manim's time does not control the device. Instead,
        this method simply refreshes the texture with the latest frame.
        """
        if self.is_scene:
            if getattr(self._scene_source, "_browser_mode", False):
                # Rewinding a scene in the browser is asynchronous
                self.scene_time = max(0.0, float(time))
                self._schedule_scene_sync()
                return self
            self._scene_source.set_time(time)
            self.scene_time = self._scene_source.time
            self.uniforms["frame"] = max(0, self._scene_source.latest_index)
            self.frames.load(self._scene_source.latest_index)
            return self

        if self.live:
            self.uniforms["frame"] = max(
                0,
                self.source.latest_index,
            )
            self.frames.load(self.source.latest_index)
            return self

        if self.source.browser_video is not None:
            self.source.request_frame(
                round(time * float(self.source.frame_rate))
            )
            if self._audio_scene is not None and not self._audio_in_increment:
                self._trigger_video_audio(time)
            return self

        res = self.set_frame(
            time
            * float(
                self.source.frame_rate
            )
        )
        if self._audio_scene is not None and not self._audio_in_increment:
            self._trigger_video_audio(time)
        return res

    def increment_time(
        self,
        dt: float,
    ):
        """
        Advance a video by `dt * playback_speed`.

        For live sources, `playback_speed == 0` freezes the current frame and
        `0 < |playback_speed| < 1` throttles updates.
        """
        speed = self._playback_speed
        scaled_dt = dt * speed

        if self.is_scene:
            if abs(scaled_dt) <= 1e-9:
                return self
            if getattr(self._scene_source, "_browser_mode", False):
                return self
            if scaled_dt > 0:
                self._scene_source.advance(scaled_dt)
            else:
                target = max(0.0, self._scene_source.time + scaled_dt)
                self._scene_source.set_time(target)
            self.scene_time = self._scene_source.time
            self.uniforms["frame"] = max(0, self._scene_source.latest_index)
            self.frames.load(self._scene_source.latest_index)
            return self

        if self.live:
            if speed == 0.0:
                return self
            if 0.0 < abs(speed) < 1.0:
                self._live_time_acc += dt * abs(speed)
                frame_period = 1.0 / max(1.0, float(self.source.frame_rate))
                if self._live_time_acc < frame_period:
                    return self
                self._live_time_acc %= frame_period
            self.frames.load(
                self.source.latest_index
            )
            return self

        if self.source.browser_video is not None:
            if speed < 0.0:
                new_time = self.get_time() + scaled_dt
                self.set_time(new_time)
                return self
            self.source.update_browser_playback()
            self.frames.load(self.source.latest_index)
            return self

        prev_time = self.get_time()
        new_time = prev_time + scaled_dt
        self._audio_in_increment = True
        try:
            res = self.set_time(new_time)
        finally:
            self._audio_in_increment = False

        if self._audio_scene is not None and self.loop and speed != 0.0:
            duration = self.get_duration()
            if duration > 0:
                actual_time = self.get_time()
                loop_idx = int((actual_time + 1e-6) // duration)
                if speed > 0 and loop_idx > self._audio_loop_index:
                    self._audio_loop_index = loop_idx
                    wrapped = max(0.0, actual_time - loop_idx * duration)
                    self._trigger_video_audio(0.0, time_offset=-(wrapped / speed))
                    self._audio_loop_index = loop_idx
                elif speed < 0 and loop_idx < self._audio_loop_index:
                    self._audio_loop_index = loop_idx
                    wrapped = max(0.0, (loop_idx + 1) * duration - actual_time)
                    self._trigger_video_audio(duration, time_offset=-(wrapped / abs(speed)))
                    self._audio_loop_index = loop_idx
        return res

    def _sync_scene_pause_state(self) -> None:
        if not self.is_scene:
            return
        updater_active = (
            not self.updating_suspended
            and self._playback_updater is not None
            and self._playback_updater in self.get_updaters()
        )
        self._scene_source.set_paused(not updater_active)
        self.scene_playing = updater_active

    def add_updater(self, update_func, call: bool = True):
        res = super().add_updater(update_func, call=call)
        self._sync_scene_pause_state()
        return res

    def remove_updater(self, update_func):
        res = super().remove_updater(update_func)
        self._sync_scene_pause_state()
        return res

    def clear_updaters(self, recurse: bool = True):
        res = super().clear_updaters(recurse=recurse)
        self._sync_scene_pause_state()
        return res

    def suspend_updating(self, recurse: bool = True):
        res = super().suspend_updating(recurse=recurse)
        self._sync_scene_pause_state()
        return res

    def resume_updating(self, recurse: bool = True, call_updater: bool = True):
        res = super().resume_updating(recurse=recurse, call_updater=call_updater)
        self._sync_scene_pause_state()
        return res

    async def increment_time_async(
        self,
        dt: float,
    ):
        """Browser-safe asynchronous counterpart of increment_time for embedded scenes."""
        speed = self._playback_speed
        scaled_dt = dt * speed
        if self.is_scene:
            # A seek still bringing the scene where it was is done first: one step at a time
            task = self._scene_sync_task
            if task is not None and not task.done():
                await task
            if abs(scaled_dt) <= 1e-9:
                return self
            if scaled_dt > 0:
                await self._scene_source.advance_async(scaled_dt)
            else:
                self.scene_time = max(0.0, self._scene_source.time + scaled_dt)
                await self._sync_scene_async()
            self.scene_time = self._scene_source.time
            self.uniforms["frame"] = max(0, self._scene_source.latest_index)
            self.frames.load(self._scene_source.latest_index)
            return self
        return self.increment_time(dt)

    def play_from(
        self,
        time: float = 0.0,
        playback_speed: float | None = None,
    ):
        """
        Start playback.

        For live sources this simply installs a refresh updater.
        """
        if playback_speed is not None:
            self.playback_speed = playback_speed

        if self.is_scene:
            if abs(time - self.get_time()) > 1e-9:
                self.set_time(time)
            if self._playback_updater is None:
                if getattr(self._scene_source, "_browser_mode", False):
                    self._playback_updater = _BrowserScenePlayback()
                else:
                    self._playback_updater = lambda mob, dt: mob.increment_time(dt)
            if self._playback_updater in self.get_updaters():
                super().remove_updater(self._playback_updater)
            self._scene_source.set_paused(False)
            return self.add_updater(self._playback_updater, call=False)

        if self.live:
            return self.add_updater(
                lambda mob, dt: mob.increment_time(dt)
            )

        if self.source.browser_video is not None:
            self.source.start_browser_playback(time, playback_speed=self._playback_speed)
            return self.add_updater(
                lambda mob, dt: mob.increment_time(dt)
            )

        self.set_time(time)

        return self.add_updater(
            lambda mob, dt: mob.increment_time(dt)
        )

    def animate_set_time(
        self,
        time: float,
        run_time=None,
        rate_func=linear,
        **kwargs,
    ):
        """
        Animate a normal video to a specified time.

        A live source has no finite timeline, so animate_set_time is invalid
        for live VideoMobjects.
        """
        if self.live:
            raise ValueError(
                "animate_set_time() cannot be used "
                "with a live VideoMobject."
            )

        if run_time is None:
            speed = abs(self._playback_speed)
            diff = abs(time - self.get_time())
            run_time = diff / speed if speed > 1e-9 else diff

        return self.animate(
            run_time=run_time,
            rate_func=rate_func,
        ).set_time(time)

    def set_frame(
        self,
        index: float,
    ):
        """
        Show a frame by frame number.

        For live sources the frame number is controlled by the capture
        device, so this operation simply refreshes the latest frame.
        """
        if self.is_scene:
            self.frames.load(self._scene_source.latest_index)
            return self

        if self.live:
            self.frames.load(
                self.source.latest_index
            )

            return self

        if not self.loop:
            index = np.clip(
                index,
                0,
                self.source.num_frames - 1,
            )

        self.uniforms["frame"] = index
        if self.source.browser_video is not None:
            self.source.request_frame(self.frame_index)

        self.frames.load(
            self.frame_index
        )
        self._record_audio_opacity()

        return self

    def _on_state_restored(self) -> None:
        """
        A saved state of the scene this is in was put back, by the timeline say: the scene it
        plays goes back (or on) to where it was then, scene_time having been put back with it.
        """
        if not self.is_scene:
            return
        # The copy put back plays nothing of its own: playing again, if it was then
        updater = self._playback_updater
        if self.scene_playing and updater is not None and updater not in self.get_updaters():
            self.add_updater(updater, call=False)
        self._sync_scene_pause_state()
        source = self._scene_source
        if abs(source.time - self.scene_time) <= 1e-6:
            return
        if getattr(source, "_browser_mode", False):
            self._schedule_scene_sync()
        else:
            self.set_time(self.scene_time)

    def _schedule_scene_sync(self) -> None:
        """In the browser: bring the scene to scene_time in the background, then redraw"""
        task = self._scene_sync_task
        if task is not None and not task.done():
            return  # it reads scene_time again until it gets there
        import asyncio
        try:
            self._scene_sync_task = asyncio.ensure_future(self._sync_scene_async(redraw=True))
        except RuntimeError:
            self._scene_sync_task = None  # no event loop: the next playback step catches up

    async def _sync_scene_async(self, redraw: bool = False) -> None:
        source = self._scene_source
        for _ in range(8):
            target = max(0.0, float(self.scene_time))
            current = source.time
            if abs(target - current) <= 1e-6:
                break
            if target < current - 1e-9:
                await source._restart_scene_async()
            was_paused = source._paused
            source._paused = False
            try:
                await source.advance_async(target - source.time)
            finally:
                source._paused = was_paused
            if source._finished and not self.loop:
                break  # a scene shorter than that ends where it ends
        self.scene_time = source.time
        self.uniforms["frame"] = max(0, source.latest_index)
        self.frames.load(source.latest_index)
        if redraw:
            from manimlib.scene.timeline import active_timeline
            timeline = active_timeline()
            if timeline is not None and timeline.browsing:
                timeline._draw()

    def get_time(self) -> float:
        """
        Current video time.

        A live source has no meaningful timeline controlled by Manim.
        """
        if self.is_scene:
            return self._scene_source.time

        if self.live:
            return 0.0

        if self.source.browser_video is not None:
            return float(self.source.browser_video.currentTime)

        return float(
            self.uniforms["frame"]
            / self.source.frame_rate
        )

    def get_duration(self) -> float:
        return self.source.duration

    def get_num_frames(self) -> int:
        if self.live:
            return max(
                0,
                self.source.latest_index + 1,
            )

        return self.source.num_frames

    def get_frame_rate(self) -> float:
        return float(
            self.source.frame_rate
        )

    # ======================================================================
    # Pixel access
    # ======================================================================

    def get_pixels(self) -> np.ndarray:
        """
        Straight RGBA pixels of the frame currently shown.
        """
        return self.frames.get_pixels(
            self.frame_index
        )

    def interpolate(
        self,
        mobject1,
        mobject2,
        alpha,
        *args,
        **kwargs,
    ) -> Self:
        """
        Blend as any Mobject does, then ensure that the texture corresponds
        to the resulting frame.

        For live sources this also ensures that interpolation never blocks
        waiting for the device.
        """
        super().interpolate(
            mobject1,
            mobject2,
            alpha,
            *args,
            **kwargs,
        )

        if hasattr(mobject1, "_playback_speed") and hasattr(mobject2, "_playback_speed"):
            self._playback_speed = float(
                (1.0 - alpha) * mobject1._playback_speed + alpha * mobject2._playback_speed
            )
            if getattr(self, "_scene_source", None) is not None:
                self._scene_source.playback_speed = self._playback_speed
            elif self.textures and self.source.browser_video is not None:
                self.source.set_browser_playback_speed(self._playback_speed)

        self.frames.load(
            self.frame_index
        )
        self._record_audio_opacity()

        return self

    @property
    def image(self) -> Image.Image:
        """
        Current frame as a PIL image.
        """
        return Image.fromarray(
            self.get_pixels(),
            mode="RGBA",
        )

    # ======================================================================
    # Embedded scene interactive event forwarding
    # ======================================================================

    def _init_scene_event_listeners(self) -> None:
        self.add_mouse_motion_listner(self._on_scene_mouse_motion)
        self.add_mouse_press_listner(self._on_scene_mouse_press)
        self.add_mouse_release_listner(self._on_scene_mouse_release)
        self.add_mouse_drag_listner(self._on_scene_mouse_drag)
        self.add_mouse_scroll_listner(self._on_scene_mouse_scroll)
        self.add_key_press_listner(self._on_scene_key_press)
        self.add_key_release_listner(self._on_scene_key_release)

    def _map_point_to_scene(self, point: np.ndarray) -> np.ndarray:
        scene = self.scene
        if scene is None:
            return np.zeros(3)
        points = self.get_points()
        p_ul, p_dl, p_ur = points[0], points[1], points[2]
        vec_u = p_ur - p_ul
        vec_v = p_dl - p_ul
        uu = float(np.dot(vec_u, vec_u))
        vv = float(np.dot(vec_v, vec_v))
        rel = point - p_ul
        u = float(np.dot(rel, vec_u)) / uu if uu > 1e-12 else 0.5
        v = float(np.dot(rel, vec_v)) / vv if vv > 1e-12 else 0.5
        coords = np.array([
            (u - 0.5) * FRAME_WIDTH,
            (0.5 - v) * FRAME_HEIGHT,
            0.0,
        ])
        return scene.camera.frame.from_fixed_frame_point(coords, relative=False)

    def _forward_scene_event(self, method_name: str, *args) -> None:
        if not self.is_scene or getattr(VideoMobject, "_active_event_target", None) is not None:
            return
        scene = self.scene
        if scene is None:
            return
        VideoMobject._active_event_target = self
        had_window = scene.window is not None
        if not had_window:
            scene.window = _InnerWindowProxy(scene)
        try:
            getattr(scene, method_name)(*args)
        finally:
            if not had_window:
                scene.window = None
            VideoMobject._active_event_target = None
        self._scene_source.capture_frame()
        self.uniforms["frame"] = max(0, self._scene_source.latest_index)
        self.frames.load(self._scene_source.latest_index)

    def _on_scene_mouse_motion(self, mob, event_data: dict):
        if getattr(VideoMobject, "_active_event_target", None) is not None:
            return None
        point = event_data["point"]
        d_point = event_data["d_point"]
        inner_point = self._map_point_to_scene(point)
        inner_d_point = self._map_point_to_scene(point + d_point) - inner_point
        self._forward_scene_event("on_mouse_motion", inner_point, inner_d_point)
        return False

    def _on_scene_mouse_press(self, mob, event_data: dict):
        if getattr(VideoMobject, "_active_event_target", None) is not None:
            return None
        inner_point = self._map_point_to_scene(event_data["point"])
        self._forward_scene_event(
            "on_mouse_press",
            inner_point,
            event_data["button"],
            event_data["mods"],
        )
        return False

    def _on_scene_mouse_release(self, mob, event_data: dict):
        if getattr(VideoMobject, "_active_event_target", None) is not None:
            return None
        inner_point = self._map_point_to_scene(event_data["point"])
        self._forward_scene_event(
            "on_mouse_release",
            inner_point,
            event_data["button"],
            event_data["mods"],
        )
        return False

    def _on_scene_mouse_drag(self, mob, event_data: dict):
        if getattr(VideoMobject, "_active_event_target", None) is not None:
            return None
        point = event_data["point"]
        d_point = event_data["d_point"]
        inner_point = self._map_point_to_scene(point)
        inner_d_point = self._map_point_to_scene(point + d_point) - inner_point
        self._forward_scene_event(
            "on_mouse_drag",
            inner_point,
            inner_d_point,
            event_data["buttons"],
            event_data["modifiers"],
        )
        return False

    def _on_scene_mouse_scroll(self, mob, event_data: dict):
        if getattr(VideoMobject, "_active_event_target", None) is not None:
            return None
        scene = self.scene
        if scene is None:
            return None
        point = event_data["point"]
        offset = event_data["offset"]
        inner_point = self._map_point_to_scene(point)
        inner_offset = self._map_point_to_scene(point + offset) - inner_point
        px_per_unit = (
            scene.camera.get_pixel_height()
            / max(1e-6, scene.camera.get_frame_height())
        )
        self._forward_scene_event(
            "on_mouse_scroll",
            inner_point,
            inner_offset,
            float(inner_offset[0] * px_per_unit),
            float(inner_offset[1] * px_per_unit),
        )
        return False

    def _on_scene_key_press(self, mob, event_data: dict) -> None:
        self._forward_scene_event(
            "on_key_press",
            event_data["symbol"],
            event_data["modifiers"],
        )

    def _on_scene_key_release(self, mob, event_data: dict) -> None:
        self._forward_scene_event(
            "on_key_release",
            event_data["symbol"],
            event_data["modifiers"],
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2.5" y="4" width="19" height="16" rx="1.5" fill="#94A3B8"/>'
        '<rect x="4" y="5" width="1.8" height="1.6" rx="0.3" fill="#0F172A"/>'
        '<rect x="4" y="17.4" width="1.8" height="1.6" rx="0.3" fill="#0F172A"/>'
        '<rect x="7.6" y="5" width="1.8" height="1.6" rx="0.3" fill="#0F172A"/>'
        '<rect x="7.6" y="17.4" width="1.8" height="1.6" rx="0.3" fill="#0F172A"/>'
        '<rect x="11.2" y="5" width="1.8" height="1.6" rx="0.3" fill="#0F172A"/>'
        '<rect x="11.2" y="17.4" width="1.8" height="1.6" rx="0.3" fill="#0F172A"/>'
        '<rect x="14.8" y="5" width="1.8" height="1.6" rx="0.3" fill="#0F172A"/>'
        '<rect x="14.8" y="17.4" width="1.8" height="1.6" rx="0.3" fill="#0F172A"/>'
        '<rect x="18.4" y="5" width="1.8" height="1.6" rx="0.3" fill="#0F172A"/>'
        '<rect x="18.4" y="17.4" width="1.8" height="1.6" rx="0.3" fill="#0F172A"/>'
        '<rect x="2.5" y="7.6" width="19" height="8.8" fill="#1E293B"/>'
        '<path d="M10.2 9.2L15.2 12L10.2 14.8Z" fill="#DDDDDD"/>'
        '</svg>'
    )


class Sprite(VideoMobject):
    """
    A VideoMobject read nearest pixel rather than blended, keeping pixel art
    crisp however far it is scaled up.
    """

    texture_filter: str = "nearest"
    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<g fill="#FC6255">'
        '<rect x="6" y="5" width="2" height="2"/>'
        '<rect x="8" y="5" width="2" height="2"/>'
        '<rect x="14" y="5" width="2" height="2"/>'
        '<rect x="16" y="5" width="2" height="2"/>'
        '<rect x="4" y="7" width="2" height="2"/>'
        '<rect x="6" y="7" width="2" height="2"/>'
        '<rect x="8" y="7" width="2" height="2"/>'
        '<rect x="10" y="7" width="2" height="2"/>'
        '<rect x="12" y="7" width="2" height="2"/>'
        '<rect x="14" y="7" width="2" height="2"/>'
        '<rect x="16" y="7" width="2" height="2"/>'
        '<rect x="18" y="7" width="2" height="2"/>'
        '<rect x="4" y="9" width="2" height="2"/>'
        '<rect x="6" y="9" width="2" height="2"/>'
        '<rect x="8" y="9" width="2" height="2"/>'
        '<rect x="10" y="9" width="2" height="2"/>'
        '<rect x="12" y="9" width="2" height="2"/>'
        '<rect x="14" y="9" width="2" height="2"/>'
        '<rect x="16" y="9" width="2" height="2"/>'
        '<rect x="18" y="9" width="2" height="2"/>'
        '<rect x="4" y="11" width="2" height="2"/>'
        '<rect x="6" y="11" width="2" height="2"/>'
        '<rect x="8" y="11" width="2" height="2"/>'
        '<rect x="10" y="11" width="2" height="2"/>'
        '<rect x="12" y="11" width="2" height="2"/>'
        '<rect x="14" y="11" width="2" height="2"/>'
        '<rect x="16" y="11" width="2" height="2"/>'
        '<rect x="18" y="11" width="2" height="2"/>'
        '<rect x="6" y="13" width="2" height="2"/>'
        '<rect x="8" y="13" width="2" height="2"/>'
        '<rect x="10" y="13" width="2" height="2"/>'
        '<rect x="12" y="13" width="2" height="2"/>'
        '<rect x="14" y="13" width="2" height="2"/>'
        '<rect x="16" y="13" width="2" height="2"/>'
        '<rect x="8" y="15" width="2" height="2"/>'
        '<rect x="10" y="15" width="2" height="2"/>'
        '<rect x="12" y="15" width="2" height="2"/>'
        '<rect x="14" y="15" width="2" height="2"/>'
        '<rect x="10" y="17" width="2" height="2"/>'
        '<rect x="12" y="17" width="2" height="2"/>'
        '</g>'
        '<rect x="6" y="7" width="2" height="2" fill="#FFFFFF"/>'
        '</svg>'
    )
