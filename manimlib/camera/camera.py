from __future__ import annotations

from contextlib import contextmanager

import queue
import sys
import threading
import time

import numpy as np
import wgpu
from PIL import Image

from manimlib.camera.camera_frame import CameraFrame
from manimlib.constants import BLACK
from manimlib.constants import DEFAULT_RESOLUTION
from manimlib.constants import FRAME_HEIGHT
from manimlib.constants import FRAME_WIDTH
from manimlib.mobject.mobject import Mobject
from manimlib.mobject.mobject import Point
from manimlib.renderer.gpu import Gpu
from manimlib.renderer.pipeline import COLOR_FORMAT
from manimlib.renderer.pipeline import DEPTH_STENCIL_FORMAT
from manimlib.renderer.renderer import Renderer
from manimlib.utils.color import color_to_rgba
from manimlib.typing import UnsignedFloat, UnsignedInt

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Opacity
    from typing import Any, Callable, Iterable, Optional, Sequence
    from manimlib.typing import ManimColor, Vect3
    from manimlib.window import Window


class FrameStream(object):
    """
    Frames off the gpu and into somewhere they are being written, staying a frame behind so
    that the copy of one happens while the next is being drawn.

    Getting a frame back means copying the texture into a buffer the cpu can read, which the
    gpu cannot do until it has finished drawing, so asking and reading in one breath waits, as
    Camera.get_frame_bytes does. Here the copy is only asked for, and what gets written is the
    frame before it, whose copy has had a whole frame's drawing to finish.

    Frames still go to the same place in the same order. Whoever is writing them has only to
    drain what is in flight before closing, see SceneFileWriter.close_movie_pipe.
    """

    def __init__(self, camera: Camera, sink, behind: int = 1):
        self.camera = camera
        self.sink = sink
        self.behind = behind
        self.device = camera.gpu.device
        self.queue = camera.gpu.queue
        # Settled here rather than read afresh, since whatever is being written was opened
        # expecting frames of one size
        self.width, self.height = camera.get_pixel_shape()
        self.row = 4 * self.width
        # A texture copy leaves each row a multiple of 256 bytes from the next, so rows come
        # back with padding on the end of them unless the width happens to suit
        self.padded_row = self.row + (-self.row % 256)
        # One buffer per frame in flight, one to be copying into, and, since a frame is
        # written straight out of the buffer it was read into rather than out of a copy of
        # it, one for each frame queued for the writer and the one it is writing: a frame's
        # worth of memory each, so 33MB apiece at 4k
        self.buffers = [
            self.device.create_buffer(
                size=self.padded_row * self.height,
                usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
            )
            for _ in range(behind + 1 + self.QUEUED_FRAMES + 1)
        ]
        # Set while a buffer is free to receive a copy, cleared from when it is asked for until
        # whoever wrote out the frame in it has unmapped it
        self.free = [threading.Event() for _ in self.buffers]
        for event in self.free:
            event.set()
        # Which buffers are waiting to be read, oldest first, and how many have been asked
        # for, counted so that no buffer receives a copy while still mapped from an earlier
        # frame
        self.waiting: list = []
        self.asked = 0
        # What writes the frames to the sink, started with the first of them, see
        # hand_to_writer
        self.writer: threading.Thread | None = None
        self.pending: queue.Queue | None = None
        self.writer_error: BaseException | None = None

    def send(self) -> None:
        """Asks for the frame as it stands, and writes whichever one is ready"""
        index = self.asked % len(self.buffers)
        buffer = self.buffers[index]
        self.asked += 1
        # The writer may still be writing an earlier frame out of it
        self.free[index].wait()
        self.free[index].clear()
        encoder = self.device.create_command_encoder()
        encoder.copy_texture_to_buffer(
            {"texture": self.camera.color_texture, "mip_level": 0, "origin": (0, 0, 0)},
            {"buffer": buffer, "offset": 0,
             "bytes_per_row": self.padded_row, "rows_per_image": self.height},
            (self.width, self.height, 1),
        )
        self.queue.submit([encoder.finish()])
        self.waiting.append((index, self.map_for_reading(buffer)))
        if len(self.waiting) > self.behind:
            self.write_oldest()

    # Whether wgpu takes the mode map_for_reading asks for, settled the first time it is asked
    nosync_works: bool | None = None

    def map_for_reading(self, buffer):
        """
        Maps a buffer the frame has just been copied into for reading.

        Mapped plainly, wgpu first submits an empty command buffer of its own, against
        reading memory no submission has touched coming back as zeros (gfx-rs/wgpu-native#305).
        Here the copy into it has just been submitted on the same queue, which the map waits
        on, so that is a third encoder and submit per frame for nothing. "READ_NOSYNC" is
        the same map without it; a wgpu which does not know it gets the plain one.
        """
        if FrameStream.nosync_works is not False:
            try:
                promise = buffer.map_async("READ_NOSYNC", 0, buffer.size)
                FrameStream.nosync_works = True
                return promise
            except (ValueError, KeyError, AttributeError, TypeError):
                FrameStream.nosync_works = False
        return buffer.map_async("READ", 0, buffer.size)

    def drain(self) -> None:
        """
        Writes every frame still in flight. Whatever is being written to has to be told this
        before it is closed, or the last frames of it are the ones which never arrive.
        """
        while self.waiting:
            self.write_oldest()
        if self.writer is not None:
            self.pending.put(None)
            self.writer.join()
            self.writer = None
        self.raise_writer_error()

    def write_oldest(self) -> None:
        index, promise = self.waiting.pop(0)
        promise.sync_wait()
        frame = self.buffers[index].read_mapped(copy=False)
        if self.padded_row > self.row:
            rows = np.frombuffer(frame, np.uint8).reshape((self.height, self.padded_row))
            frame = rows[:, :self.row].tobytes()
            self.release(index)
            index = None
        # Otherwise the frame is handed over as the view onto the buffer it is, which whoever
        # writes it unmaps once it has, see release
        self.hand_to_writer(frame, index)

    def release(self, index: int | None) -> None:
        """Unmaps a buffer whose frame has been written, ready for another"""
        if index is None:
            return
        self.buffers[index].unmap()
        self.free[index].set()

    """
    A pipe takes a frame only as fast as whatever is on the other end of it reads, which for
    ffmpeg means as fast as it encodes. Writing from here would leave drawing waiting on the
    encoder every frame, so frames go to a thread which does the writing, in the same order,
    while the next ones are drawn. A few frames may queue up, past which drawing waits after
    all, which keeps memory bounded when the encoder is the slower of the two.
    """
    QUEUED_FRAMES = 3

    def hand_to_writer(self, frame, index: int | None = None) -> None:
        try:
            self.raise_writer_error()
        except BaseException:
            self.release(index)
            raise
        if sys.platform == "emscripten":
            # No threads to hand anything to in the browser
            try:
                self.sink.write(frame)
            finally:
                self.release(index)
            return
        if self.writer is None:
            self.pending = queue.Queue(maxsize=self.QUEUED_FRAMES)
            self.writer = threading.Thread(target=self.write_frames, daemon=True)
            self.writer.start()
        self.pending.put((frame, index))

    def write_frames(self) -> None:
        while True:
            item = self.pending.get()
            if item is None:
                return
            frame, index = item
            try:
                if self.writer_error is None:
                    self.sink.write(frame)
                # Otherwise nothing more can be written, but the frames still arriving are
                # taken off the queue so that whoever is putting them there is not left waiting
            except BaseException as error:
                self.writer_error = error
            finally:
                del frame
                self.release(index)

    def raise_writer_error(self) -> None:
        if self.writer_error is not None:
            error, self.writer_error = self.writer_error, None
            raise error


"""
Scenes embedded in others, see VideoMobject.from_scene, move on in steps of their own, often
several for each frame of the scene showing them, and only the last of those steps is ever
seen. So stepping one only says that it has a frame due, by putting it here, and the drawing
waits until something is about to look at it: the next capture by a camera not itself being
drawn on behalf of one of these, see flush_pending_captures.
"""
PENDING_CAPTURES: list = []
_flushing = False


def request_capture(source: Any) -> None:
    PENDING_CAPTURES.append(source)


def flush_pending_captures() -> None:
    """
    Draws every embedded scene with a frame due. A scene is drawn only after every scene it
    shows, which sits deeper than it does, so that each reads the frame its embedded scenes
    have now rather than the one before. The drawing done here asks for nothing more of this,
    since all of it was due by the time it began.
    """
    global _flushing
    if _flushing or not PENDING_CAPTURES:
        return
    _flushing = True
    try:
        while PENDING_CAPTURES:
            deepest = max(PENDING_CAPTURES, key=lambda source: source.capture_depth)
            PENDING_CAPTURES.remove(deepest)
            deepest.render_pending_frame()
    finally:
        _flushing = False


class Camera(object):
    def __init__(
        self,
        window: Optional[Window] = None,
        frame_config: dict = dict(),
        # Note: frame height and width will be resized to match this resolution aspect ratio
        resolution=DEFAULT_RESOLUTION,
        fps: int = 30,
        background_color: ManimColor = BLACK,
        background_opacity: Opacity = 1.0,
        light_source_position: Vect3 = np.array([-10, 10, 10]),
        bundle_draws: bool = True,
        draw_together: bool = True,
        # Although vector graphics handle antialiasing fine
        # without multisampling, for 3d scenes one might want
        # to set samples to be greater than 0.
        samples: UnsignedInt = 0,
        vfx: Optional[Iterable[Any]] = None,
        post_process: Optional[Iterable[Any]] = None,
        gpu: Optional[Gpu] = None,
    ):
        self.window = window
        self._shared_gpu = gpu
        self.default_pixel_shape = resolution  # Rename?
        self.fps = fps
        self.light_source_position = light_source_position
        self.samples = samples
        self.bundle_draws = bundle_draws
        self.draw_together = draw_together

        self.background_rgba: list[float] = list(color_to_rgba(
            background_color, background_opacity
        ))
        # Where a window is showing the scene, frames are drawn at its size rather than at
        # the resolution they are written at, since drawing 4k to shrink into a small window
        # costs more than it shows. See at_output_resolution for the exception.
        self.draw_at_window_size = window is not None
        self.pixel_shape = (0, 0)
        self.init_frame(**frame_config)
        self.init_renderer()
        self.init_target()
        self.init_light_source()

        if vfx is not None:
            self.add_vfx(vfx)
        if post_process is not None:
            self.add_vfx(post_process)

    def init_frame(self, **config) -> None:
        self.frame = CameraFrame(**config)

    def init_renderer(self) -> None:
        # A window's surface can be configured for one device only, so a scene shown in one
        # draws through the device it already holds rather than bringing another, see
        # Window.configure. That also spares every scene after the first the compiling of
        # every pipeline again, those being kept on the device.
        if self.window is not None:
            self.gpu = self.window.gpu
        elif self._shared_gpu is not None:
            self.gpu = self._shared_gpu
        else:
            self.gpu = Gpu()
        self.renderer = Renderer(
            self.gpu, bundle=self.bundle_draws, together=self.draw_together,
        )
        self.renderer.camera = self

    def get_target_shape(self) -> tuple[int, int]:
        if self.draw_at_window_size and self.window is not None:
            width, height = self.window.get_size()
            if width <= 0 or height <= 0:
                if self.pixel_shape[0] > 0 and self.pixel_shape[1] > 0:
                    return self.pixel_shape
                return self.default_pixel_shape
            return (width, height)
        return self.default_pixel_shape

    def resize_target(self) -> None:
        """
        Makes what a frame is drawn into the size it ought to be, which changes when the
        window is resized or when a frame is wanted at the resolution it will be written at.
        """
        if self.get_target_shape() != self.pixel_shape:
            self.init_target()

    @contextmanager
    def at_output_resolution(self):
        """
        Draws at the resolution frames are written at rather than at the window's size, for
        as long as the block lasts. Without a window the two are already the same.

        The target is resized here rather than at the next capture, since whatever the block
        does may well ask how big a frame is before drawing one, as opening a movie pipe does.
        """
        was_at_window_size = self.draw_at_window_size
        self.draw_at_window_size = False
        self.resize_target()
        try:
            yield
        finally:
            self.draw_at_window_size = was_at_window_size
            self.resize_target()

    def init_target(self) -> None:
        """
        What every frame is drawn into: one color texture and one depth-stencil texture. Where
        samples are being taken there is a second color texture holding them, which the first
        is resolved down to.
        """
        device = self.gpu.device
        width, height = self.get_target_shape()
        width, height = max(1, int(width)), max(1, int(height))
        self.pixel_shape = (width, height)
        if hasattr(self, "frame") and self.frame is not None:
            self.resize_frame_shape(fixed_dimension=True)
        samples = self.gpu.samples = max(1, self.samples)

        self.color_texture = device.create_texture(
            size=(width, height, 1),
            format=COLOR_FORMAT,
            usage=(
                wgpu.TextureUsage.RENDER_ATTACHMENT
                | wgpu.TextureUsage.COPY_SRC
                | wgpu.TextureUsage.TEXTURE_BINDING
            ),
        )
        self.multisample_texture = None
        if samples > 1:
            self.multisample_texture = device.create_texture(
                size=(width, height, 1),
                format=COLOR_FORMAT,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
                sample_count=samples,
            )
        self.depth_stencil_texture = device.create_texture(
            size=(width, height, 1),
            format=DEPTH_STENCIL_FORMAT,
            # Read back by a depth of field, see manimlib.camera.cinematography
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
            sample_count=samples,
        )

        # A view onto a texture is the same every frame, so they are made along with it
        drawn_into = self.multisample_texture or self.color_texture
        self.color_view = drawn_into.create_view()
        self.resolve_view = self.color_texture.create_view() if samples > 1 else None
        self.depth_stencil_view = self.depth_stencil_texture.create_view()
        # What a finished frame is read from, which is where samples end up rather than
        # where they are taken
        self.frame_view = self.color_texture.create_view()

    def init_light_source(self) -> None:
        self.light_source = Point(self.light_source_position)

    def get_attachments(self) -> dict:
        """
        The textures a frame is drawn into, and what to do with what they already hold.
        Beginning the pass is what clears them.
        """
        return {
            "color_attachments": [{
                "view": self.color_view,
                "resolve_target": self.resolve_view,
                "clear_value": tuple(self.background_rgba),
                "load_op": wgpu.LoadOp.clear,
                "store_op": wgpu.StoreOp.store,
            }],
            "depth_stencil_attachment": {
                "view": self.depth_stencil_view,
                "depth_clear_value": 1.0,
                "depth_load_op": wgpu.LoadOp.clear,
                "depth_store_op": wgpu.StoreOp.store,
                "stencil_clear_value": 0,
                "stencil_load_op": wgpu.LoadOp.clear,
                "stencil_store_op": wgpu.StoreOp.store,
            },
        }

    def get_frame_bytes(self) -> memoryview:
        """
        The frame as it stands, four bytes to a pixel, a row at a time from the top, as a view
        onto what came off the gpu rather than a copy of it.
        """
        width, height = self.pixel_shape
        return self.gpu.queue.read_texture(
            {"texture": self.color_texture, "mip_level": 0, "origin": (0, 0, 0)},
            {"offset": 0, "bytes_per_row": 4 * width, "rows_per_image": height},
            (width, height, 1),
        )

    def get_image(self) -> Image.Image:
        return Image.frombytes("RGBA", self.pixel_shape, self.get_frame_bytes())

    # Getting camera attributes
    def get_pixel_size(self) -> float:
        return self.frame.get_width() / self.get_pixel_shape()[0]

    def get_pixel_shape(self) -> tuple[int, int]:
        return self.pixel_shape

    def get_pixel_width(self) -> int:
        return self.get_pixel_shape()[0]

    def get_pixel_height(self) -> int:
        return self.get_pixel_shape()[1]

    def get_aspect_ratio(self):
        pw, ph = self.get_pixel_shape()
        return pw / ph

    def get_frame_height(self) -> float:
        return self.frame.get_height()

    def get_frame_width(self) -> float:
        return self.frame.get_width()

    def get_frame_shape(self) -> tuple[float, float]:
        return (self.get_frame_width(), self.get_frame_height())

    def get_frame_center(self) -> np.ndarray:
        return self.frame.get_center()

    def get_location(self) -> tuple[float, float, float]:
        return self.frame.get_implied_camera_location()

    def resize_frame_shape(self, fixed_dimension: bool = False) -> None:
        """
        Changes frame_shape to match the aspect ratio
        of the pixels, where fixed_dimension determines
        whether frame_height or frame_width
        remains fixed while the other changes accordingly.
        """
        frame_height = self.get_frame_height()
        frame_width = self.get_frame_width()
        aspect_ratio = self.get_aspect_ratio()
        if not fixed_dimension:
            frame_height = frame_width / aspect_ratio
        else:
            frame_width = aspect_ratio * frame_height
        self.frame.set_height(frame_height, stretch=True)
        self.frame.set_width(frame_width, stretch=True)

    # Rendering
    def capture(self, *mobjects: Mobject) -> None:
        if self.draw_at_window_size and self.window is not None:
            if sys.platform == "emscripten":
                self.window.sync_canvas_attributes()
            width, height = self.window.get_size()
            if width <= 0 or height <= 0:
                self.window.poll_events()
                return
        performance = getattr(self, "performance", None)
        start = time.perf_counter()
        flush_pending_captures()
        self.resize_target()
        self.collect_lights(mobjects)
        self.refresh_uniforms()
        self.gpu.send_frame_uniforms()
        self.renderer.draw(mobjects, self.get_attachments())
        drawn = time.perf_counter()
        if self.window is not None:
            self.window.show(self.frame_view)
        if performance is not None:
            # Showing waits on the gpu and the screen, see manimlib.scene.performance
            performance.add("draw", (drawn - start) * 1000)
            performance.add("present", (time.perf_counter() - drawn) * 1000)

    def collect_lights(self, mobjects) -> None:
        """
        The lights among what is drawn, see mobject.lights, the meshes casting shadows, and the
        meshes drawn into the scene reflection buffer, for refresh_uniforms and the renderer
        """
        from manimlib.mobject.lights import Light, MAX_LIGHTS, _EmissiveProbe
        from manimlib.mobject.mesh3d import Mesh3D
        self.lights = []
        casters = []
        meshes = []
        seen: set[int] = set()
        for top in mobjects:
            for mob in top.get_family():
                mid = id(mob)
                if mid in seen or getattr(mob, "hidden", False):
                    continue
                seen.add(mid)
                if isinstance(mob, Light):
                    self.lights.append(mob)
                elif isinstance(mob, Mesh3D) and mob.has_points() and len(mob.data) > 6:
                    meshes.append(mob)
                    if mob.casts_shadows:
                        casters.append(mob)
        lit_scene = bool(self.lights) or getattr(self, "environment", None) is not None
        if lit_scene and meshes and len(self.lights) < MAX_LIGHTS:
            # Emissive meshes radiate soft local light onto nearby surfaces and poles
            for mob in meshes:
                if len(self.lights) >= MAX_LIGHTS:
                    break
                em = mob.uniforms["emissive"][:3]
                peak = float(np.max(em))
                if peak <= 0.02 or not getattr(mob, "emits_light", True):
                    continue
                bb = mob.get_bounding_box()
                span = float(np.linalg.norm(bb[2] - bb[0]))
                if span <= 1e-4:
                    continue
                scale = min(0.45, 0.12 + 0.10 * min(span, 3.5))
                radius = float(np.clip(span * 0.75 + 0.9, 1.2, 4.0))
                self.lights.append(_EmissiveProbe(bb[1], em * scale, radius))
        self.shadow_casters = casters if self.lights else []
        if self.shadow_casters:
            boxes = np.array([m.get_bounding_box() for m in self.shadow_casters])
            self.shadow_box = np.array([boxes[:, 0].min(axis=0), boxes[:, 2].max(axis=0)])
        else:
            self.shadow_box = None
        has_reflective = lit_scene and any(
            m.material.metallic > 0.02 or m.material.roughness < 0.78 for m in meshes
        )
        self.reflection_meshes = [m for m in meshes if getattr(m, "reflected", True)] if has_reflective else []

    def set_shadow_map_size(self, size: UnsignedInt) -> None:
        """
        How many texels a side the shadow maps have: more for sharp shadows over a big scene,
        a city say, at some cost; 1024 unless set
        """
        self.gpu.set_shadow_map_size(size)
        self.renderer._shadow_signature = None

    def set_environment(
        self,
        image=None,
        intensity: float = 1.0,
        rotation: float = 0.0,
    ) -> None:
        """What Mesh3D reflects and is lit by from all round, see Scene.set_environment"""
        from manimlib.mobject.materials import texture_path
        self.environment = None if image is None else (texture_path(image), float(intensity), float(rotation))

    def refresh_uniforms(self) -> None:
        """
        What every shader reads about where the frame, the camera and the light are,
        written into the block they all share, see Gpu.
        """
        from manimlib.mobject.lights import light_uniforms
        frame = self.frame
        lu = light_uniforms(getattr(self, "lights", []), getattr(self, "shadow_box", None))
        refl_meshes = getattr(self, "reflection_meshes", [])
        if refl_meshes:
            lu["shadow_info"][3] = 1.0
        frame_scale = frame.get_scale()
        unit_frame_w = max(frame.get_width() / max(frame_scale, 1e-8), 1e-6)
        unit_frame_h = max(frame.get_height() / max(frame_scale, 1e-8), 1e-6)
        self.gpu.frame_uniforms.update(
            view=frame.get_view_matrix().T.flatten(),
            frame_scale=frame_scale,
            frame_rescale_factors=(
                2.0 / unit_frame_w,
                2.0 / unit_frame_h,
                frame_scale / frame.get_focal_distance(),
            ),
            pixel_size=self.get_pixel_size(),
            camera_position=frame.get_implied_camera_location(),
            light_position=self.light_source.get_location(),
            **lu,
            environment=self.environment_uniforms(),
        )
        # What the shadow maps were drawn from, for drawing them again only when it changes,
        # see Renderer.render_shadows
        uniforms = self.gpu.frame_uniforms
        casters = getattr(self, "shadow_casters", [])
        self.gpu.shadow_count = int(uniforms["shadow_info"][1])
        self.gpu.shadow_casters = casters
        self.gpu.shadow_signature = (
            uniforms["shadow_matrices"].tobytes(),
            # A mesh moved by its transform, see Mesh3D.set_transform, casts its shadow elsewhere
            tuple((id(m), m.data.version, m.uniforms.version) for m in casters),
        )
        self.gpu.reflection_meshes = refl_meshes

    def environment_uniforms(self) -> list[float]:
        environment = getattr(self, "environment", None)
        self.gpu.set_environment(environment[0] if environment else None)
        if environment is None:
            return [0.0, 0.0, 1.0, 0.0]
        return [1.0, environment[1], float(self.gpu.environment_levels), environment[2]]

    # Full-frame post-processing effects (delegated to self.frame)
    def add_vfx(self, *effects: Any) -> Camera:
        self.frame.add_vfx(*effects)
        return self

    def remove_vfx(self, effect_type_or_name: Any = None) -> Camera:
        self.frame.remove_vfx(effect_type_or_name)
        return self

    def clear_vfx(self) -> Camera:
        self.frame.clear_vfx()
        return self

    def has_vfx(self) -> bool:
        return self.frame.has_vfx()

    def get_vfx_list(self) -> list[Any]:
        return self.frame.get_vfx_list()

    add_post_process = add_vfx
    remove_post_process = remove_vfx
    clear_post_process = clear_vfx
    has_post_process = has_vfx
    get_post_process_list = get_vfx_list

    def set_mask(
        self,
        mask: Mobject | Sequence[Mobject],
        invert: bool = False,
        use_luminance: bool = False,
        mode: str = "intersect",
    ) -> Camera:
        self.frame.set_mask(mask, invert=invert, use_luminance=use_luminance, mode=mode)
        return self

    def add_mask(
        self,
        mask: Mobject | Sequence[Mobject],
        invert: bool = False,
        use_luminance: bool = False,
        mode: str = "intersect",
    ) -> Camera:
        self.frame.add_mask(mask, invert=invert, use_luminance=use_luminance, mode=mode)
        return self

    def remove_mask(self, mask: Mobject | None = None) -> Camera:
        self.frame.remove_mask(mask)
        return self

    def set_gaussian_blur(self, radius: UnsignedFloat = 12.0, downscale: float = 1.0) -> Camera:
        self.frame.set_gaussian_blur(radius=radius, downscale=downscale)
        return self

    def set_grain(self, intensity: float = 0.08, speed: float = 24.0, colored: bool = False) -> Camera:
        self.frame.set_grain(intensity=intensity, speed=speed, colored=colored)
        return self

    def set_vignette(
        self,
        radius: UnsignedFloat = 0.5,
        softness: float = 0.45,
        intensity: float = 0.7,
        center: Sequence[float] = (0.5, 0.5),
        color: Sequence[float] | str | None = None,
        keep_circular: bool = True,
    ) -> Camera:
        self.frame.set_vignette(
            radius=radius, softness=softness, intensity=intensity,
            center=center, color=color, keep_circular=keep_circular,
        )
        return self

    def set_drop_shadow(
        self,
        offset: Sequence[float] = (6.0, -6.0),
        radius: UnsignedFloat = 12.0,
        opacity: float = 0.75,
        color: Sequence[float] | str | None = None,
        shadow_only: bool = False,
    ) -> Camera:
        self.frame.set_drop_shadow(
            offset=offset, radius=radius, opacity=opacity,
            color=color, shadow_only=shadow_only,
        )
        return self

    def set_liquid_glass(self, **kwargs: Any) -> Camera:
        self.frame.set_liquid_glass(**kwargs)
        return self

    def set_glow(
        self,
        radius: UnsignedFloat = 30.0,
        intensity: float = 1.5,
        threshold: float = 0.0,
        softness: float = 0.5,
        color: Sequence[float] | str | None = None,
    ) -> Camera:
        self.frame.set_glow(
            radius=radius, intensity=intensity, threshold=threshold,
            softness=softness, color=color,
        )
        return self

    def set_glitch(
        self,
        intensity: float = 0.6,
        speed: float = 8.0,
        slice_height: UnsignedFloat = 16.0,
    ) -> Camera:
        self.frame.set_glitch(intensity=intensity, speed=speed, slice_height=slice_height)
        return self

    def set_chromatic_aberration(self, offset: float = 0.02) -> Camera:
        self.frame.set_chromatic_aberration(offset=offset)
        return self

    def set_motion_blur(
        self,
        direction: Sequence[float] | None = None,
        strength: float = 1.0,
        auto_direction: bool | None = None,
        max_blur: float = 0.25,
    ) -> Camera:
        self.frame.set_motion_blur(
            direction=direction, strength=strength,
            auto_direction=auto_direction, max_blur=max_blur,
        )
        return self

    def set_zoom_blur(
        self,
        strength: float = 1.0,
        center: Sequence[float] | None = None,
        uv_center: Sequence[float] | None = None,
        decay: float = 0.98,
        mode: str = "auto",
        auto_scale: bool = True,
        max_blur: float = 0.45,
    ) -> Camera:
        self.frame.set_zoom_blur(
            strength=strength, center=center, uv_center=uv_center,
            decay=decay, mode=mode, auto_scale=auto_scale, max_blur=max_blur,
        )
        return self

    def set_custom_vfx(
        self,
        fragment_wgsl: str,
        uniforms: Any = None,
        **kwargs: Any,
    ) -> Camera:
        self.frame.set_custom_vfx(fragment_wgsl, uniforms=uniforms, **kwargs)
        return self


# Mostly just defined so old scenes don't break
class ThreeDCamera(Camera):
    def __init__(self, samples: UnsignedInt = 4, **kwargs):
        super().__init__(samples=samples, **kwargs)
