from __future__ import annotations

from contextlib import contextmanager
import sys
import weakref

import numpy as np
import wgpu
from PIL import Image

from manimlib.renderer.pipeline import COLOR_FORMAT
from manimlib.renderer.pipeline import DEPTH_STENCIL_FORMAT
from manimlib.renderer.pipeline import build_pipeline
from manimlib.renderer.shader_source import DATA_BINDING
from manimlib.renderer.shader_source import FIRST_TEXTURE_BINDING
from manimlib.renderer.shader_source import FRAME_GROUP
from manimlib.renderer.shader_source import SAMPLER_BINDING
from manimlib.renderer.shader_source import TEXTURE_KINDS
from manimlib.renderer.shared_buffer import SharedBuffer
from manimlib.renderer.texture import FILTER_MODES
from manimlib.renderer.texture import check_texture_filter
from manimlib.renderer.texture import stack_view
from manimlib.renderer.uniform_block import Uniforms
from manimlib.renderer.uniform_block import uniform_block_dtype

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Callable, Iterator
    from manimlib.renderer.pipeline import PipelineState


"""
The camera's uniforms travel as one block for the whole frame, read by every shader from the
same buffer and bound once a frame, see Gpu.render_pass.
"""
# Mirrors inserts/frame_uniforms.wgsl. Ordered so that each vec3 is followed by the float
# which fits beside it, leaving nothing padded but the last three floats.
FRAME_UNIFORMS = (
    ("view", 16),
    ("frame_rescale_factors", 3),
    ("frame_scale", 1),
    ("camera_position", 3),
    ("pixel_size", 1),
    ("light_position", 3),
    # The scene's lights, see mobject.lights: ambient light, and whether there is any light
    # at all; how many others; and each of those
    ("ambient_light", 4),
    ("light_count", 4),
    ("lights_position", 4, 12),
    ("lights_color", 4, 12),
    ("lights_direction", 4, 12),
    ("lights_cone", 4, 12),
    # Each shadow casting light's view, see mobject.lights.shadow_matrices: four columns each
    ("shadow_matrices", 4, 16),
    # x which shadow map a shadow pass draws, -1 in every other pass; y how many there are;
    # z 1 in the scene reflection pass; w 1 when scene reflections are available
    ("shadow_info", 4),
    # x whether there is an environment, y how bright, z its levels of detail, w its turn
    ("environment", 4),
)
FRAME_DTYPE = uniform_block_dtype(*FRAME_UNIFORMS)

# Shadow maps, one layer each for this many lights, see mobject.lights and renderer.Renderer
MAX_SHADOWS = 4
SHADOW_MAP_SIZE = 1024
SHADOW_FORMAT = wgpu.TextureFormat.depth32float
REFLECTION_SIZE = (384, 216)
REFLECTION_FORMAT = wgpu.TextureFormat.rgba16float

# How many mobjects' worth of room a shared buffer starts with, doubling from there
UNIFORM_BLOCKS = 256
RECORDS = 4096


class RenderPass(object):
    """
    Where draw commands go. A live pass and a bundle being recorded take the same commands, so
    one wrapper covers both, see Gpu.render_pass and Gpu.bundle.

    Its own job is to say nothing twice: a pass holds onto what it was told, and a mobject
    drawn in several passes reads the same things in each.
    """

    def __init__(self, encoder: Any, frame_bind_group: Any):
        self.encoder = encoder
        self.frame_bind_group = frame_bind_group
        self.forget()

    def forget(self) -> None:
        """
        Whatever was told to the pass is forgotten, and the one thing every draw reads said
        again. Called at the start, and after a bundle, which leaves the pass knowing nothing.
        """
        self.bound: list[Any] = 3 * [None]
        self.pipeline_in_use: Any = None
        self.bind(FRAME_GROUP, self.frame_bind_group)

    def bind(self, group: int, bind_group: Any, offsets: tuple = ()) -> None:
        if self.bound[group] != (bind_group, offsets):
            self.encoder.set_bind_group(group, bind_group, offsets)
            self.bound[group] = (bind_group, offsets)

    def draw(self, pipeline: Any, vertices: int, indices: Any = None) -> None:
        """
        One pass over a mobject's records, taking them in the order a buffer of indices gives
        where it is handed one, each index being the vertex the shader is to work out.
        """
        if self.pipeline_in_use is not pipeline:
            self.encoder.set_pipeline(pipeline)
            self.pipeline_in_use = pipeline
        if indices is None:
            self.encoder.draw(vertices)
        else:
            self.encoder.set_index_buffer(indices, wgpu.IndexFormat.uint32)
            self.encoder.draw_indexed(vertices)

    def replay(self, bundle: Any) -> None:
        self.encoder.execute_bundles([bundle])
        self.forget()


_vulkan_adapter = None


def mip_chain(image: Image.Image) -> list[Image.Image]:
    """
    The image, then each half the size of the last, down to a single pixel, for Gpu.texture.

    Each is averaged with its colors weighted by how opaque they are, as the sampler blends
    them: a transparent pixel's color is never seen, and is often black, so averaged as it is
    it would darken the edge of every shape it borders.
    """
    levels = [image]
    premultiplied = image.convert("RGBa")
    while premultiplied.width > 1 or premultiplied.height > 1:
        premultiplied = premultiplied.resize(
            (max(1, premultiplied.width // 2), max(1, premultiplied.height // 2)),
            Image.Resampling.BOX,
        )
        levels.append(premultiplied.convert("RGBA"))
    return levels


def prefer_vulkan() -> None:
    """
    Before wgpu's instance exists, limits it to Vulkan where Vulkan has an adapter.

    An instance with every backend starts DX12 and OpenGL too, and on Windows asking those
    for their adapters costs a good part of a second at every launch. Where all are on offer
    wgpu picks the Vulkan adapter anyway, so nothing drawn changes. Where Vulkan has none
    the trial instance, which nothing else has touched yet, is dropped and the next one
    has every backend as before.
    """
    import sys
    if sys.platform not in ("win32", "linux"):
        return
    try:
        import wgpu.backends.wgpu_native._helpers as helpers
        from wgpu.backends.wgpu_native.extras import set_instance_extras
    except ImportError:
        return
    if helpers._the_instance is not None:
        return
    global _vulkan_adapter
    try:
        set_instance_extras(backends=["Vulkan"])
        _vulkan_adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if _vulkan_adapter is not None:
            return
    except Exception:
        pass
    helpers._the_instance = None


def request_adapter():
    """The adapter a Gpu draws with, the one prefer_vulkan found if it found one"""
    global _vulkan_adapter
    prefer_vulkan()
    adapter, _vulkan_adapter = _vulkan_adapter, None
    if adapter is not None:
        return adapter
    return wgpu.gpu.request_adapter_sync(power_preference="high-performance")


def preferred_device_limits(adapter) -> dict:
    """
    Request higher buffer limits supported by `adapter` (up to 1 GiB) so large 3D scenes
    don't exceed WebGPU's conservative 256 MiB / 128 MiB browser defaults.

    Uses snake_case keys because `wgpu`'s `js_webgpu` backend converts snake_case (not
    kebab-case) to camelCase for JS `requestDevice`, while `wgpu_native` accepts both.
    """
    limits = getattr(adapter, "limits", None)
    if not limits:
        return {}
    out = {}
    for read_key, req_key, target in (
        ("max-buffer-size", "max_buffer_size", 1024 * 1024 * 1024),
        ("max-storage-buffer-binding-size", "max_storage_buffer_binding_size", 1024 * 1024 * 1024),
    ):
        supported = limits.get(read_key)
        if isinstance(supported, (int, float)) and supported > 0:
            out[req_key] = int(min(supported, target)) & ~3
    return out


def _patch_pyodide_queue(queue: Any) -> None:
    """
    Work around Pyodide's signed-int32 pointer overflow in `to_js(memoryview)` when the
    WASM linear memory heap grows past 2 GiB (0x80000000). Reading directly from
    `module.HEAPU8.subarray(ptr + start, ptr + end)` with an unsigned 32-bit pointer is
    both immune to the 2 GiB overflow (up to 4 GiB) and zero-copy.
    """
    if getattr(queue, "_manim_heapu8_patched", False):
        return
    internal = getattr(queue, "_internal", None)
    if internal is None:
        return
    module = None
    try:
        import pyodide_js  # type: ignore[import-not-found]
        module = getattr(pyodide_js, "_module", None)
    except Exception:
        pass
    if module is None:
        try:
            import js  # type: ignore[import-not-found]
            pyodide_obj = getattr(js, "pyodide", None)
            module = getattr(pyodide_obj, "_module", None) if pyodide_obj is not None else None
        except Exception:
            pass
    if module is None or not hasattr(module, "HEAPU8"):
        return

    try:
        from wgpu.backends.js_webgpu._helpers import to_js_value
    except Exception:
        return

    orig_write_buffer = queue.write_buffer
    orig_write_texture = queue.write_texture

    def _byte_array(data: Any) -> np.ndarray:
        mv = memoryview(data)
        if mv.c_contiguous:
            return np.frombuffer(mv.cast("B"), dtype=np.uint8)
        return np.ascontiguousarray(data).view(np.uint8).ravel()

    def write_buffer(buffer, buffer_offset, data, data_offset=0, size=None):
        arr = _byte_array(data)
        end = arr.nbytes if size is None else data_offset + size
        if end <= data_offset:
            return
        ptr = int(arr.__array_interface__["data"][0]) & 0xFFFFFFFF
        heap = module.HEAPU8
        if ptr + end > int(heap.byteLength):
            return orig_write_buffer(buffer, buffer_offset, data, data_offset, size)
        view = heap.subarray(ptr + data_offset, ptr + end)
        internal.writeBuffer(to_js_value(buffer), buffer_offset, view)

    def write_texture(destination, data, data_layout, size):
        arr = _byte_array(data)
        if arr.nbytes == 0:
            return
        ptr = int(arr.__array_interface__["data"][0]) & 0xFFFFFFFF
        heap = module.HEAPU8
        if ptr + arr.nbytes > int(heap.byteLength):
            return orig_write_texture(destination, data, data_layout, size)
        view = heap.subarray(ptr, ptr + arr.nbytes)
        internal.writeTexture(
            to_js_value(destination),
            view,
            to_js_value(data_layout),
            to_js_value(size),
        )

    queue.write_buffer = write_buffer
    queue.write_texture = write_texture
    queue._manim_heapu8_patched = True


class Gpu(object):
    """
    The device everything is made from, and every cache built on it: the modules shaders are
    compiled to, the layouts and pipelines they are drawn through, the images they sample, and
    the buffers mobjects' values are gathered in.

    Also the values which hold for a whole frame, written once a frame by the camera and read
    by every shader from group 0, see inserts/frame_uniforms.wgsl.

    Everything here lasts as long as the device, so the caches are its own rather than global:
    a scene reloaded into a new device leaves the old one's behind with it.
    """

    _current: Any = None

    @classmethod
    def current(cls) -> Gpu | None:
        ref = cls._current
        return ref() if ref is not None else None

    def __init__(self, adapter=None, device=None):
        # Native backends acquire the device synchronously. Pyodide cannot block the
        # browser event loop, so Window acquires adapter/device asynchronously and passes
        # them here.
        self.adapter = adapter
        self.device = device
        if self.adapter is None:
            self.adapter = request_adapter()
        if self.device is None:
            limits = preferred_device_limits(self.adapter)
            try:
                self.device = self.adapter.request_device_sync(required_limits=limits) if limits else self.adapter.request_device_sync()
            except Exception:
                self.device = self.adapter.request_device_sync()
        self.queue = self.device.queue
        if sys.platform == "emscripten":
            _patch_pyodide_queue(self.queue)

        self.frame_uniforms = Uniforms(FRAME_DTYPE)
        # Which version of them was last sent, none having been, see StructuredArray.version
        self.frame_version = 0
        self.frame_buffer = self.device.create_buffer(
            size=self.frame_uniforms.array.nbytes,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        # Beside the frame's values, what every shader may read of the whole scene: the shadow
        # maps, see mobject.lights, and the environment, see Scene.set_environment
        fragment = wgpu.ShaderStage.FRAGMENT
        self.frame_layout = self.device.create_bind_group_layout(entries=[
            {
                "binding": 0,
                "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
                "buffer": {"type": wgpu.BufferBindingType.uniform},
            },
            {"binding": 1, "visibility": fragment, "texture": {
                "sample_type": wgpu.TextureSampleType.depth,
                "view_dimension": wgpu.TextureViewDimension.d2_array,
            }},
            {"binding": 2, "visibility": fragment, "sampler": {"type": wgpu.SamplerBindingType.comparison}},
            {"binding": 3, "visibility": fragment, "texture": {
                "sample_type": wgpu.TextureSampleType.float,
                "view_dimension": wgpu.TextureViewDimension.d2,
            }},
            {"binding": 4, "visibility": fragment, "sampler": {"type": wgpu.SamplerBindingType.filtering}},
            {"binding": 5, "visibility": fragment, "texture": {
                "sample_type": wgpu.TextureSampleType.float,
                "view_dimension": wgpu.TextureViewDimension.d2,
            }},
            {"binding": 6, "visibility": fragment, "texture": {
                "sample_type": wgpu.TextureSampleType.depth,
                "view_dimension": wgpu.TextureViewDimension.d2,
            }},
        ])
        self.init_scene_textures()
        self.frame_bind_group = self.frame_group(self.frame_buffer)
        # One stretch of a shared buffer at a time, see SharedBuffer. Shared by every
        # mobject, so that a pipeline built against it is too.
        self.mobject_layout = self.device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
            "buffer": {
                "type": wgpu.BufferBindingType.uniform,
                "has_dynamic_offset": True,
            },
        }])

        # Every pipeline has to match this, which the camera sets when it makes its
        # attachments
        self.samples = 1
        Gpu._current = weakref.ref(self)
        # How many times a shared buffer has made a new bind group, which a bundle holds
        # references to, see Renderer.draw
        self.rebinds = 0
        self.modules: dict[str, Any] = dict()
        self.textures: dict[Any, Any] = dict()
        # Views onto stacks of images, one per key, see texture_stack
        self.stacks: dict[Any, Any] = dict()
        self.layouts: dict[tuple[str, ...], tuple[Any, Any]] = dict()
        self.pipelines: dict[tuple, Any] = dict()
        self.shared_buffers: dict[tuple, SharedBuffer] = dict()
        self.samplers: dict[str, Any] = dict()

    # What a shader is compiled to, and what it may read

    def module(self, code: str) -> Any:
        """One module holds both stages of a shader, sharing a struct rather than a varying"""
        if code not in self.modules:
            self.modules[code] = self.device.create_shader_module(code=code)
        return self.modules[code]

    def texture(self, path: str) -> Any:
        """
        An image on the gpu, for whatever samples it. Uploaded once per path.

        Along with it go ever halved copies of it, down to a single pixel, from which the
        sampler reads wherever the image is drawn smaller than it is. Read from the full image
        alone, each pixel drawn would take one texel out of the many it covers, and a large
        image drawn small, an icon say, would come out jagged and shimmering.
        """
        if path not in self.textures:
            levels = mip_chain(Image.open(path).convert("RGBA"))
            width, height = levels[0].size
            texture = self.device.create_texture(
                size=(width, height, 1),
                format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
                mip_level_count=len(levels),
            )
            for mip_level, level in enumerate(levels):
                self.queue.write_texture(
                    {"texture": texture, "mip_level": mip_level, "origin": (0, 0, 0)},
                    np.asarray(level, dtype=np.uint8),
                    {"offset": 0, "bytes_per_row": 4 * level.width,
                     "rows_per_image": level.height},
                    (level.width, level.height, 1),
                )
            self.textures[path] = texture
        return self.textures[path]

    def layer_texture(self, layers: np.ndarray) -> Any:
        """A texture holding a stack of images the shape of these, with nothing in it yet"""
        count, height, width = layers.shape[:3]
        return self.device.create_texture(
            size=(width, height, count),
            dimension=wgpu.TextureDimension.d2,
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )

    def write_layers(self, texture: Any, layers: np.ndarray) -> None:
        """Every layer of a stack into the texture it was made for"""
        count, height, width = layers.shape[:3]
        self.queue.write_texture(
            {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
            np.ascontiguousarray(layers),
            {"offset": 0, "bytes_per_row": 4 * width, "rows_per_image": height},
            (width, height, count),
        )

    def texture_stack(self, key: Any, layers: np.ndarray) -> Any:
        """
        A 2d-array view of the layers uploaded under this key. Built once, so mobjects
        reading the same frames share one copy, see texture.LayeredPixels.
        """
        if key not in self.stacks:
            texture = self.layer_texture(layers)
            self.write_layers(texture, layers)
            # The view is cached too, so every reader shares one
            self.stacks[key] = stack_view(texture)
        return self.stacks[key]

    def sampler(self, texture_filter: str = "linear", repeat: bool = False) -> Any:
        """
        How an image is read between its pixels: "linear" blends, "nearest" takes the nearest
        pixel, keeping pixel art crisp when scaled up. With `repeat` the image tiles past its
        edges rather than stretching its last pixels, see materials.PBRMaterial.uv_scale. One
        sampler per mode.
        """
        key = (texture_filter, repeat)
        if key not in self.samplers:
            mode = FILTER_MODES[check_texture_filter(texture_filter)]
            address = wgpu.AddressMode.repeat if repeat else wgpu.AddressMode.clamp_to_edge
            # Between two sizes of an image drawn small, see texture, it blends the two as it
            # blends between pixels. Something with only the one size reads only that.
            self.samplers[key] = self.device.create_sampler(
                mag_filter=mode, min_filter=mode, mipmap_filter=mode,
                address_mode_u=address, address_mode_v=address,
            )
        return self.samplers[key]

    def bind_layouts(self, texture_kinds: tuple[str, ...] = ()) -> tuple[Any, Any]:
        """
        What a shader may bind: the frame's values, the mobject's values, and its records along
        with a texture for each image it names, each held as whatever its kind says.

        Made once for each run of kinds rather than once per mobject: a pipeline is built
        against these, so per mobject layouts would mean per mobject pipelines.
        """
        if texture_kinds in self.layouts:
            return self.layouts[texture_kinds]

        entries = [{
            "binding": DATA_BINDING,
            "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
            # The stretch a draw reads is given as a dynamic offset, see SharedBuffer
            "buffer": {
                "type": wgpu.BufferBindingType.read_only_storage,
                "has_dynamic_offset": True,
            },
        }]
        if texture_kinds:
            entries.append({
                "binding": SAMPLER_BINDING,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "sampler": {"type": wgpu.SamplerBindingType.filtering},
            })
            entries += [{
                "binding": FIRST_TEXTURE_BINDING + index,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "texture": {
                    "sample_type": wgpu.TextureSampleType.float,
                    "view_dimension": TEXTURE_KINDS[kind][1],
                },
            } for index, kind in enumerate(texture_kinds)]

        resource_layout = self.device.create_bind_group_layout(entries=entries)
        pipeline_layout = self.device.create_pipeline_layout(bind_group_layouts=[
            self.frame_layout, self.mobject_layout, resource_layout,
        ])
        self.layouts[texture_kinds] = (resource_layout, pipeline_layout)
        return self.layouts[texture_kinds]

    def pipeline(self, layout: Any, module: Any, state: PipelineState) -> Any:
        """
        The pipeline for one pass over one kind of mobject, kept here so that every mobject of
        a kind draws through the same ones rather than building its own.
        """
        key = (layout, module, state, self.samples)
        if key not in self.pipelines:
            self.pipelines[key] = build_pipeline(
                self.device, layout, module, state, self.samples,
            )
        return self.pipelines[key]

    # Where mobjects' values are gathered

    def uniform_buffer(self, block_size: int) -> SharedBuffer:
        """Where the uniforms of a mobject whose block is this size are gathered"""
        return self.shared_buffer(
            ("uniforms", block_size), self.mobject_layout, wgpu.BufferUsage.UNIFORM,
            "min-uniform-buffer-offset-alignment", UNIFORM_BLOCKS * block_size,
        )

    def data_buffer(self, record_size: int) -> SharedBuffer:
        """Where the records of a mobject whose records are this size are gathered"""
        # A mobject with no images of its own reads through the layout with none
        layout, _ = self.bind_layouts()
        return self.shared_buffer(
            ("records", record_size), layout, wgpu.BufferUsage.STORAGE,
            "min-storage-buffer-offset-alignment", RECORDS * record_size,
        )

    def shared_buffer(
        self, key: tuple, layout: Any, usage: int, limit: str, first_capacity: int,
    ) -> SharedBuffer:
        if key not in self.shared_buffers:
            self.shared_buffers[key] = SharedBuffer(
                self, layout, usage, self.device.limits[limit], first_capacity,
            )
        return self.shared_buffers[key]

    def begin_writes(self) -> None:
        """Gives back every stretch of every buffer, a frame's stretches being a frame's own"""
        for shared in self.shared_buffers.values():
            shared.reset()

    def end_writes(self) -> None:
        for shared in self.shared_buffers.values():
            shared.upload()

    # The scene's shadow maps and environment

    def init_scene_textures(self) -> None:
        self.make_shadow_maps(SHADOW_MAP_SIZE)
        self._init_other_scene_textures()

    def make_shadow_maps(self, size: int) -> None:
        """The shadow maps, `size` texels a side"""
        self.shadow_map_size = int(size)
        size = (self.shadow_map_size, self.shadow_map_size, MAX_SHADOWS)
        self.shadow_texture = self.device.create_texture(
            size=size, format=SHADOW_FORMAT,
            # Copied into from the maps of what does not move, see Renderer.render_shadows
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.shadow_view = self.shadow_texture.create_view(dimension=wgpu.TextureViewDimension.d2_array)
        self.shadow_layer_views = [
            self.shadow_texture.create_view(
                dimension=wgpu.TextureViewDimension.d2, base_array_layer=i, array_layer_count=1,
            )
            for i in range(MAX_SHADOWS)
        ]

    def set_shadow_map_size(self, size: int) -> None:
        """
        Sharper shadows over a bigger scene, or cheaper ones: the shadow maps made again at
        `size` texels a side, and everything bound to the old ones bound again
        """
        if int(size) == getattr(self, "shadow_map_size", None):
            return
        self.make_shadow_maps(size)
        self.frame_bind_group = self.frame_group(self.frame_buffer)
        self.__dict__.pop("_zoomed_frames", None)
        self._shadow_frames = []
        self._reflection_frame = None
        # Drawn again into the new maps
        self.shadow_signature = None

    def _init_other_scene_textures(self) -> None:
        # Bound in place of the shadow maps while they are being drawn into, which a pass may
        # not read and write at once
        stand_in = self.device.create_texture(
            size=(1, 1, 1), format=SHADOW_FORMAT,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self.shadow_stand_in_view = stand_in.create_view(dimension=wgpu.TextureViewDimension.d2_array)
        self.shadow_sampler = self.device.create_sampler(
            mag_filter=wgpu.FilterMode.linear, min_filter=wgpu.FilterMode.linear,
            compare=wgpu.CompareFunction.less_equal,
        )
        black = self.device.create_texture(
            size=(1, 1, 1), format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.queue.write_texture(
            {"texture": black, "mip_level": 0, "origin": (0, 0, 0)},
            np.zeros((1, 1, 4), dtype=np.uint8),
            {"offset": 0, "bytes_per_row": 4, "rows_per_image": 1}, (1, 1, 1),
        )
        self.no_environment_view = black.create_view()
        self.environment_view = self.no_environment_view
        self.environment_path: str | None = None
        self.environment_levels = 1
        self.environment_sampler = self.device.create_sampler(
            mag_filter=wgpu.FilterMode.linear, min_filter=wgpu.FilterMode.linear,
            mipmap_filter=wgpu.FilterMode.linear,
            address_mode_u=wgpu.AddressMode.repeat, address_mode_v=wgpu.AddressMode.clamp_to_edge,
        )
        # Offscreen low-cost linear HDR color + depth of the scene for screen-space reflections
        rw, rh = REFLECTION_SIZE
        self.reflection_texture = self.device.create_texture(
            size=(rw, rh, 1), format=REFLECTION_FORMAT,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self.reflection_view = self.reflection_texture.create_view()
        self.reflection_depth_texture = self.device.create_texture(
            size=(rw, rh, 1), format=SHADOW_FORMAT,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self.reflection_depth_view = self.reflection_depth_texture.create_view()
        refl_color_stand_in = self.device.create_texture(
            size=(1, 1, 1), format=REFLECTION_FORMAT,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self.reflection_stand_in_view = refl_color_stand_in.create_view()
        refl_depth_stand_in = self.device.create_texture(
            size=(1, 1, 1), format=SHADOW_FORMAT,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self.reflection_depth_stand_in_view = refl_depth_stand_in.create_view()
        self._shadow_frames: list = []
        self._reflection_frame: tuple | None = None

    def frame_group(
        self,
        buffer: Any,
        shadows: Any = None,
        reflection_color: Any = None,
        reflection_depth: Any = None,
    ) -> Any:
        """A bind group of the frame's values in `buffer`, with the scene's textures"""
        return self.device.create_bind_group(layout=self.frame_layout, entries=[
            {"binding": 0, "resource": {"buffer": buffer, "offset": 0, "size": buffer.size}},
            {"binding": 1, "resource": shadows or self.shadow_view},
            {"binding": 2, "resource": self.shadow_sampler},
            {"binding": 3, "resource": self.environment_view},
            {"binding": 4, "resource": self.environment_sampler},
            {"binding": 5, "resource": reflection_color or self.reflection_view},
            {"binding": 6, "resource": reflection_depth or self.reflection_depth_view},
        ])

    def set_environment(self, path: str | None) -> None:
        """The image surroundings are reflected from, see Scene.set_environment, or none"""
        if path == self.environment_path:
            return
        self.environment_path = path
        if path is None:
            self.environment_view = self.no_environment_view
            self.environment_levels = 1
        else:
            texture = self.texture(path)
            self.environment_view = texture.create_view()
            self.environment_levels = texture.mip_level_count
        self.frame_bind_group = self.frame_group(self.frame_buffer)
        # Groups made against the old one are made again, with it
        self.__dict__.pop("_zoomed_frames", None)
        self._shadow_frames = []
        self._reflection_frame = None

    def reflection_frame_bind_group(self) -> Any:
        """The frame's values for the pass drawing the scene reflection buffer, with stand-ins
        bound in place of the reflection textures so a pass does not read and write them at once"""
        if self._reflection_frame is None:
            buffer = self.device.create_buffer(
                size=self.frame_uniforms.array.nbytes,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            )
            bg = self.frame_group(
                buffer,
                reflection_color=self.reflection_stand_in_view,
                reflection_depth=self.reflection_depth_stand_in_view,
            )
            self._reflection_frame = (buffer, bg)
        buffer, bind_group = self._reflection_frame
        array = self.frame_uniforms.array.copy()
        info = np.array(array["shadow_info"][0])
        info[0] = -1.0
        info[2] = 1.0
        info[3] = 0.0
        array["shadow_info"][0] = info
        self.queue.write_buffer(buffer, 0, array)
        return bind_group

    def shadow_frame_bind_group(self, layer: int) -> Any:
        """The frame's values for the pass drawing shadow map `layer`, the maps themselves not
        bound, see init_scene_textures"""
        while len(self._shadow_frames) <= layer:
            buffer = self.device.create_buffer(
                size=self.frame_uniforms.array.nbytes,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            )
            self._shadow_frames.append((buffer, self.frame_group(buffer, self.shadow_stand_in_view)))
        buffer, bind_group = self._shadow_frames[layer]
        array = self.frame_uniforms.array.copy()
        info = np.array(array["shadow_info"][0])
        info[0] = layer
        array["shadow_info"][0] = info
        self.queue.write_buffer(buffer, 0, array)
        return bind_group

    def zoomed_frame_bind_group(self, index: int, center: np.ndarray, zoom: float) -> Any:
        """
        The frame's uniforms with everything magnified `zoom` times about `center`, a point of
        the scene, for drawing what is behind a magnifying glass at full sharpness, see
        LiquidGlass. Each use in a frame, `index`, has a buffer of its own: what is written to
        buffers lands before any of the frame's passes run.
        """
        pool = self.__dict__.setdefault("_zoomed_frames", [])
        while len(pool) <= index:
            buffer = self.device.create_buffer(
                size=self.frame_uniforms.array.nbytes,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            )
            bind_group = self.frame_group(buffer)
            pool.append((buffer, bind_group))
        buffer, bind_group = pool[index]
        array = self.frame_uniforms.array.copy()
        # Sent transposed, see Camera.refresh_uniforms
        view = np.asarray(array["view"][0], dtype=np.float64).reshape(4, 4).T
        c = view @ np.append(np.asarray(center, dtype=np.float64)[:3], 1.0)
        magnify = np.eye(4)
        magnify[0, 0] = magnify[1, 1] = zoom
        magnify[0, 3] = c[0] * (1.0 - zoom)
        magnify[1, 3] = c[1] * (1.0 - zoom)
        array["view"][0] = (magnify @ view).T.reshape(array["view"][0].shape)
        # A pixel covers that much less of the scene, which keeps edges as sharp as ever
        array["pixel_size"][0] = array["pixel_size"][0] / zoom
        self.queue.write_buffer(buffer, 0, array)
        return bind_group

    def send_frame_uniforms(self) -> None:
        """The frame's uniforms, if they have been written to since they were last sent"""
        version = self.frame_uniforms.version
        if version != self.frame_version:
            self.frame_version = version
            self.queue.write_buffer(self.frame_buffer, 0, self.frame_uniforms.array)

    # Drawing

    @contextmanager
    def render_pass(self, attachments: dict) -> Iterator[RenderPass]:
        """
        The one render pass a frame is drawn in. Opening a pass loads its attachments into fast
        memory and ending one writes them back out, so a frame is a single pass from beginning
        to end, and everything it sends to the gpu happens before this opens.
        """
        encoder = self.device.create_command_encoder()
        render_pass = RenderPass(
            encoder.begin_render_pass(**attachments), self.frame_bind_group,
        )
        try:
            yield render_pass
        finally:
            render_pass.encoder.end()
            self.queue.submit([encoder.finish()])

    def bundle(self, draw: Callable[[RenderPass], None]) -> Any:
        """
        The draws a callable makes, gathered into a bundle to be replayed with one call rather
        than made again. Recorded without a pass open, a bundle being a thing of its own.
        """
        encoder = self.device.create_render_bundle_encoder(
            color_formats=[COLOR_FORMAT],
            depth_stencil_format=DEPTH_STENCIL_FORMAT,
            sample_count=self.samples,
        )
        draw(RenderPass(encoder, self.frame_bind_group))
        return encoder.finish()
