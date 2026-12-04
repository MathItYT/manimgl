"""
manimlib/renderer/post_process.py
=================================
Optimized WebGPU post-processing pipeline with automatic scissoring and scratch pooling.
"""

from __future__ import annotations
import wgpu
import numpy as np
from typing import TYPE_CHECKING, Optional, Any
from manimlib.constants import FRAME_WIDTH, FRAME_HEIGHT
from manimlib.utils import native as native_ops
from manimlib.utils.render_geometry import scissor_extent

if TYPE_CHECKING:
    from manimlib.renderer.gpu import Gpu
    from manimlib.mobject.mobject import Mobject

COLOR_FORMAT = wgpu.TextureFormat.rgba8unorm
DEPTH_STENCIL_FORMAT = wgpu.TextureFormat.depth24plus_stencil8

FULLSCREEN_VERTEX_WGSL = """
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var corners = array<vec2f, 3>(
        vec2f(-1.0, -1.0),
        vec2f(3.0, -1.0),
        vec2f(-1.0, 3.0)
    );
    let corner = corners[index];
    var out: VertexOutput;
    out.position = vec4f(corner, 0.0, 1.0);
    out.uv = vec2f(0.5 + 0.5 * corner.x, 0.5 - 0.5 * corner.y);
    return out;
}
"""

class _LayoutSharingDevice:
    """
    The device, as effects see it. Every effect builds its own bind group layouts the first
    time it is applied, and two copies of one effect, which is what each mobject given one
    holds, would otherwise each have layouts of their own, and so pipelines of their own, see
    MobjectPostProcessor.create_fullscreen_pipeline. Layouts are only descriptions, so one
    described the same way is handed back again, and everything else goes to the device.
    """

    def __init__(self, device: Any):
        self._device = device
        self._layouts: dict[str, Any] = {}

    def create_bind_group_layout(self, *, entries: Any, label: str = "") -> Any:
        key = repr((entries, label))
        layout = self._layouts.get(key)
        if layout is None:
            layout = self._device.create_bind_group_layout(entries=entries, label=label)
            self._layouts[key] = layout
        return layout

    def __getattr__(self, name: str) -> Any:
        return getattr(self._device, name)


class MobjectPostProcessor:
    def __init__(self, gpu: Gpu):
        self.gpu = gpu
        self.device = _LayoutSharingDevice(gpu.device)
        # Pipelines effects asked for, by what they were made from, see
        # create_fullscreen_pipeline
        self._pipelines: dict[tuple, Any] = {}
        self.queue = gpu.queue
        self.renderer: Any = None
        self.camera: Any = None
        self.width = 0
        self.height = 0
        self.samples = getattr(gpu, "samples", 1)
        self.time = 0.0

        # Ping-pong post-processing layers
        self.layer_texture: Optional[Any] = None
        self.layer_view: Optional[Any] = None
        self.layer_texture_b: Optional[Any] = None
        self.layer_view_b: Optional[Any] = None
        self.layer_texture_c: Optional[Any] = None
        self.layer_view_c: Optional[Any] = None

        # Shared scratch pool for two-pass effects (Glow, Blur, Shadow)
        self.scratch_texture: Optional[Any] = None
        self.scratch_view: Optional[Any] = None

        self.mask_texture: Optional[Any] = None
        self.mask_view: Optional[Any] = None
        self.bg_texture: Optional[Any] = None
        self.bg_view: Optional[Any] = None

        self.scene_texture: Optional[Any] = None
        self.scene_view: Optional[Any] = None
        self.msaa_layer_texture: Optional[Any] = None
        self.msaa_layer_view: Optional[Any] = None
        self.msaa_mask_texture: Optional[Any] = None
        self.msaa_mask_view: Optional[Any] = None
        self.layer_depth_texture: Optional[Any] = None
        self.layer_depth_view: Optional[Any] = None

        self.sampler = self.device.create_sampler(
            mag_filter=wgpu.FilterMode.linear,
            min_filter=wgpu.FilterMode.linear,
        )
        self.single_tex_layout = self.device.create_bind_group_layout(entries=[
            {
                "binding": 0,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "texture": {"sample_type": wgpu.TextureSampleType.float},
            },
            {
                "binding": 1,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "sampler": {"type": wgpu.SamplerBindingType.filtering},
            },
        ])
        self._bind_group_cache: dict[Any, Any] = {}

    def get_single_tex_bind_group(self, view: Any) -> Any:
        bg = self._bind_group_cache.get(view)
        if bg is None:
            bg = self.device.create_bind_group(
                layout=self.single_tex_layout,
                entries=[
                    {"binding": 0, "resource": view},
                    {"binding": 1, "resource": self.sampler},
                ],
            )
            self._bind_group_cache[view] = bg
        return bg

    def resize(self, width: int, height: int) -> None:
        width = int(width)
        height = int(height)
        if width <= 0 or height <= 0:
            return
        current_samples = int(getattr(self.gpu, "samples", 1))
        if (self.width, self.height, self.samples) == (width, height, current_samples):
            return

        self.width = width
        self.height = height
        self.samples = current_samples
        self._bind_group_cache.clear()

        usage = (
            wgpu.TextureUsage.RENDER_ATTACHMENT
            | wgpu.TextureUsage.TEXTURE_BINDING
            | wgpu.TextureUsage.COPY_SRC
        )

        self.layer_texture = self.device.create_texture(size=(width, height, 1), format=COLOR_FORMAT, usage=usage)
        self.layer_view = self.layer_texture.create_view()

        self.layer_texture_b = self.device.create_texture(size=(width, height, 1), format=COLOR_FORMAT, usage=usage)
        self.layer_view_b = self.layer_texture_b.create_view()

        self.layer_texture_c = self.device.create_texture(size=(width, height, 1), format=COLOR_FORMAT, usage=usage)
        self.layer_view_c = self.layer_texture_c.create_view()

        # Shared scratch texture (at half resolution to speed up intermediate passes)
        sw, sh = max(1, width // 2), max(1, height // 2)
        self.scratch_texture = self.device.create_texture(size=(sw, sh, 1), format=COLOR_FORMAT, usage=usage)
        self.scratch_view = self.scratch_texture.create_view()

        self.mask_texture = self.device.create_texture(size=(width, height, 1), format=COLOR_FORMAT, usage=usage)
        self.mask_view = self.mask_texture.create_view()

        self.bg_texture = self.device.create_texture(
            size=(width, height, 1), format=COLOR_FORMAT,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.bg_view = self.bg_texture.create_view()

        self.scene_texture = self.device.create_texture(size=(width, height, 1), format=COLOR_FORMAT, usage=usage)
        self.scene_view = self.scene_texture.create_view()

        if self.samples > 1:
            self.msaa_layer_texture = self.device.create_texture(size=(width, height, 1), format=COLOR_FORMAT, sample_count=self.samples, usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
            self.msaa_layer_view = self.msaa_layer_texture.create_view()
            self.msaa_mask_texture = self.device.create_texture(size=(width, height, 1), format=COLOR_FORMAT, sample_count=self.samples, usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
            self.msaa_mask_view = self.msaa_mask_texture.create_view()
            self.layer_depth_texture = self.device.create_texture(size=(width, height, 1), format=DEPTH_STENCIL_FORMAT, sample_count=self.samples, usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
            self.layer_depth_view = self.layer_depth_texture.create_view()
        else:
            self.msaa_layer_texture = None
            self.msaa_layer_view = None
            self.msaa_mask_texture = None
            self.msaa_mask_view = None
            self.layer_depth_texture = self.device.create_texture(size=(width, height, 1), format=DEPTH_STENCIL_FORMAT, usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
            self.layer_depth_view = self.layer_depth_texture.create_view()

    def clamp_scissor(self, min_x: int, min_y: int, max_x: int, max_y: int, target_w: int, target_h: int) -> tuple[int, int, int, int]:
        """Ensure the scissor rect strictly follows WebGPU's rules:
        0 <= x < target_w, 0 <= y < target_h, width > 0, height > 0, x + w <= target_w.
        """
        cx = max(0, min(int(min_x), target_w - 1))
        cy = max(0, min(int(min_y), target_h - 1))
        right = max(cx + 1, min(int(max_x), target_w))
        bottom = max(cy + 1, min(int(max_y), target_h))
        return cx, cy, right - cx, bottom - cy

    def get_scratch_scissor(self, scissor: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Safely scale the scissor rect to the scratch buffer's resolution."""
        sx, sy, sw, sh = scissor
        sw_tex = max(1, self.width // 2)
        sh_tex = max(1, self.height // 2)
        rx = sw_tex / max(self.width, 1)
        ry = sh_tex / max(self.height, 1)

        min_x = int(np.floor(sx * rx))
        min_y = int(np.floor(sy * ry))
        max_x = int(np.ceil((sx + sw) * rx))
        max_y = int(np.ceil((sy + sh) * ry))
        return self.clamp_scissor(min_x, min_y, max_x, max_y, sw_tex, sh_tex)

    def get_scissor_rect(
        self,
        mobject: Mobject,
        padding: int = 40,
        extra_mobjects: Iterable[Mobject] | None = None,
    ) -> tuple[int, int, int, int]:
        """True 3D projection, identical to project_point.wgsl."""
        if self.camera is None or not hasattr(self.camera, "frame"):
            return 0, 0, self.width, self.height

        frame = self.camera.frame

        # 1. Collect every point of the mobject and its submobjects
        pts_list = []
        seen_ids: set[int] = set()
        sources = [mobject]
        if extra_mobjects is not None:
            sources.extend(extra_mobjects)
        for src in sources:
            for sm in src.get_family():
                if id(sm) in seen_ids:
                    continue
                seen_ids.add(id(sm))
                try:
                    if sm.has_points():
                        pts_list.append(sm.get_bounding_box()[:, :3])
                except Exception:
                    continue

        if not pts_list:
            return 0, 0, self.width, self.height

        # The same points seen the same way fall on the same rect: kept while neither they nor
        # the camera move, projecting every point of a large mesh each frame being costly
        family = [sm for src in sources for sm in src.get_family()]
        key = (
            tuple((id(sm), sm.data.version) for sm in family),
            frame.get_view_matrix().tobytes(), float(frame.get_field_of_view()),
            bool(any("is_fixed_in_frame" in sm.uniforms.array.dtype.names and sm.uniforms["is_fixed_in_frame"] for sm in family)),
            self.width, self.height, padding,
        )
        cache = self.__dict__.setdefault("_scissor_cache", {})
        if key in cache:
            return cache[key]
        if len(cache) > 256:
            cache.clear()
        cache[key] = self._scissor_rect_uncached(frame, pts_list, mobject, sources, padding)
        return cache[key]

    def _scissor_rect_uncached(self, frame, pts_list, mobject, sources, padding):

        # 2. Determine whether the object is fixed in the frame (2D HUD)
        is_fixed = False
        if hasattr(mobject, "uniforms") and "is_fixed_in_frame" in mobject.uniforms.dtype.names:
            is_fixed = bool(mobject.uniforms["is_fixed_in_frame"])
        elif getattr(mobject, "is_fixed_in_frame", False):
            is_fixed = True

        scale = float(frame.get_scale())
        focal_dist = max(float(frame.get_focal_distance()), 1e-6)
        unit_frame_w = max(float(frame.get_width()) / max(scale, 1e-8), 1e-6)
        unit_frame_h = max(float(frame.get_height()) / max(scale, 1e-8), 1e-6)

        # 3. Projection, with the 8 corners of the 3D box, see render_geometry.scissor_extent
        if is_fixed:
            view = None
            kz = focal_dist
        else:
            view = np.asarray(frame.get_view_matrix(), dtype=np.float64)
            kz = scale / focal_dist
        args = (
            pts_list, view, 2.0 / unit_frame_w, 2.0 / unit_frame_h, kz,
            self.width, self.height, padding,
        )
        extent = None
        if native_ops.scissor_extent is not None and type(padding) is int:
            extent = native_ops.scissor_extent(
                *args[:5], float(self.width), float(self.height), int(padding),
            )
        if extent is None:
            extent = scissor_extent(*args)
        full, min_px, min_py, max_px, max_py = extent
        if full:
            return 0, 0, self.width, self.height
        return self.clamp_scissor(min_px, min_py, max_px, max_py, self.width, self.height)

    def zoom_targets(self) -> tuple[Any, Any, Any]:
        """
        What a magnified background is drawn into, see LiquidGlass: the texture read, the
        multisampled one drawn into first where there is multisampling, and a depth buffer of
        its own, the scene's being still in use.
        """
        key = (self.width, self.height, self.samples)
        if getattr(self, "_zoom_key", None) != key:
            usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING
            size = (self.width, self.height, 1)
            self._zoom_view = self.device.create_texture(size=size, format=COLOR_FORMAT, usage=usage).create_view()
            self._zoom_msaa_view = None
            if self.samples > 1:
                self._zoom_msaa_view = self.device.create_texture(
                    size=size, format=COLOR_FORMAT, sample_count=self.samples,
                    usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
                ).create_view()
            self._zoom_depth_view = self.device.create_texture(
                size=size, format=DEPTH_STENCIL_FORMAT, sample_count=self.samples,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            ).create_view()
            self._zoom_key = key
        return self._zoom_view, self._zoom_msaa_view, self._zoom_depth_view

    def copy_target_to_bg(self, encoder: Any, target_view: Any) -> None:
        color_tex = getattr(target_view, "texture", getattr(target_view, "_texture", None))
        if color_tex is not None and self.bg_texture is not None:
            if getattr(color_tex, "sample_count", 1) > 1:
                return
            encoder.copy_texture_to_texture(
                {"texture": color_tex, "mip_level": 0, "origin": (0, 0, 0)},
                {"texture": self.bg_texture, "mip_level": 0, "origin": (0, 0, 0)},
                (self.width, self.height, 1),
            )

    def get_layer_attachments(self, depth_view: Any = None, clear_color: bool = True, depth_load_op: wgpu.LoadOp = wgpu.LoadOp.clear) -> dict:
        color_load = wgpu.LoadOp.clear if clear_color else wgpu.LoadOp.load
        actual_depth = depth_view if depth_view is not None else self.layer_depth_view
        view = self.msaa_layer_view if self.samples > 1 else self.layer_view
        resolve = self.layer_view if self.samples > 1 else None

        att = {
            "color_attachments": [{
                "view": view,
                "resolve_target": resolve,
                "load_op": color_load,
                "store_op": wgpu.StoreOp.store,
                "clear_value": (0.0, 0.0, 0.0, 0.0),
            }],
            "depth_stencil_attachment": {
                "view": actual_depth,
                "depth_clear_value": 1.0,
                "depth_load_op": depth_load_op,
                "depth_store_op": wgpu.StoreOp.store,
                "stencil_clear_value": 0,
                "stencil_load_op": depth_load_op,
                "stencil_store_op": wgpu.StoreOp.store,
            },
        }
        return att

    def get_scratch_attachments(self, depth_view: Any = None, clear_color: bool = True, depth_load_op: wgpu.LoadOp = wgpu.LoadOp.load) -> dict:
        color_load = wgpu.LoadOp.clear if clear_color else wgpu.LoadOp.load
        actual_depth = depth_view if depth_view is not None else self.layer_depth_view
        view = self.msaa_layer_view if self.samples > 1 else self.layer_view_b
        resolve = self.layer_view_b if self.samples > 1 else None

        return {
            "color_attachments": [{
                "view": view,
                "resolve_target": resolve,
                "load_op": color_load,
                "store_op": wgpu.StoreOp.store,
                "clear_value": (0.0, 0.0, 0.0, 0.0),
            }],
            "depth_stencil_attachment": {
                "view": actual_depth,
                "depth_clear_value": 1.0,
                "depth_load_op": depth_load_op,
                "depth_store_op": wgpu.StoreOp.store,
                "stencil_clear_value": 0,
                "stencil_load_op": depth_load_op,
                "stencil_store_op": wgpu.StoreOp.store,
            },
        }

    def create_fullscreen_pipeline(self, fragment_wgsl: str, bind_group_layouts: list, blend: Optional[dict] = None) -> Any:
        # A pipeline is fixed by what it is made from, so every copy of an effect, and every
        # effect sharing a shader, can share one rather than compiling its own the first
        # frame it appears in. The layouts are kept in the key itself, which keeps them alive
        # for as long as the pipeline is.
        key = (fragment_wgsl, tuple(bind_group_layouts), repr(blend))
        pipeline = self._pipelines.get(key)
        if pipeline is not None:
            return pipeline
        vert_mod = self.gpu.module(FULLSCREEN_VERTEX_WGSL)
        frag_mod = self.gpu.module(fragment_wgsl)
        targets = [{"format": COLOR_FORMAT}]
        if blend is not None:
            targets[0]["blend"] = blend
        pipeline = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(bind_group_layouts=bind_group_layouts),
            vertex={"module": vert_mod, "entry_point": "vs_main"},
            fragment={"module": frag_mod, "entry_point": "fs_main", "targets": targets},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self._pipelines[key] = pipeline
        return pipeline

    def blit(self, encoder: Any, src_view: Any, dst_view: Any, scissor: tuple[int, int, int, int] | None = None) -> None:
        if not hasattr(self, "_blit_pipeline"):
            BLIT_WGSL = """
            @group(0) @binding(0) var in_tex: texture_2d<f32>;
            @group(0) @binding(1) var in_smp: sampler;
            struct VertexOutput { @builtin(position) position: vec4f, @location(0) uv: vec2f };
            @fragment fn fs_main(in: VertexOutput) -> @location(0) vec4f {
                let col = textureSample(in_tex, in_smp, in.uv);
                if (col.a <= 1e-4) { discard; }
                return col;
            }
            """
            PREMULT_BLEND = {
                "color": {"src_factor": wgpu.BlendFactor.one, "dst_factor": wgpu.BlendFactor.one_minus_src_alpha, "operation": wgpu.BlendOperation.add},
                "alpha": {"src_factor": wgpu.BlendFactor.one, "dst_factor": wgpu.BlendFactor.one_minus_src_alpha, "operation": wgpu.BlendOperation.add},
            }
            self._blit_pipeline = self.create_fullscreen_pipeline(BLIT_WGSL, [self.single_tex_layout], blend=PREMULT_BLEND)

        bg = self.get_single_tex_bind_group(src_view)
        pass_rp = encoder.begin_render_pass(color_attachments=[{
            "view": dst_view,
            "load_op": wgpu.LoadOp.load,
            "store_op": wgpu.StoreOp.store,
        }])
        if scissor is not None:
            pass_rp.set_scissor_rect(*scissor)
        pass_rp.set_pipeline(self._blit_pipeline)
        pass_rp.set_bind_group(0, bg)
        pass_rp.draw(3)
        pass_rp.end()

    def blit_fullscreen(self, encoder: Any, src_view: Any, dst_view: Any) -> None:
        if not hasattr(self, "_blit_fullscreen_pipeline"):
            BLIT_FULLSCREEN_WGSL = """
            @group(0) @binding(0) var in_tex: texture_2d<f32>;
            @group(0) @binding(1) var in_smp: sampler;
            struct VertexOutput { @builtin(position) position: vec4f, @location(0) uv: vec2f };
            @fragment fn fs_main(in: VertexOutput) -> @location(0) vec4f {
                return textureSample(in_tex, in_smp, in.uv);
            }
            """
            self._blit_fullscreen_pipeline = self.create_fullscreen_pipeline(BLIT_FULLSCREEN_WGSL, [self.single_tex_layout], blend=None)

        bg = self.get_single_tex_bind_group(src_view)
        pass_rp = encoder.begin_render_pass(color_attachments=[{
            "view": dst_view,
            "load_op": wgpu.LoadOp.clear,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 1.0),
        }])
        pass_rp.set_pipeline(self._blit_fullscreen_pipeline)
        pass_rp.set_bind_group(0, bg)
        pass_rp.draw(3)
        pass_rp.end()

    def process_mobject(
        self,
        encoder: Any,
        target_view: Any,
        mobject: Mobject,
        batch_mobjects: Iterable[Mobject] | None = None,
    ) -> None:
        effects = getattr(mobject, "get_vfx_list", lambda: [])()
        active_effects = [e for e in effects if getattr(e, "is_active", lambda p: True)(self)]

        # Dynamic margin accounting for antialiasing, stroke width, radius and shadows
        pad = 16
        for e in active_effects:
            r = float(getattr(e, "radius", 0.0))
            if r > 0:
                pad = max(pad, int(r * 2.2))
            offset = getattr(e, "offset", None)
            if offset is not None and np.ndim(offset) == 0:
                # A share of the frame, as ChromaticAberration's, not pixels
                pad = max(pad, int(abs(float(offset)) * max(self.width, self.height) + r * 2.2) + 2)
            elif offset is not None:
                pad = max(pad, int(np.hypot(offset[0], offset[1]) + r * 2.2))
            blur_strength = float(getattr(e, "_cached_strength", 0.0))
            if blur_strength > 0:
                pad = max(pad, int(blur_strength * max(self.width, self.height) * 0.6) + 16)

        scissor = self.get_scissor_rect(mobject, padding=pad, extra_mobjects=batch_mobjects)

        if not active_effects:
            self.blit(encoder, self.layer_view, target_view, scissor=scissor)
            return

        ordered_effects = sorted(active_effects, key=lambda e: getattr(e, "order", 50))

        if len(ordered_effects) == 1:
            ordered_effects[0].apply(self, encoder, self.layer_view, target_view, scissor=scissor, load_op=wgpu.LoadOp.load)
            return

        curr_in = self.layer_view
        curr_out = self.layer_view_b
        num_effects = len(ordered_effects)

        for i, effect in enumerate(ordered_effects):
            is_last = (i == num_effects - 1)
            dest_view = target_view if is_last else curr_out
            load_op = wgpu.LoadOp.load if is_last else wgpu.LoadOp.clear

            effect.apply(self, encoder, curr_in, dest_view, scissor=scissor, load_op=load_op)

            if not is_last:
                curr_in, curr_out = curr_out, curr_in

    def process_frame(
        self,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        effects: list[Any],
    ) -> None:
        """Apply a chain of post-processing effects to the whole rendered frame."""
        active_effects = [
            e for e in effects
            if getattr(e, "is_active", lambda p: True)(self)
        ]

        if not active_effects:
            if input_view is not target_view:
                self.blit_fullscreen(encoder, input_view, target_view)
            return

        ordered_effects = sorted(active_effects, key=lambda e: getattr(e, "order", 50))
        num_effects = len(ordered_effects)

        if num_effects == 1:
            effect = ordered_effects[0]
            if getattr(effect, "needs_bg", False):
                self.copy_target_to_bg(encoder, input_view)
                self.blit_fullscreen(encoder, input_view, target_view)
                effect.apply(self, encoder, input_view, target_view, scissor=None, load_op=wgpu.LoadOp.load)
            else:
                effect.apply(self, encoder, input_view, target_view, scissor=None, load_op=wgpu.LoadOp.clear)
            return

        curr_in = input_view
        curr_out = self.layer_view

        for i, effect in enumerate(ordered_effects):
            is_last = (i == num_effects - 1)
            dest_view = target_view if is_last else curr_out

            if getattr(effect, "needs_bg", False):
                self.copy_target_to_bg(encoder, curr_in)
                self.blit_fullscreen(encoder, curr_in, dest_view)
                effect.apply(self, encoder, curr_in, dest_view, scissor=None, load_op=wgpu.LoadOp.load)
            else:
                effect.apply(self, encoder, curr_in, dest_view, scissor=None, load_op=wgpu.LoadOp.clear)

            if not is_last:
                if i == 0:
                    curr_in = self.layer_view
                    curr_out = self.layer_view_b
                else:
                    curr_in, curr_out = curr_out, curr_in
