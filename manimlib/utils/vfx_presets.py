"""
manimlib/utils/vfx_presets.py
=============================
Independent, self-contained Visual Effects presets and custom WGSL post-processing for Manim.
The LiquidGlass preset ports OverShifted/LiquidGlass faithfully; only its surface geometry
is promoted to Manim's real 3D projection path.
"""

from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'VFX'

import os
import re
import numpy as np
import wgpu
from typing import Sequence, Callable, Any

from manimlib.mobject.mobject import Mobject
from manimlib.animation.animation import Animation


PREMULTIPLIED_ADDITIVE_BLEND = {
    "color": {
        "src_factor": wgpu.BlendFactor.one,
        "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
        "operation": wgpu.BlendOperation.add,
    },
    "alpha": {
        "src_factor": wgpu.BlendFactor.one,
        "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
        "operation": wgpu.BlendOperation.add,
    },
}

STANDARD_ALPHA_BLEND = {
    "color": {
        "src_factor": wgpu.BlendFactor.src_alpha,
        "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
        "operation": wgpu.BlendOperation.add,
    },
    "alpha": {
        "src_factor": wgpu.BlendFactor.one,
        "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
        "operation": wgpu.BlendOperation.add,
    },
}


class PostProcessEffect:
    name: str = "PostProcessEffect"
    is_group_effect: bool = False
    allow_multiple: bool = False
    needs_bg: bool = False

    STAGE_MASK: int = 10
    STAGE_DISTORTION: int = 30
    STAGE_FILTER: int = 50
    STAGE_REFRACTION: int = 70
    STAGE_SHADOW: int = 80
    STAGE_BLOOM: int = 90

    order: int = STAGE_FILTER

    def __init__(self, name: str | None = None, allow_multiple: bool | None = None):
        if name is not None:
            self.name = name
        if allow_multiple is not None:
            self.allow_multiple = allow_multiple
        self.mobject: Mobject | None = None
        self._last_uniform_data: np.ndarray | None = None

    def upload_uniforms_if_changed(self, processor: Any, buffer: Any, data: np.ndarray) -> None:
        """Avoids costly Wasm -> JS transfers when the values are identical."""
        if self._last_uniform_data is None or not np.array_equal(self._last_uniform_data, data):
            processor.queue.write_buffer(buffer, 0, data)
            self._last_uniform_data = data.copy()

    def attach(self, mobject: Mobject) -> None:
        self.mobject = mobject

    def is_active(self, processor: Any) -> bool:
        return True

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
        **kwargs,
    ) -> None:
        raise NotImplementedError

    def copy(self) -> PostProcessEffect:
        import copy
        return copy.deepcopy(self)

# =====================================================================
# Preset: Fast Separable Gaussian Blur
# =====================================================================

GAUSSIAN_BLUR_TEMPLATE_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct BlurParams {
    // How far it blurs and its spread, in texels of what is read
    radius: f32,
    sigma: f32,
    // The size of what is read, in texels
    resolution: vec2f,
    // Along x, (1, 0), or along y, (0, 1)
    direction: vec2f,
    _pad: vec2f,
};
@group(1) @binding(0) var<uniform> params: BlurParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

// Texels either side, read two at a time: so many that a radius of 128 is still read at every
// texel, see below
const MAX_PAIRS: i32 = 64;

fn gauss(x: f32) -> f32 {
    return exp(-(x * x) / (2.0 * params.sigma * params.sigma));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let r = max(params.radius, 0.0);
    if (r <= 1e-3) {
        let col = textureSample(in_tex, in_smp, in.uv);
        __DISCARD__
        return col;
    }
    /*
    Every texel within the radius counts, none skipped: a kernel stepping over texels copies
    an edge or a thin line into stripes, which is what aliasing in a blur looks like. Two
    neighbouring texels are read at once, a linear sampler blending them, from between them
    at the point their two weights balance on, which halves the reads for the same result.
    */
    let texel = params.direction / params.resolution;
    var accum = textureSample(in_tex, in_smp, in.uv);
    var total = 1.0;
    let pairs = min(i32(ceil(r / 2.0)), MAX_PAIRS);
    for (var i = 1; i <= pairs; i = i + 1) {
        let o1 = f32(2 * i - 1);
        let o2 = f32(2 * i);
        let w1 = gauss(o1);
        let w2 = gauss(o2);
        let w = w1 + w2;
        let offset = (o1 * w1 + o2 * w2) / max(w, 1e-8);
        accum += (textureSample(in_tex, in_smp, in.uv + offset * texel)
                + textureSample(in_tex, in_smp, in.uv - offset * texel)) * w;
        total += 2.0 * w;
    }
    let col = accum / total;
    __DISCARD__
    return col;
}
"""

GAUSSIAN_BLUR_PASS1_WGSL = GAUSSIAN_BLUR_TEMPLATE_WGSL.replace("__DISCARD__", "")
GAUSSIAN_BLUR_PASS2_WGSL = GAUSSIAN_BLUR_TEMPLATE_WGSL.replace(
    "__DISCARD__",
    "if (col.a <= 1e-5 && dot(col.rgb, vec3f(1.0)) <= 1e-5) { discard; }",
)
# A radius past which the blur is worked out at a lower resolution, so that it is still read at
# every texel there, see GAUSSIAN_BLUR_TEMPLATE_WGSL
GAUSSIAN_FULL_RESOLUTION_RADIUS = 128.0


class GaussianBlur(PostProcessEffect):


    editor_category = 'Blur'
    name = "GaussianBlur"
    is_group_effect = True
    needs_bg = False
    order = PostProcessEffect.STAGE_FILTER

    def is_active(self, processor: Any) -> bool:
        return self.radius > 1e-3

    def __init__(self, radius: Annotated[float, Range(0.0, 120.0, 0.5)] = 12.0, downscale: Annotated[float, Range(0.1, 1.0, 0.05)] = 1.0):
        super().__init__(name="GaussianBlur", allow_multiple=False)
        self.radius = float(radius)
        self.downscale = min(max(float(downscale), 0.1), 1.0)

        self._initialized = False
        self._temp_texture: Any | None = None
        self._temp_view: Any | None = None
        self._temp_size: tuple[int, int] = (0, 0)

    def _ensure_intermediate_texture(self, processor: Any) -> Any:
        # Past GAUSSIAN_FULL_RESOLUTION_RADIUS, a resolution low enough for it to be read at
        # every texel, a blur that wide losing nothing by it
        downscale = min(self.downscale, GAUSSIAN_FULL_RESOLUTION_RADIUS / max(self.radius, 1e-3), 1.0)
        w = max(1, int(processor.width * downscale))
        h = max(1, int(processor.height * downscale))
        if self._temp_texture is None or self._temp_size != (w, h):
            self._temp_texture = processor.device.create_texture(
                size=(w, h, 1),
                format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
            )
            self._temp_view = self._temp_texture.create_view()
            self._temp_size = (w, h)
        return self._temp_view

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])

        # One for each pass, the two reading textures of different sizes along different axes
        self.buf = device.create_buffer(size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 32}}],
        )
        self.buf2 = device.create_buffer(size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg_uniform2 = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf2, "offset": 0, "size": 32}}],
        )

        self.pipeline_p1 = processor.create_fullscreen_pipeline(
            GAUSSIAN_BLUR_PASS1_WGSL,
            [processor.single_tex_layout, self.uniform_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )
        self.pipeline_p2 = processor.create_fullscreen_pipeline(
            GAUSSIAN_BLUR_PASS2_WGSL,
            [processor.single_tex_layout, self.uniform_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )
        self._initialized = True

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
        **kwargs,
    ) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        intermediate_view = self._ensure_intermediate_texture(processor)
        tw, th = self._temp_size
        scale = tw / max(processor.width, 1)
        sigma = max(self.radius * 0.38, 1e-3)
        # Along x, over the frame as it is; along y, over the texture the first pass wrote,
        # smaller where it is worked out at a lower resolution
        self.upload_uniforms_if_changed(processor, self.buf, np.array([
            self.radius, sigma, float(processor.width), float(processor.height),
            1.0, 0.0, 0.0, 0.0,
        ], dtype=np.float32))
        self.upload_uniforms_if_changed(processor, self.buf2, np.array([
            self.radius * scale, sigma * scale, float(tw), float(th),
            0.0, 1.0, 0.0, 0.0,
        ], dtype=np.float32))
        bg_pass1_tex = processor.get_single_tex_bind_group(input_view)

        # Pass 1: horizontal -> intermediate_view
        p1 = encoder.begin_render_pass(color_attachments=[{
            "view": intermediate_view,
            "load_op": wgpu.LoadOp.clear,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            if self._temp_size == (processor.width, processor.height):
                p1.set_scissor_rect(*scissor)
            else:
                sx, sy, sw, sh = scissor
                tw, th = self._temp_size
                rx = tw / max(processor.width, 1)
                ry = th / max(processor.height, 1)
                p1.set_scissor_rect(*processor.clamp_scissor(
                    int(np.floor(sx * rx)),
                    int(np.floor(sy * ry)),
                    int(np.ceil((sx + sw) * rx)),
                    int(np.ceil((sy + sh) * ry)),
                    tw,
                    th,
                ))
        p1.set_pipeline(self.pipeline_p1)
        p1.set_bind_group(0, bg_pass1_tex)
        p1.set_bind_group(1, self.bg_uniform)
        p1.draw(3)
        p1.end()

        # Pass 2: vertical -> target_view (native resolution)
        bg_pass2_tex = processor.get_single_tex_bind_group(intermediate_view)
        p2 = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p2.set_scissor_rect(*scissor)
        p2.set_pipeline(self.pipeline_p2)
        p2.set_bind_group(0, bg_pass2_tex)
        p2.set_bind_group(1, self.bg_uniform2)
        p2.draw(3)
        p2.end()

    def copy(self) -> GaussianBlur:
        new_obj = GaussianBlur(radius=self.radius, downscale=self.downscale)
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> GaussianBlur:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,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" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


# =====================================================================
# Preset: Film Grain
# =====================================================================

GRAIN_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct GrainParams {
    intensity: f32,
    speed: f32,
    time: f32,
    colored: f32,
    resolution: vec2f,
    _pad: vec2f,
};
@group(1) @binding(0) var<uniform> params: GrainParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

fn hash21(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let col = textureSample(in_tex, in_smp, in.uv);
    if (col.a <= 1e-5) {
        discard;
    }

    let t = floor(params.time * max(params.speed, 1.0));
    let pixel_coord = in.position.xy;

    var noise: vec3f;
    if (params.colored > 0.5) {
        let n_r = hash21(pixel_coord + vec2f(t * 13.17, 1.13)) + hash21(pixel_coord + vec2f(t * 7.53, 5.71)) - 1.0;
        let n_g = hash21(pixel_coord + vec2f(t * 17.41, 3.29)) + hash21(pixel_coord + vec2f(t * 9.87, 8.43)) - 1.0;
        let n_b = hash21(pixel_coord + vec2f(t * 23.63, 7.81)) + hash21(pixel_coord + vec2f(t * 11.23, 2.91)) - 1.0;
        noise = vec3f(n_r, n_g, n_b);
    } else {
        let n = hash21(pixel_coord + vec2f(t * 17.13, 3.71)) + hash21(pixel_coord + vec2f(t * 7.89, 11.23)) - 1.0;
        noise = vec3f(n);
    }

    // Premultiplied compositing: scale the energy by the existing alpha
    let grain_rgb = col.rgb + noise * (params.intensity * col.a);
    let final_rgb = max(vec3f(0.0), grain_rgb);

    return vec4f(final_rgb, col.a);
}
"""


class Grain(PostProcessEffect):


    editor_category = 'Color & Film'
    name = "Grain"
    needs_bg = False
    order = PostProcessEffect.STAGE_FILTER
    is_group_effect = False

    def is_active(self, processor: Any) -> bool:
        return self.intensity > 1e-4

    def __init__(self, intensity: Annotated[float, Range(0.0, 0.5, 0.01)] = 0.08, speed: Annotated[float, Range(0.0, 60.0, 1.0)] = 24.0, colored: bool = False):
        super().__init__(name="Grain", allow_multiple=False)
        self.intensity = float(intensity)
        self.speed = float(speed)
        self.colored = bool(colored)
        self._initialized = False

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 32}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            GRAIN_WGSL,
            [processor.single_tex_layout, self.uniform_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )
        self._initialized = True

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
        **kwargs,
    ) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        data = np.array([
            self.intensity, self.speed, processor.time,
            1.0 if self.colored else 0.0,
            float(processor.width), float(processor.height), 0.0, 0.0,
        ], dtype=np.float32)
        self.upload_uniforms_if_changed(processor, self.buf, data)

        tex_bg = processor.get_single_tex_bind_group(input_view)

        p = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p.set_scissor_rect(*scissor)
        p.set_pipeline(self.pipeline)
        p.set_bind_group(0, tex_bg)
        p.set_bind_group(1, self.bg_uniform)
        p.draw(3)
        p.end()

    def copy(self) -> Grain:
        new_obj = Grain(intensity=self.intensity, speed=self.speed, colored=self.colored)
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> Grain:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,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" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


# =====================================================================
# Preset: Vignette
# =====================================================================

VIGNETTE_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct VignetteParams {
    center: vec2f,
    resolution: vec2f,
    radius: f32,
    softness: f32,
    intensity: f32,
    keep_circular: f32,
    color: vec4f,
};
@group(1) @binding(0) var<uniform> params: VignetteParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let col = textureSample(in_tex, in_smp, in.uv);
    if (col.a <= 1e-5) {
        discard;
    }

    var delta = in.uv - params.center;
    if (params.keep_circular > 0.5) {
        let aspect = params.resolution.x / max(params.resolution.y, 1.0);
        delta.x *= aspect;
    }

    let dist = length(delta);
    let edge0 = params.radius;
    let edge1 = max(params.radius + params.softness, edge0 + 1e-4);
    let v_factor = smoothstep(edge0, edge1, dist) * params.intensity;

    // Tint toward the vignette color, respecting premultiplied alpha
    let target_tint = params.color.rgb * col.a;
    let final_rgb = mix(col.rgb, target_tint, clamp(v_factor, 0.0, 1.0));

    return vec4f(final_rgb, col.a);
}
"""


class Vignette(PostProcessEffect):


    editor_category = 'Color & Film'
    name = "Vignette"
    needs_bg = False
    order = PostProcessEffect.STAGE_FILTER
    is_group_effect = True

    def __init__(
        self,
        radius: Annotated[float, Range(0.0, 1.5, 0.02)] = 0.5,
        softness: Annotated[float, Range(0.01, 1.5, 0.02)] = 0.45,
        intensity: Annotated[float, Range(0.0, 1.0, 0.05)] = 0.7,
        center: Sequence[float] = (0.5, 0.5),
        color: Sequence[float] | str | None = None,
        keep_circular: bool = True,
    ):
        super().__init__(name="Vignette", allow_multiple=False)
        self.radius = float(radius)
        self.softness = float(softness)
        self.intensity = float(intensity)
        self.center = (float(center[0]), float(center[1]))
        self.color = color
        self.keep_circular = bool(keep_circular)
        self._initialized = False

    def is_active(self, processor: Any) -> bool:
        return self.intensity > 1e-4

    def _get_color(self) -> tuple[float, float, float, float]:
        if self.color is None:
            return (0.0, 0.0, 0.0, 1.0)
        if isinstance(self.color, str):
            try:
                from manimlib.utils.color import color_to_rgba
                return tuple(color_to_rgba(self.color))
            except Exception:
                pass
        if isinstance(self.color, (list, tuple, np.ndarray)):
            if len(self.color) == 3:
                return (float(self.color[0]), float(self.color[1]), float(self.color[2]), 1.0)
            elif len(self.color) >= 4:
                return (
                    float(self.color[0]),
                    float(self.color[1]),
                    float(self.color[2]),
                    float(self.color[3]),
                )
        return (0.0, 0.0, 0.0, 1.0)

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(size=48, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 48}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            VIGNETTE_WGSL,
            [processor.single_tex_layout, self.uniform_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )
        self._initialized = True

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
        **kwargs,
    ) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        cr, cg, cb, ca = self._get_color()
        data = np.array([
            self.center[0], self.center[1],
            float(processor.width), float(processor.height),
            self.radius, self.softness, self.intensity,
            1.0 if self.keep_circular else 0.0,
            cr, cg, cb, ca,
        ], dtype=np.float32)
        self.upload_uniforms_if_changed(processor, self.buf, data)

        tex_bg = processor.get_single_tex_bind_group(input_view)

        p = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p.set_scissor_rect(*scissor)
        p.set_pipeline(self.pipeline)
        p.set_bind_group(0, tex_bg)
        p.set_bind_group(1, self.bg_uniform)
        p.draw(3)
        p.end()

    def copy(self) -> Vignette:
        new_obj = Vignette(
            radius=self.radius,
            softness=self.softness,
            intensity=self.intensity,
            center=self.center,
            color=self.color,
            keep_circular=self.keep_circular,
        )
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> Vignette:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAFCElEQVR42u3aXWhbVRwA8P//5ObepEma3iZt05rWJf3Q0jLUPvjgLA4nrMzNKVb8oCKTgS9DmSAizK/pi4qIT4ooZX0QFMSJWl/GxvDBF4eMlXbrF87arWts+r0kTc/fh3Nvkq5NmrTxppPzJ1wO4eTknt/9n3PPzQl2dHSAjOzBJIEEkkASSAJJIAkkgSSQDAkkgSSQBNppoRRU266qtaHwHeFG3V/FmG0+Ojs5NvznlaGVRGInd3K3y6EAXFiK/YdAdeHGzv0HZmrDk0k2hco1xc4Uu6baq7u0B8qd/onL35/qHR24mLuR1tblonR4cLAs/8o2hE92VSdW+cHLf68QFR+ozO3e98RTI3rwDFdscwmbptnsyBgDxhKEN2LJ6cQSOIJNx08ejox+/v7bi/PzOVrr6xvcpk5PT2tB9R/xuhggQ9znLeufXSryHFQVbOh4/qXzTJ+Kc2RMvIAxRAZohKg5thj/0Rk88uW3odb2nTO4vDZ2or4aERjisYCuK6yYQP66YO3DB/+YjYFJg4whMmRCh4GpI4IT9E/OPXTig1Br2w4B6vZ7hQ5DYAC94UDRgBxlZQ17u0aWEpDKmoz0EUYAcIsRAPw6vXjo3Y9dHk/JdcIO9WhARwAEQECR9iHNXhyg+zr3DszHISNxwEgcBEQAFIcNP/vLtbmjb7xVcqCv7wpCWgfEiX9U78PtA+k1gRF7OTBEw50hExNOygiy8gBwgqHq5tIOtPs9TqNknq9IIkTscGnbBWpq3z2T4EaypLImo2waZY3RxfhjPS+USkdl+Gm4du17KMYaA3i1psLBcOtANkWZdniz0Zh5Iy5Jrq+ZD7UpdntJgA7o7jSMyWNeU0SATpdj60Ae3ReJJ8Uck04ZyJhyNksfEcML8fqmFut1fIrt9WDVmuTJKAmpZytdvvxu+RtUcul6jBMY87D5BWmifJMzmkgGSwH0c9ud69/ENI4ow3sB7xaBNM3BN16R49rLsUkkOeh+v8U6LU41/8q7VNtWgBARbs9AgL6WYP71j1W6cAtAsdjNLHM8pQ55PeYxiEYiVgI9WF5W6EfaVaVgoKVoVNwFyXz2JQAgAgIgyl9IV5WJkSuW6TgZ+zCU9UmCAAiIzA6IrhBRt0d1YIFAC9F//JpCZLRJoiWTB1JYm0WzR/vLQqDDPk8OnVRJIFFaDe7VlMKAVpPJqticIUypJjPKmZcke5SPDyRXVqzRCajKK3W+HDoZLiQuNTcKtEdlFVjgSnrk0sVKldF6mlRCbZZEjW7tdF+vZelzurVhsyrG4OIA6UFBxAEI6BknKwwoOnW9aWUeOBFxIg7EiRMREfEMnaz5wxDuvjE8PjhgjU577mWxeb4ERic4ACfgRFwYEXCiGizwF8UL58+2Pf7cUJwT58Q5EQfO09kERARItOHTxv5a7xdH3gGrdh3cjL08dj3XBCQyhYADcaJVMo7Gi8MqAQNigDx/oNjy8tWz/YeefPqnSIw4B25IAedEnDhHZo7otUZ7qtw/vHl8aWHBGiAO8NvCcpFWUQX+ohiZnDjz3Tf3VDhSOmTqgDncbhlZXXXecydfs2xwlX5fbHri6u+nPuvk0RqN0dokEsMttVYKu7VHb0589WL3+OAl+B8F5vkv18xtn2VUuLntozu15p297WMREKzbOLTZlLmZ6G2xcWgdEMi9eRkSSAJJIAkkgSSQBJJAMiSQBJJAEqjk8S/6LEwGRcfA3AAAAABJRU5ErkJggg==" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )

# =====================================================================
# Preset: Alpha & Luminance Masking (Chained Multi-Masking)
# =====================================================================

MASK_WGSL = """
@group(0) @binding(0) var mob_tex: texture_2d<f32>;
@group(0) @binding(1) var mob_smp: sampler;

@group(1) @binding(0) var mask_tex: texture_2d<f32>;
@group(1) @binding(1) var mask_smp: sampler;

struct MaskParams {
    invert: f32,
    use_luminance: f32,
    mode: f32,
    _pad: f32,
};
@group(2) @binding(0) var<uniform> params: MaskParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let color = textureSample(mob_tex, mob_smp, in.uv);
    let mask_val = textureSample(mask_tex, mask_smp, in.uv);

    var m: f32;
    if (params.use_luminance > 0.5) {
        m = dot(mask_val.rgb, vec3f(0.2126, 0.7152, 0.0722)) * mask_val.a;
    } else {
        m = mask_val.a;
    }

    if (params.invert > 0.5) {
        m = 1.0 - m;
    }

    var factor = m;
    if (params.mode > 0.5) {
        factor = 1.0 - m;
    }

    let final_rgb = color.rgb * factor;
    let final_a = color.a * factor;

    if (final_a <= 1e-5 && dot(final_rgb, vec3f(1.0)) <= 1e-5) {
        discard;
    }

    return vec4f(final_rgb, final_a);
}
"""


class Mask(PostProcessEffect):


    editor_category = 'Mask & Key'
    name = "Mask"
    is_group_effect = True
    allow_multiple = True
    needs_bg = False
    order = PostProcessEffect.STAGE_MASK  # Evaluated first to clip the layer

    def __init__(
        self,
        mask: Mobject | Sequence[Mobject],
        invert: bool = False,
        use_luminance: bool = False,
        mode: Literal["intersect", "subtract"] = "intersect",
    ):
        super().__init__(name="Mask", allow_multiple=True)
        if isinstance(mask, (list, tuple)):
            from manimlib.mobject.mobject import Group
            self.mask = Group(*mask)
        else:
            self.mask = mask
        self.invert = bool(invert)
        self.use_luminance = bool(use_luminance)
        self.mode = mode.lower()
        self.mask.set_hidden(True)
        self._ensure_solid_stencil(self.mask)
        self._initialized = False

    def _ensure_solid_stencil(self, mob: Mobject) -> None:
        # from manimlib.constants import WHITE
        # for sm in mob.get_family():
        #     if hasattr(sm, "get_fill_opacity") and sm.get_fill_opacity() == 0.0:
        #         sm.set_fill(color=WHITE, opacity=1.0)
        pass

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 16}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            MASK_WGSL,
            [processor.single_tex_layout, processor.single_tex_layout, self.uniform_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )
        self.pipeline_replace = processor.create_fullscreen_pipeline(
            MASK_WGSL,
            [processor.single_tex_layout, processor.single_tex_layout, self.uniform_layout],
            blend=None,
        )
        self._initialized = True

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
        **kwargs,
    ) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        self._ensure_solid_stencil(self.mask)

        renderer = getattr(processor, "renderer", None)
        if renderer is not None:
            renderer.render_mobject_to_view(encoder, self.mask, processor.mask_view)

        mode_val = 1.0 if self.mode in ("subtract", "difference") else 0.0
        data = np.array([
            1.0 if self.invert else 0.0,
            1.0 if self.use_luminance else 0.0,
            mode_val,
            0.0,
        ], dtype=np.float32)
        self.upload_uniforms_if_changed(processor, self.buf, data)

        bg_mob = processor.get_single_tex_bind_group(input_view)
        bg_mask = processor.get_single_tex_bind_group(processor.mask_view)

        p = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p.set_scissor_rect(*scissor)
        active_pipeline = self.pipeline_replace if load_op == wgpu.LoadOp.clear else self.pipeline
        p.set_pipeline(active_pipeline)
        p.set_bind_group(0, bg_mob)
        p.set_bind_group(1, bg_mask)
        p.set_bind_group(2, self.bg_uniform)
        p.draw(3)
        p.end()

    def copy(self) -> Mask:
        new_obj = Mask.__new__(Mask)
        PostProcessEffect.__init__(new_obj, name="Mask", allow_multiple=True)
        new_obj.mask = self.mask
        new_obj.invert = self.invert
        new_obj.use_luminance = self.use_luminance
        new_obj.mode = self.mode
        new_obj._initialized = self._initialized
        if self._initialized:
            new_obj.uniform_layout = self.uniform_layout
            new_obj.buf = self.buf
            new_obj.bg_uniform = self.bg_uniform
            new_obj.pipeline = self.pipeline
            new_obj.pipeline_replace = self.pipeline_replace
            new_obj._last_uniform_data = (
                self._last_uniform_data.copy()
                if self._last_uniform_data is not None
                else None
            )
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> Mask:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2.5" y="2.5" width="19" height="19" rx="2" fill="#94A3B8" fill-opacity="0.18" stroke="#94A3B8" stroke-width="1" stroke-dasharray="2 1.6"/>'
        '<circle cx="12" cy="12" r="6.5" fill="#58C4DD"/>'
        '<path d="M8 9.5H16M7 12H17M8 14.5H16" stroke="#1E3A8A" stroke-width="1"/>'
        '</svg>'
    )


# =====================================================================
# Preset: Fast Separable Half-Resolution Gaussian Glow
# =====================================================================

GLOW_PASS1_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct GlowParams {
    radius: f32,
    intensity: f32,
    threshold: f32,
    softness: f32,
    resolution: vec2f,
    _pad0: f32,
    _pad1: f32,
    tint: vec4f,
};
@group(1) @binding(0) var<uniform> params: GlowParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

fn extract_glow(color: vec4f, threshold: f32, softness: f32) -> vec4f {
    if (color.a <= 1e-4) {
        return vec4f(0.0);
    }
    if (threshold <= 0.0) {
        return color;
    }
    let lum = dot(color.rgb, vec3f(0.2126, 0.7152, 0.0722));
    let knee = max(threshold * softness, 1e-4);
    var soft = lum - threshold + knee;
    soft = clamp(soft, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee);
    let factor = max(lum - threshold, soft) / max(lum, 1e-4);
    let scale = max(factor, 0.0);
    return vec4f(color.rgb * scale, color.a * scale);
}

const SAMPLES: i32 = 16;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let r = max(params.radius, 0.5);
    let step_px = max(r / f32(SAMPLES), 1.0);
    let actual_radius = step_px * f32(SAMPLES);
    let sigma = max(actual_radius * 0.38, 1.0);
    let two_sigma_sq = 2.0 * sigma * sigma;

    let inv_res_x = 1.0 / params.resolution.x;

    var accum = vec4f(0.0);
    var total_weight = 0.0;

    for (var i = -SAMPLES; i <= SAMPLES; i = i + 1) {
        let offset_px = f32(i) * step_px;
        let weight = exp(-(offset_px * offset_px) / two_sigma_sq);
        let sample_uv = in.uv + vec2f(offset_px * inv_res_x, 0.0);

        var sample_col = textureSample(in_tex, in_smp, sample_uv);
        sample_col = extract_glow(sample_col, params.threshold, params.softness);

        accum = accum + sample_col * weight;
        total_weight = total_weight + weight;
    }

    return accum / max(total_weight, 1e-4);
}
"""

GLOW_PASS2_WGSL = """
@group(0) @binding(0) var blur_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct GlowParams {
    radius: f32,
    intensity: f32,
    threshold: f32,
    softness: f32,
    resolution: vec2f,
    _pad0: f32,
    _pad1: f32,
    tint: vec4f,
};
@group(1) @binding(0) var<uniform> params: GlowParams;

@group(2) @binding(0) var orig_tex: texture_2d<f32>;
@group(2) @binding(1) var orig_smp: sampler;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

const SAMPLES: i32 = 16;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let r = max(params.radius, 0.5);
    let step_px = max(r / f32(SAMPLES), 1.0);
    let actual_radius = step_px * f32(SAMPLES);
    let sigma = max(actual_radius * 0.38, 1.0);
    let two_sigma_sq = 2.0 * sigma * sigma;

    let inv_res_y = 1.0 / params.resolution.y;

    var accum = vec4f(0.0);
    var total_weight = 0.0;

    for (var i = -SAMPLES; i <= SAMPLES; i = i + 1) {
        let offset_px = f32(i) * step_px;
        let weight = exp(-(offset_px * offset_px) / two_sigma_sq);
        let sample_uv = in.uv + vec2f(0.0, offset_px * inv_res_y);

        let sample_col = textureSample(blur_tex, in_smp, sample_uv);
        accum = accum + sample_col * weight;
        total_weight = total_weight + weight;
    }

    let blur_col = accum / max(total_weight, 1e-4);
    let orig = textureSample(orig_tex, orig_smp, in.uv);

    let halo_rgb = blur_col.rgb * params.intensity * params.tint.rgb;
    let final_rgb = orig.rgb + halo_rgb;
    let final_a = orig.a;

    if (final_a <= 1e-5 && dot(final_rgb, vec3f(1.0)) <= 1e-5) {
        discard;
    }

    return vec4f(final_rgb, final_a);
}
"""


class Glow(PostProcessEffect):


    editor_category = 'Bloom & Light'
    name = "Glow"
    is_group_effect = True
    needs_bg = False
    order = PostProcessEffect.STAGE_BLOOM

    def is_active(self, processor: Any) -> bool:
        return self.intensity > 1e-4 and self.radius > 0.1

    def __init__(
        self,
        radius: Annotated[float, Range(0.0, 120.0, 1.0)] = 30.0,
        intensity: Annotated[float, Range(0.0, 6.0, 0.05)] = 1.5,
        threshold: Annotated[float, Range(0.0, 1.0, 0.02)] = 0.0,
        softness: Annotated[float, Range(0.0, 1.0, 0.05)] = 0.5,
        color: RGBColor = None,
    ):
        super().__init__(name="Glow", allow_multiple=False)
        self.radius = float(radius)
        self.intensity = float(intensity)
        self.threshold = float(threshold)
        self.softness = float(softness)
        self.color = color

        self._initialized = False
        self._temp_texture: Any | None = None
        self._temp_view: Any | None = None
        self._temp_size: tuple[int, int] = (0, 0)

    def _get_tint(self) -> tuple[float, float, float, float]:
        if self.color is None:
            return (1.0, 1.0, 1.0, 1.0)
        if isinstance(self.color, str):
            try:
                from manimlib.utils.color import color_to_rgba
                return tuple(color_to_rgba(self.color))
            except Exception:
                pass
        if isinstance(self.color, (list, tuple, np.ndarray)):
            if len(self.color) == 3:
                return (float(self.color[0]), float(self.color[1]), float(self.color[2]), 1.0)
            elif len(self.color) >= 4:
                return (float(self.color[0]), float(self.color[1]), float(self.color[2]), float(self.color[3]))
        return (1.0, 1.0, 1.0, 1.0)

    def _ensure_intermediate_texture(self, processor: Any) -> Any:
        w = max(1, int(processor.width) // 2)
        h = max(1, int(processor.height) // 2)
        if self._temp_texture is None or self._temp_size != (w, h):
            self._temp_texture = processor.device.create_texture(
                size=(w, h, 1),
                format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
            )
            self._temp_view = self._temp_texture.create_view()
            self._temp_size = (w, h)
        return self._temp_view

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])

        self.buf = device.create_buffer(size=48, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 48}}],
        )

        self.pipeline_p1 = processor.create_fullscreen_pipeline(
            GLOW_PASS1_WGSL,
            [processor.single_tex_layout, self.uniform_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )

        self.pipeline_p2 = processor.create_fullscreen_pipeline(
            GLOW_PASS2_WGSL,
            [processor.single_tex_layout, self.uniform_layout, processor.single_tex_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )
        self._initialized = True

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
    ) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        tint_r, tint_g, tint_b, tint_a = self._get_tint()
        data = np.array([
            self.radius,
            self.intensity,
            self.threshold,
            self.softness,
            float(processor.width),
            float(processor.height),
            0.0,
            0.0,
            tint_r,
            tint_g,
            tint_b,
            tint_a,
        ], dtype=np.float32)
        self.upload_uniforms_if_changed(processor, self.buf, data)

        # Use the engine's shared scratch texture (not a private one)
        intermediate_view = processor.scratch_view
        bg_pass1_tex = processor.get_single_tex_bind_group(input_view)

        # Pass 1: horizontal into the scratch texture
        p1 = encoder.begin_render_pass(color_attachments=[{
            "view": intermediate_view,
            "load_op": wgpu.LoadOp.clear,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p1.set_scissor_rect(*processor.get_scratch_scissor(scissor))
        p1.set_pipeline(self.pipeline_p1)
        p1.set_bind_group(0, bg_pass1_tex)
        p1.set_bind_group(1, self.bg_uniform)
        p1.draw(3)
        p1.end()

        # Pass 2: vertical into the final target_view
        bg_pass2_blur = processor.get_single_tex_bind_group(intermediate_view)
        bg_pass2_orig = processor.get_single_tex_bind_group(input_view)

        p2 = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p2.set_scissor_rect(*scissor)
        p2.set_pipeline(self.pipeline_p2)
        p2.set_bind_group(0, bg_pass2_blur)
        p2.set_bind_group(1, self.bg_uniform)
        p2.set_bind_group(2, bg_pass2_orig)
        p2.draw(3)
        p2.end()

    def copy(self) -> Glow:
        new_obj = Glow(
            radius=self.radius,
            intensity=self.intensity,
            threshold=self.threshold,
            softness=self.softness,
            color=self.color,
        )
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> Glow:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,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" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


# =====================================================================
# Preset: Cyberpunk Glitch
# =====================================================================

GLITCH_WGSL = """
@group(0) @binding(0) var layer_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct GlitchParams {
    intensity: f32,
    speed: f32,
    time: f32,
    slice_height: f32,
    resolution: vec2f,
    _pad0: f32,
    _pad1: f32,
};
@group(1) @binding(0) var<uniform> params: GlitchParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

fn hash12(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash22(p: vec2f) -> vec2f {
    var p3 = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    if (params.intensity <= 0.0) {
        let col = textureSample(layer_tex, in_smp, in.uv);
        if (col.a <= 1e-4) { discard; }
        return col;
    }

    let rate = max(params.speed * 2.2, 16.0);
    let t_step = floor(params.time * rate);
    let t_sub = floor(params.time * rate * 2.0);

    let burst_rnd = hash12(vec2f(t_step, 19.83));
    let is_active = burst_rnd < clamp(params.intensity * 0.85 + 0.15, 0.25, 0.98);

    var uv = in.uv;

    if (is_active) {
        let chunk_size = max(params.slice_height * 2.5, 36.0);
        let chunk_id = floor(in.position.y / chunk_size);
        let chunk_rnd = hash12(vec2f(chunk_id, t_step));

        if (chunk_rnd > (1.0 - params.intensity * 0.6)) {
            let shift_x = (hash12(vec2f(chunk_id * 7.13, t_step * 3.41)) - 0.5) * params.intensity * 0.08;
            uv.x += shift_x;
        }

        let scan_size = max(params.slice_height * 0.5, 6.0);
        let scan_id = floor(in.position.y / scan_size);
        let scan_rnd = hash12(vec2f(scan_id, t_sub));

        if (scan_rnd > (1.0 - params.intensity * 0.35)) {
            let micro_x = (hash12(vec2f(scan_id * 11.2, t_sub)) - 0.5) * params.intensity * 0.03;
            uv.x += micro_x;
        }

        let v_trigger = hash12(vec2f(t_step, 87.12));
        if (v_trigger > (1.0 - params.intensity * 0.45)) {
            let shift_y = (hash12(vec2f(t_step * 5.2, 13.7)) - 0.5) * params.intensity * 0.025;
            uv.y += shift_y;
        }
    }

    let base = textureSample(layer_tex, in_smp, uv);
    var final_rgb = base.rgb;
    var final_a = base.a;

    if (is_active) {
        let c_rnd = hash22(vec2f(t_step, 45.19));
        let chroma_mag = params.intensity * 0.022;
        let offset = vec2f((c_rnd.x - 0.5) * chroma_mag, (c_rnd.y - 0.5) * chroma_mag * 0.35);

        let sample_r = textureSample(layer_tex, in_smp, uv + offset);
        let sample_c = textureSample(layer_tex, in_smp, uv - offset);

        let energy_r = max(max(sample_r.r, sample_r.g), sample_r.b) * sample_r.a;
        let energy_c = max(max(sample_c.r, sample_c.g), sample_c.b) * sample_c.a;
        let red_fringe = vec3f(1.0, 0.08, 0.25) * energy_r;
        let cyan_fringe = vec3f(0.05, 0.85, 1.0) * energy_c;
        let fringe_a = max(sample_r.a, sample_c.a) * 0.8;

        final_rgb = max(final_rgb, max(red_fringe, cyan_fringe) * 0.85);
        final_a = max(final_a, fringe_a);
    }

    if (final_a <= 1e-4) {
        discard;
    }

    return vec4f(final_rgb, final_a);
}
"""


class Glitch(PostProcessEffect):


    editor_category = 'Distortion'
    name = "Glitch"
    is_group_effect = False
    needs_bg = False
    order = PostProcessEffect.STAGE_DISTORTION

    def is_active(self, processor: Any) -> bool:
        return self.intensity > 1e-4

    def __init__(self, intensity: Annotated[float, Range(0.0, 2.0, 0.05)] = 0.6, speed: Annotated[float, Range(0.0, 30.0, 0.5)] = 8.0, slice_height: Annotated[float, Range(2.0, 128.0, 1.0)] = 16.0):
        super().__init__(name="Glitch", allow_multiple=False)
        self.intensity = float(intensity)
        self.speed = float(speed)
        self.slice_height = float(slice_height)
        self._initialized = False

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 32}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            GLITCH_WGSL, [processor.single_tex_layout, self.uniform_layout], blend=PREMULTIPLIED_ADDITIVE_BLEND
        )
        self._initialized = True

    def apply(self, processor: Any, encoder: Any, input_view: Any, target_view: Any, load_op: Any = wgpu.LoadOp.load, scissor: Any = None, **kwargs) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        data = np.array([
            self.intensity,
            self.speed,
            processor.time,
            self.slice_height,
            float(processor.width),
            float(processor.height),
            0.0,
            0.0,
        ], dtype=np.float32)
        self.upload_uniforms_if_changed(processor, self.buf, data)

        tex_bg = processor.get_single_tex_bind_group(input_view)

        p = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p.set_scissor_rect(*scissor)
        p.set_pipeline(self.pipeline)
        p.set_bind_group(0, tex_bg)
        if hasattr(self, "bg"):
            p.set_bind_group(1, self.bg)
        elif hasattr(self, "bg_uniform"):
            p.set_bind_group(1, self.bg_uniform)
        p.draw(3)
        p.end()

    def copy(self) -> Glitch:
        new_obj = Glitch(
            intensity=self.intensity,
            speed=self.speed,
            slice_height=self.slice_height,
        )
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> Glitch:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAFkUlEQVR42u2aa2xURRSAz8zc3e3uXso+WlraLX23FFTAtqkS0UYrIKC8StKIUVAwokFq0vKOYoJolCjVqJGEJgaN/NCERP6I/jBKCCoEJSEUChS0bQD7lO3u3sfM8Qc+aGnL7W659THza7N3zp1zv5nzmDNDSktLQbahG5UIJCAJSAKSgCQgCUgCkoBkk4AkIAnI9qbEIYOI134QQiSgP1caparPl1MyNSM7xzsuWde0K21tF5pOXmn9RQjxjyWlAharnh6dN2sajUvJmwNK8qoz762sWrAE1VTs04kpABEJkHLKkhwtEOv67psv93/Weamd0SEN1uMxsrMBwAGQEMreXmht5ZRa9Az4PDoWli/4YkHNprplFMVoAyKkaGLmkvot473pJGqQnuh1QwOYAsJaDpCc2yv1ssrAmWON77yN0fCg2sdiME1V6t4vB3ghbjrt7c5Vz2xAaLbY32Ga3X4XRCPlhnH/jFlfHf3aRcmoOWnC2NKKe558Y7ePBmnUIEPLU4F3RbEkr+ypXR8EsopMMfhEKWirGRLEOSZdkZcH82sChlFb85w7NVMIMTqACGNLymdWrFlPOsLE2lvQEJO5e86GrSlZhaYQY+593IY+JTsIaX/US0Oatm9jQ3hcYDQAETI7LaNi7Sa83qasWDwX5UxduGEL+ib8FenGJnnhfL7DuTQ9H2bN/dvihMjzpfARTt4ggPKcrrL6zdgRjkMzbopu4Vq58okIc44hoKoI1k3Ph+ra6//M0PX3al/tSw4mBojSO6eXjfemx63cLOZsD5VkpIVMPjaGxkwzI+gAyBrE7ji/OzPXEBg/oHyHs7hmOUaNuPUTAlXF/fCyxbrTNQZ4EGfrZE1JHlSvuvHhBMPYtmqT8Kda9wC0v/MhuS63LxBKUMlKhyuaM1kkee3n4zCNggwV1NuGTB1Nc17xdN1yOtYPEBLiK5mKET1BLYXANh1CyX6brYwI8RAqj2XnwdzqofoETPPZ6qeT07KEtUXUD5CHMX/RZDQT/SqOGCUslBPi9u5AHozglvICqN44fLeQpu2tfzOs+kcMyAUkyR8AMQoRGinzBQNI7KsWUMGDKgVIsdLZKURxMM1KvjbAB/2LN+hVfVA7LR+q11rpPFHXG9Zuj1gI+f0ARYWIdXUCJaPhDnhPZxexK6VWuDlpghNYrnURD+f3TSrUb6bhQEDdZ5qIkqhdMELcyFtbflZsWY4EYLZOVxflwuIV1qVSDWPzijoaSB8+5NMB4af31EnqSTQJVijJdELrbz2M2uGDnIZemKmCb9pIBZM5f2RKqTZsyB/4AS2xSG9Xa4Iaf2tonounaazPDt+MOI8oj2YVQNWikcr6THP1opUp6dnDbNAGAmo2jdOffETcjkSWT7cZ/Xzfpy5TtwHQA2G+sbQAquvjE8/QtMa6nX1D7/KVG5O84z8eLe67pNJgfEMe5npmW9OBX9s8t96+GOdpPgXAD1os7pckobgjkHb2apcymMKDVBSbDf34669U7tzNR76hT1KoyrU9exrd3IBbnzFQgLMez7rzp6BhXSLv8QlkaL3kinjgcnvg3ddmbN6mn+uwPoyL0cM8fHDHy6S3g9jing3GjlyNjE4oZHQkJVch9h459MP2F1mKanXtOOgJFj2446WO9hZ7gtcYH/ugEB8fOfTTxdXL1m/1eNOHKYAolHzvAm/zscZdb6EeHZYOB0hkwk2CdteYyPC3XBGRMFZWVrFw+ePeQJYZ1tAU1zZrjFGHSznhBOX08f17P2y7cF5hdOhjNaO4WAA4ElRX00jzWbRzhRIr14AREQhxud25JVMnFRYl+/yc885Lly80nWxrOSc4h/9uI3Hck5ZHzzeD+j/gIm93SEASkAQkAUlAEpAEJAFJBBKQBCQBjWH7HXxOF/AIWCZkAAAAAElFTkSuQmCC" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


# =====================================================================
# Preset: Trajectory-Aware Motion Blur
# =====================================================================

MOTION_BLUR_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct Params {
    direction: vec2f,
    strength: f32,
    _pad: f32,
};

@group(1) @binding(0) var<uniform> params: Params;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

const SAMPLES: i32 = 16;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let dir = params.direction * params.strength;

    if (length(dir) <= 1e-5) {
        let col = textureSample(
            in_tex,
            in_smp,
            in.uv
        );

        if (col.a <= 1e-4) {
            discard;
        }

        return col;
    }

    var accum = vec4f(0.0);

    let step = 1.0 / f32(SAMPLES - 1);

    for (var i = 0; i < SAMPLES; i = i + 1) {
        let t = f32(i) * step - 0.5;

        accum += textureSample(
            in_tex,
            in_smp,
            in.uv + dir * t
        );
    }

    let col = accum / f32(SAMPLES);

    if (col.a <= 1e-4) {
        discard;
    }

    return col;
}
"""


class MotionBlur(PostProcessEffect):


    editor_category = 'Blur'
    name = "MotionBlur"
    is_group_effect = False
    needs_bg = False
    order = PostProcessEffect.STAGE_DISTORTION

    def is_active(self, processor: Any) -> bool:
        return self.intensity > 1e-4

    def __init__(
        self,
        direction: Sequence[float] | None = None,
        strength: Annotated[float, Range(0.0, 3.0, 0.05)] = 1.0,
        auto_direction: bool | None = None,
        max_blur: Annotated[float, Range(0.01, 1.0, 0.02)] = 0.25,
        mobject: Mobject | None = None,
    ):
        super().__init__(
            name="MotionBlur",
            allow_multiple=False,
        )

        # --------------------------------------------------------------
        # MANUAL 3D DIRECTION
        # --------------------------------------------------------------

        self.manual_direction: (
            tuple[float, float, float] | None
        ) = None

        if direction is not None:
            vec = np.asarray(
                direction,
                dtype=np.float64,
            ).reshape(-1)

            if vec.size < 2:
                raise ValueError(
                    "MotionBlur direction must contain "
                    "at least 2 components."
                )

            if vec.size == 2:
                vec = np.array(
                    [
                        vec[0],
                        vec[1],
                        0.0,
                    ],
                    dtype=np.float64,
                )
            else:
                vec = vec[:3]

            norm = float(np.linalg.norm(vec))

            if norm > 1e-12:
                vec /= norm
            else:
                vec[:] = (
                    1.0,
                    0.0,
                    0.0,
                )

            self.manual_direction = (
                float(vec[0]),
                float(vec[1]),
                float(vec[2]),
            )

        # --------------------------------------------------------------
        # MODE
        # --------------------------------------------------------------

        if auto_direction is None:
            self.auto_direction = direction is None
        else:
            self.auto_direction = bool(
                auto_direction
            )

        self.strength = float(strength)
        self.max_blur = float(max_blur)

        self.mobject = mobject

        # --------------------------------------------------------------
        # FRAME STATE
        # --------------------------------------------------------------

        # Position projected during the previous rendered frame.
        self._prev_projected_pos: (
            np.ndarray | None
        ) = None
        self._prev_camera_state: (
            tuple[np.ndarray, np.ndarray] | None
        ) = None

        # Time corresponding to _prev_projected_pos.
        self._last_motion_time: (
            float | None
        ) = None

        # Result calculated for the current frame.
        self._cached_dir: tuple[
            float,
            float,
        ] = (
            1.0,
            0.0,
        )

        self._cached_strength = 0.0

        # Smooth the blur's onset/release to avoid spikes when motion
        # starts after several static frames.
        self._smoothed_strength = 0.0
        self._strength_smoothing = 0.28
        self._strength_release = 0.45
        self._was_moving = False

        self._initialized = False

    # ==================================================================
    # ATTACH
    # ==================================================================

    def attach(
        self,
        mobject: Mobject,
    ) -> None:
        super().attach(mobject)

        self.mobject = mobject

        self._prev_projected_pos = None
        self._prev_camera_state = None
        self._last_motion_time = None

        self._cached_dir = (
            1.0,
            0.0,
        )

        self._cached_strength = 0.0
        self._smoothed_strength = 0.0
        self._was_moving = False

    # ==================================================================
    # WORLD POSITION
    # ==================================================================

    def _get_world_center(
        self,
        processor: Any,
    ) -> np.ndarray | None:
        """
        Get the Mobject's 3D center in world coordinates.

        No camera transform is applied here.
        """

        if self.mobject is None:
            return None

        try:
            if hasattr(
                self.mobject,
                "refresh_bounding_box",
            ):
                self.mobject.refresh_bounding_box(
                    recurse_down=True,
                )

            points = []

            for sm in self.mobject.get_family():
                try:
                    pts = sm.get_points()
                except Exception:
                    continue

                if pts is None:
                    continue

                if len(pts) == 0:
                    continue

                pts = np.asarray(
                    pts,
                    dtype=np.float64,
                )

                if pts.ndim != 2:
                    continue

                if pts.shape[1] < 2:
                    continue

                points.append(pts)

            if points:
                all_points = np.vstack(points)

                if all_points.shape[1] >= 3:
                    center = np.mean(
                        all_points[:, :3],
                        axis=0,
                    )
                else:
                    center = np.array(
                        [
                            np.mean(
                                all_points[:, 0]
                            ),
                            np.mean(
                                all_points[:, 1]
                            ),
                            0.0,
                        ],
                        dtype=np.float64,
                    )
            else:
                center = np.asarray(
                    self.mobject.get_center(),
                    dtype=np.float64,
                )

                if center.size < 3:
                    center = np.pad(
                        center,
                        (
                            0,
                            3 - center.size,
                        ),
                    )

                center = center[:3]

            return center.astype(
                np.float64,
                copy=False,
            )

        except Exception:
            return None

    # ==================================================================
    # CAMERA
    # ==================================================================

    def _get_camera(
        self,
        processor: Any,
    ) -> Any | None:
        return getattr(
            processor,
            "camera",
            None,
        )

    def _get_camera_frame(
        self,
        processor: Any,
    ) -> Any | None:
        camera = self._get_camera(
            processor
        )

        if camera is None:
            return None

        return getattr(
            camera,
            "frame",
            None,
        )

    # ==================================================================
    # 3D -> 2D PROJECTION
    # ==================================================================

    def _project_world_point(
        self,
        processor: Any,
        point: np.ndarray,
    ) -> np.ndarray:
        """
        Project a 3D world point to 2D camera coordinates.

        The point is first transformed by the CameraFrame's view
        matrix, then perspective is applied.

        VERY IMPORTANT:

        We do not simply do:

            view @ point -> xy

        because that ignores perspective.

        Nor do we project a vector from the origin. Motion tracking
        projects absolute positions.
        """

        frame = self._get_camera_frame(
            processor
        )

        point = np.asarray(
            point,
            dtype=np.float64,
        ).reshape(-1)

        if point.size < 3:
            point = np.pad(
                point,
                (
                    0,
                    3 - point.size,
                ),
            )

        point = point[:3]

        if frame is None:
            return point[:2].copy()

        # --------------------------------------------------------------
        # VIEW MATRIX
        # --------------------------------------------------------------

        try:
            view = np.asarray(
                frame.get_view_matrix(),
                dtype=np.float64,
            )

            if view.shape != (4, 4):
                raise ValueError(
                    "Invalid camera view matrix."
                )

            p = np.array(
                [
                    point[0],
                    point[1],
                    point[2],
                    1.0,
                ],
                dtype=np.float64,
            )

            # CameraFrame.to_fixed_frame_point() applies the view
            # matrix as p @ view.T, i.e. as view @ p for column vectors.
            # Using view.T here transposes the camera transform and breaks
            # screen-space motion tracking when the camera moves.
            camera_point = view @ p

        except Exception:
            # ----------------------------------------------------------
            # FALLBACK
            # ----------------------------------------------------------

            center = np.zeros(
                3,
                dtype=np.float64,
            )

            try:
                center = np.asarray(
                    frame.get_center(),
                    dtype=np.float64,
                ).reshape(-1)

                if center.size < 3:
                    center = np.pad(
                        center,
                        (
                            0,
                            3 - center.size,
                        ),
                    )

                center = center[:3]

            except Exception:
                pass

            return (
                point[:2] - center[:2]
            )

        # --------------------------------------------------------------
        # CAMERA PARAMETERS
        # --------------------------------------------------------------

        try:
            focal_distance = float(
                frame.get_focal_distance()
            )
        except Exception:
            focal_distance = 20.0

        try:
            scale = float(
                frame.get_scale()
            )
        except Exception:
            scale = 1.0

        focal_distance = max(
            abs(focal_distance),
            1e-8,
        )

        scale = max(
            abs(scale),
            1e-8,
        )

        # --------------------------------------------------------------
        # PERSPECTIVE
        # --------------------------------------------------------------

        #
        # CameraFrame's perspective convention places the camera
        # relative to focal_distance. The projected position is:
        #
        #        xy * focal / (focal - z)
        #
        # where z is camera-space depth.
        #
        z = float(
            camera_point[2]
        )

        denominator = (
            focal_distance - z
        )

        # Avoid singularity at the camera plane.
        if abs(denominator) < 1e-8:
            denominator = (
                1e-8
                if denominator >= 0.0
                else -1e-8
            )

        perspective = (
            focal_distance
            / denominator
        )

        projected = (
            camera_point[:2]
            * perspective
            / scale
        )

        return projected

    # ==================================================================
    # FRAME DIMENSIONS
    # ==================================================================

    def _get_frame_dimensions(
        self,
        processor: Any,
    ) -> tuple[float, float]:
        """
        Frame dimensions in scene units.
        """

        fw = 14.222222222222221
        fh = 8.0

        camera = self._get_camera(
            processor
        )

        if camera is None:
            return (
                fw,
                fh,
            )

        frame = getattr(
            camera,
            "frame",
            None,
        )

        if frame is not None:
            try:
                if hasattr(
                    frame,
                    "get_width",
                ):
                    fw = float(
                        frame.get_width()
                    )
            except Exception:
                pass

            try:
                if hasattr(
                    frame,
                    "get_height",
                ):
                    fh = float(
                        frame.get_height()
                    )
            except Exception:
                pass

        else:
            try:
                if (
                    hasattr(
                        camera,
                        "get_frame_width",
                    )
                    and hasattr(
                        camera,
                        "get_frame_height",
                    )
                ):
                    fw = float(
                        camera.get_frame_width()
                    )

                    fh = float(
                        camera.get_frame_height()
                    )
            except Exception:
                pass

        return (
            max(fw, 1e-8),
            max(fh, 1e-8),
        )

    # ==================================================================
    # GPU INITIALIZATION
    # ==================================================================

    def _init_gpu(
        self,
        processor: Any,
    ) -> None:
        device = processor.device

        self.uniform_layout = (
            device.create_bind_group_layout(
                entries=[
                    {
                        "binding": 0,
                        "visibility": (
                            wgpu.ShaderStage.FRAGMENT
                        ),
                        "buffer": {
                            "type": (
                                wgpu.BufferBindingType.uniform
                            ),
                        },
                    },
                ],
            )
        )

        self.buf = device.create_buffer(
            size=16,
            usage=(
                wgpu.BufferUsage.UNIFORM
                | wgpu.BufferUsage.COPY_DST
            ),
        )

        self.bg = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[
                {
                    "binding": 0,
                    "resource": {
                        "buffer": self.buf,
                        "offset": 0,
                        "size": 16,
                    },
                },
            ],
        )

        self.pipeline = (
            processor.create_fullscreen_pipeline(
                MOTION_BLUR_WGSL,
                [
                    processor.single_tex_layout,
                    self.uniform_layout,
                ],
                blend=PREMULTIPLIED_ADDITIVE_BLEND,
            )
        )

        self._initialized = True

    # ==================================================================
    # MOTION UPDATE
    # ==================================================================

    def _update_velocity(
        self,
        processor: Any,
    ) -> tuple[float, float, float]:
        """
        Compute the motion for the current frame.

        This function is deliberately idempotent per frame.

        It may be called by:

            is_active()
            apply()

        without consuming the same frame twice.
        """

        curr_time = getattr(
            processor,
            "time",
            None,
        )

        # ==============================================================
        # SAME FRAME CACHE
        # ==============================================================

        if (
            curr_time is not None
            and self._last_motion_time == curr_time
        ):
            return (
                self._cached_dir[0],
                self._cached_dir[1],
                self._cached_strength,
            )

        # ==============================================================
        # MANUAL MODE
        # ==============================================================

        if (
            not self.auto_direction
            or self.mobject is None
        ):
            if self.manual_direction is None:
                result = (
                    1.0,
                    0.0,
                    self.strength,
                )

                self._cached_dir = (
                    result[0],
                    result[1],
                )

                self._cached_strength = (
                    result[2]
                )

                self._last_motion_time = (
                    curr_time
                )

                return result

            dx, dy, dz = (
                self.manual_direction
            )

            # ----------------------------------------------------------
            # Project the 3D direction around the actual object position.
            #
            # This is essential for perspective.
            # ----------------------------------------------------------

            origin = self._get_world_center(
                processor
            )

            if origin is None:
                origin = np.zeros(
                    3,
                    dtype=np.float64,
                )

            direction3 = np.array(
                [
                    dx,
                    dy,
                    dz,
                ],
                dtype=np.float64,
            )

            norm = float(
                np.linalg.norm(direction3)
            )

            if norm > 1e-8:
                direction3 /= norm

            # Small local displacement.
            #
            # We don't use project(direction3) - project(0), because
            # that would incorrectly assume the object is at the
            # camera origin.
            epsilon = 1.0

            p0 = self._project_world_point(
                processor,
                origin,
            )

            p1 = self._project_world_point(
                processor,
                origin + direction3 * epsilon,
            )

            screen_delta = (
                p1 - p0
            )

            fw, fh = (
                self._get_frame_dimensions(
                    processor
                )
            )

            uv_delta = np.array(
                [
                    screen_delta[0] / fw,
                    -screen_delta[1] / fh,
                ],
                dtype=np.float64,
            )

            magnitude = float(
                np.linalg.norm(
                    uv_delta
                )
            )

            if magnitude > 1e-8:
                screen_direction = (
                    uv_delta / magnitude
                )

                result = (
                    float(
                        screen_direction[0]
                    ),
                    float(
                        screen_direction[1]
                    ),
                    min(
                        magnitude
                        * self.strength,
                        self.max_blur,
                    ),
                )

            else:
                result = (
                    1.0,
                    0.0,
                    0.0,
                )

            self._cached_dir = (
                result[0],
                result[1],
            )

            self._cached_strength = (
                result[2]
            )

            self._last_motion_time = (
                curr_time
            )

            return result

        # ==============================================================
        # AUTOMATIC 3D TRACKING
        # ==============================================================

        if (
            self.mobject is not None
            and self.mobject.__class__.__name__ == "CameraFrame"
        ):
            try:
                curr_center = np.asarray(self.mobject.get_center(), dtype=np.float64)
                curr_cam_loc = np.asarray(self.mobject.get_implied_camera_location(), dtype=np.float64)
            except Exception:
                self._last_motion_time = curr_time
                self._cached_strength = 0.0
                return (self._cached_dir[0], self._cached_dir[1], 0.0)

            if self._prev_camera_state is None:
                self._prev_camera_state = (curr_center.copy(), curr_cam_loc.copy())
                self._last_motion_time = curr_time
                self._cached_dir = (1.0, 0.0)
                self._cached_strength = 0.0
                return (1.0, 0.0, 0.0)

            prev_center, prev_cam_loc = self._prev_camera_state
            curr_proj_center = self._project_world_point(processor, curr_center)
            pan_delta = self._project_world_point(processor, prev_center) - curr_proj_center
            if np.linalg.norm(pan_delta) > 1e-8:
                delta = pan_delta
            else:
                rot_world = curr_center - 0.25 * (curr_cam_loc - prev_cam_loc)
                delta = self._project_world_point(processor, rot_world) - curr_proj_center
            self._prev_camera_state = (curr_center.copy(), curr_cam_loc.copy())
            current_projected = curr_proj_center
        else:
            world_pos = self._get_world_center(
                processor
            )

            if world_pos is None:
                self._last_motion_time = (
                    curr_time
                )

                self._cached_strength = 0.0

                return (
                    self._cached_dir[0],
                    self._cached_dir[1],
                    0.0,
                )

            current_projected = (
                self._project_world_point(
                    processor,
                    world_pos,
                )
            )

            # ==============================================================
            # FIRST FRAME
            # ==============================================================

            if self._prev_projected_pos is None:
                self._prev_projected_pos = (
                    current_projected.copy()
                )

                self._last_motion_time = (
                    curr_time
                )

                self._cached_dir = (
                    1.0,
                    0.0,
                )

                self._cached_strength = 0.0

                return (
                    1.0,
                    0.0,
                    0.0,
                )

            # ==============================================================
            # SCREEN-SPACE DISPLACEMENT
            # ==============================================================

            delta = (
                current_projected
                - self._prev_projected_pos
            )

        fw, fh = (
            self._get_frame_dimensions(
                processor
            )
        )

        # Camera coordinates:
        #
        #   +X -> right
        #   +Y -> up
        #
        # UV coordinates:
        #
        #   +U -> right
        #   +V -> down
        #
        du = float(delta[0]) / fw
        dv = -float(delta[1]) / fh

        displacement = np.array(
            [
                du,
                dv,
            ],
            dtype=np.float64,
        )

        magnitude = float(
            np.linalg.norm(
                displacement
            )
        )

        # ==============================================================
        # MOVING
        # ==============================================================

        if magnitude > 1e-8:
            direction = (
                displacement / magnitude
            )

            dir_x = float(
                direction[0]
            )

            dir_y = float(
                direction[1]
            )

            active_strength = min(
                magnitude * self.strength,
                self.max_blur,
            )

        # ==============================================================
        # NOT MOVING
        # ==============================================================

        else:
            dir_x = self._cached_dir[0]
            dir_y = self._cached_dir[1]
            active_strength = 0.0

        # ==============================================================
        # SMOOTH STRENGTH
        # ==============================================================
        #
        # A sudden transition from rest to motion can produce a large
        # one-frame displacement. Ease the blur in and out instead of
        # feeding that value directly to the shader.
        #
        # Suppress the onset impulse: a large first displacement after
        # a static frame must not immediately create a full-strength blur.
        moving_now = magnitude > 1e-8
        if moving_now and not self._was_moving:
            active_strength = min(
                active_strength,
                self.max_blur * 0.15,
            )

        # Use separate attack/release rates. The onset is capped above,
        # then sustained motion can ramp up normally; stopping fades out.
        alpha = (
            self._strength_smoothing
            if active_strength > self._smoothed_strength
            else self._strength_release
        )
        self._smoothed_strength += alpha * (
            active_strength - self._smoothed_strength
        )
        active_strength = min(
            max(self._smoothed_strength, 0.0),
            self.max_blur,
        )
        self._was_moving = moving_now

        # ==============================================================
        # COMMIT FRAME
        # ==============================================================

        #
        # THIS IS THE ONLY PLACE where the previous position advances.
        #
        self._prev_projected_pos = (
            current_projected.copy()
        )

        self._last_motion_time = (
            curr_time
        )

        self._cached_dir = (
            dir_x,
            dir_y,
        )

        self._cached_strength = (
            active_strength
        )

        return (
            dir_x,
            dir_y,
            active_strength,
        )

    # ==================================================================
    # ACTIVE
    # ==================================================================

    def is_active(
        self,
        processor: Any,
    ) -> bool:
        """
        Query the frame's state without consuming it twice.
        """

        _, _, strength = (
            self._update_velocity(
                processor
            )
        )

        return strength > 1e-4

    # ==================================================================
    # APPLY
    # ==================================================================

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        load_op: Any = wgpu.LoadOp.load,
        scissor: Any = None,
        **kwargs
    ) -> None:

        if not self._initialized:
            self._init_gpu(
                processor
            )

        dir_x, dir_y, strength = (
            self._update_velocity(
                processor
            )
        )

        # --------------------------------------------------------------
        # UNIFORM
        # --------------------------------------------------------------

        self.upload_uniforms_if_changed(processor, 
            self.buf,
            np.array(
                [
                    dir_x,
                    dir_y,
                    strength,
                    0.0,
                ],
                dtype=np.float32,
            ),
        )

        # --------------------------------------------------------------
        # INPUT TEXTURE
        # --------------------------------------------------------------

        tex_bg = (
            processor.get_single_tex_bind_group(
                input_view
            )
        )

        # --------------------------------------------------------------
        # FULLSCREEN PASS
        # --------------------------------------------------------------

        p = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p.set_scissor_rect(*scissor)
        p.set_pipeline(self.pipeline)
        p.set_bind_group(0, tex_bg)
        if hasattr(self, "bg"):
            p.set_bind_group(1, self.bg)
        elif hasattr(self, "bg_uniform"):
            p.set_bind_group(1, self.bg_uniform)
        p.draw(3)
        p.end()

    # ==================================================================
    # COPY
    # ==================================================================

    def copy(self) -> MotionBlur:
        new_obj = MotionBlur(
            direction=self.manual_direction,
            strength=self.strength,
            auto_direction=self.auto_direction,
            max_blur=self.max_blur,
            mobject=self.mobject,
        )

        # Never copy the temporal history.
        #
        # The new effect starts with a fresh reference frame.
        new_obj._prev_projected_pos = None
        new_obj._last_motion_time = None

        new_obj._cached_dir = (
            1.0,
            0.0,
        )

        new_obj._cached_strength = 0.0

        return new_obj

    # ==================================================================
    # DEEPCOPY
    # ==================================================================

    def __deepcopy__(
        self,
        memo: dict,
    ) -> MotionBlur:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAD7ElEQVR42u3aWUwTQRgA4JntttvCLm3dggVLsRyFAiZqPR48YoxGjUYx0QeNTQjGaHyREA9CPFA08Yg++GA0HiGU6AOJoPFKPOKDDxpREyMWxFIVog20ID2QdkvXB2OCYssedVvN/E/bzuz036+dnZ2ZQqvVClDEDgwRICAEhIAQEAJCQAgIAaFAQAgIASGgVAucV21CqTQWW4xFZg2tY1l2yOPt6+780OVgwuFUvshZpIqA8Kl/5C8CmWfOrrBVftEXOP0hNzPWG2UBAHIMZq3AF1AE3dvZ1tTo7HgdvxGLZSQhF+xwpHGvLIPgfEE2AGDRa1eYZRMPpKF12+sOvlAbW4Nh4AmOLwpH2f5Rpn+UAUpDYU1Dhcd54Vh9wOeL05rd7hCpY7NZeNVfoSF/HKyZQl33+hJ8DzLPtG4+19yK6z8GJ+lEPYHQLZWh6nKLyVKeOp1LLcMOGbN+HO8z6HRyWSKBimfNmbf7yH23j+PvMsqCu5+Hlxw4abKUpQjQRp16/MvbpXkJA9LQuqW1R595g3xbfDIQWHvkTDpFJV0nX6nYptf+/q2riMQA7dhf/9DtE5bZvS/D2+oOJR3oWrFh4ptN5mlQPFDx7DnPKQMrNLMoCzqzipLb0eZTqlhFi9XpYoHW2yo/BUU92jgDoXW2ymTpKDB4Nj87VunJ6VPTZJhwIKUqrTfTJD5Ln6kMl8uTArRaS8avsE5LCQeaXlrmDITEZ9ntD+UWmqXXoXFZrSEzfp3qaXS2AhcIZDSX+Jgx8YkOhSOGZADdKeM0lrdZjAKBtFPoSJQVn2gkCrQ6ncQ6ZpWCe+UZ6UohQBBC8G8GBMBuNnCvf6kwBxMANOj14FgCjHAMDHk8UgItykjje8oyDckb6NO7zgz+c5Y/dFUF3vf+nWQ6Kgw7ZdLzPashL4uKO+T/oezD244CkhCfcRFF9EoIVEELnNxs+HW+NjnQ6LeR3AGX+IwzXB0RhpFGR6/Aq3NoYefu0GuNhJzfk3SrvdGYrhCTcQFJ3LA3SvbzucFtzI4VLSW5/IC6XrbP9fcJvlFjEJT0d7scHdLolHMYrScNK6nit6J4/mj9pnPNDwRN6Fdmqy9WHQZS7TqQGLarxy2yHTmEOISRCWuyMYG+ej2Pju/fc+LMKQe/z16YSd48WBP0+6UBigIgbDU+ASuKXa/aT++rWa7PgJx71qoc9eOGvZJ1ruTvi3W9ar+6c8v6iDtvsnt2Pkms+dZ3ZetGl+MN+I8CcvyX6/htn2FmjPm57aNR4EWpve0jERCYsHEIABgc8PwTG4fSAQG0N48CASEgBISAEBACQkAICAUCQkAICAElPb4DbhYpNRGH2bIAAAAASUVORK5CYII=" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )

# =====================================================================
# Preset: Dynamic Zoom Blur
# =====================================================================

ZOOM_BLUR_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct ZoomBlurParams {
    center: vec2f,
    strength: f32,
    decay: f32,
    t_start: f32,
    t_end: f32,
    _pad0: f32,
    _pad1: f32,
};
@group(1) @binding(0) var<uniform> params: ZoomBlurParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

const SAMPLES: i32 = 32;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    if (abs(params.strength) <= 1e-5) {
        let col = textureSample(in_tex, in_smp, in.uv);
        if (col.a <= 1e-4) {
            discard;
        }
        return col;
    }

    let ray = in.uv - params.center;
    var accum = vec4f(0.0);
    var total_weight = 0.0;

    for (var i = 0; i < SAMPLES; i = i + 1) {
        let progress = f32(i) / f32(SAMPLES - 1);
        let t = mix(params.t_start, params.t_end, progress);
        let scale = 1.0 + t * params.strength;
        let sample_uv = params.center + ray * scale;

        let in_bounds = step(0.0, sample_uv.x) * step(sample_uv.x, 1.0) *
                        step(0.0, sample_uv.y) * step(sample_uv.y, 1.0);

        let weight = exp(-4.0 * t * t) * pow(clamp(params.decay, 0.01, 1.0), abs(t) * f32(SAMPLES)) * in_bounds;
        let sample_col = textureSample(in_tex, in_smp, sample_uv);

        accum += sample_col * weight;
        total_weight += weight;
    }

    let col = accum / max(total_weight, 1e-4);
    if (col.a <= 1e-4) {
        discard;
    }
    return col;
}
"""


class ZoomBlur(PostProcessEffect):


    editor_category = 'Blur'
    name = "ZoomBlur"
    is_group_effect = False
    needs_bg = False
    order = PostProcessEffect.STAGE_DISTORTION

    def is_active(self, processor: Any) -> bool:
        return self.intensity > 1e-4

    def __init__(
        self,
        strength: Annotated[float, Range(0.0, 3.0, 0.05)] = 1.0,
        center: Sequence[float] | None = None,
        uv_center: Sequence[float] | None = None,
        decay: Annotated[float, Range(0.8, 1.0, 0.005)] = 0.98,
        mode: Literal["auto", "outward", "inward", "both"] = "auto",
        auto_scale: bool = True,
        max_blur: Annotated[float, Range(0.05, 1.0, 0.02)] = 0.45,
        mobject: Mobject | None = None,
    ):
        super().__init__(name="ZoomBlur", allow_multiple=False)
        self.strength = float(strength)
        self.center = center
        self.uv_center = uv_center
        self.decay = float(decay)
        self.mode = mode.lower()
        self.auto_scale = bool(auto_scale)
        self.max_blur = float(max_blur)
        self.mobject = mobject

        self._prev_scale: float | None = None
        self._last_time: float | None = None
        self._cached_strength: float = 0.0
        self._cached_t_range: tuple[float, float] = (-0.5, 0.5)
        self._initialized = False

    def attach(self, mobject: Mobject) -> None:
        super().attach(mobject)
        self._prev_scale = None
        self._last_time = None

    def _get_frame_dimensions(self, processor: Any) -> tuple[float, float]:
        fw, fh = 14.222222222222221, 8.0
        cam = getattr(processor, "camera", None)
        if cam is not None:
            frame = getattr(cam, "frame", None)
            if frame is not None:
                if hasattr(frame, "get_width"):
                    fw = float(frame.get_width())
                if hasattr(frame, "get_height"):
                    fh = float(frame.get_height())
            elif hasattr(cam, "get_frame_width") and hasattr(cam, "get_frame_height"):
                fw = float(cam.get_frame_width())
                fh = float(cam.get_frame_height())
        return max(fw, 1e-4), max(fh, 1e-4)

    def _get_mobject_scale_uv(self, processor: Any) -> float | None:
        if self.mobject is None:
            return None
        if self.mobject.__class__.__name__ == "CameraFrame":
            try:
                return 1.0 / max(float(self.mobject.get_scale()), 1e-5)
            except Exception:
                return None
        try:
            w = float(self.mobject.get_width())
            h = float(self.mobject.get_height())
            fw, fh = self._get_frame_dimensions(processor)
            w_uv = w / fw
            h_uv = h / fh
            diag = float(np.hypot(w_uv, h_uv))
            return max(diag, 1e-5)
        except Exception:
            return None

    def _point_to_uv(self, processor: Any, point: Sequence[float]) -> tuple[float, float]:
        pt = np.array(point[:3], dtype=np.float64)
        cam = getattr(processor, "camera", None)
        if cam is not None:
            frame = getattr(cam, "frame", None)
            if frame is not None and hasattr(frame, "get_center"):
                pt = pt - np.array(frame.get_center(), dtype=np.float64)
        fw, fh = self._get_frame_dimensions(processor)
        u = 0.5 + float(pt[0]) / fw
        v = 0.5 - float(pt[1]) / fh
        return u, v

    def _get_focal_uv(self, processor: Any) -> tuple[float, float]:
        if self.uv_center is not None:
            return float(self.uv_center[0]), float(self.uv_center[1])

        if self.center is not None:
            return self._point_to_uv(processor, self.center)

        if self.mobject is not None:
            try:
                center_world = self.mobject.get_center()
                return self._point_to_uv(processor, center_world)
            except Exception:
                pass

        return 0.5, 0.5

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 32}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            ZOOM_BLUR_WGSL, [processor.single_tex_layout, self.uniform_layout], blend=PREMULTIPLIED_ADDITIVE_BLEND
        )
        self._initialized = True

    def _update_scale_strength(self, processor: Any) -> tuple[float, tuple[float, float]]:
        active_strength = self.strength
        t_start, t_end = -0.5, 0.5

        if self.auto_scale and self.mobject is not None:
            curr_scale = self._get_mobject_scale_uv(processor)
            curr_time = getattr(processor, "time", None)

            if curr_time is not None and self._last_time == curr_time:
                return self._cached_strength, self._cached_t_range

            if self._prev_scale is not None and curr_scale is not None:
                delta_s = curr_scale - self._prev_scale
                rel_rate = abs(delta_s) / max(self._prev_scale, 1e-4)

                if rel_rate > 1e-5:
                    active_strength = min(rel_rate * self.strength * 10.0, self.max_blur)
                    if self.mode == "auto":
                        t_start, t_end = (0.0, 1.0) if delta_s >= 0 else (-1.0, 0.0)
                    elif self.mode == "outward":
                        t_start, t_end = 0.0, 1.0
                    elif self.mode == "inward":
                        t_start, t_end = -1.0, 0.0
                    else:
                        t_start, t_end = -0.5, 0.5
                else:
                    active_strength = 0.0
            else:
                active_strength = 0.0

            if curr_scale is not None:
                self._prev_scale = curr_scale
            self._last_time = curr_time
            self._cached_strength = active_strength
            self._cached_t_range = (t_start, t_end)
        else:
            if self.mode == "outward":
                t_start, t_end = 0.0, 1.0
            elif self.mode == "inward":
                t_start, t_end = -1.0, 0.0
            else:
                t_start, t_end = -0.5, 0.5

        return active_strength, (t_start, t_end)

    def is_active(self, processor: Any) -> bool:
        strength, _ = self._update_scale_strength(processor)
        return strength > 1e-4

    def apply(self, processor: Any, encoder: Any, input_view: Any, target_view: Any, load_op: Any = wgpu.LoadOp.load, scissor: Any = None, **kwargs) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        cx, cy = self._get_focal_uv(processor)
        active_strength, (t_start, t_end) = self._update_scale_strength(processor)

        data = np.array([
            cx, cy,
            active_strength,
            self.decay,
            t_start, t_end,
            0.0, 0.0,
        ], dtype=np.float32)
        self.upload_uniforms_if_changed(processor, self.buf, data)

        tex_bg = processor.get_single_tex_bind_group(input_view)

        p = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p.set_scissor_rect(*scissor)
        p.set_pipeline(self.pipeline)
        p.set_bind_group(0, tex_bg)
        if hasattr(self, "bg"):
            p.set_bind_group(1, self.bg)
        elif hasattr(self, "bg_uniform"):
            p.set_bind_group(1, self.bg_uniform)
        p.draw(3)
        p.end()

    def copy(self) -> ZoomBlur:
        new_obj = ZoomBlur(
            strength=self.strength,
            center=self.center,
            uv_center=self.uv_center,
            decay=self.decay,
            mode=self.mode,
            auto_scale=self.auto_scale,
            max_blur=self.max_blur,
            mobject=self.mobject,
        )
        return new_obj

    def __deepcopy__(self, memo: dict) -> ZoomBlur:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAD7ElEQVR42u3aWUwTQRgA4JntttvCLm3dggVLsRyFAiZqPR48YoxGjUYx0QeNTQjGaHyREA9CPFA08Yg++GA0HiGU6AOJoPFKPOKDDxpREyMWxFIVog20ID2QdkvXB2OCYssedVvN/E/bzuz036+dnZ2ZQqvVClDEDgwRICAEhIAQEAJCQAgIAaFAQAgIASGgVAucV21CqTQWW4xFZg2tY1l2yOPt6+780OVgwuFUvshZpIqA8Kl/5C8CmWfOrrBVftEXOP0hNzPWG2UBAHIMZq3AF1AE3dvZ1tTo7HgdvxGLZSQhF+xwpHGvLIPgfEE2AGDRa1eYZRMPpKF12+sOvlAbW4Nh4AmOLwpH2f5Rpn+UAUpDYU1Dhcd54Vh9wOeL05rd7hCpY7NZeNVfoSF/HKyZQl33+hJ8DzLPtG4+19yK6z8GJ+lEPYHQLZWh6nKLyVKeOp1LLcMOGbN+HO8z6HRyWSKBimfNmbf7yH23j+PvMsqCu5+Hlxw4abKUpQjQRp16/MvbpXkJA9LQuqW1R595g3xbfDIQWHvkTDpFJV0nX6nYptf+/q2riMQA7dhf/9DtE5bZvS/D2+oOJR3oWrFh4ptN5mlQPFDx7DnPKQMrNLMoCzqzipLb0eZTqlhFi9XpYoHW2yo/BUU92jgDoXW2ymTpKDB4Nj87VunJ6VPTZJhwIKUqrTfTJD5Ln6kMl8uTArRaS8avsE5LCQeaXlrmDITEZ9ntD+UWmqXXoXFZrSEzfp3qaXS2AhcIZDSX+Jgx8YkOhSOGZADdKeM0lrdZjAKBtFPoSJQVn2gkCrQ6ncQ6ZpWCe+UZ6UohQBBC8G8GBMBuNnCvf6kwBxMANOj14FgCjHAMDHk8UgItykjje8oyDckb6NO7zgz+c5Y/dFUF3vf+nWQ6Kgw7ZdLzPashL4uKO+T/oezD244CkhCfcRFF9EoIVEELnNxs+HW+NjnQ6LeR3AGX+IwzXB0RhpFGR6/Aq3NoYefu0GuNhJzfk3SrvdGYrhCTcQFJ3LA3SvbzucFtzI4VLSW5/IC6XrbP9fcJvlFjEJT0d7scHdLolHMYrScNK6nit6J4/mj9pnPNDwRN6Fdmqy9WHQZS7TqQGLarxy2yHTmEOISRCWuyMYG+ej2Pju/fc+LMKQe/z16YSd48WBP0+6UBigIgbDU+ASuKXa/aT++rWa7PgJx71qoc9eOGvZJ1ruTvi3W9ar+6c8v6iDtvsnt2Pkms+dZ3ZetGl+MN+I8CcvyX6/htn2FmjPm57aNR4EWpve0jERCYsHEIABgc8PwTG4fSAQG0N48CASEgBISAEBACQkAICAUCQkAICAElPb4DbhYpNRGH2bIAAAAASUVORK5CYII=" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


# =====================================================================
# Preset: Chromatic Aberration
# =====================================================================

CA_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct Params {
    offset: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};
@group(1) @binding(0) var<uniform> params: Params;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let shift = (in.uv - vec2f(0.5)) * params.offset;
    let base = textureSample(in_tex, in_smp, in.uv);
    let sample_r = textureSample(in_tex, in_smp, in.uv + shift);
    let sample_b = textureSample(in_tex, in_smp, in.uv - shift);

    let lum_r = dot(sample_r.rgb, vec3f(0.299, 0.587, 0.114));
    let lum_b = dot(sample_b.rgb, vec3f(0.299, 0.587, 0.114));

    let red_fringe = vec3f(1.0, 0.1, 0.2) * max(lum_r, sample_r.r) * sample_r.a * 0.7;
    let blue_fringe = vec3f(0.0, 0.6, 1.0) * max(lum_b, max(sample_b.g, sample_b.b)) * sample_b.a * 0.7;

    let final_rgb = max(base.rgb, max(red_fringe, blue_fringe));
    let final_a = max(base.a, max(sample_r.a * 0.7, sample_b.a * 0.7));

    if (final_a <= 1e-4) {
        discard;
    }
    return vec4f(final_rgb, final_a);
}
"""


class ChromaticAberration(PostProcessEffect):


    editor_category = 'Distortion'
    name = "ChromaticAberration"
    is_group_effect = False
    needs_bg = False
    order = PostProcessEffect.STAGE_DISTORTION

    def is_active(self, processor: Any) -> bool:
        return abs(self.offset) > 1e-4

    def __init__(self, offset: Annotated[float, Range(-0.1, 0.1, 0.002)] = 0.02):
        super().__init__(name="ChromaticAberration", allow_multiple=False)
        self.offset = float(offset)
        self._initialized = False

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 16}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            CA_WGSL, [processor.single_tex_layout, self.uniform_layout], blend=PREMULTIPLIED_ADDITIVE_BLEND
        )
        self._initialized = True

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
        **kwargs,
    ) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        self.upload_uniforms_if_changed(processor, self.buf, np.array([self.offset, 0.0, 0.0, 0.0], dtype=np.float32))
        tex_bg = processor.get_single_tex_bind_group(input_view)

        p = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p.set_scissor_rect(*scissor)
        p.set_pipeline(self.pipeline)
        p.set_bind_group(0, tex_bg)
        p.set_bind_group(1, self.bg)
        p.draw(3)
        p.end()

    def copy(self) -> ChromaticAberration:
        new_obj = ChromaticAberration(offset=self.offset)
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> ChromaticAberration:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAFV0lEQVR42u2aX2xTVRzHf+fc23v7v123dWUrHV03urUICQuaoC8mBBONMUKMIYFgVIgkKgk8SCBmEqbxRYxiMkKixvgAalAJbwaCL2qiwQTHxsayITCgY2VAt669f845PhQW2drSu1vupjm/x/bc9nc/93vO95zf76LOzk7gUTowR8ABcUAcEAfEAXFAHBAHxIMD4oA4IMtDNDSaUkoZMAAABMAwAowQQmiR3yRjjDEGABjjRwKIUkoY0gGLgru1I9qaXOGvrWOM3U7fGh0auNj7FyFUwPBQUpTS6sjeyH1SXe/0e2yM/Xxn2omrrSDGmE5ZXnDGW1du3rH5Rig2PKmkNHKTMgGAYBR8RnzSI9deHfjhqy+Hes8JAi5DJ5kUdN1lVvNitq+PVM4olNcOx5YA+NrPXyXqmCAIVQNEKVWZYAut7t6z9awv8lNW9aezLgAHFGYZAGUor13La3/bw227u19MDx/q2qvkcqWkpOuuo0d3mwS0adNHAJlK5aNqq0L+exfaA9/m026hSos0Y2wa2SMrXn7rs/dPiSEtq9YCYAAyQ6cwDIAAYAB9SjnrCL/x9YnI8g5KyCJZepo0vTvWBOADgK5Wl8vVpOqkOoCmQW5JbFy/b8u5VCYAIDzIpUg2AJhB//W76/YfbG5PLAZGSNWea2n89ye/dwQnpGBhwTYFSCUUx5/f+N7W0VtZB0Dl90oBroxPbfjgU4csG8qj+vKhNCqibaGagnxmYqXNpRgRES6qzNsNq/fvePp0KiMCGDUeBtB34+6OAx8iVVtAQIGscmx1fBYdADjZXnvH3lj5wysCKEeFx+oTf3jCUeN07q/dMBBsa0okWZV83XACuh4JOEt9+6zkyWl0/oAmG1a9un3taNaUANQp5aXXtiNNXxBAwbx2JBGdK59C9Cz36q5whZsyPNfahUDsan203XSWmWhSXIg9NlO1teHa8mNesfunCZ4PIIUJSVEenlIU04len1QaOqyeZYyxJVTf1xwqJZ9CvNNi93ua9QqsdjYgVfLE41JGI+YXWE3VWxIrmLV+X5PNn3giWZ5OIX6JB246IoYBEdEZbHDrtAoWzSjU1NWBhV5PCfG7pcrHPy7aH7pvLDIPF//pvKR8cuo3q9oAvBWOP97mmXAuMwZI0KfHUpMirgIkhOF2Og1W0aaa3lHngXulmEpz3CA5y1v+bECSOjk4qHptgs10xjZJHOk/jwyenue9Nteq2ifxCIDb0IUfx+zUvayM5c8GJCPSpysxtyybTrrRI49d6EPYkqKlpq2PBAtzwGhxaZvDly1t+XhuLYpMDC8dvzRgOmfvpT6dWXTsagS6K1wPMJ9i085m3OCNlrL8IuQ8Y+e+OPJr2CWZmWWSW/7u8yPMJloAyJ1Tf1yTAJCNVpBnIJxZ7i5l+UUAOTDpHe9fMzl6ab41fYyg/ebQtX4r5hclpMlfOHbZTfyM+JTsU4odjMSiNl8z9mdXz5ldB7YNpDI2AEMHKgSQXOLr2bSHSTYLHAwjFLDbd46kAFKmjm8AQ8Xsr7gmJQFnB08eP+DqPvj68QspoeKSEAZYWu/+fu/bOUXBlvgXYPxbJluV2hMWsYGKohOUkd5j7+7siYW8EwDkYbsLBEARJBp9p7p2XR7ot4jOfcnjakTRHTIu869Olr98/tihN/et01M2l3QLgAIID5JCAAIABRDdcmdu9PCWF65cvGAlnUdOv/xbrkXbPnc1gu+3fbyS2La42z6PFtCcxqFjpnEIABPj6cXfOLQC0H+99Wxdbx4/8Oz+z1z42x0cEAfEAXFAHBAHxAFxQBwBB8QBcUALGP8ACM4xkML9KOIAAAAASUVORK5CYII=" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


VFX = PostProcessEffect
GlowEffect = Glow
RadialBlur = ZoomBlur
RadialBlurEffect = ZoomBlur


# =====================================================================
# Preset: Liquid Glass (port of OverShifted/LiquidGlass, MIT)
# =====================================================================
#
# The blur is fullscreen, just like the blur stage of the original OpenGL
# implementation. The actual glass surface is a scene-space quad, so its
# vertices pass through Manim's real project_point() path.

LG_BLUR_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct BlurParams {
    offset: vec2f,
    _pad: vec2f,
};
@group(1) @binding(0) var<uniform> params: BlurParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let st = params.offset;
    var c = textureSampleLevel(in_tex, in_smp, in.uv, 0.0) * 0.1964825501511404;
    c += (textureSampleLevel(in_tex, in_smp, in.uv + st * 1.411764705882353, 0.0)
        + textureSampleLevel(in_tex, in_smp, in.uv - st * 1.411764705882353, 0.0)) * 0.2969069646728344;
    c += (textureSampleLevel(in_tex, in_smp, in.uv + st * 3.2941176470588234, 0.0)
        + textureSampleLevel(in_tex, in_smp, in.uv - st * 3.2941176470588234, 0.0)) * 0.09447039785044732;
    c += (textureSampleLevel(in_tex, in_smp, in.uv + st * 5.176470588235294, 0.0)
        + textureSampleLevel(in_tex, in_smp, in.uv - st * 5.176470588235294, 0.0)) * 0.010381362401148057;
    return vec4f(c.rgb, 1.0);
}
"""

# project_point.wgsl is inserted instead of reimplementing projection math.
# It is the exact shader file supplied for this renderer and imports
# frame_units.wgsl itself. The custom mob struct below deliberately exposes the
# members that project_point() reads.
def _rgb(color: Any) -> tuple[float, float, float]:
    from manimlib.utils.color import color_to_rgb
    return tuple(float(c) for c in color_to_rgb(color))


LIQUID_GLASS_PROJECTED_WGSL = """
#INSERT frame_uniforms.wgsl

struct GlassMobjectUniforms {
    // First four vec4s are the world-space quad corners.
    corners: array<vec4f, 4>,
    is_fixed_in_frame: f32,
    clip_plane0: vec4f,
    clip_plane1: vec4f,
    clip_plane2: vec4f,
    clip_plane3: vec4f,
};
@group(1) @binding(0) var<uniform> mob: GlassMobjectUniforms;

#INSERT project_point.wgsl

struct GlassParams {
    power: f32,
    f_power: f32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    noise: f32,
    glow_weight: f32,
    glow_bias: f32,
    glow_edge0: f32,
    glow_edge1: f32,
    opacity: f32,
    layer_mix: f32,
    clip_layer: f32,
    resolution: vec2f,
    // A shadow along the inside of the rim: how opaque it is, and how far in it reaches, in
    // the glass's own units, 1 being from the middle to the rim
    inner_shadow_opacity: f32,
    inner_shadow_width: f32,
    // A soft brightening of the middle, and how far out it reaches, in the same units
    highlight: f32,
    highlight_size: f32,
    inner_shadow_color: vec4f,
    // How much larger what is behind the glass shows through it, about its middle
    zoom: f32,
};
@group(2) @binding(0) var<uniform> params: GlassParams;

@group(3) @binding(0) var mob_tex: texture_2d<f32>;
@group(3) @binding(1) var mob_smp: sampler;

@group(4) @binding(0) var blur_tex: texture_2d<f32>;
@group(4) @binding(1) var blur_smp: sampler;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) local_uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    // Two triangles over the four scene-space corners.
    var corner_index = array<u32, 6>(
        0u, 1u, 2u,
        0u, 2u, 3u,
    );
    var local_uv = array<vec2f, 6>(
        vec2f(0.0, 0.0),
        vec2f(1.0, 0.0),
        vec2f(1.0, 1.0),
        vec2f(0.0, 0.0),
        vec2f(1.0, 1.0),
        vec2f(0.0, 1.0),
    );

    let projection = project_point(mob.corners[corner_index[index]].xyz);
    var out: VertexOutput;
    out.position = projection.position;
    out.local_uv = local_uv[index];
    return out;
}

fn sd_superellipse(p: vec2f, n: f32, r: f32) -> f32 {
    let ap = max(abs(p), vec2f(1e-6));
    let num = pow(ap.x, n) + pow(ap.y, n) - pow(r, n);
    let den = n * sqrt(pow(ap.x, 2.0 * n - 2.0) + pow(ap.y, 2.0 * n - 2.0)) + 0.00001;
    return num / den;
}

fn f_curve(x: f32) -> f32 {
    return 1.0 - params.b * pow(params.c * 2.718281828459045, -params.d * x - params.a);
}

fn rand(co: vec2f) -> f32 {
    return fract(sin(dot(co, vec2f(12.9898, 78.233))) * 43758.5453);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let screen_uv = clamp(
        in.position.xy / max(params.resolution, vec2f(1.0)),
        vec2f(0.0),
        vec2f(1.0),
    );

    // Original OverShifted coordinate system. Only the surface projection is
    // different: the glass quad itself is projected through Manim's 3D camera.
    let p = in.local_uv * 2.0 - vec2f(1.0);
    let d = sd_superellipse(p, params.power, 1.0);
    if (d > 0.0) {
        discard;
    }

    let dist = -d;
    let f = pow(f_curve(dist), params.f_power);
    let sample_p = p * f / max(params.zoom, 1e-3);
    let local_delta = (sample_p - p) * 0.5;

    // Map the original local displacement through the projected surface.
    let du_dx = dpdx(in.local_uv.x);
    let du_dy = dpdy(in.local_uv.x);
    let dv_dx = dpdx(in.local_uv.y);
    let dv_dy = dpdy(in.local_uv.y);
    let det = du_dx * dv_dy - du_dy * dv_dx;

    var sample_uv = screen_uv;
    if (abs(det) > 1e-8) {
        let delta_px = vec2f(
            (dv_dy * local_delta.x - du_dy * local_delta.y) / det,
            (-dv_dx * local_delta.x + du_dx * local_delta.y) / det,
        );
        sample_uv = clamp(
            screen_uv + delta_px / max(params.resolution, vec2f(1.0)),
            vec2f(0.0),
            vec2f(1.0),
        );
    }

    let bg = textureSampleLevel(blur_tex, blur_smp, sample_uv, 0.0).rgb;
    let n = rand(in.position.xy * 1e-3) - 0.5;

    let den = params.glow_edge1 - params.glow_edge0;
    let edge_den = select(den, 1e-5, abs(den) < 1e-5);
    let t = clamp((dist - params.glow_edge0) / edge_den, 0.0, 1.0);
    let edge = t * t * (3.0 - 2.0 * t);
    let glow = sin(atan2(p.y, p.x) - 0.5);
    let mul = glow * params.glow_weight * edge + 1.0 + params.glow_bias;

    var glass = (bg + vec3f(n * params.noise)) * mul;

    // Shade along the inside of the rim, where the glass curves away; dist is the distance
    // to the rim near it, which is all this asks of it
    let rim = 1.0 - smoothstep(0.0, max(params.inner_shadow_width, 1e-4), dist);
    glass = mix(glass, params.inner_shadow_color.rgb, params.inner_shadow_opacity * rim * rim);

    // And a little light pooled in the middle, falling off smoothly to nothing
    let r = length(p) / max(params.highlight_size, 1e-4);
    let pool = 1.0 - smoothstep(0.0, 1.0, r);
    glass += vec3f(params.highlight * pool * pool);

    // Manim integration only; disabled by default, so there is no additional
    // Fresnel/specular/dome material beyond the original OverShifted shader.
    let layer = textureSampleLevel(mob_tex, mob_smp, screen_uv, 0.0);
    let ga = params.opacity;
    let lay = layer * params.layer_mix;
    let out_rgb = glass * ga * (1.0 - lay.a) + lay.rgb;
    let out_a = ga * (1.0 - lay.a) + lay.a;
    return vec4f(out_rgb, out_a);
}"""


class VFXAnimation(Animation):
    def __init__(
        self,
        mobject_or_effect: Mobject | PostProcessEffect | Any,
        effect_or_func: PostProcessEffect | Callable[[float], dict],
        update_params_func: Callable[[float], dict] | None = None,
        **kwargs,
    ):
        if isinstance(mobject_or_effect, PostProcessEffect) and callable(effect_or_func):
            effect = mobject_or_effect
            func = effect_or_func
            target_eff = getattr(effect, "_target_effect", None)
            mob = (
                getattr(effect, "mobject", None)
                or (getattr(target_eff, "mobject", None) if target_eff is not None else None)
                or Mobject()
            )
        else:
            mob = mobject_or_effect
            if not isinstance(mob, Mobject) and hasattr(mob, "frame") and isinstance(mob.frame, Mobject):
                mob = mob.frame
            effect = effect_or_func
            func = update_params_func
        super().__init__(mob, **kwargs)
        self.effect = effect
        self.update_params_func = func

    def interpolate_mobject(self, alpha: float):
        alpha = self.rate_func(self.time_spanned_alpha(alpha))
        params = self.update_params_func(alpha)

        # The effect the user passed may be the original object
        # or a renderable copy itself.
        source = getattr(self.effect, "_target_effect", None)

        targets = [self.effect]

        if source is not None and source is not self.effect:
            targets.append(source)

        for attached in getattr(self.effect, "_attached_effects", []):
            if attached not in targets:
                targets.append(attached)

        if source is not None:
            for attached in getattr(source, "_attached_effects", []):
                if attached not in targets:
                    targets.append(attached)

        for target in targets:
            for key, value in params.items():
                setattr(target, key, value)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M10 3Q12 8 17 10Q12 12 10 17Q8 12 3 10Q8 8 10 3Z" fill="#EC4899"/>'
        '<path d="M18.5 2.2Q19.3 4.2 21.3 5Q19.3 5.8 18.5 7.8Q17.7 5.8 15.7 5Q17.7 4.2 18.5 2.2Z" fill="#EC4899"/>'
        '<path d="M3 20.5H21" stroke="#475569" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M3 20.5H13" stroke="#EC4899" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class LiquidGlass(PostProcessEffect):


    editor_category = 'Refraction'


    frame_safe = False
    name = "LiquidGlass"
    is_group_effect = False
    needs_bg = True                       # Needs the background snapshot (bg_view)
    order = PostProcessEffect.STAGE_REFRACTION

    def is_active(self, processor: Any) -> bool:
        return self.opacity > 1e-4

    def _sharp(self) -> bool:
        return self.blur_iterations == 0 or self.blur_radius < 0.5

    def wants_zoomed_background(self, processor: Any) -> bool:
        """
        Whether what is behind it is to be drawn again magnified for it to read, rather than
        stretching the frame's pixels: when it magnifies and there is no blur to hide them
        """
        return (
            self.mobject is not None and self.zoom > 1.0001 and self._sharp()
            and self.is_active(processor)
        )

    def __init__(
        self,
        power: Annotated[float, Range(1.1, 10.0, 0.1)] = 3.0,
        refraction_power: Annotated[float, Range(0.0, 4.0, 0.05)] = 1.0,
        a: float = 0.7,
        b: float = 2.3,
        c: float = 5.2,
        d: float = 6.9,
        blur_radius: Annotated[float, Range(0.0, 30.0, 0.5)] = 2.0,
        blur_iterations: Annotated[int, Range(0, 6, 1)] = 1,
        blur_downscale: float = 0.5,
        noise: Annotated[float, Range(0.0, 0.5, 0.01)] = 0.06,
        glow_weight: float = 0.25,
        glow_bias: float = 0.0,
        glow_edge0: float = 0.5,
        glow_edge1: float = -0.5,
        opacity: Annotated[float, Range(0.0, 1.0, 0.05)] = 1.0,
        show_mobject: bool = False,
        clip_to_layer: bool = False,
        inner_shadow_opacity: Opacity = 0.15,
        inner_shadow_width: float = 0.2,
        inner_shadow_color: Any = "#000000",
        highlight: Annotated[float, Range(0.0, 1.0, 0.02)] = 0.08,
        highlight_size: float = 0.75,
        zoom: Annotated[float, Range(0.5, 2.5, 0.05)] = 1.1,
    ):
        """
        inner_shadow_opacity: how opaque the shadow along the inside of the rim is, at the rim
            itself, 0 for none, 1 for all of inner_shadow_color
        inner_shadow_width: how far in from the rim it reaches, 1 being the middle
        inner_shadow_color: its color
        zoom: how much larger what is behind it shows through it, about its middle, 1 for
            only the bending at the rim; read at full resolution where there is no blur, so
            that it stays sharp
        highlight: how much light is added in the middle, 0 for none
        highlight_size: how far out from the middle it reaches, 1 being the rim
        """
        super().__init__(name="LiquidGlass", allow_multiple=False)
        self.power = max(float(power), 1.001)
        self.refraction_power = float(refraction_power)
        self.a = float(a)
        self.b = float(b)
        self.c = max(float(c), 0.1)
        self.d = float(d)
        self.blur_radius = float(blur_radius)
        self.blur_iterations = max(int(blur_iterations), 0)
        self.blur_downscale = min(max(float(blur_downscale), 0.1), 1.0)
        self.noise = float(noise)
        self.glow_weight = float(glow_weight)
        self.glow_bias = float(glow_bias)
        self.glow_edge0 = float(glow_edge0)
        self.glow_edge1 = float(glow_edge1)
        self.opacity = float(opacity)
        self.show_mobject = bool(show_mobject)
        self.clip_to_layer = bool(clip_to_layer)
        self.inner_shadow_opacity = float(inner_shadow_opacity)
        self.inner_shadow_width = float(inner_shadow_width)
        self.inner_shadow_color = inner_shadow_color
        self.zoom = float(zoom)
        # What is behind it drawn magnified this frame, set by the renderer just before it
        # is applied, see wants_zoomed_background
        self._zoomed_view = None
        self.highlight = float(highlight)
        self.highlight_size = float(highlight_size)

        self._initialized = False
        self._blur_size: tuple[int, int] = (0, 0)
        self._blur_tex_a: Any | None = None
        self._blur_view_a: Any | None = None
        self._blur_tex_b: Any | None = None
        self._blur_view_b: Any | None = None
        self._last_u: np.ndarray | None = None
        self._last_normal: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def _get_world_points(self) -> np.ndarray | None:
        mob = self.mobject
        if mob is None:
            return None
        try:
            if hasattr(mob, "refresh_bounding_box"):
                mob.refresh_bounding_box(recurse_down=True)

            if hasattr(mob, "get_all_points"):
                pts = np.asarray(mob.get_all_points(), dtype=np.float64)
            else:
                pts_list = [
                    np.asarray(sm.get_points(), dtype=np.float64)
                    for sm in mob.get_family()
                    if len(sm.get_points()) > 0
                ]
                if not pts_list:
                    return None
                pts = np.vstack(pts_list)

            if pts.ndim != 2 or pts.shape[1] < 3:
                return None
            pts = pts[:, :3]
            pts = pts[np.isfinite(pts).all(axis=1)]
            return pts if len(pts) >= 2 else None
        except Exception:
            return None

    @staticmethod
    def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        if n <= 1e-9:
            return fallback.astype(np.float64)
        return np.asarray(v / n, dtype=np.float64)

    def _get_quad_world(self) -> np.ndarray:
        """Build an oriented scene-space rectangle around the mobject."""
        if self.mobject is not None and self.mobject.__class__.__name__ == "CameraFrame":
            try:
                center = np.asarray(self.mobject.get_center(), dtype=np.float64)
                hw = max(float(self.mobject.get_width()) * 0.5, 1e-4)
                hh = max(float(self.mobject.get_height()) * 0.5, 1e-4)
                R = np.asarray(self.mobject.get_inverse_camera_rotation_matrix(), dtype=np.float64)
                u = R[0]
                v = R[1]
                return np.array([
                    center - u * hw - v * hh,
                    center + u * hw - v * hh,
                    center + u * hw + v * hh,
                    center - u * hw + v * hh,
                ], dtype=np.float64)
            except Exception:
                pass
        pts = self._get_world_points()
        if pts is None:
            mob = self.mobject
            if mob is None:
                center = np.zeros(3, dtype=np.float64)
                hw, hh = 1.0, 1.0
            else:
                try:
                    center = np.asarray(mob.get_center(), dtype=np.float64)
                    hw = max(float(mob.get_width()) * 0.5, 1e-4)
                    hh = max(float(mob.get_height()) * 0.5, 1e-4)
                except Exception:
                    center = np.zeros(3, dtype=np.float64)
                    hw, hh = 1.0, 1.0
            return np.array([
                center + [-hw, -hh, 0.0],
                center + [ hw, -hh, 0.0],
                center + [ hw,  hh, 0.0],
                center + [-hw,  hh, 0.0],
            ], dtype=np.float64)

        center = pts.mean(axis=0)
        centered = pts - center

        # Estimate the object's plane normal by PCA. If the object is planar,
        # the smallest-variance eigenvector is its normal, independently of the
        # camera orientation.
        try:
            cov = np.dot(centered.T, centered) / max(len(centered), 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            order = np.argsort(eigvals)
            normal = self._normalize(
                eigvecs[:, order[0]],
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
            )
        except Exception:
            normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        # Prefer an actual consecutive path direction when available. This is
        # more stable than PCA for squares, whose two largest eigenvalues match.
        u = None
        if len(pts) >= 2:
            deltas = np.diff(pts, axis=0)
            lengths = np.linalg.norm(deltas, axis=1)
            for idx in np.argsort(lengths)[::-1]:
                candidate = deltas[int(idx)]
                candidate = candidate - normal * float(np.dot(candidate, normal))
                if np.linalg.norm(candidate) > 1e-7:
                    u = self._normalize(candidate, np.array([1.0, 0.0, 0.0]))
                    break

        if u is None:
            u = self._normalize(
                eigvecs[:, order[-1]] if 'eigvecs' in locals() else np.array([1.0, 0.0, 0.0]),
                np.array([1.0, 0.0, 0.0]),
            )
            u = self._normalize(u - normal * float(np.dot(u, normal)), np.array([1.0, 0.0, 0.0]))

        # Keep orientation continuous across frames so glow direction does not
        # jump when an eigenvector changes sign numerically.
        if self._last_normal is not None and float(np.dot(normal, self._last_normal)) < 0.0:
            normal = -normal
        if self._last_u is not None and float(np.dot(u, self._last_u)) < 0.0:
            u = -u

        v = self._normalize(
            np.cross(normal, u),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
        )
        # Re-orthogonalize in case of numerical drift.
        u = self._normalize(np.cross(v, normal), u)

        self._last_normal = normal.copy()
        self._last_u = u.copy()

        ext_u = centered @ u
        ext_v = centered @ v
        min_u, max_u = float(ext_u.min()), float(ext_u.max())
        min_v, max_v = float(ext_v.min()), float(ext_v.max())

        center = center + u * (0.5 * (min_u + max_u)) + v * (0.5 * (min_v + max_v))
        hu = max(0.5 * (max_u - min_u), 1e-4)
        hv = max(0.5 * (max_v - min_v), 1e-4)

        return np.array([
            center - u * hu - v * hv,
            center + u * hu - v * hv,
            center + u * hu + v * hv,
            center - u * hu + v * hv,
        ], dtype=np.float64)

    def _get_fixed_in_frame(self, mob: Mobject) -> float:
        try:
            return float(mob.uniforms["is_fixed_in_frame"])
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # GPU resources
    # ------------------------------------------------------------------
    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        gpu = processor.gpu

        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])

        self.geometry_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.VERTEX,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])

        def make_uniform(size: int) -> tuple[Any, Any]:
            buf = device.create_buffer(
                size=size,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            )
            bg = device.create_bind_group(
                layout=self.uniform_layout,
                entries=[{
                    "binding": 0,
                    "resource": {"buffer": buf, "offset": 0, "size": size},
                }],
            )
            return buf, bg

        self.buf_h0, self.bg_h0 = make_uniform(16)
        self.buf_h, self.bg_h = make_uniform(16)
        self.buf_v, self.bg_v = make_uniform(16)
        self.buf_zero, self.bg_zero = make_uniform(16)

        # 4 x vec4 corners (64) + fixed/pad (16) + 4 clip planes (64) = 144.
        self.buf_geometry = device.create_buffer(
            size=144,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.bg_geometry = device.create_bind_group(
            layout=self.geometry_layout,
            entries=[{
                "binding": 0,
                "resource": {"buffer": self.buf_geometry, "offset": 0, "size": 144},
            }],
        )

        self.buf_glass, self.bg_glass = make_uniform(112)
        self.upload_uniforms_if_changed(processor, self.buf_zero, np.zeros(4, dtype=np.float32))

        self.pipeline_blur = processor.create_fullscreen_pipeline(
            LG_BLUR_WGSL,
            [processor.single_tex_layout, self.uniform_layout],
        )

        # Gpu.module() compiles WGSL verbatim; unlike Material shader loading, it
        # does not expand Manim's #INSERT directives. Resolve the shader source
        # through the same insert loader used by the normal WebGPU renderer.
        from manimlib.renderer.shader_source import read_shader_file
        shader_code = LIQUID_GLASS_PROJECTED_WGSL
        for marker in re.findall(r"^#INSERT .*\.wgsl$", shader_code, flags=re.MULTILINE):
            inserted = read_shader_file(
                os.path.join("inserts", marker.replace("#INSERT ", ""))
            )
            if inserted is None:
                raise RuntimeError(f"Unable to resolve WGSL insertion: {marker}")
            shader_code = shader_code.replace(marker, inserted)
        shader_module = gpu.module(shader_code)
        pipeline_layout = device.create_pipeline_layout(bind_group_layouts=[
            gpu.frame_layout,
            self.geometry_layout,
            self.uniform_layout,
            processor.single_tex_layout,
            processor.single_tex_layout,
        ])
        self.pipeline_glass = device.create_render_pipeline(
            layout=pipeline_layout,
            vertex={
                "module": shader_module,
                "entry_point": "vs_main",
            },
            fragment={
                "module": shader_module,
                "entry_point": "fs_main",
                "targets": [{
                    "format": wgpu.TextureFormat.rgba8unorm,
                    "blend": PREMULTIPLIED_ADDITIVE_BLEND,
                }],
            },
            primitive={
                "topology": wgpu.PrimitiveTopology.triangle_list,
                "cull_mode": wgpu.CullMode.none,
            },
        )
        self._initialized = True

    def _ensure_blur_textures(self, processor: Any) -> tuple[Any, Any]:
        w = max(1, int(processor.width * self.blur_downscale))
        h = max(1, int(processor.height * self.blur_downscale))
        if self._blur_tex_a is None or self._blur_size != (w, h):
            usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING
            self._blur_tex_a = processor.device.create_texture(
                size=(w, h, 1),
                format=wgpu.TextureFormat.rgba8unorm,
                usage=usage,
            )
            self._blur_tex_b = processor.device.create_texture(
                size=(w, h, 1),
                format=wgpu.TextureFormat.rgba8unorm,
                usage=usage,
            )
            self._blur_view_a = self._blur_tex_a.create_view()
            self._blur_view_b = self._blur_tex_b.create_view()
            self._blur_size = (w, h)
        return self._blur_view_a, self._blur_view_b

    def _blur_pass(self, processor: Any, encoder: Any, src_view: Any, dst_view: Any, uniform_bg: Any) -> None:
        src_bg = processor.get_single_tex_bind_group(src_view)
        p = encoder.begin_render_pass(color_attachments=[{
            "view": dst_view,
            "load_op": wgpu.LoadOp.clear,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 1.0),
        }])
        p.set_pipeline(self.pipeline_blur)
        p.set_bind_group(0, src_bg)
        p.set_bind_group(1, uniform_bg)
        p.draw(3)
        p.end()

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
        **kwargs,
    ) -> None:
        if processor.bg_view is None or self.mobject is None:
            return
        if not self._initialized:
            self._init_gpu(processor)

        # Without blur to speak of, what is behind the glass is read as it is, at full
        # resolution: the reduced texture blurring works on would show soft through the
        # refraction's magnification
        sharp = self._sharp()
        zoomed_view = self._zoomed_view if sharp else None
        # Blur passes over the accumulated background texture
        view_a, view_b = self._ensure_blur_textures(processor)
        full_w = max(float(processor.width), 1.0)
        full_h = max(float(processor.height), 1.0)
        blur_w = max(float(self._blur_size[0]), 1.0)
        blur_h = max(float(self._blur_size[1]), 1.0)
        r = self.blur_radius
        q = processor.queue

        q.write_buffer(self.buf_h0, 0, np.array([r / full_w, 0.0, 0.0, 0.0], dtype=np.float32))
        q.write_buffer(self.buf_h, 0, np.array([r / blur_w, 0.0, 0.0, 0.0], dtype=np.float32))
        q.write_buffer(self.buf_v, 0, np.array([0.0, r / blur_h, 0.0, 0.0], dtype=np.float32))

        if sharp:
            pass
        else:
            for i in range(self.blur_iterations):
                src = processor.bg_view if i == 0 else view_b
                self._blur_pass(processor, encoder, src, view_a, self.bg_h0 if i == 0 else self.bg_h)
                self._blur_pass(processor, encoder, view_a, view_b, self.bg_v)

        # Set up the 3D quad in world space
        quad = self._get_quad_world().astype(np.float32)
        geom_data = np.zeros(36, dtype=np.float32)
        geom_data[:16] = np.concatenate([quad, np.zeros((4, 1), dtype=np.float32)], axis=1).reshape(-1)
        geom_data[16] = self._get_fixed_in_frame(self.mobject)
        q.write_buffer(self.buf_geometry, 0, geom_data)

        glass_data = np.array([
            self.power, self.refraction_power, self.a, self.b, self.c, self.d, self.noise,
            self.glow_weight, self.glow_bias, self.glow_edge0, self.glow_edge1,
            self.opacity, 1.0 if self.show_mobject else 0.0, 1.0 if self.clip_to_layer else 0.0,
            float(processor.width), float(processor.height),
            self.inner_shadow_opacity, self.inner_shadow_width, self.highlight, self.highlight_size,
            *_rgb(self.inner_shadow_color), 1.0,
            1.0 if zoomed_view is not None else self.zoom, 0.0, 0.0, 0.0,
        ], dtype=np.float32)
        q.write_buffer(self.buf_glass, 0, glass_data)

        bg_mob = processor.get_single_tex_bind_group(input_view)
        if zoomed_view is not None:
            behind = zoomed_view
        elif sharp:
            behind = processor.bg_view
        else:
            behind = view_b
        bg_blur = processor.get_single_tex_bind_group(behind)

        gpu = processor.gpu
        p = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p.set_scissor_rect(*scissor)
        p.set_pipeline(self.pipeline_glass)
        p.set_bind_group(0, gpu.frame_bind_group)
        p.set_bind_group(1, self.bg_geometry)
        p.set_bind_group(2, self.bg_glass)
        p.set_bind_group(3, bg_mob)
        p.set_bind_group(4, bg_blur)
        p.draw(6)
        p.end()

    def _params(self) -> dict:
        return dict(
            power=self.power,
            refraction_power=self.refraction_power,
            a=self.a,
            b=self.b,
            c=self.c,
            d=self.d,
            blur_radius=self.blur_radius,
            blur_iterations=self.blur_iterations,
            blur_downscale=self.blur_downscale,
            noise=self.noise,
            glow_weight=self.glow_weight,
            glow_bias=self.glow_bias,
            glow_edge0=self.glow_edge0,
            glow_edge1=self.glow_edge1,
            opacity=self.opacity,
            show_mobject=self.show_mobject,
            clip_to_layer=self.clip_to_layer,
            inner_shadow_opacity=self.inner_shadow_opacity,
            inner_shadow_width=self.inner_shadow_width,
            inner_shadow_color=self.inner_shadow_color,
            zoom=self.zoom,
            highlight=self.highlight,
            highlight_size=self.highlight_size,
        )

    def copy(self) -> LiquidGlass:
        new_obj = LiquidGlass(**self._params())
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> LiquidGlass:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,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" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


DROP_SHADOW_PASS1_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct DropShadowParams {
    offset: vec2f,
    resolution: vec2f,
    radius: f32,
    opacity: f32,
    shadow_only: f32,
    _pad: f32,
    color: vec4f,
};
@group(1) @binding(0) var<uniform> params: DropShadowParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

const SAMPLES: i32 = 16;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let r = max(params.radius, 0.5);
    let step_px = max(r / f32(SAMPLES), 1.0);
    let actual_radius = step_px * f32(SAMPLES);
    let sigma = max(actual_radius * 0.38, 1.0);
    let two_sigma_sq = 2.0 * sigma * sigma;

    let inv_res_x = 1.0 / params.resolution.x;
    // In Manim +Y points up; in UV +V points down.
    let shadow_center_uv = in.uv - vec2f(
        params.offset.x / params.resolution.x,
        -params.offset.y / params.resolution.y
    );

    var accum_a = 0.0;
    var total_weight = 0.0;

    for (var i = -SAMPLES; i <= SAMPLES; i = i + 1) {
        let offset_px = f32(i) * step_px;
        let weight = exp(-(offset_px * offset_px) / two_sigma_sq);
        let sample_uv = shadow_center_uv + vec2f(offset_px * inv_res_x, 0.0);

        let sample_col = textureSample(in_tex, in_smp, sample_uv);
        accum_a += sample_col.a * weight;
        total_weight += weight;
    }

    let blurred_a = accum_a / max(total_weight, 1e-4);
    return vec4f(blurred_a, blurred_a, blurred_a, blurred_a);
}
"""

DROP_SHADOW_PASS2_WGSL = """
@group(0) @binding(0) var blur_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct DropShadowParams {
    offset: vec2f,
    resolution: vec2f,
    radius: f32,
    opacity: f32,
    shadow_only: f32,
    _pad: f32,
    color: vec4f,
};
@group(1) @binding(0) var<uniform> params: DropShadowParams;

@group(2) @binding(0) var orig_tex: texture_2d<f32>;
@group(2) @binding(1) var orig_smp: sampler;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

const SAMPLES: i32 = 16;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let r = max(params.radius, 0.5);
    let step_px = max(r / f32(SAMPLES), 1.0);
    let actual_radius = step_px * f32(SAMPLES);
    let sigma = max(actual_radius * 0.38, 1.0);
    let two_sigma_sq = 2.0 * sigma * sigma;

    let inv_res_y = 1.0 / params.resolution.y;

    var accum_a = 0.0;
    var total_weight = 0.0;

    for (var i = -SAMPLES; i <= SAMPLES; i = i + 1) {
        let offset_px = f32(i) * step_px;
        let weight = exp(-(offset_px * offset_px) / two_sigma_sq);
        let sample_uv = in.uv + vec2f(0.0, offset_px * inv_res_y);

        let s = textureSample(blur_tex, in_smp, sample_uv);
        accum_a += s.r * weight;
        total_weight += weight;
    }

    let blurred_a = accum_a / max(total_weight, 1e-4);
    let shadow_a = clamp(blurred_a * params.opacity * params.color.a, 0.0, 1.0);
    let shadow_rgb = params.color.rgb * shadow_a;

    let show_orig = 1.0 - params.shadow_only;
    let orig = textureSample(orig_tex, orig_smp, in.uv) * show_orig;

    // Premultiplied Porter-Duff 'Over': original over shadow
    let final_rgb = orig.rgb + shadow_rgb * (1.0 - orig.a);
    let final_a = orig.a + shadow_a * (1.0 - orig.a);

    if (final_a <= 1e-5 && dot(final_rgb, vec3f(1.0)) <= 1e-5) {
        discard;
    }

    return vec4f(final_rgb, final_a);
}
"""


class DropShadow(PostProcessEffect):


    editor_category = 'Shadow'


    frame_safe = False
    name = "DropShadow"
    is_group_effect = True
    needs_bg = False
    order = PostProcessEffect.STAGE_SHADOW

    def is_active(self, processor: Any) -> bool:
        return self.opacity > 1e-4 and self.radius > 0.1

    def __init__(
        self,
        offset: tuple[float, float] = (6.0, -6.0),
        radius: Annotated[float, Range(0.0, 64.0, 1.0)] = 12.0,
        opacity: Annotated[float, Range(0.0, 1.0, 0.05)] = 0.75,
        color: RGBColor = None,
        shadow_only: bool = False,
    ):
        super().__init__(name="DropShadow", allow_multiple=False)
        self.offset = (float(offset[0]), float(offset[1]))
        self.radius = float(radius)
        self.opacity = float(opacity)
        self.color = color
        self.shadow_only = bool(shadow_only)

        self._initialized = False
        self._temp_texture: Any | None = None
        self._temp_view: Any | None = None
        self._temp_size: tuple[int, int] = (0, 0)

    def _get_color(self) -> tuple[float, float, float, float]:
        if self.color is None:
            return (0.0, 0.0, 0.0, 1.0)
        if isinstance(self.color, str):
            try:
                from manimlib.utils.color import color_to_rgba
                return tuple(color_to_rgba(self.color))
            except Exception:
                pass
        if isinstance(self.color, (list, tuple, np.ndarray)):
            if len(self.color) == 3:
                return (float(self.color[0]), float(self.color[1]), float(self.color[2]), 1.0)
            elif len(self.color) >= 4:
                return (
                    float(self.color[0]),
                    float(self.color[1]),
                    float(self.color[2]),
                    float(self.color[3]),
                )
        return (0.0, 0.0, 0.0, 1.0)

    def _ensure_intermediate_texture(self, processor: Any) -> Any:
        w = max(1, int(processor.width))
        h = max(1, int(processor.height))
        if self._temp_texture is None or self._temp_size != (w, h):
            self._temp_texture = processor.device.create_texture(
                size=(w, h, 1),
                format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
            )
            self._temp_view = self._temp_texture.create_view()
            self._temp_size = (w, h)
        return self._temp_view

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])

        self.buf = device.create_buffer(size=48, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 48}}],
        )

        self.pipeline_p1 = processor.create_fullscreen_pipeline(
            DROP_SHADOW_PASS1_WGSL,
            [processor.single_tex_layout, self.uniform_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )

        self.pipeline_p2 = processor.create_fullscreen_pipeline(
            DROP_SHADOW_PASS2_WGSL,
            [processor.single_tex_layout, self.uniform_layout, processor.single_tex_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )
        self._initialized = True

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
    ) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        c_r, c_g, c_b, c_a = self._get_color()
        data = np.array([
            self.offset[0],
            self.offset[1],
            float(processor.width),
            float(processor.height),
            self.radius,
            self.opacity,
            1.0 if self.shadow_only else 0.0,
            0.0,
            c_r, c_g, c_b, c_a,
        ], dtype=np.float32)
        self.upload_uniforms_if_changed(processor, self.buf, data)

        intermediate_view = processor.scratch_view
        bg_pass1_tex = processor.get_single_tex_bind_group(input_view)

        p1 = encoder.begin_render_pass(color_attachments=[{
            "view": intermediate_view,
            "load_op": wgpu.LoadOp.clear,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p1.set_scissor_rect(*processor.get_scratch_scissor(scissor))
        p1.set_pipeline(self.pipeline_p1)
        p1.set_bind_group(0, bg_pass1_tex)
        p1.set_bind_group(1, self.bg_uniform)
        p1.draw(3)
        p1.end()

        bg_pass2_blur = processor.get_single_tex_bind_group(intermediate_view)
        bg_pass2_orig = processor.get_single_tex_bind_group(input_view)

        p2 = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p2.set_scissor_rect(*scissor)
        p2.set_pipeline(self.pipeline_p2)
        p2.set_bind_group(0, bg_pass2_blur)
        p2.set_bind_group(1, self.bg_uniform)
        p2.set_bind_group(2, bg_pass2_orig)
        p2.draw(3)
        p2.end()

    def copy(self) -> DropShadow:
        new_obj = DropShadow(
            offset=self.offset,
            radius=self.radius,
            opacity=self.opacity,
            color=self.color,
            shadow_only=self.shadow_only,
        )
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> DropShadow:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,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" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


# =====================================================================
# Preset: Custom WGSL Post-Processing Shader
# =====================================================================

CUSTOM_VFX_TEMPLATE_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct CustomParams {
    time: f32,
    dt: f32,
    resolution: vec2f,
    u0: vec4f,
    u1: vec4f,
    u2: vec4f,
    u3: vec4f,
};
@group(1) @binding(0) var<uniform> params: CustomParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

__USER_FUNCTIONS__

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let uv = in.uv;
    let time = params.time;
    let resolution = params.resolution;
    var color = textureSample(in_tex, in_smp, uv);
    __USER_BODY__
}
"""


class CustomVFX(PostProcessEffect):


    editor_category = 'Custom Shader'
    """Custom WGSL post-processing effect for mobjects or for the final frame."""
    name = "CustomVFX"
    is_group_effect = True
    allow_multiple = True
    needs_bg = False
    order = PostProcessEffect.STAGE_FILTER

    def __init__(
        self,
        fragment_wgsl: str,
        uniforms: Sequence[float] | np.ndarray | Callable[[Any], Sequence[float] | np.ndarray] | None = None,
        order: Annotated[int, Range(0, 200, 5)] = PostProcessEffect.STAGE_FILTER,
        needs_bg: bool = False,
        name: str = "CustomVFX",
        allow_multiple: bool = True,
    ):
        super().__init__(name=name, allow_multiple=allow_multiple)
        self.fragment_wgsl = fragment_wgsl
        self.uniforms = uniforms
        self.order = int(order)
        self.needs_bg = bool(needs_bg)
        self._initialized = False

    def _build_shader_code(self) -> str:
        code = self.fragment_wgsl.strip()
        if "@fragment" in code:
            if "@group(0)" not in code:
                tex_name = "u_tex" if "u_tex" in code else ("tex" if "tex" in code and "in_tex" not in code else "in_tex")
                smp_name = "u_samp" if "u_samp" in code else ("samp" if "samp" in code and "in_smp" not in code else "in_smp")
                header = f"""
@group(0) @binding(0) var {tex_name}: texture_2d<f32>;
@group(0) @binding(1) var {smp_name}: sampler;
struct CustomParams {{
    time: f32,
    dt: f32,
    resolution: vec2f,
    u0: vec4f,
    u1: vec4f,
    u2: vec4f,
    u3: vec4f,
}};
@group(1) @binding(0) var<uniform> params: CustomParams;
"""
                if "struct VertexOutput" not in code:
                    header += "\nstruct VertexOutput {\n    @builtin(position) position: vec4f,\n    @location(0) uv: vec2f,\n};\n"
                if "Varyings" in code and "struct Varyings" not in code:
                    header += "\nalias Varyings = VertexOutput;\n"
                return header + "\n" + code
            return code
        if "fn process(" in code:
            return (
                CUSTOM_VFX_TEMPLATE_WGSL
                .replace("__USER_FUNCTIONS__", code)
                .replace("__USER_BODY__", "return process(uv, color);")
            )
        body = code if "return " in code else f"{code}\n    return color;"
        return (
            CUSTOM_VFX_TEMPLATE_WGSL
            .replace("__USER_FUNCTIONS__", "")
            .replace("__USER_BODY__", body)
        )

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(
            size=80,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 80}}],
        )
        shader_code = self._build_shader_code()
        layouts = [processor.single_tex_layout]
        if "@group(1)" in shader_code:
            layouts.append(self.uniform_layout)
        self.pipeline = processor.create_fullscreen_pipeline(
            shader_code,
            layouts,
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )
        self._use_uniform_group = "@group(1)" in shader_code
        self._initialized = True

    def _pack_uniforms(self, processor: Any) -> np.ndarray:
        data = np.zeros(20, dtype=np.float32)
        fps = getattr(getattr(processor, "camera", None), "fps", 30.0) or 30.0
        data[0] = float(getattr(processor, "time", 0.0))
        data[1] = 1.0 / max(float(fps), 1.0)
        data[2] = float(processor.width)
        data[3] = float(processor.height)

        u_val = self.uniforms(processor) if callable(self.uniforms) else self.uniforms
        if u_val is not None:
            arr = np.asarray(u_val, dtype=np.float32).reshape(-1)
            n = min(len(arr), 16)
            data[4:4 + n] = arr[:n]
        return data

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
        **kwargs,
    ) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        if self._use_uniform_group:
            data = self._pack_uniforms(processor)
            self.upload_uniforms_if_changed(processor, self.buf, data)

        tex_bg = processor.get_single_tex_bind_group(input_view)

        p = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p.set_scissor_rect(*scissor)
        p.set_pipeline(self.pipeline)
        p.set_bind_group(0, tex_bg)
        if self._use_uniform_group:
            p.set_bind_group(1, self.bg_uniform)
        p.draw(3)
        p.end()

    def copy(self) -> CustomVFX:
        new_obj = CustomVFX(
            fragment_wgsl=self.fragment_wgsl,
            uniforms=self.uniforms,
            order=self.order,
            needs_bg=self.needs_bg,
            name=self.name,
            allow_multiple=self.allow_multiple,
        )
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> CustomVFX:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M7.5 4C5 4 5.5 10.5 3 12C5.5 13.5 5 20 7.5 20M16.5 4C19 4 18.5 10.5 21 12C18.5 13.5 19 20 16.5 20" stroke="#94A3B8" stroke-width="1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M12 7Q13.4 10.6 17 12Q13.4 13.4 12 17Q10.6 13.4 7 12Q10.6 10.6 12 7Z" fill="#EC4899"/>'
        '</svg>'
    )


# =====================================================================
# Preset: Chroma Key
# =====================================================================

CHROMA_KEY_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct ChromaKeyParams {
    key_color: vec4f,
    similarity: f32,
    smoothness: f32,
    spill: f32,
    _pad: f32,
};
@group(1) @binding(0) var<uniform> params: ChromaKeyParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

fn rgb_to_cbcr(c: vec3f) -> vec2f {
    let cb = -0.168736 * c.r - 0.331264 * c.g + 0.5 * c.b;
    let cr =  0.5 * c.r - 0.418688 * c.g - 0.081312 * c.b;
    return vec2f(cb, cr);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let col = textureSample(in_tex, in_smp, in.uv);
    if (col.a <= 1e-5) {
        discard;
    }

    let rgb = clamp(col.rgb / col.a, vec3f(0.0), vec3f(1.0));
    let key_rgb = params.key_color.rgb;
    let key_cbcr = rgb_to_cbcr(key_rgb);

    var dist: f32;
    let is_chromatic = length(key_cbcr) > 1e-4;
    if (is_chromatic) {
        dist = length(rgb_to_cbcr(rgb) - key_cbcr);
    } else {
        dist = length(rgb - key_rgb);
    }

    let edge0 = max(params.similarity, 0.0);
    let edge1 = max(edge0 + max(params.smoothness, 0.0), edge0 + 1e-4);
    let key_alpha = smoothstep(edge0, edge1, dist);

    let out_alpha = col.a * key_alpha;
    if (out_alpha <= 1e-5) {
        discard;
    }

    var final_rgb = rgb;
    if (params.spill > 1e-4 && is_chromatic) {
        let key_dir = normalize(key_cbcr);
        let px_cbcr = rgb_to_cbcr(rgb);
        let proj = dot(px_cbcr, key_dir);
        if (proj > 0.0) {
            let spill_amount = clamp(params.spill, 0.0, 1.0);
            let new_cbcr = px_cbcr - proj * spill_amount * key_dir;
            let y = 0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b;
            let despilled = vec3f(
                y + 1.402 * new_cbcr.y,
                y - 0.344136 * new_cbcr.x - 0.714136 * new_cbcr.y,
                y + 1.772 * new_cbcr.x
            );
            final_rgb = clamp(despilled, vec3f(0.0), vec3f(1.0));
        }
    }

    return vec4f(final_rgb * out_alpha, out_alpha);
}
"""


class ChromaKey(PostProcessEffect):


    editor_category = 'Mask & Key'
    name = "ChromaKey"
    needs_bg = False
    order = PostProcessEffect.STAGE_MASK + 5
    is_group_effect = True

    def __init__(
        self,
        color: RGBColor = "#00FF00",
        similarity: Annotated[float, Range(0.0, 1.0, 0.02)] = 0.3,
        smoothness: Annotated[float, Range(0.0, 1.0, 0.02)] = 0.1,
        spill: Annotated[float, Range(0.0, 1.0, 0.05)] = 0.5,
    ):
        super().__init__(name="ChromaKey", allow_multiple=True)
        self.color = color
        self.similarity = float(similarity)
        self.smoothness = float(smoothness)
        self.spill = float(spill)
        self._initialized = False

    def is_active(self, processor: Any) -> bool:
        return self.similarity > 0.0 or self.smoothness > 0.0

    def _get_color(self) -> tuple[float, float, float, float]:
        if self.color is None:
            return (0.0, 1.0, 0.0, 1.0)
        try:
            from manimlib.utils.color import color_to_rgba
            return tuple(float(c) for c in color_to_rgba(self.color))
        except Exception:
            if isinstance(self.color, (list, tuple, np.ndarray)):
                if len(self.color) == 3:
                    return (float(self.color[0]), float(self.color[1]), float(self.color[2]), 1.0)
                if len(self.color) >= 4:
                    return (
                        float(self.color[0]),
                        float(self.color[1]),
                        float(self.color[2]),
                        float(self.color[3]),
                    )
        return (0.0, 1.0, 0.0, 1.0)

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 32}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            CHROMA_KEY_WGSL,
            [processor.single_tex_layout, self.uniform_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )
        self._initialized = True

    def apply(
        self,
        processor: Any,
        encoder: Any,
        input_view: Any,
        target_view: Any,
        scissor: tuple[int, int, int, int] | None = None,
        load_op: wgpu.LoadOp = wgpu.LoadOp.load,
        **kwargs,
    ) -> None:
        if not self._initialized:
            self._init_gpu(processor)

        kr, kg, kb, ka = self._get_color()
        data = np.array([
            kr, kg, kb, ka,
            self.similarity, self.smoothness, self.spill, 0.0,
        ], dtype=np.float32)
        self.upload_uniforms_if_changed(processor, self.buf, data)

        tex_bg = processor.get_single_tex_bind_group(input_view)

        p = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": load_op,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if scissor is not None:
            p.set_scissor_rect(*scissor)
        p.set_pipeline(self.pipeline)
        p.set_bind_group(0, tex_bg)
        p.set_bind_group(1, self.bg_uniform)
        p.draw(3)
        p.end()

    def copy(self) -> ChromaKey:
        new_obj = ChromaKey(
            color=self.color,
            similarity=self.similarity,
            smoothness=self.smoothness,
            spill=self.spill,
        )
        new_obj.mobject = self.mobject
        return new_obj

    def __deepcopy__(self, memo: dict) -> ChromaKey:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAD0UlEQVR42u3ZWUwTQRgA4Jnd7bHQ7cEWBCkt1NoDOSTV+ATGI1GjRkV8wwdJjAQSITEqmoAREzUYEzRifDA8iIkPImqMZ6JGH4yGRBFUqnKKBokt4la5um194EXFlr2yBTL/07Y7M539OsfODHS73QBF5MAQAQJCQAgIASEgBISAEBAKBISAEBACmm1B8EqtUqst9kyLzWGgE8Ph8LDPO/Cxs/fDu8Dk5Gx+yDwNqYLwuX9UQF7IcbvDkesuLC7x0a4+hmUmQ4EgAAAocKBT4VYdQQ22tzQ1dr17Hb0Qly0oyQN3duHcE+MQPMuxAgDy23snw2HpW5CeNpZVHX1L2h/4g2Dor5YSCALvaNA7GgTAkVN+upB5e/5E9U+GiVJaUz0jUmdnpZZX+nV6zdTFpgSqxcdIPAY5cpeV1DffZxd99s/w5/cz7GPoKLtwy+rMnj2dS4djR8xJU9cHTUajApcSyLl0eUFF3ZPP4xzLCoXBw/6x9VVnrc6sWQK0w6j78+PtTItkQHrauGHfqZdDvEffF4MTO2oa4ikq5jpWtXJ3suHfPkGqpAEqP3zsKee28088+jRWWlUbc6ArDtP0Ly/ZU6F4IGfe8g6VTXDNQmHQp8+ObUdbQZGRbhXo4sUCbS8u+eIXNSX3Mey24pJY6SgxeNaaEuluXfqCOBwTDqQm44b0DvG1HE/LIxSKmABtNGiiJ9hioIQDZbiy+hhWfC17frDmRQ75dWgCrzIlRk9TmUqnKAmBQJbFLn8gJL6iIxPBNFsMgO4s4TSX33CZBQIZEmhWiiUBGwIG2iizjp1Uck+cHa8WAgQhBHMzIABNdhP39BdtCzEBQMM+L4FLUF0CA999XjmB8rVxfLOs1Wt4A/V/7KQUEuwT6VX4QNd72XRIDDuVkcw31zFLEhV1yv/Pvd7ON+laQnyNrTriU7d8QFtpgYubor/XazMDjY+NLhiR4MHUA6/YQEAenWQlUbmQFpa3NNlgVin4vUlfu9yYSokah9K1xPXLjbI1n5vc5uxIcdWZxg/I86o1e6JL8O9hEKSPdPR43sijk8Vhtp4x3BqS345iw/HqXfXNwhb0q83kuT01QK5TBw2GVfR8FVmOAkICQnbanmxEoBGf9+7p/QdOnGlo47dNuSJFdbW2/JffLw9QCABhu/ES7Ch62lrrDlWsNKm596w1FvLeyb2yda7Yn4t52lobK4vWEd2mmcZsi5ZYFX5/vnRzj6cDzKOY/8c+MgGBaQeHAACf99ucODiUDwigs3kUCAgBISAEhIAQEAJCQCgQEAJCQAgo5vEbrnwkMsnPqG4AAAAASUVORK5CYII=" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


# Aliases
Blur = GaussianBlur
FilmGrain = Grain

Shadow = DropShadow
ShadowEffect = DropShadow
PostProcessShader = CustomVFX
ShaderVFX = CustomVFX
CustomPostProcess = CustomVFX


# Cinematic post-processing VFXs (re-exported for convenience)
from manimlib.utils.cinematic_vfx import (  # noqa: E402, F401
    AnamorphicLensFlare,
    ColorGrading,
    Halation,
    Letterbox,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Literal, Opacity, RGBColor, Range
