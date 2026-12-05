"""
GPU-accelerated WebGPU WGSL shader fill (`ShaderFill`) for ManimGL.

Renders W3C CSS gradients (`linear-gradient`, `radial-gradient`, `conic-gradient`,
repeating variants) and `background-image` (`url(...)` with `cover`, `contain`,
`stretch`, `repeat`, `position`) directly in a WebGPU fragment shader at 60+ FPS
— with ZERO CPU Pillow rasterization per frame — and supports smooth GPU
interpolation between any two fills (gradient <-> gradient, gradient <-> image,
image <-> image, solid <-> gradient/image) during `Transform` / `VMobject.interpolate`.
"""
from __future__ import annotations

import math
from typing import Any, Sequence, TYPE_CHECKING

import numpy as np
import wgpu

from manimlib.css.gradients import (
    BackgroundImage,
    ColorStop,
    ConicGradient,
    Gradient,
    LinearGradient,
    RadialGradient,
    _normalize_stops,
    parse_background_image,
    parse_css_color,
    parse_gradient,
)
from manimlib.utils.vfx_presets import (
    PREMULTIPLIED_ADDITIVE_BLEND,
    PostProcessEffect,
)

if TYPE_CHECKING:
    from manimlib.typing import Opacity
    from manimlib.mobject.types.vectorized_mobject import VMobject

MAX_STOPS = 8

# Mode codes inside WGSL uniform structs
MODE_SOLID = 0.0
MODE_LINEAR = 1.0
MODE_RADIAL = 2.0
MODE_CONIC = 3.0
MODE_IMAGE = 4.0

SIZE_COVER = 0.0
SIZE_CONTAIN = 1.0
SIZE_STRETCH = 2.0

REPEAT_NONE = 0.0
REPEAT_BOTH = 1.0
REPEAT_X = 2.0
REPEAT_Y = 3.0


CSS_FILL_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct FillSlot {
    // x: mode (0=solid,1=linear,2=radial,3=conic,4=image)
    // y: stop_count (1..8)
    // z: repeating (0 or 1)
    // w: angle_rad (linear/conic)
    info: vec4f,
    // xy: center (0..1), zw: radius (radial) or img_aspect / size_mode (image)
    geom: vec4f,
    // x: opacity, y: repeat_mode (0=none,1=both,2=x,3=y), z: shape (0=ellipse,1=circle), w: box_aspect
    extra: vec4f,
    // Up to 8 color stops: rgba + position packed in 2 vec4fs
    stop_pos0: vec4f,
    stop_pos1: vec4f,
    stop_col: array<vec4f, 8>,
};

struct CssFillUniforms {
    // xy: uv_min, zw: uv_max of the mobject's projected bounding box
    bbox_uv: vec4f,
    // x: mix_alpha (0..1), y: has_slot_b (0 or 1), zw: viewport (w, h)
    blend_info: vec4f,
    slot_a: FillSlot,
    slot_b: FillSlot,
};

@group(1) @binding(0) var<uniform> u: CssFillUniforms;
@group(1) @binding(1) var img_tex_a: texture_2d<f32>;
@group(1) @binding(2) var img_tex_b: texture_2d<f32>;
@group(1) @binding(3) var img_smp: sampler;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

fn get_stop_pos(slot: FillSlot, idx: i32) -> f32 {
    if (idx == 0) { return slot.stop_pos0.x; }
    if (idx == 1) { return slot.stop_pos0.y; }
    if (idx == 2) { return slot.stop_pos0.z; }
    if (idx == 3) { return slot.stop_pos0.w; }
    if (idx == 4) { return slot.stop_pos1.x; }
    if (idx == 5) { return slot.stop_pos1.y; }
    if (idx == 6) { return slot.stop_pos1.z; }
    return slot.stop_pos1.w;
}

fn sample_stops(slot: FillSlot, t_in: f32) -> vec4f {
    let n = clamp(i32(slot.info.y + 0.5), 1, 8);
    if (n == 1) {
        return slot.stop_col[0];
    }
    var t = t_in;
    let p0 = get_stop_pos(slot, 0);
    let p_last = get_stop_pos(slot, n - 1);
    if (slot.info.z > 0.5) {
        let period = p_last - p0;
        if (period > 1e-5) {
            t = p0 + ((t - p0) - floor((t - p0) / period) * period);
        }
    }
    if (t <= p0) {
        return slot.stop_col[0];
    }
    if (t >= p_last) {
        return slot.stop_col[n - 1];
    }
    for (var i = 0; i < 7; i = i + 1) {
        if (i >= n - 1) { break; }
        let a = get_stop_pos(slot, i);
        let b = get_stop_pos(slot, i + 1);
        if (t <= b) {
            let f = clamp((t - a) / max(b - a, 1e-6), 0.0, 1.0);
            return mix(slot.stop_col[i], slot.stop_col[i + 1], f);
        }
    }
    return slot.stop_col[n - 1];
}

fn compute_img_uv(slot: FillSlot, uv: vec2f) -> vec3f {
    // Returns vec3f(u, v, in_bounds_mask)
    let size_mode = slot.geom.w;
    let img_aspect = max(slot.geom.z, 1e-4);
    let box_aspect = max(slot.extra.w, 1e-4);
    let pos = slot.geom.xy;
    var scale = vec2f(1.0, 1.0);
    if (size_mode < 0.5) {
        // cover
        if (box_aspect > img_aspect) {
            scale = vec2f(1.0, img_aspect / box_aspect);
        } else {
            scale = vec2f(box_aspect / img_aspect, 1.0);
        }
    } else if (size_mode < 1.5) {
        // contain
        if (box_aspect > img_aspect) {
            scale = vec2f(box_aspect / img_aspect, 1.0);
        } else {
            scale = vec2f(1.0, img_aspect / box_aspect);
        }
    }
    var iuv = (uv - pos) * scale + pos;
    let rep = slot.extra.y;
    var mask = 1.0;
    if (rep < 0.5) {
        // no-repeat
        if (iuv.x < 0.0 || iuv.x > 1.0 || iuv.y < 0.0 || iuv.y > 1.0) {
            mask = 0.0;
        }
    } else if (rep < 1.5) {
        // repeat both
        iuv = fract(iuv);
    } else if (rep < 2.5) {
        // repeat-x
        iuv.x = fract(iuv.x);
        if (iuv.y < 0.0 || iuv.y > 1.0) { mask = 0.0; }
    } else {
        // repeat-y
        iuv.y = fract(iuv.y);
        if (iuv.x < 0.0 || iuv.x > 1.0) { mask = 0.0; }
    }
    return vec3f(clamp(iuv, vec2f(0.0), vec2f(1.0)), mask);
}

fn eval_slot(slot: FillSlot, uv: vec2f, is_b: bool) -> vec4f {
    let mode = slot.info.x;
    var col = slot.stop_col[0];
    if (mode < 0.5) {
        // Solid
        col = slot.stop_col[0];
    } else if (mode < 1.5) {
        // Linear gradient (CSS angle: 0deg = UP, 90deg = RIGHT, 180deg = DOWN)
        let ang = slot.info.w;
        let dx = sin(ang);
        let dy = -cos(ang);
        let len = abs(dx) + abs(dy);
        let t = ((uv.x - 0.5) * dx + (uv.y - 0.5) * dy) / max(len, 1e-6) + 0.5;
        col = sample_stops(slot, t);
    } else if (mode < 2.5) {
        // Radial gradient
        let c = slot.geom.xy;
        let r = max(slot.geom.zw, vec2f(1e-5));
        let d = (uv - c) / r;
        let t = length(d);
        col = sample_stops(slot, t);
    } else if (mode < 3.5) {
        // Conic gradient
        let c = slot.geom.xy;
        let d = uv - c;
        let ang = atan2(d.x, -d.y) - slot.info.w;
        let tau = 6.28318530718;
        let t = (ang - floor(ang / tau) * tau) / tau;
        col = sample_stops(slot, t);
    } else {
        // Image texture
        let mapped = compute_img_uv(slot, uv);
        var sampled: vec4f;
        if (is_b) {
            sampled = textureSampleLevel(img_tex_b, img_smp, mapped.xy, 0.0);
        } else {
            sampled = textureSampleLevel(img_tex_a, img_smp, mapped.xy, 0.0);
        }
        col = vec4f(sampled.rgb, sampled.a * mapped.z);
    }
    col.a = col.a * clamp(slot.extra.x, 0.0, 1.0);
    return col;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let src = textureSample(in_tex, in_smp, in.uv);
    let mask_a = src.a;
    if (mask_a <= 1e-5) {
        discard;
    }
    let span = max(u.bbox_uv.zw - u.bbox_uv.xy, vec2f(1e-5));
    let local_uv = clamp((in.uv - u.bbox_uv.xy) / span, vec2f(0.0), vec2f(1.0));

    var col = eval_slot(u.slot_a, local_uv, false);
    if (u.blend_info.y > 0.5) {
        let col_b = eval_slot(u.slot_b, local_uv, true);
        col = mix(col, col_b, clamp(u.blend_info.x, 0.0, 1.0));
    }

    let out_a = col.a * mask_a;
    if (out_a <= 1e-5) {
        discard;
    }
    return vec4f(col.rgb * out_a, out_a);
}
"""


# =====================================================================
# Packing helpers & GPU texture cache
# =====================================================================

def _pack_slot(fill: Any, box_aspect: float = 1.0, img_aspect: float = 1.0) -> np.ndarray:
    """
    Pack a fill descriptor (RGBA array, `Gradient`, or `BackgroundImage`) into
    a flat 48-float (192-byte) float32 array matching WGSL `FillSlot`.
    """
    out = np.zeros(48, dtype=np.float32)
    # 0..3: meta, 4..7: geom, 8..11: extra, 12..15: stop_pos0, 16..19: stop_pos1, 20..51?
    # Wait: 4+4+4+4+4 + 8*4 = 52 floats = 208 bytes!
    out = np.zeros(52, dtype=np.float32)

    if isinstance(fill, BackgroundImage):
        size_map = {"cover": SIZE_COVER, "contain": SIZE_CONTAIN, "stretch": SIZE_STRETCH}
        rep_map = {
            "no-repeat": REPEAT_NONE,
            "repeat": REPEAT_BOTH,
            "repeat-x": REPEAT_X,
            "repeat-y": REPEAT_Y,
        }
        out[0] = MODE_IMAGE
        out[1] = 1.0
        out[4] = float(fill.position[0])
        out[5] = float(fill.position[1])
        out[6] = float(img_aspect)
        out[7] = size_map.get((fill.size or "cover").lower(), SIZE_COVER)
        out[8] = float(fill.opacity)
        out[9] = rep_map.get((fill.repeat or "no-repeat").lower(), REPEAT_NONE)
        out[11] = float(box_aspect)
        out[20:24] = [1.0, 1.0, 1.0, 1.0]
        return out

    if isinstance(fill, Gradient):
        positions, colors = _normalize_stops(fill.stops)
        n = min(len(positions), MAX_STOPS)
        if isinstance(fill, LinearGradient):
            out[0] = MODE_LINEAR
            out[3] = math.radians(fill.angle)
        elif isinstance(fill, RadialGradient):
            out[0] = MODE_RADIAL
            cx, cy = fill.center
            if fill.radius is not None:
                rx, ry = fill.radius
            else:
                dx_max = max(cx, 1.0 - cx)
                dy_max = max(cy, 1.0 - cy)
                if fill.shape == "circle":
                    r = math.hypot(dx_max, dy_max)
                    rx = ry = max(r, 1e-5)
                else:
                    rx = max(dx_max * math.sqrt(2.0), 1e-5)
                    ry = max(dy_max * math.sqrt(2.0), 1e-5)
            out[4] = cx
            out[5] = cy
            out[6] = rx
            out[7] = ry
            out[10] = 1.0 if fill.shape == "circle" else 0.0
        elif isinstance(fill, ConicGradient):
            out[0] = MODE_CONIC
            out[3] = math.radians(fill.from_angle)
            out[4] = fill.center[0]
            out[5] = fill.center[1]
        out[1] = float(n)
        out[2] = 1.0 if fill.repeating else 0.0
        out[8] = 1.0  # opacity
        out[11] = float(box_aspect)
        for i in range(n):
            out[12 + i] = float(positions[i])
            out[20 + i * 4: 24 + i * 4] = colors[i]
        return out

    # Solid color (RGBA or CSS color string)
    rgba = parse_css_color(fill) if fill is not None else np.array([1.0, 1.0, 1.0, 1.0])
    out[0] = MODE_SOLID
    out[1] = 1.0
    out[8] = 1.0
    out[11] = float(box_aspect)
    out[20:24] = rgba[:4]
    return out


def _coerce_fill(fill: Any) -> Gradient | BackgroundImage | np.ndarray:
    if isinstance(fill, (Gradient, BackgroundImage)):
        return fill
    if isinstance(fill, str):
        g = parse_gradient(fill)
        if g is not None:
            return g
        bg = parse_background_image(fill)
        if bg is not None:
            return bg
        return parse_css_color(fill)
    return parse_css_color(fill)


def _interpolate_same_gradients(g1: Gradient, g2: Gradient, alpha: float) -> Gradient | None:
    """
    If `g1` and `g2` are the same Gradient class, return a smoothly interpolated
    single `Gradient` (resampling stops to common count if needed).
    """
    if type(g1) is not type(g2):
        return None
    p1, c1 = _normalize_stops(g1.stops)
    p2, c2 = _normalize_stops(g2.stops)
    # Resample both to max(len(p1), len(p2)) evenly-indexed stops (capped at MAX_STOPS)
    n = min(max(len(p1), len(p2)), MAX_STOPS)
    if len(p1) != n:
        grid = np.linspace(p1[0], p1[-1], n)
        c1 = np.column_stack([np.interp(grid, p1, c1[:, ch]) for ch in range(4)])
        p1 = grid
    if len(p2) != n:
        grid = np.linspace(p2[0], p2[-1], n)
        c2 = np.column_stack([np.interp(grid, p2, c2[:, ch]) for ch in range(4)])
        p2 = grid

    p_mix = (1.0 - alpha) * p1 + alpha * p2
    c_mix = np.clip((1.0 - alpha) * c1 + alpha * c2, 0.0, 1.0)
    stops = [ColorStop(c_mix[i], float(p_mix[i])) for i in range(n)]
    rep = g2.repeating if alpha >= 0.5 else g1.repeating

    if isinstance(g1, LinearGradient) and isinstance(g2, LinearGradient):
        ang = g1.angle + (g2.angle - g1.angle) * alpha
        return LinearGradient(stops=stops, angle=ang, repeating=rep)
    if isinstance(g1, RadialGradient) and isinstance(g2, RadialGradient):
        cx = g1.center[0] + (g2.center[0] - g1.center[0]) * alpha
        cy = g1.center[1] + (g2.center[1] - g1.center[1]) * alpha
        rad = None
        if g1.radius is not None and g2.radius is not None:
            rad = (
                g1.radius[0] + (g2.radius[0] - g1.radius[0]) * alpha,
                g1.radius[1] + (g2.radius[1] - g1.radius[1]) * alpha,
            )
        return RadialGradient(
            stops=stops,
            shape=g2.shape if alpha >= 0.5 else g1.shape,
            center=(cx, cy),
            radius=rad,
            repeating=rep,
        )
    if isinstance(g1, ConicGradient) and isinstance(g2, ConicGradient):
        ang = g1.from_angle + (g2.from_angle - g1.from_angle) * alpha
        cx = g1.center[0] + (g2.center[0] - g1.center[0]) * alpha
        cy = g1.center[1] + (g2.center[1] - g1.center[1]) * alpha
        return ConicGradient(stops=stops, from_angle=ang, center=(cx, cy), repeating=rep)
    return None


def _load_image_rgba(source: str) -> tuple[np.ndarray, float]:
    """Load an image file into a uint8 RGBA array and return `(rgba, aspect_ratio)`."""
    from PIL import Image
    from manimlib.utils.images import get_full_raster_image_path

    try:
        path = get_full_raster_image_path(source)
    except Exception:
        path = source
    img = Image.open(path).convert("RGBA")
    arr = np.asarray(img, dtype=np.uint8)
    h, w = arr.shape[:2]
    return arr, float(w) / max(float(h), 1.0)


# =====================================================================
# ShaderFill PostProcessEffect
# =====================================================================

class ShaderFill(PostProcessEffect):
    """
    GPU-accelerated shader fill for `VMobject`s and layout boxes.

    Supports multi-stop CSS gradients (`LinearGradient`, `RadialGradient`,
    `ConicGradient`), `BackgroundImage` textures, and smooth real-time GPU
    interpolation (`fill_b` + `mix_alpha`) between any two fills.
    """

    name = "ShaderFill"
    is_group_effect = True
    needs_bg = False
    # Run BEFORE shadows/blur/bloom so DropShadow/Glow see the gradient/image colors!
    order = PostProcessEffect.STAGE_MASK + 5

    def __init__(
        self,
        fill: Gradient | BackgroundImage | str | Sequence[float],
        fill_b: Gradient | BackgroundImage | str | Sequence[float] | None = None,
        mix_alpha: float = 0.0,
        opacity: Opacity = 1.0,
    ):
        super().__init__(name="ShaderFill", allow_multiple=False)
        self.fill = _coerce_fill(fill)
        self.fill_b = _coerce_fill(fill_b) if fill_b is not None else None
        self.mix_alpha = float(mix_alpha)
        self.opacity = float(opacity)
        self._initialized = False
        self._tex_cache: dict[str, tuple[Any, Any, float]] = {}
        self._bound_keys: tuple[str | None, str | None] = (None, None)

    def is_active(self, processor: Any) -> bool:
        return self.opacity > 1e-4

    def _create_1x1_texture(self, device: Any, queue: Any) -> tuple[Any, Any, float]:
        tex = device.create_texture(
            size=(1, 1, 1),
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        px = np.array([[[255, 255, 255, 255]]], dtype=np.uint8)
        queue.write_texture(
            {"texture": tex},
            px,
            {"bytes_per_row": 4, "rows_per_image": 1},
            (1, 1, 1),
        )
        return tex, tex.create_view(), 1.0

    def _get_image_texture(self, processor: Any, fill: Any) -> tuple[str, Any, float]:
        if not isinstance(fill, BackgroundImage):
            return ("__dummy__", self._dummy_view, 1.0)
        key = fill.source
        if key not in self._tex_cache:
            arr, aspect = _load_image_rgba(key)
            h, w = arr.shape[:2]
            tex = processor.device.create_texture(
                size=(w, h, 1),
                format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
            )
            processor.queue.write_texture(
                {"texture": tex},
                np.ascontiguousarray(arr),
                {"bytes_per_row": w * 4, "rows_per_image": h},
                (w, h, 1),
            )
            self._tex_cache[key] = (tex, tex.create_view(), aspect)
        _, view, aspect = self._tex_cache[key]
        return (key, view, aspect)

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        # Total uniform size: 4 (bbox) + 4 (blend) + 52 (slot_a) + 52 (slot_b) = 112 floats = 448 bytes
        self._uniform_bytes = 448
        self.uniform_layout = device.create_bind_group_layout(entries=[
            {
                "binding": 0,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "buffer": {"type": wgpu.BufferBindingType.uniform},
            },
            {
                "binding": 1,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "texture": {"sample_type": wgpu.TextureSampleType.float},
            },
            {
                "binding": 2,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "texture": {"sample_type": wgpu.TextureSampleType.float},
            },
            {
                "binding": 3,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "sampler": {"type": wgpu.SamplerBindingType.filtering},
            },
        ])
        self.buf = device.create_buffer(
            size=self._uniform_bytes,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.img_sampler = device.create_sampler(
            mag_filter=wgpu.FilterMode.linear,
            min_filter=wgpu.FilterMode.linear,
            address_mode_u=wgpu.AddressMode.clamp_to_edge,
            address_mode_v=wgpu.AddressMode.clamp_to_edge,
        )
        self._dummy_tex, self._dummy_view, _ = self._create_1x1_texture(device, processor.queue)
        self.bg_uniform = None
        self._bound_keys = (None, None)
        self.pipeline = processor.create_fullscreen_pipeline(
            CSS_FILL_WGSL,
            [processor.single_tex_layout, self.uniform_layout],
            blend=PREMULTIPLIED_ADDITIVE_BLEND,
        )
        self._initialized = True

    def _ensure_bind_group(self, processor: Any, key_a: str, view_a: Any, key_b: str, view_b: Any) -> None:
        keys = (key_a, key_b)
        if self.bg_uniform is None or self._bound_keys != keys:
            self.bg_uniform = processor.device.create_bind_group(
                layout=self.uniform_layout,
                entries=[
                    {"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": self._uniform_bytes}},
                    {"binding": 1, "resource": view_a},
                    {"binding": 2, "resource": view_b},
                    {"binding": 3, "resource": self.img_sampler},
                ],
            )
            self._bound_keys = keys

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

        pw = max(float(processor.width), 1.0)
        ph = max(float(processor.height), 1.0)
        if self.mobject is not None:
            sx, sy, sw, sh = processor.get_scissor_rect(self.mobject, padding=0)
        elif scissor is not None:
            sx, sy, sw, sh = scissor
        else:
            sx, sy, sw, sh = 0, 0, int(pw), int(ph)

        u0 = sx / pw
        v0 = sy / ph
        u1 = (sx + sw) / pw
        v1 = (sy + sh) / ph
        box_aspect = float(sw) / max(float(sh), 1.0)

        key_a, view_a, asp_a = self._get_image_texture(processor, self.fill)
        key_b, view_b, asp_b = self._get_image_texture(processor, self.fill_b)
        self._ensure_bind_group(processor, key_a, view_a, key_b, view_b)

        slot_a = _pack_slot(self.fill, box_aspect=box_aspect, img_aspect=asp_a)
        slot_a[8] *= self.opacity
        has_b = 1.0 if (self.fill_b is not None and self.mix_alpha > 1e-5) else 0.0
        slot_b = _pack_slot(self.fill_b, box_aspect=box_aspect, img_aspect=asp_b) if has_b > 0.5 else np.zeros(52, dtype=np.float32)
        if has_b > 0.5:
            slot_b[8] *= self.opacity

        data = np.empty(112, dtype=np.float32)
        data[0:4] = [u0, v0, u1, v1]
        data[4:8] = [float(np.clip(self.mix_alpha, 0.0, 1.0)), has_b, pw, ph]
        data[8:60] = slot_a
        data[60:112] = slot_b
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

    def set_interpolated(self, fill1: Any, fill2: Any, alpha: float, opacity1: float = 1.0, opacity2: float = 1.0) -> None:
        """Update this `ShaderFill` in-place to represent `lerp(fill1, fill2, alpha)`."""
        f1 = _coerce_fill(fill1)
        f2 = _coerce_fill(fill2)
        self.opacity = float((1.0 - alpha) * opacity1 + alpha * opacity2)

        if isinstance(f1, Gradient) and isinstance(f2, Gradient):
            blended = _interpolate_same_gradients(f1, f2, alpha)
            if blended is not None:
                self.fill = blended
                self.fill_b = None
                self.mix_alpha = 0.0
                return

        self.fill = f1
        self.fill_b = f2
        self.mix_alpha = float(alpha)

    def copy(self) -> ShaderFill:
        return ShaderFill(
            fill=self.fill,
            fill_b=self.fill_b,
            mix_alpha=self.mix_alpha,
            opacity=self.opacity,
        )

    def __deepcopy__(self, memo: dict) -> ShaderFill:
        return self.copy()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAADGElEQVR42u3avU/yQBgA8GsBFYI6WBNcGFiQxA8ErcCggzFhgEQGw+SixAHiwgQyOUAcdFMHoizgYqKLDjiwgnTgwxDlf4BFBwcwxoHkjXnfUHvXe1s0zzOV9rnL0x+0vd7BOJ1OBNE/WCAAIAACIAACIAACIACCACAAAiAAGrTQYmWPjIzMzMzYbDaO4xBCrVbr6emp0Wh0Op1BPkmHwzE8PFwqlf4j0NLSUigU6jc3IghCOp2u1WrindhsNion/Pz8LD1Zo9Gk02mEkMfjIfgivwfiOC6VSjkcDpEcnud5nhcEIR6Pv7y8iGRms1mZOltbW1j5Xq+3t+H3+6+vrynfg3iez+fz4jpfkwuFwtzc3OBcXOPj4wcHB73teDzeuzNQA1peXj47O8PtMZPJDI5RMBj8+jGfz1MD4jju9PSUrKxMJjM2Nqa6jsVi2d3d/Wvn9PQ0HaDDw0M5xSWTSdWBrq6u/t2Zy+UYhpEL5HK57Ha7nOLcbre6F5rL5ep3aHV1VS7Qzs6O/BJDoZBaOkNDQycnJ/2OHh0dGQwGciCDwbCwsCC/So/Ho9PpVAHy+XziCRsbG+RA8/PztAqlNTLEiomJif39ffGcaDQ6NTVFCETxrHAfGVTi/v5eStrt7S0h0OTkJK1aKXYlMaxWq/RkKY+RX/U2zzDM5eUl1niNZVlsoFarRatiil1JiZWVFdwm6+vr2EBY78ri0Ww2FdPR6/XHx8cEA9rR0VE8oHq9TqtoitbfRiAQIGu4ubmJB/T29latVuVXXCwWu92uMjomkykajZK1DYfDZrMZ7yZ9cXEhv+jz83PFfj53d3dymt/c3OABPTw8fDs9KB6lUunx8VEZndnZWfmdLC4uIqwZxVgsRjB78icSiYQyOizLGo3Gvb09mf3odDqtVvv+/i4VqN1uRyIRsimh7e3t19dXZYA+Pj7IZuMpzCiWy+VIJEKgo9jFpf66WLlc9nq9lUpFSl+CIKytrf0mHYQQI/Ffrj932UchIPSTFw6VA0KwNg8BQAAEQAAEQAAEQAAEAUAABEAApHp8Aj9g6SPAMxSzAAAAAElFTkSuQmCC" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


def get_shader_fill(mobject: Any) -> ShaderFill | None:
    """Return the active `ShaderFill` effect attached to `mobject`, or None."""
    effects = getattr(mobject, "_vfx_effects", None) or getattr(mobject, "vfx_effects", None)
    if not effects:
        return None
    for eff in effects:
        if isinstance(eff, ShaderFill):
            return eff
    return None


def interpolate_vmobject_shader_fills(
    target: VMobject,
    mobject1: Any,
    mobject2: Any,
    alpha: float,
) -> None:
    """
    Called from `VMobject.interpolate(...)` to smoothly interpolate GPU shader fills
    (gradients and/or background images) between `mobject1` and `mobject2`.
    """
    sf1 = get_shader_fill(mobject1)
    sf2 = get_shader_fill(mobject2)
    if sf1 is None and sf2 is None:
        return

    # At endpoints, clean up if the endpoint has no ShaderFill (plain solid VMobject)
    if alpha <= 0.0 and sf1 is None:
        if hasattr(target, "remove_vfx"):
            target.remove_vfx("ShaderFill")
        return
    if alpha >= 1.0 and sf2 is None:
        if hasattr(target, "remove_vfx"):
            target.remove_vfx("ShaderFill")
        return

    fill1 = sf1.fill if sf1 is not None else mobject1.uniforms.get("fill_rgba", np.array([1.0, 1.0, 1.0, 1.0]))
    op1 = sf1.opacity if sf1 is not None else 1.0
    fill2 = sf2.fill if sf2 is not None else mobject2.uniforms.get("fill_rgba", np.array([1.0, 1.0, 1.0, 1.0]))
    op2 = sf2.opacity if sf2 is not None else 1.0

    # Ensure target has a visible stencil fill so ShaderFill can paint its interior
    if hasattr(target, "uniforms") and "fill_rgba" in target.uniforms:
        if max(float(target.uniforms["fill_rgba"][3]), float(target.uniforms["fill_rgba_end"][3])) < 1e-4:
            target.set_fill(opacity=1.0, recurse=False)

    existing = get_shader_fill(target)
    if existing is None:
        sf = ShaderFill(fill1)
        sf.set_interpolated(fill1, fill2, alpha, op1, op2)
        target.add_vfx(sf)
    else:
        existing.set_interpolated(fill1, fill2, alpha, op1, op2)
