"""
Cinematic WebGPU post-processing VFXs for ManimGL:

- `ColorGrading`: Filmic exposure, contrast, saturation, vibrance, temperature, tint,
  gamma, lift/gain, and ACES / Reinhard tone mapping (+ cinematic presets).
- `AnamorphicLensFlare`: Horizontal anamorphic streak from bright highlights.
- `Halation`: Classic 35mm film halation (warm red-orange edge bloom).
- `Letterbox`: Animatable cinematic aspect-ratio bars (e.g. 2.39:1 Cinemascope).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import wgpu

from manimlib.utils.vfx_presets import (
    PREMULTIPLIED_ADDITIVE_BLEND,
    PostProcessEffect,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Literal, RGBColor, Range

# =====================================================================
# 1. ColorGrading (Filmic Color Grading + ACES / Reinhard Tone Mapping)
# =====================================================================

COLOR_GRADING_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct ColorGradingParams {
    // exposure, contrast, saturation, vibrance
    basic: vec4f,
    // temperature (-1..1), tint (-1..1), gamma, tone_map_mode (0=none, 1=aces, 2=reinhard)
    balance: vec4f,
    // lift rgb + pad
    lift: vec4f,
    // gain rgb + intensity (0..1)
    gain: vec4f,
};
@group(1) @binding(0) var<uniform> params: ColorGradingParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

fn aces_tonemap(x: vec3f) -> vec3f {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn reinhard_tonemap(x: vec3f) -> vec3f {
    return x / (vec3f(1.0) + x);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let src = textureSample(in_tex, in_smp, in.uv);
    let alpha = src.a;
    if (alpha <= 1e-5) {
        return vec4f(0.0);
    }
    // Unpremultiply for accurate color math
    let orig = src.rgb / alpha;
    var col = orig;

    // Exposure (in EV stops)
    col = col * exp2(params.basic.x);

    // Lift & Gain
    col = col * params.gain.rgb + params.lift.rgb;

    // Temperature (warm/cool) & Tint (green/magenta)
    let temp = params.balance.x;
    let tint = params.balance.y;
    col.r += temp * 0.12 + tint * 0.06;
    col.g -= tint * 0.08;
    col.b -= temp * 0.12 - tint * 0.06;

    // Contrast around mid-grey 0.5
    col = (col - vec3f(0.5)) * params.basic.y + vec3f(0.5);

    // Saturation & Vibrance
    let luma = dot(col, vec3f(0.2126, 0.7152, 0.0722));
    let sat = params.basic.z;
    let vib = params.basic.w;
    let max_c = max(col.r, max(col.g, col.b));
    let min_c = min(col.r, min(col.g, col.b));
    let chroma = max_c - min_c;
    let eff_sat = sat + vib * (1.0 - clamp(chroma, 0.0, 1.0));
    col = mix(vec3f(luma), col, eff_sat);

    // Gamma
    col = max(col, vec3f(0.0));
    let inv_gamma = 1.0 / max(params.balance.z, 0.05);
    col = pow(col, vec3f(inv_gamma));

    // Tone mapping
    let tm = params.balance.w;
    if (tm > 1.5) {
        col = reinhard_tonemap(col);
    } else if (tm > 0.5) {
        col = aces_tonemap(col);
    }

    col = clamp(col, vec3f(0.0), vec3f(1.0));
    let blended = mix(orig, col, clamp(params.gain.w, 0.0, 1.0));
    return vec4f(blended * alpha, alpha);
}
"""


class ColorGrading(PostProcessEffect):


    editor_category = 'Color & Film'
    """Filmic color grading and tone mapping post-processing pass."""

    name = "ColorGrading"
    is_group_effect = True
    needs_bg = False
    order = PostProcessEffect.STAGE_FILTER + 5

    _TONE_MAP_MODES = {"none": 0.0, "aces": 1.0, "reinhard": 2.0}

    def __init__(
        self,
        exposure: Annotated[float, Range(-3.0, 3.0, 0.05)] = 0.0,
        contrast: Annotated[float, Range(0.0, 2.5, 0.05)] = 1.0,
        saturation: Annotated[float, Range(0.0, 2.5, 0.05)] = 1.0,
        vibrance: Annotated[float, Range(-1.0, 1.0, 0.05)] = 0.0,
        temperature: Annotated[float, Range(-1.0, 1.0, 0.05)] = 0.0,
        tint: Annotated[float, Range(-1.0, 1.0, 0.05)] = 0.0,
        gamma: Annotated[float, Range(0.2, 3.0, 0.05)] = 1.0,
        lift: Sequence[float] = (0.0, 0.0, 0.0),
        gain: Sequence[float] = (1.0, 1.0, 1.0),
        tone_mapping: Literal["none", "aces", "reinhard"] = "none",
        intensity: Annotated[float, Range(0.0, 1.0, 0.05)] = 1.0,
    ):
        super().__init__(name="ColorGrading", allow_multiple=False)
        self.exposure = float(exposure)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.vibrance = float(vibrance)
        self.temperature = float(temperature)
        self.tint = float(tint)
        self.gamma = float(gamma)
        self.lift = tuple(float(x) for x in lift[:3])
        self.gain = tuple(float(x) for x in gain[:3])
        self.tone_mapping = str(tone_mapping).lower()
        self.intensity = float(intensity)
        self._initialized = False

    @classmethod
    def cinematic(cls, intensity: float = 1.0) -> ColorGrading:
        return cls(
            exposure=0.08,
            contrast=1.14,
            saturation=1.06,
            vibrance=0.15,
            temperature=0.06,
            lift=(0.0, 0.005, 0.015),
            gain=(1.03, 1.0, 0.96),
            tone_mapping="aces",
            intensity=intensity,
        )

    @classmethod
    def teal_orange(cls, intensity: float = 1.0) -> ColorGrading:
        return cls(
            contrast=1.18,
            saturation=1.12,
            temperature=0.22,
            tint=-0.05,
            lift=(-0.02, 0.02, 0.045),
            gain=(1.08, 1.01, 0.90),
            tone_mapping="aces",
            intensity=intensity,
        )

    @classmethod
    def noir(cls, intensity: float = 1.0) -> ColorGrading:
        return cls(
            exposure=-0.05,
            contrast=1.35,
            saturation=0.0,
            gamma=0.92,
            tone_mapping="aces",
            intensity=intensity,
        )

    @classmethod
    def vintage(cls, intensity: float = 1.0) -> ColorGrading:
        return cls(
            contrast=0.92,
            saturation=0.82,
            temperature=0.28,
            tint=0.08,
            lift=(0.03, 0.025, 0.015),
            gain=(1.02, 0.98, 0.88),
            intensity=intensity,
        )

    def is_active(self, processor: Any) -> bool:
        return self.intensity > 1e-4

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(
            size=64,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 64}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            COLOR_GRADING_WGSL,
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

        tm = self._TONE_MAP_MODES.get(self.tone_mapping, 0.0)
        data = np.array([
            self.exposure, self.contrast, self.saturation, self.vibrance,
            self.temperature, self.tint, self.gamma, tm,
            self.lift[0], self.lift[1], self.lift[2], 0.0,
            self.gain[0], self.gain[1], self.gain[2], self.intensity,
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

    def copy(self) -> ColorGrading:
        return ColorGrading(
            exposure=self.exposure,
            contrast=self.contrast,
            saturation=self.saturation,
            vibrance=self.vibrance,
            temperature=self.temperature,
            tint=self.tint,
            gamma=self.gamma,
            lift=self.lift,
            gain=self.gain,
            tone_mapping=self.tone_mapping,
            intensity=self.intensity,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAD7ElEQVR42u3aWUwTQRgA4JntttvCLm3dggVLsRyFAiZqPR48YoxGjUYx0QeNTQjGaHyREA9CPFA08Yg++GA0HiGU6AOJoPFKPOKDDxpREyMWxFIVog20ID2QdkvXB2OCYssedVvN/E/bzuz036+dnZ2ZQqvVClDEDgwRICAEhIAQEAJCQAgIAaFAQAgIASGgVAucV21CqTQWW4xFZg2tY1l2yOPt6+780OVgwuFUvshZpIqA8Kl/5C8CmWfOrrBVftEXOP0hNzPWG2UBAHIMZq3AF1AE3dvZ1tTo7HgdvxGLZSQhF+xwpHGvLIPgfEE2AGDRa1eYZRMPpKF12+sOvlAbW4Nh4AmOLwpH2f5Rpn+UAUpDYU1Dhcd54Vh9wOeL05rd7hCpY7NZeNVfoSF/HKyZQl33+hJ8DzLPtG4+19yK6z8GJ+lEPYHQLZWh6nKLyVKeOp1LLcMOGbN+HO8z6HRyWSKBimfNmbf7yH23j+PvMsqCu5+Hlxw4abKUpQjQRp16/MvbpXkJA9LQuqW1R595g3xbfDIQWHvkTDpFJV0nX6nYptf+/q2riMQA7dhf/9DtE5bZvS/D2+oOJR3oWrFh4ptN5mlQPFDx7DnPKQMrNLMoCzqzipLb0eZTqlhFi9XpYoHW2yo/BUU92jgDoXW2ymTpKDB4Nj87VunJ6VPTZJhwIKUqrTfTJD5Ln6kMl8uTArRaS8avsE5LCQeaXlrmDITEZ9ntD+UWmqXXoXFZrSEzfp3qaXS2AhcIZDSX+Jgx8YkOhSOGZADdKeM0lrdZjAKBtFPoSJQVn2gkCrQ6ncQ6ZpWCe+UZ6UohQBBC8G8GBMBuNnCvf6kwBxMANOj14FgCjHAMDHk8UgItykjje8oyDckb6NO7zgz+c5Y/dFUF3vf+nWQ6Kgw7ZdLzPashL4uKO+T/oezD244CkhCfcRFF9EoIVEELnNxs+HW+NjnQ6LeR3AGX+IwzXB0RhpFGR6/Aq3NoYefu0GuNhJzfk3SrvdGYrhCTcQFJ3LA3SvbzucFtzI4VLSW5/IC6XrbP9fcJvlFjEJT0d7scHdLolHMYrScNK6nit6J4/mj9pnPNDwRN6Fdmqy9WHQZS7TqQGLarxy2yHTmEOISRCWuyMYG+ej2Pju/fc+LMKQe/z16YSd48WBP0+6UBigIgbDU+ASuKXa/aT++rWa7PgJx71qoc9eOGvZJ1ruTvi3W9ar+6c8v6iDtvsnt2Pkms+dZ3ZetGl+MN+I8CcvyX6/htn2FmjPm57aNR4EWpve0jERCYsHEIABgc8PwTG4fSAQG0N48CASEgBISAEBACQkAICAUCQkAICAElPb4DbhYpNRGH2bIAAAAASUVORK5CYII=" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


# =====================================================================
# 2. AnamorphicLensFlare (Horizontal Anamorphic Highlight Streak)
# =====================================================================

LENS_FLARE_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct FlareParams {
    // threshold, intensity, streak_length (in UV 0..1), cos_angle
    p0: vec4f,
    // sin_angle, resolution.x, resolution.y, samples
    p1: vec4f,
    // tint rgba
    tint: vec4f,
};
@group(1) @binding(0) var<uniform> params: FlareParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let base = textureSample(in_tex, in_smp, in.uv);
    let threshold = params.p0.x;
    let intensity = params.p0.y;
    let length_uv = params.p0.z;
    let dir = vec2f(params.p0.w, params.p1.x);
    let n = clamp(i32(params.p1.w), 4, 32);

    var flare = vec3f(0.0);
    var weight_sum = 0.0;
    for (var i = 1; i <= n; i = i + 1) {
        let frac = f32(i) / f32(n);
        let offset = dir * (frac * length_uv);
        let w = exp(-frac * 3.0);

        let s1 = textureSample(in_tex, in_smp, clamp(in.uv + offset, vec2f(0.0), vec2f(1.0))).rgb;
        let s2 = textureSample(in_tex, in_smp, clamp(in.uv - offset, vec2f(0.0), vec2f(1.0))).rgb;
        let l1 = max(dot(s1, vec3f(0.2126, 0.7152, 0.0722)) - threshold, 0.0);
        let l2 = max(dot(s2, vec3f(0.2126, 0.7152, 0.0722)) - threshold, 0.0);

        flare += (s1 * l1 + s2 * l2) * w;
        weight_sum += 2.0 * w;
    }
    let streak = (flare / max(weight_sum, 1e-5)) * params.tint.rgb * intensity;
    return vec4f(base.rgb + streak, base.a);
}
"""


class AnamorphicLensFlare(PostProcessEffect):


    editor_category = 'Bloom & Light'
    """Cinematic horizontal anamorphic lens streak on bright highlights."""

    name = "AnamorphicLensFlare"
    is_group_effect = True
    needs_bg = False
    order = PostProcessEffect.STAGE_BLOOM + 2

    def __init__(
        self,
        threshold: Annotated[float, Range(0.0, 1.0, 0.02)] = 0.75,
        intensity: Annotated[float, Range(0.0, 5.0, 0.05)] = 1.4,
        streak_length: Annotated[float, Range(0.02, 1.0, 0.02)] = 0.28,
        tint: RGBColor = (0.55, 0.78, 1.0),
        angle: Annotated[float, Range(-3.14, 3.14, 0.05)] = 0.0,
        samples: Annotated[int, Range(4, 32, 1)] = 20,
    ):
        super().__init__(name="AnamorphicLensFlare", allow_multiple=False)
        self.threshold = float(threshold)
        self.intensity = float(intensity)
        self.streak_length = float(streak_length)
        self.tint = tint
        self.angle = float(angle)
        self.samples = int(samples)
        self._initialized = False

    def is_active(self, processor: Any) -> bool:
        return self.intensity > 1e-4

    def _get_tint(self) -> tuple[float, float, float, float]:
        if isinstance(self.tint, str):
            from manimlib.utils.color import color_to_rgba
            return tuple(color_to_rgba(self.tint))
        arr = list(self.tint)
        while len(arr) < 4:
            arr.append(1.0)
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(
            size=48,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 48}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            LENS_FLARE_WGSL,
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
        tr, tg, tb, ta = self._get_tint()
        data = np.array([
            self.threshold, self.intensity, self.streak_length, float(np.cos(self.angle)),
            float(np.sin(self.angle)), float(processor.width), float(processor.height), float(self.samples),
            tr, tg, tb, ta,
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

    def copy(self) -> AnamorphicLensFlare:
        return AnamorphicLensFlare(
            threshold=self.threshold,
            intensity=self.intensity,
            streak_length=self.streak_length,
            tint=self.tint,
            angle=self.angle,
            samples=self.samples,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAFBElEQVR42u2aXUwcVRSAz5kd9of9Ybe70AWWpUBZ2GKTtlR9aKqJ0ZhGrZLIg8aa+tPYGGNi0wbTKCVQE7HqQx+aGv9a2+hDG4umpg9qjA8m/tSa1NCFIlALsRvZBdkFKvszx4eZ2T92Yf+YxeSelz1z59zJ3G/uOefecxfb29uBSWbhGAIGiAFigBggBogBYoAYICYMEAPEADFAa034nKw1Wq2zxe1sdpmtNiKa8fknR4ZuDHvCodBaHuRWg06D+GNwoYiAEIBkFYHItWXbY08/c2t942hw0RuOThAAQBlC1YP8DqPGOjk8cPrj0cGronGahwAAgNu9UJQBezzl2RurEE42VQPAzqvjIaJiAYo/yLzO+sLh7l/NzoH5EPjnpYEjIEAEwR8J+2fCoK9t7errnB59742euWCAQ0AOAAg54DhRB04FFjscP+YpkM7Lh9ymKRCiAAAkgCAACbJO0ouTEP9Mu8wGjgMCeMRm/NwXiA+Pco5BmKBKumtL+5Mnzl7g7X/OhwAw1o4Y1wEREMfmFi/qHM9+eK7RvTnlIZJ9KaRCxR1xVol6l8NmK1MVEqQTXIMIAFq2br/rYO/X3gChCI+ASNKI4t9IVBAEgkt/zd77en+Du01qF7kgEFFJEHXaKhIvv9pUnx+glLlDAGC22u579ehPok+l2MR1TGCE4uUPU3O7e9/VG01JjCSMikJq1Kr32S0pjS06TR6AEtxRnhf7X+v51huIzS2K2SS5b0pH6fLSrdl9h7vj7ZQmtCkgn7U4ljZ+4qrFwtdBLdu2/2J05D0aIhiqapYcrURyt0mX6dY9FfpCAXXs2XtzvqClzejc4qN79paKjprD4w3Vme6+tWG9XsXlAUiaelpd+URlw8pd0walBC3Q0MaXlZUkiz1kMSxvsNtizD+LbdjUNjq3mIUjpdXj2khwsW6jS3Y65aKPlVd1OSqXt3ml1lqt5vN0MaerNRCOFv6iM6GIQwakpFxsyyqXD7ideQKyrLNGhCJ88IgAFptNYTounTp74816bT6ASrXqLVwQ4LTLkb39BxtruDwATft9PFcERjwHMz6fkoB2mspz7XK/2ZAzoJvXh0y571nSuKqan/zjumJ0tBzX32DPtVdffZVx2ZSfJs3fuDbYZNAUnuabjZoJGZACbtthNebX8fHk/drKaf7f2wt1U+OFp3nT+GAkHFYmzdvV/Es11vz67rdbnJqy3FbSF86ccurVhbxxk0HzxZlTivnX+exydiY511qXG6DhK5fvDE7m7RWI0Pr3yLhnUBk6d2SRrVeUdoNumYpiaoEVAE4e7XnixNlvxA09ihVEkoNMzD65o+xiu6or3n++N6GcFtvQ42qcOhg47uCYV6ooCgkVBIpXGSg5ACytKJYh8oiRJaGAl0fBkVi5BEBORUL0H7/vu/7uQ2++fczjlcIsIgmCjALl+gbKA5f0HZWGL48cmA8GEnHLvYofiQQAsRqfqeSaJaAV6kFEAsRqhUJUHM3QlZ/f6TrwgN2EBEQCCQSIQHLEjU0Z+ZdD2lVT8X1f1/i1wSQ6BIhIitaCVuVcLE3ZbPi3y5+++FRHxFuvV0slV0hXciVqNGgevj350XOdY57fUx6i8Ga1yKvzDP9yXe7YZzYcDcvHPmY137y2j31WCRCseHAIANNTvv/FwaFygICdzTNhgBggBogBYoAYIAaIAWLCADFADBADVHL5D54e6CGhp2eNAAAAAElFTkSuQmCC" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


# =====================================================================
# 3. Halation (35mm Film Red-Orange Highlight Bleed)
# =====================================================================

HALATION_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct HalationParams {
    // threshold, intensity, radius_px, _pad
    p0: vec4f,
    // resolution.xy, _pad.xy
    p1: vec4f,
    // tint rgba
    tint: vec4f,
};
@group(1) @binding(0) var<uniform> params: HalationParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let base = textureSample(in_tex, in_smp, in.uv);
    let threshold = params.p0.x;
    let intensity = params.p0.y;
    let radius_uv = params.p0.z / max(params.p1.xy, vec2f(1.0));

    var accum = vec3f(0.0);
    var total = 0.0;
    let dirs = array<vec2f, 12>(
        vec2f(1.0, 0.0), vec2f(-1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, -1.0),
        vec2f(0.866, 0.5), vec2f(-0.866, 0.5), vec2f(0.866, -0.5), vec2f(-0.866, -0.5),
        vec2f(0.5, 0.866), vec2f(-0.5, 0.866), vec2f(0.5, -0.866), vec2f(-0.5, -0.866)
    );
    for (var ring = 1; ring <= 3; ring = ring + 1) {
        let frac = f32(ring) / 3.0;
        let w = exp(-frac * 2.2);
        for (var i = 0; i < 12; i = i + 1) {
            let suv = clamp(in.uv + dirs[i] * radius_uv * frac, vec2f(0.0), vec2f(1.0));
            let s = textureSample(in_tex, in_smp, suv).rgb;
            let lum = dot(s, vec3f(0.2126, 0.7152, 0.0722));
            let excess = max(lum - threshold, 0.0);
            accum += s * excess * w;
            total += w;
        }
    }
    let halo = (accum / max(total, 1e-5)) * params.tint.rgb * intensity;
    return vec4f(base.rgb + halo, base.a);
}
"""


class Halation(PostProcessEffect):


    editor_category = 'Bloom & Light'
    """35mm film halation: warm red-orange bloom bleeding around bright highlights."""

    name = "Halation"
    is_group_effect = True
    needs_bg = False
    order = PostProcessEffect.STAGE_BLOOM + 1

    def __init__(
        self,
        threshold: Annotated[float, Range(0.0, 1.0, 0.02)] = 0.7,
        intensity: Annotated[float, Range(0.0, 5.0, 0.05)] = 1.2,
        radius: Annotated[float, Range(0.0, 64.0, 1.0)] = 14.0,
        tint: RGBColor = (1.0, 0.24, 0.08),
    ):
        super().__init__(name="Halation", allow_multiple=False)
        self.threshold = float(threshold)
        self.intensity = float(intensity)
        self.radius = float(radius)
        self.tint = tint
        self._initialized = False

    def is_active(self, processor: Any) -> bool:
        return self.intensity > 1e-4

    def _get_tint(self) -> tuple[float, float, float, float]:
        if isinstance(self.tint, str):
            from manimlib.utils.color import color_to_rgba
            return tuple(color_to_rgba(self.tint))
        arr = list(self.tint)
        while len(arr) < 4:
            arr.append(1.0)
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(
            size=48,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 48}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            HALATION_WGSL,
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
        tr, tg, tb, ta = self._get_tint()
        data = np.array([
            self.threshold, self.intensity, self.radius, 0.0,
            float(processor.width), float(processor.height), 0.0, 0.0,
            tr, tg, tb, ta,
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

    def copy(self) -> Halation:
        return Halation(
            threshold=self.threshold,
            intensity=self.intensity,
            radius=self.radius,
            tint=self.tint,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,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" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )


# =====================================================================
# 4. Letterbox (Cinematic Aspect-Ratio Bars, e.g. 2.39:1 Cinemascope)
# =====================================================================

LETTERBOX_WGSL = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct LetterboxParams {
    // bar_fraction (0..0.5), softness, opacity, _pad
    p0: vec4f,
    // bar_color rgba
    color: vec4f,
};
@group(1) @binding(0) var<uniform> params: LetterboxParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let base = textureSample(in_tex, in_smp, in.uv);
    let bar = clamp(params.p0.x, 0.0, 0.5);
    let soft = max(params.p0.y, 1e-4);
    let opacity = clamp(params.p0.z, 0.0, 1.0);
    let dist_edge = min(in.uv.y, 1.0 - in.uv.y);
    let mask = (1.0 - smoothstep(bar - soft, bar + soft, dist_edge)) * opacity;
    let bar_rgb = params.color.rgb * params.color.a;
    let out_rgb = mix(base.rgb, bar_rgb, mask);
    let out_a = max(base.a, mask * params.color.a);
    return vec4f(out_rgb, out_a);
}
"""


class Letterbox(PostProcessEffect):


    editor_category = 'Color & Film'
    """Cinematic letterbox bars (e.g. `aspect=2.39` for Cinemascope)."""

    name = "Letterbox"
    is_group_effect = True
    needs_bg = False
    order = PostProcessEffect.STAGE_BLOOM + 10

    def __init__(
        self,
        aspect: Annotated[float, Range(1.0, 3.5, 0.05)] = 2.39,
        amount: Annotated[float, Range(0.0, 1.0, 0.05)] = 1.0,
        softness: Annotated[float, Range(0.0, 0.05, 0.001)] = 0.002,
        opacity: Annotated[float, Range(0.0, 1.0, 0.05)] = 1.0,
        color: Sequence[float] | str = (0.0, 0.0, 0.0, 1.0),
    ):
        super().__init__(name="Letterbox", allow_multiple=False)
        self.aspect = float(aspect)
        self.amount = float(amount)
        self.softness = float(softness)
        self.opacity = float(opacity)
        self.color = color
        self._initialized = False

    def is_active(self, processor: Any) -> bool:
        return self.amount > 1e-4 and self.opacity > 1e-4

    def _get_color(self) -> tuple[float, float, float, float]:
        if isinstance(self.color, str):
            from manimlib.utils.color import color_to_rgba
            return tuple(color_to_rgba(self.color))
        arr = list(self.color)
        while len(arr) < 4:
            arr.append(1.0)
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))

    def _init_gpu(self, processor: Any) -> None:
        device = processor.device
        self.uniform_layout = device.create_bind_group_layout(entries=[{
            "binding": 0,
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "buffer": {"type": wgpu.BufferBindingType.uniform},
        }])
        self.buf = device.create_buffer(
            size=32,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.bg_uniform = device.create_bind_group(
            layout=self.uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 32}}],
        )
        self.pipeline = processor.create_fullscreen_pipeline(
            LETTERBOX_WGSL,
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
        frame_aspect = float(processor.width) / max(float(processor.height), 1.0)
        if self.aspect > frame_aspect:
            target_bar = 0.5 * (1.0 - frame_aspect / self.aspect)
        else:
            target_bar = 0.0
        bar_frac = target_bar * np.clip(self.amount, 0.0, 1.0)
        cr, cg, cb, ca = self._get_color()
        data = np.array([
            bar_frac, self.softness, self.opacity, 0.0,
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

    def copy(self) -> Letterbox:
        return Letterbox(
            aspect=self.aspect,
            amount=self.amount,
            softness=self.softness,
            opacity=self.opacity,
            color=self.color,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
        '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAD5UlEQVR42u2aS0wTQRjHZ7bbbgu7tHULFizFUihUMAHr46AYYzRqNAKJHjQ2IRqj8aIhvkIQUDRRjB48GI2PEEr0YCJifCU+4sGDRtTEiAWxVoVIAy1IH0C7pevBmOCD0t2tW9D5n3Z3vpn99rf7zezMNwAgISEhISEh/aOCFosFUYgiDCFAgBAgBAgBQoCmrXBO1oRcrs8z63NNKlrDsuyg29PT1fGx086EQlP5IYtJBQHhU9/wXwRkKppXZq3o1RodvqCLGeuOsAAAKQbTVuGLKYLu7rjR1Ohofx29EbN5OC4PbLcnxW4sgeCcMR0AUPLaGWLZ+ANS0ZodVTUvlPqWQAi4A+OLQhG2b5TpG2WAXJdTWV/mdpw/Vuf3eqO0ZrPZBdKxWs2c7FepyO8H62ZQ1z3eOPdBpiLL5rPNLbj2U2CSIPrgD95S6LZeumYwF06d4FJKsFp92vfjAzqNRiqJJ6C84vkL9x657/LG+F1GWHD3y9CyQw0Gc8EUAbRRoxx/entOVtwAqWjN8oNHn3kCXFt80u9ff+R0MkUlnE62XLZdq/71rSuI+ADaWV330OXl59m93qHtVbUJB3Q1T/f7xSbTLCgcUN68+c8pHcvXswgLOtJyExtoiyjFREVLlclCAZVbKz4HBP3aOPzBUmtFoujIMHgmO32i0obZM5MkGH9AckVSd6pBuJdeQwEulSYE0Fo1Gd2gVE3xBzR7ToHDHxTuZZcvmJljEp8OjUsO6lKj2+yZRafLcJ6A9KZ8LzMm3NHBUFiXCEB3CmIay2+Y9TwBqWfQ4Qgr3NFwBKg1GpHpmBSy2I3nJsv5AIIQgukpCIDNpIvd/mJOBsYD0IDHjWNxYIRjYNDtFhNQSUoS1yorVCRnQJ/fdaRwn7P8IVRleM/7d6LRUWDYSYOWa636rDQq6pD/h7KPb9uNJCHc41yK6BYRUBnNc3Kz4ef52uSARkeGM/udwj1OcbaHGUYcOloZvieD5ld3p1atJ6Tc/qRbbI36ZJkQj40k0WprFO3zaY1tzJ5I1/IzuQHqfNm2wNfDu6PGIMjv63La28WhUxjDaD2pLKSC24riuaN1m842P+A1oV+drryw9TAQK+tAYtjuDy6B7UghxCEM/7YmOyGgrx73o+PV+06cPmnndu8lqeTNmsqAzycOoAgA/Fbj47Ci2Pmq7dSBypXaFBhzZK3JUD6u3y9acCU+L9b5qu3Kri3lYVfWZH12NkmsG+m5vG2j0/4GgP9v+8v4tM8QM8b8SPuoZHju1E77iLo/aHziEAAw0O+eFolDtIEK5eYRIAQIAUKAECAkJCQkJCQkpP9J3wBXNCkZRzxCRAAAAABJRU5ErkJggg==" x="0" y="0" width="96" height="54"/>'
        '</svg>'
    )
