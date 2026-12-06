"""
The camera moved as a film camera is: aimed at something, following it, carried along a path, and
with a depth of field.

    self.frame.look_at(dot)                                   # aimed at it, from where it stands
    self.play(self.frame.animate.look_at([2, 0, 1]))
    self.frame.follow(car, lag=0.4)                           # after it, a little behind
    self.frame.stop_following()

    self.play(CameraPath(self.frame, [
        # seconds, center, (theta, phi, gamma) in degrees, height of the frame
        (0.0, (0, 0, 0), (0, 70, 0), 8.0),
        (1.5, (2, 1, 0), (-30, 60, 0), 6.0),
        (3.0, (4, 0, 1), (-60, 75, 0), 7.0),
    ]))

    self.camera.add_vfx(DepthOfField(focus=dot, aperture=1.2))

A path goes smoothly through its keyframes, each at its own time: the center and height along a
curve which neither overshoots between keyframes nor stops at them, the orientation turned the
short way round. KeyframePath does the same for where any mobject is. These are what a recording
made in the window is turned into as code, see manimlib.scene.recording.

Following is an updater which closes a fraction of the distance every frame, a fraction worked
out from the frame's dt, so that the same frames always land in the same place, the timeline's
past and a movie included.

The depth of field blurs each pixel by how far it is from the plane in focus, as the scene's
depth buffer has it: focus is a distance from the camera, a point, or a mobject followed as it
moves; aperture, how quickly what is out of that plane goes soft; max_radius, the most it is
blurred, in pixels of a 1080p frame.
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Numbers & Camera'

import math

import numpy as np
from scipy.spatial.transform import Rotation

from manimlib.typing import editor_factory
from manimlib.animation.animation import Animation
from manimlib.constants import DEGREES, OUT, RIGHT
from manimlib.utils.rate_functions import linear
from manimlib.typing import UnsignedInt

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Example
    from manimlib.typing import Annotated, Duration, Proportion, RGBColor, Range, Vect3
    from typing import Sequence
    from manimlib.camera.camera_frame import CameraFrame
    from manimlib.mobject.mobject import Mobject


def _point(target) -> np.ndarray:
    if hasattr(target, "get_center"):
        return np.asarray(target.get_center(), dtype=float)
    return np.asarray(target, dtype=float)


# Aiming and following

def look_at(frame: CameraFrame, target, up=OUT) -> CameraFrame:
    """
    Turns the frame to look at `target`, a point or a mobject, from where its camera already
    is; that is, the camera stays put and the frame's center swings onto the line of sight,
    at the same distance as before. `up` is kept as nearly up on screen as it can be.
    """
    camera = np.asarray(frame.get_implied_camera_location(), dtype=float)
    direction = _point(target) - camera
    norm = np.linalg.norm(direction)
    if norm < 1e-9:
        return frame
    direction /= norm
    # The frame's z axis points from what is looked at back to the camera
    z_axis = -direction
    up = np.asarray(up, dtype=float)
    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 1e-6:
        # Looking straight along up: keep the frame's own x axis
        x_axis = frame.get_orientation().as_matrix()[:, 0]
        x_axis = x_axis - np.dot(x_axis, z_axis) * z_axis
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.cross(RIGHT, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    frame.set_orientation(Rotation.from_matrix(np.column_stack([x_axis, y_axis, z_axis])))
    frame.move_to(camera + direction * frame.get_focal_distance())
    return frame


def follow(frame: CameraFrame, mobject: Mobject, lag: float = 0.3, offset=(0, 0, 0)) -> CameraFrame:
    """
    Keeps the frame's center on `mobject`, plus `offset`, catching up on it with a time
    constant of `lag` seconds: none at all for 0, ever more loosely for more
    """
    stop_following(frame)
    offset = np.asarray(offset, dtype=float)

    def updater(f, dt):
        target = mobject.get_center() + offset
        alpha = 1.0 if lag <= 0 else 1.0 - math.exp(-dt / lag)
        f.shift(alpha * (target - f.get_center()))

    updater._follows = mobject
    frame.add_updater(updater)
    frame._follow_updater = updater
    return frame


def stop_following(frame: CameraFrame) -> CameraFrame:
    updater = getattr(frame, "_follow_updater", None)
    if updater is not None:
        frame.remove_updater(updater)
        frame._follow_updater = None
    return frame


# Paths through keyframes

def _hermite_tangents(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """
    Tangents for a curve through the values at their times, as Fritsch and Carlson have
    them: no overshoot between two keyframes, and no stop at one passed through, each
    coordinate on its own.
    """
    n = len(times)
    tangents = np.zeros_like(values)
    if n < 2:
        return tangents
    h = np.diff(times)
    slopes = np.diff(values, axis=0) / h[:, None]
    tangents[0] = slopes[0]
    tangents[-1] = slopes[-1]
    for i in range(1, n - 1):
        s0, s1 = slopes[i - 1], slopes[i]
        w0, w1 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
        same = s0 * s1 > 0
        tangents[i] = np.where(same, (w0 + w1) / (w0 / np.where(same, s0, 1) + w1 / np.where(same, s1, 1)), 0.0)
    return tangents


def _hermite(times, values, tangents, t: float) -> np.ndarray:
    if t <= times[0]:
        return values[0].copy()
    if t >= times[-1]:
        return values[-1].copy()
    i = int(np.searchsorted(times, t, side="right")) - 1
    h = times[i + 1] - times[i]
    s = (t - times[i]) / h
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1
    h10 = s ** 3 - 2 * s ** 2 + s
    h01 = -2 * s ** 3 + 3 * s ** 2
    h11 = s ** 3 - s ** 2
    return (
        h00 * values[i] + h10 * h * tangents[i]
        + h01 * values[i + 1] + h11 * h * tangents[i + 1]
    )


def _slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(dot)
    return (math.sin((1 - s) * theta) * q0 + math.sin(s * theta) * q1) / math.sin(theta)


def euler_to_quat(frame: CameraFrame, euler_degrees) -> np.ndarray:
    """(theta, phi, gamma) in degrees, as reorient takes them, as a quaternion"""
    angles = np.asarray(euler_degrees, dtype=float) * DEGREES
    if np.all(angles == 0):
        return np.array([0.0, 0.0, 0.0, 1.0])
    return Rotation.from_euler(frame.euler_axes, angles[::-1]).as_quat()


def quat_to_euler(frame: CameraFrame, quat) -> np.ndarray:
    """A quaternion as (theta, phi, gamma) in degrees, as reorient takes them"""
    import warnings
    quat = np.asarray(quat, dtype=float)
    if np.allclose(quat, (0, 0, 0, 1)):
        return np.zeros(3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Rotation.from_quat(quat).as_euler(frame.euler_axes)[::-1] / DEGREES


class CameraPath(Animation):
    """
    The frame carried smoothly through keyframes, each (seconds, center, orientation, height):
    the orientation as (theta, phi, gamma) in degrees, as reorient takes them, and either it
    or the height may be None, to be kept as it is. The animation runs as long as its last
    keyframe's time, keyframes being timed from its start, unless given a run_time, which
    stretches them all to fit it.
    """

    def __init__(self, frame: CameraFrame, keyframes: Annotated[Sequence, Example('[(0, ORIGIN, (0, 0, 0), 8), (2, RIGHT, (30, 50, 0), 6)]')], run_time: Duration | None = None, **kwargs):
        keyframes = sorted(keyframes, key=lambda k: k[0])
        if len(keyframes) < 2:
            raise ValueError("A path needs two keyframes at least")
        times = np.array([float(k[0]) for k in keyframes])
        times = times - times[0]
        span = times[-1] if times[-1] > 0 else 1.0
        self.times = times
        self.centers = np.array([np.asarray(k[1], dtype=float) for k in keyframes])
        self.orientations = [None if k[2] is None else np.asarray(k[2], dtype=float) for k in keyframes]
        self.heights = [None if len(k) < 4 or k[3] is None else float(k[3]) for k in keyframes]
        kwargs.setdefault("rate_func", linear)
        super().__init__(frame, run_time=run_time if run_time is not None else span, **kwargs)

    def begin(self) -> None:
        frame = self.mobject
        current_quat = np.asarray(frame.uniforms["orientation"], dtype=float)
        current_height = frame.get_height()
        quats = []
        for euler in self.orientations:
            quats.append(current_quat if euler is None else euler_to_quat(frame, euler))
        # Each turned the short way from the one before
        for i in range(1, len(quats)):
            if np.dot(quats[i - 1], quats[i]) < 0:
                quats[i] = -quats[i]
        self.quats = quats
        heights = np.array([[current_height if h is None else h] for h in self.heights])
        self.height_values = heights
        self.center_tangents = _hermite_tangents(self.times, self.centers)
        self.height_tangents = _hermite_tangents(self.times, heights)
        super().begin()

    def interpolate_mobject(self, alpha: float) -> None:
        frame = self.mobject
        t = self.rate_func(alpha) * self.times[-1]
        center = _hermite(self.times, self.centers, self.center_tangents, t)
        height = float(_hermite(self.times, self.height_values, self.height_tangents, t)[0])
        i = int(np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 2))
        h = self.times[i + 1] - self.times[i]
        s = 0.0 if h <= 0 else float(np.clip((t - self.times[i]) / h, 0, 1))
        # Eased within each stretch, so that turning does not jolt at a keyframe
        s = s * s * (3 - 2 * s)
        frame.set_orientation(Rotation.from_quat(_slerp(self.quats[i], self.quats[i + 1], s)))
        if height > 0:
            frame.set_height(height, stretch=False)
        frame.move_to(center)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3.5 20C6 11 12 18 14.5 11.5" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="2 1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="3.5" cy="20" r="1.5" fill="#94A3B8"/>'
        '<rect x="12.5" y="3" width="7" height="5.5" rx="1" fill="#58C4DD"/>'
        '<path d="M19.5 4.8L22 3.5V8L19.5 6.7Z" fill="#58C4DD"/>'
        '</svg>'
    )


class KeyframePath(Animation):
    """A mobject carried smoothly through keyframes, each (seconds, point), as CameraPath has it"""

    def __init__(self, mobject: Mobject, keyframes: Annotated[Sequence, Example('[(0, ORIGIN), (1, RIGHT * 2)]')], run_time: Duration | None = None, **kwargs):
        keyframes = sorted(keyframes, key=lambda k: k[0])
        if len(keyframes) < 2:
            raise ValueError("A path needs two keyframes at least")
        times = np.array([float(k[0]) for k in keyframes])
        self.times = times - times[0]
        self.points = np.array([np.asarray(k[1], dtype=float) for k in keyframes])
        self.tangents = _hermite_tangents(self.times, self.points)
        span = self.times[-1] if self.times[-1] > 0 else 1.0
        kwargs.setdefault("rate_func", linear)
        super().__init__(mobject, run_time=run_time if run_time is not None else span, **kwargs)

    def interpolate_mobject(self, alpha: float) -> None:
        t = self.rate_func(alpha) * self.times[-1]
        self.mobject.move_to(_hermite(self.times, self.points, self.tangents, t))

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<g opacity="0.18">'
        '<path d="M21.6 2.2Q11.8 2.2 2.0 2.2Q2.0 12.0 2.0 21.8Q11.8 21.8 21.6 21.8Q21.6 12.0 21.6 2.2Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.32">'
        '<path d="M30.1 2.2Q20.3 2.2 10.6 2.2Q10.6 12.0 10.6 21.8Q20.3 21.8 30.1 21.8Q30.1 12.0 30.1 2.2Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.55">'
        '<path d="M38.7 2.2Q28.9 2.2 19.1 2.2Q19.1 12.0 19.1 21.8Q28.9 21.8 38.7 21.8Q38.7 12.0 38.7 2.2Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<path d="M46.0 2.2Q36.2 2.2 26.4 2.2Q26.4 12.0 26.4 21.8Q36.2 21.8 46.0 21.8Q46.0 12.0 46.0 2.2Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


# Depth of field

def _depth_of_field_class():
    """Made on first use, the vfx module being heavy to import"""
    import wgpu
    from manimlib.renderer.post_process import FULLSCREEN_VERTEX_WGSL
    from manimlib.utils.vfx_presets import PostProcessEffect

    # Resolves the camera's (multisampled) hardware depth buffer to single-sample positive
    # view-space linear depth (`r16float`, far sky when cleared).
    depth_resolve_wgsl = """
const SKY_DEPTH: f32 = 10000.0;

struct DOFUniforms {
    focusDistance: f32,
    blurCoefficient: f32,
    maxBlur: f32,
    focalDistance: f32,
};

@group(0) @binding(0) var<uniform> dofUniforms: DOFUniforms;
@group(0) @binding(1) var depthTexture: DEPTH_TYPE;

fn linear_depth_of(d: f32) -> f32 {
    if (d >= 0.9999) {
        return SKY_DEPTH;
    }
    let sz = (0.5 - d) / (0.55 - d);
    return clamp((1.0 - sz) * dofUniforms.focalDistance, 1e-4, SKY_DEPTH);
}

@fragment
fn fs_main(@builtin(position) fragmentPosition: vec4f) -> @location(0) vec4f {
    let p = vec2i(fragmentPosition.xy);
    var min_depth: f32 = SKY_DEPTH;
    for (var s: i32 = 0; s < SAMPLE_COUNT; s += 1) {
        min_depth = min(min_depth, linear_depth_of(textureLoad(depthTexture, p, s)));
    }
    return vec4f(min_depth, 0.0, 0.0, 1.0);
}
"""

    # Separable 2-pass Depth of Field shader based on
    # https://tsherif.github.io/webgpu-examples/dof.html, skipping taps where an in-focus
    # foreground sample sits in front of a blurred background pixel so sharp silhouettes never
    # bleed a halo or dark rim.
    dof_wgsl = """
struct DirectionUniforms {
    sampleDirection: vec2f,
    _pad: vec2f,
};

struct ResolutionUniforms {
    resolution: vec2f,
    ppm: f32,
    _pad: f32,
};

struct DOFUniforms {
    focusDistance: f32,
    blurCoefficient: f32,
    maxBlur: f32,
    focalDistance: f32,
};

@group(0) @binding(0) var<uniform> directionUniforms: DirectionUniforms;
@group(0) @binding(1) var colorTexture: texture_2d<f32>;
@group(1) @binding(0) var<uniform> resolutionUniforms: ResolutionUniforms;
@group(1) @binding(1) var<uniform> dofUniforms: DOFUniforms;
@group(1) @binding(2) var depthTexture: texture_2d<f32>;

fn blur_radius_of(depth: f32) -> f32 {
    let deltaDepth = abs(dofUniforms.focusDistance - depth);
    let xdd = select(
        abs(dofUniforms.focusDistance + deltaDepth),
        abs(dofUniforms.focusDistance - deltaDepth),
        depth < dofUniforms.focusDistance,
    );
    return min(
        floor(dofUniforms.blurCoefficient * (deltaDepth / max(xdd, 1e-5)) * resolutionUniforms.ppm),
        dofUniforms.maxBlur,
    );
}

@fragment
fn fs_main(@builtin(position) fragmentPosition: vec4f) -> @location(0) vec4f {
    let canvasPosition = vec2i(fragmentPosition.xy);
    let depth = textureLoad(depthTexture, canvasPosition, 0).r;
    let blurRadius = blur_radius_of(depth);
    let maxCoord = vec2i(resolutionUniforms.resolution - 1.0);
    var color = vec4f(0.0);

    if (blurRadius > 1.0) {
        let halfBlur = blurRadius * 0.5;
        var count: f32 = 0.0;
        for (var i: f32 = 0.0; i <= dofUniforms.maxBlur; i += 1.0) {
            if (i > blurRadius) {
                break;
            }
            let offset = i - halfBlur;
            let sampleCoord = clamp(
                canvasPosition + vec2i((offset * directionUniforms.sampleDirection)),
                vec2i(0),
                maxCoord,
            );
            let sampleDepth = textureLoad(depthTexture, sampleCoord, 0).r;
            let sampleBlur = blur_radius_of(sampleDepth);
            if (sampleDepth >= depth - 0.05 || abs(offset) <= sampleBlur * 0.5) {
                color += textureLoad(colorTexture, sampleCoord, 0);
                count += 1.0;
            }
        }
        if (count > 0.0) {
            color /= count;
        } else {
            color = textureLoad(colorTexture, canvasPosition, 0);
        }
    } else {
        color = textureLoad(colorTexture, canvasPosition, 0);
    }

    return color;
}
"""

    ppm_divisor = 35.0
    base_blur_coeff = 0.28

    class DepthOfField(PostProcessEffect):

        editor_category = 'Cinematography'

        frame_only = True
        """See manimlib.camera.cinematography"""
        name = "DepthOfField"
        is_group_effect = True
        needs_bg = False
        order = PostProcessEffect.STAGE_BLOOM + 5
        # Applied before what is fixed in the frame is drawn, a title having no depth of its
        # own, see Renderer.draw_overlays
        spares_overlays = True

        def __init__(self, focus=None, aperture: Annotated[float, Range(0.0, 5.0, 0.05)] = 1.0, max_radius: Annotated[float, Range(1.0, 48.0, 1.0)] = 14.0):
            super().__init__(name="DepthOfField", allow_multiple=False)
            self.focus = focus
            self.aperture = float(aperture)
            self.max_radius = float(max_radius)
            self._pipelines = {}
            self._depth_bind = None
            self._depth_bind_key = None
            self._h_bind = None
            self._h_bind_key = None
            self._work = None
            self._work_size = None
            self.h_dir_buf = None
            self.v_dir_buf = None
            self.res_buf = None
            self.dof_buf = None

        def is_active(self, processor) -> bool:
            camera = getattr(processor, "camera", None)
            return camera is not None and self.aperture > 0 and self.max_radius > 0

        def focus_distance(self, camera) -> float:
            frame = camera.frame
            if self.focus is None:
                return float(frame.get_focal_distance())
            if isinstance(self.focus, (int, float)):
                return float(self.focus)
            if hasattr(self.focus, "get_value"):
                return float(self.focus.get_value())
            # A point or a mobject: its distance along the line of sight
            to_camera = frame.get_inverse_camera_rotation_matrix()[2]
            eye = frame.get_implied_camera_location()
            return float(max(np.dot(eye - _point(self.focus), to_camera), 1e-3))

        def _setup(self, processor, samples: UnsignedInt, color_format):
            device = processor.device
            u_usage = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
            if self.dof_buf is None:
                self.h_dir_buf = device.create_buffer_with_data(
                    data=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    usage=wgpu.BufferUsage.UNIFORM,
                )
                self.v_dir_buf = device.create_buffer_with_data(
                    data=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
                    usage=wgpu.BufferUsage.UNIFORM,
                )
                self.res_buf = device.create_buffer(size=16, usage=u_usage)
                self.dof_buf = device.create_buffer(size=16, usage=u_usage)

            multi = samples > 1
            depth_resolve_layout = device.create_bind_group_layout(entries=[
                {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "buffer": {"type": wgpu.BufferBindingType.uniform}},
                {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "texture": {"sample_type": wgpu.TextureSampleType.depth,
                             "view_dimension": "2d", "multisampled": multi}},
            ])
            dir_color_layout = device.create_bind_group_layout(entries=[
                {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "buffer": {"type": wgpu.BufferBindingType.uniform}},
                {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "texture": {"sample_type": wgpu.TextureSampleType.unfilterable_float,
                             "view_dimension": "2d"}},
            ])
            dof_params_layout = device.create_bind_group_layout(entries=[
                {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "buffer": {"type": wgpu.BufferBindingType.uniform}},
                {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "buffer": {"type": wgpu.BufferBindingType.uniform}},
                {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "texture": {"sample_type": wgpu.TextureSampleType.unfilterable_float,
                             "view_dimension": "2d"}},
            ])

            resolve_code = (
                depth_resolve_wgsl
                .replace("DEPTH_TYPE", "texture_depth_multisampled_2d" if multi else "texture_depth_2d")
                .replace("SAMPLE_COUNT", str(samples))
            )
            vs = {"module": processor.gpu.module(FULLSCREEN_VERTEX_WGSL), "entry_point": "vs_main"}
            tri = {"topology": wgpu.PrimitiveTopology.triangle_list}

            depth_resolve_pipeline = device.create_render_pipeline(
                layout=device.create_pipeline_layout(bind_group_layouts=[depth_resolve_layout]),
                vertex=vs,
                fragment={
                    "module": processor.gpu.module(resolve_code), "entry_point": "fs_main",
                    "targets": [{"format": wgpu.TextureFormat.r16float}],
                },
                primitive=tri,
            )
            dof_pipeline = device.create_render_pipeline(
                layout=device.create_pipeline_layout(
                    bind_group_layouts=[dir_color_layout, dof_params_layout],
                ),
                vertex=vs,
                fragment={
                    "module": processor.gpu.module(dof_wgsl), "entry_point": "fs_main",
                    "targets": [{"format": color_format}],
                },
                primitive=tri,
            )
            self._pipelines[(samples, color_format)] = (
                depth_resolve_pipeline, depth_resolve_layout,
                dof_pipeline, dir_color_layout, dof_params_layout,
            )

        def _work_views(self, processor, width: UnsignedInt, height: UnsignedInt, color_format,
                        dir_color_layout, dof_params_layout):
            key = (width, height, color_format)
            if self._work_size != key:
                device = processor.device
                usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING
                linear_depth_view = device.create_texture(
                    size=(width, height, 1), format=wgpu.TextureFormat.r16float, usage=usage,
                ).create_view()
                hblur_view = device.create_texture(
                    size=(width, height, 1), format=color_format, usage=usage,
                ).create_view()
                v_bind = device.create_bind_group(layout=dir_color_layout, entries=[
                    {"binding": 0, "resource": {"buffer": self.v_dir_buf, "offset": 0, "size": 16}},
                    {"binding": 1, "resource": hblur_view},
                ])
                dof_bind = device.create_bind_group(layout=dof_params_layout, entries=[
                    {"binding": 0, "resource": {"buffer": self.res_buf, "offset": 0, "size": 16}},
                    {"binding": 1, "resource": {"buffer": self.dof_buf, "offset": 0, "size": 16}},
                    {"binding": 2, "resource": linear_depth_view},
                ])
                ppm = math.hypot(width, height) / ppm_divisor
                device.queue.write_buffer(
                    self.res_buf, 0,
                    np.array([float(width), float(height), ppm, 0.0], dtype=np.float32),
                )
                self._work = (linear_depth_view, hblur_view, v_bind, dof_bind)
                self._work_size = key
            return self._work

        def apply(self, processor, encoder, input_view, target_view, scissor=None,
                  load_op=wgpu.LoadOp.load, **kwargs) -> None:
            camera = processor.camera
            device = processor.device
            depth_texture = camera.depth_stencil_texture
            samples = depth_texture.sample_count
            target_texture = getattr(target_view, "texture", getattr(target_view, "_texture", None))
            color_format = target_texture.format
            if (samples, color_format) not in self._pipelines:
                self._setup(processor, samples, color_format)
            (
                depth_resolve_pipeline, depth_resolve_layout,
                dof_pipeline, dir_color_layout, dof_params_layout,
            ) = self._pipelines[(samples, color_format)]

            if self._depth_bind_key is not depth_texture:
                self._depth_bind = device.create_bind_group(layout=depth_resolve_layout, entries=[
                    {"binding": 0, "resource": {"buffer": self.dof_buf, "offset": 0, "size": 16}},
                    {"binding": 1, "resource": depth_texture.create_view(
                        format=wgpu.TextureFormat.depth24plus, aspect=wgpu.TextureAspect.depth_only,
                    )},
                ])
                self._depth_bind_key = depth_texture

            h_key = (dir_color_layout, input_view)
            if self._h_bind_key != h_key:
                self._h_bind = device.create_bind_group(layout=dir_color_layout, entries=[
                    {"binding": 0, "resource": {"buffer": self.h_dir_buf, "offset": 0, "size": 16}},
                    {"binding": 1, "resource": input_view},
                ])
                self._h_bind_key = h_key

            width, height = depth_texture.size[0], depth_texture.size[1]
            max_blur = max(2.0, round(self.max_radius * height / 1080.0))
            blur_coeff = base_blur_coeff * self.aperture
            self.upload_uniforms_if_changed(processor, self.dof_buf, np.array([
                self.focus_distance(camera),
                blur_coeff,
                max_blur,
                float(camera.frame.get_focal_distance()),
            ], dtype=np.float32))

            linear_depth_view, hblur_view, v_bind, dof_bind = self._work_views(
                processor, width, height, color_format, dir_color_layout, dof_params_layout,
            )

            p = encoder.begin_render_pass(color_attachments=[{
                "view": linear_depth_view, "load_op": wgpu.LoadOp.clear,
                "store_op": wgpu.StoreOp.store, "clear_value": (0.0, 0.0, 0.0, 0.0),
            }])
            p.set_pipeline(depth_resolve_pipeline)
            p.set_bind_group(0, self._depth_bind)
            p.draw(3)
            p.end()

            p = encoder.begin_render_pass(color_attachments=[{
                "view": hblur_view, "load_op": wgpu.LoadOp.clear,
                "store_op": wgpu.StoreOp.store, "clear_value": (0.0, 0.0, 0.0, 0.0),
            }])
            p.set_pipeline(dof_pipeline)
            p.set_bind_group(0, self._h_bind)
            p.set_bind_group(1, dof_bind)
            p.draw(3)
            p.end()

            p = encoder.begin_render_pass(color_attachments=[{
                "view": target_view, "load_op": load_op,
                "store_op": wgpu.StoreOp.store, "clear_value": (0.0, 0.0, 0.0, 0.0),
            }])
            if scissor is not None:
                p.set_scissor_rect(*scissor)
            p.set_pipeline(dof_pipeline)
            p.set_bind_group(0, v_bind)
            p.set_bind_group(1, dof_bind)
            p.draw(3)
            p.end()

        def copy(self):
            return DepthOfField(self.focus, self.aperture, self.max_radius)

        def __deepcopy__(self, memo):
            return self.copy()

    return DepthOfField


_dof_class = None


@editor_factory("vfx", category="Cinematography", frame_only=True)
def DepthOfField(
    focus: Vect3 | Mobject | None = None,
    aperture: Annotated[float, Range(0.0, 5.0, 0.05)] = 1.0,
    max_radius: Annotated[float, Range(1.0, 48.0, 1.0)] = 14.0,
):
    """See the module's docstring"""
    global _dof_class
    if _dof_class is None:
        _dof_class = _depth_of_field_class()
    return _dof_class(focus=focus, aperture=aperture, max_radius=max_radius)


DepthOfField.editor_thumbnail = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
    '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAD3klEQVR42u3ZW0hTYRwA8O87O9txbmfTnXmfm1O3uWVhruilIqKoMMqIeigGYRHZSyVdpMTMDLpQDz0UREUoQhBkBVbQhR4iiiwhyjltLS+l6Ya5S7aLOz34ItnmzoUzq+//dLbvsv/5nbPvO+f7oNVqBShiB4YIEBACQkAICAEhIASEgFAgIASEgBDQXAucUW0JQRSUWDTFxnRKTQP6u8fd3+Po7+kOBYNz+SQXylIIDL70TbBoCxNc7jCWlVfadgxlFzl9wfHwZDhKAwDEGEyT4AaSUA10322+4fzwLn4nZvMPXk7Ybk9NvLIIwhcL9ACAZe9cIZrm/w5SUtSeYw1vFPltgRBwB6YXhaL0yM/wyM8wSNEU15zc6HZeOdXg93rj9NbSYueoY7OZGdVfkyafOlivIm97vDyPQaYy6/ZLrW2irL5AKH7NT/5gu1RTde2W3lI6d/5cSlx0XJsxdXxEo1aLRXwCmRYuWnyw8dGwN8H7MkqDB1/HV9Sd1ZvnzRGgrWrF9I/tFh1vQEqKWlnb9MoTYNrj81H/hsYLMpJMuo4+RbIrK/33qy4l+AGqrmt8Muxll9nDofHdR48nHeimSTPzy2ZjHuQOZCpf9JrMo9lmFqWBPdNQYLYkUWcJKY1VtFwp4wq0ybajf7ZROX44/cFKW1WydCQQXizMiVV6tiBLimHsgQipdCBDzz1Lr96Ci8VJAapQzTICVlIkeyC9pdTp5+HJuNcX1BQbhNehcFGtRh2/zv5cKluCswTSGUu84UnuiY6FIlqDSXig+/MSmsvvmrUsgdJUVCRKc080EgVplFpgHUaz+HxZChsgCCH4OwMC0GzMS7z+1eJcDDIHGvO4cYwHIxwD3z1uIYGWMZm/p2KVUs4YqK+nW8H8nWVmpEvw/l6HYDpSDJ4ryGLa6qQukxRhzIBcXe+L5AT3jA0kMfixVzCgjZSCXcPNcRv+ASg4MZE/6uKescLVFQmHhdHJluAHcil2batzVFpCzOxJuq3lhlYm4ZJxkZy403JdsNsnwTk7VtwqyWcG5Hjbsdj3hfVAjUFgHun9bO8SRqc0lYcBwSqXMltRvNxUv+1S62NWL/Rrc5RXqk4Io4NBIBdh+z4NcexHDAEOYWTGmmxMoHGP5+npukNnLpyzDzP6paUZ8nv1NQGfTxigKA3YrcbzsKLo6Ow4f6RmdbYCJnwx1+UqnzUddtk/APB/7Is5Ojta927fNPlNN9uYXSgnKiYGr+/c4up6D/6h+Pe3fQQCAjM2DgEAY57Rv2LjUDgggPbmUSAgBISAEBACQkAICAGhQEAICAEhoKTHL8fTKdBqtILxAAAAAElFTkSuQmCC" x="0" y="0" width="96" height="54"/>'
    '</svg>'
)


# Aire

def _haze_class():
    """Made on first use, the vfx module being heavy to import"""
    import wgpu
    from manimlib.utils.vfx_presets import PostProcessEffect

    shader = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct HazeParams {
    // color of the air, how thick it is per meter
    color: vec4f,
    // the frame's focal distance, how high it thins out to half, the camera's height, how far
    // out past which nothing is hazed, the sky being there
    shape: vec4f,
    // width and height of the frame, and half its width and height at the focal plane over
    // the focal distance: how far off the line of sight each side of the frame looks
    size: vec4f,
};
@group(1) @binding(0) var<uniform> params: HazeParams;
@group(1) @binding(1) var depth_tex: DEPTH_TYPE;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let size = params.size.xy;
    let px = vec2i(clamp(in.uv * size, vec2f(0.0), size - 1.0));
    let d = textureLoad(depth_tex, px, 0);
    let color = textureSampleLevel(in_tex, in_smp, in.uv, 0.0);
    if (d >= 0.9999) { return color; }
    // How far from the camera, as project_point.wgsl puts depth
    let sz = (0.5 - d) / (0.55 - d);
    // Along the line of sight, then out to the pixel's own direction: the true distance, so
    // that what is equally far is equally hazy across the frame, the sky's dome included
    let along = max((1.0 - sz) * params.shape.x, 0.0);
    let ndc = vec2f(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let off = ndc * params.size.zw;
    let distance = along * sqrt(1.0 + dot(off, off));
    if (distance > params.shape.w) { return color; }
    /*
    Light scattered by the air between here and there: more of the air's color and less of
    what is there the further it is, thinner looking down from high up, as the air is
    */
    let thickness = params.color.w * distance / (1.0 + max(params.shape.z, 0.0) / max(params.shape.y, 1.0));
    let amount = 1.0 - exp(-thickness);
    return vec4f(mix(color.rgb, params.color.rgb, amount), color.a);
}
"""

    class Haze(PostProcessEffect):

        editor_category = 'Cinematography'

        frame_only = True
        """See manimlib.camera.cinematography.Haze"""
        name = "Haze"
        is_group_effect = True
        needs_bg = False
        order = PostProcessEffect.STAGE_BLOOM + 4
        spares_overlays = True

        def __init__(self, color: RGBColor = "#c9d6e3", density: Annotated[float, Range(0.0, 0.05, 0.0005)] = 0.0012, falloff: Annotated[float, Range(1.0, 1000.0, 5.0)] = 120.0, reach: Annotated[float, Range(10.0, 20000.0, 100.0)] = 6000.0):
            super().__init__(name="Haze", allow_multiple=False)
            self.color = color
            self.density = float(density)
            self.falloff = float(falloff)
            self.reach = float(reach)
            self._pipelines = {}
            self._bind = None
            self._bind_for = None
            self.buf = None

        def is_active(self, processor) -> bool:
            return getattr(processor, "camera", None) is not None and self.density > 0

        def apply(self, processor, encoder, input_view, target_view, scissor=None,
                  load_op=wgpu.LoadOp.load, **kwargs) -> None:
            from manimlib.utils.color import color_to_rgb
            camera = processor.camera
            device = processor.device
            depth_texture = camera.depth_stencil_texture
            samples = depth_texture.sample_count
            if samples not in self._pipelines:
                if self.buf is None:
                    self.buf = device.create_buffer(size=48, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
                layout = device.create_bind_group_layout(entries=[
                    {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": {"type": wgpu.BufferBindingType.uniform}},
                    {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "texture": {"sample_type": wgpu.TextureSampleType.depth, "view_dimension": "2d", "multisampled": samples > 1}},
                ])
                code = shader.replace("DEPTH_TYPE", "texture_depth_multisampled_2d" if samples > 1 else "texture_depth_2d")
                self._pipelines[samples] = (processor.create_fullscreen_pipeline(code, [processor.single_tex_layout, layout]), layout)
            pipeline, layout = self._pipelines[samples]
            if self._bind_for is not depth_texture:
                self._bind = device.create_bind_group(layout=layout, entries=[
                    {"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": 48}},
                    {"binding": 1, "resource": depth_texture.create_view(
                        format=wgpu.TextureFormat.depth24plus, aspect=wgpu.TextureAspect.depth_only)},
                ])
                self._bind_for = depth_texture
            frame = camera.frame
            height = float(frame.get_implied_camera_location()[2])
            self.upload_uniforms_if_changed(processor, self.buf, np.array([
                *color_to_rgb(self.color), self.density,
                float(frame.get_focal_distance()), self.falloff, height, self.reach,
                float(depth_texture.size[0]), float(depth_texture.size[1]),
                float(frame.get_width() / 2 / frame.get_focal_distance()),
                float(frame.get_height() / 2 / frame.get_focal_distance()),
            ], dtype=np.float32))
            p = encoder.begin_render_pass(color_attachments=[{
                "view": target_view, "load_op": load_op, "store_op": wgpu.StoreOp.store,
                "clear_value": (0.0, 0.0, 0.0, 0.0),
            }])
            if scissor is not None:
                p.set_scissor_rect(*scissor)
            p.set_pipeline(pipeline)
            p.set_bind_group(0, processor.get_single_tex_bind_group(input_view))
            p.set_bind_group(1, self._bind)
            p.draw(3)
            p.end()

        def copy(self):
            return Haze(self.color, self.density, self.falloff, self.reach)

        def __deepcopy__(self, memo):
            return self.copy()

    return Haze


_haze_class_made = None


@editor_factory("vfx", category="Cinematography", frame_only=True)
def Haze(
    color: RGBColor = "#c9d6e3",
    density: Annotated[float, Range(0.0, 0.05, 0.0005)] = 0.0012,
    falloff: Annotated[float, Range(1.0, 1000.0, 5.0)] = 120.0,
    reach: Annotated[float, Range(10.0, 20000.0, 100.0)] = 6000.0,
):
    """
    The air between the camera and what it sees: far things fade into `color`, more the
    further and the denser it is, `density` per meter, and less seen from high up, the air
    thinning over `falloff` meters. What is past `reach`, the sky, is left as it is.

        self.camera.add_vfx(Haze(density=0.0015))
    """
    global _haze_class_made
    if _haze_class_made is None:
        _haze_class_made = _haze_class()
    return _haze_class_made(color=color, density=density, falloff=falloff, reach=reach)


Haze.editor_thumbnail = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 54">'
    '<image href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAD3klEQVR42u3ZW0hTYRwA8O87O9txbmfTnXmfm1O3uWVhruilIqKoMMqIeigGYRHZSyVdpMTMDLpQDz0UREUoQhBkBVbQhR4iiiwhyjltLS+l6Ya5S7aLOz34ItnmzoUzq+//dLbvsv/5nbPvO+f7oNVqBShiB4YIEBACQkAICAEhIASEgFAgIASEgBDQXAucUW0JQRSUWDTFxnRKTQP6u8fd3+Po7+kOBYNz+SQXylIIDL70TbBoCxNc7jCWlVfadgxlFzl9wfHwZDhKAwDEGEyT4AaSUA10322+4fzwLn4nZvMPXk7Ybk9NvLIIwhcL9ACAZe9cIZrm/w5SUtSeYw1vFPltgRBwB6YXhaL0yM/wyM8wSNEU15zc6HZeOdXg93rj9NbSYueoY7OZGdVfkyafOlivIm97vDyPQaYy6/ZLrW2irL5AKH7NT/5gu1RTde2W3lI6d/5cSlx0XJsxdXxEo1aLRXwCmRYuWnyw8dGwN8H7MkqDB1/HV9Sd1ZvnzRGgrWrF9I/tFh1vQEqKWlnb9MoTYNrj81H/hsYLMpJMuo4+RbIrK/33qy4l+AGqrmt8Muxll9nDofHdR48nHeimSTPzy2ZjHuQOZCpf9JrMo9lmFqWBPdNQYLYkUWcJKY1VtFwp4wq0ybajf7ZROX44/cFKW1WydCQQXizMiVV6tiBLimHsgQipdCBDzz1Lr96Ci8VJAapQzTICVlIkeyC9pdTp5+HJuNcX1BQbhNehcFGtRh2/zv5cKluCswTSGUu84UnuiY6FIlqDSXig+/MSmsvvmrUsgdJUVCRKc080EgVplFpgHUaz+HxZChsgCCH4OwMC0GzMS7z+1eJcDDIHGvO4cYwHIxwD3z1uIYGWMZm/p2KVUs4YqK+nW8H8nWVmpEvw/l6HYDpSDJ4ryGLa6qQukxRhzIBcXe+L5AT3jA0kMfixVzCgjZSCXcPNcRv+ASg4MZE/6uKescLVFQmHhdHJluAHcil2batzVFpCzOxJuq3lhlYm4ZJxkZy403JdsNsnwTk7VtwqyWcG5Hjbsdj3hfVAjUFgHun9bO8SRqc0lYcBwSqXMltRvNxUv+1S62NWL/Rrc5RXqk4Io4NBIBdh+z4NcexHDAEOYWTGmmxMoHGP5+npukNnLpyzDzP6paUZ8nv1NQGfTxigKA3YrcbzsKLo6Ow4f6RmdbYCJnwx1+UqnzUddtk/APB/7Is5Ojta927fNPlNN9uYXSgnKiYGr+/c4up6D/6h+Pe3fQQCAjM2DgEAY57Rv2LjUDgggPbmUSAgBISAEBACQkAICAGhQEAICAEhoKTHL8fTKdBqtILxAAAAAElFTkSuQmCC" x="0" y="0" width="96" height="54"/>'
    '</svg>'
)


# Fast-spinning wheels

MAX_SPINNING = 8


def _rotational_blur_class():
    """Made on first use, the vfx module being heavy to import"""
    import wgpu
    from manimlib.utils.vfx_presets import PostProcessEffect

    shader = """
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_smp: sampler;

struct Spinner {
    // where its center is on the frame, how far it is, how much it turns while the shutter is open
    center: vec4f,
    // the frame's offsets to the disk's own coordinates, and back, as 2x2 matrices
    to_disk: vec4f,
    to_frame: vec4f,
    // how its distance changes across the disk, and how far off it a pixel may be and still be it
    slope: vec4f,
};

struct BlurParams {
    // how many spin, the frame's width and height, its focal distance
    info: vec4f,
    spinners: array<Spinner, MAX_SPINNING>,
};
@group(1) @binding(0) var<uniform> params: BlurParams;
@group(1) @binding(1) var depth_tex: DEPTH_TYPE;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

const SAMPLES: i32 = 24;

fn distance_at(uv: vec2f) -> f32 {
    let size = params.info.yz;
    let px = vec2i(clamp(uv * size, vec2f(0.0), size - 1.0));
    let d = textureLoad(depth_tex, px, 0);
    if (d >= 0.9999) { return 1e9; }
    let sz = (0.5 - d) / (0.55 - d);
    return (1.0 - sz) * params.info.w;
}

fn apply2(m: vec4f, v: vec2f) -> vec2f {
    return vec2f(m.x * v.x + m.y * v.y, m.z * v.x + m.w * v.y);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let color = textureSampleLevel(in_tex, in_smp, in.uv, 0.0);
    let count = i32(params.info.x);
    for (var k = 0; k < MAX_SPINNING; k++) {
        if (k >= count) { break; }
        let s = params.spinners[k];
        let disk = apply2(s.to_disk, in.uv - s.center.xy);
        if (dot(disk, disk) > 1.0) { continue; }
        // Only read MSAA depth for pixels actually inside a spinning wheel disk
        let here = distance_at(in.uv);
        // Only what is the wheel itself, not the body over it nor the street behind it
        let expected = s.center.z + dot(s.slope.xy, disk);
        if (abs(here - expected) > s.slope.z) { continue; }
        /*
        The wheel as it was over the time the shutter was open: what is at this point of it,
        averaged over the arc it turned through, each reading taken only where the wheel was
        */
        var sum = vec4f(0.0);
        var weight = 0.0;
        for (var i = 0; i < SAMPLES; i++) {
            let a = s.center.w * ((f32(i) + 0.5) / f32(SAMPLES) - 0.5);
            let c = cos(a);
            let sn = sin(a);
            let turned = vec2f(c * disk.x - sn * disk.y, sn * disk.x + c * disk.y);
            let uv = s.center.xy + apply2(s.to_frame, turned);
            let there = distance_at(uv);
            let wanted = s.center.z + dot(s.slope.xy, turned);
            if (abs(there - wanted) <= s.slope.z) {
                sum += textureSampleLevel(in_tex, in_smp, uv, 0.0);
                weight += 1.0;
            }
        }
        if (weight > 0.0) {
            return sum / weight;
        }
        return color;
    }
    return color;
}
""".replace("MAX_SPINNING", str(MAX_SPINNING))

    class RotationalBlur(PostProcessEffect):
        """See manimlib.camera.cinematography.RotationalBlur"""
        name = "RotationalBlur"
        is_group_effect = True
        needs_bg = False
        order = PostProcessEffect.STAGE_BLOOM + 3
        spares_overlays = True

        def __init__(self, source, shutter: float = 0.5):
            super().__init__(name="RotationalBlur", allow_multiple=True)
            self.source = source
            self.shutter = float(shutter)
            self._pipelines = {}
            self._bind = None
            self._bind_for = None
            self.buf = None

        def is_active(self, processor) -> bool:
            if getattr(processor, "camera", None) is None:
                return False
            try:
                return any(
                    abs(turn) * self.shutter >= 1e-3
                    for _, _, _, turn in self.source.spinning()
                )
            except Exception:
                return True

        def spinners(self, camera, width, height) -> np.ndarray:
            """Each spinning disk as the shader takes it, from where it is in the scene"""
            from manimlib.constants import FRAME_HEIGHT, FRAME_WIDTH
            frame = camera.frame
            view = np.asarray(frame.get_view_matrix(), dtype=np.float64)
            scales = np.array([2.0 / FRAME_WIDTH, 2.0 / FRAME_HEIGHT, frame.get_scale() / frame.get_focal_distance()])
            focal = frame.get_focal_distance()

            def project(p):
                v = view @ np.append(p, 1.0)
                s = v[:3] * scales
                w = 1.0 - s[2]
                if w <= 1e-6:
                    return None, None
                ndc = s[:2] / w
                return np.array([ndc[0] * 0.5 + 0.5, 0.5 - ndc[1] * 0.5]), w * focal

            rows = []
            for center, e1, e2, turn in self.source.spinning():
                if abs(turn) * self.shutter < 1e-3:
                    continue
                c, dc = project(center)
                a, da = project(center + e1)
                b, db = project(center + e2)
                if c is None or a is None or b is None:
                    continue
                forward = np.column_stack([a - c, b - c])
                if abs(np.linalg.det(forward)) < 1e-10:
                    continue
                back = np.linalg.inv(forward)
                radius = float(np.linalg.norm(e1))
                rows.append([
                    c[0], c[1], dc, min(abs(turn) * self.shutter, 2 * np.pi),
                    back[0, 0], back[0, 1], back[1, 0], back[1, 1],
                    forward[0, 0], forward[0, 1], forward[1, 0], forward[1, 1],
                    da - dc, db - dc, 0.35 * radius + 0.05, 0.0,
                ])
                if len(rows) == MAX_SPINNING:
                    break
            data = np.zeros(4 + 16 * MAX_SPINNING, dtype=np.float32)
            data[:4] = [len(rows), width, height, focal]
            for i, row in enumerate(rows):
                data[4 + 16 * i:4 + 16 * (i + 1)] = row
            return data

        def apply(self, processor, encoder, input_view, target_view, scissor=None,
                  load_op=wgpu.LoadOp.load, **kwargs) -> None:
            camera = processor.camera
            device = processor.device
            depth_texture = camera.depth_stencil_texture
            samples = depth_texture.sample_count
            size = 4 * (4 + 16 * MAX_SPINNING)
            if samples not in self._pipelines:
                if self.buf is None:
                    self.buf = device.create_buffer(size=size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
                layout = device.create_bind_group_layout(entries=[
                    {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": {"type": wgpu.BufferBindingType.uniform}},
                    {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "texture": {"sample_type": wgpu.TextureSampleType.depth, "view_dimension": "2d", "multisampled": samples > 1}},
                ])
                code = shader.replace("DEPTH_TYPE", "texture_depth_multisampled_2d" if samples > 1 else "texture_depth_2d")
                self._pipelines[samples] = (processor.create_fullscreen_pipeline(code, [processor.single_tex_layout, layout]), layout)
            pipeline, layout = self._pipelines[samples]
            if self._bind_for is not depth_texture:
                self._bind = device.create_bind_group(layout=layout, entries=[
                    {"binding": 0, "resource": {"buffer": self.buf, "offset": 0, "size": size}},
                    {"binding": 1, "resource": depth_texture.create_view(
                        format=wgpu.TextureFormat.depth24plus, aspect=wgpu.TextureAspect.depth_only)},
                ])
                self._bind_for = depth_texture
            data = self.spinners(camera, float(depth_texture.size[0]), float(depth_texture.size[1]))
            self.upload_uniforms_if_changed(processor, self.buf, data)
            p = encoder.begin_render_pass(color_attachments=[{
                "view": target_view, "load_op": load_op, "store_op": wgpu.StoreOp.store,
                "clear_value": (0.0, 0.0, 0.0, 0.0),
            }])
            if scissor is not None:
                p.set_scissor_rect(*scissor)
            p.set_pipeline(pipeline)
            p.set_bind_group(0, processor.get_single_tex_bind_group(input_view))
            p.set_bind_group(1, self._bind)
            p.draw(3)
            p.end()

        def copy(self):
            return RotationalBlur(self.source, self.shutter)

        def __deepcopy__(self, memo):
            return self.copy()

    return RotationalBlur


_rotational_blur_made = None


@editor_factory("vfx", category="Blur", frame_only=True)
def RotationalBlur(source: Mobject, shutter: Proportion = 0.5):
    """
    Motion blur of things that spin, wheels say: each blurred along the arc it turns through
    while the camera's shutter is open, `shutter` of a frame, half for a film camera's usual
    180 degrees. `source` has a method spinning() giving, for each, its center in the scene,
    two radii of it at right angles, and how many radians it turned since the last frame.
    Only pixels at the distance of its disk are blurred, so a car's body over its wheel is not

        self.camera.add_vfx(RotationalBlur(car))
    """
    global _rotational_blur_made
    if _rotational_blur_made is None:
        _rotational_blur_made = _rotational_blur_class()
    return _rotational_blur_made(source, shutter=shutter)


RotationalBlur.editor_thumbnail = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<path d="M20.9 8.8A9.5 9.5 0 0 1 12.8 21.5" stroke="#DDDDDD" stroke-opacity="0.3" stroke-width="1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M3.1 15.2A9.5 9.5 0 0 1 11.2 2.5" stroke="#DDDDDD" stroke-opacity="0.3" stroke-width="1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M18.8 9.5A7.2 7.2 0 0 1 12.6 19.2" stroke="#DDDDDD" stroke-opacity="0.55" stroke-width="1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M5.2 14.5A7.2 7.2 0 0 1 11.4 4.8" stroke="#DDDDDD" stroke-opacity="0.55" stroke-width="1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M16.6 10.3A4.9 4.9 0 0 1 12.4 16.9" stroke="#DDDDDD" stroke-opacity="0.85" stroke-width="1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M7.4 13.7A4.9 4.9 0 0 1 11.6 7.1" stroke="#DDDDDD" stroke-opacity="0.85" stroke-width="1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="12" cy="12" r="2" fill="#DDDDDD"/>'
    '</svg>'
)


class CameraShake(Animation):
    """
    Procedural trauma-based damped camera shake animation for impacts and cinematic accents.

    Displaces `frame` in X/Y and optionally rolls its `gamma` angle with deterministic
    multi-harmonic noise that decays smoothly to 0 by the end of the animation.

        self.play(CameraShake(self.frame, intensity=0.25, frequency=22.0, run_time=0.6))
    """

    def __init__(
        self,
        frame: CameraFrame,
        intensity: float = 0.2,
        roll_degrees: float = 1.5,
        frequency: float = 20.0,
        decay: float = 4.5,
        seed: int = 0,
        run_time: Duration = 0.5,
        **kwargs,
    ):
        self.intensity = float(intensity)
        self.roll_degrees = float(roll_degrees)
        self.frequency = float(frequency)
        self.decay = float(decay)
        self.seed = int(seed)
        kwargs.setdefault("rate_func", linear)
        super().__init__(frame, run_time=run_time, **kwargs)

    def begin(self) -> None:
        self._base_center = self.mobject.get_center().copy()
        self._base_orientation = self.mobject.get_orientation()
        rng = np.random.default_rng(self.seed)
        self._phases = rng.uniform(0.0, 2.0 * math.pi, size=6)
        self._harmonics = np.array([1.0, 1.73, 2.41], dtype=float)
        super().begin()

    def interpolate_mobject(self, alpha: float) -> None:
        if alpha <= 0.0 or alpha >= 1.0:
            self.mobject.move_to(self._base_center)
            self.mobject.set_orientation(self._base_orientation)
            return
        t = alpha * self.run_time
        # Smoothly envelope to zero at both ends with exponential trauma decay
        env = math.exp(-self.decay * alpha) * (1.0 - alpha)
        w = 2.0 * math.pi * self.frequency * t
        nx = float(np.mean(np.sin(self._harmonics * w + self._phases[:3])))
        ny = float(np.mean(np.cos(self._harmonics * w + self._phases[3:])))
        nr = float(math.sin(1.37 * w + self._phases[0] + self._phases[4]))

        offset = np.array([nx, ny, 0.0], dtype=float) * (self.intensity * env)
        self.mobject.move_to(self._base_center + offset)
        if abs(self.roll_degrees) > 1e-6:
            roll_rot = Rotation.from_euler("z", nr * self.roll_degrees * env * DEGREES)
            self.mobject.set_orientation(self._base_orientation * roll_rot)

    def finish(self) -> None:
        self.mobject.move_to(self._base_center)
        self.mobject.set_orientation(self._base_orientation)
        super().finish()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="6.5" y="9" width="7.4" height="5.8" rx="1" fill="#58C4DD"/>'
        '<path d="M13.9 10.9L16.5 9.5V14.2L13.9 12.9Z" fill="#58C4DD"/>'
        '<path d="M3.5 8.5Q1.8 12 3.5 15.5M21.2 8.5Q22.9 12 21.2 15.5" stroke="#DDDDDD" stroke-width="1.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M5.5 6Q12 3.8 18.5 6M5.5 18Q12 20.2 18.5 18" stroke="#DDDDDD" stroke-opacity="0.45" stroke-width="1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )
