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

import math

import numpy as np
from scipy.spatial.transform import Rotation

from manimlib.animation.animation import Animation
from manimlib.constants import DEGREES, OUT, RIGHT
from manimlib.utils.rate_functions import linear

from typing import TYPE_CHECKING

if TYPE_CHECKING:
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

    def __init__(self, frame: CameraFrame, keyframes: Sequence, run_time: float | None = None, **kwargs):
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


class KeyframePath(Animation):
    """A mobject carried smoothly through keyframes, each (seconds, point), as CameraPath has it"""

    def __init__(self, mobject: Mobject, keyframes: Sequence, run_time: float | None = None, **kwargs):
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
        """See manimlib.camera.cinematography"""
        name = "DepthOfField"
        is_group_effect = True
        needs_bg = False
        order = PostProcessEffect.STAGE_BLOOM + 5
        # Applied before what is fixed in the frame is drawn, a title having no depth of its
        # own, see Renderer.draw_overlays
        spares_overlays = True

        def __init__(self, focus=None, aperture: float = 1.0, max_radius: float = 14.0):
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

        def _setup(self, processor, samples: int, color_format):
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

        def _work_views(self, processor, width: int, height: int, color_format,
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


def DepthOfField(focus=None, aperture: float = 1.0, max_radius: float = 14.0):
    """See the module's docstring"""
    global _dof_class
    if _dof_class is None:
        _dof_class = _depth_of_field_class()
    return _dof_class(focus=focus, aperture=aperture, max_radius=max_radius)
