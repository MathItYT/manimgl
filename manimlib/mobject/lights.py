"""
Lights for 3D scenes, which light Mesh3D with its material, see manimlib.mobject.mesh3d:

    self.add(AmbientLight(intensity=0.05))
    self.add(SpotLight([-4, 3, 4], target=ORIGIN, color="#ffaa66", intensity=4, angle=35 * DEGREES))
    self.add(PointLight([0, -2, 2], color=BLUE, intensity=2))
    self.play(spot.animate.move_to([4, 3, 4]))          # lights move as anything else does

A light is a mobject which is not drawn: added to the scene, or to a group which is, it lights
every Mesh3D, and it moves, turns and animates as any mobject does, a spot light aiming along
from its position to its target. Up to MAX_LIGHTS of them light a frame, ambient light aside.

With no light at all in a scene a Mesh3D is lit as every other surface is, from the camera's
one light source, as before; the first light added takes over from that.

intensity: how bright, multiplying color
radius: how far a point or spot light reaches before it is a quarter as bright: its light
    falls off as 1 / (1 + (distance / radius) ** 2)

Spot and directional lights cast shadows, of every Mesh3D on every Mesh3D, up to MAX_SHADOWS of
them, unless cast_shadows=False; point lights do not. Shadows are drawn again only when a light
or a mesh moves, so a still scene pays for them once.
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Lights'

import numpy as np

from manimlib.constants import DEGREES, IN, ORIGIN, WHITE
from manimlib.mobject.mobject import Mobject
from manimlib.utils.color import color_to_rgb
from manimlib.typing import UnsignedFloat

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Angle
    from manimlib.typing import ManimColor, Vect3

__all__ = [
    "Light", "PointLight", "SpotLight", "DirectionalLight", "AmbientLight", "MAX_LIGHTS",
    "light_uniforms", "shadow_setup",
]

# How many lights cast shadows, see renderer.gpu
MAX_SHADOWS = 4

# How many lights a frame takes, see camera.Camera.refresh_uniforms and frame_uniforms.wgsl
MAX_LIGHTS = 12

# How each kind is told apart in the shader
POINT, SPOT, DIRECTIONAL = 0.0, 1.0, 2.0


class Light(Mobject):
    """A light, see the module's docstring"""

    def __init__(self, color: ManimColor = WHITE, intensity: float = 1.0, **kwargs):
        self.light_color = color
        self.intensity = float(intensity)
        # How dark the shadows it casts are, 1 fully, 0 not at all: something leaving the
        # scene can take its shadow away little by little rather than all at once
        self.shadow_strength = 1.0
        super().__init__(**kwargs)

    def set_shadow_strength(self, strength: float) -> Light:
        self.shadow_strength = float(np.clip(strength, 0.0, 1.0))
        return self

    def init_colors(self) -> None:
        pass

    def set_light_color(self, color: ManimColor) -> Light:
        self.light_color = color
        return self

    def set_intensity(self, intensity: float) -> Light:
        self.intensity = float(intensity)
        return self

    def radiance(self) -> np.ndarray:
        return np.asarray(color_to_rgb(self.light_color), dtype=np.float64) * self.intensity

    def interpolate(self, mobject1, mobject2, alpha, path_func=None):
        if path_func is None:
            super().interpolate(mobject1, mobject2, alpha)
        else:
            super().interpolate(mobject1, mobject2, alpha, path_func)
        if isinstance(mobject1, Light) and isinstance(mobject2, Light):
            self.intensity = mobject1.intensity + (mobject2.intensity - mobject1.intensity) * alpha
            rgb = (1 - alpha) * mobject1.radiance() / max(mobject1.intensity, 1e-9) \
                + alpha * mobject2.radiance() / max(mobject2.intensity, 1e-9)
            from manimlib.utils.color import rgb_to_hex
            self.light_color = rgb_to_hex(np.clip(rgb, 0, 1))
        return self

    def record(self) -> tuple | None:
        """(position and kind, color, direction and outer cone, inner cone and radius), or None
        for ambient light"""
        raise NotImplementedError

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="12" cy="12" r="4" fill="#FDE047"/>'
        '<path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class PointLight(Light):
    """Light from a point, every way"""

    def __init__(self, position: Vect3 = ORIGIN, radius: UnsignedFloat = 4.0, **kwargs):
        self.radius = float(radius)
        super().__init__(**kwargs)
        self.set_points(np.array([position], dtype=np.float64))

    def record(self):
        return (
            [*self.get_points()[0], POINT],
            [*self.radiance(), 0.0],
            [0.0, 0.0, -1.0, -1.0],
            [-1.0, self.radius, 0.0, 0.0],
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="12" cy="12" r="4" fill="#FDE047"/>'
        '<path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class SpotLight(Light):
    """
    Light from a point, aimed at `target`, in a cone `angle` either side of its aim, its edge
    fading over the outer `softness` of that, from 0 for a hard edge to 1 for fading all the way
    """

    def __init__(
        self,
        position: Vect3 = ORIGIN,
        target: Vect3 = IN,
        angle: Angle = 30 * DEGREES,
        softness: float = 0.5,
        radius: UnsignedFloat = 6.0,
        cast_shadows: bool = True,
        **kwargs,
    ):
        self.cast_shadows = cast_shadows
        self.angle = float(angle)
        self.softness = float(softness)
        self.radius = float(radius)
        super().__init__(**kwargs)
        self.set_points(np.array([position, target], dtype=np.float64))

    def get_position(self) -> np.ndarray:
        return self.get_points()[0].copy()

    def get_target(self) -> np.ndarray:
        return self.get_points()[1].copy()

    def aim_at(self, target: Vect3) -> SpotLight:
        points = self.get_points().copy()
        points[1] = target
        self.set_points(points)
        return self

    def record(self):
        position, target = self.get_points()[:2]
        aim = target - position
        aim = aim / max(np.linalg.norm(aim), 1e-9)
        outer = np.cos(self.angle)
        inner = np.cos(self.angle * (1 - np.clip(self.softness, 0, 1)))
        return (
            [*position, SPOT],
            [*self.radiance(), 0.0],
            [*aim, outer],
            [max(inner, outer + 1e-4), self.radius, 0.0, 0.0],
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="12" cy="12" r="4" fill="#FDE047"/>'
        '<path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class DirectionalLight(Light):
    """Light from far away, all of it along `direction`, as sunlight"""

    def __init__(self, direction: Vect3 = IN, cast_shadows: bool = True, **kwargs):
        self.cast_shadows = cast_shadows
        super().__init__(**kwargs)
        self.set_points(np.array([ORIGIN, direction], dtype=np.float64))

    def record(self):
        start, end = self.get_points()[:2]
        aim = end - start
        aim = aim / max(np.linalg.norm(aim), 1e-9)
        return (
            [0.0, 0.0, 0.0, DIRECTIONAL],
            [*self.radiance(), 0.0],
            [*aim, -1.0],
            [-1.0, 0.0, 0.0, 0.0],
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="12" cy="12" r="4" fill="#FDE047"/>'
        '<path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class AmbientLight(Light):
    """Light from everywhere alike, filling in what no other light reaches"""

    def __init__(self, intensity: float = 0.1, **kwargs):
        super().__init__(intensity=intensity, **kwargs)
        self.set_points(np.zeros((1, 3)))

    def record(self):
        return None

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="12" cy="12" r="4" fill="#FDE047"/>'
        '<path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class _EmissiveProbe(object):
    """Lightweight point-light stand-in emitted by a glowing Mesh3D"""
    __slots__ = ("position", "rgb", "radius")
    cast_shadows = False

    def __init__(self, position: np.ndarray, rgb: np.ndarray, radius: UnsignedFloat):
        self.position = position
        self.rgb = rgb
        self.radius = float(radius)

    def record(self):
        return (
            [float(self.position[0]), float(self.position[1]), float(self.position[2]), POINT],
            [float(self.rgb[0]), float(self.rgb[1]), float(self.rgb[2]), 0.0],
            [0.0, 0.0, -1.0, -1.0],
            [-1.0, self.radius, 0.0, 0.0],
        )


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward = forward / max(np.linalg.norm(forward), 1e-9)
    up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    side = np.cross(forward, up)
    side /= np.linalg.norm(side)
    up = np.cross(side, forward)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = side, up, -forward
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def _perspective(fov: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(fov / 2)
    return np.array([
        [f, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, far / (near - far), near * far / (near - far)],
        [0, 0, -1, 0],
    ])


def _orthographic(r: float, near: float, far: float) -> np.ndarray:
    return np.array([
        [1 / r, 0, 0, 0],
        [0, 1 / r, 0, 0],
        [0, 0, 1 / (near - far), near / (near - far)],
        [0, 0, 0, 1],
    ])


def shadow_setup(lights: list[Light], box: np.ndarray | None) -> tuple[np.ndarray, dict[int, int]]:
    """
    Each shadow casting light's view and projection, seeing all of `box`, the corners of what
    casts and catches shadows, and which shadow map each light has, by id
    """
    matrices = np.zeros((MAX_SHADOWS, 4, 4))
    layers: dict[int, int] = {}
    if box is None:
        return matrices, layers
    low, high = np.asarray(box[0], dtype=float), np.asarray(box[-1], dtype=float)
    center = (low + high) / 2
    radius = max(float(np.linalg.norm(high - low)) / 2, 1e-3)
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    for light in lights:
        if len(layers) == MAX_SHADOWS or not getattr(light, "cast_shadows", False):
            continue
        if isinstance(light, SpotLight):
            eye, target = light.get_position(), light.get_target()
            view = _look_at(eye, target)
            depths = -(view[:3, :3] @ corners.T + view[:3, 3:4])[2]
            min_d = float(depths.min())
            far = max(float(depths.max()) * 1.05, 0.2)
            if min_d > 0.0:
                near = max(min_d * 0.9, far / 2000, 0.02)
            else:
                if light.radius > 0:
                    far = min(far, max(light.radius * 4.0, 2.0))
                near = min(0.15, far * 0.25)
            fov = min(2 * light.angle * 1.1, 170 * DEGREES)
            matrix = _perspective(fov, near, far) @ view
        elif isinstance(light, DirectionalLight):
            start, end = light.get_points()[:2]
            aim = (end - start) / max(np.linalg.norm(end - start), 1e-9)
            eye = center - aim * radius * 2
            matrix = _orthographic(radius * 1.02, radius * 0.5, radius * 3.5) @ _look_at(eye, center)
        else:
            continue
        matrices[len(layers)] = matrix
        layers[id(light)] = len(layers)
    return matrices, layers


def light_uniforms(lights: list[Light], box: np.ndarray | None = None) -> dict:
    """What the frame's uniforms say of `lights`, see camera.Camera.refresh_uniforms"""
    ambient = np.zeros(3)
    rows = [[], [], [], []]
    matrices, layers = shadow_setup(lights, box)
    for light in lights:
        record = light.record()
        if record is None:
            ambient += light.radiance()
            continue
        if len(rows[0]) == MAX_LIGHTS:
            continue
        record = list(record)
        cone = list(record[3])
        cone[2] = float(layers.get(id(light), -1))
        # How much its shadows are let through, 0 as ever, see Light.shadow_strength
        cone[3] = 1.0 - float(getattr(light, "shadow_strength", 1.0))
        record[3] = cone
        for row, values in zip(rows, record):
            row.append(values)
    count = len(rows[0])
    for row in rows:
        row.extend([[0.0, 0.0, 0.0, 0.0]] * (MAX_LIGHTS - count))
    # Lit at all, even if only by ambient light, says to light meshes by these rather than
    # the camera's light source
    lit = 1.0 if lights else 0.0
    return dict(
        ambient_light=[*ambient, lit],
        light_count=[float(count), 0.0, 0.0, 0.0],
        lights_position=np.array(rows[0]),
        lights_color=np.array(rows[1]),
        lights_direction=np.array(rows[2]),
        lights_cone=np.array(rows[3]),
        # Columns, as a WGSL matrix is made of
        shadow_matrices=np.transpose(matrices, (0, 2, 1)).reshape(MAX_SHADOWS * 4, 4),
        shadow_info=[-1.0, float(len(layers)), 0.0, 0.0],
    )
