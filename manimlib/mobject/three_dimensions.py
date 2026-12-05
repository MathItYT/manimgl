from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = '3D & Meshes'

import math

import numpy as np

from manimlib.constants import BLUE, BLUE_D, BLUE_E, GREY_A, BLACK
from manimlib.constants import IN, ORIGIN, OUT, RIGHT
from manimlib.constants import PI, TAU
from manimlib.mobject.mobject import Group
from manimlib.mobject.mobject import Mobject
from manimlib.mobject.types.surface import Surface
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.mobject.geometry import Polygon
from manimlib.mobject.geometry import Square
from manimlib.utils.bezier import interpolate
from manimlib.utils.iterables import adjacent_pairs
from manimlib.utils.space_ops import compass_directions
from manimlib.utils.space_ops import get_norm
from manimlib.utils.space_ops import z_to_vector
from manimlib.typing import UnsignedFloat

from typing import TYPE_CHECKING
from manimlib.typing import PositiveFloat
if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import Opacity, StrokeWidth
    from typing import Tuple, TypeVar
    from manimlib.typing import ManimColor, Vect3, Sequence

    T = TypeVar("T", bound=Mobject)


class SurfaceMesh(VGroup):
    def __init__(
        self,
        uv_surface: Surface,
        resolution: Tuple[int, int] = (21, 11),
        stroke_width: StrokeWidth = 1,
        stroke_color: ManimColor = GREY_A,
        normal_nudge: float = 1e-2,
        depth_test: bool = True,
        **kwargs
    ):
        self.uv_surface = uv_surface
        self.resolution = resolution
        self.normal_nudge = normal_nudge

        super().__init__(
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            depth_test=depth_test,
            **kwargs
        )

    def init_points(self) -> None:
        uv_surface = self.uv_surface

        full_nu, full_nv = uv_surface.get_resolution()
        part_nu, part_nv = self.resolution
        # 'indices' are treated as floats. Later, there will be
        # an interpolation between the floor and ceiling of these
        # indices
        u_indices = np.linspace(0, full_nu - 1, part_nu)
        v_indices = np.linspace(0, full_nv - 1, part_nv)

        points = uv_surface.get_points()
        normals = uv_surface.get_unit_normals()
        nudge = self.normal_nudge
        nudged_points = points + nudge * normals

        for ui in u_indices:
            path = VMobject()
            low_ui = full_nv * int(math.floor(ui))
            high_ui = full_nv * int(math.ceil(ui))
            path.set_points_smoothly(interpolate(
                nudged_points[low_ui:low_ui + full_nv],
                nudged_points[high_ui:high_ui + full_nv],
                ui % 1
            ))
            self.add(path)
        for vi in v_indices:
            path = VMobject()
            path.set_points_smoothly(interpolate(
                nudged_points[int(math.floor(vi))::full_nv],
                nudged_points[int(math.ceil(vi))::full_nv],
                vi % 1
            ))
            self.add(path)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '</svg>'
    )


# 3D shapes

class Sphere(Surface):
    def __init__(
        self,
        u_range: Tuple[float, float] = (0, TAU),
        v_range: Tuple[float, float] = (0, PI),
        resolution: Tuple[int, int] = (101, 51),
        radius: PositiveFloat = 1.0,
        clockwise=False,
        **kwargs,
    ):
        self.radius = radius
        self.clockwise = clockwise
        super().__init__(
            u_range=u_range,
            v_range=v_range,
            resolution=resolution,
            **kwargs
        )

    def uv_func(self, u: float, v: float) -> np.ndarray:
        sign = -1 if self.clockwise else +1
        return self.radius * np.array([
            math.cos(sign * u) * math.sin(v),
            math.sin(sign * u) * math.sin(v),
            -math.cos(v)
        ])

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,12 2,13 2,13 2,13 2,14 2,14 2,15 3,15 3,16 3,16 3,17 3,17 3,17 4,18 4,18 4,18 5,19 5,19 5,19 6,20 6,20 6,20 6,20 7,21 7,21 7,21 8,21 8,21 8,21 8,21 9,21 9,22 9,22 9,22 10,22 10,22 10,22 10,22 11,22 11,22 11,22 11,22 11,22 12,22 12,22 12,22 12,22 13,22 13,22 13,22 13,22 14,22 14,22 14,22 14,22 14,22 15,22 15,22 15,22 15,21 16,21 16,21 16,21 16,21 17,21 17,21 17,20 18,20 18,20 18,20 19,19 19,19 19,19 19,19 20,18 20,18 20,18 21,17 21,17 21,16 21,16 21,15 21,15 22,15 22,14 22,13 22,13 22,13 22,12 22,11 22,11 22,11 22,10 22,10 22,9 21,9 21,8 21,8 21,7 21,7 21,7 20,6 20,6 20,6 19,5 19,5 19,5 18,4 18,4 18,4 18,4 17,3 17,3 17,3 16,3 16,3 16,3 16,3 15,3 15,2 15,2 15,2 14,2 14,2 14,2 14,2 13,2 13,2 13,2 13,2 13,2 12,2 12,2 12,2 12,2 11,2 11,2 11,2 11,2 10,2 10,2 10,2 10,2 10,2 9,2 9,2 9,2 9,3 8,3 8,3 8,3 8,3 7,3 7,3 7,4 6,4 6,4 6,4 5,5 5,5 5,5 5,5 4,6 4,6 4,6 3,7 3,7 3,8 3,8 3,9 3,9 2,9 2,10 2,11 2,11 2,11" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="12,3 13,3 13,4 14,4 15,5 15,6 16,7 16,8 17,9 17,11 17,12 18,13 18,14 18,15 18,17 17,18 17,19 17,19 16,20 16,21 15,21 15,22 14,22 13,22 13,22 12,21" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12,3 13,3 14,3 16,3 17,4 18,4 19,5 20,6 20,7 21,8 22,9 22,10 22,11 22,12 22,14 22,15 21,16 20,17 20,18 19,19 18,20 17,20 16,21 14,21 13,21 12,21" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12,3 13,2 13,2 14,2 14,2 15,3 15,3 15,4 16,4 16,5 16,6 16,7 16,8 16,10 16,11 16,12 16,13 16,14 15,16 15,17 15,18 14,19 14,20 13,20 13,21 12,21" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12,3 11,2 11,2 10,2 9,2 9,3 8,3 8,4 7,5 7,5 7,6 6,7 6,9 6,10 6,11 7,12 7,13 7,15 8,16 8,17 9,18 9,19 10,20 11,20 11,21 12,21" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12,3 11,3 10,3 8,3 7,4 6,4 5,5 4,6 4,7 3,8 2,9 2,10 2,12 2,13 2,14 2,15 3,16 4,17 4,18 5,19 6,20 7,20 8,21 10,21 11,21 12,21" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12,3 11,3 11,4 10,4 10,5 9,6 9,7 9,8 8,10 8,11 8,12 8,13 8,14 8,16 8,17 8,18 8,19 8,20 9,20 9,21 9,21 10,22 10,22 11,22 11,22 12,21" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12,3 13,3 13,4 14,4 15,5 15,6 16,7 16,8 17,9 17,11 17,12 18,13 18,14 18,15 18,17 17,18 17,19 17,19 16,20 16,21 15,21 15,22 14,22 13,22 13,22 12,21" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3 12,3" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15,5 16,5 16,4 17,4 17,4 17,3 16,3 15,3 14,2 13,2 12,2 11,2 10,2 9,3 8,3 7,3 7,4 7,4 8,4 8,5 9,5 10,5 11,5 13,5 14,5 15,5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17,9 18,9 20,8 20,8 20,7 20,6 19,5 18,5 16,4 14,4 12,4 10,4 8,4 6,5 5,5 4,6 4,7 4,7 4,8 5,9 7,9 9,10 11,10 13,10 15,10 17,9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="18,15 20,14 21,14 22,13 22,12 22,11 21,10 19,10 17,9 15,9 12,9 10,9 7,9 5,9 4,10 3,11 2,12 2,13 3,13 4,14 6,15 8,15 11,15 13,15 16,15 18,15" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17,19 19,18 20,18 21,17 21,16 20,16 19,15 18,14 16,14 14,14 12,14 10,14 8,14 6,14 5,15 4,16 3,16 3,17 4,18 5,18 7,19 9,19 11,19 13,20 15,19 17,19" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15,21 16,21 17,21 17,20 17,20 17,19 17,19 16,19 15,18 13,18 12,18 11,18 10,18 8,19 8,19 7,19 7,20 7,20 7,21 8,21 9,21 10,22 11,22 13,22 14,22 15,21" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21 12,21" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '</svg>'
    )


class Torus(Surface):
    def __init__(
        self,
        u_range: Tuple[float, float] = (0, TAU),
        v_range: Tuple[float, float] = (0, TAU),
        r1: UnsignedFloat = 3.0,
        r2: PositiveFloat = 1.0,
        **kwargs,
    ):
        self.r1 = r1
        self.r2 = r2
        super().__init__(
            u_range=u_range,
            v_range=v_range,
            **kwargs,
        )

    def uv_func(self, u: float, v: float) -> np.ndarray:
        P = np.array([math.cos(u), math.sin(u), 0])
        return (self.r1 - self.r2 * math.cos(v)) * P - self.r2 * math.sin(v) * OUT

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,12 2,12 2,12 2,12 2,13 2,13 2,13 2,13 2,13 2,13 2,14 2,14 3,14 3,14 3,14 3,14 3,14 3,15 3,15 3,15 4,15 4,15 4,15 4,15 4,15 4,16 5,16 5,16 5,16 6,16 6,16 6,16 6,16 7,16 7,17 7,17 8,17 8,17 9,17 9,17 10,17 10,17 11,17 11,17 12,17 12,17 13,17 13,17 14,17 14,17 15,17 15,17 16,17 16,17 16,17 17,17 17,16 18,16 18,16 18,16 19,16 19,16 19,16 19,16 19,16 20,15 20,15 20,15 20,15 21,15 21,15 21,15 21,15 21,14 21,14 21,14 21,14 21,14 22,14 22,13 22,13 22,13 22,13 22,13 22,13 22,13 22,12 22,12 22,12 22,12 22,12 22,12 22,11 22,11 22,11 22,11 22,11 22,11 22,10 22,10 21,10 21,10 21,10 21,10 21,10 21,9 21,9 21,9 20,9 20,9 20,9 20,9 20,9 20,8 19,8 19,8 19,8 18,8 18,8 18,8 18,8 17,8 17,7 17,7 16,7 16,7 15,7 15,7 14,7 14,7 13,7 13,7 12,7 12,7 11,7 11,7 10,7 10,7 9,7 9,7 8,7 8,7 8,7 7,7 7,8 6,8 6,8 6,8 5,8 5,8 5,8 5,8 5,8 4,9 4,9 4,9 4,9 3,9 3,9 3,9 3,9 3,10 3,10 3,10 3,10 3,10 2,10 2,11 2,11 2,11 2,11 2,11 2,11 2,11 2,12 2,12" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="15,13 15,13 15,12 15,12 16,12 16,12 16,12 17,12 17,12 17,13 17,13 18,14 18,15 18,15 18,16 17,16 17,16 17,17 17,17 16,16 16,16 16,16 15,15 15,15 15,14 15,13" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17,12 17,11 17,11 18,10 18,10 19,10 19,10 20,10 21,10 21,10 22,10 22,11 22,12 22,12 22,13 22,13 21,14 21,14 20,14 19,14 19,14 18,14 18,14 17,13 17,13 17,12" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="14,10 14,10 14,9 15,9 15,8 15,8 15,7 16,7 16,7 16,7 16,8 16,8 16,9 16,9 16,10 16,10 16,11 16,11 16,12 15,12 15,12 15,12 15,12 14,12 14,11 14,10" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="9,11 9,10 9,9 9,9 8,8 8,8 8,8 7,7 7,7 7,8 7,8 6,8 6,9 6,9 6,10 7,11 7,11 7,12 7,12 8,12 8,12 8,12 9,12 9,12 9,11 9,11" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="7,12 7,11 7,11 6,10 6,10 5,10 5,10 4,10 3,10 3,10 2,11 2,11 2,12 2,12 2,13 2,14 3,14 3,14 4,14 5,14 5,14 6,14 6,14 7,13 7,13 7,12" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="10,14 10,13 10,12 9,12 9,12 9,12 9,12 8,12 8,13 8,13 8,14 8,14 8,15 8,15 8,16 8,16 8,17 8,17 8,17 9,17 9,16 9,16 9,15 10,15 10,14 10,14" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15,13 15,13 15,12 15,12 16,12 16,12 16,12 17,12 17,12 17,13 17,13 18,14 18,15 18,15 18,16 17,16 17,16 17,17 17,17 16,16 16,16 16,16 15,15 15,15 15,14 15,13" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15,13 16,13 16,13 17,12 17,12 17,11 16,11 15,11 14,11 13,10 12,10 11,10 10,10 9,11 8,11 7,11 7,12 7,12 7,13 8,13 9,13 10,14 11,14 13,14 14,14 15,13" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16,12 17,11 18,11 18,10 18,10 18,9 17,9 16,9 15,8 14,8 12,8 11,8 9,8 8,8 7,9 6,9 6,10 6,10 6,11 7,11 8,12 10,12 11,12 13,12 14,12 16,12" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17,12 19,12 20,11 21,11 21,10 20,9 19,8 18,8 16,7 14,7 12,7 10,7 8,7 6,8 5,8 4,9 3,10 3,10 4,11 5,12 7,12 9,13 11,13 13,13 15,13 17,12" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="18,15 20,14 21,14 22,13 22,12 22,11 21,10 19,10 17,9 15,9 12,9 10,9 7,9 5,9 4,10 3,11 2,12 2,13 3,13 4,14 6,15 8,15 11,15 13,15 16,15 18,15" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17,16 19,16 20,15 21,15 21,14 20,13 20,12 18,12 16,11 14,11 12,11 10,11 8,11 6,12 5,12 4,13 3,14 3,14 4,15 5,16 7,16 9,17 11,17 13,17 15,17 17,16" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16,16 17,15 18,15 18,14 18,14 18,13 17,13 16,13 15,12 14,12 12,12 11,12 9,12 8,12 7,13 6,13 6,14 6,14 6,15 7,15 8,16 10,16 11,16 13,16 14,16 16,16" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15,13 16,13 16,13 17,12 17,12 17,11 16,11 15,11 14,11 13,10 12,10 11,10 10,10 9,11 8,11 7,11 7,12 7,12 7,13 8,13 9,13 10,14 11,14 13,14 14,14 15,13" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '</svg>'
    )


class Cylinder(Surface):
    def __init__(
        self,
        u_range: Tuple[float, float] = (0, TAU),
        v_range: Tuple[float, float] = (-1, 1),
        resolution: Tuple[int, int] = (101, 11),
        height: PositiveFloat = 2,
        radius: PositiveFloat = 1,
        axis: Vect3 = OUT,
        **kwargs,
    ):
        self.height = height
        self.radius = radius
        self.axis = axis
        super().__init__(
            u_range=u_range,
            v_range=v_range,
            resolution=resolution,
            **kwargs
        )

    def init_points(self):
        super().init_points()
        self.scale(self.radius)
        self.set_depth(self.height, stretch=True)
        self.apply_matrix(z_to_vector(self.axis))

    def uv_func(self, u: float, v: float) -> np.ndarray:
        return np.array([np.cos(u), np.sin(u), v])

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="4.2,19.3 4.2,19.5 4.2,19.6 4.3,19.8 4.4,20.0 4.5,20.1 4.7,20.3 4.9,20.4 5.1,20.6 5.3,20.7 5.6,20.9 5.9,21.0 6.2,21.1 6.6,21.2 6.9,21.4 7.3,21.5 7.7,21.6 8.1,21.6 8.6,21.7 9.0,21.8 9.5,21.9 9.9,21.9 10.4,21.9 10.9,22.0 11.4,22.0 11.9,22.0 12.4,22.0 12.8,22.0 13.3,22.0 13.8,21.9 14.3,21.9 14.7,21.8 15.2,21.8 15.6,21.7 16.1,21.6 16.5,21.5 16.9,21.4 17.2,21.3 17.6,21.2 17.9,21.1 18.2,20.9 18.5,20.8 18.8,20.7 19.0,20.5 19.2,20.4 19.4,20.2 19.5,20.0 19.6,19.9 19.7,19.7 19.8,19.5 19.8,19.4 19.8,4.7 19.8,4.5 19.8,4.4 19.7,4.2 19.6,4.0 19.5,3.9 19.3,3.7 19.1,3.6 18.9,3.4 18.7,3.3 18.4,3.1 18.1,3.0 17.8,2.9 17.4,2.8 17.1,2.6 16.7,2.5 16.3,2.4 15.9,2.4 15.4,2.3 15.0,2.2 14.5,2.1 14.1,2.1 13.6,2.1 13.1,2.0 12.6,2.0 12.1,2.0 11.6,2.0 11.2,2.0 10.7,2.0 10.2,2.1 9.7,2.1 9.3,2.2 8.8,2.2 8.4,2.3 7.9,2.4 7.5,2.5 7.1,2.6 6.8,2.7 6.4,2.8 6.1,2.9 5.8,3.1 5.5,3.2 5.2,3.3 5.0,3.5 4.8,3.6 4.6,3.8 4.5,4.0 4.4,4.1 4.3,4.3 4.2,4.5 4.2,4.6" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="16.5,6.9 16.5,8.3 16.5,9.8 16.5,11.3 16.5,12.7 16.5,14.2 16.5,15.7 16.5,17.1 16.5,18.6 16.5,20.1 16.5,21.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="19.8,4.5 19.8,6.0 19.8,7.5 19.8,8.9 19.8,10.4 19.8,11.9 19.8,13.3 19.8,14.8 19.8,16.3 19.8,17.7 19.8,19.2" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15.4,2.3 15.4,3.7 15.4,5.2 15.4,6.7 15.4,8.1 15.4,9.6 15.4,11.1 15.4,12.5 15.4,14.0 15.4,15.5 15.4,16.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="7.5,2.5 7.5,3.9 7.5,5.4 7.5,6.9 7.5,8.3 7.5,9.8 7.5,11.3 7.5,12.7 7.5,14.2 7.5,15.7 7.5,17.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.2,4.8 4.2,6.3 4.2,7.7 4.2,9.2 4.2,10.7 4.2,12.1 4.2,13.6 4.2,15.1 4.2,16.5 4.2,18.0 4.2,19.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.6,7.1 8.6,8.5 8.6,10.0 8.6,11.5 8.6,12.9 8.6,14.4 8.6,15.9 8.6,17.3 8.6,18.8 8.6,20.3 8.6,21.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,6.9 16.5,8.3 16.5,9.8 16.5,11.3 16.5,12.7 16.5,14.2 16.5,15.7 16.5,17.1 16.5,18.6 16.5,20.1 16.5,21.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,6.9 17.9,6.4 19.0,5.8 19.6,5.2 19.8,4.5 19.5,3.9 18.7,3.3 17.4,2.8 15.9,2.4 14.1,2.1 12.1,2.0 10.2,2.1 8.4,2.3 6.8,2.7 5.5,3.2 4.6,3.8 4.2,4.5 4.3,5.1 4.9,5.8 5.9,6.3 7.3,6.8 9.0,7.1 10.9,7.3 12.8,7.3 14.7,7.2 16.5,6.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,8.3 17.9,7.9 19.0,7.3 19.6,6.7 19.8,6.0 19.5,5.4 18.7,4.7 17.4,4.2 15.9,3.8 14.1,3.6 12.1,3.5 10.2,3.5 8.4,3.8 6.8,4.2 5.5,4.7 4.6,5.3 4.2,5.9 4.3,6.6 4.9,7.2 5.9,7.8 7.3,8.3 9.0,8.6 10.9,8.8 12.8,8.8 14.7,8.6 16.5,8.3" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,11.3 17.9,10.8 19.0,10.2 19.6,9.6 19.8,8.9 19.5,8.3 18.7,7.7 17.4,7.2 15.9,6.8 14.1,6.5 12.1,6.4 10.2,6.5 8.4,6.7 6.8,7.1 5.5,7.6 4.6,8.2 4.2,8.9 4.3,9.5 4.9,10.2 5.9,10.7 7.3,11.2 9.0,11.5 10.9,11.7 12.8,11.7 14.7,11.6 16.5,11.3" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,14.2 17.9,13.7 19.0,13.2 19.6,12.5 19.8,11.9 19.5,11.2 18.7,10.6 17.4,10.1 15.9,9.7 14.1,9.4 12.1,9.3 10.2,9.4 8.4,9.6 6.8,10.0 5.5,10.5 4.6,11.1 4.2,11.8 4.3,12.5 4.9,13.1 5.9,13.7 7.3,14.1 9.0,14.5 10.9,14.6 12.8,14.7 14.7,14.5 16.5,14.2" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,15.7 17.9,15.2 19.0,14.6 19.6,14.0 19.8,13.3 19.5,12.7 18.7,12.1 17.4,11.6 15.9,11.2 14.1,10.9 12.1,10.8 10.2,10.9 8.4,11.1 6.8,11.5 5.5,12.0 4.6,12.6 4.2,13.3 4.3,13.9 4.9,14.6 5.9,15.1 7.3,15.6 9.0,15.9 10.9,16.1 12.8,16.1 14.7,16.0 16.5,15.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,18.6 17.9,18.1 19.0,17.6 19.6,16.9 19.8,16.3 19.5,15.6 18.7,15.0 17.4,14.5 15.9,14.1 14.1,13.8 12.1,13.7 10.2,13.8 8.4,14.0 6.8,14.4 5.5,14.9 4.6,15.5 4.2,16.2 4.3,16.9 4.9,17.5 5.9,18.1 7.3,18.5 9.0,18.9 10.9,19.0 12.8,19.1 14.7,18.9 16.5,18.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,21.5 17.9,21.1 19.0,20.5 19.6,19.9 19.8,19.2 19.5,18.6 18.7,17.9 17.4,17.4 15.9,17.0 14.1,16.8 12.1,16.7 10.2,16.7 8.4,17.0 6.8,17.4 5.5,17.9 4.6,18.5 4.2,19.1 4.3,19.8 4.9,20.4 5.9,21.0 7.3,21.5 9.0,21.8 10.9,22.0 12.8,22.0 14.7,21.8 16.5,21.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '</svg>'
    )


class Cone(Cylinder):
    def __init__(
        self,
        u_range: Tuple[float, float] = (0, TAU),
        v_range: Tuple[float, float] = (0, 1),
        *args,
        **kwargs,
    ):
        super().__init__(u_range=u_range, v_range=v_range, *args, **kwargs)

    def uv_func(self, u: float, v: float) -> np.ndarray:
        return np.array([(1 - v) * np.cos(u), (1 - v) * np.sin(u), v])

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="3.0,5.0 3.0,5.2 3.0,5.4 3.1,5.6 4.0,7.2 8.5,15.4 12.0,22.0 13.8,18.7 20.8,5.7 20.9,5.5 21.0,5.3 21.0,5.1 21.0,4.9 21.0,4.7 20.9,4.6 20.8,4.4 20.6,4.2 20.4,4.0 20.2,3.8 20.0,3.6 19.7,3.5 19.4,3.3 19.0,3.2 18.7,3.0 18.3,2.9 17.9,2.7 17.4,2.6 17.0,2.5 16.5,2.4 16.0,2.3 15.5,2.2 14.9,2.2 14.4,2.1 13.8,2.1 13.3,2.0 12.7,2.0 12.2,2.0 11.6,2.0 11.0,2.0 10.5,2.0 9.9,2.1 9.4,2.1 8.8,2.2 8.3,2.3 7.8,2.4 7.3,2.5 6.8,2.6 6.4,2.7 6.0,2.8 5.5,2.9 5.2,3.1 4.8,3.2 4.5,3.4 4.2,3.5 3.9,3.7 3.7,3.9 3.5,4.1 3.3,4.3 3.2,4.4 3.1,4.6 3.0,4.8" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="17.2,7.6 16.6,9.0 16.1,10.5 15.6,11.9 15.1,13.4 14.6,14.8 14.1,16.2 13.5,17.7 13.0,19.1 12.5,20.6 12.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="21.0,4.9 20.1,6.6 19.2,8.4 18.3,10.1 17.4,11.8 16.5,13.5 15.6,15.2 14.7,16.9 13.8,18.6 12.9,20.3 12.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.0,2.3 15.6,4.3 15.2,6.3 14.8,8.2 14.4,10.2 14.0,12.2 13.6,14.1 13.2,16.1 12.8,18.1 12.4,20.0 12.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="6.8,2.6 7.4,4.5 7.9,6.4 8.4,8.4 8.9,10.3 9.4,12.3 9.9,14.2 10.5,16.2 11.0,18.1 11.5,20.1 12.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="3.0,5.2 3.9,6.9 4.8,8.6 5.7,10.3 6.6,11.9 7.5,13.6 8.4,15.3 9.3,17.0 10.2,18.6 11.1,20.3 12.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.0,7.8 8.4,9.3 8.8,10.7 9.2,12.1 9.6,13.5 10.0,14.9 10.4,16.3 10.8,17.8 11.2,19.2 11.6,20.6 12.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.2,7.6 16.6,9.0 16.1,10.5 15.6,11.9 15.1,13.4 14.6,14.8 14.1,16.2 13.5,17.7 13.0,19.1 12.5,20.6 12.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.2,7.6 18.8,7.1 20.1,6.4 20.8,5.7 21.0,4.9 20.6,4.2 19.7,3.5 18.3,2.9 16.5,2.4 14.4,2.1 12.2,2.0 9.9,2.1 7.8,2.4 6.0,2.8 4.5,3.4 3.5,4.1 3.0,4.8 3.1,5.6 3.8,6.3 5.0,7.0 6.6,7.5 8.5,7.9 10.7,8.1 13.0,8.1 15.2,8.0 17.2,7.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.6,9.0 18.2,8.6 19.3,8.0 19.9,7.3 20.1,6.6 19.7,6.0 18.9,5.3 17.6,4.8 16.0,4.4 14.2,4.1 12.1,4.0 10.1,4.1 8.2,4.3 6.6,4.7 5.2,5.2 4.3,5.9 3.9,6.5 4.0,7.2 4.6,7.9 5.7,8.5 7.1,9.0 8.9,9.3 10.8,9.5 12.9,9.5 14.9,9.4 16.6,9.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15.6,11.9 16.8,11.6 17.7,11.1 18.2,10.6 18.3,10.1 18.0,9.5 17.4,9.0 16.4,8.6 15.1,8.3 13.7,8.1 12.1,8.0 10.5,8.1 9.1,8.2 7.8,8.6 6.7,9.0 6.0,9.5 5.7,10.0 5.8,10.5 6.3,11.0 7.1,11.5 8.2,11.9 9.6,12.1 11.1,12.3 12.7,12.3 14.2,12.2 15.6,11.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="14.6,14.8 15.4,14.5 16.0,14.2 16.4,13.9 16.5,13.5 16.3,13.1 15.8,12.7 15.1,12.4 14.2,12.2 13.2,12.1 12.1,12.0 11.0,12.0 9.9,12.2 9.0,12.4 8.2,12.7 7.7,13.0 7.5,13.4 7.6,13.8 7.9,14.2 8.5,14.5 9.3,14.8 10.3,15.0 11.4,15.1 12.5,15.1 13.6,15.0 14.6,14.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="14.1,16.2 14.7,16.0 15.2,15.8 15.5,15.5 15.6,15.2 15.4,14.9 15.1,14.6 14.5,14.3 13.8,14.2 13.0,14.0 12.1,14.0 11.2,14.0 10.3,14.1 9.6,14.3 9.0,14.6 8.6,14.8 8.4,15.1 8.5,15.4 8.7,15.7 9.2,16.0 9.8,16.2 10.6,16.4 11.5,16.5 12.4,16.5 13.3,16.4 14.1,16.2" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="13.0,19.1 13.4,19.0 13.6,18.9 13.8,18.7 13.8,18.6 13.7,18.4 13.5,18.3 13.3,18.2 12.9,18.1 12.5,18.0 12.0,18.0 11.6,18.0 11.2,18.1 10.8,18.2 10.5,18.3 10.3,18.4 10.2,18.6 10.2,18.7 10.4,18.9 10.6,19.0 10.9,19.1 11.3,19.2 11.7,19.2 12.2,19.2 12.6,19.2 13.0,19.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0 12.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '</svg>'
    )


class Line3D(Cylinder):
    def __init__(
        self,
        start: Annotated[Vect3, Example('LEFT * 2')],
        end: Annotated[Vect3, Example('RIGHT * 2')],
        width: PositiveFloat = 0.05,
        resolution: Tuple[int, int] = (21, 25),
        **kwargs
    ):
        axis = end - start
        super().__init__(
            height=get_norm(axis),
            radius=width / 2,
            axis=axis,
            resolution=resolution,
            **kwargs
        )
        self.shift((start + end) / 2)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2.0,7.2 2.0,7.3 2.0,7.4 2.1,7.4 16.8,14.6 21.7,17.0 21.8,17.0 21.8,17.0 21.9,17.0 21.9,16.9 22.0,16.9 22.0,16.8 22.0,16.8 22.0,16.7 22.0,16.6 21.9,16.6 7.2,9.4 2.3,7.0 2.2,7.0 2.2,7.0 2.1,7.0 2.1,7.1 2.0,7.1 2.0,7.2" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="2.2,7.0 3.0,7.4 3.8,7.8 4.6,8.2 5.5,8.6 6.3,9.0 7.1,9.4 7.9,9.8 8.7,10.2 9.5,10.6 10.4,11.0 11.2,11.4 12.0,11.8 12.8,12.2 13.6,12.6 14.5,13.0 15.3,13.4 16.1,13.8 16.9,14.2 17.7,14.6 18.5,15.0 19.4,15.4 20.2,15.8 21.0,16.2 21.8,16.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.3,7.0 3.1,7.4 4.0,7.8 4.8,8.2 5.6,8.6 6.4,9.0 7.2,9.4 8.0,9.8 8.9,10.2 9.7,10.6 10.5,11.0 11.3,11.4 12.1,11.8 13.0,12.2 13.8,12.6 14.6,13.0 15.4,13.4 16.2,13.8 17.1,14.2 17.9,14.6 18.7,15.0 19.5,15.4 20.3,15.8 21.1,16.2 22.0,16.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.3,7.2 3.2,7.6 4.0,8.0 4.8,8.4 5.6,8.8 6.4,9.2 7.3,9.6 8.1,10.0 8.9,10.4 9.7,10.8 10.5,11.2 11.3,11.6 12.2,12.0 13.0,12.4 13.8,12.8 14.6,13.2 15.4,13.6 16.3,14.0 17.1,14.4 17.9,14.8 18.7,15.2 19.5,15.6 20.4,16.0 21.2,16.4 22.0,16.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.2,7.4 3.0,7.8 3.8,8.2 4.6,8.6 5.5,9.0 6.3,9.4 7.1,9.8 7.9,10.2 8.7,10.6 9.5,11.0 10.4,11.4 11.2,11.8 12.0,12.2 12.8,12.6 13.6,13.0 14.5,13.4 15.3,13.8 16.1,14.2 16.9,14.6 17.7,15.0 18.5,15.4 19.4,15.8 20.2,16.2 21.0,16.6 21.8,17.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,7.4 2.9,7.8 3.7,8.2 4.5,8.6 5.3,9.0 6.1,9.4 6.9,9.8 7.8,10.2 8.6,10.6 9.4,11.0 10.2,11.4 11.0,11.8 11.9,12.2 12.7,12.6 13.5,13.0 14.3,13.4 15.1,13.8 16.0,14.2 16.8,14.6 17.6,15.0 18.4,15.4 19.2,15.8 20.0,16.2 20.9,16.6 21.7,17.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,7.2 2.8,7.6 3.6,8.0 4.5,8.4 5.3,8.8 6.1,9.2 6.9,9.6 7.7,10.0 8.6,10.4 9.4,10.8 10.2,11.2 11.0,11.6 11.8,12.0 12.7,12.4 13.5,12.8 14.3,13.2 15.1,13.6 15.9,14.0 16.7,14.4 17.6,14.8 18.4,15.2 19.2,15.6 20.0,16.0 20.8,16.4 21.7,16.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.2,7.0 3.0,7.4 3.8,7.8 4.6,8.2 5.5,8.6 6.3,9.0 7.1,9.4 7.9,9.8 8.7,10.2 9.5,10.6 10.4,11.0 11.2,11.4 12.0,11.8 12.8,12.2 13.6,12.6 14.5,13.0 15.3,13.4 16.1,13.8 16.9,14.2 17.7,14.6 18.5,15.0 19.4,15.4 20.2,15.8 21.0,16.2 21.8,16.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.2,7.0 2.2,7.0 2.3,7.0 2.3,7.0 2.3,7.1 2.4,7.2 2.3,7.2 2.3,7.3 2.3,7.3 2.2,7.4 2.2,7.4 2.1,7.4 2.1,7.4 2.0,7.4 2.0,7.3 2.0,7.2 2.0,7.2 2.0,7.1 2.1,7.1 2.1,7.0 2.2,7.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="5.5,8.6 5.5,8.6 5.6,8.6 5.6,8.6 5.6,8.7 5.6,8.8 5.6,8.8 5.6,8.9 5.6,8.9 5.5,9.0 5.5,9.0 5.4,9.0 5.3,9.0 5.3,9.0 5.3,8.9 5.3,8.8 5.3,8.8 5.3,8.7 5.3,8.7 5.4,8.6 5.5,8.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.7,10.2 8.8,10.2 8.8,10.2 8.9,10.2 8.9,10.3 8.9,10.4 8.9,10.4 8.9,10.5 8.8,10.5 8.8,10.6 8.7,10.6 8.7,10.6 8.6,10.6 8.6,10.6 8.6,10.5 8.5,10.4 8.6,10.4 8.6,10.3 8.6,10.3 8.7,10.2 8.7,10.2" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,11.8 12.1,11.8 12.1,11.8 12.1,11.8 12.2,11.9 12.2,12.0 12.2,12.0 12.1,12.1 12.1,12.1 12.1,12.2 12.0,12.2 11.9,12.2 11.9,12.2 11.9,12.2 11.8,12.1 11.8,12.0 11.8,12.0 11.9,11.9 11.9,11.9 11.9,11.8 12.0,11.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15.3,13.4 15.3,13.4 15.4,13.4 15.4,13.4 15.4,13.5 15.5,13.6 15.4,13.6 15.4,13.7 15.4,13.7 15.3,13.8 15.3,13.8 15.2,13.8 15.2,13.8 15.1,13.8 15.1,13.7 15.1,13.6 15.1,13.6 15.1,13.5 15.2,13.5 15.2,13.4 15.3,13.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="18.5,15.0 18.6,15.0 18.7,15.0 18.7,15.0 18.7,15.1 18.7,15.2 18.7,15.2 18.7,15.3 18.7,15.3 18.6,15.4 18.5,15.4 18.5,15.4 18.4,15.4 18.4,15.4 18.4,15.3 18.4,15.2 18.4,15.2 18.4,15.1 18.4,15.1 18.5,15.0 18.5,15.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="21.8,16.6 21.9,16.6 21.9,16.6 22.0,16.6 22.0,16.7 22.0,16.8 22.0,16.8 22.0,16.9 21.9,16.9 21.9,17.0 21.8,17.0 21.8,17.0 21.7,17.0 21.7,17.0 21.7,16.9 21.6,16.8 21.7,16.8 21.7,16.7 21.7,16.7 21.8,16.6 21.8,16.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '</svg>'
    )


class Disk3D(Surface):
    def __init__(
        self,
        radius: PositiveFloat = 1,
        u_range: Tuple[float, float] = (0, 1),
        v_range: Tuple[float, float] = (0, TAU),
        resolution: Tuple[int, int] = (2, 100),
        **kwargs
    ):
        super().__init__(
            u_range=u_range,
            v_range=v_range,
            resolution=resolution,
            **kwargs,
        )
        self.scale(radius)

    def uv_func(self, u: float, v: float) -> np.ndarray:
        return np.array([
            u * math.cos(v),
            u * math.sin(v),
            0
        ])

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2.0,12.3 2.0,13.0 2.1,13.6 2.2,14.2 2.4,14.8 2.6,15.4 2.8,16.0 3.1,16.6 3.4,17.1 3.8,17.7 4.1,18.2 4.5,18.7 5.0,19.1 5.4,19.6 5.9,20.0 6.5,20.3 7.0,20.7 7.6,21.0 8.1,21.2 8.7,21.5 9.3,21.6 9.9,21.8 10.6,21.9 11.2,22.0 11.8,22.0 12.5,22.0 13.1,21.9 13.7,21.8 14.4,21.7 15.0,21.5 15.6,21.3 16.2,21.1 16.7,20.8 17.3,20.5 17.8,20.1 18.3,19.8 18.8,19.3 19.2,18.9 19.7,18.4 20.1,17.9 20.4,17.4 20.7,16.9 21.0,16.3 21.3,15.7 21.5,15.1 21.7,14.5 21.8,13.9 21.9,13.3 22.0,12.6 22.0,12.0 22.0,11.4 21.9,10.7 21.8,10.1 21.7,9.5 21.5,8.9 21.3,8.3 21.0,7.7 20.7,7.1 20.4,6.6 20.1,6.1 19.7,5.6 19.2,5.1 18.8,4.7 18.3,4.2 17.8,3.9 17.3,3.5 16.7,3.2 16.2,2.9 15.6,2.7 15.0,2.5 14.4,2.3 13.7,2.2 13.1,2.1 12.5,2.0 11.8,2.0 11.2,2.0 10.6,2.1 9.9,2.2 9.3,2.4 8.7,2.5 8.1,2.8 7.6,3.0 7.0,3.3 6.5,3.7 5.9,4.0 5.4,4.4 5.0,4.9 4.5,5.3 4.1,5.8 3.8,6.3 3.4,6.9 3.1,7.4 2.8,8.0 2.6,8.6 2.4,9.2 2.2,9.8 2.1,10.4 2.0,11.0 2.0,11.7" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="22.0,12.0 21.7,9.5 20.7,7.1 19.2,5.1 17.3,3.5 15.0,2.5 12.5,2.0 9.9,2.2 7.6,3.0 5.4,4.4 3.8,6.3 2.6,8.6 2.0,11.0 2.1,13.6 2.8,16.0 4.1,18.2 5.9,20.0 8.1,21.2 10.6,21.9 13.1,21.9 15.6,21.3 17.8,20.1 19.7,18.4 21.0,16.3 21.8,13.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 22.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 17.3,3.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 7.0,3.3" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 2.0,11.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 7.0,20.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 16.7,20.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 22.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '</svg>'
    )


class Square3D(Surface):
    def __init__(
        self,
        side_length: PositiveFloat = 2.0,
        u_range: Tuple[float, float] = (-1, 1),
        v_range: Tuple[float, float] = (-1, 1),
        resolution: Tuple[int, int] = (2, 2),
        **kwargs,
    ):
        super().__init__(
            u_range=u_range, 
            v_range=v_range, 
            resolution=resolution, 
            **kwargs
        )
        self.scale(side_length / 2)

    def uv_func(self, u: float, v: float) -> np.ndarray:
        return np.array([u, v, 0])

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2.0,22.0 22.0,22.0 22.0,2.0 2.0,2.0" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="2.0,22.0 2.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 2.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 2.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 2.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 2.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 2.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="22.0,22.0 22.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 22.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 22.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 22.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 22.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 22.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 22.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,2.0 22.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '</svg>'
    )


def square_to_cube_faces(square: T) -> list[T]:
    radius = square.get_height() / 2
    square.move_to(radius * OUT)
    result = [square.copy()]
    result.extend([
        square.copy().rotate(PI / 2, axis=vect, about_point=ORIGIN)
        for vect in compass_directions(4)
    ])
    result.append(square.copy().rotate(PI, RIGHT, about_point=ORIGIN))
    return result


class Cube(Group):
    def __init__(
        self,
        color: ManimColor = BLUE,
        opacity: Opacity = 1,
        shading: Tuple[float, float, float] = (0.1, 0.5, 0.1),
        square_resolution: Tuple[int, int] = (2, 2),
        side_length: PositiveFloat = 2,
        **kwargs,
    ):
        face = Square3D(
            resolution=square_resolution,
            side_length=side_length,
            color=color,
            opacity=opacity,
            shading=shading,
        )
        super().__init__(*square_to_cube_faces(face), **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,18 10,22 22,19 14,15" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,18 10,22 10,9 2,5" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="10,22 22,19 22,6 10,9" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="14,15 22,19 22,6 14,2" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,18 14,15 14,2 2,5" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,5 10,9 22,6 14,2" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '</svg>'
    )


class Prism(Cube):
    def __init__(
        self,
        width: PositiveFloat = 3.0,
        height: PositiveFloat = 2.0,
        depth: PositiveFloat = 1.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        for dim, value in enumerate([width, height, depth]):
            self.rescale_to_fit(value, dim, stretch=True)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,13 12,18 22,16 12,11" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,13 12,18 12,13 2,8" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="12,18 22,16 22,11 12,13" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="12,11 22,16 22,11 12,6" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,13 12,11 12,6 2,8" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,8 12,13 22,11 12,6" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '</svg>'
    )


class VGroup3D(VGroup):
    def __init__(
        self,
        *vmobjects: VMobject,
        depth_test: bool = True,
        shading: Tuple[float, float, float] = (0.2, 0.2, 0.2),
        **kwargs
    ):
        super().__init__(*vmobjects, **kwargs)
        self.set_shading(*shading)
        if depth_test:
            self.apply_depth_test()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M20.0 5.2Q12.0 5.2 4.0 5.2Q4.0 13.2 4.0 21.2Q12.0 21.2 20.0 21.2Q20.0 13.2 20.0 5.2Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.8 13.2Q20.8 11.4 20.1 9.8Q19.5 8.2 18.2 7.0Q17.0 5.7 15.4 5.1Q13.8 4.4 12.0 4.4Q10.2 4.4 8.6 5.1Q7.0 5.7 5.8 7.0Q4.5 8.2 3.9 9.8Q3.2 11.4 3.2 13.2Q3.2 15.0 3.9 16.6Q4.5 18.2 5.8 19.4Q7.0 20.7 8.6 21.3Q10.2 22.0 12.0 22.0Q13.8 22.0 15.4 21.3Q17.0 20.7 18.2 19.4Q19.5 18.2 20.1 16.6Q20.8 15.0 20.8 13.2Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 2.0Q7.8 9.2 3.7 16.4Q12.0 16.4 20.3 16.4Q16.2 9.2 12.0 2.0Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class VCube(VGroup3D):
    def __init__(
        self,
        side_length: PositiveFloat = 2.0,
        fill_color: ManimColor = BLUE_D,
        fill_opacity: Opacity = 1,
        stroke_width: StrokeWidth = 0,
        **kwargs
    ):
        style = dict(
            fill_color=fill_color,
            fill_opacity=fill_opacity,
            stroke_width=stroke_width,
            **kwargs
        )
        face = Square(side_length=side_length, **style)
        super().__init__(*square_to_cube_faces(face), **style)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M21.8 19.2Q17.8 17.3 13.7 15.3Q7.9 16.7 2.2 18.0Q6.2 20.0 10.3 22.0Q16.1 20.6 21.8 19.2Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.3 22.0Q6.2 20.0 2.2 18.0Q2.2 11.4 2.2 4.8Q6.2 6.7 10.3 8.7Q10.3 15.4 10.3 22.0Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.8 6.0Q21.8 12.6 21.8 19.2Q16.1 20.6 10.3 22.0Q10.3 15.4 10.3 8.7Q16.1 7.3 21.8 6.0Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.8 6.0Q17.8 4.0 13.7 2.0Q13.7 8.6 13.7 15.3Q17.8 17.3 21.8 19.2Q21.8 12.6 21.8 6.0Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.7 15.3Q13.7 8.6 13.7 2.0Q7.9 3.4 2.2 4.8Q2.2 11.4 2.2 18.0Q7.9 16.7 13.7 15.3Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.3 8.7Q6.2 6.7 2.2 4.8Q7.9 3.4 13.7 2.0Q17.8 4.0 21.8 6.0Q16.1 7.3 10.3 8.7Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class VPrism(VCube):
    def __init__(
        self,
        width: PositiveFloat = 3.0,
        height: PositiveFloat = 2.0,
        depth: PositiveFloat = 1.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        for dim, value in enumerate([width, height, depth]):
            self.rescale_to_fit(value, dim, stretch=True)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 16.1Q16.9 13.6 11.8 11.1Q6.9 12.3 2.0 13.5Q7.1 16.0 12.2 18.5Q17.1 17.3 22.0 16.1Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.2 18.5Q7.1 16.0 2.0 13.5Q2.0 10.7 2.0 7.9Q7.1 10.4 12.2 12.9Q12.2 15.7 12.2 18.5Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 10.5Q22.0 13.3 22.0 16.1Q17.1 17.3 12.2 18.5Q12.2 15.7 12.2 12.9Q17.1 11.7 22.0 10.5Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 10.5Q16.9 8.0 11.8 5.5Q11.8 8.3 11.8 11.1Q16.9 13.6 22.0 16.1Q22.0 13.3 22.0 10.5Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.8 11.1Q11.8 8.3 11.8 5.5Q6.9 6.7 2.0 7.9Q2.0 10.7 2.0 13.5Q6.9 12.3 11.8 11.1Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.2 12.9Q7.1 10.4 2.0 7.9Q6.9 6.7 11.8 5.5Q16.9 8.0 22.0 10.5Q17.1 11.7 12.2 12.9Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Dodecahedron(VGroup3D):
    def __init__(
        self,
        fill_color: ManimColor = BLUE_E,
        fill_opacity: Opacity = 1,
        stroke_color: ManimColor = BLUE_E,
        stroke_width: StrokeWidth = 1,
        shading: Tuple[float, float, float] = (0.2, 0.2, 0.2),
        **kwargs,
    ):
        style = dict(
            fill_color=fill_color,
            fill_opacity=fill_opacity,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            shading=shading,
            **kwargs
        )

        # Start by creating two of the pentagons, meeting
        # back to back on the positive x-axis
        phi = (1 + math.sqrt(5)) / 2
        x, y, z = np.identity(3)
        pentagon1 = Polygon(
            np.array([phi, 1 / phi, 0]),
            np.array([1, 1, 1]),
            np.array([1 / phi, 0, phi]),
            np.array([1, -1, 1]),
            np.array([phi, -1 / phi, 0]),
            **style
        )
        pentagon2 = pentagon1.copy().stretch(-1, 2, about_point=ORIGIN)
        pentagon2.reverse_points()
        x_pair = VGroup(pentagon1, pentagon2)
        z_pair = x_pair.copy().apply_matrix(np.array([z, -x, -y]).T)
        y_pair = x_pair.copy().apply_matrix(np.array([y, z, x]).T)

        pentagons = [*x_pair, *y_pair, *z_pair]
        for pentagon in list(pentagons):
            pc = pentagon.copy()
            pc.apply_function(lambda p: -p)
            pc.reverse_points()
            pentagons.append(pc)

        super().__init__(*pentagons, **style)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M20.5 14.0Q20.3 16.0 20.2 18.0Q17.2 20.0 14.1 22.0Q12.3 21.2 10.5 20.4Q12.5 17.9 14.5 15.4Q17.5 14.7 20.5 14.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.5 14.0Q17.5 14.7 14.5 15.4Q12.5 12.3 10.5 9.3Q12.3 6.7 14.1 4.0Q17.2 5.5 20.2 6.9Q20.3 10.5 20.5 14.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.8 13.6Q20.0 15.8 20.2 18.0Q20.3 16.0 20.5 14.0Q20.3 10.5 20.2 6.9Q20.0 6.8 19.8 6.7Q19.8 10.1 19.8 13.6Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.8 13.6Q19.8 10.1 19.8 6.7Q16.6 5.2 13.5 3.6Q11.5 6.1 9.5 8.6Q11.5 11.7 13.5 14.7Q16.6 14.1 19.8 13.6Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.9 20.0Q6.8 18.5 3.8 17.1Q4.0 17.2 4.2 17.3Q7.4 18.8 10.5 20.4Q12.3 21.2 14.1 22.0Q12.0 21.0 9.9 20.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.9 20.0Q12.0 21.0 14.1 22.0Q17.2 20.0 20.2 18.0Q20.0 15.8 19.8 13.6Q16.6 14.1 13.5 14.7Q11.7 17.3 9.9 20.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.5 10.0Q6.5 9.3 9.5 8.6Q11.5 6.1 13.5 3.6Q11.7 2.8 9.9 2.0Q6.8 4.0 3.8 6.0Q3.7 8.0 3.5 10.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.5 10.0Q3.7 13.5 3.8 17.1Q6.8 18.5 9.9 20.0Q11.7 17.3 13.5 14.7Q11.5 11.7 9.5 8.6Q6.5 9.3 3.5 10.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.2 10.4Q4.2 13.9 4.2 17.3Q4.0 17.2 3.8 17.1Q3.7 13.5 3.5 10.0Q3.7 8.0 3.8 6.0Q4.0 8.2 4.2 10.4Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.2 10.4Q7.4 9.9 10.5 9.3Q12.5 12.3 14.5 15.4Q12.5 17.9 10.5 20.4Q7.4 18.8 4.2 17.3Q4.2 13.9 4.2 10.4Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.1 4.0Q12.0 3.0 9.9 2.0Q11.7 2.8 13.5 3.6Q16.6 5.2 19.8 6.7Q20.0 6.8 20.2 6.9Q17.2 5.5 14.1 4.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.1 4.0Q12.3 6.7 10.5 9.3Q7.4 9.9 4.2 10.4Q4.0 8.2 3.8 6.0Q6.8 4.0 9.9 2.0Q12.0 3.0 14.1 4.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Prismify(VGroup3D):
    def __init__(self, vmobject: VMobject, depth: PositiveFloat = 1.0, direction: Vect3 = IN, **kwargs):
        # At the moment, this assume stright edges
        vect = depth * direction
        pieces = [vmobject.copy()]
        points = vmobject.get_anchors()
        for p1, p2 in adjacent_pairs(points):
            wall = VMobject()
            wall.match_style(vmobject)
            wall.set_points_as_corners([p1, p2, p2 + vect, p1 + vect])
            pieces.append(wall)
        top = vmobject.copy()
        top.shift(vect)
        top.reverse_points()
        pieces.append(top)
        super().__init__(*pieces, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M17.6 19.4Q19.2 19.0 20.3 18.4Q21.3 17.8 21.7 17.2Q22.0 16.5 21.6 15.9Q21.2 15.2 20.0 14.7Q18.9 14.1 17.3 13.8Q15.6 13.4 13.7 13.3Q11.8 13.2 9.9 13.3Q8.0 13.5 6.4 13.9Q4.8 14.2 3.7 14.8Q2.7 15.4 2.3 16.0Q2.0 16.7 2.4 17.3Q2.8 18.0 4.0 18.5Q5.1 19.1 6.7 19.4Q8.4 19.8 10.3 19.9Q12.2 20.0 14.1 19.9Q16.0 19.7 17.6 19.4Z" fill="#888888" fill-opacity="0.60" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.6 19.4Q19.0 18.9 20.3 18.4Q20.3 13.8 20.3 9.2Q19.0 9.7 17.6 10.1" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.3 18.4Q21.0 17.8 21.7 17.2Q21.7 12.6 21.7 8.0Q21.0 8.6 20.3 9.2" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.7 17.2Q21.6 16.5 21.6 15.9Q21.6 11.3 21.6 6.7Q21.6 7.3 21.7 8.0" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.6 15.9Q20.8 15.3 20.0 14.7Q20.0 10.1 20.0 5.5Q20.8 6.1 21.6 6.7" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.0 14.7Q18.7 14.2 17.3 13.8Q17.3 9.2 17.3 4.6Q18.7 5.0 20.0 5.5" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.3 13.8Q15.5 13.5 13.7 13.3Q13.7 8.7 13.7 4.1Q15.5 4.3 17.3 4.6" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.7 13.3Q11.8 13.3 9.9 13.3Q9.9 8.7 9.9 4.1Q11.8 4.1 13.7 4.1" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.9 13.3Q8.1 13.6 6.4 13.9Q6.4 9.3 6.4 4.6Q8.1 4.4 9.9 4.1" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.4 13.9Q5.0 14.3 3.7 14.8Q3.7 10.2 3.7 5.6Q5.0 5.1 6.4 4.6" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.7 14.8Q3.0 15.4 2.3 16.0Q2.3 11.4 2.3 6.8Q3.0 6.2 3.7 5.6" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.3 16.0Q2.4 16.7 2.4 17.3Q2.4 12.7 2.4 8.1Q2.4 7.5 2.3 6.8" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.4 17.3Q3.2 17.9 4.0 18.5Q4.0 13.9 4.0 9.3Q3.2 8.7 2.4 8.1" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.0 18.5Q5.3 19.0 6.7 19.4Q6.7 14.8 6.7 10.2Q5.3 9.8 4.0 9.3" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.7 19.4Q8.5 19.7 10.3 19.9Q10.3 15.3 10.3 10.7Q8.5 10.5 6.7 10.2" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.3 19.9Q12.2 19.9 14.1 19.9Q14.1 15.3 14.1 10.7Q12.2 10.7 10.3 10.7" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.1 19.9Q15.9 19.6 17.6 19.4Q17.6 14.7 17.6 10.1Q15.9 10.4 14.1 10.7" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.6 19.4Q17.6 19.4 17.6 19.4Q17.6 14.7 17.6 10.1Q17.6 10.1 17.6 10.1" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.6 10.1Q16.0 10.5 14.1 10.7Q12.2 10.8 10.3 10.7Q8.4 10.6 6.7 10.2Q5.1 9.9 4.0 9.3Q2.8 8.8 2.4 8.1Q2.0 7.5 2.3 6.8Q2.7 6.2 3.7 5.6Q4.8 5.0 6.4 4.6Q8.0 4.3 9.9 4.1Q11.8 4.0 13.7 4.1Q15.6 4.2 17.3 4.6Q18.9 4.9 20.0 5.5Q21.2 6.0 21.6 6.7Q22.0 7.3 21.7 8.0Q21.3 8.6 20.3 9.2Q19.2 9.8 17.6 10.1Z" fill="#888888" fill-opacity="0.60" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
