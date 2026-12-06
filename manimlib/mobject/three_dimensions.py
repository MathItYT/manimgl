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
    # Drawn 24px wide in the editor's shelf: a few lines over a saddle read as a mesh there,
    # 32 lines over a flat square do not
    editor_thumbnail_args = ('ParametricSurface(lambda u, v: np.array([u, v, 0.3 * (u * u - v * v)]), u_range=(-1.2, 1.2), v_range=(-1.2, 1.2))',)
    editor_thumbnail_kwargs = {"resolution": "(8, 8)"}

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
        '<path d="M2.0 11.6L2.7 10.9L3.4 10.2L4.1 9.7L5.0 9.1L5.7 8.7L6.4 8.3L7.1 8.0L7.9 7.8L8.6 7.6L9.3 7.6L10.0 7.6L10.9 7.7L11.6 7.8L12.3 8.0L13.0 8.3L13.8 8.8" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.2 13.4L3.9 12.6L4.6 12.0L5.3 11.4L6.1 10.8L6.8 10.4L7.5 10.1L8.2 9.8L9.1 9.5L9.8 9.4L10.5 9.3L11.2 9.3L12.0 9.4L12.7 9.6L13.4 9.8L14.2 10.1L15.0 10.5" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.3 14.7L5.0 14.0L5.8 13.4L6.5 12.8L7.3 12.2L8.0 11.8L8.7 11.4L9.4 11.1L10.2 10.9L11.0 10.7L11.7 10.7L12.4 10.7L13.2 10.8L13.9 10.9L14.6 11.2L15.3 11.5L16.1 11.9" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5.5 15.7L6.2 15.0L6.9 14.3L7.6 13.7L8.5 13.2L9.2 12.7L9.9 12.4L10.6 12.1L11.4 11.8L12.1 11.7L12.8 11.6L13.5 11.7L14.4 11.7L15.1 11.9L15.8 12.1L16.5 12.4L17.3 12.9" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.7 16.3L7.4 15.5L8.1 14.9L8.8 14.3L9.6 13.7L10.3 13.3L11.0 12.9L11.8 12.7L12.6 12.4L13.3 12.3L14.0 12.2L14.7 12.2L15.5 12.3L16.2 12.5L17.0 12.7L17.7 13.0L18.5 13.4" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.9 16.4L8.6 15.7L9.3 15.1L10.0 14.5L10.8 13.9L11.5 13.5L12.2 13.1L12.9 12.8L13.8 12.6L14.5 12.5L15.2 12.4L15.9 12.4L16.7 12.5L17.4 12.7L18.1 12.9L18.8 13.2L19.7 13.6" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.0 16.2L9.7 15.5L10.4 14.9L11.1 14.3L12.0 13.7L12.7 13.3L13.4 12.9L14.1 12.6L14.9 12.4L15.6 12.2L16.3 12.2L17.1 12.2L17.9 12.3L18.6 12.4L19.3 12.7L20.0 13.0L20.8 13.4" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.2 15.6L10.9 14.9L11.6 14.2L12.3 13.7L13.1 13.1L13.9 12.7L14.6 12.3L15.3 12.0L16.1 11.8L16.8 11.6L17.5 11.6L18.2 11.6L19.0 11.7L19.8 11.8L20.5 12.0L21.2 12.3L22.0 12.8" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.0 11.6L2.6 12.5L3.2 13.4L3.9 14.2L4.5 14.8L5.1 15.4L5.8 15.9L6.3 16.1L7.0 16.4L7.7 16.4L8.2 16.4L8.9 16.3L9.5 16.0L10.2 15.6" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.7 10.0L4.3 10.9L4.9 11.8L5.6 12.6L6.1 13.2L6.8 13.8L7.5 14.3L8.0 14.5L8.7 14.8L9.3 14.8L9.9 14.8L10.6 14.7L11.2 14.4L11.9 14.0" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5.4 8.8L5.9 9.7L6.6 10.6L7.3 11.4L7.8 12.0L8.5 12.6L9.1 13.1L9.7 13.3L10.4 13.6L11.0 13.6L11.6 13.6L12.3 13.5L12.9 13.2L13.6 12.8" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.1 8.0L7.6 8.9L8.3 9.8L8.9 10.6L9.5 11.2L10.2 11.8L10.8 12.3L11.4 12.5L12.1 12.8L12.7 12.8L13.3 12.8L13.9 12.7L14.6 12.4L15.3 12.0" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.7 7.6L9.3 8.5L10.0 9.4L10.6 10.2L11.2 10.8L11.9 11.4L12.5 11.9L13.1 12.1L13.7 12.3L14.4 12.4L15.0 12.4L15.6 12.3L16.3 12.0L16.9 11.6" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.4 7.6L11.0 8.5L11.7 9.4L12.3 10.2L12.9 10.8L13.6 11.4L14.2 11.8L14.8 12.1L15.4 12.3L16.1 12.4L16.7 12.4L17.3 12.3L18.0 12.0L18.6 11.6" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 8.0L12.7 8.9L13.4 9.8L14.0 10.6L14.6 11.2L15.2 11.8L15.9 12.2L16.5 12.5L17.1 12.7L17.8 12.8L18.3 12.8L19.0 12.7L19.7 12.4L20.3 12.0" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.8 8.8L14.4 9.7L15.0 10.6L15.7 11.4L16.3 12.0L16.9 12.6L17.6 13.0L18.2 13.3L18.8 13.5L19.5 13.6L20.0 13.6L20.7 13.4L21.3 13.2L22.0 12.8" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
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
        '<polygon points="2.0,11.9 2.2,13.9 2.8,15.8 3.8,17.7 5.0,19.2 6.4,20.3 7.6,21.0 9.0,21.5 10.0,21.8 11.0,22.0 11.9,22.0 13.1,21.9 13.9,21.8 15.1,21.5 16.3,21.0 17.7,20.2 18.9,19.2 20.3,17.6 21.2,15.9 21.9,13.5 22.0,11.5 21.6,9.3 20.9,7.5 19.7,5.7 18.4,4.3 17.0,3.3 15.8,2.7 14.6,2.3 13.6,2.1 12.5,2.0 11.6,2.0 10.5,2.1 9.6,2.3 8.3,2.7 7.1,3.3 5.7,4.2 4.6,5.3 3.1,7.4 2.5,8.8 2.0,11.3" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="14.4,21.7 15.4,21.3 16.4,20.1 17.2,18.5 17.6,16.5 17.7,14.2 17.5,11.8 16.8,9.3 15.9,7.1 14.8,5.1 13.4,3.6 12.0,2.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="21.9,10.7 21.7,9.5 21.3,8.4 20.8,7.3 20.1,6.4 19.3,5.5 18.4,4.7 17.4,4.0 16.3,3.4 15.1,3.0 13.9,2.7 12.0,2.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="13.6,2.1 13.4,2.1 13.1,2.1 12.8,2.2 12.6,2.3 12.3,2.4 12.0,2.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="9.6,2.3 9.9,2.2 10.2,2.2 10.6,2.2 10.9,2.2 11.3,2.3 11.6,2.4 12.0,2.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.1,13.3 2.0,12.2 2.1,11.0 2.5,9.2 3.0,8.1 3.9,6.6 4.7,5.7 6.1,4.5 7.2,3.8 8.9,3.1 10.1,2.8 12.0,2.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="10.4,21.9 9.4,21.4 8.6,20.4 8.0,18.8 7.7,16.8 7.6,14.5 7.8,12.0 8.3,9.6 9.0,7.2 9.9,5.2 10.9,3.7 12.0,2.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="14.4,21.7 15.4,21.3 16.4,20.1 17.2,18.5 17.6,16.5 17.7,14.2 17.5,11.8 16.8,9.3 15.9,7.1 14.8,5.1 13.4,3.6 12.0,2.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,21.4 12.0,21.4 12.0,21.4 12.0,21.4 12.0,21.4 12.0,21.4 12.0,21.4 12.0,21.4 12.0,21.4 12.0,21.4 12.0,21.4 12.0,21.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="14.8,21.6 15.0,21.5 15.2,21.5 15.5,21.4 15.7,21.3" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.2,21.3 8.6,21.4 9.1,21.6 9.6,21.7 10.1,21.8 10.7,21.8 11.6,21.9 12.2,21.9 12.8,21.9 13.4,21.8 14.0,21.7 14.8,21.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.8,19.4 17.3,19.3 17.7,19.2 18.1,19.0 18.4,18.9 18.7,18.8 19.0,18.6 19.3,18.5 19.6,18.3 19.8,18.1 20.0,18.0 20.1,17.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="3.8,17.7 4.1,18.1 4.8,18.5 5.7,19.0 6.9,19.3 8.3,19.6 9.3,19.8 10.8,19.9 12.4,19.9 14.0,19.8 15.5,19.7 16.8,19.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.7,14.8 18.2,14.7 18.7,14.5 19.6,14.2 20.0,14.1 20.3,13.9 21.0,13.5 21.2,13.3 21.5,13.1 21.8,12.7 21.9,12.5 22.0,12.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,11.9 2.1,12.6 2.6,13.2 3.5,13.8 4.6,14.3 6.0,14.7 8.2,15.2 10.0,15.3 11.8,15.4 13.7,15.4 15.5,15.2 17.7,14.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.0,9.9 17.5,9.8 18.3,9.6 18.7,9.4 19.3,9.1 19.9,8.8 20.1,8.6 20.4,8.3 20.7,7.9 20.7,7.7 20.8,7.3 20.6,7.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="3.4,6.9 3.2,7.4 3.4,8.0 4.0,8.7 4.8,9.2 6.3,9.7 7.6,10.1 9.7,10.4 11.3,10.5 13.5,10.4 15.1,10.3 17.0,9.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15.1,5.6 15.6,5.4 16.1,5.3 16.5,5.1 16.9,4.8 17.2,4.6 17.3,4.3 17.4,4.1 17.3,3.8 17.1,3.5 16.9,3.3 16.4,3.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="7.7,3.0 7.1,3.4 6.7,3.8 6.7,4.3 7.0,4.7 7.6,5.1 8.5,5.5 9.6,5.7 10.9,5.9 12.2,5.9 13.6,5.8 15.1,5.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,2.6 12.0,2.6 12.0,2.6 12.0,2.6 12.0,2.6 12.0,2.6 12.0,2.6 12.0,2.6 12.0,2.6 12.0,2.6 12.0,2.6 12.0,2.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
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
        '<polygon points="2.0,11.9 2.1,12.6 2.2,13.2 2.6,14.0 3.1,14.5 4.0,15.3 4.8,15.7 6.0,16.2 7.4,16.6 9.8,17.0 11.9,17.1 14.5,16.9 16.4,16.6 18.1,16.2 19.1,15.8 20.2,15.2 20.8,14.6 21.4,13.9 21.7,13.3 21.9,12.6 22.0,11.9 21.9,11.0 21.6,10.4 21.1,9.7 20.6,9.2 19.7,8.5 18.8,8.1 17.2,7.5 15.7,7.2 13.2,7.0 11.1,7.0 8.5,7.2 7.1,7.5 5.4,8.0 4.5,8.4 3.5,9.1 2.9,9.6 2.4,10.3 2.2,11.0 2.0,11.8" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="16.9,16.5 17.2,16.4 17.5,16.0 17.7,15.5 17.7,14.8 17.7,14.2 17.5,13.4 17.3,12.9 16.9,12.3 16.6,11.9 16.1,11.7 15.7,11.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.0,11.9 17.0,12.1 17.0,12.2" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="22.0,11.6 21.8,11.0 21.5,10.5 21.0,10.0 20.4,9.7 19.8,9.5 19.0,9.6 18.4,9.8 17.9,10.1 17.4,10.7 17.1,11.2 17.0,11.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="14.2,10.5 14.2,10.6 14.2,10.9 14.3,11.2 14.3,11.3 14.3,11.5 14.4,11.7 14.5,11.9 14.6,11.9 14.7,12.0 14.8,12.1 14.9,12.2" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15.7,7.2 15.6,7.2 15.4,7.3 15.2,7.5 15.0,7.7 14.8,8.0 14.7,8.2 14.5,8.6 14.4,9.1 14.3,9.5 14.2,10.0 14.2,10.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="9.1,10.6 9.1,10.7 9.1,11.0 9.1,11.2 9.0,11.4 9.0,11.6 8.9,11.7 8.8,11.9 8.7,12.1 8.6,12.2 8.5,12.3 8.3,12.3" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="7.1,7.5 7.3,7.4 7.5,7.5 7.8,7.6 8.1,7.8 8.3,8.1 8.5,8.4 8.7,8.8 8.9,9.2 9.0,9.7 9.1,10.1 9.1,10.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,12.4 2.0,11.9 2.2,11.2 2.6,10.6 3.2,10.2 3.7,9.9 4.5,9.8 5.1,9.8 5.8,10.1 6.3,10.5 6.8,11.1 7.0,11.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.3,16.8 8.0,16.7 7.8,16.3 7.7,15.9 7.6,15.2 7.6,14.6 7.7,13.8 7.9,13.3 8.2,12.6 8.4,12.2 8.8,11.9 9.1,11.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.9,16.5 17.2,16.4 17.5,16.0 17.7,15.5 17.7,14.9 17.7,14.2 17.6,13.6 17.3,12.9 17.0,12.4 16.6,11.9 16.2,11.7 15.8,11.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.0,11.9 16.8,11.5 16.3,11.1 15.3,10.7 14.2,10.5 12.7,10.3 11.5,10.3 10.0,10.4 8.9,10.7 7.8,11.1 7.3,11.4 7.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.0,12.8 16.6,12.6 15.7,12.3 14.7,12.1 13.6,12.0 12.5,11.9 11.7,11.9 10.6,11.9 9.5,12.1 8.5,12.3 7.6,12.5 6.9,12.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.0,16.5 17.4,16.4 17.8,16.3 18.2,16.1 18.6,16.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="5.2,15.9 5.9,16.2 6.8,16.4 7.7,16.6 8.7,16.8 9.7,16.9 11.3,17.0 12.4,17.0 13.5,17.0 14.5,16.9 15.6,16.8 17.0,16.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.7,14.8 18.2,14.7 18.7,14.5 19.6,14.2 20.0,14.1 20.3,13.9 21.0,13.5 21.2,13.3 21.5,13.1 21.8,12.7 21.9,12.5 22.0,12.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,11.9 2.1,12.6 2.6,13.2 3.5,13.8 4.6,14.3 6.0,14.7 8.2,15.2 10.0,15.3 11.8,15.4 13.7,15.4 15.5,15.2 17.7,14.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.1,12.5 17.9,12.3 18.7,12.0 19.4,11.7 20.2,11.2 20.5,10.8 20.8,10.4 20.8,10.1 20.7,9.5 20.5,9.1 20.1,8.8 19.2,8.3" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.9,8.2 3.8,8.9 3.2,9.6 3.2,10.3 3.7,11.1 4.8,11.8 6.2,12.3 8.1,12.7 10.2,13.0 12.4,13.0 14.6,12.9 17.1,12.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,11.4 17.8,10.8 18.3,9.8 17.6,8.9 16.1,8.3 13.7,7.9 10.9,7.8 8.4,8.2 6.7,8.8 5.8,9.6 6.0,10.6 7.3,11.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.0,12.0 16.9,11.6 16.3,11.1 15.5,10.8 14.2,10.5 13.0,10.3 11.5,10.3 10.2,10.4 8.9,10.7 8.0,11.0 7.3,11.4 7.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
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
        '<polygon points="4.2,19.3 4.2,19.6 4.5,20.1 4.9,20.4 5.6,20.9 6.2,21.1 7.3,21.5 8.6,21.7 9.5,21.9 10.9,22.0 11.9,22.0 13.3,22.0 14.7,21.8 15.6,21.7 16.9,21.4 17.6,21.2 18.5,20.8 19.2,20.4 19.5,20.0 19.8,19.5 19.8,4.7 19.7,4.2 19.5,3.9 18.9,3.4 18.1,3.0 17.4,2.8 16.3,2.4 15.4,2.3 14.1,2.1 12.6,2.0 11.6,2.0 10.2,2.1 9.3,2.2 7.9,2.4 6.8,2.7 6.1,2.9 5.2,3.3 4.8,3.6 4.4,4.1 4.2,4.6" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="16.5,21.5 16.5,20.1 16.5,18.6 16.5,17.1 16.5,15.7 16.5,14.2 16.5,12.7 16.5,11.3 16.5,9.8 16.5,8.3 16.5,6.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.2,19.5 4.2,18.0 4.2,16.5 4.2,15.1 4.2,13.6 4.2,12.1 4.2,10.7 4.2,9.2 4.2,7.7 4.2,6.3 4.2,4.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.6,21.7 8.6,20.3 8.6,18.8 8.6,17.3 8.6,15.9 8.6,14.4 8.6,12.9 8.6,11.5 8.6,10.0 8.6,8.5 8.6,7.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,21.5 16.5,20.1 16.5,18.6 16.5,17.1 16.5,15.7 16.5,14.2 16.5,12.7 16.5,11.3 16.5,9.8 16.5,8.3 16.5,6.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,21.5 16.9,21.4 17.2,21.3 17.9,21.1 18.2,20.9 18.5,20.8 19.0,20.5 19.2,20.4 19.4,20.2 19.6,19.9 19.7,19.7 19.8,19.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.2,19.3 4.3,19.8 4.7,20.3 5.3,20.7 6.2,21.1 7.3,21.5 9.0,21.8 10.4,21.9 11.9,22.0 13.3,22.0 14.7,21.8 16.5,21.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,20.1 16.9,20.0 17.2,19.8 17.9,19.6 18.2,19.5 18.5,19.3 19.0,19.0 19.2,18.9 19.4,18.7 19.6,18.4 19.7,18.2 19.8,17.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.2,17.8 4.3,18.3 4.7,18.8 5.3,19.3 6.2,19.7 7.3,20.0 9.0,20.3 10.4,20.5 11.9,20.5 13.3,20.5 14.7,20.4 16.5,20.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,17.1 16.9,17.0 17.2,16.9 17.9,16.7 18.2,16.5 18.5,16.4 19.0,16.1 19.2,16.0 19.4,15.8 19.6,15.5 19.7,15.3 19.8,15.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.2,14.9 4.3,15.4 4.7,15.9 5.3,16.3 6.2,16.7 7.3,17.1 9.0,17.4 10.4,17.5 11.9,17.6 13.3,17.6 14.7,17.4 16.5,17.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,14.2 16.9,14.1 17.2,14.0 17.9,13.7 18.2,13.6 18.5,13.5 19.0,13.2 19.2,13.0 19.4,12.9 19.6,12.5 19.7,12.4 19.8,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.2,12.0 4.3,12.5 4.7,12.9 5.3,13.4 6.2,13.8 7.3,14.1 9.0,14.5 10.4,14.6 11.9,14.7 13.3,14.6 14.7,14.5 16.5,14.2" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,12.7 16.9,12.6 17.2,12.5 17.9,12.3 18.2,12.1 18.5,12.0 19.0,11.7 19.2,11.6 19.4,11.4 19.6,11.1 19.7,10.9 19.8,10.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.2,10.5 4.3,11.0 4.7,11.5 5.3,11.9 6.2,12.3 7.3,12.7 9.0,13.0 10.4,13.1 11.9,13.2 13.3,13.2 14.7,13.0 16.5,12.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,9.8 16.9,9.7 17.2,9.6 17.9,9.3 18.2,9.2 18.5,9.1 19.0,8.8 19.2,8.6 19.4,8.5 19.6,8.1 19.7,8.0 19.8,7.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.2,7.6 4.3,8.1 4.7,8.5 5.3,9.0 6.2,9.4 7.3,9.7 9.0,10.1 10.4,10.2 11.9,10.3 13.3,10.2 14.7,10.1 16.5,9.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.5,6.9 16.9,6.8 17.2,6.6 17.9,6.4 18.2,6.3 18.5,6.1 19.0,5.8 19.2,5.7 19.4,5.5 19.6,5.2 19.7,5.0 19.8,4.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.2,4.6 4.3,5.1 4.7,5.6 5.3,6.1 6.2,6.5 7.3,6.8 9.0,7.1 10.4,7.3 11.9,7.3 13.3,7.3 14.7,7.2 16.5,6.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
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
        '<polygon points="3.0,18.9 3.0,19.1 3.1,19.4 3.2,19.6 3.6,20.0 3.8,20.2 4.3,20.5 4.6,20.7 5.3,21.0 5.7,21.1 6.6,21.4 7.0,21.5 8.0,21.7 9.1,21.8 9.6,21.9 10.7,22.0 11.3,22.0 12.4,22.0 13.0,22.0 14.1,21.9 14.6,21.9 15.7,21.7 16.2,21.6 17.2,21.4 17.6,21.3 18.5,21.1 19.2,20.8 19.5,20.6 20.1,20.3 20.3,20.1 20.7,19.7 20.8,19.6 21.0,19.2 21.0,19.0 21.0,18.6 20.9,18.4 15.5,8.6 12.0,2.0 3.2,18.3 3.0,18.7" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="17.2,21.4 16.6,19.5 16.1,17.6 15.6,15.6 15.1,13.7 14.6,11.7 14.1,9.8 13.5,7.8 13.0,5.9 12.5,3.9 12.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="21.0,18.8 20.1,17.1 19.2,15.4 18.3,13.7 17.4,12.1 16.5,10.4 15.6,8.7 14.7,7.0 13.8,5.4 12.9,3.7 12.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="3.0,19.1 3.9,17.4 4.8,15.6 5.7,13.9 6.6,12.2 7.5,10.5 8.4,8.8 9.3,7.1 10.2,5.4 11.1,3.7 12.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.0,21.7 8.4,19.7 8.8,17.7 9.2,15.8 9.6,13.8 10.0,11.8 10.4,9.9 10.8,7.9 11.2,5.9 11.6,4.0 12.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.2,21.4 16.6,19.5 16.1,17.6 15.6,15.6 15.1,13.7 14.6,11.7 14.1,9.8 13.5,7.8 13.0,5.9 12.5,3.9 12.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="17.2,21.4 17.6,21.3 18.5,21.1 18.8,20.9 19.5,20.6 20.1,20.3 20.3,20.1 20.7,19.7 20.9,19.4 21.0,19.2 21.0,18.8 20.9,18.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="3.2,18.3 3.0,18.9 3.1,19.4 3.8,20.2 4.6,20.7 6.1,21.3 7.5,21.6 9.6,21.9 11.3,22.0 13.5,22.0 15.2,21.8 17.2,21.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="16.6,19.5 17.1,19.4 17.8,19.2 18.2,19.0 18.8,18.8 19.3,18.5 19.5,18.3 19.8,18.0 20.0,17.6 20.1,17.5 20.1,17.1 20.0,16.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.1,16.7 3.9,17.2 4.0,17.7 4.6,18.4 5.4,18.8 6.7,19.3 8.0,19.6 9.8,19.9 11.4,20.0 13.4,20.0 14.9,19.8 16.6,19.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15.6,15.6 15.9,15.5 16.5,15.3 16.8,15.2 17.3,15.0 17.7,14.8 17.8,14.7 18.1,14.4 18.2,14.2 18.3,14.0 18.3,13.7 18.2,13.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="5.8,13.4 5.7,13.8 5.8,14.2 6.3,14.7 6.8,15.1 7.9,15.5 8.9,15.7 10.3,15.9 11.5,16.0 13.1,16.0 14.2,15.9 15.6,15.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="14.6,11.7 14.8,11.7 15.2,11.5 15.4,11.5 15.8,11.3 16.0,11.1 16.2,11.1 16.3,10.9 16.5,10.7 16.5,10.6 16.5,10.4 16.4,10.2" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="7.6,10.1 7.5,10.4 7.6,10.7 7.9,11.1 8.3,11.3 9.1,11.6 9.8,11.8 10.8,11.9 11.6,12.0 12.8,12.0 13.6,11.9 14.6,11.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="14.1,9.8 14.2,9.7 14.6,9.6 14.7,9.6 15.0,9.4 15.2,9.3 15.3,9.2 15.5,9.1 15.6,8.9 15.6,8.9 15.6,8.7 15.5,8.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.5,8.5 8.4,8.7 8.5,9.0 8.7,9.3 9.0,9.5 9.7,9.7 10.2,9.8 11.0,10.0 11.7,10.0 12.6,10.0 13.3,9.9 14.1,9.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="13.0,5.9 13.1,5.9 13.3,5.8 13.4,5.8 13.5,5.7 13.6,5.7 13.7,5.6 13.7,5.5 13.8,5.5 13.8,5.4 13.8,5.4 13.8,5.3" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="10.2,5.3 10.2,5.4 10.2,5.5 10.4,5.6 10.5,5.7 10.8,5.9 11.1,5.9 11.5,6.0 11.9,6.0 12.3,6.0 12.6,6.0 13.0,5.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,2.0 12.0,2.0 12.0,2.0 12.0,2.0 12.0,2.0 12.0,2.0 12.0,2.0 12.0,2.0 12.0,2.0 12.0,2.0 12.0,2.0 12.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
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
        '<polyline points="2.2,7.0 3.8,7.8 5.5,8.6 7.1,9.4 8.7,10.2 10.4,11.0 12.8,12.2 14.5,13.0 16.1,13.8 17.7,14.6 19.4,15.4 21.8,16.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,7.1 3.7,7.9 5.3,8.7 6.9,9.5 8.6,10.3 10.2,11.1 12.7,12.3 14.3,13.1 16.0,13.9 17.6,14.7 19.2,15.5 21.7,16.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,7.3 3.6,8.1 5.3,8.9 6.9,9.7 8.6,10.5 10.2,11.3 12.7,12.5 14.3,13.3 15.9,14.1 17.6,14.9 19.2,15.7 21.7,16.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.2,7.0 2.2,7.0 2.1,7.0 2.1,7.1 2.0,7.1 2.0,7.2 2.0,7.2 2.0,7.3 2.0,7.4 2.1,7.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="5.5,8.6 5.5,8.6 5.4,8.6 5.3,8.7 5.3,8.7 5.3,8.8 5.3,8.8 5.3,8.9 5.3,9.0 5.3,9.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.8,10.2 8.7,10.2 8.7,10.2 8.6,10.3 8.6,10.3 8.6,10.4 8.5,10.4 8.6,10.5 8.6,10.6 8.6,10.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.1,11.8 12.0,11.8 11.9,11.8 11.9,11.9 11.9,11.9 11.8,12.0 11.8,12.0 11.8,12.1 11.9,12.2 11.9,12.2" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15.3,13.4 15.3,13.4 15.2,13.4 15.2,13.5 15.1,13.5 15.1,13.6 15.1,13.6 15.1,13.7 15.1,13.8 15.2,13.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="18.6,15.0 18.5,15.0 18.5,15.0 18.4,15.1 18.4,15.1 18.4,15.2 18.4,15.2 18.4,15.3 18.4,15.4 18.4,15.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="21.9,16.6 21.8,16.6 21.8,16.6 21.7,16.7 21.7,16.7 21.7,16.8 21.6,16.8 21.7,16.9 21.7,17.0 21.7,17.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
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
        '<polygon points="2.0,12.3 2.1,13.6 2.6,15.4 3.1,16.6 4.1,18.2 5.0,19.1 6.5,20.3 7.6,21.0 9.3,21.6 10.6,21.9 12.5,22.0 13.7,21.8 15.6,21.3 16.7,20.8 18.3,19.8 19.2,18.9 20.4,17.4 21.0,16.3 21.7,14.5 21.9,13.3 22.0,11.4 21.8,10.1 21.3,8.3 20.7,7.1 19.7,5.6 18.8,4.7 17.3,3.5 16.2,2.9 14.4,2.3 13.1,2.1 11.2,2.0 9.9,2.2 8.1,2.8 7.0,3.3 5.4,4.4 4.5,5.3 3.4,6.9 2.8,8.0 2.2,9.8 2.0,11.7" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0 12.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="22.0,12.0 20.4,6.6 16.2,2.9 10.6,2.1 5.4,4.4 2.4,9.2 2.4,14.8 5.4,19.6 10.6,21.9 16.2,21.1 20.4,17.4 22.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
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
        '<polygon points="2,5 10,9 22,6 14,2" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,18 10,22 10,9 2,5" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="10,22 22,19 22,6 10,9" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="14,15 22,19 22,6 14,2" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,18 14,15 14,2 2,5" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,18 10,22 22,19 14,15" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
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
        '<polygon points="2,8 12,13 22,11 12,6" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,13 12,18 12,13 2,8" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="12,18 22,16 22,11 12,13" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="12,11 22,16 22,11 12,6" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,13 12,11 12,6 2,8" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
        '<polygon points="2,13 12,18 22,16 12,11" fill="#58C4DD" fill-opacity="0.70" stroke="#58C4DD" stroke-width="0.8"/>'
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
        '<path d="M21.8 6.0Q17.8 4.0 13.7 2.0Q7.9 3.4 2.2 4.8Q6.2 6.7 10.3 8.7Q16.1 7.3 21.8 6.0Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.3 8.7Q6.2 6.7 2.2 4.8Q2.2 11.4 2.2 18.0Q6.2 20.0 10.3 22.0Q10.3 15.4 10.3 8.7Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.8 19.2Q21.8 12.6 21.8 6.0Q16.1 7.3 10.3 8.7Q10.3 15.4 10.3 22.0Q16.1 20.6 21.8 19.2Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.8 19.2Q17.8 17.3 13.7 15.3Q13.7 8.6 13.7 2.0Q17.8 4.0 21.8 6.0Q21.8 12.6 21.8 19.2Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.7 2.0Q13.7 8.6 13.7 15.3Q7.9 16.7 2.2 18.0Q2.2 11.4 2.2 4.8Q7.9 3.4 13.7 2.0Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.3 22.0Q6.2 20.0 2.2 18.0Q7.9 16.7 13.7 15.3Q17.8 17.3 21.8 19.2Q16.1 20.6 10.3 22.0Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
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
        '<path d="M22.0 10.5Q16.9 8.0 11.8 5.5Q6.9 6.7 2.0 7.9Q7.1 10.4 12.2 12.9Q17.1 11.7 22.0 10.5Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.2 12.9Q7.1 10.4 2.0 7.9Q2.0 10.7 2.0 13.5Q7.1 16.0 12.2 18.5Q12.2 15.7 12.2 12.9Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 16.1Q22.0 13.3 22.0 10.5Q17.1 11.7 12.2 12.9Q12.2 15.7 12.2 18.5Q17.1 17.3 22.0 16.1Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 16.1Q16.9 13.6 11.8 11.1Q11.8 8.3 11.8 5.5Q16.9 8.0 22.0 10.5Q22.0 13.3 22.0 16.1Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.8 5.5Q11.8 8.3 11.8 11.1Q6.9 12.3 2.0 13.5Q2.0 10.7 2.0 7.9Q6.9 6.7 11.8 5.5Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.2 18.5Q7.1 16.0 2.0 13.5Q6.9 12.3 11.8 11.1Q16.9 13.6 22.0 16.1Q17.1 17.3 12.2 18.5Z" fill="#29ABCA" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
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
        '<path d="M20.5 14.0Q20.3 10.5 20.2 6.9Q17.2 5.5 14.1 4.0Q12.3 6.7 10.5 9.3Q12.5 12.3 14.5 15.4Q17.5 14.7 20.5 14.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.5 14.0Q17.5 14.7 14.5 15.4Q12.5 17.9 10.5 20.4Q12.3 21.2 14.1 22.0Q17.2 20.0 20.2 18.0Q20.3 16.0 20.5 14.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.8 6.7Q20.0 6.8 20.2 6.9Q20.3 10.5 20.5 14.0Q20.3 16.0 20.2 18.0Q20.0 15.8 19.8 13.6Q19.8 10.1 19.8 6.7Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.8 6.7Q19.8 10.1 19.8 13.6Q16.6 14.1 13.5 14.7Q11.5 11.7 9.5 8.6Q11.5 6.1 13.5 3.6Q16.6 5.2 19.8 6.7Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.9 2.0Q6.8 4.0 3.8 6.0Q4.0 8.2 4.2 10.4Q7.4 9.9 10.5 9.3Q12.3 6.7 14.1 4.0Q12.0 3.0 9.9 2.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.9 2.0Q12.0 3.0 14.1 4.0Q17.2 5.5 20.2 6.9Q20.0 6.8 19.8 6.7Q16.6 5.2 13.5 3.6Q11.7 2.8 9.9 2.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.5 10.0Q6.5 9.3 9.5 8.6Q11.5 11.7 13.5 14.7Q11.7 17.3 9.9 20.0Q6.8 18.5 3.8 17.1Q3.7 13.5 3.5 10.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.5 10.0Q3.7 8.0 3.8 6.0Q6.8 4.0 9.9 2.0Q11.7 2.8 13.5 3.6Q11.5 6.1 9.5 8.6Q6.5 9.3 3.5 10.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.2 17.3Q4.2 13.9 4.2 10.4Q4.0 8.2 3.8 6.0Q3.7 8.0 3.5 10.0Q3.7 13.5 3.8 17.1Q4.0 17.2 4.2 17.3Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.2 17.3Q7.4 18.8 10.5 20.4Q12.5 17.9 14.5 15.4Q12.5 12.3 10.5 9.3Q7.4 9.9 4.2 10.4Q4.2 13.9 4.2 17.3Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.1 22.0Q12.0 21.0 9.9 20.0Q11.7 17.3 13.5 14.7Q16.6 14.1 19.8 13.6Q20.0 15.8 20.2 18.0Q17.2 20.0 14.1 22.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.1 22.0Q12.3 21.2 10.5 20.4Q7.4 18.8 4.2 17.3Q4.0 17.2 3.8 17.1Q6.8 18.5 9.9 20.0Q12.0 21.0 14.1 22.0Z" fill="#1C758A" fill-opacity="1.00" stroke="#1C758A" stroke-opacity="1.00" stroke-width="0.6" fill-rule="evenodd" stroke-linejoin="round"/>'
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
        '<path d="M17.6 10.1Q19.2 9.8 20.3 9.2Q21.3 8.6 21.7 8.0Q22.0 7.3 21.6 6.7Q21.2 6.0 20.0 5.5Q18.9 4.9 17.3 4.6Q15.6 4.2 13.7 4.1Q11.8 4.0 9.9 4.1Q8.0 4.3 6.4 4.6Q4.8 5.0 3.7 5.6Q2.7 6.2 2.3 6.8Q2.0 7.5 2.4 8.1Q2.8 8.8 4.0 9.3Q5.1 9.9 6.7 10.2Q8.4 10.6 10.3 10.7Q12.2 10.8 14.1 10.7Q16.0 10.5 17.6 10.1Z" fill="#888888" fill-opacity="0.60" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.6 10.1Q19.0 9.7 20.3 9.2Q20.3 13.8 20.3 18.4Q19.0 18.9 17.6 19.4" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.3 9.2Q21.0 8.6 21.7 8.0Q21.7 12.6 21.7 17.2Q21.0 17.8 20.3 18.4" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.7 8.0Q21.6 7.3 21.6 6.7Q21.6 11.3 21.6 15.9Q21.6 16.5 21.7 17.2" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.6 6.7Q20.8 6.1 20.0 5.5Q20.0 10.1 20.0 14.7Q20.8 15.3 21.6 15.9" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.0 5.5Q18.7 5.0 17.3 4.6Q17.3 9.2 17.3 13.8Q18.7 14.2 20.0 14.7" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.3 4.6Q15.5 4.3 13.7 4.1Q13.7 8.7 13.7 13.3Q15.5 13.5 17.3 13.8" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.7 4.1Q11.8 4.1 9.9 4.1Q9.9 8.7 9.9 13.3Q11.8 13.3 13.7 13.3" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.9 4.1Q8.1 4.4 6.4 4.6Q6.4 9.3 6.4 13.9Q8.1 13.6 9.9 13.3" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.4 4.6Q5.0 5.1 3.7 5.6Q3.7 10.2 3.7 14.8Q5.0 14.3 6.4 13.9" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.7 5.6Q3.0 6.2 2.3 6.8Q2.3 11.4 2.3 16.0Q3.0 15.4 3.7 14.8" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.3 6.8Q2.4 7.5 2.4 8.1Q2.4 12.7 2.4 17.3Q2.4 16.7 2.3 16.0" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.4 8.1Q3.2 8.7 4.0 9.3Q4.0 13.9 4.0 18.5Q3.2 17.9 2.4 17.3" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.0 9.3Q5.3 9.8 6.7 10.2Q6.7 14.8 6.7 19.4Q5.3 19.0 4.0 18.5" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.7 10.2Q8.5 10.5 10.3 10.7Q10.3 15.3 10.3 19.9Q8.5 19.7 6.7 19.4" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.3 10.7Q12.2 10.7 14.1 10.7Q14.1 15.3 14.1 19.9Q12.2 19.9 10.3 19.9" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.1 10.7Q15.9 10.4 17.6 10.1Q17.6 14.7 17.6 19.4Q15.9 19.6 14.1 19.9" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.6 10.1Q17.6 10.1 17.6 10.1Q17.6 14.7 17.6 19.4Q17.6 19.4 17.6 19.4" fill="#888888" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.6 19.4Q16.0 19.7 14.1 19.9Q12.2 20.0 10.3 19.9Q8.4 19.8 6.7 19.4Q5.1 19.1 4.0 18.5Q2.8 18.0 2.4 17.3Q2.0 16.7 2.3 16.0Q2.7 15.4 3.7 14.8Q4.8 14.2 6.4 13.9Q8.0 13.5 9.9 13.3Q11.8 13.2 13.7 13.3Q15.6 13.4 17.3 13.8Q18.9 14.1 20.0 14.7Q21.2 15.2 21.6 15.9Q22.0 16.5 21.7 17.2Q21.3 17.8 20.3 18.4Q19.2 19.0 17.6 19.4Z" fill="#888888" fill-opacity="0.60" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
