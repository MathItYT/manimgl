from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = '3D & Meshes'

import numpy as np
import trimesh
from pathlib import Path
import hashlib
import tempfile

from PIL import Image

from manimlib.constants import GREY
from manimlib.constants import OUT
from manimlib.mobject.mobject import Mobject
from manimlib.renderer.texture import ImageFile
from manimlib.renderer.drawing import SurfaceDrawing
from manimlib.mobject.mobject import Group
from manimlib.utils.bezier import integer_interpolate
from manimlib.utils.bezier import interpolate
from manimlib.utils.bezier import inverse_interpolate
from manimlib.utils.images import get_full_raster_image_path
from manimlib.utils.images import get_full_three_d_model_path
from manimlib.utils.iterables import listify
from manimlib.utils.iterables import resize_with_interpolation
from manimlib.utils.simple_functions import clip
from manimlib.utils.space_ops import normalize_along_axis
from manimlib.utils.paths import straight_path
from manimlib.renderer.uniform_block import COMMON_UNIFORMS
from manimlib.renderer.uniform_block import uniform_block_dtype

from typing import TYPE_CHECKING
from manimlib.typing import OneOf

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example, ImagePath, ModelPath
    from typing import Callable, Iterable, Sequence, Tuple


    from manimlib.camera.camera import Camera
    from manimlib.typing import ManimColor, Vect3, Vect3Array, Self


def norms_along_axis(vectors: Vect3Array) -> np.ndarray:
    return np.linalg.norm(vectors, axis=-1, keepdims=True)


class Surface(Mobject):
    drawing_class: type = SurfaceDrawing
    shader_file: str = "surface.wgsl"
    # Points are sent as the grid they sample, and the vertex shader works out the mesh
    # over it, expanding each of them into one square's worth of vertices. See
    # inserts/surface_mesh.wgsl
    verts_per_record: int = 6
    data_dtype: np.dtype = np.dtype([
        ('point', np.float32, (3,)),
        ('rgba', np.float32, (4,)),
    ])
    uniform_dtype: np.dtype = uniform_block_dtype(
        *COMMON_UNIFORMS,
        ("resolution", 2),
    )
    # What is_opaque last answered, which it works out afresh whenever the data has moved on
    opaque: bool = True

    def __init__(
        self,
        color: ManimColor = GREY,
        shading: Tuple[float, float, float] = (0.3, 0.2, 0.4),
        depth_test: bool = True,
        u_range: Tuple[float, float] = (0.0, 1.0),
        v_range: Tuple[float, float] = (0.0, 1.0),
        # Resolution counts number of points sampled, which for
        # each coordinate is one more than the the number of
        # rows/columns of approximating squares
        resolution: Tuple[int, int] = (101, 101),
        preferred_creation_axis: int = 1,
        # Only wanted by a surface which folds over itself, see set_sort_to_camera
        sort_to_camera: bool = False,
        **kwargs
    ):
        self.u_range = u_range
        self.v_range = v_range
        # Handed to the uniforms below, which is where it lives from then on, see
        # get_resolution
        self.initial_resolution = resolution
        self.preferred_creation_axis = preferred_creation_axis
        self.sort_to_camera = sort_to_camera
        # Which version of the data the answer below was worked out from, none having been,
        # see is_opaque
        self.opaque_version = 0

        super().__init__(
            **kwargs,
            color=color,
            shading=shading,
            depth_test=depth_test,
        )

    def init_uniforms(self):
        super().init_uniforms()
        self.uniforms["resolution"] = self.initial_resolution

    def get_resolution(self) -> Tuple[int, int]:
        """
        How many rows and columns of points the surface samples. Kept among the uniforms,
        the vertex shader needing it to work the mesh over them out, so this is the one
        place it is written down.
        """
        nu, nv = self.uniforms["resolution"].astype(int)
        return (int(nu), int(nv))

    def set_resolution(self, resolution: Tuple[int, int]) -> Self:
        # It has to match how many points there are, see has_grid
        self.uniforms["resolution"] = resolution
        return self

    def interpolate(
        self,
        mobject1: Mobject,
        mobject2: Mobject,
        alpha: float,
        path_func: Callable[[np.ndarray, np.ndarray, float], np.ndarray] = straight_path
    ) -> Self:
        # A grid of one shape cannot become a grid of another partway, so this one keeps
        # its own, as it keeps its own number of points, which the two have been aligned to
        resolution = self.get_resolution()
        super().interpolate(mobject1, mobject2, alpha, path_func)
        self.set_resolution(resolution)
        return self

    def uv_func(self, u: float, v: float) -> tuple[float, float, float]:
        # To be implemented in subclasses
        return (u, v, 0.0)

    def init_points(self):
        nu, nv = self.get_resolution()
        points = np.apply_along_axis(
            lambda p: self.uv_func(*p), 2, self.get_uv_grid()
        ).reshape((nu * nv, self.dim))
        self.set_points(points)

    def get_uv_grid(self) -> np.array:
        """
        Returns an (nu, nv, 2) array of all pairs of u, v values, where
        (nu, nv) is the resolution
        """
        nu, nv = self.get_resolution()
        u_range = np.linspace(*self.u_range, nu)
        v_range = np.linspace(*self.v_range, nv)
        U, V = np.meshgrid(u_range, v_range, indexing='ij')
        return np.stack([U, V], axis=-1)

    def uv_to_point(self, u, v):
        nu, nv = self.get_resolution()
        verts_by_uv = np.reshape(self.get_points(), (nu, nv, self.dim))

        alpha1 = clip(inverse_interpolate(*self.u_range[:2], u), 0, 1)
        alpha2 = clip(inverse_interpolate(*self.v_range[:2], v), 0, 1)
        scaled_u = alpha1 * (nu - 1)
        scaled_v = alpha2 * (nv - 1)
        u_int = int(scaled_u)
        v_int = int(scaled_v)
        u_int_plus = min(u_int + 1, nu - 1)
        v_int_plus = min(v_int + 1, nv - 1)

        a = verts_by_uv[u_int, v_int, :]
        b = verts_by_uv[u_int, v_int_plus, :]
        c = verts_by_uv[u_int_plus, v_int, :]
        d = verts_by_uv[u_int_plus, v_int_plus, :]

        u_res = scaled_u % 1
        v_res = scaled_v % 1
        return interpolate(
            interpolate(a, b, v_res),
            interpolate(c, d, v_res),
            u_res
        )

    def has_grid(self) -> bool:
        """
        Whether the points held really are a grid of the resolution recorded. An imported
        mesh is not, nor is a surface whose points have been resized by something which
        knows nothing of the grid.
        """
        nu, nv = self.get_resolution()
        return nu > 1 and nv > 1 and len(self.data) == nu * nv

    def resample(self, resolution: Tuple[int, int]) -> Self:
        """
        Samples the surface over a grid of a different shape, interpolating along each
        direction between the points it holds, so that its shape survives the change.
        """
        nu, nv = self.get_resolution()
        new_nu, new_nv = resolution
        # Every field of a record being a float32, the whole of it is resampled in one
        # pass rather than one per field, see StructuredArray.floats
        grid = self.data.floats.reshape((nu, nv, -1))
        grid = resize_with_interpolation(grid, new_nu)
        grid = resize_with_interpolation(grid.transpose(1, 0, 2), new_nv)
        data = np.zeros(new_nu * new_nv, dtype=self.data.dtype)
        data.view(np.float32).reshape((new_nu * new_nv, -1))[:] = \
            grid.transpose(1, 0, 2).reshape((new_nu * new_nv, -1))
        self.set_resolution(resolution)
        self.set_data(data)
        return self

    def align_points(self, mobject: Mobject) -> Self:
        """
        Two surfaces are brought to a common number of points by sampling each over the
        finer of their two grids. Padding out whichever holds fewer, as mobjects are
        aligned in general, would leave its grid stretched out of shape, with rows of
        points repeated and a mesh of slivers between them.
        """
        both = (self, mobject)
        if not all(isinstance(mob, Surface) and mob.has_grid() for mob in both):
            return super().align_points(mobject)
        if self.get_resolution() == mobject.get_resolution():
            return super().align_points(mobject)
        resolution = tuple(map(max, zip(*(mob.get_resolution() for mob in both))))
        for mob in both:
            mob.resample(resolution)
        return self

    def min_opacity(self) -> float:
        """The least opaque any point of the surface is"""
        return float(self.data["rgba"][:, 3].min()) if len(self.data) else 1.0

    def is_opaque(self) -> bool:
        """
        Whether nothing behind the surface shows through it, which decides whether its
        triangles have to be drawn in order, see SurfaceDrawing.

        Asked once a frame, so worked out only when the data has been written to since the last
        ask. It cannot be settled in set_opacity instead: a surface fading in or transforming
        has its alpha interpolated straight into the array, passing no setter.
        """
        version = self.data.version
        if version != self.opaque_version:
            self.opaque_version = version
            self.opaque = self.min_opacity() >= 1
        return self.opaque

    def get_triangles(self) -> Tuple[np.ndarray, Vect3Array]:
        """
        Which vertex each triangle of the mesh starts at, and where the middle of it sits, for
        whatever wants them in an order of its own, see SurfaceDrawing.

        A grid of points is expanded into two triangles per square, taking the corners the
        vertex shader gives them, see inserts/surface_mesh.wgsl. Points which are no grid, as
        an imported mesh's are, are already three to a triangle.

        The middle rather than a corner, cheap as a corner would be, since which corner comes
        first is whatever the parametrization wound first, and nothing which sorts by these
        must depend on that.
        """
        points = self.data["point"]
        if not self.has_grid():
            triangles = len(points) // 3
            corners = points[:3 * triangles].reshape((triangles, 3, 3))
            return 3 * np.arange(triangles), corners.mean(axis=1)

        nu, nv = self.get_resolution()
        grid = points.reshape((nu, nv, 3))
        middles = np.array([
            grid[:-1, :-1] + grid[1:, :-1] + grid[:-1, 1:],
            grid[:-1, 1:] + grid[1:, :-1] + grid[1:, 1:],
        ]).reshape((-1, 3)) / 3
        squares = np.arange(nu - 1)[:, np.newaxis] * nv + np.arange(nv - 1)
        firsts = 6 * squares + np.array([[[0]], [[3]]])
        return firsts.reshape(-1), middles

    def set_sort_to_camera(self, sort: bool = True) -> Self:
        """
        Asks for the surface's triangles to be drawn furthest from the camera first, whether or
        not it can be seen through. One which can be is drawn that way regardless, so this is
        really for turning it off, and for scenes written when it had to be asked for.
        """
        for mob in self.get_family():
            if isinstance(mob, Surface):
                mob.sort_to_camera = sort
        return self

    def always_sort_to_camera(self, camera=None) -> Self:
        # Kept for the scenes which call it. Nothing needs the camera any more, nor an
        # updater to do the sorting, see set_sort_to_camera
        return self.set_sort_to_camera()

    def get_unit_normals(self) -> Vect3Array:
        """
        Which way the surface faces at each of its points, from the directions it runs
        in either way from there. The same thing the vertex shader works out, see
        inserts/surface_mesh.wgsl, for the sake of anything in python which wants it.
        """
        nu, nv = self.get_resolution()
        grid = self.get_points().reshape((nu, nv, 3))
        du = np.gradient(grid, axis=0)
        dv = np.gradient(grid, axis=1)
        # A row or column of the grid may be a single point, as at the pole of a sphere,
        # where stepping along it gets nowhere. Stepping one row or column over does,
        # either side serving for whichever end of the grid it happens to be.
        for shift in (-1, 1):
            du = np.where(norms_along_axis(du) < 1e-8, np.roll(du, shift, axis=1), du)
            dv = np.where(norms_along_axis(dv) < 1e-8, np.roll(dv, shift, axis=0), dv)
        return normalize_along_axis(np.cross(du, dv).reshape((nu * nv, 3)), 1)

    def pointwise_become_partial(
        self,
        smobject: "Surface",
        a: float,
        b: float,
        axis: int | None = None
    ) -> Self:
        assert isinstance(smobject, Surface)
        if axis is None:
            axis = self.preferred_creation_axis
        if a <= 0 and b >= 1:
            self.match_points(smobject)
            return self

        nu, nv = smobject.get_resolution()
        self.data['point'] = self.get_partial_points_array(
            smobject.data['point'], a, b,
            (nu, nv, 3),
            axis=axis
        )
        return self

    def get_partial_points_array(
        self,
        points: Vect3Array,
        a: float,
        b: float,
        resolution: Sequence[int],
        axis: int
    ) -> Vect3Array:
        if len(points) == 0:
            return points
        nu, nv = resolution[:2]
        points = points.reshape(resolution).copy()
        max_index = resolution[axis] - 1
        lower_index, lower_residue = integer_interpolate(0, max_index, a)
        upper_index, upper_residue = integer_interpolate(0, max_index, b)
        if axis == 0:
            points[:lower_index] = interpolate(
                points[lower_index],
                points[lower_index + 1],
                lower_residue
            )
            points[upper_index + 1:] = interpolate(
                points[upper_index],
                points[upper_index + 1],
                upper_residue
            )
        else:
            shape = (nu, 1, resolution[2])
            points[:, :lower_index] = interpolate(
                points[:, lower_index],
                points[:, lower_index + 1],
                lower_residue
            ).reshape(shape)
            points[:, upper_index + 1:] = interpolate(
                points[:, upper_index],
                points[:, upper_index + 1],
                upper_residue
            ).reshape(shape)
        return points.reshape((nu * nv, *resolution[2:]))

    def color_by_uv_function(self, uv_to_color: Callable[[Vect2], Color]):
        uv_grid = self.get_uv_grid()
        self.set_rgba_array_by_color([
            uv_to_color(u, v)
            for u, v in uv_grid.reshape(-1, 2)
        ])
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2.0,22.0 22.0,22.0 22.0,2.0 2.0,2.0" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="2.0,22.0 2.0,21.2 2.0,20.4 2.0,19.6 2.0,18.8 2.0,18.0 2.0,17.2 2.0,16.4 2.0,15.6 2.0,14.8 2.0,14.0 2.0,13.2 2.0,12.4 2.0,11.6 2.0,10.8 2.0,10.0 2.0,9.2 2.0,8.4 2.0,7.6 2.0,6.8 2.0,6.0 2.0,5.2 2.0,4.4 2.0,3.6 2.0,2.8 2.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="5.2,22.0 5.2,21.2 5.2,20.4 5.2,19.6 5.2,18.8 5.2,18.0 5.2,17.2 5.2,16.4 5.2,15.6 5.2,14.8 5.2,14.0 5.2,13.2 5.2,12.4 5.2,11.6 5.2,10.8 5.2,10.0 5.2,9.2 5.2,8.4 5.2,7.6 5.2,6.8 5.2,6.0 5.2,5.2 5.2,4.4 5.2,3.6 5.2,2.8 5.2,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.6,22.0 8.6,21.2 8.6,20.4 8.6,19.6 8.6,18.8 8.6,18.0 8.6,17.2 8.6,16.4 8.6,15.6 8.6,14.8 8.6,14.0 8.6,13.2 8.6,12.4 8.6,11.6 8.6,10.8 8.6,10.0 8.6,9.2 8.6,8.4 8.6,7.6 8.6,6.8 8.6,6.0 8.6,5.2 8.6,4.4 8.6,3.6 8.6,2.8 8.6,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,22.0 12.0,21.2 12.0,20.4 12.0,19.6 12.0,18.8 12.0,18.0 12.0,17.2 12.0,16.4 12.0,15.6 12.0,14.8 12.0,14.0 12.0,13.2 12.0,12.4 12.0,11.6 12.0,10.8 12.0,10.0 12.0,9.2 12.0,8.4 12.0,7.6 12.0,6.8 12.0,6.0 12.0,5.2 12.0,4.4 12.0,3.6 12.0,2.8 12.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15.2,22.0 15.2,21.2 15.2,20.4 15.2,19.6 15.2,18.8 15.2,18.0 15.2,17.2 15.2,16.4 15.2,15.6 15.2,14.8 15.2,14.0 15.2,13.2 15.2,12.4 15.2,11.6 15.2,10.8 15.2,10.0 15.2,9.2 15.2,8.4 15.2,7.6 15.2,6.8 15.2,6.0 15.2,5.2 15.2,4.4 15.2,3.6 15.2,2.8 15.2,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="18.6,22.0 18.6,21.2 18.6,20.4 18.6,19.6 18.6,18.8 18.6,18.0 18.6,17.2 18.6,16.4 18.6,15.6 18.6,14.8 18.6,14.0 18.6,13.2 18.6,12.4 18.6,11.6 18.6,10.8 18.6,10.0 18.6,9.2 18.6,8.4 18.6,7.6 18.6,6.8 18.6,6.0 18.6,5.2 18.6,4.4 18.6,3.6 18.6,2.8 18.6,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="22.0,22.0 22.0,21.2 22.0,20.4 22.0,19.6 22.0,18.8 22.0,18.0 22.0,17.2 22.0,16.4 22.0,15.6 22.0,14.8 22.0,14.0 22.0,13.2 22.0,12.4 22.0,11.6 22.0,10.8 22.0,10.0 22.0,9.2 22.0,8.4 22.0,7.6 22.0,6.8 22.0,6.0 22.0,5.2 22.0,4.4 22.0,3.6 22.0,2.8 22.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 2.8,22.0 3.6,22.0 4.4,22.0 5.2,22.0 6.0,22.0 6.8,22.0 7.6,22.0 8.4,22.0 9.2,22.0 10.0,22.0 10.8,22.0 11.6,22.0 12.4,22.0 13.2,22.0 14.0,22.0 14.8,22.0 15.6,22.0 16.4,22.0 17.2,22.0 18.0,22.0 18.8,22.0 19.6,22.0 20.4,22.0 21.2,22.0 22.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,18.8 2.8,18.8 3.6,18.8 4.4,18.8 5.2,18.8 6.0,18.8 6.8,18.8 7.6,18.8 8.4,18.8 9.2,18.8 10.0,18.8 10.8,18.8 11.6,18.8 12.4,18.8 13.2,18.8 14.0,18.8 14.8,18.8 15.6,18.8 16.4,18.8 17.2,18.8 18.0,18.8 18.8,18.8 19.6,18.8 20.4,18.8 21.2,18.8 22.0,18.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,15.4 2.8,15.4 3.6,15.4 4.4,15.4 5.2,15.4 6.0,15.4 6.8,15.4 7.6,15.4 8.4,15.4 9.2,15.4 10.0,15.4 10.8,15.4 11.6,15.4 12.4,15.4 13.2,15.4 14.0,15.4 14.8,15.4 15.6,15.4 16.4,15.4 17.2,15.4 18.0,15.4 18.8,15.4 19.6,15.4 20.4,15.4 21.2,15.4 22.0,15.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,12.0 2.8,12.0 3.6,12.0 4.4,12.0 5.2,12.0 6.0,12.0 6.8,12.0 7.6,12.0 8.4,12.0 9.2,12.0 10.0,12.0 10.8,12.0 11.6,12.0 12.4,12.0 13.2,12.0 14.0,12.0 14.8,12.0 15.6,12.0 16.4,12.0 17.2,12.0 18.0,12.0 18.8,12.0 19.6,12.0 20.4,12.0 21.2,12.0 22.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,8.8 2.8,8.8 3.6,8.8 4.4,8.8 5.2,8.8 6.0,8.8 6.8,8.8 7.6,8.8 8.4,8.8 9.2,8.8 10.0,8.8 10.8,8.8 11.6,8.8 12.4,8.8 13.2,8.8 14.0,8.8 14.8,8.8 15.6,8.8 16.4,8.8 17.2,8.8 18.0,8.8 18.8,8.8 19.6,8.8 20.4,8.8 21.2,8.8 22.0,8.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,5.4 2.8,5.4 3.6,5.4 4.4,5.4 5.2,5.4 6.0,5.4 6.8,5.4 7.6,5.4 8.4,5.4 9.2,5.4 10.0,5.4 10.8,5.4 11.6,5.4 12.4,5.4 13.2,5.4 14.0,5.4 14.8,5.4 15.6,5.4 16.4,5.4 17.2,5.4 18.0,5.4 18.8,5.4 19.6,5.4 20.4,5.4 21.2,5.4 22.0,5.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,2.0 2.8,2.0 3.6,2.0 4.4,2.0 5.2,2.0 6.0,2.0 6.8,2.0 7.6,2.0 8.4,2.0 9.2,2.0 10.0,2.0 10.8,2.0 11.6,2.0 12.4,2.0 13.2,2.0 14.0,2.0 14.8,2.0 15.6,2.0 16.4,2.0 17.2,2.0 18.0,2.0 18.8,2.0 19.6,2.0 20.4,2.0 21.2,2.0 22.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '</svg>'
    )


class ParametricSurface(Surface):
    def __init__(
        self,
        uv_func: Annotated[Callable[[float, float], Iterable[float]], Example('lambda u, v: np.array([u, v, np.sin(u) * np.cos(v)])')],
        u_range: tuple[float, float] = (0, 1),
        v_range: tuple[float, float] = (0, 1),
        **kwargs
    ):
        self.passed_uv_func = uv_func
        super().__init__(u_range=u_range, v_range=v_range, **kwargs)

    def uv_func(self, u, v):
        return self.passed_uv_func(u, v)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2.0,5.7 2.1,5.9 2.3,6.4 2.7,7.3 3.2,8.3 3.5,8.9 3.9,9.7 4.1,10.2 4.4,10.7 4.6,11.3 4.8,11.6 5.0,12.1 5.3,12.6 5.5,13.1 5.8,13.6 6.0,13.9 6.1,14.2 6.2,14.4 6.4,14.8 6.7,15.3 6.9,15.8 7.1,16.1 7.3,16.4 7.4,16.5 7.6,16.9 7.8,17.2 7.8,17.4 8.0,17.7 8.1,17.8 8.2,17.9 8.3,18.1 8.4,18.3 8.5,18.5 8.8,18.9 8.9,19.1 9.0,19.3 9.2,19.5 9.2,19.7 9.3,19.8 9.4,19.9 9.6,20.2 9.7,20.3 9.8,20.5 9.9,20.6 10.1,20.9 10.2,21.0 10.2,21.1 10.4,21.1 10.5,21.0 10.6,21.0 10.7,21.0 10.8,20.9 10.9,20.9 11.2,20.8 11.3,20.8 11.4,20.8 11.6,20.7 11.9,20.6 12.0,20.5 12.1,20.5 12.4,20.4 12.5,20.4 12.6,20.3 12.8,20.2 13.1,20.1 13.2,20.0 13.3,20.0 13.4,19.9 13.5,19.9 13.6,19.8 13.9,19.7 14.0,19.6 14.1,19.6 14.4,19.4 14.5,19.4 14.6,19.3 14.7,19.2 14.8,19.1 14.9,19.1 15.1,19.0 15.2,18.9 15.3,18.9 15.4,18.8 15.5,18.7 15.6,18.6 15.9,18.5 16.0,18.4 16.1,18.3 16.4,18.1 16.5,18.0 16.7,17.9 16.8,17.8 16.9,17.7 17.2,17.5 17.3,17.4 17.5,17.2 17.8,17.0 18.0,16.9 18.2,16.7 18.5,16.5 18.7,16.3 18.8,16.1 19.1,15.9 19.2,15.8 19.3,15.7 19.4,15.6 19.6,15.4 19.8,15.3 19.9,15.2 20.1,15.0 20.2,14.8 20.4,14.7 20.5,14.6 20.7,14.4 20.9,14.1 21.3,13.8 21.4,13.7 21.6,13.4 22.0,13.1 13.8,2.9 13.5,3.0 12.6,3.2 11.1,3.5 5.5,4.9 3.1,5.5 2.1,5.7" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
        '<polyline points="2.0,5.7 2.5,5.6 2.9,5.5 3.4,5.4 3.9,5.3 4.4,5.2 4.8,5.0 5.3,4.9 5.8,4.8 6.2,4.7 6.7,4.6 7.2,4.5 7.6,4.4 8.1,4.3 8.6,4.1 9.1,4.0 9.5,3.9 10.0,3.8 10.5,3.7 10.9,3.6 11.4,3.5 11.9,3.4 12.4,3.2 12.8,3.1 13.3,3.0 13.8,2.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="3.3,8.5 3.8,8.4 4.3,8.3 4.7,8.2 5.2,8.0 5.7,7.9 6.1,7.8 6.6,7.6 7.1,7.5 7.6,7.4 8.0,7.2 8.5,7.1 9.0,6.9 9.4,6.8 9.9,6.6 10.4,6.4 10.8,6.3 11.3,6.1 11.8,6.0 12.3,5.8 12.7,5.6 13.2,5.4 13.7,5.3 14.1,5.1 14.6,4.9 15.1,4.7" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="4.7,11.4 5.2,11.3 5.7,11.2 6.1,11.1 6.6,10.9 7.1,10.8 7.5,10.6 8.0,10.5 8.5,10.3 9.0,10.1 9.4,9.9 9.9,9.8 10.4,9.6 10.8,9.4 11.3,9.2 11.8,9.0 12.2,8.8 12.7,8.5 13.2,8.3 13.7,8.1 14.1,7.8 14.6,7.6 15.1,7.4 15.5,7.1 16.0,6.9 16.5,6.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="6.1,14.2 6.6,14.1 7.1,14.0 7.5,13.8 8.0,13.7 8.5,13.5 8.9,13.3 9.4,13.2 9.9,13.0 10.4,12.8 10.8,12.6 11.3,12.3 11.8,12.1 12.2,11.9 12.7,11.6 13.2,11.4 13.6,11.1 14.1,10.8 14.6,10.6 15.1,10.3 15.5,10.0 16.0,9.7 16.5,9.4 16.9,9.1 17.4,8.7 17.9,8.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="7.4,16.6 7.9,16.5 8.4,16.4 8.8,16.3 9.3,16.1 9.8,15.9 10.3,15.7 10.7,15.5 11.2,15.3 11.7,15.1 12.1,14.9 12.6,14.6 13.1,14.4 13.6,14.1 14.0,13.8 14.5,13.5 15.0,13.2 15.4,12.9 15.9,12.6 16.4,12.2 16.8,11.9 17.3,11.5 17.8,11.2 18.3,10.8 18.7,10.4 19.2,10.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.8,19.0 9.3,18.9 9.8,18.8 10.2,18.6 10.7,18.4 11.2,18.3 11.7,18.1 12.1,17.8 12.6,17.6 13.1,17.4 13.5,17.1 14.0,16.8 14.5,16.5 15.0,16.2 15.4,15.9 15.9,15.6 16.4,15.2 16.8,14.9 17.3,14.5 17.8,14.1 18.2,13.7 18.7,13.3 19.2,12.9 19.7,12.5 20.1,12.1 20.6,11.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="10.2,21.1 10.7,21.0 11.2,20.8 11.6,20.7 12.1,20.5 12.6,20.3 13.1,20.1 13.5,19.9 14.0,19.6 14.5,19.4 14.9,19.1 15.4,18.8 15.9,18.5 16.4,18.1 16.8,17.8 17.3,17.4 17.8,17.0 18.2,16.7 18.7,16.3 19.2,15.8 19.6,15.4 20.1,15.0 20.6,14.5 21.1,14.0 21.5,13.6 22.0,13.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,5.7 2.3,6.4 2.7,7.1 3.0,7.8 3.3,8.5 3.6,9.2 4.0,9.9 4.3,10.6 4.6,11.3 5.0,11.9 5.3,12.6 5.6,13.2 6.0,13.9 6.3,14.5 6.6,15.1 6.9,15.8 7.3,16.4 7.6,16.9 7.9,17.5 8.3,18.1 8.6,18.6 8.9,19.1 9.2,19.7 9.6,20.2 9.9,20.6 10.2,21.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="3.9,5.3 4.2,6.0 4.5,6.7 4.9,7.3 5.2,8.0 5.5,8.7 5.9,9.4 6.2,10.1 6.5,10.7 6.8,11.4 7.2,12.1 7.5,12.7 7.8,13.4 8.2,14.0 8.5,14.6 8.8,15.2 9.2,15.8 9.5,16.4 9.8,16.9 10.1,17.5 10.5,18.0 10.8,18.6 11.1,19.1 11.5,19.6 11.8,20.0 12.1,20.5" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="5.9,4.8 6.2,5.5 6.5,6.1 6.9,6.8 7.2,7.5 7.5,8.1 7.9,8.8 8.2,9.4 8.5,10.1 8.8,10.7 9.2,11.4 9.5,12.0 9.8,12.6 10.2,13.2 10.5,13.8 10.8,14.4 11.2,15.0 11.5,15.6 11.8,16.1 12.1,16.6 12.5,17.2 12.8,17.7 13.1,18.2 13.5,18.6 13.8,19.1 14.1,19.6" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="7.9,4.3 8.2,4.9 8.5,5.6 8.9,6.2 9.2,6.8 9.5,7.5 9.9,8.1 10.2,8.7 10.5,9.3 10.8,9.9 11.2,10.5 11.5,11.1 11.8,11.7 12.2,12.3 12.5,12.9 12.8,13.4 13.2,14.0 13.5,14.5 13.8,15.0 14.1,15.5 14.5,16.0 14.8,16.5 15.1,17.0 15.5,17.4 15.8,17.9 16.1,18.3" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="9.8,3.9 10.1,4.4 10.4,5.0 10.8,5.6 11.1,6.2 11.4,6.8 11.7,7.4 12.1,7.9 12.4,8.5 12.7,9.1 13.1,9.6 13.4,10.2 13.7,10.7 14.0,11.2 14.4,11.8 14.7,12.3 15.0,12.8 15.4,13.3 15.7,13.8 16.0,14.3 16.4,14.7 16.7,15.2 17.0,15.6 17.3,16.0 17.7,16.5 18.0,16.9" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="11.8,3.4 12.1,3.9 12.4,4.4 12.8,5.0 13.1,5.5 13.4,6.0 13.7,6.5 14.1,7.0 14.4,7.5 14.7,8.0 15.1,8.5 15.4,9.0 15.7,9.5 16.0,10.0 16.4,10.5 16.7,10.9 17.0,11.4 17.4,11.8 17.7,12.3 18.0,12.7 18.4,13.1 18.7,13.5 19.0,13.9 19.3,14.3 19.7,14.7 20.0,15.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="13.8,2.9 14.1,3.4 14.4,3.8 14.8,4.3 15.1,4.7 15.4,5.2 15.7,5.6 16.1,6.0 16.4,6.5 16.7,6.9 17.1,7.4 17.4,7.8 17.7,8.2 18.0,8.6 18.4,9.0 18.7,9.4 19.0,9.8 19.4,10.2 19.7,10.6 20.0,11.0 20.4,11.4 20.7,11.7 21.0,12.1 21.3,12.4 21.7,12.7 22.0,13.1" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '</svg>'
    )


class TexturedSurface(Surface):
    shader_file: str = "textured_surface.wgsl"
    data_dtype: np.dtype = np.dtype([
        ('point', np.float32, (3,)),
        ('im_coords', np.float32, (2,)),
        ('opacity', np.float32, (1,)),
    ])
    uniform_dtype: np.dtype = uniform_block_dtype(
        *COMMON_UNIFORMS,
        ("resolution", 2),
        ("num_textures", 1),
    )

    def __init__(
        self,
        uv_surface: Surface,
        image_file: Annotated[ImagePath, Example('"texture.png"')],
        dark_image_file: str | None = None,
        **kwargs
    ):
        if not isinstance(uv_surface, Surface):
            raise Exception("uv_surface must be of type Surface")
        # Set texture information
        if dark_image_file is None:
            dark_image_file = image_file
            self.num_textures = 1
        else:
            self.num_textures = 2

        textures = {
            "LightTexture": ImageFile(get_full_raster_image_path(image_file)),
            "DarkTexture": ImageFile(get_full_raster_image_path(dark_image_file)),
        }

        self.uv_surface = uv_surface
        self.uv_func = uv_surface.uv_func
        self.u_range: Tuple[float, float] = uv_surface.u_range
        self.v_range: Tuple[float, float] = uv_surface.v_range
        self.initial_resolution: Tuple[int, int] = uv_surface.get_resolution()
        super().__init__(
            textures=textures,
            shading=tuple(uv_surface.shading),
            **kwargs
        )

    def init_points(self):
        surf = self.uv_surface
        nu, nv = surf.get_resolution()
        self.resize_points(surf.get_num_points())
        self.set_resolution(surf.get_resolution())
        self.data['point'] = surf.data['point']
        self.data['opacity'][:, 0] = surf.data["rgba"][:, 3]
        self.data["im_coords"] = np.array([
            [u, v]
            for u in np.linspace(0, 1, nu)
            for v in np.linspace(1, 0, nv)  # Reverse y-direction
        ])

    def set_image_coords_by_uv_func(self, uv_func) -> Self:
        """
        uv_func takes in a pair (u, v), and returns a new pair (u', v') used
        for coordinates when reading from the texture
        """
        nu, nv = self.uv_surface.get_resolution()
        self.data["im_coords"] = np.array([
            uv_func(u, v)
            for u in np.linspace(0, 1, nu)
            for v in np.linspace(1, 0, nv)  # Reverse y-direction
        ])
        return self

    def init_uniforms(self):
        super().init_uniforms()
        self.uniforms["num_textures"] = self.num_textures

    def min_opacity(self) -> float:
        # Where a Surface keeps a color per point, this keeps an opacity and takes the color
        # from its image. An image with transparency of its own is not accounted for.
        return float(self.data["opacity"].min()) if len(self.data) else 1.0

    def set_opacity(self, opacity: float | Iterable[float], recurse=True) -> Self:
        op_arr = np.array(listify(opacity))
        with self.data.being_written() as data:
            data["opacity"][:, 0] = resize_with_interpolation(op_arr, len(self.data))
        return self

    def set_color(
        self,
        color: ManimColor | Iterable[ManimColor] | None,
        opacity: float | Iterable[float] | None = None,
        recurse: bool = True
    ) -> Self:
        if opacity is not None:
            self.set_opacity(opacity)
        return self

    def pointwise_become_partial(
        self,
        tsmobject: "TexturedSurface",
        a: float,
        b: float,
        axis: int | None = None
    ) -> Self:
        if axis is None:
            axis = self.preferred_creation_axis
        super().pointwise_become_partial(tsmobject, a, b, axis)
        with self.data.being_written() as data:
            data["im_coords"][:] = tsmobject.data["im_coords"]
        if a <= 0 and b >= 1:
            return self
        nu, nv = tsmobject.get_resolution()
        im_coords[:] = self.get_partial_points_array(
            im_coords, a, b, (nu, nv, 2), axis
        )
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z M12 12l8-4.5 M12 12v9 M12 12L4 7.5" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class TexturedGeometry(Mobject):
    drawing_class = SurfaceDrawing
    shader_file = "textured_surface.wgsl"

    verts_per_record = 1

    data_dtype = np.dtype([
        ("point", np.float32, (3,)),
        ("im_coords", np.float32, (2,)),
        ("opacity", np.float32, (1,)),
        ("rgba", np.float32, (4,)),
    ])

    uniform_dtype = uniform_block_dtype(
        *COMMON_UNIFORMS,
        ("resolution", 2),
        ("num_textures", 1),
    )

    def __init__(
        self,
        geometry: trimesh.Trimesh,
        texture_file: Annotated[ImagePath | None, OneOf("texture")] = None,
        texture_image: Annotated[Any, OneOf("texture")] = None,
        color: Annotated[ManimColor, OneOf("texture")] = (1.0, 1.0, 1.0, 1.0),
        **kwargs,
    ):
        self.sort_to_camera = False
        if not isinstance(geometry, trimesh.Trimesh):
            raise TypeError(
                "geometry must be trimesh.Trimesh"
            )

        self.geometry = geometry
        self.texture_file = texture_file
        self.initial_resolution = (0, 0)
        self.num_textures = 1

        if texture_image is not None:
            texture_file = self._save_texture_image(texture_image)

        elif texture_file is None:
            texture_file = self._make_color_texture(color)

        texture_file = Path(texture_file)

        self.textures = {
            "LightTexture": ImageFile(texture_file),
            "DarkTexture": ImageFile(texture_file),
        }

        super().__init__(
            textures=self.textures,
            **kwargs,
        )

    def init_uniforms(self):
        super().init_uniforms()
        self.uniforms["resolution"] = (0, 0)
        self.uniforms["num_textures"] = 1

    def init_points(self):
        geometry = self.geometry

        uv = getattr(geometry.visual, "uv", None)

        if uv is None or len(uv) != len(geometry.vertices):
            uv = np.zeros(
                (len(geometry.vertices), 2),
                dtype=np.float32,
            )

        uv = np.asarray(uv, dtype=np.float32).copy()

        # OBJ UV origin is conventionally bottom-left while the
        # image coordinate system used by Manim is top-left.
        uv[:, 1] = 1.0 - uv[:, 1]

        self.vertex_indices = np.asarray(
            geometry.faces,
            dtype=np.int64,
        ).reshape(-1)

        points = np.asarray(
            geometry.vertices,
            dtype=np.float32,
        )[self.vertex_indices]

        self.set_points(points)

        self.data["im_coords"] = uv[self.vertex_indices]
        self.data["rgba"][:, :] = 0.0
        self.data["opacity"][:, 0] = self._get_material_opacity()

    def is_opaque(self) -> bool:
        return self._get_material_opacity() >= 1.0

    def _get_material_opacity(self):
        material = getattr(
            self.geometry.visual,
            "material",
            None,
        )

        if material is None:
            return 1.0

        diffuse = getattr(material, "diffuse", None)

        if diffuse is not None:
            diffuse = np.asarray(diffuse)

            if diffuse.size >= 4:
                alpha = float(diffuse[3])

                if diffuse.dtype == np.uint8:
                    alpha /= 255.0

                return alpha

        return 1.0

    @staticmethod
    def _make_color_texture(color):
        rgba = np.asarray(color, dtype=np.float32)

        if rgba.size == 3:
            rgba = np.append(rgba, 1.0)

        rgba = np.clip(rgba[:4], 0.0, 1.0)
        rgba8 = np.round(rgba * 255).astype(np.uint8)

        return TexturedGeometry._save_texture_image(
            Image.fromarray(
                rgba8.reshape((1, 1, 4)),
                "RGBA",
            )
        )

    @staticmethod
    def _save_texture_image(image):
        if not isinstance(image, Image.Image):
            raise TypeError(
                "texture_image must be a PIL.Image.Image"
            )

        image = image.convert("RGBA")

        digest = hashlib.sha1(
            image.tobytes()
        ).hexdigest()

        directory = (
            Path(tempfile.gettempdir())
            / "manimgl_obj_materials"
        )
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        filename = directory / f"{digest}.png"

        if not filename.exists():
            image.save(filename, "PNG")

        return filename

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z M12 12l8-4.5 M12 12v9 M12 12L4 7.5" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class ThreeDModel(Group):
    def __init__(
        self,
        obj_file: Annotated[ModelPath, Example('"model.obj"')],
        height=3,
        **kwargs,
    ):
        super().__init__(**kwargs)

        obj_file = Path(
            get_full_three_d_model_path(obj_file)
        ).resolve()

        if not obj_file.exists():
            raise OSError(
                f"OBJ file not found: {obj_file}"
            )

        scene = trimesh.load(
            str(obj_file),
            force="scene",
            process=False,
            maintain_order=True,
        )

        if not isinstance(scene, trimesh.Scene):
            raise TypeError(
                f"Expected trimesh.Scene, got {type(scene)!r}"
            )

        for geometry in scene.geometry.values():
            if not isinstance(geometry, trimesh.Trimesh):
                continue

            texture_image = None
            color = (1.0, 1.0, 1.0, 1.0)

            visual = getattr(
                geometry,
                "visual",
                None,
            )

            material = getattr(
                visual,
                "material",
                None,
            )

            if material is not None:
                # -------------------------------------------------
                # map_Kd
                # -------------------------------------------------
                image = getattr(
                    material,
                    "image",
                    None,
                )

                if image is not None:
                    texture_image = image

                # -------------------------------------------------
                # Kd
                # -------------------------------------------------
                diffuse = getattr(
                    material,
                    "diffuse",
                    None,
                )

                if diffuse is not None:
                    diffuse = np.asarray(
                        diffuse,
                        dtype=np.float32,
                    )

                    if diffuse.max(initial=0) > 1.0:
                        diffuse /= 255.0

                    if diffuse.size == 3:
                        diffuse = np.append(
                            diffuse,
                            1.0,
                        )

                    color = diffuse[:4]

            # No SimpleMaterial? Try vertex/face colors.
            if material is None and visual is not None:
                main_color = getattr(
                    visual,
                    "main_color",
                    None,
                )

                if main_color is not None:
                    main_color = np.asarray(
                        main_color,
                        dtype=np.float32,
                    )

                    if main_color.max(initial=0) > 1.0:
                        main_color /= 255.0

                    if main_color.size == 3:
                        main_color = np.append(
                            main_color,
                            1.0,
                        )

                    color = main_color[:4]

            self.add(
                TexturedGeometry(
                    geometry,
                    texture_image=texture_image,
                    color=color,
                    shading=(0.3, 0.2, 0.4),
                    depth_test=True,
                )
            )

        self.apply_depth_test()
        self.set_height(height)
        self.center()
    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z M12 12l8-4.5 M12 12v9 M12 12L4 7.5" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )
