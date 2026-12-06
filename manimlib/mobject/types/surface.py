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
        '<polyline points="2.0,22.0 2.0,20.2 2.0,18.4 2.0,16.6 2.0,14.8 2.0,13.0 2.0,11.2 2.0,9.4 2.0,7.6 2.0,5.8 2.0,4.0 2.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="5.2,22.0 5.2,20.2 5.2,18.4 5.2,16.6 5.2,14.8 5.2,13.0 5.2,11.2 5.2,9.4 5.2,7.6 5.2,5.8 5.2,4.0 5.2,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="8.6,22.0 8.6,20.2 8.6,18.4 8.6,16.6 8.6,14.8 8.6,13.0 8.6,11.2 8.6,9.4 8.6,7.6 8.6,5.8 8.6,4.0 8.6,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="12.0,22.0 12.0,20.2 12.0,18.4 12.0,16.6 12.0,14.8 12.0,13.0 12.0,11.2 12.0,9.4 12.0,7.6 12.0,5.8 12.0,4.0 12.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="15.2,22.0 15.2,20.2 15.2,18.4 15.2,16.6 15.2,14.8 15.2,13.0 15.2,11.2 15.2,9.4 15.2,7.6 15.2,5.8 15.2,4.0 15.2,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="18.6,22.0 18.6,20.2 18.6,18.4 18.6,16.6 18.6,14.8 18.6,13.0 18.6,11.2 18.6,9.4 18.6,7.6 18.6,5.8 18.6,4.0 18.6,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="22.0,22.0 22.0,20.2 22.0,18.4 22.0,16.6 22.0,14.8 22.0,13.0 22.0,11.2 22.0,9.4 22.0,7.6 22.0,5.8 22.0,4.0 22.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,22.0 3.8,22.0 5.6,22.0 7.4,22.0 9.2,22.0 11.0,22.0 12.8,22.0 14.6,22.0 16.4,22.0 18.2,22.0 20.0,22.0 22.0,22.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,18.8 3.8,18.8 5.6,18.8 7.4,18.8 9.2,18.8 11.0,18.8 12.8,18.8 14.6,18.8 16.4,18.8 18.2,18.8 20.0,18.8 22.0,18.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,15.4 3.8,15.4 5.6,15.4 7.4,15.4 9.2,15.4 11.0,15.4 12.8,15.4 14.6,15.4 16.4,15.4 18.2,15.4 20.0,15.4 22.0,15.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,12.0 3.8,12.0 5.6,12.0 7.4,12.0 9.2,12.0 11.0,12.0 12.8,12.0 14.6,12.0 16.4,12.0 18.2,12.0 20.0,12.0 22.0,12.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,8.8 3.8,8.8 5.6,8.8 7.4,8.8 9.2,8.8 11.0,8.8 12.8,8.8 14.6,8.8 16.4,8.8 18.2,8.8 20.0,8.8 22.0,8.8" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,5.4 3.8,5.4 5.6,5.4 7.4,5.4 9.2,5.4 11.0,5.4 12.8,5.4 14.6,5.4 16.4,5.4 18.2,5.4 20.0,5.4 22.0,5.4" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
        '<polyline points="2.0,2.0 3.8,2.0 5.6,2.0 7.4,2.0 9.2,2.0 11.0,2.0 12.8,2.0 14.6,2.0 16.4,2.0 18.2,2.0 20.0,2.0 22.0,2.0" fill="none" stroke="#888888" stroke-width="0.7" stroke-opacity="0.85"/>'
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
        '<polygon points="2.0,15.8 12.0,13.4 22.0,10.9 21.5,10.6 20.8,10.3 20.2,10.0 19.5,9.6 18.7,9.3 18.2,9.1 17.6,8.9 16.9,8.7 16.2,8.5 15.6,8.4 15.3,8.3 14.5,8.2 14.0,8.2 13.5,8.2 12.9,8.2 12.6,8.2 12.1,8.2 11.8,8.2 11.1,8.3 10.7,8.4 10.2,8.5 9.8,8.7 9.6,8.8 9.2,9.0 8.9,9.2 8.6,9.4 8.3,9.6 7.9,9.8 7.4,10.3 6.9,10.6 6.6,10.9 6.0,11.5 5.5,11.9 4.8,12.7 4.1,13.4 3.4,14.2 2.1,15.7" fill="#888888" fill-opacity="0.35" stroke="#888888" stroke-width="0.8"/>'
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
