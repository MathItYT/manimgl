"""
Mobjects made solid and reshaped in 3D as they play, as a stack of modifiers does in Blender:

    logo = Mesh3D(Text("manim"), Extrude(0.4), Displace("rocks.png", strength=0.15, side="both"))
    ball = Mesh3D(Sphere(resolution=(101, 51)), Displace(Noise(scale=6, speed=0.5), strength=0.2))
    wave = Mesh3D(Square(4), Displace(lambda u, v, t: np.sin(8 * u + 2 * t) / 2, strength=0.3))
    ribbon = Mesh3D(Rectangle(6, 1), Twist(PI), Bend(PI / 2))

    self.play(AnimateModifier(logo, logo.modifiers[1], strength=0.4))

What a Mesh3D starts from, its source, is any mobject: a flat one, a circle, a letter, a whole
text or svg, has its fill turned into a mesh of triangles fine enough for displacing, and its
stroke, where the fill does not cover it, into a strip as wide as it is drawn; a surface,
a sphere or torus or anything made of them like a cube, has its grid of points used as it is,
so that how fine it is follows the surface's resolution. The modifiers are then applied in
order, each to what the last one made:

    Extrude(depth, offset)          a solid: the sheet, a copy of it behind, and walls between
    Displace(map, strength, side)   each point moved along the way the surface faces there
    Twist(angle, axis)              turned about an axis, more the further along it
    Bend(angle, axis, toward)       curled into an arc
    Taper(factor, axis)             narrowed or widened along an axis

A displacement map is an image, white raised and black lowered, middle grey staying where it is,
an array of heights, a function of where on the mobject, u and v from 0 to 1 across it, and
optionally of the time t, or Noise. Its side is "front", the way the source faces, "back", or
"both": a flat sheet displaced on both sides becomes a solid of its own, each side raised the
opposite way, and an extruded one has its front and back displaced alike.

An animation of the source plays on the mesh with animate_source, the source never showing
itself:

    self.play(logo.animate_source(Write))             # the outline traced in 3D, then filled
    self.play(logo.animate_source(Transform, Text("3D")))

Everything is worked out again whenever a modifier or the source changes, or every frame for a
map which changes with time; moving, turning and scaling the mesh, or animating it as any other
mobject, needs none of that. A modifier's settings are its attributes, and changing them, or
animating them with AnimateModifier, is all it takes.

The mesh is lit as a surface is, see Mobject.set_shading, smoothly across each side and with
sharp edges where walls meet them.
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = '3D & Meshes'

import inspect
import os

import numpy as np

from manimlib.animation.animation import Animation
from manimlib.constants import DEGREES, OUT, PI, RIGHT, UP
from manimlib.mobject.mobject import Mobject
from manimlib.renderer.drawing import SurfaceDrawing
from manimlib.renderer.uniform_block import COMMON_UNIFORMS
from manimlib.renderer.uniform_block import uniform_block_dtype
from manimlib.typing import init_redirect
from manimlib.utils.color import color_to_rgb
from manimlib.typing import UnsignedFloat

from typing import TYPE_CHECKING
from manimlib.typing import Vect3Array

if TYPE_CHECKING:
    from manimlib.typing import Angle, Annotated, Example, ModelPath, Widget
    from typing import Callable, Sequence
    from manimlib.mobject.materials import PBRMaterial
    from manimlib.typing import ManimColor, Self, Vect3

__all__ = [
    "Mesh3D", "Modifier", "Extrude", "Displace", "Twist", "Bend", "Taper",
    "HeightMap", "Noise", "AnimateModifier", "SourceAnimation", "TriangleMesh",
]


# Height maps

class HeightMap(object):
    """
    How high a surface is raised at each place on it, u and v from 0 to 1 across it, at time t.
    `midlevel` is the height which leaves it where it is.
    """
    midlevel: float = 0.0
    animated: bool = False

    def __call__(self, u: np.ndarray, v: np.ndarray, t: float = 0.0, coords: np.ndarray | None = None) -> np.ndarray:
        """`coords`: where each point is in the mobject, from 0 to 1 across its largest side"""
        raise NotImplementedError

    def signature(self) -> tuple:
        return (id(self),)


class _ImageHeight(HeightMap):
    """Brightness of an image, or the values of an array, stretched over u and v"""
    midlevel = 0.5

    def __init__(self, source):
        if isinstance(source, np.ndarray):
            array = source.astype(np.float64)
            if array.ndim == 3:
                array = array[..., :3].mean(axis=2)
            if array.max() > 1.0:
                array = array / 255.0
        else:
            from PIL import Image
            if isinstance(source, Image.Image):
                image = source
            else:
                from manimlib.utils.images import get_full_raster_image_path
                image = Image.open(get_full_raster_image_path(str(source)))
            array = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
        self.array = array

    def __call__(self, u, v, t=0.0, coords=None):
        h, w = self.array.shape
        # v runs up the mobject and the image's rows down it
        x = np.clip(u, 0, 1) * (w - 1)
        y = (1 - np.clip(v, 0, 1)) * (h - 1)
        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)
        fx, fy = x - x0, y - y0
        a = self.array
        top = a[y0, x0] * (1 - fx) + a[y0, x1] * fx
        bottom = a[y1, x0] * (1 - fx) + a[y1, x1] * fx
        return top * (1 - fy) + bottom * fy


class _FunctionHeight(HeightMap):
    """A function of u and v, or of u, v and t, working on arrays of them"""

    def __init__(self, function: Callable):
        self.function = function
        try:
            count = len(inspect.signature(function).parameters)
        except (TypeError, ValueError):
            count = 2
        self.takes_time = count >= 3
        self.animated = self.takes_time

    def __call__(self, u, v, t=0.0, coords=None):
        args = (u, v, t) if self.takes_time else (u, v)
        try:
            result = np.asarray(self.function(*args), dtype=np.float64)
        except (TypeError, ValueError):
            result = None
        if result is None or result.shape != np.shape(u):
            result = np.vectorize(self.function, otypes=[float])(*args)
        return result


class Noise(HeightMap):
    """
    Smooth random hills, from -1 to 1: `scale` of them across the mobject, `octaves` layers of
    ever finer ones each `persistence` times as high, drifting at `speed` with time.

    Laid through space rather than over u and v, so that it runs on across the edges of a cube
    and round a sphere without a seam or a stretch.
    """

    def __init__(
        self,
        scale: float = 4.0,
        octaves: int = 4,
        persistence: float = 0.5,
        speed: float = 0.0,
        seed: int = 0,
    ):
        self.scale = scale
        self.octaves = max(int(octaves), 1)
        self.persistence = persistence
        self.speed = speed
        self.seed = seed
        rng = np.random.default_rng(seed)
        self._perm = np.concatenate([rng.permutation(256)] * 2)
        self._values = rng.uniform(-1, 1, 256)

    @property
    def animated(self) -> bool:
        return self.speed != 0

    def signature(self) -> tuple:
        return (self.scale, self.octaves, self.persistence, self.speed, self.seed)

    def _lattice(self, i, j, k):
        p = self._perm
        return self._values[p[p[p[i & 255] + (j & 255)] + (k & 255)]]

    def _value_noise(self, x, y, z):
        xi, yi, zi = (np.floor(c).astype(int) for c in (x, y, z))
        fx, fy, fz = x - xi, y - yi, z - zi
        sx, sy, sz = (f * f * (3 - 2 * f) for f in (fx, fy, fz))
        result = 0.0
        for dx in (0, 1):
            wx = sx if dx else 1 - sx
            for dy in (0, 1):
                wy = sy if dy else 1 - sy
                for dz in (0, 1):
                    wz = sz if dz else 1 - sz
                    result = result + wx * wy * wz * self._lattice(xi + dx, yi + dy, zi + dz)
        return result

    def __call__(self, u, v, t=0.0, coords=None):
        if coords is None:
            coords = np.stack([u, v, np.zeros(np.shape(u))], axis=1)
        total = np.zeros(np.shape(u))
        amplitude, frequency, norm = 1.0, 1.0, 0.0
        drift = t * self.speed
        for octave in range(self.octaves):
            total += amplitude * self._value_noise(
                coords[:, 0] * self.scale * frequency + 17.3 * octave + drift,
                coords[:, 1] * self.scale * frequency + 31.7 * octave,
                coords[:, 2] * self.scale * frequency + 5.1 * octave + drift * 0.7,
            )
            norm += amplitude
            amplitude *= self.persistence
            frequency *= 2.0
        return total / norm


def as_height_map(source) -> HeightMap:
    if isinstance(source, HeightMap):
        return source
    if callable(source):
        return _FunctionHeight(source)
    return _ImageHeight(source)


# The mesh as the modifiers see it

class _Work(object):
    """
    A mesh partway through the stack: shared vertices, with where on the mobject each sits,
    its color and the way the surface faced there when it was made, and triangles in groups
    lit apart from one another: "front", "back" and "wall".
    """

    def __init__(self, points, uv, rgba, normals, front_faces, coords=None):
        self.points = np.asarray(points, dtype=np.float64)
        # Where each point was in the mobject before any modifier, see HeightMap
        self.coords = np.asarray(coords if coords is not None else np.zeros_like(self.points), dtype=np.float64)
        self.uv = np.asarray(uv, dtype=np.float64)
        self.rgba = np.asarray(rgba, dtype=np.float64)
        self.normals = np.asarray(normals, dtype=np.float64)
        self.faces = {"front": np.asarray(front_faces, dtype=np.int64).reshape(-1, 3)}
        # Which layer each vertex is in: 0 the front, 1 the back
        self.layer = np.zeros(len(self.points), dtype=np.int8)
        # Which part each vertex came from, for parts worked out together, see
        # Mesh3D._build_by_parts
        self.part = np.zeros(len(self.points), dtype=np.int64)
        # Where on the images each corner of a group's triangles is, for groups whose corners
        # are not where their vertices are on the mobject: the walls, see add_back
        self.corner_uv: dict[str, np.ndarray] = {}
        # How many scene units one unit of u and of v spans, for laying images over walls at
        # the same size as over the faces
        self.uv_span = np.ones(2)

    @property
    def has_back(self) -> bool:
        return "back" in self.faces

    def center(self) -> np.ndarray:
        if len(self.points) == 0:
            return np.zeros(3)
        return (self.points.min(axis=0) + self.points.max(axis=0)) / 2

    def boundary_edges(self) -> np.ndarray:
        """The front's edges which only one of its triangles has, each the way it runs"""
        faces = self.faces["front"]
        if len(faces) == 0:
            return np.zeros((0, 2), dtype=np.int64)
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        n = int(edges.max()) + 1
        key = np.minimum(edges[:, 0], edges[:, 1]) * n + np.maximum(edges[:, 0], edges[:, 1])
        _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
        return edges[counts[inverse] == 1]

    def add_back(self, front_shift: float, back_shift: float) -> None:
        """A copy of the front behind it, facing the other way, joined to it by walls"""
        n = len(self.points)
        walls = self.boundary_edges()
        self.points = np.concatenate([
            self.points + front_shift * self.normals,
            self.points + back_shift * self.normals,
        ])
        self.uv = np.concatenate([self.uv, self.uv])
        self.coords = np.concatenate([self.coords, self.coords])
        self.rgba = np.concatenate([self.rgba, self.rgba])
        self.normals = np.concatenate([self.normals, self.normals])
        self.layer = np.concatenate([self.layer, np.ones(n, dtype=np.int8)])
        self.part = np.concatenate([self.part, self.part])
        self.faces["back"] = self.faces["front"][:, ::-1] + n
        if len(walls):
            a, b = walls[:, 0], walls[:, 1]
            self.faces["wall"] = np.concatenate([
                np.stack([a, a + n, b], axis=1),
                np.stack([b, a + n, b + n], axis=1),
            ])
            # Images run round the walls, u along the edge and v across the depth, as large as
            # over the faces, rather than smeared from the faces' edges
            along = _boundary_arc_length(self.points[:n], walls) / self.uv_span[0]
            depth = abs(front_shift - back_shift) / self.uv_span[1]
            ua, ub = along[a], along[b]
            # A loop's last edge closes back to its start, where the length starts over
            ub = np.where(ub < ua, ua + np.linalg.norm(self.points[b] - self.points[a], axis=1) / self.uv_span[0], ub)
            front_v, back_v = np.full(len(a), depth), np.zeros(len(a))
            first = np.stack([
                np.stack([ua, front_v], axis=1), np.stack([ua, back_v], axis=1),
                np.stack([ub, front_v], axis=1),
            ], axis=1)
            second = np.stack([
                np.stack([ub, front_v], axis=1), np.stack([ua, back_v], axis=1),
                np.stack([ub, back_v], axis=1),
            ], axis=1)
            self.corner_uv["wall"] = np.concatenate([first, second])


def _boundary_arc_length(points: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """How far along its loop of boundary edges each vertex is, from where the loop starts"""
    length = np.zeros(len(points))
    following = dict(zip(edges[:, 0].tolist(), edges[:, 1].tolist()))
    done = set()
    for start in edges[:, 0].tolist():
        if start in done:
            continue
        total, vertex = 0.0, start
        while vertex not in done and vertex in following:
            done.add(vertex)
            length[vertex] = total
            nxt = following[vertex]
            total += float(np.linalg.norm(points[nxt] - points[vertex]))
            vertex = nxt
    return length


# Modifiers

class Modifier(object):
    """One step of a Mesh3D's stack, see the module's docstring"""
    # Whether it changes with time, and so has the mesh worked out again every frame
    animated: bool = False
    # Whether it works on each part of the mesh on its own, given only where on the whole
    # mobject that part is: then only the parts which changed are worked out again, see
    # Mesh3D.refresh. One which looks at the whole mesh, its middle or its length, is not.
    local: bool = False

    def apply(self, work: _Work, t: float) -> None:
        raise NotImplementedError

    def signature(self) -> tuple:
        values = []
        for key, value in sorted(vars(self).items()):
            if isinstance(value, HeightMap):
                value = value.signature()
            elif isinstance(value, np.ndarray):
                value = tuple(np.round(value.ravel(), 9))
            values.append((key, value))
        return (type(self).__name__, tuple(values))

    def copy(self) -> Modifier:
        result = object.__new__(type(self))
        result.__dict__.update(self.__dict__)
        return result


class Extrude(Modifier):
    """
    A solid from a sheet: the sheet moved `depth` along the way it faces, a copy of it behind,
    and walls joining their edges. `offset` says where the source sits in it, from -1, at its
    front, through 0, its middle, to 1, at its back. For a surface this thickens its skin.
    """

    local = True

    def __init__(self, depth: UnsignedFloat = 0.5, offset: float = 0.0):
        self.depth = depth
        self.offset = offset

    def apply(self, work, t):
        if work.has_back:
            return
        front = self.depth * (1 + self.offset) / 2
        back = -self.depth * (1 - self.offset) / 2
        work.add_back(front, back)


class Displace(Modifier):
    """
    Each point moved along the way the surface faces there, as high as `map` says there
    above its midlevel, times `strength`, see the module's docstring.

    side: "front", the way the source faces, "back", or "both"
    midlevel: the height left where it is: middle grey for an image, 0 otherwise
    """
    local = True

    def __init__(
        self,
        map,
        strength: float = 0.3,
        side: str = "front",
        midlevel: float | None = None,
    ):
        if side not in ("front", "back", "both"):
            raise ValueError(f'side is "front", "back" or "both", not {side!r}')
        self.map = as_height_map(map)
        self.strength = strength
        self.side = side
        self.midlevel = midlevel

    @property
    def animated(self) -> bool:
        return self.map.animated

    def apply(self, work, t):
        if self.side == "both" and not work.has_back:
            work.add_back(0.0, 0.0)
        mid = self.map.midlevel if self.midlevel is None else self.midlevel
        height = (self.map(work.uv[:, 0], work.uv[:, 1], t, work.coords) - mid) * self.strength
        # The back faces the other way, and is raised that way
        direction = np.where(work.layer == 1, -1.0, 1.0)
        if not work.has_back and self.side == "back":
            direction = -direction
        moved = np.ones(len(work.points), dtype=bool)
        if work.has_back and self.side != "both":
            moved = work.layer == (0 if self.side == "front" else 1)
        offset = (height * direction * moved)[:, None] * work.normals
        work.points = work.points + offset


def _axis_coordinate(work: _Work, axis: np.ndarray) -> tuple[np.ndarray, float]:
    """How far along `axis` each point is from the middle of the mesh, and how long it is"""
    axis = np.asarray(axis, dtype=np.float64)
    along = (work.points - work.center()) @ axis
    length = float(along.max() - along.min()) if len(along) else 0.0
    return along, max(length, 1e-9)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


class Twist(Modifier):
    """Turned `angle` about `axis` from one end of the mesh to the other, the middle staying"""

    def __init__(self, angle: Angle = PI / 2, axis: Vect3 = RIGHT):
        self.angle = angle
        self.axis = np.array(axis, dtype=np.float64)

    def apply(self, work, t):
        axis = _unit(self.axis)
        along, length = _axis_coordinate(work, axis)
        theta = self.angle * along / length
        center = work.center()
        rel = work.points - center
        parallel = np.outer(rel @ axis, axis)
        perp = rel - parallel
        cross = np.cross(axis, perp)
        cos, sin = np.cos(theta)[:, None], np.sin(theta)[:, None]
        work.points = center + parallel + perp * cos + cross * sin
        n_par = np.outer(work.normals @ axis, axis)
        n_perp = work.normals - n_par
        work.normals = n_par + n_perp * cos + np.cross(axis, n_perp) * sin


class Bend(Modifier):
    """
    Curled into an arc `angle` round, along `axis` and curving towards `toward`, the middle of
    the mesh staying where it is.
    """

    def __init__(self, angle: Angle = PI / 2, axis: Vect3 = RIGHT, toward: Vect3 = OUT):
        self.angle = angle
        self.axis = np.array(axis, dtype=np.float64)
        self.toward = np.array(toward, dtype=np.float64)

    def apply(self, work, t):
        if abs(self.angle) < 1e-6:
            return
        axis = _unit(self.axis)
        toward = self.toward - (self.toward @ axis) * axis
        toward = _unit(toward)
        along, length = _axis_coordinate(work, axis)
        radius = length / self.angle
        center = work.center()
        rel = work.points - center
        a = rel @ axis
        y = rel @ toward
        rest = rel - np.outer(a, axis) - np.outer(y, toward)
        phi = a / radius
        r = radius - y
        sin, cos = np.sin(phi), np.cos(phi)
        work.points = (
            center + radius * toward + rest
            + np.outer(r * sin, axis) - np.outer(r * cos, toward)
        )
        na = work.normals @ axis
        ny = work.normals @ toward
        n_rest = work.normals - np.outer(na, axis) - np.outer(ny, toward)
        work.normals = (
            n_rest + np.outer(na * cos + ny * sin, axis) + np.outer(-na * sin + ny * cos, toward)
        )


class Taper(Modifier):
    """Scaled across `axis` by 1 - factor / 2 at one end of the mesh and 1 + factor / 2 at the other"""

    def __init__(self, factor: float = 0.5, axis: Vect3 = UP):
        self.factor = factor
        self.axis = np.array(axis, dtype=np.float64)

    def apply(self, work, t):
        axis = _unit(self.axis)
        along, length = _axis_coordinate(work, axis)
        scale = 1 + self.factor * along / length
        center = work.center()
        rel = work.points - center
        parallel = np.outer(rel @ axis, axis)
        work.points = center + parallel + (rel - parallel) * scale[:, None]


# Sheets from mobjects

def _plane_frame(points: np.ndarray, hint: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The middle of `points`, the normal of the plane they lie in, facing like `hint`, and two
    directions across it, the first as near to RIGHT as there is"""
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    normal = np.asarray(hint, dtype=np.float64)
    if len(points) >= 3:
        centered = points - points.mean(axis=0)
        values, vectors = np.linalg.eigh(centered.T @ centered)
        flat = 1e-9 * max(values[-1], 1e-12)
        if values[1] <= flat:
            # On one straight line, which lies in every plane through it: eigh's pick among them
            # is arbitrary and changes as the line does, standing a stroke traced along a street
            # on its edge in some frames and flat in others. The one facing OUT is taken, as a 2D
            # line drawn in the scene's plane faces, and the hint's when the line runs along OUT
            # (a straight path's own normal, from its area, says nothing)
            along = vectors[:, 2]
            for prefer in (OUT, hint, UP):
                across = np.asarray(prefer, dtype=np.float64)
                across = across - (across @ along) * along
                if np.linalg.norm(across) > 1e-6:
                    normal = across
                    break
        elif values[0] <= flat:
            normal = vectors[:, 0]
    normal = _unit(normal)
    if normal @ hint < 0:
        normal = -normal
    e1 = RIGHT - (RIGHT @ normal) * normal
    if np.linalg.norm(e1) < 1e-6:
        e1 = UP - (UP @ normal) * normal
    e1 = _unit(e1)
    e2 = np.cross(normal, e1)
    return center, normal, e1, e2


def _sample_subpath(subpath: np.ndarray, spacing: float) -> np.ndarray:
    """Points along a path of quadratic beziers no more than about `spacing` apart, not closed"""
    m = (len(subpath) - 1) // 2
    if m < 1:
        return np.zeros((0, 3))
    p0 = subpath[0:2 * m:2]
    p1 = subpath[1:2 * m:2]
    p2 = subpath[2:2 * m + 1:2]
    lengths = np.linalg.norm(p1 - p0, axis=1) + np.linalg.norm(p2 - p1, axis=1)
    counts = np.maximum(np.ceil(lengths / spacing).astype(int), 1)
    curve = np.repeat(np.arange(m), counts)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    s = ((np.arange(len(curve)) - starts) / counts[curve])[:, None]
    points = (1 - s) ** 2 * p0[curve] + 2 * (1 - s) * s * p1[curve] + s ** 2 * p2[curve]
    # Repeated points, from curves of no length, would trip the triangulation up
    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1) > spacing * 1e-3
    return points[keep]


def _inside(points: np.ndarray, loops: list[np.ndarray]) -> np.ndarray:
    """Which of `points`, in 2D, are inside `loops` by the even-odd rule"""
    try:
        from matplotlib.path import Path
    except ImportError:
        return _inside_numpy(points, loops)
    inside = np.zeros(len(points), dtype=bool)
    for loop in loops:
        if len(loop) >= 3:
            inside ^= Path(loop).contains_points(points)
    return inside


def _inside_numpy(points: np.ndarray, loops: list[np.ndarray]) -> np.ndarray:
    inside = np.zeros(len(points), dtype=bool)
    x, y = points[:, 0:1], points[:, 1:2]
    for loop in loops:
        a = loop
        b = np.roll(loop, -1, axis=0)
        ax, ay, bx, by = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
        crosses = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at = ax + (y - ay) * (bx - ax) / (by - ay)
        inside ^= (crosses & (x < x_at)).sum(axis=1) % 2 == 1
    return inside


def _convex_polygon_sheet(vmobject, frame) -> tuple | None:
    """Fast exact fan triangulation for a single-loop straight-edged convex polygon (e.g. Rectangle)"""
    subpaths = [p for p in vmobject.get_subpaths() if len(p) >= 3]
    if len(subpaths) != 1:
        return None
    path = subpaths[0]
    m = (len(path) - 1) // 2
    if m < 3 or m > 64:
        return None
    p0 = path[0:2 * m:2]
    p1 = path[1:2 * m:2]
    p2 = path[2:2 * m + 1:2]
    # Every segment must be straight (control handle at the midpoint or on the chord)
    if np.linalg.norm(p0 - 2 * p1 + p2, axis=1).max() > 1e-6:
        return None
    closed = np.linalg.norm(path[0] - path[-1]) < 1e-5
    verts3d = p0 if closed else np.vstack([p0, path[-1:]])
    # Drop consecutive duplicate vertices
    keep = np.ones(len(verts3d), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(verts3d, axis=0), axis=1) > 1e-7
    if closed and len(verts3d) > 1 and np.linalg.norm(verts3d[-1] - verts3d[0]) <= 1e-7:
        keep[-1] = False
    verts3d = verts3d[keep]
    k = len(verts3d)
    if k < 3:
        return None
    center, normal, e1, e2 = frame
    rel = verts3d - center
    pts2d = np.stack([rel @ e1, rel @ e2], axis=1)
    d0 = np.roll(pts2d, -1, axis=0) - pts2d
    d1 = np.roll(d0, -1, axis=0)
    cross = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
    if not ((cross >= -1e-9).all() or (cross <= 1e-9).all()):
        return None
    idx = np.arange(1, k - 1, dtype=np.int64)
    triangles = np.stack([np.zeros_like(idx), idx, idx + 1], axis=1)
    a, b, c = pts2d[triangles[:, 0]], pts2d[triangles[:, 1]], pts2d[triangles[:, 2]]
    if ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum() < 0:
        triangles = triangles[:, ::-1]
    points = center + pts2d[:, 0:1] * e1 + pts2d[:, 1:2] * e2
    rgb = color_to_rgb(vmobject.get_fill_color())
    alpha = vmobject.get_fill_opacity()
    rgba = np.tile([*rgb, alpha], (k, 1))
    normals = np.tile(normal, (k, 1))
    return points, rgba, normals, triangles


def _flat_sheet(vmobject, spacing: float, frame, subdivide: bool = True) -> tuple | None:
    """A filled flat mobject as a mesh of triangles about `spacing` across, in `frame`'s plane"""
    if not subdivide:
        fast_poly = _convex_polygon_sheet(vmobject, frame)
        if fast_poly is not None:
            return fast_poly
    from scipy.spatial import Delaunay, cKDTree
    center, normal, e1, e2 = frame
    loops3d = [
        _sample_subpath(path, spacing) for path in vmobject.get_subpaths()
        if len(path) >= 3
    ]
    loops3d = [loop for loop in loops3d if len(loop) >= 3]
    if not loops3d:
        return None

    def to2d(p):
        rel = p - center
        return np.stack([rel @ e1, rel @ e2], axis=1)

    loops = [to2d(loop) for loop in loops3d]
    boundary = np.concatenate(loops)
    lo, hi = boundary.min(axis=0), boundary.max(axis=0)
    grid_step = spacing if subdivide else spacing * 3.5
    xs = np.arange(lo[0] + grid_step / 2, hi[0], grid_step)
    ys = np.arange(lo[1] + grid_step / 2, hi[1], grid_step * np.sqrt(3) / 2)
    gx, gy = np.meshgrid(xs, ys)
    # Rows staggered, for triangles nearer equilateral
    gx = gx + (np.arange(len(ys))[:, None] % 2) * grid_step / 2
    grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
    if len(grid):
        grid = grid[_inside(grid, loops)]
        if len(grid):
            near, _ = cKDTree(boundary).query(grid)
            grid = grid[near > grid_step * 0.6]
    points2d = np.concatenate([boundary, grid]) if len(grid) else boundary
    if len(points2d) < 3:
        return None
    try:
        triangles = Delaunay(points2d).simplices
    except Exception:
        return None
    middles = points2d[triangles].mean(axis=1)
    triangles = triangles[_inside(middles, loops)]
    if len(triangles) == 0:
        return None
    # Wound to face the way the plane's normal does
    a, b, c = (points2d[triangles[:, i]] for i in range(3))
    flip = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) < 0
    triangles[flip] = triangles[flip][:, ::-1]
    points = center + points2d[:, 0:1] * e1 + points2d[:, 1:2] * e2
    rgb = color_to_rgb(vmobject.get_fill_color())
    alpha = vmobject.get_fill_opacity()
    rgba = np.tile([*rgb, alpha], (len(points), 1))
    normals = np.tile(normal, (len(points), 1))
    return points, rgba, normals, triangles


# A stroke's width, as given, in scene units, as the stroke shader has it
STROKE_WIDTH_CONVERSION = 0.01


# How much longer than half the width a join may push its corners out, past which a sharp turn
# is cut there rather than sent off in a spike
MITER_LIMIT = 4.0


def _miter_sides(flat: np.ndarray, prev: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    """
    Where each vertex of a centerline is pushed to, for a width of 2, as a miter join has it: along
    the bisector of the two edges meeting there and as far as it takes for the strip to be exactly
    as wide across each edge, so that a line bending at every vertex, as one sampled every frame
    does, keeps its width. An end, with an edge on one side only, is pushed straight across it.
    """
    d0 = flat - flat[prev]
    d1 = flat[nxt] - flat
    l0 = np.linalg.norm(d0, axis=1, keepdims=True)
    l1 = np.linalg.norm(d1, axis=1, keepdims=True)
    d0 = np.where(l0 < 1e-12, d1, d0)
    d1 = np.where(l1 < 1e-12, d0, d1)
    l0 = np.linalg.norm(d0, axis=1, keepdims=True)
    l1 = np.linalg.norm(d1, axis=1, keepdims=True)
    t0 = d0 / np.where(l0 < 1e-12, 1.0, l0)
    t1 = d1 / np.where(l1 < 1e-12, 1.0, l1)
    n0 = np.stack([-t0[:, 1], t0[:, 0]], axis=1)
    n1 = np.stack([-t1[:, 1], t1[:, 0]], axis=1)
    bisector = n0 + n1
    length = np.linalg.norm(bisector, axis=1, keepdims=True)
    bisector = np.where(length < 1e-9, n0, bisector / np.where(length < 1e-9, 1.0, length))
    cos = (bisector * n0).sum(axis=1, keepdims=True)
    return bisector / np.maximum(cos, 1.0 / MITER_LIMIT)


def _unit_sides(side: np.ndarray) -> np.ndarray:
    """The way a miter-joined side points, of length 1, for lighting the sides of an extruded strip"""
    length = np.linalg.norm(side, axis=1, keepdims=True)
    return side / np.where(length < 1e-12, 1.0, length)


def _stroke_centerline(vmobject, spacing: float, frame) -> tuple | None:
    """
    Where a flat mobject's stroke runs, however far along it has been drawn, as a strip of no
    width: each vertex's place on the line, in the plane's 2D, the side it is pushed to, and
    the triangles between them. What the strip for any width is made from, see _stroke_strip,
    so that a stroke only changing width, as Write's thins while it fills, is not sampled again.
    """
    all_mid, all_side, all_faces = [], [], []
    segments = []
    count = 0
    center, normal, e1, e2 = frame
    step = spacing / 2
    for path in vmobject.get_subpaths():
        if len(path) < 3:
            continue
        line = _sample_subpath(path, step)
        closed = np.linalg.norm(path[0] - path[-1]) < 1e-6
        if not closed:
            line = np.concatenate([line, path[-1:]])
        if len(line) < 2:
            continue
        rel = line - center
        flat = np.stack([rel @ e1, rel @ e2], axis=1)
        n = len(flat)
        index = np.arange(n)
        if closed:
            prev, nxt = (index - 1) % n, (index + 1) % n
        else:
            prev, nxt = np.maximum(index - 1, 0), np.minimum(index + 1, n - 1)
        side = _miter_sides(flat, prev, nxt)
        mid = np.repeat(flat, 2, axis=0)
        sides = np.empty((2 * n, 2))
        sides[0::2], sides[1::2] = side, -side
        i = np.arange(n if closed else n - 1)
        j = (i + 1) % n
        l0, r0, l1, r1 = 2 * i, 2 * i + 1, 2 * j, 2 * j + 1
        faces = np.concatenate([np.stack([r0, r1, l0], axis=1), np.stack([l0, r1, l1], axis=1)])
        all_mid.append(mid)
        all_side.append(sides)
        all_faces.append(faces + count)
        segments.append((flat, side, closed))
        count += 2 * n
    if not all_mid:
        return None
    mid = np.concatenate(all_mid)
    sides = np.concatenate(all_side)
    faces = np.concatenate(all_faces)
    # Wound to face the way the plane's normal does, which no width changes
    flat = mid + sides
    a, b, c = (flat[faces[:, k]] for k in range(3))
    flip = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) < 0
    faces[flip] = faces[flip][:, ::-1]
    return mid, sides, faces, frame, segments


# How far a stroke's centerline may stray from its curve where it is sampled by curvature,
# in scene units: about a third of a pixel across a 1080p frame
CURVE_TOLERANCE = 0.002


def _stroke_centerlines(items: list, spacing: float, adaptive: bool = False) -> list:
    """
    The centerlines of several strokes at once, each as _stroke_centerline has it but for its
    triangles, made only when a stroke needs them, see _stroke_strip: every curve of every one
    of them sampled in one pass, which costs far less than a pass for each when many change in a
    frame together, as letters being drawn one after another do
    """
    step = spacing / 2
    p0s, p1s, p2s, owner, sub_closed, sub_frame = [], [], [], [], [], []
    sub_of_mob = []
    for m_index, (mob, frame) in enumerate(items):
        subs = []
        for path in mob.get_subpaths():
            if len(path) < 3:
                continue
            m = (len(path) - 1) // 2
            closed = bool(np.linalg.norm(path[0] - path[-1]) < 1e-6)
            p0, p1, p2 = path[0:2 * m:2], path[1:2 * m:2], path[2:2 * m + 1:2]
            if not closed:
                # The end itself, as a curve of no length sampled once
                end = path[-1:]
                p0, p1, p2 = np.vstack([p0, end]), np.vstack([p1, end]), np.vstack([p2, end])
            s_index = len(sub_closed)
            p0s.append(p0)
            p1s.append(p1)
            p2s.append(p2)
            owner.append(np.full(len(p0), s_index))
            sub_closed.append(closed)
            sub_frame.append(frame)
            subs.append(s_index)
        sub_of_mob.append(subs)
    if not p0s:
        return [None] * len(items)
    p0, p1, p2 = np.concatenate(p0s), np.concatenate(p1s), np.concatenate(p2s)
    curve_sub = np.concatenate(owner)
    if adaptive:
        # As many steps as the curve's bend needs to stay within CURVE_TOLERANCE, a straight one
        # taking one: a strip which is not to be displaced needs no more
        bend = np.linalg.norm(p0 - 2 * p1 + p2, axis=1)
        counts = np.maximum(np.ceil(np.sqrt(bend / (8 * CURVE_TOLERANCE))).astype(int), 1)
    else:
        lengths = np.linalg.norm(p1 - p0, axis=1) + np.linalg.norm(p2 - p1, axis=1)
        counts = np.maximum(np.ceil(lengths / step).astype(int), 1)
    curve = np.repeat(np.arange(len(p0)), counts)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    s = ((np.arange(len(curve)) - starts) / counts[curve])[:, None]
    points = (1 - s) ** 2 * p0[curve] + 2 * (1 - s) * s * p1[curve] + s ** 2 * p2[curve]
    sample_sub = curve_sub[curve]
    # Repeated points, from curves of no length, would leave no way along
    first = np.ones(len(points), dtype=bool)
    first[1:] = sample_sub[1:] != sample_sub[:-1]
    keep = first.copy()
    keep[1:] |= np.linalg.norm(np.diff(points, axis=0), axis=1) > step * 1e-3
    points, sample_sub = points[keep], sample_sub[keep]
    n_subs = len(sub_closed)
    centers = np.array([f[0] for f in sub_frame])
    e1s = np.array([f[2] for f in sub_frame])
    e2s = np.array([f[3] for f in sub_frame])
    rel = points - centers[sample_sub]
    flat = np.stack([(rel * e1s[sample_sub]).sum(axis=1), (rel * e2s[sample_sub]).sum(axis=1)], axis=1)
    sizes = np.bincount(sample_sub, minlength=n_subs)
    begin = np.cumsum(sizes) - sizes
    index = np.arange(len(points))
    a, b = begin[sample_sub], begin[sample_sub] + sizes[sample_sub]
    closed = np.array(sub_closed)[sample_sub]
    prev = np.where(index > a, index - 1, np.where(closed, b - 1, index))
    nxt = np.where(index < b - 1, index + 1, np.where(closed, a, index))
    side = _miter_sides(flat, prev, nxt)
    lines = []
    for (mob, frame), subs in zip(items, sub_of_mob):
        segments = [
            (flat[begin[k]:begin[k] + sizes[k]], side[begin[k]:begin[k] + sizes[k]], sub_closed[k])
            for k in subs if sizes[k] >= 2
        ]
        lines.append((None, None, None, frame, segments) if segments else None)
    return lines


def _strip_triangles(segments: list) -> tuple:
    """A centerline's strip as vertices on either side of it and the triangles between them"""
    all_mid, all_side, all_faces = [], [], []
    count = 0
    for flat, side, closed in segments:
        n = len(flat)
        mid = np.repeat(flat, 2, axis=0)
        sides = np.empty((2 * n, 2))
        sides[0::2], sides[1::2] = side, -side
        i = np.arange(n if closed else n - 1)
        j = (i + 1) % n
        l0, r0, l1, r1 = 2 * i, 2 * i + 1, 2 * j, 2 * j + 1
        all_faces.append(np.concatenate([np.stack([r0, r1, l0], axis=1), np.stack([l0, r1, l1], axis=1)]) + count)
        all_mid.append(mid)
        all_side.append(sides)
        count += 2 * n
    return np.concatenate(all_mid), np.concatenate(all_side), np.concatenate(all_faces)


class _LazyStrip(object):
    """
    A stroke's strip as a part's geometry, (points, colors, normals, triangles, uv, recipe),
    made only when something reads more than the recipe: the fast path for extruded strokes
    builds from the recipe alone, see _extruded_strips, and never needs the rest
    """
    __slots__ = ("line", "width", "_made")

    def __init__(self, line: tuple, width: UnsignedFloat):
        self.line = line
        self.width = width
        self._made = None

    def __len__(self) -> int:
        return 6

    def __getitem__(self, index: int):
        if index == 5:
            return ("strip", self.line, self.width)
        if self._made is None:
            self._made = _make_stroke_strip(self.line, self.width)
        return self._made[index]


def _stroke_strip(line: tuple, width: UnsignedFloat) -> _LazyStrip:
    """The strip a stroke `width` wide, in scene units, makes along a centerline, see above"""
    return _LazyStrip(line, width)


def _make_stroke_strip(line: tuple, width: UnsignedFloat) -> tuple:
    mid, sides, faces, frame, segments = line
    if mid is None:
        mid, sides, faces = _strip_triangles(segments)
    center, normal, e1, e2 = frame
    flat = mid + sides * (width / 2)
    points = center + flat[:, 0:1] * e1 + flat[:, 1:2] * e2
    return points, None, np.broadcast_to(normal, points.shape), faces, None, ("strip", line, width)


def _extruded_strips(items: list, front: float, back: float, reference) -> list:
    """
    Several strokes extruded at once, as _extruded_strip makes each, every vertex of every one
    worked out in one pass and the triangles split back into each stroke's
    """
    span = reference.span()
    flats, sides, seg_closed, seg_item, seg_frame, seg_width = [], [], [], [], [], []
    for item_index, (line, width) in enumerate(items):
        for flat, side, closed in line[4]:
            flats.append(flat)
            sides.append(side)
            seg_closed.append(closed)
            seg_item.append(item_index)
            seg_frame.append(line[3])
            seg_width.append(width)
    if not flats:
        return [(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), None)] * len(items)
    sizes = np.array([len(f) for f in flats])
    begin = np.cumsum(sizes) - sizes
    vseg = np.repeat(np.arange(len(flats)), sizes)
    flat = np.concatenate(flats)
    side = np.concatenate(sides)
    centers = np.array([f[0] for f in seg_frame])[vseg]
    normals = np.array([f[1] for f in seg_frame])[vseg]
    e1 = np.array([f[2] for f in seg_frame])[vseg]
    e2 = np.array([f[3] for f in seg_frame])[vseg]
    half = (np.array(seg_width) / 2)[vseg][:, None]
    left, right = flat + side * half, flat - side * half

    def to3d(q, z):
        return centers + q[:, 0:1] * e1 + q[:, 1:2] * e2 + z * normals

    solid = abs(front - back) > 1e-12
    lf, rf = to3d(left, front), to3d(right, front)
    unit = _unit_sides(side)
    side3 = unit[:, 0:1] * e1 + unit[:, 1:2] * e2
    tangent3 = unit[:, 1:2] * e1 - unit[:, 0:1] * e2
    index = np.arange(len(flat))
    last = begin[vseg] + sizes[vseg] - 1
    closed_v = np.array(seg_closed)[vseg]
    # Each edge along a stroke, from a vertex to the next, round to the start where closed
    has_edge = (index < last) | closed_v
    i = index[has_edge]
    j = np.where(i < last[has_edge], i + 1, begin[vseg[has_edge]])
    edge_item = np.array(seg_item)[vseg[i]]
    step = np.linalg.norm(flat[np.minimum(index + 1, len(flat) - 1)] - flat, axis=1)
    step[last] = 0.0
    along = np.cumsum(step) - step
    along -= (np.cumsum(step) - step)[begin[vseg]]
    out_items, out_points, out_normals, out_uv = [], [], [], []

    def quad(a0, a1, b0, b1, na0, na1, nb0, nb1, ua0, ua1, ub0, ub1, owner):
        out_points.append(np.stack([a0, b0, a1, a1, b0, b1], axis=1))
        out_normals.append(np.stack([na0, nb0, na1, na1, nb0, nb1], axis=1))
        out_uv.append(np.stack([ua0, ub0, ua1, ua1, ub0, ub1], axis=1))
        out_items.append(owner)

    uv_lf, uv_rf = reference.uv(lf), reference.uv(rf)
    quad(lf[i], lf[j], rf[i], rf[j], normals[i], normals[j], normals[i], normals[j],
         uv_lf[i], uv_lf[j], uv_rf[i], uv_rf[j], edge_item)
    if solid:
        # The back is the front pushed along the normal: where it lies on the images is the same
        shift = (back - front) * normals
        lb, rb = lf + shift, rf + shift
        uv_lb, uv_rb = uv_lf, uv_rf
        quad(lb[i], lb[j], rb[i], rb[j], -normals[i], -normals[j], -normals[i], -normals[j],
             uv_lb[i], uv_lb[j], uv_rb[i], uv_rb[j], edge_item)
        # The sides, images running along the stroke and across its depth
        depth = abs(front - back) / span[1]
        ui = (along[i] / span[0])[:, None]
        uj = np.where(j > i, along[j], along[i] + np.linalg.norm(flat[j] - flat[i], axis=1))[:, None] / span[0]
        vf, v0 = np.full_like(ui, depth), np.zeros_like(ui)
        uf_i, uf_j = np.hstack([ui, vf]), np.hstack([uj, vf])
        ub_i, ub_j = np.hstack([ui, v0]), np.hstack([uj, v0])
        quad(lf[i], lf[j], lb[i], lb[j], side3[i], side3[j], side3[i], side3[j], uf_i, uf_j, ub_i, ub_j, edge_item)
        quad(rf[i], rf[j], rb[i], rb[j], -side3[i], -side3[j], -side3[i], -side3[j], uf_i, uf_j, ub_i, ub_j, edge_item)
        # The two ends of each open stroke
        ends = np.array([k for k, c in enumerate(seg_closed) if not c], dtype=int)
        if len(ends):
            for at, sign in ((begin[ends], -1.0), (begin[ends] + sizes[ends] - 1, 1.0)):
                t = tangent3[at] * sign
                w = (np.array(seg_width)[ends] / span[0])[:, None]
                top, bottom = np.full_like(w, depth), np.zeros_like(w)
                quad(lf[at], lb[at], rf[at], rb[at], t, t, t, t,
                     np.hstack([np.zeros_like(w), top]), np.hstack([np.zeros_like(w), bottom]),
                     np.hstack([w, top]), np.hstack([w, bottom]), np.array(seg_item)[ends])
    # Each kind of face comes out in the strokes' order already: each stroke's share of each
    # is a slice, which is gathered rather than every triangle sorted
    count = len(items)
    cuts = [np.searchsorted(owner, np.arange(count + 1)) for owner in out_items]
    results = []
    for k in range(count):
        p = [arr[c[k]:c[k + 1]] for arr, c in zip(out_points, cuts)]
        n = [arr[c[k]:c[k + 1]] for arr, c in zip(out_normals, cuts)]
        u = [arr[c[k]:c[k + 1]] for arr, c in zip(out_uv, cuts)]
        results.append((
            np.concatenate(p).reshape(-1, 3), np.concatenate(n).reshape(-1, 3),
            np.concatenate(u).reshape(-1, 2), None,
        ))
    return results


def _extruded_strip(line: tuple, width: UnsignedFloat, front: float, back: float, reference) -> tuple:
    """
    A stroke extruded, `front` and `back` along its plane's normal, as triangles three corners
    each, written straight from its centerline: a tube of rectangular section, its faces, its
    sides and, for an open stroke, its ends, each lit by the normal it has rather than one
    worked out from the triangles, the sides smooth along the stroke and sharp at its edges.
    What Extrude makes of a stroke, many times quicker, for strokes being drawn every frame.
    """
    _, _, _, frame, segments = line
    center, normal, e1, e2 = frame
    span = reference.span()
    half = width / 2
    solid = abs(front - back) > 1e-12
    out_points, out_normals, out_uv = [], [], []

    def to3d(q, z):
        return center + q[..., 0:1] * e1 + q[..., 1:2] * e2 + z * normal

    for flat, side, closed in segments:
        n = len(flat)
        if n < 2:
            continue
        i = np.arange(n if closed else n - 1)
        j = (i + 1) % n
        left, right = flat + side * half, flat - side * half
        unit = _unit_sides(side)
        side3 = unit[:, 0:1] * e1 + unit[:, 1:2] * e2
        step = np.linalg.norm(flat[j] - flat[i], axis=1)
        along = np.concatenate([[0.0], np.cumsum(step)])

        def quad(a0, a1, b0, b1, na0, na1, nb0, nb1, uva0, uva1, uvb0, uvb1):
            # Two triangles: a0 b0 a1, a1 b0 b1; a's along one edge, b's along the other
            out_points.append(np.stack([a0, b0, a1, a1, b0, b1], axis=1).reshape(-1, 3))
            out_normals.append(np.stack([na0, nb0, na1, na1, nb0, nb1], axis=1).reshape(-1, 3))
            out_uv.append(np.stack([uva0, uvb0, uva1, uva1, uvb0, uvb1], axis=1).reshape(-1, 2))

        count = len(i)
        up = np.broadcast_to(normal, (count, 3))
        fl0, fl1 = to3d(left[i], front), to3d(left[j], front)
        fr0, fr1 = to3d(right[i], front), to3d(right[j], front)
        quad(fl0, fl1, fr0, fr1, up, up, up, up,
             reference.uv(fl0), reference.uv(fl1), reference.uv(fr0), reference.uv(fr1))
        if not solid:
            continue
        bl0, bl1 = to3d(left[i], back), to3d(left[j], back)
        br0, br1 = to3d(right[i], back), to3d(right[j], back)
        quad(bl0, bl1, br0, br1, -up, -up, -up, -up,
             reference.uv(bl0), reference.uv(bl1), reference.uv(br0), reference.uv(br1))
        # The sides, images running along the stroke and across its depth
        ua, ub = (along[:count] / span[0])[:, None], (along[1:count + 1] / span[0])[:, None]
        vf = np.full((count, 1), abs(front - back) / span[1])
        v0 = np.zeros((count, 1))
        uv_f0, uv_f1 = np.hstack([ua, vf]), np.hstack([ub, vf])
        uv_b0, uv_b1 = np.hstack([ua, v0]), np.hstack([ub, v0])
        quad(fl0, fl1, bl0, bl1, side3[i], side3[j], side3[i], side3[j], uv_f0, uv_f1, uv_b0, uv_b1)
        quad(fr0, fr1, br0, br1, -side3[i], -side3[j], -side3[i], -side3[j], uv_f0, uv_f1, uv_b0, uv_b1)
        if not closed:
            # Its two ends, facing back along it and on along it
            for k, sign in ((0, -1.0), (n - 1, 1.0)):
                tangent = np.cross(side3[k], normal) * -sign
                fl, fr = to3d(left[k:k + 1], front), to3d(right[k:k + 1], front)
                bl, br = to3d(left[k:k + 1], back), to3d(right[k:k + 1], back)
                t = tangent[None, :]
                w = width / span[0]
                quad(fl, bl, fr, br, t, t, t, t,
                     np.array([[0.0, vf[0, 0]]]), np.array([[0.0, 0.0]]),
                     np.array([[w, vf[0, 0]]]), np.array([[w, 0.0]]))
    if not out_points:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), None
    return np.concatenate(out_points), np.concatenate(out_normals), np.concatenate(out_uv), None


def _face_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Each triangle's normal, as long as twice its area"""
    a = points[faces[:, 0]]
    ab = points[faces[:, 1]] - a
    ac = points[faces[:, 2]] - a
    return np.stack([
        ab[:, 1] * ac[:, 2] - ab[:, 2] * ac[:, 1],
        ab[:, 2] * ac[:, 0] - ab[:, 0] * ac[:, 2],
        ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0],
    ], axis=1)


def _vertex_normals(points: np.ndarray, faces: np.ndarray, face_normals: np.ndarray | None = None) -> np.ndarray:
    """Each vertex's normal: its triangles' normals added, weighted by their areas"""
    if len(faces) == 0:
        return np.zeros_like(points)
    if face_normals is None:
        face_normals = _face_normals(points, faces)
    corners = faces.reshape(-1)
    weights = np.repeat(face_normals, 3, axis=0)
    normals = np.stack([
        np.bincount(corners, weights=weights[:, k], minlength=len(points)) for k in range(3)
    ], axis=1)
    lengths = np.sqrt((normals ** 2).sum(axis=1, keepdims=True))
    return normals / np.where(lengths < 1e-12, 1.0, lengths)


def _resample_grid(grid: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """A grid of values, (nu, nv, k), resampled to rows by cols, bilinearly"""
    nu, nv = grid.shape[:2]
    i = np.linspace(0, nu - 1, rows)
    j = np.linspace(0, nv - 1, cols)
    i0 = np.minimum(np.floor(i).astype(int), nu - 2)
    j0 = np.minimum(np.floor(j).astype(int), nv - 2)
    fi = (i - i0)[:, None, None]
    fj = (j - j0)[None, :, None]
    a = grid[i0][:, j0]
    b = grid[i0 + 1][:, j0]
    c = grid[i0][:, j0 + 1]
    d = grid[i0 + 1][:, j0 + 1]
    return (a * (1 - fi) + b * fi) * (1 - fj) + (c * (1 - fi) + d * fi) * fj


def _surface_sheet(surface, spacing: float, subdivide: bool = True) -> tuple | None:
    """
    A surface's grid of points as a mesh, two triangles to each square of it, made finer where
    its squares are larger than `spacing`, and with u and v running across the grid
    """
    points = surface.data["point"].astype(np.float64)
    rgba = surface.data["rgba"].astype(np.float64)
    if not surface.has_grid():
        count = len(points) // 3 * 3
        faces = np.arange(count).reshape(-1, 3)
        uv = np.zeros((count, 2))
        return points[:count], rgba[:count], _vertex_normals(points[:count], faces), faces, uv
    nu, nv = surface.get_resolution()
    grid = points.reshape(nu, nv, 3)
    colors = rgba.reshape(nu, nv, 4)
    if subdivide:
        along_u = np.linalg.norm(np.diff(grid, axis=0), axis=2).sum(axis=0).max() if nu > 1 else 0
        along_v = np.linalg.norm(np.diff(grid, axis=1), axis=2).sum(axis=1).max() if nv > 1 else 0
        # Only a coarse surface, squares several times the detail, is made finer, to twice it: one
        # already fine enough, a sphere at its usual resolution say, is left as it is
        rows, cols = nu, nv
        if nu > 1 and along_u / (nu - 1) > 4 * spacing:
            rows = min(int(np.ceil(along_u / (2 * spacing))) + 1, 200)
        if nv > 1 and along_v / (nv - 1) > 4 * spacing:
            cols = min(int(np.ceil(along_v / (2 * spacing))) + 1, 200)
        rows, cols = max(rows, nu), max(cols, nv)
        if (rows, cols) != (nu, nv) and nu > 1 and nv > 1:
            grid = _resample_grid(grid, rows, cols)
            colors = _resample_grid(colors, rows, cols)
            nu, nv = rows, cols
    points = grid.reshape(-1, 3)
    rgba = colors.reshape(-1, 4)
    gu, gv = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    uv = np.stack([gu.ravel(), gv.ravel()], axis=1)
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
    corner = (i * nv + j).ravel()
    faces = np.concatenate([
        np.stack([corner, corner + nv, corner + 1], axis=1),
        np.stack([corner + 1, corner + nv, corner + nv + 1], axis=1),
    ])
    # Squares shrunk to nothing, as at a sphere's poles, make no triangles worth keeping
    a, b, c = (points[faces[:, k]] for k in range(3))
    faces = faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12]
    return points, rgba, _vertex_normals(points, faces), faces, uv


def _shared_normals(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """
    Normals averaged over points which coincide, the edges of a cube's faces say, so that
    displacing them moves them alike and opens no crack, while each face is still lit as its own
    """
    grid = np.round(points / 1e-6).astype(np.int64)
    # Three coordinates as one value to tell them apart by, which unique sorts far faster
    rows = np.ascontiguousarray(grid).view(np.dtype((np.void, grid.dtype.itemsize * 3))).ravel()
    _, inverse = np.unique(rows, return_inverse=True)
    inverse = inverse.ravel()
    count = int(inverse.max()) + 1
    summed = np.stack([
        np.bincount(inverse, weights=normals[:, k], minlength=count) for k in range(3)
    ], axis=1)
    shared = summed[inverse]
    lengths = np.linalg.norm(shared, axis=1, keepdims=True)
    return np.where(lengths < 1e-9, normals, shared / np.where(lengths < 1e-9, 1.0, lengths))


def _cached(cache: dict | None, used: dict | None, key, mob, settings: tuple, make):
    """
    make(), or what it made last time for the part `key` of `mob`, if its points are the same
    as they were then, but for float noise, and so are `settings`: an animation blending a
    shape with itself, as Write's filling does, leaves its points off by a hair every frame
    """
    if cache is None:
        return make()
    points = mob.get_points()
    entry = cache.get(key)
    if (
        entry is not None and entry[1] == settings and entry[0].shape == points.shape
        and (np.array_equal(entry[0], points) or float(np.abs(entry[0] - points).max()) <= 1e-5)
    ):
        used[key] = entry
        return entry[2]
    result = make()
    global _SERIAL
    _SERIAL += 1
    used[key] = (points.copy(), settings, result, _SERIAL)
    return result


# Counts every geometry made, so that a part's can be told from the one it replaced
_SERIAL = 0


def _settings(spacing: float, frame, *extra) -> tuple:
    return (spacing, tuple(np.round(np.concatenate(frame), 7)), *extra)


class _Reference(object):
    """
    Where on the whole of a mobject things are: its plane, for u and v across it, and its box,
    for the coordinates a map laid through space reads, see HeightMap
    """

    def __init__(self, source: Mobject):
        from manimlib.mobject.types.vectorized_mobject import VMobject
        points = source.get_all_points()
        if len(points) == 0:
            points = np.zeros((1, 3))
        hint = OUT
        for mob in source.get_family():
            if isinstance(mob, VMobject) and mob.has_points():
                hint = mob.get_unit_normal()
                break
        self.frame = _plane_frame(points, hint)
        center, normal, e1, e2 = self.frame
        rel = points - center
        flat = np.stack([rel @ e1, rel @ e2], axis=1)
        self.lo, self.hi = flat.min(axis=0), flat.max(axis=0)
        self.low = points.min(axis=0)
        self.size = max(float((points.max(axis=0) - self.low).max()), 1e-9)
        self.signature = tuple(np.round(np.concatenate([
            *self.frame, self.lo, self.hi, self.low, [self.size],
        ]), 7))

    def uv(self, points: np.ndarray) -> np.ndarray:
        center, normal, e1, e2 = self.frame
        rel = points - center
        flat = np.stack([rel @ e1, rel @ e2], axis=1)
        span = self.hi - self.lo
        return (flat - self.lo) / np.where(span < 1e-9, 1.0, span)

    def coords(self, points: np.ndarray) -> np.ndarray:
        return (points - self.low) / self.size

    def span(self) -> np.ndarray:
        """How many scene units one unit of u and of v spans"""
        span = self.hi - self.lo
        return np.where(span < 1e-9, 1.0, span)


def _flat_parts(source: Mobject, spacing: float, reference: _Reference, cache, used, adaptive: bool = False, subdivide: bool = True) -> list:
    """
    Each flat part of `source`, the fill of each of its mobjects and its stroke where the fill
    leaves it showing, as (key, serial, geometry, rgba): geometry being points, normals and
    triangles, kept in `cache` while its points stay the same, see _cached
    """
    from manimlib.mobject.types.vectorized_mobject import VMobject
    normal = reference.frame[1]
    parts = []
    pending = []
    for mob in source.get_family():
        if not isinstance(mob, VMobject) or not mob.has_points():
            continue
        # Each in its own plane, the whole's where it lies in that one, as letters do; told
        # cheaply, by how far its points stray from the whole's plane, before working it out
        mob_points = mob.get_points()
        off_plane = np.abs((mob_points - reference.frame[0]) @ normal).max()
        if off_plane <= 1e-6 * max(reference.size, 1.0):
            mob_frame = reference.frame
        else:
            own = _plane_frame(mob_points, normal)
            mob_frame = reference.frame if abs(own[1] @ normal) > 0.999 else own
        fill = mob.get_fill_opacity()
        if fill > 0:
            key = ("fill", id(mob))
            sheet = _cached(
                cache, used, key, mob, _settings(spacing, mob_frame, subdivide),
                lambda mob=mob, mob_frame=mob_frame: _flat_sheet(mob, spacing, mob_frame, subdivide),
            )
            if sheet is not None:
                rgba = (*color_to_rgb(mob.get_fill_color()), fill)
                parts.append((key, used[key][3] if used is not None else 0, sheet, rgba))
        # Its stroke too, where the fill does not cover it: an outline, or one being drawn
        if fill < 1 and mob.get_stroke_opacity() > 0:
            width = float(np.mean(mob.get_stroke_widths())) * STROKE_WIDTH_CONVERSION
            if width <= 0:
                continue
            key = ("line", id(mob))
            settings = _settings(spacing, mob_frame, adaptive)
            rgba = (*color_to_rgb(mob.get_stroke_color()), mob.get_stroke_opacity())
            entry = cache.get(key) if cache is not None else None
            points = mob.get_points()
            if (
                entry is not None and entry[1] == settings and entry[0].shape == points.shape
                and (np.array_equal(entry[0], points) or float(np.abs(entry[0] - points).max()) <= 1e-5)
            ):
                used[key] = entry
                if entry[2] is not None:
                    serial = (entry[3], round(width, 7))
                    parts.append((("stroke", id(mob)), serial, _stroke_strip(entry[2], width), rgba))
                continue
            # Worked out below, with every other stroke which changed
            parts.append(None)
            pending.append((len(parts) - 1, key, mob, mob_frame, settings, width, rgba))
    if pending:
        global _SERIAL
        lines = _stroke_centerlines([(mob, frame) for _, _, mob, frame, _, _, _ in pending], spacing, adaptive)
        for (index, key, mob, frame, settings, width, rgba), line in zip(pending, lines):
            _SERIAL += 1
            if used is not None:
                used[key] = (mob.get_points().copy(), settings, line, _SERIAL)
            if line is not None:
                parts[index] = (("stroke", id(mob)), (_SERIAL, round(width, 7)), _stroke_strip(line, width), rgba)
    return [part for part in parts if part is not None]


def _flatten(work: _Work, smooth_angle: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    A worked mesh as triangles, three corners each: their points, their normals, lit apart for
    each group and smooth by angle, which vertex of `work` each corner is, and where on the
    images each corner is
    """
    points, normals, corners, uvs = [], [], [], []
    for group, faces in work.faces.items():
        if len(faces) == 0:
            continue
        face_normals = _face_normals(work.points, faces)
        corner_normals = _vertex_normals(work.points, faces, face_normals)[faces]
        if smooth_angle < PI:
            # Smooth by angle: a corner whose shared normal turns further than smooth_angle
            # from its own triangle's is lit as that triangle, which keeps edges sharp
            own = face_normals / np.maximum(
                np.sqrt((face_normals ** 2).sum(axis=1, keepdims=True)), 1e-12,
            )
            cos = (corner_normals * own[:, None, :]).sum(axis=2)
            sharp = cos < np.cos(smooth_angle)
            if sharp.any():
                corner_normals = np.where(sharp[..., None], own[:, None, :], corner_normals)
        points.append(work.points[faces].reshape(-1, 3))
        normals.append(corner_normals.reshape(-1, 3))
        corners.append(faces.reshape(-1))
        own_uv = work.corner_uv.get(group)
        uvs.append(own_uv.reshape(-1, 2) if own_uv is not None else work.uv[faces].reshape(-1, 2))
    if not points:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64), np.zeros((0, 2))
    return np.concatenate(points), np.concatenate(normals), np.concatenate(corners), np.concatenate(uvs)


def _sheets(source: Mobject, spacing: float, cache: dict | None = None, reference: _Reference | None = None, subdivide: bool = True) -> _Work | None:
    """
    The whole of `source` as one mesh, before any modifier. Each part's triangles are kept in
    `cache` while its points stay the same, so that a source being animated, letter by letter
    say, only has what changed worked out again: the cache is left holding what this call used.
    """
    from manimlib.mobject.types.surface import Surface
    if len(source.get_all_points()) == 0:
        return None
    reference = reference or _Reference(source)
    used: dict | None = {} if cache is not None else None
    parts = [
        (geometry[0], np.tile(rgba, (len(geometry[0]), 1)), np.asarray(geometry[2]), geometry[3], None)
        for _, _, geometry, rgba in _flat_parts(source, spacing, reference, cache, used, adaptive=not subdivide, subdivide=subdivide)
    ] + [
        (geometry[0], geometry[1], geometry[2], geometry[3], geometry[4])
        for _, _, geometry, _ in _triangle_parts(source, cache, used)
    ]
    has_surfaces = False
    for mob in source.get_family():
        if isinstance(mob, Surface) and mob.has_points():
            sheet = _surface_sheet(mob, spacing, subdivide=subdivide)
            if sheet is not None:
                parts.append(sheet)
                has_surfaces = True
    if cache is not None:
        cache.clear()
        cache.update(used)
    if not parts:
        return None
    offsets = np.cumsum([0] + [len(p[0]) for p in parts])
    points = np.concatenate([p[0] for p in parts])
    rgba = np.concatenate([p[1] for p in parts])
    normals = np.concatenate([p[2] for p in parts])
    faces = np.concatenate([p[3] + offset for p, offset in zip(parts, offsets)])
    # Where on the mobject each point is: across the plane of the whole of it for flat ones, so
    # that one image covers a whole text, and across its grid for a surface
    uv = reference.uv(points)
    for part, offset in zip(parts, offsets):
        if part[4] is not None:
            uv[offset:offset + len(part[0])] = part[4]
    coords = reference.coords(points)
    base_span = reference.span()
    # Only surfaces have faces meeting at edges which displacing could open
    if has_surfaces:
        normals = _shared_normals(points, normals)
    work = _Work(points, uv, rgba, normals, faces, coords)
    work.uv_span = base_span
    return work


class TriangleMesh(Mobject):
    """
    A mesh of triangles as a source for Mesh3D: vertices, the triangles between them, where on
    its images each vertex is, and their colors. What a model file is made into, see
    manimlib.mobject.model. Not drawn itself.
    """
    data_dtype: np.dtype = np.dtype([
        ("point", np.float32, (3,)),
        ("rgba", np.float32, (4,)),
    ])

    def __init__(
        self,
        vertices: Annotated[Vect3Array, Example("[[-1, -1, 0], [1, -1, 0], [0, 1, 0]]")],
        faces: Annotated[Any, Example("[[0, 1, 2]]")],
        uv=None,
        colors=None,
        **kwargs
    ):
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        vertices = np.asarray(vertices, dtype=np.float64)
        self.uv = np.zeros((len(vertices), 2)) if uv is None else np.asarray(uv, dtype=np.float64)
        super().__init__(**kwargs)
        self.set_points(vertices)
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float64)
            if colors.max() > 1.0:
                colors = colors / 255.0
            if colors.shape[1] == 3:
                colors = np.concatenate([colors, np.ones((len(colors), 1))], axis=1)
            self.data["rgba"] = colors
        else:
            self.data["rgba"] = np.ones((len(vertices), 4))

    def init_colors(self) -> None:
        pass

    def copy(self, deep: bool = False):
        result = super().copy(deep)
        result.faces = self.faces
        result.uv = self.uv
        return result

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="2.7" cy="21.3" r="1.2" fill="#FFFFFF"/>'
        '<circle cx="21.3" cy="21.3" r="1.2" fill="#FFFFFF"/>'
        '<circle cx="12.0" cy="2.7" r="1.2" fill="#FFFFFF"/>'
        '</svg>'
    )


def _triangle_parts(source: Mobject, cache, used) -> list:
    """Each TriangleMesh in `source`, as parts the way _flat_parts makes them, with its own uv"""
    parts = []
    for mob in source.get_family():
        if not isinstance(mob, TriangleMesh) or not mob.has_points():
            continue
        key = ("triangles", id(mob))

        def make(mob=mob):
            points = mob.get_points().astype(np.float64)
            normals = _vertex_normals(points, mob.faces)
            return points, mob.data["rgba"].astype(np.float64), normals, mob.faces, mob.uv
        geometry = _cached(cache, used, key, mob, (), make)
        serial = (used[key][3], mob.data.version) if used is not None else 0
        parts.append((key, serial, geometry, None))
    return parts


# Drawing

class MeshDrawing(SurfaceDrawing):
    """
    A Mesh3D's drawing. Opaque, as any surface. See-through, in two passes: its depth alone,
    then its color only where it is the nearest surface of the mesh, so that a solid faded to
    half shows as one, its back and the insides of its walls hidden by its front, rather than
    every layer of it blended over the others, each a little lighter, in whatever order its
    triangles happen to be sorted.
    """

    def write_uniforms(self) -> bool:
        # No sorting of triangles, which the passes below make needless
        from manimlib.renderer.drawing import Drawing
        changed = Drawing.write_uniforms(self)
        self.ordered = False
        return changed

    def can_follow(self, previous) -> bool:
        """
        Never drawn together with the mesh before it when either is moved by its transform,
        see Mesh3D.set_transform: a run is drawn with its first member's transform from where
        its records start, and the records of two meshes need not lie one after the other.
        Two wheels of a car turning alike would otherwise draw a third wheel, or nothing, in
        place of the second
        """
        if self.mobject._transform is not None or getattr(previous.mobject, "_transform", None) is not None:
            return False
        return super().can_follow(previous)

    def draw_passes(self, render_pass) -> None:
        from manimlib.renderer.drawing import Drawing
        if self.mobject.is_opaque() or not self.depth_test:
            Drawing.draw_passes(self, render_pass)
            return
        vertices = self.material.verts_per_record * self.records
        self.draw_pass(render_pass, "main", _DEPTH_ONLY, vertices)
        self.draw_pass(render_pass, "main", _NEAREST_COLOR, vertices)


def _pipeline_states():
    from manimlib.renderer.pipeline import PipelineState
    return (
        PipelineState(depth_write=True, depth_compare="less", color_write=False),
        PipelineState(depth_write=False, depth_compare="less-equal"),
    )


_DEPTH_ONLY, _NEAREST_COLOR = _pipeline_states()


# The mobject

# Kept as the last records of a mesh, and moved with it however it is moved: a point and three
# short steps from it, from which where the mesh has been moved to since it was worked out is
# read back. Six records, to make two triangles of no area.
_ANCHOR_STEP = 0.01


@init_redirect("load_model", label="Load model file", arg_map={"source": "path"})
class Mesh3D(Mobject):
    """
    A mobject made solid and reshaped in 3D by a stack of modifiers, see the module's docstring.

    source: what it is made from, flat or 3D; kept as it is, apart from the scene
    modifiers: applied in order
    detail: how far apart the points of a flat mobject's mesh are, in scene units; about a
        hundredth of its size unless given. A surface keeps its own resolution unless it is
        much coarser than that.
    smooth_angle: how sharp a turn between triangles is still lit as smooth, as Blender's auto
        smooth; PI to light everything smoothly
    """
    drawing_class: type = MeshDrawing
    shader_file: str = "mesh.wgsl"
    verts_per_record: int = 1
    pointlike_data_keys = ["point", "normal_tip"]
    data_dtype: np.dtype = np.dtype([
        ("point", np.float32, (3,)),
        ("normal_tip", np.float32, (3,)),
        ("rgba", np.float32, (4,)),
        ("uv", np.float32, (2,)),
    ])
    uniform_dtype: np.dtype = uniform_block_dtype(
        *COMMON_UNIFORMS,
        ("base_color", 4),
        ("emissive", 4),
        ("pbr", 4),
        ("uv_transform", 4),
        # Where the graphics card puts it, see set_transform
        ("transform", 16),
        # x: whether it mirrors the screen, see PBRMaterial.screen_reflections
        ("options", 4),
    )
    # Images tile, see materials.PBRMaterial.uv_scale
    texture_repeat: bool = True

    def __init__(
        self,
        source: Annotated[Mobject | ModelPath, Widget("code"), Example("Sphere(radius=1.2)")],
        *modifiers: Modifier,
        detail: float | None = None,
        smooth_angle: Angle = 40 * DEGREES,
        shading: tuple[float, float, float] = (0.3, 0.2, 0.4),
        depth_test: bool = True,
        sort_to_camera: bool = False,
        material: PBRMaterial | None = None,
        cast_shadows: bool = True,
        **kwargs,
    ):
        # Whether it shades what is behind it from the scene's lights, see mobject.lights
        self.casts_shadows = cast_shadows
        # Whether it stays put, so that its shadow is drawn once rather than every frame
        # something else moves, see Renderer.render_shadows
        self.static_shadow = False
        # How near and how far from the camera it is drawn, None for always: a detailed
        # version for near and a light one for far, see Renderer.out_of_view
        self.draw_range: tuple[float, float] | None = None
        from manimlib.mobject.materials import PBRMaterial
        from manimlib.renderer.texture import ImageFile
        color = kwargs.pop("color", None)
        if isinstance(source, (str, os.PathLike)):
            source, loaded_material = self._source_from_model_file(source)
            if material is None and loaded_material is not None:
                material = loaded_material
        self.material = material or PBRMaterial()
        kwargs["textures"] = {
            name: ImageFile(path) for name, path in self.material.texture_files().items()
        }
        self.source = source.copy()
        self.modifiers: list[Modifier] = list(modifiers)
        self.detail = detail
        self.smooth_angle = smooth_angle
        self.sort_to_camera = sort_to_camera
        self.time = 0.0
        self._base: _Work | None = None
        # Each part of the source's triangles, see _sheets, and each part as the stack made
        # it, see _build_by_parts
        self._sheet_cache: dict = {}
        self._part_cache: dict = {}
        # Where on the whole source things are, held still while an animation of the source
        # plays, see SourceAnimation
        self._frozen_reference: _Reference | None = None
        self._base_key = None
        self._built_key = None
        self._anchor_origin: np.ndarray | None = None
        self.opaque_version = 0
        self.opaque = True
        self._transform: np.ndarray | None = None
        self._local_box_key = None
        self._local_box = None
        super().__init__(shading=shading, depth_test=depth_test, **kwargs)
        self.uniforms["transform"] = np.eye(4).ravel()
        self._apply_material_uniforms()
        self.refresh(force=True)
        if color is not None:
            self.set_color(color)
        self.add_updater(lambda m, dt: m._advance(dt))

    @staticmethod
    def _source_from_model_file(path: str | os.PathLike):
        """Load a 3D model file (.glb, .gltf, .obj, .ply, .stl, ...) as a single TriangleMesh."""
        from manimlib.mobject.model import load_model
        model = load_model(str(path), lights=False)
        parts = [m for m in model.meshes.values() if isinstance(m.source, TriangleMesh) and len(m.source.faces)]
        if not parts:
            raise ValueError(f"Model file contains no triangle meshes: {path}")
        if len(parts) == 1:
            return parts[0].source, parts[0].material
        verts_list = []
        faces_list = []
        uvs_list = []
        colors_list = []
        has_uv = all(p.source.uv is not None for p in parts)
        has_colors = all(p.source.colors is not None for p in parts)
        offset = 0
        for p in parts:
            src = p.source
            verts_list.append(src.vertices)
            faces_list.append(src.faces + offset)
            if has_uv:
                uvs_list.append(src.uv)
            if has_colors:
                colors_list.append(src.colors)
            offset += len(src.vertices)
        combined = TriangleMesh(
            np.vstack(verts_list),
            np.vstack(faces_list),
            uv=np.vstack(uvs_list) if has_uv else None,
            colors=np.vstack(colors_list) if has_colors else None,
        )
        return combined, parts[0].material

    def _apply_material_uniforms(self) -> None:
        u = self.material.uniforms()
        use_vert_rgb = (
            self.material.color is None
            or any(isinstance(m, TriangleMesh) for m in self.source.get_family())
        )
        u["pbr"] = [*u["pbr"][:3], 1.0 if use_vert_rgb else 0.0]
        for key, value in u.items():
            self.uniforms[key] = value

    def set_screen_reflections(self, strength: float, recurse: bool = True) -> Self:
        """
        How much it mirrors what else is on screen, 1 as its material says to, 0 not at all:
        what it mirrors leaving the scene can be let go of little by little, rather than its
        reflection going all at once. Only this mesh's, its material may be shared
        """
        for mob in (self.get_family() if recurse else [self]):
            if isinstance(mob, Mesh3D):
                full = float(np.clip(float(getattr(mob.material, "screen_reflections", True)), 0.0, 1.0))
                options = np.array(mob.uniforms["options"], dtype=float)
                options[0] = full * float(np.clip(strength, 0.0, 1.0))
                mob.uniforms["options"] = options
        return self

    def set_material(self, material: PBRMaterial | None = None, **changes) -> Self:
        """
        What it is made of, see materials.PBRMaterial: a new one, or its own with `changes`:

            mesh.set_material(roughness=0.2, emissive=WHITE)
        """
        from manimlib.mobject.materials import PBRMaterial
        from manimlib.renderer.texture import ImageFile
        material = (material or self.material).copy()
        for key, value in changes.items():
            if key == "bump":
                from manimlib.mobject.materials import normal_map_from_height
                material.normal_map = normal_map_from_height(value, changes.get("bump_strength", 2.0))
            elif key != "bump_strength":
                setattr(material, key, value)
        self.material = material
        self._apply_material_uniforms()
        for name, path in material.texture_files().items():
            if not isinstance(self.textures.get(name), ImageFile) or self.textures[name].path != path:
                self.textures[name] = ImageFile(path)
        return self

    def init_points(self) -> None:
        # Made by refresh, once the stack is known
        pass

    def init_colors(self) -> None:
        # The source's, see refresh
        pass

    # Working it out

    def add_modifier(self, *modifiers: Modifier) -> Self:
        self.modifiers.extend(modifiers)
        return self.refresh()

    def remove_modifier(self, modifier: Modifier | type) -> Self:
        self.modifiers = [
            m for m in self.modifiers
            if not (m is modifier or (isinstance(modifier, type) and isinstance(m, modifier)))
        ]
        return self.refresh()

    def animate_source(self, animation: type | Callable, *args, **kwargs) -> SourceAnimation:
        """
        `animation` played on the source, `animation(source, *args, **kwargs)`, and shown by the
        mesh frame by frame, the source itself staying out of the scene:

            self.play(mesh.animate_source(Write, run_time=2))
        """
        return SourceAnimation(self, animation(self.source, *args, **kwargs))

    def get_modifier(self, kind: type) -> Modifier | None:
        return next((m for m in self.modifiers if isinstance(m, kind)), None)

    @property
    def animated(self) -> bool:
        return any(m.animated for m in self.modifiers)

    def _advance(self, dt: float) -> None:
        self.time += dt
        # The source's own updaters, an always_redraw say, or a path traced bit by bit: the
        # source is no submobject, so nothing else runs them
        self.source.update(dt)
        self.refresh()

    def _source_key(self) -> tuple:
        return tuple(
            (id(m), m.data.version, m.uniforms.version) for m in self.source.get_family()
        ) + (self.detail,)

    def _spacing(self) -> float:
        if self.detail is not None:
            return float(self.detail)
        size = max(self.source.get_width(), self.source.get_height(), self.source.get_depth())
        return max(size / 100.0, 1e-3)

    def _needs_subdivision(self) -> bool:
        return self.detail is not None or any(not isinstance(m, Extrude) for m in self.modifiers)

    def refresh(self, force: bool = False) -> Self:
        """Works the mesh out again, where anything it is worked out from has changed"""
        subdivide = self._needs_subdivision()
        source_key = (self._source_key(), subdivide)
        key = (
            source_key,
            tuple(m.signature() for m in self.modifiers),
            self.time if self.animated else None,
        )
        if not force and key == self._built_key:
            return self
        new_colors = self._base_key is None or source_key != self._base_key
        self._base_key = source_key
        self._built_key = key
        if self._by_parts():
            built = self._build_by_parts()
        else:
            if new_colors or self._base is None:
                self._base = _sheets(
                    self.source, self._spacing(), self._sheet_cache, self._frozen_reference,
                    subdivide=subdivide,
                )
            built = self._build_whole()
        self._write(built, new_colors)
        return self

    def _by_parts(self) -> bool:
        """Whether each part can be worked out on its own: a flat source, and every modifier
        local, see Modifier.local"""
        from manimlib.mobject.types.surface import Surface
        return all(m.local for m in self.modifiers) and not any(
            isinstance(m, Surface) for m in self.source.get_family()
        )

    def _build_by_parts(self):
        """
        The mesh part by part, each the stack applied to it alone, and kept while its geometry,
        where it lies on the whole and the stack stay the same: an animation of the source,
        Write say, has only the letters it is changing worked out again each frame
        """
        reference = self._frozen_reference or _Reference(self.source)
        signature = (
            reference.signature,
            tuple(m.signature() for m in self.modifiers),
            self.time if self.animated else None,
            self.smooth_angle,
        )
        used: dict = {}
        # Strokes sampled by their bend where nothing will displace them, see _stroke_centerlines
        adaptive = self._fast_extrusion() is not None
        subdivide = self._needs_subdivision()
        parts = _flat_parts(self.source, self._spacing(), reference, self._sheet_cache, used, adaptive, subdivide)
        parts += _triangle_parts(self.source, self._sheet_cache, used)
        # Parts not drawn this frame are kept while their mobject is still in the source, a
        # letter's fill while Write is still tracing its outline say, so that they are ready
        # when they show
        alive = {id(m) for m in self.source.get_family()}
        self._sheet_cache = {
            k: v for k, v in {**self._sheet_cache, **used}.items() if k[1] in alive
        }
        cache, kept = self._part_cache, {}
        todo = [
            index for index, (key, serial, _, _) in enumerate(parts)
            if cache.get(key) is None or cache[key][0] != (serial, signature)
        ]
        fast = self._fast_extrusion()
        quick = [i for i in todo if fast is not None and len(parts[i][2]) > 5 and parts[i][2][5] is not None]
        slow = [i for i in todo if i not in set(quick)]
        made_now = self._work_parts([parts[i][2] for i in slow], reference)
        made_by_index = dict(zip(slow, made_now))
        if quick:
            strips = _extruded_strips(
                [parts[i][2][5][1:] for i in quick], fast[0], fast[1], reference,
            )
            made_by_index.update(zip(quick, strips))
        # Each part placed wherever the mesh has been moved, as the gpu reads it, kept while
        # neither the part nor where the mesh is changes: a part left alone costs nothing more
        placement = self._moved_placement()
        where = None if placement is None else tuple(np.round(np.concatenate([
            placement[0], placement[1], placement[2].ravel(),
        ]), 9))
        points, tips, rgba, uv = [], [], [], []
        for index, (key, serial, geometry, color) in enumerate(parts):
            entry = None if index in made_by_index else cache[key]
            made = made_by_index[index] if entry is None else entry[1]
            if entry is not None and len(entry) > 2 and entry[2] == where:
                placed = entry[3]
            else:
                placed = self._place(made[0], made[1], placement)
            kept[key] = ((serial, signature), made, where, placed)
            points.append(placed[0])
            tips.append(placed[1])
            uv.append(made[2])
            rgba.append(made[3] if color is None else np.broadcast_to(color, (len(made[0]), 4)))
        self._part_cache = {k: v for k, v in {**cache, **kept}.items() if k[1] in alive}
        if not points:
            return ("placed", np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 4)), np.zeros((0, 2)))
        return (
            "placed", np.concatenate(points), np.concatenate(tips), np.concatenate(rgba),
            np.concatenate(uv),
        )

    def _moved_placement(self):
        """Where the mesh has been moved since it was first worked out, None if nowhere"""
        placement = self._placement()
        if placement is None:
            return None
        then, now, linear = placement
        if np.allclose(then, now, atol=1e-9) and np.allclose(linear, np.eye(3), atol=1e-6):
            return None
        return placement

    @staticmethod
    def _place(points: np.ndarray, normals: np.ndarray, placement) -> tuple[np.ndarray, np.ndarray]:
        """Points and the tips of their normals, placed, as float32"""
        if placement is None:
            return points.astype(np.float32), (points + normals).astype(np.float32)
        then, now, linear = placement
        placed = (points - then) @ linear.T + now
        return placed.astype(np.float32), (placed + normals @ linear.T).astype(np.float32)

    def _fast_extrusion(self) -> tuple[float, float] | None:
        """
        Where the front and back of a stroke go, for a stack of one Extrude or none, which a
        stroke is built for straight from its centerline, see _extruded_strip; None otherwise
        """
        if not self.modifiers:
            return (0.0, 0.0)
        if len(self.modifiers) == 1 and type(self.modifiers[0]) is Extrude:
            e = self.modifiers[0]
            return (e.depth * (1 + e.offset) / 2, -e.depth * (1 - e.offset) / 2)
        return None

    def _work_parts(self, geometries: list, reference: _Reference) -> list:
        """
        The stack applied to several parts at once, as one mesh, and the triangles split back
        into each part's: a stack of local modifiers treats each the same either way, and one
        pass over all of them costs a fraction of one per part
        """
        if not geometries:
            return []
        counts = [len(g[0]) for g in geometries]
        offsets = np.cumsum([0] + counts)
        p = np.concatenate([g[0] for g in geometries])
        n = np.concatenate([g[2] for g in geometries])
        faces = np.concatenate([g[3] + offset for g, offset in zip(geometries, offsets)])
        # Each part's own uv and colors where it has them, a model's say
        uv = np.concatenate([
            g[4] if len(g) > 4 and g[4] is not None else reference.uv(g[0]) for g in geometries
        ])
        rgba = np.concatenate([
            g[1] if g[1] is not None else np.zeros((len(g[0]), 4)) for g in geometries
        ])
        work = _Work(p, uv, rgba, n, faces, reference.coords(p))
        work.part = np.repeat(np.arange(len(geometries)), counts)
        work.uv_span = reference.span()
        for modifier in self.modifiers:
            modifier.apply(work, self.time)
        points, normals, corners, corner_uv = _flatten(work, self.smooth_angle)
        # Each triangle's part, its corners kept together
        owner = work.part[corners[0::3]]
        order = np.argsort(owner, kind="stable")
        bounds = np.searchsorted(owner[order], np.arange(len(geometries) + 1))
        tri_points = points.reshape(-1, 3, 3)[order]
        tri_normals = normals.reshape(-1, 3, 3)[order]
        tri_uv = corner_uv.reshape(-1, 3, 2)[order]
        tri_rgba = work.rgba[corners].reshape(-1, 3, 4)[order]
        return [
            (
                tri_points[a:b].reshape(-1, 3), tri_normals[a:b].reshape(-1, 3),
                tri_uv[a:b].reshape(-1, 2), tri_rgba[a:b].reshape(-1, 4),
            )
            for a, b in zip(bounds[:-1], bounds[1:])
        ]

    def _build_whole(self):
        """The mesh worked out whole, the stack applied to all of it at once"""
        base = self._base
        if base is None:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 4)), np.zeros((0, 2))
        work = _Work(base.points, base.uv, base.rgba, base.normals, base.faces["front"], base.coords)
        work.uv_span = base.uv_span
        for modifier in self.modifiers:
            modifier.apply(work, self.time)
        points, normals, corners, corner_uv = _flatten(work, self.smooth_angle)
        return points, normals, work.rgba[corners], corner_uv

    def _placement(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Where the mesh has been moved since it was worked out: origin then, origin now, and
        the linear part, read off the anchors it carries"""
        if self._anchor_origin is None or len(self.data) < 6:
            return None
        anchors = self.data["point"][-6:].astype(np.float64)
        origin = anchors[0]
        linear = np.stack([anchors[2] - origin, anchors[3] - origin, anchors[4] - origin], axis=1)
        return self._anchor_origin, origin, linear / _ANCHOR_STEP

    def _write(self, built, new_colors: bool) -> None:
        """The triangles made into the mesh's data, placed wherever it has been moved since"""
        if isinstance(built[0], str):
            # Placed already, part by part, see _build_by_parts
            _, points, tips, rgba, uv = built
            if self._anchor_origin is None:
                self._anchor_origin = (points.min(axis=0) + points.max(axis=0)) / 2 if len(points) else np.zeros(3)
            if len(self.data) >= 6 and self._placement() is not None:
                anchors = self.data["point"][-6:].copy()
            else:
                o, s = self._anchor_origin, _ANCHOR_STEP
                anchors = np.array([o, o, o + s * RIGHT, o + s * UP, o + s * OUT, o + s * OUT])
            self._store(points, tips, anchors, rgba, uv, new_colors)
            return
        points, normals, rgba, uv = built
        placement = self._placement()
        if self._anchor_origin is None:
            self._anchor_origin = (points.min(axis=0) + points.max(axis=0)) / 2 if len(points) else np.zeros(3)
        o = self._anchor_origin
        s = _ANCHOR_STEP
        anchors = np.array([o, o, o + s * RIGHT, o + s * UP, o + s * OUT, o + s * OUT])
        if placement is not None:
            then, now, linear = placement
            if not (np.allclose(then, now, atol=1e-9) and np.allclose(linear, np.eye(3), atol=1e-6)):
                def place(p):
                    return now + (p - then) @ linear.T
                tips = place(points + normals)
                points = place(points)
                anchors = place(anchors)
            else:
                # Not moved since it was first worked out
                tips = points + normals
        else:
            tips = points + normals

        self._store(points, tips, anchors, rgba, uv, new_colors)

    def _store(self, points, tips, anchors, rgba, uv, new_colors: bool) -> None:
        old_rgba = self.data["rgba"][:-6] if len(self.data) >= 6 else None
        n = len(points)
        keep_colors = not new_colors and old_rgba is not None and len(old_rgba) == n
        kept = old_rgba.copy() if keep_colors else None
        # One record array filled field by field and handed over whole, rather than a field
        # at a time into the mesh's own
        records = np.empty(n + 6, dtype=self.data.dtype)
        records["point"][:n] = points
        records["point"][n:] = anchors
        records["normal_tip"][:n] = tips
        records["normal_tip"][n:] = anchors
        records["uv"][:n] = uv
        records["uv"][n:] = 0.0
        records["rgba"][:n] = kept if keep_colors else rgba
        records["rgba"][n:] = 0.0
        # Handed over whole, the old records not copied over first only to be written over
        self.data.set_array(records)
        self.data.version += 1
        self.refresh_bounding_box()

    # Drawing

    def set_transform(self, matrix=None) -> Self:
        """
        Moved, turned or scaled on the graphics card by a 4x4 matrix, applied to its points as
        they are, which stay as they were: the way to move a big mesh every frame, a car down a
        street say, without working out its points and sending them over again each time. None
        for none. Shadows, reflections and its bounding box follow it.

            wheel.set_transform(rotation_about(axle, angle))
        """
        m = None if matrix is None else np.asarray(matrix, dtype=np.float64).reshape(4, 4)
        if m is not None and np.allclose(m, np.eye(4)):
            m = None
        self._transform = m
        # WGSL reads a mat4 a column at a time
        self.uniforms["transform"] = (np.eye(4) if m is None else m).T.ravel()
        self.refresh_bounding_box()
        return self

    def get_transform(self) -> np.ndarray:
        return np.eye(4) if self._transform is None else self._transform.copy()

    def compute_bounding_box(self) -> np.ndarray:
        # Its anchors left out, which stay where the mesh was first worked out however far
        # its source has since moved; worked out again only when its points change, the
        # transform moving just its corners
        key = (self.data.version, len(self.data))
        if key != self._local_box_key:
            points = self.data["point"][:-6] if len(self.data) > 6 else self.data["point"][:0]
            self._local_box = None if len(points) == 0 else (points.min(axis=0), points.max(axis=0))
            self._local_box_key = key
        if self._local_box is None:
            return np.zeros((3, 3))
        low, high = self._local_box
        if self._transform is not None:
            corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
            moved = corners @ self._transform[:3, :3].T + self._transform[:3, 3]
            low, high = moved.min(axis=0), moved.max(axis=0)
        return np.array([low, (low + high) / 2, high])

    def get_triangles(self) -> tuple[np.ndarray, np.ndarray]:
        points = self.data["point"][:-6] if len(self.data) >= 6 else self.data["point"][:0]
        count = len(points) // 3
        corners = points[:3 * count].reshape((count, 3, 3))
        centers = corners.mean(axis=1)
        if self._transform is not None:
            centers = centers @ self._transform[:3, :3].T + self._transform[:3, 3]
        return 3 * np.arange(count), centers

    def is_opaque(self) -> bool:
        version = self.data.version
        if version != self.opaque_version:
            self.opaque_version = version
            alphas = self.data["rgba"][:-6, 3] if len(self.data) > 6 else np.ones(1)
            self.opaque = bool(alphas.min() >= 1.0) if len(alphas) else True
        # Its material's opacity too, see fade: one number for the whole mesh
        return self.opaque and float(self.uniforms["base_color"][3]) >= 1.0

    def fade(self, opacity: float, recurse: bool = True) -> Self:
        """
        How opaque it is as a whole, 1 as its material says, 0 not seen, by its material's
        opacity rather than each vertex's: nothing of its points is touched or sent again to
        the graphics card, so that fading out a city of millions of them costs nothing. Its
        shadow stays, see Light.shadow_strength
        """
        for mob in (self.get_family() if recurse else [self]):
            if isinstance(mob, Mesh3D):
                base = np.array(mob.uniforms["base_color"], dtype=float)
                base[3] = float(mob.material.opacity) * float(np.clip(opacity, 0.0, 1.0))
                mob.uniforms["base_color"] = base
        return self

    # Its own looks

    def set_color(self, color: ManimColor | Sequence[ManimColor] | None, opacity: float | None = None, recurse: bool = True) -> Self:
        """Every face of it this color, which the source then has too"""
        if color is not None or opacity is not None:
            if color is not None and self.material.color is not None:
                self.material = self.material.copy()
                self.material.color = color
                self._apply_material_uniforms()
            self.source.set_color(color, opacity=opacity) if color is not None else self.source.set_opacity(opacity)
            self.refresh()
        return self

    def set_opacity(self, opacity: float | None, recurse: bool = True) -> Self:
        if opacity is not None and len(self.data) > 6:
            rgba = self.data["rgba"].copy()
            rgba[:-6, 3] = opacity
            self.data["rgba"] = rgba
        return self

    def copy(self, deep: bool = False) -> Self:
        result = super().copy(deep)
        result.source = self.source.copy()
        result.modifiers = [m.copy() for m in self.modifiers]
        result._sheet_cache = {}
        result._part_cache = {}
        # Its source is a copy, with ids and versions of its own, of what this one was already
        # worked out from: up to date, so that its colors, faded say, are not painted over
        result._base_key = (result._source_key(), result._needs_subdivision())
        result._built_key = (
            result._base_key,
            tuple(m.signature() for m in result.modifiers),
            self._built_key[2] if self._built_key else None,
        )
        return result

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2.0,11.9 2.0,12.5 2.0,12.7 2.1,13.3 2.2,13.9 2.2,14.1 2.4,14.7 2.5,15.3 2.8,15.8 2.8,16.0 3.1,16.5 3.4,17.0 3.5,17.2 3.8,17.7 4.1,18.2 4.3,18.3 4.6,18.8 5.0,19.2 5.2,19.3 5.6,19.7 5.8,19.8 6.2,20.1 6.4,20.3 6.8,20.5 7.0,20.7 7.4,20.9 7.6,21.0 7.8,21.1 8.2,21.3 8.4,21.3 8.6,21.4 9.0,21.5 9.2,21.6 9.4,21.7 9.7,21.7 10.0,21.8 10.2,21.8 10.4,21.9 10.6,21.9 10.8,21.9 11.0,22.0 11.2,22.0 11.5,22.0 11.7,22.0 11.9,22.0 12.2,22.0 12.4,22.0 12.6,22.0 12.9,22.0 13.1,21.9 13.3,21.9 13.5,21.9 13.7,21.9 13.9,21.8 14.2,21.7 14.4,21.7 14.7,21.6 14.9,21.6 15.1,21.5 15.5,21.4 15.7,21.3 15.8,21.2 16.3,21.0 16.5,20.9 16.9,20.7 17.1,20.6 17.5,20.3 17.7,20.2 17.9,20.1 18.1,19.9 18.3,19.8 18.7,19.4 18.9,19.2 19.3,18.8 19.4,18.7 19.8,18.3 20.1,17.8 20.3,17.6 20.6,17.1 20.9,16.6 21.0,16.4 21.2,15.9 21.4,15.4 21.5,15.2 21.7,14.6 21.8,14.0 21.9,13.5 21.9,13.2 22.0,12.7 22.0,12.1 22.0,11.5 22.0,11.3 21.9,10.7 21.8,10.1 21.8,9.9 21.6,9.3 21.5,8.7 21.2,8.2 21.2,8.0 20.9,7.5 20.6,7.0 20.5,6.8 20.2,6.3 19.9,5.8 19.7,5.7 19.4,5.2 19.0,4.8 18.8,4.7 18.4,4.3 18.2,4.2 17.8,3.9 17.6,3.7 17.2,3.5 17.0,3.3 16.6,3.1 16.4,3.0 16.2,2.9 15.8,2.7 15.6,2.7 15.4,2.6 15.0,2.5 14.8,2.4 14.6,2.3 14.3,2.3 14.0,2.2 13.8,2.2 13.6,2.1 13.4,2.1 13.2,2.1 13.0,2.0 12.8,2.0 12.5,2.0 12.3,2.0 12.1,2.0 11.8,2.0 11.6,2.0 11.4,2.0 11.1,2.0 10.9,2.1 10.7,2.1 10.5,2.1 10.3,2.1 10.1,2.2 9.8,2.3 9.6,2.3 9.3,2.4 9.1,2.4 8.9,2.5 8.5,2.6 8.3,2.7 8.2,2.8 7.7,3.0 7.5,3.1 7.1,3.3 6.9,3.4 6.5,3.7 6.3,3.8 6.1,3.9 5.9,4.1 5.7,4.2 5.3,4.6 5.1,4.8 4.7,5.2 4.6,5.3 4.2,5.7 3.9,6.2 3.7,6.4 3.4,6.9 3.1,7.4 3.0,7.6 2.8,8.1 2.6,8.6 2.5,8.8 2.3,9.4 2.2,10.0 2.1,10.5 2.1,10.8 2.0,11.3" fill="#888888" fill-opacity="1.00" stroke="#888888" stroke-width="0.8"/>'
        '</svg>'
    )


class SourceAnimation(Animation):
    """
    An animation of a Mesh3D's source shown by the mesh, see Mesh3D.animate_source. Played as
    the scene plays this one, so run_time and rate_func given to play reach it.
    """

    def __init__(self, mesh: Mesh3D, animation: Animation, **kwargs):
        self.inner = animation
        super().__init__(
            mesh, run_time=animation.get_run_time(), rate_func=lambda t: t, **kwargs,
        )

    def update_rate_info(self, run_time=None, rate_func=None, lag_ratio=None):
        self.inner.update_rate_info(run_time, rate_func, lag_ratio)
        self.run_time = self.inner.get_run_time()
        return self

    def get_run_time(self) -> float:
        return self.inner.get_run_time()

    def begin(self) -> None:
        # Where on the whole source things are is held as it is now while this plays, so that
        # a map does not slide as the source grows, and a part left alone is not worked out
        # again just because the whole moved on, see Mesh3D._build_by_parts
        self.mobject._frozen_reference = _Reference(self.mobject.source)
        # Every part worked out as the source is now, before the animation takes it apart, so
        # that one coming back, a letter's fill as Write fills it say, is ready
        self.mobject.refresh(force=True)
        self.inner.begin()
        self.mobject.refresh()

    def update_reference_mobjects(self, dt: float, frame_rate: float = 30.0) -> None:
        self.inner.update_reference_mobjects(dt, frame_rate=frame_rate)

    def interpolate(self, alpha: float) -> None:
        self.inner.interpolate(alpha)
        self.mobject.refresh()

    def finish(self) -> None:
        self.inner.finish()
        self.mobject._frozen_reference = None
        self.mobject.refresh(force=True)

    def clean_up_from_scene(self, scene) -> None:
        # What the inner animation would add to or take from the scene is the source, which
        # is not in it; the mesh stays
        pass

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z M12 12l8-4.5 M12 12v9 M12 12L4 7.5" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class AnimateModifier(Animation):
    """
    Takes settings of one of a Mesh3D's modifiers from where they are to where they are asked
    to be, as numbers or arrays:

        self.play(AnimateModifier(mesh, displace, strength=0.5))
    """

    def __init__(self, mesh: Mesh3D, modifier: Modifier, **targets):
        options = {k: targets.pop(k) for k in list(targets) if k in ("run_time", "rate_func", "lag_ratio")}
        self.modifier = modifier
        self.targets = {k: np.asarray(v, dtype=np.float64) for k, v in targets.items()}
        self.starts: dict = {}
        super().__init__(mesh, **options)

    def begin(self) -> None:
        self.starts = {k: np.asarray(getattr(self.modifier, k), dtype=np.float64) for k in self.targets}
        super().begin()

    def interpolate_mobject(self, alpha: float) -> None:
        alpha = self.rate_func(alpha)
        for key, end in self.targets.items():
            value = self.starts[key] + (end - self.starts[key]) * alpha
            setattr(self.modifier, key, float(value) if value.ndim == 0 else value)
        self.mobject.refresh()

    def create_starting_mobject(self) -> Mobject:
        # Nothing to keep a copy of: the modifier is what changes
        return self.mobject

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z M12 12l8-4.5 M12 12v9 M12 12L4 7.5" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )
