from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Groups & Booleans'

import copy
from functools import wraps
import inspect
import itertools as it
import os
import pickle
import random
import sys

import numbers
import numpy as np

from manimlib.constants import DEFAULT_MOBJECT_TO_EDGE_BUFF
from manimlib.constants import DEFAULT_MOBJECT_TO_MOBJECT_BUFF
from manimlib.constants import DOWN, IN, LEFT, ORIGIN, OUT, RIGHT, UP
from manimlib.constants import FRAME_X_RADIUS, FRAME_Y_RADIUS
from manimlib.constants import MED_SMALL_BUFF
from manimlib.constants import TAU
from manimlib.constants import DEFAULT_MOBJECT_COLOR
from manimlib.event_handler import EVENT_DISPATCHER
from manimlib.event_handler.event_listner import EventListener
from manimlib.event_handler.event_type import EventType
from manimlib.logger import log
from manimlib.renderer.drawing import Drawing
from manimlib.renderer.texture import TextureSource
from manimlib.renderer.texture import check_texture_filter
from manimlib.renderer.uniform_block import COMMON_UNIFORMS
from manimlib.renderer.uniform_block import Uniforms
from manimlib.renderer.uniform_block import uniform_block_dtype
from manimlib.typing import editor_method
from manimlib.utils.structured_array import StructuredArray
from manimlib.utils import native as native_ops
from manimlib.utils.color import color_gradient
from manimlib.utils.color import color_to_rgb
from manimlib.utils.color import get_colormap_list
from manimlib.utils.color import rgb_to_hex
from manimlib.utils.iterables import arrays_match
from manimlib.utils.iterables import list_update
from manimlib.utils.iterables import listify
from manimlib.utils.iterables import resize_array
from manimlib.utils.iterables import resize_preserving_order
from manimlib.utils.iterables import resize_with_interpolation
from manimlib.utils.iterables import keep_larger
from manimlib.utils.bezier import integer_interpolate
from manimlib.utils.bezier import interpolate
from manimlib.utils.paths import straight_path
from manimlib.renderer.shader_source import get_colormap_code
from manimlib.utils.space_ops import angle_of_vector
from manimlib.utils.space_ops import get_norm
from manimlib.utils.space_ops import rotation_matrix_transpose
from manimlib.typing import UnsignedFloat, UnsignedInt

from typing import TYPE_CHECKING
from typing import TypeVar, Generic, Iterable
SubmobjectType = TypeVar('SubmobjectType', bound='Mobject')


if TYPE_CHECKING:
    from manimlib.typing import Angle, Annotated, Direction, Example, Length, Opacity, Range
    from typing import Callable, Iterator, Union, Tuple, Optional, Any, Sequence
    import numpy.typing as npt
    from manimlib.typing import ManimColor, Vect3, Vect4Array, Vect3Array, Self

    T = TypeVar('T')
    TimeBasedUpdater = Callable[["Mobject", float], "Mobject" | None]
    NonTimeUpdater = Callable[["Mobject"], "Mobject" | None]
    UpdateFunction = Union[TimeBasedUpdater, NonTimeUpdater]


def native_moved(func: Callable, about_point: Vect3 | None) -> Callable | None:
    """
    For a move apply_points_function makes about a point, `func(points - about_point) +
    about_point`, a native function making the same move of a float32 array of points, to
    the last bit, see manimlib.utils.native: those it returns None for, it leaves to func.
    None where func says of itself no such move, see Mobject.scale and VMobject.rotate.
    """
    kind = getattr(func, "native", None)
    if (
        kind is None
        or about_point is None
        or not isinstance(about_point, np.ndarray)
        or about_point.dtype != np.float64
        or about_point.shape != (3,)
    ):
        return None
    about = tuple(about_point.tolist())

    def usable(points):
        return points.dtype == np.float32 and points.ndim == 2

    if kind[0] == "scale" and native_ops.scale_points is not None:
        factor = float(kind[1])
        return lambda points: native_ops.scale_points(points, factor, about) if usable(points) else None
    if kind[0] == "rotate" and native_ops.rotate_points is not None:
        matrix = kind[1]
        return lambda points: native_ops.rotate_points(points, matrix, about) if usable(points) else None
    return None


class Mobject(object):
    """
    Mathematical Object
    """
    dim: int = 3
    # The Visual Editor's thumbnail of a bare Mobject, which draws nothing: a null layer.
    # Not inherited (see editor_thumbnails.own_thumbnail): subclasses are drawn from themselves
    editor_thumbnail: str = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="4" y="4" width="16" height="16" fill="none" stroke="#F87171" stroke-width="1.4" stroke-dasharray="3 2"/>'
        '<path d="M4 4L20 20M20 4L4 20" stroke="#F87171" stroke-width="1"/></svg>'
    )
    # What draws this kind of mobject, see drawing.Drawing
    drawing_class: type = Drawing
    shader_file: str = ""
    # No shader is handed vertex attributes. Each reads the records of the buffer they
    # are gathered in itself, see inserts/read_data.wgsl.
    verts_per_record: int = 0
    # The offsets a shader indexes its records by are generated from this,
    # so the two cannot disagree. See shader_source.data_layout_code, 
    data_dtype: np.dtype = np.dtype([
        ('point', np.float32, (3,)),
        ('rgba', np.float32, (4,)),
    ])
    # How its images are read between their pixels, see renderer.gpu.Gpu.sampler
    texture_filter: str = "linear"
    # One value each for the whole mobject, as opposed to one per point
    uniform_dtype: np.dtype = uniform_block_dtype(*COMMON_UNIFORMS)
    # Data holding a point, which transforms act on, and which a blend of two mobjects
    # sends along a path rather than straight from one to the other.
    pointlike_data_keys = ['point']
    # Values saying how the points are grouped rather than where they are.
    # See VMobject.set_subpath_range.
    structural_data_keys: list[str] = []
    # Uniforms holding a point, which transforms act on just as they do on the points
    pointlike_uniform_keys: list[str] = []

    def __init__(
        self,
        color: ManimColor = DEFAULT_MOBJECT_COLOR,
        opacity: Opacity = 1.0,
        shading: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        textures: dict[str, TextureSource] | None = None,
        texture_filter: str | None = None,
        # If true, the mobject will not get rotated according to camera position
        is_fixed_in_frame: bool = False,
        depth_test: bool = False,
        z_index: int = 0,
    ):
        self.color = color
        self.opacity = opacity
        self.shading = shading
        self.textures = textures or dict()
        if texture_filter is not None:
            self.set_texture_filter(texture_filter, recurse=False)
        self.depth_test = depth_test
        self.z_index = z_index

        # Internal state
        self.submobjects: list[Mobject] = []
        self.parents: list[Mobject] = []
        self.family: list[Mobject] | None = [self]
        self.saved_state = None
        self.target = None
        self.bounding_box: Vect3Array = np.zeros((3, 3))
        # Whether the box is the same at both ends of an animation, and so wants no blending,
        # see prepare_interpolation
        self.skip_box_interpolation: bool = False
        self._is_animating: bool = False
        self._needs_new_bounding_box: bool = True
        self.shader_code_replacements: dict[str, str] = dict()

        self.init_data()
        self.init_uniforms()
        self.init_updaters()
        self.init_event_listners()
        self.init_points()
        self.init_colors()

        if self.depth_test:
            self.apply_depth_test()
        if is_fixed_in_frame:
            self.fix_in_frame()

    def __str__(self):
        return self.__class__.__name__

    def __add__(self, other: Mobject) -> Mobject:
        assert isinstance(other, Mobject)
        return self.get_group_class()(self, other)

    def __mul__(self, other: int) -> Mobject:
        assert isinstance(other, int)
        return self.replicate(other)

    def init_data(self, length: UnsignedInt = 0):
        self.data: StructuredArray = StructuredArray(self.data_dtype, length)

    def init_uniforms(self):
        # Anything left unmentioned starts at zero, as with data
        self.uniforms: Uniforms = Uniforms(self.uniform_dtype)
        self.uniforms["shading"] = self.shading

    def init_colors(self):
        self.set_color(self.color, self.opacity)

    def init_points(self):
        # Typically implemented in subclass, unlpess purposefully left blank
        pass

    def set_uniforms(self, uniforms: Uniforms) -> Self:
        self.uniforms.match(uniforms)
        return self

    @property
    def animate(self) -> _AnimationBuilder | Self:
        """
        Methods called with Mobject.animate.method() can be passed
        into a Scene.play call, as if you were calling
        ApplyMethod(mobject.method)

        Borrowed from https://github.com/ManimCommunity/manim/
        """
        return _AnimationBuilder(self)

    @property
    def always(self) -> _UpdaterBuilder:
        """
        Methods called with mobject.always.method(*args, **kwargs)
        will result in the call mobject.method(*args, **kwargs)
        on every frame
        """
        return _UpdaterBuilder(self)

    @property
    def f_always(self) -> _FunctionalUpdaterBuilder:
        """
        Similar to Mobject.always, but with the intent that arguments
        are functions returning the corresponding type fit for the method
        Methods called with
        mobject.f_always.method(
            func1, func2, ...,
            kwarg1=kw_func1,
            kwarg2=kw_func2,
            ...
        )
        will result in the call
        mobject.method(
            func1(), func2(), ...,
            kwarg1=kw_func1(),
            kwarg2=kw_func2(),
            ...
        )
        on every frame
        """
        return _FunctionalUpdaterBuilder(self)

    # Only these methods should directly affect points
    def set_data(self, data: np.ndarray | StructuredArray) -> Self:
        array = data.array if isinstance(data, StructuredArray) else data
        assert array.dtype == self.data.dtype
        self.resize_points(len(array))
        self.data[:] = array
        return self

    def resize_points(
        self,
        new_length: UnsignedInt,
        resize_func: Callable[[np.ndarray, int], np.ndarray] = resize_array
    ) -> Self:
        self.data.resize(new_length, resize_func)
        self.refresh_bounding_box()
        return self

    def set_points(self, points: Vect3Array | list[Vect3]) -> Self:
        self.resize_points(len(points), resize_func=resize_preserving_order)
        self.data["point"] = points
        return self

    def append_points(self, new_points: Vect3Array) -> Self:
        n = self.get_num_points()
        self.resize_points(n + len(new_points))
        # Have most data default to the last value
        self.data[n:] = self.data[n - 1]
        # Then read in the new points
        with self.data.being_written() as data:
            data["point"][n:] = new_points
        self.refresh_bounding_box()
        return self

    def reverse_points(self) -> Self:
        for mob in self.get_family():
            mob.data[:] = mob.data[::-1]
        return self

    def apply_points_function(
        self,
        func: Callable[[np.ndarray], np.ndarray],
        about_point: Vect3 | None = None,
        about_edge: Vect3 = ORIGIN,
        works_on_bounding_box: bool = False
    ) -> Self:
        if about_point is None and about_edge is not None:
            about_point = self.get_bounding_box_point(about_edge)

        if about_point is None:
            moved = func
        else:
            def moved(points: Vect3Array) -> Vect3Array:
                return func(points - about_point) + about_point
        native = native_moved(func, about_point)

        for mob in self.get_family():
            # Asked for before the points move, since a stale one is worked out from
            # them, and moving it is only right for the box the points had
            box = mob.get_bounding_box() if works_on_bounding_box else None
            if mob.has_points():
                for key in mob.pointlike_data_keys:
                    points = mob.data[key]
                    new_points = native(points) if native is not None else None
                    mob.data[key] = moved(points) if new_points is None else new_points
            for key in mob.pointlike_uniform_keys:
                mob.uniforms.apply(key, moved)
            if box is not None:
                # Re-derive the corners, since a negative factor swaps which is which
                corners = moved(box[::2].copy())
                box[0], box[2] = corners.min(0), corners.max(0)
                box[1] = (box[0] + box[2]) / 2

        if not works_on_bounding_box:
            self.refresh_bounding_box(recurse_down=True)
        else:
            for parent in self.parents:
                parent.refresh_bounding_box()
        return self

    def match_points(self, mobject: Mobject) -> Self:
        self.resize_points(len(mobject.data), resize_func=resize_preserving_order)
        for key in self.pointlike_data_keys:
            self.data[key] = mobject.data[key]
        return self

    # Others related to points

    def get_points(self) -> Vect3Array:
        return self.data["point"]

    def clear_points(self) -> Self:
        self.resize_points(0)
        return self

    def get_num_points(self) -> int:
        return len(self.get_points())

    def get_all_points(self) -> Vect3Array:
        if self.submobjects:
            return np.vstack([sm.get_points() for sm in self.get_family()])
        else:
            return self.get_points()

    def has_points(self) -> bool:
        return len(self.get_points()) > 0

    def get_bounding_box(self) -> Vect3Array:
        if self._needs_new_bounding_box:
            self.bounding_box[:] = self.compute_bounding_box()
            self._needs_new_bounding_box = False
        return self.bounding_box

    def has_points_in_family(self) -> bool:
        if len(self.data) > 0:
            return True
        return any(sm.has_points_in_family() for sm in self.submobjects)

    def compute_bounding_box(self) -> Vect3Array:
        pts = self.get_points()
        if not self.submobjects:
            if len(pts) == 0:
                return np.zeros((3, self.dim))
            mins = pts.min(0)
            maxs = pts.max(0)
            mids = (mins + maxs) / 2
            return np.array([mins, mids, maxs])

        sub_bbs = [
            sm.get_bounding_box()
            for sm in self.submobjects
            if sm.has_points_in_family()
        ]
        if len(pts) == 0:
            if not sub_bbs:
                return np.zeros((3, self.dim))
            mins = np.min([bb[0] for bb in sub_bbs], axis=0)
            maxs = np.max([bb[2] for bb in sub_bbs], axis=0)
        else:
            mins = pts.min(0)
            maxs = pts.max(0)
            if sub_bbs:
                mins = np.minimum(mins, np.min([bb[0] for bb in sub_bbs], axis=0))
                maxs = np.maximum(maxs, np.max([bb[2] for bb in sub_bbs], axis=0))
        mids = (mins + maxs) / 2
        return np.array([mins, mids, maxs])

    def refresh_bounding_box(
        self,
        recurse_down: bool = False,
        recurse_up: bool = True
    ) -> Self:
        for mob in self.get_family(recurse_down):
            mob._needs_new_bounding_box = True
        if recurse_up:
            for parent in self.parents:
                parent.refresh_bounding_box()
        return self

    def are_points_touching(
        self,
        points: Vect3Array,
        buff: float = 0
    ) -> np.ndarray:
        bb = self.get_bounding_box()
        mins = (bb[0] - buff)
        maxs = (bb[2] + buff)
        return ((points >= mins) * (points <= maxs)).all(1)

    def is_point_touching(
        self,
        point: Vect3,
        buff: float = 0
    ) -> bool:
        return self.are_points_touching(np.array(point, ndmin=2), buff)[0]

    def is_touching(self, mobject: Mobject, buff: float = 1e-2) -> bool:
        bb1 = self.get_bounding_box()
        bb2 = mobject.get_bounding_box()
        return not any((
            (bb2[2] < bb1[0] - buff).any(),  # E.g. Right of mobject is left of self's left
            (bb2[0] > bb1[2] + buff).any(),  # E.g. Left of mobject is right of self's right
        ))

    # Family matters

    def __getitem__(self, value: int | slice) -> Mobject:
        if isinstance(value, slice):
            GroupClass = self.get_group_class()
            return GroupClass(*self.split().__getitem__(value))
        return self.split().__getitem__(value)

    def __iter__(self) -> Iterator[Self]:
        return iter(self.split())

    def __len__(self) -> int:
        return len(self.split())

    def split(self) -> list[Self]:
        return self.submobjects

    def note_changed_family(self, only_changed_order=False) -> Self:
        self.family = None
        if not only_changed_order:
            self.refresh_has_updater_status()
            self.refresh_bounding_box()
        for parent in self.parents:
            parent.note_changed_family()
        return self

    def get_family(self, recurse: bool = True) -> list[Mobject]:
        if not recurse:
            return [self]
        if self.family is None:
            # Reconstruct and save
            if not self.submobjects:
                self.family = [self]
            else:
                sub_families = (sm.get_family() for sm in self.submobjects)
                self.family = [self, *it.chain(*sub_families)]
        return self.family

    def family_members_with_points(self) -> list[Mobject]:
        return [m for m in self.get_family() if len(m.data) > 0]

    def get_ancestors(self, extended: bool = False) -> list[Mobject]:
        """
        Returns parents, grandparents, etc.
        Order of result should be from higher members of the hierarchy down.

        If extended is set to true, it includes the ancestors of all family members,
        e.g. any other parents of a submobject
        """
        ancestors = []
        to_process = list(self.get_family(recurse=extended))
        excluded = set(to_process)
        while to_process:
            for p in to_process.pop().parents:
                if p not in excluded:
                    ancestors.append(p)
                    to_process.append(p)
        # Ensure mobjects highest in the hierarchy show up first
        ancestors.reverse()
        # Remove list redundancies while preserving order
        return list(dict.fromkeys(ancestors))

    def add(self, *mobjects: Mobject) -> Self:
        if self in mobjects:
            raise Exception("Mobject cannot contain self")
        for mobject in mobjects:
            if mobject not in self.submobjects:
                self.submobjects.append(mobject)
            if self not in mobject.parents:
                mobject.parents.append(self)
        self.note_changed_family()
        return self

    def remove(
        self,
        *to_remove: Mobject,
        reassemble: bool = True,
        recurse: bool = True
    ) -> Self:
        for parent in self.get_family(recurse):
            for child in to_remove:
                if child in parent.submobjects:
                    parent.submobjects.remove(child)
                if parent in child.parents:
                    child.parents.remove(parent)
            if reassemble:
                parent.note_changed_family()
        return self

    def clear(self) -> Self:
        self.remove(*self.submobjects, recurse=False)
        return self

    def add_to_back(self, *mobjects: Mobject) -> Self:
        self.set_submobjects(list_update(mobjects, self.submobjects))
        return self

    def replace_submobject(self, index: int, new_submob: Mobject) -> Self:
        old_submob = self.submobjects[index]
        if self in old_submob.parents:
            old_submob.parents.remove(self)
        self.submobjects[index] = new_submob
        new_submob.parents.append(self)
        self.note_changed_family()
        return self

    def insert_submobject(self, index: int, new_submob: Mobject) -> Self:
        self.submobjects.insert(index, new_submob)
        self.note_changed_family()
        return self

    def set_submobjects(self, submobject_list: list[Mobject]) -> Self:
        if self.submobjects == submobject_list:
            return self
        self.clear()
        self.add(*submobject_list)
        return self

    def digest_mobject_attrs(self) -> Self:
        """
        Ensures all attributes which are mobjects are included
        in the submobjects list.
        """
        mobject_attrs = [x for x in list(self.__dict__.values()) if isinstance(x, Mobject)]
        self.set_submobjects(list_update(self.submobjects, mobject_attrs))
        return self

    # Submobject organization

    @editor_method(category="Layout")
    def arrange(
        self,
        direction: Direction = RIGHT,
        center: bool = True,
        **kwargs
    ) -> Self:
        for m1, m2 in zip(self.submobjects, self.submobjects[1:]):
            m2.next_to(m1, direction, **kwargs)
        if center:
            self.center()
        return self

    def arrange_in_grid(
        self,
        n_rows: UnsignedInt | None = None,
        n_cols: UnsignedInt | None = None,
        buff: float | None = None,
        h_buff: float | None = None,
        v_buff: float | None = None,
        buff_ratio: float | None = None,
        h_buff_ratio: float = 0.5,
        v_buff_ratio: float = 0.5,
        aligned_edge: Vect3 = ORIGIN,
        fill_rows_first: bool = True
    ) -> Self:
        submobs = self.submobjects
        n_submobs = len(submobs)
        if n_rows is None:
            n_rows = int(np.sqrt(n_submobs)) if n_cols is None else n_submobs // n_cols
        if n_cols is None:
            n_cols = n_submobs // n_rows

        if buff is not None:
            h_buff = buff
            v_buff = buff
        else:
            if buff_ratio is not None:
                v_buff_ratio = buff_ratio
                h_buff_ratio = buff_ratio
            if h_buff is None:
                h_buff = h_buff_ratio * self[0].get_width()
            if v_buff is None:
                v_buff = v_buff_ratio * self[0].get_height()

        x_unit = h_buff + max([sm.get_width() for sm in submobs])
        y_unit = v_buff + max([sm.get_height() for sm in submobs])

        for index, sm in enumerate(submobs):
            if fill_rows_first:
                x, y = index % n_cols, index // n_cols
            else:
                x, y = index // n_rows, index % n_rows
            sm.move_to(ORIGIN, aligned_edge)
            sm.shift(x * x_unit * RIGHT + y * y_unit * DOWN)
        self.center()
        return self

    def arrange_to_fit_dim(self, length: UnsignedFloat, dim: int, about_edge=ORIGIN) -> Self:
        ref_point = self.get_bounding_box_point(about_edge)
        n_submobs = len(self.submobjects)
        if n_submobs <= 1:
            return
        total_length = sum(sm.length_over_dim(dim) for sm in self.submobjects)
        buff = (length - total_length) / (n_submobs - 1)
        vect = np.zeros(self.dim)
        vect[dim] = 1
        x = 0
        for submob in self.submobjects:
            submob.set_coord(x, dim, -vect)
            x += submob.length_over_dim(dim) + buff
        self.move_to(ref_point, about_edge)
        return self

    def arrange_to_fit_width(self, width: UnsignedFloat, about_edge=ORIGIN) -> Self:
        return self.arrange_to_fit_dim(width, 0, about_edge)

    def arrange_to_fit_height(self, height: UnsignedFloat, about_edge=ORIGIN) -> Self:
        return self.arrange_to_fit_dim(height, 1, about_edge)

    def arrange_to_fit_depth(self, depth: UnsignedFloat, about_edge=ORIGIN) -> Self:
        return self.arrange_to_fit_dim(depth, 2, about_edge)

    def sort(
        self,
        point_to_num_func: Callable[[np.ndarray], float] = lambda p: p[0],
        submob_func: Callable[[Mobject]] | None = None
    ) -> Self:
        if submob_func is not None:
            self.submobjects.sort(key=submob_func)
        else:
            self.submobjects.sort(key=lambda m: point_to_num_func(m.get_center()))
        self.note_changed_family(only_changed_order=True)
        return self

    def shuffle(self, recurse: bool = False) -> Self:
        if recurse:
            for submob in self.submobjects:
                submob.shuffle(recurse=True)
        random.shuffle(self.submobjects)
        self.note_changed_family(only_changed_order=True)
        return self

    def reverse_submobjects(self) -> Self:
        self.submobjects.reverse()
        self.note_changed_family(only_changed_order=True)
        return self

    # Copying and serialization

    @staticmethod
    def stash_mobject_pointers(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            uncopied_attrs = ["parents", "target", "saved_state"]
            stash = dict()
            for attr in uncopied_attrs:
                if hasattr(self, attr):
                    value = getattr(self, attr)
                    stash[attr] = value
                    null_value = [] if isinstance(value, list) else None
                    setattr(self, attr, null_value)
            family = self.get_family()
            family_set = set(family)
            external_vfx: list[tuple[int, Mobject, str, Any]] = []
            for idx, sm in enumerate(family):
                for vfx_attr in ("_vfx_group", "_vfx_local"):
                    if hasattr(sm, vfx_attr):
                        val = getattr(sm, vfx_attr)
                        if val is not None and val not in family_set:
                            external_vfx.append((idx, sm, vfx_attr, val))
                            delattr(sm, vfx_attr)
            try:
                result = func(self, *args, **kwargs)
            finally:
                self.__dict__.update(stash)
                for _, sm, vfx_attr, val in external_vfx:
                    setattr(sm, vfx_attr, val)
            if isinstance(result, Mobject) and external_vfx:
                res_family = result.get_family()
                for idx, _, vfx_attr, val in external_vfx:
                    if idx < len(res_family):
                        setattr(res_family[idx], vfx_attr, val)
            return result
        return wrapper

    @stash_mobject_pointers
    def serialize(self) -> bytes:
        return pickle.dumps(self)

    def deserialize(self, data: bytes) -> Self:
        self.become(pickle.loads(data))
        return self

    @stash_mobject_pointers
    def deepcopy(self) -> Self:
        return copy.deepcopy(self)

    def copy(self, deep: bool = False) -> Self:
        if deep:
            return self.deepcopy()

        result = copy.copy(self)

        result.parents = []
        result.target = None
        result.saved_state = None

        # copy.copy is only a shallow copy, so the internal
        # data which are numpy arrays or other mobjects still
        # need to be further copied.
        result.data = self.data.copy()
        result.uniforms = self.uniforms.copy()
        result.textures = {name: src.copy() for name, src in self.textures.items()}

        # Instead of adding using result.add, which does some checks for updating
        # updater statues and bounding box, just directly modify the family-related
        # lists
        result.submobjects = [sm.copy() for sm in self.submobjects]
        for sm in result.submobjects:
            sm.parents = [result]
        result.family = [result, *it.chain(*(sm.get_family() for sm in result.submobjects))]

        # Similarly, instead of calling match_updaters, since we know the status
        # won't have changed, just directly match.
        result.updaters = list(self.updaters)

        family = self.get_family()
        id_to_result = {id(sm): res_sm for sm, res_sm in zip(family, result.family)}
        for attr, value in self.__dict__.items():
            if isinstance(value, Mobject) and value is not self:
                res_val = id_to_result.get(id(value))
                if res_val is not None:
                    setattr(result, attr, res_val)
            elif isinstance(value, np.ndarray):
                setattr(result, attr, value.copy())
        for sm, res_sm in zip(family, result.family):
            for vfx_attr in ("_vfx_group", "_vfx_local"):
                if hasattr(sm, vfx_attr):
                    val = getattr(sm, vfx_attr)
                    setattr(res_sm, vfx_attr, id_to_result.get(id(val), val))
        if hasattr(self, "_vfx_effects"):
            new_effects = []
            for eff in self._vfx_effects:
                eff_copy = eff.copy()
                src = getattr(eff, "_source_effect", eff)
                eff_copy._source_effect = src
                if not hasattr(src, "_attached_effects"):
                    src._attached_effects = []
                if eff_copy not in src._attached_effects:
                    src._attached_effects.append(eff_copy)
                eff_copy.attach(result)
                new_effects.append(eff_copy)
            result._vfx_effects = new_effects
        return result

    def generate_target(self, use_deepcopy: bool = False) -> Self:
        self.target = self.copy(deep=use_deepcopy)
        self.target.saved_state = self.saved_state
        return self.target

    def save_state(self, use_deepcopy: bool = False) -> Self:
        self.saved_state = self.copy(deep=use_deepcopy)
        self.saved_state.target = self.target
        return self

    def restore(self) -> Self:
        if not hasattr(self, "saved_state") or self.saved_state is None:
            raise Exception("Trying to restore without having saved")
        self.become(self.saved_state)
        return self

    def become(self, mobject: Mobject, match_updaters=False) -> Self:
        """
        Edit all data and submobjects to be idential
        to another mobject
        """
        self.align_family(mobject)
        family1 = self.get_family()
        family2 = mobject.get_family()
        for sm1, sm2 in zip(family1, family2):
            sm1.set_data(sm2.data)
            sm1.set_uniforms(sm2.uniforms)
            sm1.bounding_box[:] = sm2.bounding_box
            sm1.pointlike_uniform_keys = sm2.pointlike_uniform_keys
            sm1.shader_file = sm2.shader_file
            sm1.textures = {name: src.copy() for name, src in sm2.textures.items()}
            sm1.texture_filter = sm2.texture_filter
            sm1.depth_test = sm2.depth_test
            sm1._needs_new_bounding_box = sm2._needs_new_bounding_box
            if hasattr(sm2, "_vfx_effects"):
                new_effects = []
                for eff in sm2._vfx_effects:
                    eff_copy = eff.copy()
                    src = getattr(eff, "_source_effect", eff)
                    eff_copy._source_effect = src
                    if not hasattr(src, "_attached_effects"):
                        src._attached_effects = []
                    if eff_copy not in src._attached_effects:
                        src._attached_effects.append(eff_copy)
                    eff_copy.attach(sm1)
                    new_effects.append(eff_copy)
                sm1._vfx_effects = new_effects
            elif hasattr(sm1, "_vfx_effects"):
                sm1._vfx_effects.clear()
        # Make sure named family members carry over
        id_to_fam1 = {id(sm2): sm1 for sm1, sm2 in zip(family1, family2)}
        family1_set = set(family1)
        family2_set = set(family2)
        for sm1, sm2 in zip(family1, family2):
            for vfx_attr in ("_vfx_group", "_vfx_local"):
                existing = getattr(sm1, vfx_attr, None)
                if existing is not None and existing not in family1_set:
                    continue
                if hasattr(sm2, vfx_attr):
                    val = getattr(sm2, vfx_attr)
                    if val in family2_set:
                        setattr(sm1, vfx_attr, id_to_fam1.get(id(val), val))
                    elif existing is None:
                        setattr(sm1, vfx_attr, val)
                elif hasattr(sm1, vfx_attr):
                    delattr(sm1, vfx_attr)
        # Each attribute holding a member of mobject's family, which only a Mobject can be
        if native_ops.family_refs is not None and type(family1) is list and type(family2) is list:
            refs = native_ops.family_refs(mobject.__dict__, family1, family2)
        else:
            refs = [
                (attr, id_to_fam1[id(value)])
                for attr, value in mobject.__dict__.items()
                if id(value) in id_to_fam1
            ]
        for attr, target in refs:
            setattr(self, attr, target)
        if match_updaters:
            self.match_updaters(mobject)
        return self

    def looks_identical(self, mobject: Mobject) -> bool:
        fam1 = self.family_members_with_points()
        fam2 = mobject.family_members_with_points()
        if len(fam1) != len(fam2):
            return False
        for m1, m2 in zip(fam1, fam2):
            if m1.get_num_points() != m2.get_num_points():
                return False
            if not m1.data.dtype == m2.data.dtype:
                return False
            if not np.isclose(m1.data.floats, m2.data.floats).all():
                return False
            if not m1.uniforms.array.dtype == m2.uniforms.array.dtype:
                return False
            if not np.isclose(m1.uniforms.floats, m2.uniforms.floats).all():
                return False
        return True

    def has_same_shape_as(self, mobject: Mobject) -> bool:
        pts1 = self.get_all_points()
        pts2 = mobject.get_all_points()
        if len(pts1) != len(pts2):
            return False
        if len(pts1) == 0:
            return True
        size1 = float(np.linalg.norm(self.get_shape()))
        size2 = float(np.linalg.norm(mobject.get_shape()))
        if size1 < 1e-8 or size2 < 1e-8:
            return size1 < 1e-8 and size2 < 1e-8
        points1 = (pts1 - self.get_center()) / size1
        points2 = (pts2 - mobject.get_center()) / size2
        return bool(np.isclose(points1, points2, atol=1e-2).all())

    # Creating new Mobjects from this one

    def replicate(self, n: int) -> Self:
        group_class = self.get_group_class()
        return group_class(*(self.copy() for _ in range(n)))

    def get_grid(
        self,
        n_rows: UnsignedInt,
        n_cols: UnsignedInt,
        height: UnsignedFloat | None = None,
        width: UnsignedFloat | None = None,
        group_by_rows: bool = False,
        group_by_cols: bool = False,
        **kwargs
    ) -> Self:
        """
        Returns a new mobject containing multiple copies of this one
        arranged in a grid
        """
        total = n_rows * n_cols
        grid = self.replicate(total)
        if group_by_cols:
            kwargs["fill_rows_first"] = False
        grid.arrange_in_grid(n_rows, n_cols, **kwargs)
        if height is not None:
            grid.set_height(height)
        if width is not None:
            grid.set_height(width)

        group_class = self.get_group_class()
        if group_by_rows:
            return group_class(*(grid[n:n + n_cols] for n in range(0, total, n_cols)))
        elif group_by_cols:
            return group_class(*(grid[n:n + n_rows] for n in range(0, total, n_rows)))
        else:
            return grid

    # Updating

    def init_updaters(self):
        self.updaters: list[Updater] = list()
        self._has_updaters_in_family: Optional[bool] = False
        self._has_time_based_updaters_in_family: Optional[bool] = False
        self._has_async_updaters_in_family: Optional[bool] = False
        self.updating_suspended: bool = False

    def update(self, dt: float = 0, recurse: bool = True, frame_rate: float | None = None) -> Self:
        """Synchronously run the updater tree."""
        if not self.has_updaters() or self.updating_suspended:
            return self
        if recurse:
            for submob in self.submobjects:
                submob.update(dt, recurse, frame_rate)
        for updater in self.updaters:
            updater(self, dt, frame_rate)
        return self

    async def update_async(self, dt: float = 0, recurse: bool = True, frame_rate: float | None = None) -> Self:
        """Run synchronous and asynchronous updaters without blocking WASM."""
        if not self.has_updaters() or self.updating_suspended:
            return self
        if not self.has_async_updaters():
            return self.update(dt, recurse, frame_rate)
        if recurse:
            for submob in self.submobjects:
                await submob.update_async(dt, recurse, frame_rate)
        for updater in self.updaters:
            await updater.call_async(self, dt, frame_rate)
        return self

    def get_updaters(self) -> list[UpdateFunction]:
        return [updater.func for updater in self.updaters]

    def add_updater(self, update_func: UpdateFunction, call: bool = True) -> Self:
        self.updaters.append(Updater(update_func))
        self.refresh_has_updater_status()
        if call and not (sys.platform == "emscripten" and inspect.iscoroutinefunction(update_func)):
            self.update(dt=0)
        return self

    def insert_updater(self, update_func: UpdateFunction, index=0):
        self.updaters.insert(index, Updater(update_func))
        self.refresh_has_updater_status()
        return self

    def remove_updater(self, update_func: UpdateFunction) -> Self:
        self.updaters = [
            updater for updater in self.updaters
            if updater.func is not update_func
        ]
        self.refresh_has_updater_status()
        return self

    def clear_updaters(self, recurse: bool = True) -> Self:
        for mob in self.get_family(recurse):
            mob.updaters = []
            mob._has_updaters_in_family = None
            mob._has_time_based_updaters_in_family = None
            mob._has_async_updaters_in_family = None
        # Note this also propagates up to any ancestors, which may
        # still have other descendants with updaters
        self.refresh_has_updater_status()
        return self

    def match_updaters(self, mobject: Mobject) -> Self:
        self.updaters = list(mobject.updaters)
        self.refresh_has_updater_status()
        return self

    def suspend_updating(self, recurse: bool = True) -> Self:
        self.updating_suspended = True
        if recurse:
            for submob in self.submobjects:
                submob.suspend_updating(recurse)
        return self

    def resume_updating(self, recurse: bool = True, call_updater: bool = True) -> Self:
        self.updating_suspended = False
        if recurse:
            for submob in self.submobjects:
                submob.resume_updating(recurse)
        for parent in self.parents:
            parent.resume_updating(recurse=False, call_updater=False)
        if call_updater:
            self.update(dt=0, recurse=recurse)
        return self

    def has_updaters(self) -> bool:
        if self._has_updaters_in_family is None:
            # Recompute and save
            self._has_updaters_in_family = bool(self.updaters) or any(
                sm.has_updaters() for sm in self.submobjects
            )
        return self._has_updaters_in_family

    def has_time_based_updaters(self) -> bool:
        if self._has_time_based_updaters_in_family is None:
            # Recompute and save
            self._has_time_based_updaters_in_family = any(
                updater.takes_dt
                for mob in self.get_family()
                for updater in mob.updaters
            )
        return self._has_time_based_updaters_in_family

    def has_async_updaters(self) -> bool:
        if not self.has_updaters():
            return False
        if self._has_async_updaters_in_family is None:
            self._has_async_updaters_in_family = any(
                updater.is_async for updater in self.updaters
            ) or any(
                sm.has_async_updaters() for sm in self.submobjects
            )
        return self._has_async_updaters_in_family

    def refresh_has_updater_status(self) -> Self:
        self._has_updaters_in_family = None
        self._has_time_based_updaters_in_family = None
        self._has_async_updaters_in_family = None
        for parent in self.parents:
            parent.refresh_has_updater_status()
        return self

    # Check if mark as static or not for camera

    def is_changing(self) -> bool:
        return self._is_animating or self.has_updaters()

    def set_animating_status(self, is_animating: bool, recurse: bool = True) -> Self:
        for mob in (*self.get_family(recurse), *self.get_ancestors()):
            mob._is_animating = is_animating
        return self

    # Transforming operations

    @editor_method(category="Transform")
    def shift(self, vector: Annotated[Vect3, Example("RIGHT")]) -> Self:
        vector = np.asarray(vector)
        if not vector.any():
            return self
        # The same float64 sums as below, made in place natively, see manimlib.utils.native
        native = None
        if vector.dtype == np.float64 and vector.shape == (3,):
            native = tuple(vector.tolist())
        shift_points = native_ops.shift_points if native is not None else None
        shift_box = native_ops.shift_box if native is not None else None
        for m in self.get_family():
            if len(m.data) > 0:
                for key in m.pointlike_data_keys:
                    points = m.data[key]
                    if (
                        shift_points is not None
                        and points.dtype == np.float32
                        and points.ndim == 2
                        and points.flags.writeable
                        and shift_points(points, native)
                    ):
                        m.data.note_change()
                    else:
                        m.data[key] += vector
            for key in m.pointlike_uniform_keys:
                m.uniforms.apply(key, lambda pts: pts + vector)
            if not m._needs_new_bounding_box:
                box = m.bounding_box
                if not (
                    shift_box is not None
                    and box.dtype == np.float64
                    and box.ndim == 2
                    and box.flags.writeable
                    and shift_box(box, native)
                ):
                    m.bounding_box += vector
        for parent in self.parents:
            parent.refresh_bounding_box()
        return self

    @editor_method(category="Transform")
    def scale(
        self,
        scale_factor: Annotated[float, Range(0.1, 4.0, 0.05), Example("1.5")] | npt.ArrayLike,
        min_scale_factor: float = 1e-8,
        about_point: Vect3 | None = None,
        about_edge: Vect3 = ORIGIN
    ) -> Self:
        """
        Default behavior is to scale about the center of the mobject.
        The argument about_edge can be a vector, indicating which side of
        the mobject to scale about, e.g., mob.scale(about_edge = RIGHT)
        scales about mob.get_right().

        Otherwise, if about_point is given a value, scaling is done with
        respect to that point.
        """
        if isinstance(scale_factor, numbers.Number):
            scale_factor = max(scale_factor, min_scale_factor)
        else:
            scale_factor = np.array(scale_factor).clip(min=min_scale_factor)

        def scaled(points):
            return scale_factor * points
        if isinstance(scale_factor, (int, float)) and not isinstance(scale_factor, bool):
            # What apply_points_function can hand the whole move to instead, see native_moved
            scaled.native = ("scale", scale_factor)
        self.apply_points_function(
            scaled,
            about_point=about_point,
            about_edge=about_edge,
            works_on_bounding_box=True,
        )
        for mob in self.get_family():
            mob._handle_scale_side_effects(scale_factor)
        return self

    def _handle_scale_side_effects(self, scale_factor):
        # In case subclasses, such as DecimalNumber, need to make
        # any other changes when the size gets altered
        pass

    @editor_method(category="Transform")
    def stretch(self, factor: Annotated[float, Range(0.1, 4.0, 0.05), Example("1.5")], dim: Annotated[int, Range(0, 2, 1), Example("0")], **kwargs) -> Self:
        def func(points):
            points[:, dim] *= factor
            return points
        self.apply_points_function(func, works_on_bounding_box=True, **kwargs)
        return self

    def rotate_about_origin(self, angle: float, axis: Vect3 = OUT) -> Self:
        return self.rotate(angle, axis, about_point=ORIGIN)

    @editor_method(category="Transform")
    def rotate(
        self,
        angle: Annotated[Angle, Example("PI / 2")],
        axis: Vect3 = OUT,
        about_point: Vect3 | None = None,
        **kwargs
    ) -> Self:
        rot_matrix_T = rotation_matrix_transpose(angle, axis)
        self.apply_points_function(
            lambda points: np.dot(points, rot_matrix_T),
            about_point,
            **kwargs
        )
        return self

    @editor_method(category="Transform")
    def flip(self, axis: Vect3 = UP, **kwargs) -> Self:
        return self.rotate(TAU / 2, axis, **kwargs)

    def apply_function(self, function: Callable[[np.ndarray], np.ndarray], **kwargs) -> Self:
        # Default to applying matrix about the origin, not mobjects center
        if len(kwargs) == 0:
            kwargs["about_point"] = ORIGIN
        self.apply_points_function(
            lambda points: np.array([function(p) for p in points]),
            **kwargs
        )
        return self

    def apply_function_to_position(self, function: Callable[[np.ndarray], np.ndarray]) -> Self:
        self.move_to(function(self.get_center()))
        return self

    def apply_function_to_submobject_positions(
        self,
        function: Callable[[np.ndarray], np.ndarray]
    ) -> Self:
        for submob in self.submobjects:
            submob.apply_function_to_position(function)
        return self

    def apply_matrix(self, matrix: npt.ArrayLike, **kwargs) -> Self:
        # Default to applying matrix about the origin, not mobjects center
        if ("about_point" not in kwargs) and ("about_edge" not in kwargs):
            kwargs["about_point"] = ORIGIN
        full_matrix = np.identity(self.dim)
        matrix = np.array(matrix)
        full_matrix[:matrix.shape[0], :matrix.shape[1]] = matrix
        self.apply_points_function(
            lambda points: np.dot(points, full_matrix.T),
            **kwargs
        )
        return self

    def apply_complex_function(self, function: Callable[[complex], complex], **kwargs) -> Self:
        def R3_func(point):
            x, y, z = point
            xy_complex = function(complex(x, y))
            return [
                xy_complex.real,
                xy_complex.imag,
                z
            ]
        return self.apply_function(R3_func, **kwargs)

    def wag(
        self,
        direction: Vect3 = RIGHT,
        axis: Vect3 = DOWN,
        wag_factor: float = 1.0
    ) -> Self:
        for mob in self.family_members_with_points():
            alphas = np.dot(mob.get_points(), np.transpose(axis))
            alphas -= min(alphas)
            alphas /= max(alphas)
            alphas = alphas**wag_factor
            mob.set_points(mob.get_points() + np.dot(
                alphas.reshape((len(alphas), 1)),
                np.array(direction).reshape((1, mob.dim))
            ))
        return self

    # Positioning methods

    @editor_method(category="Position")
    def center(self) -> Self:
        self.shift(-self.get_center())
        return self

    def align_on_border(
        self,
        direction: Vect3,
        buff: float = DEFAULT_MOBJECT_TO_EDGE_BUFF
    ) -> Self:
        """
        Direction just needs to be a vector pointing towards side or
        corner in the 2d plane.
        """
        target_point = np.sign(direction) * (FRAME_X_RADIUS, FRAME_Y_RADIUS, 0)
        point_to_align = self.get_bounding_box_point(direction)
        shift_val = target_point - point_to_align - buff * np.array(direction)
        shift_val = shift_val * abs(np.sign(direction))
        self.shift(shift_val)
        return self

    @editor_method(category="Position")
    def to_corner(
        self,
        corner: Direction = LEFT + DOWN,
        buff: float = DEFAULT_MOBJECT_TO_EDGE_BUFF
    ) -> Self:
        return self.align_on_border(corner, buff)

    @editor_method(category="Position")
    def to_edge(
        self,
        edge: Direction = LEFT,
        buff: float = DEFAULT_MOBJECT_TO_EDGE_BUFF
    ) -> Self:
        return self.align_on_border(edge, buff)

    @editor_method(category="Position")
    def next_to(
        self,
        mobject_or_point: Mobject | Vect3,
        direction: Direction = RIGHT,
        buff: float = DEFAULT_MOBJECT_TO_MOBJECT_BUFF,
        aligned_edge: Vect3 = ORIGIN,
        submobject_to_align: Mobject | None = None,
        index_of_submobject_to_align: int | slice | None = None,
        coor_mask: Vect3 = np.array([1, 1, 1]),
    ) -> Self:
        if isinstance(mobject_or_point, Mobject):
            mob = mobject_or_point
            if index_of_submobject_to_align is not None:
                target_aligner = mob[index_of_submobject_to_align]
            else:
                target_aligner = mob
            target_point = target_aligner.get_bounding_box_point(
                aligned_edge + direction
            )
        else:
            target_point = mobject_or_point
        if submobject_to_align is not None:
            aligner = submobject_to_align
        elif index_of_submobject_to_align is not None:
            aligner = self[index_of_submobject_to_align]
        else:
            aligner = self
        point_to_align = aligner.get_bounding_box_point(aligned_edge - direction)
        self.shift((target_point - point_to_align + buff * direction) * coor_mask)
        return self

    def shift_onto_screen(self, **kwargs) -> Self:
        space_lengths = [FRAME_X_RADIUS, FRAME_Y_RADIUS]
        for vect in UP, DOWN, LEFT, RIGHT:
            dim = np.argmax(np.abs(vect))
            buff = kwargs.get("buff", DEFAULT_MOBJECT_TO_EDGE_BUFF)
            max_val = space_lengths[dim] - buff
            edge_center = self.get_edge_center(vect)
            if np.dot(edge_center, vect) > max_val:
                self.to_edge(vect, **kwargs)
        return self

    def is_off_screen(self) -> bool:
        if self.get_left()[0] > FRAME_X_RADIUS:
            return True
        if self.get_right()[0] < -FRAME_X_RADIUS:
            return True
        if self.get_bottom()[1] > FRAME_Y_RADIUS:
            return True
        if self.get_top()[1] < -FRAME_Y_RADIUS:
            return True
        return False

    def stretch_about_point(self, factor: float, dim: int, point: Vect3) -> Self:
        return self.stretch(factor, dim, about_point=point)

    def stretch_in_place(self, factor: float, dim: int) -> Self:
        # Now redundant with stretch
        return self.stretch(factor, dim)

    def rescale_to_fit(self, length: UnsignedFloat, dim: int, stretch: bool = False, **kwargs) -> Self:
        old_length = self.length_over_dim(dim)
        if old_length == 0:
            return self
        if stretch:
            self.stretch(length / old_length, dim, **kwargs)
        else:
            self.scale(length / old_length, **kwargs)
        return self

    def stretch_to_fit_width(self, width: UnsignedFloat, **kwargs) -> Self:
        return self.rescale_to_fit(width, 0, stretch=True, **kwargs)

    def stretch_to_fit_height(self, height: UnsignedFloat, **kwargs) -> Self:
        return self.rescale_to_fit(height, 1, stretch=True, **kwargs)

    def stretch_to_fit_depth(self, depth: UnsignedFloat, **kwargs) -> Self:
        return self.rescale_to_fit(depth, 2, stretch=True, **kwargs)

    @editor_method(category="Size")
    def set_width(self, width: Annotated[Length, Example("2.0")], stretch: bool = False, **kwargs) -> Self:
        return self.rescale_to_fit(width, 0, stretch=stretch, **kwargs)

    @editor_method(category="Size")
    def set_height(self, height: Annotated[Length, Example("2.0")], stretch: bool = False, **kwargs) -> Self:
        return self.rescale_to_fit(height, 1, stretch=stretch, **kwargs)

    def set_depth(self, depth: UnsignedFloat, stretch: bool = False, **kwargs) -> Self:
        return self.rescale_to_fit(depth, 2, stretch=stretch, **kwargs)

    def set_max_width(self, max_width: UnsignedFloat, **kwargs) -> Self:
        if self.get_width() > max_width:
            self.set_width(max_width, **kwargs)
        return self

    def set_max_height(self, max_height: UnsignedFloat, **kwargs) -> Self:
        if self.get_height() > max_height:
            self.set_height(max_height, **kwargs)
        return self

    def set_max_depth(self, max_depth: UnsignedFloat, **kwargs) -> Self:
        if self.get_depth() > max_depth:
            self.set_depth(max_depth, **kwargs)
        return self

    def set_min_width(self, min_width: UnsignedFloat, **kwargs) -> Self:
        if self.get_width() < min_width:
            self.set_width(min_width, **kwargs)
        return self

    def set_min_height(self, min_height: UnsignedFloat, **kwargs) -> Self:
        if self.get_height() < min_height:
            self.set_height(min_height, **kwargs)
        return self

    def set_min_depth(self, min_depth: UnsignedFloat, **kwargs) -> Self:
        if self.get_depth() < min_depth:
            self.set_depth(min_depth, **kwargs)
        return self

    def set_shape(
        self,
        width: Optional[float] = None,
        height: Optional[float] = None,
        depth: Optional[float] = None,
        **kwargs
    ) -> Self:
        if width is not None:
            self.set_width(width, stretch=True, **kwargs)
        if height is not None:
            self.set_height(height, stretch=True, **kwargs)
        if depth is not None:
            self.set_depth(depth, stretch=True, **kwargs)
        return self

    def set_coord(self, value: float, dim: int, direction: Vect3 = ORIGIN) -> Self:
        curr = self.get_coord(dim, direction)
        shift_vect = np.zeros(self.dim)
        shift_vect[dim] = value - curr
        self.shift(shift_vect)
        return self

    @editor_method(category="Position")
    def set_x(self, x: Annotated[float, Range(-8, 8, 0.05), Example("0.0")], direction: Vect3 = ORIGIN) -> Self:
        return self.set_coord(x, 0, direction)

    @editor_method(category="Position")
    def set_y(self, y: Annotated[float, Range(-4.5, 4.5, 0.05), Example("0.0")], direction: Vect3 = ORIGIN) -> Self:
        return self.set_coord(y, 1, direction)

    def set_z(self, z: float, direction: Vect3 = ORIGIN) -> Self:
        return self.set_coord(z, 2, direction)

    @editor_method(category="Style", animatable=False)
    def set_z_index(self, z_index: Annotated[int, Range(-10, 10, 1), Example("1")], recurse: bool = True) -> Self:
        for mob in self.get_family(recurse):
            mob.z_index = z_index
        return self

    def space_out_submobjects(self, factor: float = 1.5, **kwargs) -> Self:
        self.scale(factor, **kwargs)
        for submob in self.submobjects:
            submob.scale(1. / factor)
        return self

    @editor_method(category="Position")
    def move_to(
        self,
        point_or_mobject: Annotated[Vect3, Example("ORIGIN")] | Mobject,
        aligned_edge: Vect3 = ORIGIN,
        coor_mask: Vect3 = np.array([1, 1, 1])
    ) -> Self:
        if isinstance(point_or_mobject, Mobject):
            target = point_or_mobject.get_bounding_box_point(aligned_edge)
        else:
            target = point_or_mobject
        point_to_align = self.get_bounding_box_point(aligned_edge)
        self.shift((target - point_to_align) * coor_mask)
        return self

    def replace(self, mobject: Mobject, dim_to_match: int = 0, stretch: bool = False) -> Self:
        if not mobject.get_num_points() and not mobject.submobjects:
            self.scale(0)
            return self
        if stretch:
            for i in range(self.dim):
                self.rescale_to_fit(mobject.length_over_dim(i), i, stretch=True)
        else:
            self.rescale_to_fit(
                mobject.length_over_dim(dim_to_match),
                dim_to_match,
                stretch=False
            )
        self.shift(mobject.get_center() - self.get_center())
        return self

    def surround(
        self,
        mobject: Mobject,
        dim_to_match: int = 0,
        stretch: bool = False,
        buff: float = MED_SMALL_BUFF
    ) -> Self:
        self.replace(mobject, dim_to_match, stretch)
        length = mobject.length_over_dim(dim_to_match)
        self.scale((length + buff) / length)
        return self

    def put_start_on(self, point: Vect3) -> Self:
        self.shift(point - self.get_start())
        return self

    def put_end_on(self, point: Vect3) -> Self:
        self.shift(point - self.get_end())
        return self

    def put_start_and_end_on(self, start: Vect3, end: Vect3) -> Self:
        curr_start, curr_end = self.get_start_and_end()
        curr_vect = curr_end - curr_start
        if np.all(curr_vect == 0):
            raise Exception("Cannot position endpoints of closed loop")
        target_vect = end - start
        self.scale(
            get_norm(target_vect) / get_norm(curr_vect),
            about_point=curr_start,
        )
        self.rotate(
            angle_of_vector(target_vect) - angle_of_vector(curr_vect),
        )
        self.rotate(
            np.arctan2(curr_vect[2], get_norm(curr_vect[:2])) - np.arctan2(target_vect[2], get_norm(target_vect[:2])),
            axis=np.array([-target_vect[1], target_vect[0], 0]),
        )
        self.shift(start - self.get_start())
        return self

    # Color functions

    def set_rgba_array(
        self,
        rgba_array: npt.ArrayLike,
        name: str = "rgba",
        recurse: bool = False
    ) -> Self:
        for mob in self.get_family(recurse):
            with mob.data.being_written() as data:
                data[name] = rgba_array
        return self

    def set_color_by_rgba_func(
        self,
        func: Callable[[Vect3Array], Vect4Array],
        recurse: bool = True
    ) -> Self:
        """
        Func should accept an (N, 3) array and return an (N, 4) array of RGB values in [0,1]
        """
        for mob in self.get_family(recurse):
            mob.set_rgba_array(func(mob.get_points()))
        return self

    def set_color_by_rgb_func(
        self,
        func: Callable[[Vect3Array], Vect3Array],
        opacity: float = 1,
        recurse: bool = True
    ) -> Self:
        """
        Func should accept an (N, 3) array and return an (N, 3) array of RGB values in [0,1]
        """
        for mob in self.get_family(recurse):
            points = mob.get_points()
            opacity = np.ones((points.shape[0], 1)) * opacity
            mob.set_rgba_array(np.hstack((func(points), opacity)))
        return self

    def set_rgba_array_by_color(
        self,
        color: ManimColor | Iterable[ManimColor] | None = None,
        opacity: float | Iterable[float] | None = None,
        name: str = "rgba",
        recurse: bool = True
    ) -> Self:
        for mob in self.get_family(recurse):
            with mob.data.being_written() as data:
                if color is not None:
                    rgbs = np.array(list(map(color_to_rgb, listify(color))))
                    if 1 < len(rgbs):
                        rgbs = resize_with_interpolation(rgbs, len(data))
                    data[name][:, :3] = rgbs
                if opacity is not None:
                    if not isinstance(opacity, (float, int, np.floating)):
                        opacity = resize_with_interpolation(np.array(opacity), len(data))
                    data[name][:, 3] = opacity
        return self

    @editor_method(category="Style")
    def set_color(
        self,
        color: Annotated[ManimColor, Example("YELLOW")] | Iterable[ManimColor],
        opacity: Opacity | Iterable[float] | None = None,
        recurse: bool = True
    ) -> Self:
        self.set_rgba_array_by_color(color, opacity, recurse=False)
        # Recurse to submobjects differently from how set_rgba_array_by_color
        # in case they implement set_color differently
        if recurse:
            for submob in self.submobjects:
                submob.set_color(color, recurse=True)
        return self

    @editor_method(category="Style")
    def set_opacity(
        self,
        opacity: Annotated[Opacity, Example("0.5")] | Iterable[float] | None,
        recurse: bool = True
    ) -> Self:
        self.set_rgba_array_by_color(color=None, opacity=opacity, recurse=False)
        if recurse:
            for submob in self.submobjects:
                submob.set_opacity(opacity, recurse=True)
        return self

    def set_texture_filter(self, texture_filter: str, recurse: bool = True) -> Self:
        """
        How the images this is drawn with are read between their pixels. The default is
        "linear", but "nearest" can be used to take the nearest pixel, e.g. for scaled
        up pixel art.
        """
        check_texture_filter(texture_filter)
        for mob in self.get_family(recurse):
            mob.texture_filter = texture_filter
        return self

    def get_color(self) -> str:
        return rgb_to_hex(self.data["rgba"][0, :3])

    def get_opacity(self) -> float:
        return float(self.data["rgba"][0, 3])

    def get_opacities(self) -> float:
        return self.data["rgba"][:, 3]

    @editor_method(category="Style")
    def set_color_by_gradient(self, *colors: Annotated[ManimColor, Example("BLUE, YELLOW")]) -> Self:
        if self.has_points():
            self.set_color(colors)
        else:
            self.set_submobject_colors_by_gradient(*colors)
        return self

    def set_submobject_colors_by_gradient(self, *colors: ManimColor, interp_by_hsl=False) -> Self:
        if len(colors) == 0:
            raise Exception("Need at least one color")
        elif len(colors) == 1:
            return self.set_color(*colors)

        # mobs = self.family_members_with_points()
        mobs = self.submobjects
        new_colors = color_gradient(colors, len(mobs), interp_by_hsl=interp_by_hsl)

        for mob, color in zip(mobs, new_colors):
            mob.set_color(color)
        return self

    @editor_method(category="Style")
    def fade(self, darkness: Opacity = 0.5, recurse: bool = True) -> Self:
        self.set_opacity(1.0 - darkness, recurse=recurse)

    def get_shading(self) -> np.ndarray:
        return self.uniforms["shading"]

    def set_shading(
        self,
        reflectiveness: float | None = None,
        gloss: float | None = None,
        shadow: float | None = None,
        recurse: bool = True
    ) -> Self:
        """
        Larger reflectiveness makes things brighter when facing the light
        Larger shadow makes faces opposite the light darker
        Makes parts bright where light gets reflected toward the camera
        """
        for mob in self.get_family(recurse):
            shading = mob.uniforms["shading"]
            for i, value in enumerate([reflectiveness, gloss, shadow]):
                if value is not None:
                    shading[i] = value
            mob.set_uniform(shading=shading, recurse=False)
        return self

    def get_reflectiveness(self) -> float:
        return self.get_shading()[0]

    def get_gloss(self) -> float:
        return self.get_shading()[1]

    def get_shadow(self) -> float:
        return self.get_shading()[2]

    def set_reflectiveness(self, reflectiveness: float, recurse: bool = True) -> Self:
        self.set_shading(reflectiveness=reflectiveness, recurse=recurse)
        return self

    def set_gloss(self, gloss: float, recurse: bool = True) -> Self:
        self.set_shading(gloss=gloss, recurse=recurse)
        return self

    def set_shadow(self, shadow: float, recurse: bool = True) -> Self:
        self.set_shading(shadow=shadow, recurse=recurse)
        return self

    # Background rectangle

    def add_background_rectangle(
        self,
        color: ManimColor | None = None,
        opacity: float = 1.0,
        **kwargs
    ) -> Self:
        from manimlib.mobject.shape_matchers import BackgroundRectangle
        self.background_rectangle = BackgroundRectangle(
            self, color=color,
            fill_opacity=opacity,
            **kwargs
        )
        self.add_to_back(self.background_rectangle)
        return self

    def add_background_rectangle_to_submobjects(self, **kwargs) -> Self:
        for submobject in self.submobjects:
            submobject.add_background_rectangle(**kwargs)
        return self

    def add_background_rectangle_to_family_members_with_points(self, **kwargs) -> Self:
        for mob in self.family_members_with_points():
            mob.add_background_rectangle(**kwargs)
        return self

    # Getters

    def get_bounding_box_point(self, direction: Vect3) -> Vect3:
        bb = self.get_bounding_box()
        dx, dy, dz = direction[0], direction[1], direction[2]
        ix = 2 if dx > 0 else (0 if dx < 0 else 1)
        iy = 2 if dy > 0 else (0 if dy < 0 else 1)
        iz = 2 if dz > 0 else (0 if dz < 0 else 1)
        return np.array([bb[ix, 0], bb[iy, 1], bb[iz, 2]])

    def get_edge_center(self, direction: Vect3) -> Vect3:
        return self.get_bounding_box_point(direction)

    def get_corner(self, direction: Vect3) -> Vect3:
        return self.get_bounding_box_point(direction)

    def get_all_corners(self):
        bb = self.get_bounding_box()
        return np.array([
            [bb[indices[-i + 1]][i] for i in range(3)]
            for indices in it.product([0, 2], repeat=3)
        ])

    def get_center(self) -> Vect3:
        return self.get_bounding_box()[1].copy()

    def get_center_of_mass(self) -> Vect3:
        return self.get_all_points().mean(0)

    def get_boundary_point(self, direction: Vect3) -> Vect3:
        all_points = self.get_all_points()
        boundary_directions = all_points - self.get_center()
        norms = np.linalg.norm(boundary_directions, axis=1)
        boundary_directions /= np.repeat(norms, 3).reshape((len(norms), 3))
        index = np.argmax(np.dot(boundary_directions, np.array(direction).T))
        return all_points[index]

    def get_continuous_bounding_box_point(self, direction: Vect3) -> Vect3:
        dl, center, ur = self.get_bounding_box()
        corner_vect = (ur - center)
        return center + direction / np.max(np.abs(np.true_divide(
            direction, corner_vect,
            out=np.zeros(len(direction)),
            where=((corner_vect) != 0)
        )))

    def get_top(self) -> Vect3:
        return self.get_edge_center(UP)

    def get_bottom(self) -> Vect3:
        return self.get_edge_center(DOWN)

    def get_right(self) -> Vect3:
        return self.get_edge_center(RIGHT)

    def get_left(self) -> Vect3:
        return self.get_edge_center(LEFT)

    def get_zenith(self) -> Vect3:
        return self.get_edge_center(OUT)

    def get_nadir(self) -> Vect3:
        return self.get_edge_center(IN)

    def length_over_dim(self, dim: int) -> float:
        bb = self.get_bounding_box()
        return abs((bb[2] - bb[0])[dim])

    def get_width(self) -> float:
        return self.length_over_dim(0)

    def get_height(self) -> float:
        return self.length_over_dim(1)

    def get_depth(self) -> float:
        return self.length_over_dim(2)

    def get_shape(self) -> Tuple[float]:
        return tuple(self.length_over_dim(dim) for dim in range(3))

    def get_coord(self, dim: int, direction: Vect3 = ORIGIN) -> float:
        """
        Meant to generalize get_x, get_y, get_z
        """
        return self.get_bounding_box_point(direction)[dim]

    def get_x(self, direction=ORIGIN) -> float:
        return self.get_coord(0, direction)

    def get_y(self, direction=ORIGIN) -> float:
        return self.get_coord(1, direction)

    def get_z(self, direction=ORIGIN) -> float:
        return self.get_coord(2, direction)

    def get_start(self) -> Vect3:
        self.throw_error_if_no_points()
        return self.get_points()[0].copy()

    def get_end(self) -> Vect3:
        self.throw_error_if_no_points()
        return self.get_points()[-1].copy()

    def get_start_and_end(self) -> tuple[Vect3, Vect3]:
        self.throw_error_if_no_points()
        points = self.get_points()
        return (points[0].copy(), points[-1].copy())

    def point_from_proportion(self, alpha: float) -> Vect3:
        points = self.get_points()
        i, subalpha = integer_interpolate(0, len(points) - 1, alpha)
        return interpolate(points[i], points[i + 1], subalpha)

    def pfp(self, alpha):
        """Abbreviation for point_from_proportion"""
        return self.point_from_proportion(alpha)

    def get_pieces(self, n_pieces: UnsignedInt) -> Group:
        template = self.copy()
        template.set_submobjects([])
        alphas = np.linspace(0, 1, n_pieces + 1)
        return Group(*[
            template.copy().pointwise_become_partial(
                self, a1, a2
            )
            for a1, a2 in zip(alphas[:-1], alphas[1:])
        ])

    # Match other mobject properties

    def match_color(self, mobject: Mobject) -> Self:
        return self.set_color(mobject.get_color())

    def match_style(self, mobject: Mobject) -> Self:
        self.set_color(mobject.get_color())
        self.set_opacity(mobject.get_opacity())
        self.set_shading(*mobject.get_shading())
        return self

    def match_dim_size(self, mobject: Mobject, dim: int, **kwargs) -> Self:
        return self.rescale_to_fit(
            mobject.length_over_dim(dim), dim,
            **kwargs
        )

    def match_width(self, mobject: Mobject, **kwargs) -> Self:
        return self.match_dim_size(mobject, 0, **kwargs)

    def match_height(self, mobject: Mobject, **kwargs) -> Self:
        return self.match_dim_size(mobject, 1, **kwargs)

    def match_depth(self, mobject: Mobject, **kwargs) -> Self:
        return self.match_dim_size(mobject, 2, **kwargs)

    def match_coord(
        self,
        mobject_or_point: Mobject | Vect3,
        dim: int,
        direction: Vect3 = ORIGIN
    ) -> Self:
        if isinstance(mobject_or_point, Mobject):
            coord = mobject_or_point.get_coord(dim, direction)
        else:
            coord = mobject_or_point[dim]
        return self.set_coord(coord, dim=dim, direction=direction)

    def match_x(
        self,
        mobject_or_point: Mobject | Vect3,
        direction: Vect3 = ORIGIN
    ) -> Self:
        return self.match_coord(mobject_or_point, 0, direction)

    def match_y(
        self,
        mobject_or_point: Mobject | Vect3,
        direction: Vect3 = ORIGIN
    ) -> Self:
        return self.match_coord(mobject_or_point, 1, direction)

    def match_z(
        self,
        mobject_or_point: Mobject | Vect3,
        direction: Vect3 = ORIGIN
    ) -> Self:
        return self.match_coord(mobject_or_point, 2, direction)

    @editor_method(category="Position")
    def align_to(
        self,
        mobject_or_point: Annotated[Vect3, Example("ORIGIN")] | Mobject,
        direction: Direction = ORIGIN
    ) -> Self:
        """
        Examples:
        mob1.align_to(mob2, UP) moves mob1 vertically so that its
        top edge lines ups with mob2's top edge.

        mob1.align_to(mob2, alignment_vect = RIGHT) moves mob1
        horizontally so that it's center is directly above/below
        the center of mob2
        """
        if isinstance(mobject_or_point, Mobject):
            point = mobject_or_point.get_bounding_box_point(direction)
        else:
            point = mobject_or_point

        for dim in range(self.dim):
            if direction[dim] != 0:
                self.set_coord(point[dim], dim, direction)
        return self

    def get_group_class(self):
        return Group

    # Alignment

    def is_aligned_with(self, mobject: Mobject) -> bool:
        if len(self.data) != len(mobject.data):
            return False
        if len(self.submobjects) != len(mobject.submobjects):
            return False
        return all(
            sm1.is_aligned_with(sm2)
            for sm1, sm2 in zip(self.submobjects, mobject.submobjects)
        )

    def align_data_and_family(self, mobject: Mobject) -> Self:
        self.align_family(mobject)
        self.align_data(mobject)
        return self

    def align_data(self, mobject: Mobject) -> Self:
        for mob1, mob2 in zip(self.get_family(), mobject.get_family()):
            mob1.align_points(mob2)
        return self

    def align_points(self, mobject: Mobject) -> Self:
        max_len = max(self.get_num_points(), mobject.get_num_points())
        for mob in (self, mobject):
            mob.resize_points(max_len, resize_func=resize_preserving_order)
        return self

    def align_family(self, mobject: Mobject) -> Self:
        mob1 = self
        mob2 = mobject
        n1 = len(mob1)
        n2 = len(mob2)
        if n1 != n2:
            mob1.add_n_more_submobjects(max(0, n2 - n1))
            mob2.add_n_more_submobjects(max(0, n1 - n2))
            # Those grown out of a point, see add_n_more_submobjects, have nothing of their own
            # to show yet, so they take on how opaque their partners are: they then appear at
            # full strength as they grow, rather than fading in from whatever their parent was
            for grown, partner, n_own in [(mob1, mob2, n1), (mob2, mob1, n2)]:
                if n_own == 0:
                    for sm, partner_sm in zip(grown.submobjects, partner.submobjects):
                        sm.match_opacity_of_partner(partner_sm)
        # Recurse
        for sm1, sm2 in zip(mob1.submobjects, mob2.submobjects):
            sm1.align_family(sm2)
        return self

    def push_self_into_submobjects(self) -> Self:
        copy = self.copy()
        copy.set_submobjects([])
        self.resize_points(0)
        self.add(copy)
        return self

    def add_n_more_submobjects(self, n: int) -> Self:
        if n == 0:
            return self

        curr = len(self.submobjects)
        if curr == 0:
            # If empty, simply add n point mobjects
            null_mob = self.copy()
            null_mob.set_points([self.get_center()])
            null_mob.collapse_widths_to_point()
            self.set_submobjects([
                null_mob.copy()
                for k in range(n)
            ])
            return self
        target = curr + n
        repeat_indices = (np.arange(target) * curr) // target
        split_factors = [
            (repeat_indices == i).sum()
            for i in range(curr)
        ]
        new_submobs = []
        for submob, sf in zip(self.submobjects, split_factors):
            new_submobs.append(submob)
            for k in range(1, sf):
                new_submobs.append(submob.invisible_copy())
        self.set_submobjects(new_submobs)
        return self

    def collapse_widths_to_point(self) -> Self:
        """
        Called on a mobject which alignment has shrunk to a single point, so that it has
        something to grow out of. Any width it draws with ought to shrink along with it, since
        a width held at full size on something a few pixels across swamps it: the shape then
        grows into its partner's widths as it grows into its partner's size. Nothing to do
        here, see VMobject.
        """
        return self

    def match_opacity_of_partner(self, partner: Mobject) -> Self:
        """
        Called on a mobject which alignment has grown out of a point, with what it is to be
        aligned to, see align_family. Nothing to do here, see VMobject.
        """
        return self

    def invisible_copy(self) -> Self:
        return self.copy().set_opacity(0)

    # Interpolate

    def interpolate(
        self,
        mobject1: Mobject,
        mobject2: Mobject,
        alpha: float,
        path_func: Callable[[np.ndarray, np.ndarray, float], np.ndarray] = straight_path
    ) -> Self:
        # Maps from keys to what to write over a blend of them with, none where a plain
        # blend is right for every field, which for most mobjects going straight it is
        data_keys_to_alt_func = None
        uniform_keys_to_alt_func = None
        along_a_path = path_func is not straight_path
        if along_a_path or self.structural_data_keys:
            data_keys_to_alt_func = {
                key: keep_larger
                for key in self.structural_data_keys
            }
        if along_a_path:
            data_keys_to_alt_func.update({
                key: path_func
                for key in self.pointlike_data_keys
            })
            uniform_keys_to_alt_func = {
                key: path_func
                for key in self.pointlike_uniform_keys
            }

        self.data.interpolate(mobject1.data, mobject2.data, alpha, data_keys_to_alt_func)
        self.uniforms.interpolate(
            mobject1.uniforms, mobject2.uniforms, alpha, uniform_keys_to_alt_func,
        )
        if not self.skip_box_interpolation:
            self.bounding_box[:] = path_func(
                mobject1.bounding_box, mobject2.bounding_box, alpha,
            )
        return self

    def pointwise_become_partial(self, mobject, a, b) -> Self:
        """
        Set points in such a way as to become only
        part of mobject.
        Inputs 0 <= a < b <= 1 determine what portion
        of mobject to become.
        """
        # To be implemented in subclass
        return self

    # Settling what an interpolation comes to before it is made

    def prepare_interpolation(self, mobject1: Mobject, mobject2: Mobject) -> Self:
        """
        Tells every submobject's arrays what a blend between the two ends of an animation
        comes to, before any of it is made, see StructuredArray.prepare_interpolation.

        A submobject holding the same values at both ends is left alone for the length of the
        animation: blending would only write back what is already there, at the cost of
        sending the array to the gpu again for nothing. One whose ends are laid out
        differently, as two kinds of mobject are, is blended a field at a time instead.

        The bounding box goes the same way, kept apart from the arrays only because it is no
        part of what a shader reads.
        """
        fam1 = mobject1.get_family()
        fam2 = mobject2.get_family()
        for sm, sm1, sm2 in zip(self.get_family(), fam1, fam2):
            sm.data.prepare_interpolation(sm1.data, sm2.data)
            sm.uniforms.prepare_interpolation(sm1.uniforms, sm2.uniforms)
            sm.skip_box_interpolation = arrays_match(
                sm1.get_bounding_box(), sm2.get_bounding_box(),
            )
        return self

    def turn_off_interpolation_skip(self) -> Self:
        for mob in self.get_family():
            for arr in [mob.data, mob.uniforms]:
                arr.turn_off_interpolation_skip()
            mob.skip_box_interpolation = False
        return self

    # Operations touching shader uniforms

    def set_uniform(self, recurse: bool = True, **new_uniforms) -> Self:
        for mob in self.get_family(recurse):
            mob.uniforms.update(new_uniforms)
        return self

    @editor_method(category="Style", animatable=False)
    def fix_in_frame(self, recurse: bool = True) -> Self:
        self.set_uniform(recurse, is_fixed_in_frame=1.0)
        return self

    def unfix_from_frame(self, recurse: bool = True) -> Self:
        self.set_uniform(recurse, is_fixed_in_frame=0.0)
        return self

    def is_fixed_in_frame(self) -> bool:
        return bool(self.uniforms["is_fixed_in_frame"])

    def apply_depth_test(self, recurse: bool = True) -> Self:
        for mob in self.get_family(recurse):
            mob.depth_test = True
        return self

    def deactivate_depth_test(self, recurse: bool = True) -> Self:
        for mob in self.get_family(recurse):
            mob.depth_test = False
        return self

    def set_clip_plane(self, vect: Vect3, threshold: float, recurse=True) -> Self:
        for submob in self.get_family(recurse):
            submob.uniforms["clip_plane0"] = np.array([*vect, threshold])
        return self

    def set_clip_planes(
        self,
        *vect_threshold_pairs: Iterable[Tuple[Vect3, float]],
        recurse=True
    ) -> Self:
        for submob in self.get_family(recurse):
            for n in range(4):
                submob.uniforms[f"clip_plane{n}"] = np.zeros(4)
            for n, (vect, threshold) in enumerate(vect_threshold_pairs):
                submob.uniforms[f"clip_plane{n}"] = np.array([*vect, threshold])
        return self

    def deactivate_clip_plane(self, recurse=True) -> Self:
        for submob in self.get_family(recurse):
            for n in range(4):
                submob.uniforms[f"clip_plane{n}"] = np.zeros(4)
        return self

    def clip_to_box(self, box: Mobject, recurse=True) -> Self:
        return self.set_clip_planes(
            (RIGHT, -box.get_x(LEFT)),   # keep x >= left edge
            (LEFT, box.get_x(RIGHT)),    # keep x <= right edge
            (UP, -box.get_y(DOWN)),      # keep y >= bottom edge
            (DOWN, box.get_y(UP)),       # keep y <= top edge
            recurse=recurse,
        )

    # Shader code manipulation

    def replace_shader_code(self, old: str, new: str) -> Self:
        for mob in self.get_family():
            # A new dict rather than a write into the old one, so that whatever is drawing
            # this mobject can see that its shaders have changed, see Renderer.resolve
            mob.shader_code_replacements = {**mob.shader_code_replacements, old: new}
        return self

    def set_color_by_code(self, wgsl_code: str) -> Self:
        """
        Takes a snippet of code and inserts it into a context which has the following
        variables: color: vec4f, point: vec3f, normal: vec3f. The code should assign to
        color, which being a vec4f has to be assigned to whole, WGSL having no way to
        write to part of one.
        """
        self.replace_shader_code(
            "///// INSERT COLOR FUNCTION HERE /////",
            wgsl_code
        )
        return self

    def set_color_by_xyz_func(
        self,
        wgsl_snippet: str,
        min_value: float = -5.0,
        max_value: float = 5.0,
        colormap: str = "viridis"
    ) -> Self:
        """
        Pass in a wgsl expression in terms of x, y and z which returns
        a float.
        """
        # TODO, add a version of this which changes the point data instead
        # of the shader code
        for char in "xyz":
            wgsl_snippet = wgsl_snippet.replace(char, "point." + char)
        rgb_list = get_colormap_list(colormap)
        self.set_color_by_code(
            "color = vec4f(float_to_color({}, {}, {}, {}), color.a);".format(
                wgsl_snippet,
                float(min_value),
                float(max_value),
                get_colormap_code(rgb_list)
            )
        )
        return self

    def get_uniforms(self):
        return self.uniforms

    # Event Handlers
    """
        Event handling follows the Event Bubbling model of DOM in javascript.
        Return false to stop the event bubbling.
        To learn more visit https://www.quirksmode.org/js/events_order.html

        Event Callback Argument is a callable function taking two arguments:
            1. Mobject
            2. EventData
    """

    def init_event_listners(self):
        self.event_listners: list[EventListener] = []

    def add_event_listner(
        self,
        event_type: EventType,
        event_callback: Callable[[Mobject, dict[str]]]
    ):
        event_listner = EventListener(self, event_type, event_callback)
        self.event_listners.append(event_listner)
        EVENT_DISPATCHER.add_listner(event_listner)
        return self

    def remove_event_listner(
        self,
        event_type: EventType,
        event_callback: Callable[[Mobject, dict[str]]]
    ):
        event_listner = EventListener(self, event_type, event_callback)
        while event_listner in self.event_listners:
            self.event_listners.remove(event_listner)
        EVENT_DISPATCHER.remove_listner(event_listner)
        return self

    def clear_event_listners(self, recurse: bool = True):
        self.event_listners = []
        if recurse:
            for submob in self.submobjects:
                submob.clear_event_listners(recurse=recurse)
        return self

    def get_event_listners(self):
        return self.event_listners

    def get_family_event_listners(self):
        return list(it.chain(*[sm.get_event_listners() for sm in self.get_family()]))

    def get_has_event_listner(self):
        return any(
            mob.get_event_listners()
            for mob in self.get_family()
        )

    def add_mouse_motion_listner(self, callback):
        self.add_event_listner(EventType.MouseMotionEvent, callback)

    def remove_mouse_motion_listner(self, callback):
        self.remove_event_listner(EventType.MouseMotionEvent, callback)

    def add_mouse_press_listner(self, callback):
        self.add_event_listner(EventType.MousePressEvent, callback)

    def remove_mouse_press_listner(self, callback):
        self.remove_event_listner(EventType.MousePressEvent, callback)

    def add_mouse_release_listner(self, callback):
        self.add_event_listner(EventType.MouseReleaseEvent, callback)

    def remove_mouse_release_listner(self, callback):
        self.remove_event_listner(EventType.MouseReleaseEvent, callback)

    def add_mouse_drag_listner(self, callback):
        self.add_event_listner(EventType.MouseDragEvent, callback)

    def remove_mouse_drag_listner(self, callback):
        self.remove_event_listner(EventType.MouseDragEvent, callback)

    def add_mouse_scroll_listner(self, callback):
        self.add_event_listner(EventType.MouseScrollEvent, callback)

    def remove_mouse_scroll_listner(self, callback):
        self.remove_event_listner(EventType.MouseScrollEvent, callback)

    def add_key_press_listner(self, callback):
        self.add_event_listner(EventType.KeyPressEvent, callback)

    def remove_key_press_listner(self, callback):
        self.remove_event_listner(EventType.KeyPressEvent, callback)

    def add_key_release_listner(self, callback):
        self.add_event_listner(EventType.KeyReleaseEvent, callback)

    def remove_key_release_listner(self, callback):
        self.remove_event_listner(EventType.KeyReleaseEvent, callback)


    # Visual effects (implementations live in utils.vfx_presets; imports are lazy
    # to avoid a circular dependency between Mobject and the effect classes).
    hidden = False

    def set_hidden(self, hidden: bool = True, recurse: bool = True) -> Self:
        for mob in self.get_family(recurse=recurse):
            mob.hidden = bool(hidden)
        return self

    def is_hidden(self) -> bool:
        return getattr(self, "hidden", False)

    def add_vfx(self, *effects: Any, recurse: bool = False) -> Self:
        if (type(self) is Group or recurse) and self.submobjects:
            for sm in self.submobjects:
                sm.add_vfx(*effects, recurse=recurse)
            return self
        if not hasattr(self, "_vfx_effects"):
            self._vfx_effects = []
        flat_effects: list[Any] = []
        for item in effects:
            if item is None:
                continue
            if isinstance(item, (list, tuple, set)):
                flat_effects.extend(item)
            else:
                flat_effects.append(item)

        is_camera_frame = self.__class__.__name__ == "CameraFrame"
        for effect in flat_effects:
            eff = effect.copy()
            eff._source_effect = effect
            effect._target_effect = eff
            if not hasattr(effect, "_attached_effects"):
                effect._attached_effects = []
            if eff not in effect._attached_effects:
                effect._attached_effects.append(eff)
            eff.attach(self)
            if not getattr(eff, "allow_multiple", False):
                existing = [e for e in self._vfx_effects if e.name == eff.name]
                if existing:
                    self._vfx_effects.remove(existing[0])
            self._vfx_effects.append(eff)
            if not is_camera_frame:
                is_group = getattr(eff, "is_group_effect", False) or eff.name in (
                    "Glow", "Mask", "LiquidGlass", "DropShadow", "GaussianBlur", "Vignette"
                )
                for mob in self.get_family():
                    if is_group:
                        prev_group = getattr(mob, "_vfx_group", None)
                        if (
                            prev_group is not None
                            and prev_group is not self
                            and getattr(prev_group, "has_vfx", lambda: False)()
                            and getattr(mob, "_vfx_local", None) is None
                        ):
                            mob._vfx_local = prev_group
                        mob._vfx_group = self
                    else:
                        mob._vfx_local = self
                        if not hasattr(mob, "_vfx_group"):
                            mob._vfx_group = self
        return self

    def remove_vfx(self, effect_type_or_name: Any = None, recurse: bool = False) -> Self:
        if effect_type_or_name is None:
            return self.clear_vfx(recurse=recurse)
        if (type(self) is Group or recurse) and self.submobjects:
            for sm in self.submobjects:
                sm.remove_vfx(effect_type_or_name, recurse=recurse)
        if hasattr(self, "_vfx_effects"):
            if isinstance(effect_type_or_name, str):
                self._vfx_effects = [e for e in self._vfx_effects if e.name != effect_type_or_name]
            elif isinstance(effect_type_or_name, type):
                self._vfx_effects = [e for e in self._vfx_effects if not isinstance(e, effect_type_or_name)]
            else:
                target_name = getattr(effect_type_or_name, "name", None)
                self._vfx_effects = [
                    e for e in self._vfx_effects
                    if e is not effect_type_or_name
                    and getattr(e, "_source_effect", None) is not effect_type_or_name
                    and (target_name is None or e.name != target_name)
                ]
            if not any(
                getattr(e, "is_group_effect", False)
                or e.name in ("Glow", "Mask", "LiquidGlass", "DropShadow")
                for e in self._vfx_effects
            ):
                for mob in self.get_family():
                    if getattr(mob, "_vfx_group", None) is self:
                        delattr(mob, "_vfx_group")
                    if getattr(mob, "_vfx_local", None) is self:
                        delattr(mob, "_vfx_local")
        return self

    def clear_vfx(self, recurse: bool = False) -> Self:
        for mob in self.get_family():
            if hasattr(mob, "_vfx_effects"):
                mob._vfx_effects.clear()
            if hasattr(mob, "_vfx_group"):
                delattr(mob, "_vfx_group")
            if hasattr(mob, "_vfx_local"):
                delattr(mob, "_vfx_local")
        return self

    def has_vfx(self) -> bool:
        if bool(getattr(self, "_vfx_effects", None)):
            return True
        if type(self) is Group and self.submobjects:
            return any(sm.has_vfx() for sm in self.submobjects)
        return False

    def get_vfx_list(self) -> list[Any]:
        return getattr(self, "_vfx_effects", [])

    add_post_process = add_vfx
    remove_post_process = remove_vfx
    clear_post_process = clear_vfx
    has_post_process = has_vfx
    get_post_process_list = get_vfx_list

    def set_mask(
        self,
        mask: Mobject | Sequence[Mobject],
        invert: bool = False,
        use_luminance: bool = False,
        mode: str = "intersect",
    ) -> Self:
        self.remove_mask()
        self.add_mask(mask, invert=invert, use_luminance=use_luminance, mode=mode)
        return self

    def add_mask(
        self,
        mask: Mobject | Sequence[Mobject],
        invert: bool = False,
        use_luminance: bool = False,
        mode: str = "intersect",
    ) -> Self:
        from manimlib.utils.vfx_presets import Mask
        if isinstance(mask, (list, tuple)):
            mask = Group(*mask)
        mask.set_hidden(True)
        self.add_vfx(Mask(mask, invert=invert, use_luminance=use_luminance, mode=mode))
        return self

    def remove_mask(self, mask: Mobject | None = None) -> Self:
        if type(self) is Group and self.submobjects:
            for sm in self.submobjects:
                sm.remove_mask(mask)
        if hasattr(self, "_vfx_effects"):
            masks_to_remove = [
                eff for eff in self._vfx_effects
                if eff.name == "Mask" and (mask is None or getattr(eff, "mask", None) is mask)
            ]
            for eff in masks_to_remove:
                if hasattr(eff, "mask"):
                    eff.mask.set_hidden(False)
                self._vfx_effects.remove(eff)
            has_other_group_effects = any(
                getattr(e, "name", "") in ("Glow", "Mask", "LiquidGlass")
                for e in self._vfx_effects
            )
            if not has_other_group_effects:
                for mob in self.get_family():
                    if getattr(mob, "_vfx_group", None) is self:
                        delattr(mob, "_vfx_group")
        return self

    def set_gaussian_blur(self, radius: UnsignedFloat = 12.0, downscale: float = 1.0) -> Self:
        from manimlib.utils.vfx_presets import GaussianBlur
        self.add_vfx(GaussianBlur(radius=radius, downscale=downscale))
        return self

    def set_grain(self, intensity: float = 0.08, speed: float = 24.0, colored: bool = False) -> Self:
        from manimlib.utils.vfx_presets import Grain
        self.add_vfx(Grain(intensity=intensity, speed=speed, colored=colored))
        return self

    def set_vignette(
        self,
        radius: UnsignedFloat = 0.5,
        softness: float = 0.45,
        intensity: float = 0.7,
        center: Sequence[float] = (0.5, 0.5),
        color: Sequence[float] | str | None = None,
        keep_circular: bool = True,
    ) -> Self:
        from manimlib.utils.vfx_presets import Vignette
        self.add_vfx(Vignette(
            radius=radius, softness=softness, intensity=intensity, center=center,
            color=color, keep_circular=keep_circular,
        ))
        return self

    def set_drop_shadow(
        self,
        offset: Sequence[float] = (6.0, -6.0),
        radius: UnsignedFloat = 12.0,
        opacity: float = 0.75,
        color: Sequence[float] | str | None = None,
        shadow_only: bool = False,
    ) -> Self:
        from manimlib.utils.vfx_presets import DropShadow
        self.add_vfx(DropShadow(
            offset=offset, radius=radius, opacity=opacity, color=color,
            shadow_only=shadow_only,
        ))
        return self

    def set_liquid_glass(self, **kwargs: Any) -> Self:
        from manimlib.utils.vfx_presets import LiquidGlass
        self.add_vfx(LiquidGlass(**kwargs))
        return self

    def set_glow(
        self,
        radius: UnsignedFloat = 30.0,
        intensity: float = 1.5,
        threshold: float = 0.0,
        softness: float = 0.5,
        color: Sequence[float] | str | None = None,
    ) -> Self:
        from manimlib.utils.vfx_presets import Glow
        self.add_vfx(Glow(
            radius=radius, intensity=intensity, threshold=threshold,
            softness=softness, color=color,
        ))
        return self

    def set_glitch(
        self,
        intensity: float = 0.6,
        speed: float = 8.0,
        slice_height: UnsignedFloat = 16.0,
    ) -> Self:
        from manimlib.utils.vfx_presets import Glitch
        self.add_vfx(Glitch(intensity=intensity, speed=speed, slice_height=slice_height))
        return self

    def set_chromatic_aberration(self, offset: float = 0.02) -> Self:
        from manimlib.utils.vfx_presets import ChromaticAberration
        self.add_vfx(ChromaticAberration(offset=offset))
        return self

    def set_motion_blur(
        self,
        direction: Sequence[float] | None = None,
        strength: float = 1.0,
        auto_direction: bool | None = None,
        max_blur: float = 0.25,
    ) -> Self:
        from manimlib.utils.vfx_presets import MotionBlur
        self.add_vfx(MotionBlur(
            direction=direction, strength=strength,
            auto_direction=auto_direction, max_blur=max_blur, mobject=self,
        ))
        return self

    def set_zoom_blur(
        self,
        strength: float = 1.0,
        center: Sequence[float] | None = None,
        uv_center: Sequence[float] | None = None,
        decay: float = 0.98,
        mode: str = "auto",
        auto_scale: bool = True,
        max_blur: float = 0.45,
    ) -> Self:
        from manimlib.utils.vfx_presets import ZoomBlur
        self.add_vfx(ZoomBlur(
            strength=strength, center=center, uv_center=uv_center,
            decay=decay, mode=mode, auto_scale=auto_scale,
            max_blur=max_blur, mobject=self,
        ))
        return self

    def set_custom_vfx(
        self,
        fragment_wgsl: str,
        uniforms: Any = None,
        **kwargs: Any,
    ) -> Self:
        from manimlib.utils.vfx_presets import CustomVFX
        self.add_vfx(CustomVFX(fragment_wgsl, uniforms=uniforms, **kwargs))
        return self


    # Errors

    def throw_error_if_no_points(self):
        if not self.has_points():
            message = "Cannot call Mobject.{} " +\
                      "for a Mobject with no points"
            caller_name = sys._getframe(1).f_code.co_name
            raise Exception(message.format(caller_name))


class Group(Mobject, Generic[SubmobjectType]):
    def __init__(self, *mobjects: SubmobjectType | Iterable[SubmobjectType], **kwargs):
        super().__init__(**kwargs)
        self._ingest_args(*mobjects)

    def _ingest_args(self, *args: Mobject | Iterable[Mobject]):
        if len(args) == 0:
            return
        if all(isinstance(mob, Mobject) for mob in args):
            self.add(*args)
        elif isinstance(args[0], Iterable):
            self.add(*args[0])
        else:
            raise Exception(f"Invalid argument to Group of type {type(args[0])}")

    def __add__(self, other: Mobject | Group) -> Self:
        assert isinstance(other, Mobject)
        return self.add(other)

    # This is just here to make linters happy with references to things like Group(...)[0]
    def __getitem__(self, index) -> SubmobjectType:
        return super().__getitem__(index)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M20.0 5.2Q12.0 5.2 4.0 5.2Q4.0 13.2 4.0 21.2Q12.0 21.2 20.0 21.2Q20.0 13.2 20.0 5.2Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.8 13.2Q20.8 11.4 20.1 9.8Q19.5 8.2 18.2 7.0Q17.0 5.7 15.4 5.1Q13.8 4.4 12.0 4.4Q10.2 4.4 8.6 5.1Q7.0 5.7 5.8 7.0Q4.5 8.2 3.9 9.8Q3.2 11.4 3.2 13.2Q3.2 15.0 3.9 16.6Q4.5 18.2 5.8 19.4Q7.0 20.7 8.6 21.3Q10.2 22.0 12.0 22.0Q13.8 22.0 15.4 21.3Q17.0 20.7 18.2 19.4Q19.5 18.2 20.1 16.6Q20.8 15.0 20.8 13.2Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 2.0Q7.8 9.2 3.7 16.4Q12.0 16.4 20.3 16.4Q16.2 9.2 12.0 2.0Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Point(Mobject):
    def __init__(
        self,
        location: Vect3 = ORIGIN,
        artificial_width: UnsignedFloat = 1e-6,
        artificial_height: UnsignedFloat = 1e-6,
        **kwargs
    ):
        self.artificial_width = artificial_width
        self.artificial_height = artificial_height
        super().__init__(**kwargs)
        self.set_location(location)

    def get_width(self) -> float:
        return self.artificial_width

    def get_height(self) -> float:
        return self.artificial_height

    def get_location(self) -> Vect3:
        return self.get_points()[0].copy()

    def get_bounding_box_point(self, *args, **kwargs) -> Vect3:
        return self.get_location()

    def set_location(self, new_loc: npt.ArrayLike) -> Self:
        self.set_points(np.array(new_loc, ndmin=2, dtype=float))
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="12.0" cy="12.0" r="10.0" fill="#FFFFFF"/>'
        '</svg>'
    )


class _AnimationBuilder:
    def __init__(self, mobject: Mobject):
        self.mobject = mobject
        self.overridden_animation = None
        self.mobject.generate_target()
        self.is_chaining = False
        self.methods: list[Callable] = []
        self.anim_args = {}
        self.can_pass_args = True

    def __getattr__(self, method_name: str):
        method = getattr(self.mobject.target, method_name)
        self.methods.append(method)
        has_overridden_animation = hasattr(method, "_override_animate")

        if (self.is_chaining and has_overridden_animation) or self.overridden_animation:
            raise NotImplementedError(
                "Method chaining is currently not supported for " + \
                "overridden animations"
            )

        def update_target(*method_args, **method_kwargs):
            if has_overridden_animation:
                self.overridden_animation = method._override_animate(
                    self.mobject, *method_args, **method_kwargs
                )
            else:
                method(*method_args, **method_kwargs)
            return self

        self.is_chaining = True
        return update_target

    def __call__(self, **kwargs):
        return self.set_anim_args(**kwargs)

    def __dir__(self) -> list[str]:
        """
        Extend attribute list of _AnimationBuilder object to include mobject attributes
        for better autocompletion in the IPython terminal when using interactive mode.
        """
        methods = super().__dir__()
        mobject_methods = [
            attr for attr in dir(self.mobject)
            if not attr.startswith('_')
        ]
        return sorted(set(methods+mobject_methods))

    def set_anim_args(self, **kwargs):
        '''
        You can change the args of :class:`~manimlib.animation.transform.Transform`, such as

        - ``run_time``
        - ``time_span``
        - ``rate_func``
        - ``lag_ratio``
        - ``path_arc``
        - ``path_func``

        and so on.
        '''

        if not self.can_pass_args:
            raise ValueError(
                "Animation arguments can only be passed by calling ``animate`` " + \
                "or ``set_anim_args`` and can only be passed once",
            )

        self.anim_args = kwargs
        self.can_pass_args = False
        return self

    def build(self):
        from manimlib.animation.transform import _MethodAnimation

        if self.overridden_animation:
            return self.overridden_animation

        return _MethodAnimation(self.mobject, self.methods, **self.anim_args)


def override_animate(method):
    def decorator(animation_method):
        method._override_animate = animation_method
        return animation_method

    return decorator


class Updater(object):
    """
    Light wrapper for a function meant to be called on a mobject every frame.
    Such a function may take in a second argument, which is passed the change
    in time since the last frame. This way users need not think about which of
    the two forms they've written, and the distinction is only worked out once,
    rather than on every call.
    """

    def __init__(self, func: UpdateFunction):
        self.func = func
        self.takes_dt = self.func_takes_dt(func)
        self.is_async = inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(getattr(func, "__call__", None))

    @staticmethod
    def func_takes_dt(func: UpdateFunction) -> bool:
        try:
            inspect.signature(func).bind(None, None)
            return True
        except (TypeError, ValueError):
            # Either it takes no second argument, or it's one of the
            # rare callables which cannot be inspected, like some builtins
            return False

    def __call__(self, mobject: Mobject, dt: float = 0, frame_rate: float | None = None) -> None:
        if self.is_async and hasattr(self.func, "sync_step"):
            # Not awaited (a timeline replaying frames, say): what can be done at once
            self.func.sync_step(mobject, dt)
            return
        if not self.takes_dt:
            self.func(mobject)
            return
        # When animations are skipped, dt can span many frames at once. Time
        # based updaters are written as if called once per frame, and often
        # accumulate state in a way which depends on the size of the steps they
        # take, so given a frame rate, such a jump is broken back up into the
        # number of frames it stands in for.
        n_steps = 1 if frame_rate is None else max(int(dt * frame_rate), 1)
        for _ in range(n_steps):
            self.func(mobject, dt / n_steps)

    async def call_async(self, mobject: Mobject, dt: float = 0, frame_rate: float | None = None) -> None:
        """Invoke an updater and await its result when it is asynchronous."""
        if not self.is_async:
            self(mobject, dt, frame_rate)
            return
        n_steps = 1 if frame_rate is None else max(int(dt * frame_rate), 1)
        step_dt = dt / n_steps
        for _ in range(n_steps):
            result = self.func(mobject) if not self.takes_dt else self.func(mobject, step_dt)
            if inspect.isawaitable(result):
                await result


class _UpdaterBuilder:
    def __init__(self, mobject: Mobject):
        self.mobject = mobject

    def __getattr__(self, method_name: str):
        def add_updater(*method_args, **method_kwargs):
            self.mobject.add_updater(
                lambda m: getattr(m, method_name)(*method_args, **method_kwargs)
            )
            return self
        return add_updater


class _FunctionalUpdaterBuilder:
    def __init__(self, mobject: Mobject):
        self.mobject = mobject

    def __getattr__(self, method_name: str):
        def add_updater(*method_args, **method_kwargs):
            self.mobject.add_updater(
                lambda m: getattr(m, method_name)(
                    *(arg() for arg in method_args),
                    **{
                        key: value()
                        for key, value in method_kwargs.items()
                    }
                )
            )
            return self
        return add_updater
