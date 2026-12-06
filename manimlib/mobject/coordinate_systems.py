from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Axes & Graphs'

from abc import ABC, abstractmethod
import numbers

import numpy as np
import itertools as it

from manimlib.constants import BLACK, BLUE, BLUE_D, BLUE_E, GREEN, GREY_A, RED, DEFAULT_MOBJECT_COLOR
from manimlib.constants import DEG, PI
from manimlib.constants import DL, UL, DOWN, DR, LEFT, ORIGIN, OUT, RIGHT, UP
from manimlib.constants import FRAME_X_RADIUS, FRAME_Y_RADIUS
from manimlib.constants import MED_SMALL_BUFF, SMALL_BUFF
from manimlib.mobject.functions import ParametricCurve
from manimlib.mobject.geometry import Arrow
from manimlib.mobject.geometry import DashedLine
from manimlib.mobject.geometry import Line
from manimlib.mobject.geometry import Rectangle
from manimlib.mobject.number_line import NumberLine
from manimlib.mobject.svg.tex_mobject import Tex
from manimlib.mobject.types.dot_cloud import DotCloud
from manimlib.mobject.types.surface import ParametricSurface
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.utils.bezier import inverse_interpolate
from manimlib.utils.dict_ops import merge_dicts_recursively
from manimlib.utils.simple_functions import binary_search
from manimlib.utils.space_ops import angle_of_vector
from manimlib.utils.space_ops import get_norm
from manimlib.utils.space_ops import rotate_vector
from manimlib.utils.space_ops import normalize
from manimlib.typing import FontSize, StrokeWidth, UnsignedFloat, UnsignedInt, AxesConfig, AxisConfig, StrokeStyle

from typing import TYPE_CHECKING
from manimlib.typing import PositiveFloat

if TYPE_CHECKING:
    from typing import Callable, Iterable, Sequence, Type, TypeVar, Optional
    from manimlib.mobject.mobject import Mobject
    from manimlib.mobject.functions import ImplicitFunction
    from manimlib.typing import ManimColor, Vect3, Vect3Array, VectN, RangeSpecifier, Self

    T = TypeVar("T", bound=Mobject)


EPSILON = 1e-8
DEFAULT_X_RANGE = (-8.0, 8.0, 1.0)
DEFAULT_Y_RANGE = (-4.0, 4.0, 1.0)


def full_range_specifier(range_args):
    if len(range_args) == 2:
        return (*range_args, 1)
    return range_args


class CoordinateSystem(ABC):
    """
    Abstract class for Axes and NumberPlane
    """
    dimension: int = 2

    def __init__(
        self,
        x_range: RangeSpecifier = DEFAULT_X_RANGE,
        y_range: RangeSpecifier = DEFAULT_Y_RANGE,
        num_sampled_graph_points_per_tick: UnsignedInt = 5,
    ):
        self.x_range = full_range_specifier(x_range)
        self.y_range = full_range_specifier(y_range)
        self.num_sampled_graph_points_per_tick = num_sampled_graph_points_per_tick

    @abstractmethod
    def coords_to_point(self, *coords: float | VectN) -> Vect3 | Vect3Array:
        raise Exception("Not implemented")

    @abstractmethod
    def point_to_coords(self, point: Vect3 | Vect3Array) -> tuple[float | VectN, ...]:
        raise Exception("Not implemented")

    def c2p(self, *coords: float) -> Vect3 | Vect3Array:
        """Abbreviation for coords_to_point"""
        return self.coords_to_point(*coords)

    def p2c(self, point: Vect3) -> tuple[float | VectN, ...]:
        """Abbreviation for point_to_coords"""
        return self.point_to_coords(point)

    def get_origin(self) -> Vect3:
        return self.c2p(*[0] * self.dimension)

    @abstractmethod
    def get_axes(self) -> VGroup:
        raise Exception("Not implemented")

    @abstractmethod
    def get_all_ranges(self) -> list[np.ndarray]:
        raise Exception("Not implemented")

    def get_axis(self, index: int) -> NumberLine:
        return self.get_axes()[index]

    def get_x_axis(self) -> NumberLine:
        return self.get_axis(0)

    def get_y_axis(self) -> NumberLine:
        return self.get_axis(1)

    def get_z_axis(self) -> NumberLine:
        return self.get_axis(2)

    def get_x_axis_label(
        self,
        label_tex: str,
        edge: Vect3 = RIGHT,
        direction: Vect3 = DL,
        **kwargs
    ) -> Tex:
        return self.get_axis_label(
            label_tex, self.get_x_axis(),
            edge, direction, **kwargs
        )

    def get_y_axis_label(
        self,
        label_tex: str,
        edge: Vect3 = UP,
        direction: Vect3 = DR,
        **kwargs
    ) -> Tex:
        return self.get_axis_label(
            label_tex, self.get_y_axis(),
            edge, direction, **kwargs
        )

    def get_axis_label(
        self,
        label_tex: str,
        axis: Vect3,
        edge: Vect3,
        direction: Vect3,
        buff: float = MED_SMALL_BUFF,
        ensure_on_screen: bool = False,
        **kwargs
    ) -> Tex:
        label = Tex(label_tex, **kwargs)
        label.next_to(
            axis.get_edge_center(edge), direction,
            buff=buff
        )
        if ensure_on_screen:
            label.shift_onto_screen(buff=MED_SMALL_BUFF)
        return label

    def get_axis_labels(
        self,
        x_label_tex: str = "x",
        y_label_tex: str = "y",
        **kwargs
    ) -> VGroup:
        self.axis_labels = VGroup(
            self.get_x_axis_label(x_label_tex, **kwargs),
            self.get_y_axis_label(y_label_tex, **kwargs),
        )
        return self.axis_labels

    def get_line_from_axis_to_point(
        self, 
        index: int,
        point: Vect3,
        line_func: Type[T] = DashedLine,
        color: ManimColor = GREY_A,
        stroke_width: StrokeWidth = 2
    ) -> T:
        axis = self.get_axis(index)
        line = line_func(axis.get_projection(point), point)
        line.set_stroke(color, stroke_width)
        return line

    def get_v_line(self, point: Vect3, **kwargs):
        return self.get_line_from_axis_to_point(0, point, **kwargs)

    def get_h_line(self, point: Vect3, **kwargs):
        return self.get_line_from_axis_to_point(1, point, **kwargs)

    # Useful for graphing
    def get_graph(
        self,
        function: Callable[[float], float],
        x_range: Sequence[float] | None = None,
        bind: bool = False,
        **kwargs
    ) -> ParametricCurve:
        x_range = x_range or self.x_range
        t_range = np.ones(3)
        t_range[:len(x_range)] = x_range
        # For axes, the third coordinate of x_range indicates
        # tick frequency.  But for functions, it indicates a
        # sample frequency
        t_range[2] /= self.num_sampled_graph_points_per_tick

        def parametric_function(t: float) -> Vect3:
            return self.c2p(t, function(t))

        graph = ParametricCurve(
            parametric_function,
            t_range=tuple(t_range),
            **kwargs
        )
        graph.underlying_function = function
        graph.x_range = x_range

        if bind:
            self.bind_graph_to_func(graph, function)

        return graph

    def get_parametric_curve(
        self,
        function: Callable[[float], Vect3],
        **kwargs
    ) -> ParametricCurve:
        dim = self.dimension
        graph = ParametricCurve(
            lambda t: self.coords_to_point(*function(t)[:dim]),
            **kwargs
        )
        graph.underlying_function = function
        return graph

    def get_implicit_curve(
        self,
        func: Callable[[float, float], float],
        **kwargs
    ) -> ImplicitFunction:
        """
        The curve func(x, y) = 0 in these coordinates, over the axes' ranges unless
        x_range or y_range say otherwise.
        """
        from manimlib.mobject.functions import ImplicitFunction
        kwargs.setdefault("x_range", tuple(self.x_range[:2]))
        kwargs.setdefault("y_range", tuple(self.y_range[:2]))
        curve = ImplicitFunction(func, **kwargs)
        curve.apply_function(lambda p: self.coords_to_point(p[0], p[1]))
        curve.underlying_function = func
        return curve

    def input_to_graph_point(
        self,
        x: float,
        graph: ParametricCurve
    ) -> Vect3 | None:
        if hasattr(graph, "underlying_function"):
            return self.coords_to_point(x, graph.underlying_function(x))
        else:
            alpha = binary_search(
                function=lambda a: self.point_to_coords(
                    graph.quick_point_from_proportion(a)
                )[0],
                target=x,
                lower_bound=0.0,
                upper_bound=1.0,
            )
            if alpha is not None:
                return graph.quick_point_from_proportion(alpha)
            else:
                return None

    def i2gp(self, x: float, graph: ParametricCurve) -> Vect3 | None:
        """
        Alias for input_to_graph_point
        """
        return self.input_to_graph_point(x, graph)

    def bind_graph_to_func(
        self,
        graph: VMobject,
        func: Callable[[VectN], VectN],
        jagged: bool = False,
        get_discontinuities: Optional[Callable[[], Vect3]] = None
    ) -> VMobject:
        """
        Use for graphing functions which might change over time, or change with
        conditions
        """
        x_values = np.array([self.x_axis.p2n(p) for p in graph.get_points()])

        def get_graph_points():
            xs = x_values
            if get_discontinuities:
                ds = get_discontinuities()
                ep = 1e-6
                added_xs = it.chain(*((d - ep, d + ep) for d in ds))
                xs[:] = sorted([*x_values, *added_xs])[:len(x_values)]
            return self.c2p(xs, func(xs))

        graph.add_updater(
            lambda g: g.set_points_as_corners(get_graph_points())
        )
        if not jagged:
            graph.add_updater(lambda g: g.make_smooth(approx=True))
        return graph

    async def get_axis_label_async(
        self,
        label_tex: str,
        axis: Vect3,
        edge: Vect3,
        direction: Vect3,
        buff: float = MED_SMALL_BUFF,
        ensure_on_screen: bool = False,
        **kwargs
    ) -> Tex:
        import inspect
        label = Tex.create(label_tex, **kwargs)
        if inspect.isawaitable(label):
            label = await label
        label.next_to(
            axis.get_edge_center(edge), direction,
            buff=buff
        )
        if ensure_on_screen:
            label.shift_onto_screen(buff=MED_SMALL_BUFF)
        return label

    async def get_x_axis_label_async(
        self,
        label_tex: str,
        edge: Vect3 = RIGHT,
        direction: Vect3 = DL,
        **kwargs
    ) -> Tex:
        return await self.get_axis_label_async(
            label_tex, self.get_x_axis(),
            edge, direction, **kwargs
        )

    async def get_y_axis_label_async(
        self,
        label_tex: str,
        edge: Vect3 = UP,
        direction: Vect3 = DR,
        **kwargs
    ) -> Tex:
        return await self.get_axis_label_async(
            label_tex, self.get_y_axis(),
            edge, direction, **kwargs
        )

    async def get_axis_labels_async(self, x_label_tex="x", y_label_tex="y", **kwargs):
        self.axis_labels = VGroup(
            await self.get_x_axis_label_async(x_label_tex, **kwargs),
            await self.get_y_axis_label_async(y_label_tex, **kwargs),
        )
        return self.axis_labels

    async def get_graph_label_async(
        self,
        graph: ParametricCurve,
        label: str | Mobject = "f(x)",
        x: float | None = None,
        direction: Vect3 = RIGHT,
        buff: float = MED_SMALL_BUFF,
        color: ManimColor | None = None
    ) -> Tex | Mobject:
        import inspect
        if isinstance(label, str):
            label = Tex.create(label)
            if inspect.isawaitable(label):
                label = await label
        return self.get_graph_label(
            graph,
            label=label,
            x=x,
            direction=direction,
            buff=buff,
            color=color,
        )

    def get_graph_label(
        self,
        graph: ParametricCurve,
        label: str | Mobject = "f(x)",
        x: float | None = None,
        direction: Vect3 = RIGHT,
        buff: float = MED_SMALL_BUFF,
        color: ManimColor | None = None
    ) -> Tex | Mobject:
        if isinstance(label, str):
            label = Tex(label)
        if color is None:
            label.match_color(graph)
        if x is None:
            # Searching from the right, find a point
            # whose y value is in bounds
            max_y = FRAME_Y_RADIUS - label.get_height()
            max_x = FRAME_X_RADIUS - label.get_width()
            for x0 in np.arange(*self.x_range)[::-1]:
                pt = self.i2gp(x0, graph)
                if abs(pt[0]) < max_x and abs(pt[1]) < max_y:
                    x = x0
                    break
            if x is None:
                x = self.x_range[1]

        point = self.input_to_graph_point(x, graph)
        angle = self.angle_of_tangent(x, graph)
        normal = rotate_vector(RIGHT, angle + 90 * DEG)
        if normal[1] < 0:
            normal *= -1
        label.next_to(point, normal, buff=buff)
        label.shift_onto_screen()
        return label

    def get_v_line_to_graph(self, x: float, graph: ParametricCurve, **kwargs):
        return self.get_v_line(self.i2gp(x, graph), **kwargs)

    def get_h_line_to_graph(self, x: float, graph: ParametricCurve, **kwargs):
        return self.get_h_line(self.i2gp(x, graph), **kwargs)

    def get_scatterplot(self,
                        x_values: Vect3Array,
                        y_values: Vect3Array,
                        **dot_config):
        return DotCloud(self.c2p(x_values, y_values), **dot_config)

    # For calculus
    def angle_of_tangent(
        self,
        x: float,
        graph: ParametricCurve,
        dx: float = EPSILON
    ) -> float:
        p0 = self.input_to_graph_point(x, graph)
        p1 = self.input_to_graph_point(x + dx, graph)
        return angle_of_vector(p1 - p0)

    def slope_of_tangent(
        self,
        x: float,
        graph: ParametricCurve,
        **kwargs
    ) -> float:
        return np.tan(self.angle_of_tangent(x, graph, **kwargs))

    def get_tangent_line(
        self,
        x: float,
        graph: ParametricCurve,
        length: UnsignedFloat = 5,
        line_func: Type[T] = Line
    ) -> T:
        line = line_func(LEFT, RIGHT)
        line.set_width(length)
        line.rotate(self.angle_of_tangent(x, graph))
        line.move_to(self.input_to_graph_point(x, graph))
        return line

    def get_riemann_rectangles(
        self,
        graph: ParametricCurve,
        x_range: Sequence[float] = None,
        dx: float | None = None,
        input_sample_type: str = "left",
        stroke_width: StrokeWidth = 1,
        stroke_color: ManimColor = BLACK,
        fill_opacity: float = 1,
        colors: Iterable[ManimColor] = (BLUE, GREEN),
        negative_color: ManimColor = RED,
        stroke_background: bool = True,
        show_signed_area: bool = True
    ) -> VGroup:
        if x_range is None:
            x_range = self.x_range[:2]
        if dx is None:
            dx = self.x_range[2]
        if len(x_range) < 3:
            x_range = [*x_range, dx]

        rects = []
        x_range[1] = x_range[1] + dx
        xs = np.arange(*x_range)
        for x0, x1 in zip(xs, xs[1:]):
            if input_sample_type == "left":
                sample = x0
            elif input_sample_type == "right":
                sample = x1
            elif input_sample_type == "center":
                sample = 0.5 * x0 + 0.5 * x1
            else:
                raise Exception("Invalid input sample type")
            height_vect = self.i2gp(sample, graph) - self.c2p(sample, 0)
            rect = Rectangle(
                width=self.x_axis.n2p(x1)[0] - self.x_axis.n2p(x0)[0],
                height=get_norm(height_vect),
            )
            rect.positive = height_vect[1] > 0
            rect.move_to(self.c2p(x0, 0), DL if rect.positive else UL)
            rects.append(rect)
        result = VGroup(*rects)
        result.set_submobject_colors_by_gradient(*colors)
        result.set_style(
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            fill_opacity=fill_opacity,
            stroke_behind=stroke_background
        )
        for rect in result:
            if not rect.positive:
                rect.set_fill(negative_color)
        return result

    def get_area_under_graph(self, graph, x_range=None, fill_color=BLUE, fill_opacity=0.5):
        if x_range is None:
            x_range = [
                self.x_axis.p2n(graph.get_start()),
                self.x_axis.p2n(graph.get_end()),
            ]

        alpha_bounds = [
            inverse_interpolate(*graph.x_range[:2], x)
            for x in x_range
        ]
        sub_graph = graph.copy()
        sub_graph.clear_updaters()
        sub_graph.pointwise_become_partial(graph, *alpha_bounds)
        sub_graph.add_line_to(self.c2p(x_range[1], 0))
        sub_graph.add_line_to(self.c2p(x_range[0], 0))
        sub_graph.add_line_to(sub_graph.get_start())

        sub_graph.set_stroke(width=0)
        sub_graph.set_fill(fill_color, fill_opacity)

        return sub_graph


class Axes(VGroup, CoordinateSystem):
    default_axis_config: dict = dict()
    default_x_axis_config: dict = dict()
    default_y_axis_config: dict = dict(line_to_number_direction=LEFT)

    def __init__(
        self,
        x_range: RangeSpecifier = DEFAULT_X_RANGE,
        y_range: RangeSpecifier = DEFAULT_Y_RANGE,
        axis_config: AxesConfig = dict(),
        x_axis_config: AxisConfig = dict(),
        y_axis_config: AxisConfig = dict(),
        height: UnsignedFloat | None = None,
        width: UnsignedFloat | None = None,
        unit_size: PositiveFloat = 1.0,
        **kwargs
    ):
        CoordinateSystem.__init__(self, x_range, y_range, **kwargs)
        kwargs.pop("num_sampled_graph_points_per_tick", None)
        VGroup.__init__(self, **kwargs)

        axis_config = dict(**axis_config, unit_size=unit_size)
        self.x_axis = self.create_axis(
            self.x_range,
            axis_config=merge_dicts_recursively(
                self.default_axis_config,
                self.default_x_axis_config,
                axis_config,
                x_axis_config
            ),
            length=width,
        )
        self.y_axis = self.create_axis(
            self.y_range,
            axis_config=merge_dicts_recursively(
                self.default_axis_config,
                self.default_y_axis_config,
                axis_config,
                y_axis_config
            ),
            length=height,
        )
        self.y_axis.rotate(90 * DEG, about_point=ORIGIN)
        # Add as a separate group in case various other
        # mobjects are added to self, as for example in
        # NumberPlane below
        self.axes = VGroup(self.x_axis, self.y_axis)
        self.add(*self.axes)
        self.center()

    def create_axis(
        self,
        range_terms: RangeSpecifier,
        axis_config: dict,
        length: UnsignedFloat | None
    ) -> NumberLine:
        axis = NumberLine(range_terms, width=length, **axis_config)
        axis.shift(-axis.n2p(0))
        return axis

    def coords_to_point(self, *coords: float | VectN) -> Vect3 | Vect3Array:
        origin = self.x_axis.number_to_point(0)
        return origin + sum(
            axis.number_to_point(coord) - origin
            for axis, coord in zip(self.get_axes(), coords)
        )

    def point_to_coords(self, point: Vect3 | Vect3Array) -> tuple[float | VectN, ...]:
        return tuple([
            axis.point_to_number(point)
            for axis in self.get_axes()
        ])

    def get_axes(self) -> VGroup:
        return self.axes

    def get_all_ranges(self) -> list[Sequence[float]]:
        return [self.x_range, self.y_range]

    def add_coordinate_labels(
        self,
        x_values: Iterable[float] | None = None,
        y_values: Iterable[float] | None = None,
        excluding: Iterable[float] = [0],
        **kwargs
    ) -> VGroup:
        axes = self.get_axes()
        self.coordinate_labels = VGroup()
        for axis, values in zip(axes, [x_values, y_values]):
            labels = axis.add_numbers(values, excluding=excluding, **kwargs)
            self.coordinate_labels.add(labels)
        return self.coordinate_labels


    async def add_coordinates_async(
        self,
        x_values: Iterable[float] | None = None,
        y_values: Iterable[float] | None = None,
        excluding: Iterable[float] = [0],
        **kwargs
    ) -> VGroup:
        """Browser-safe asynchronous counterpart of add_coordinates()."""
        axes = self.get_axes()
        self.coordinate_labels = VGroup()
        for axis, values in zip(axes, [x_values, y_values]):
            labels = await axis.add_numbers_async(values, excluding=excluding, **kwargs)
            self.coordinate_labels.add(labels)
        return self.coordinate_labels

    async def add_coordinate_labels_async(
        self,
        x_values: Iterable[float] | None = None,
        y_values: Iterable[float] | None = None,
        excluding: Iterable[float] = [0],
        **kwargs
    ) -> VGroup:
        """Asynchronously create coordinate labels in browser/Pyodide."""
        axes = self.get_axes()
        self.coordinate_labels = VGroup()
        for axis, values in zip(axes, [x_values, y_values]):
            labels = await axis.add_numbers_async(values, excluding=excluding, **kwargs)
            self.coordinate_labels.add(labels)
        return self.coordinate_labels

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 12.0Q12.0 12.0 22.0 12.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.0 12.1Q2.0 12.0 2.0 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.2 12.1Q3.2 12.0 3.2 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.5 12.1Q4.5 12.0 4.5 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5.8 12.1Q5.8 12.0 5.8 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.0 12.1Q7.0 12.0 7.0 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.2 12.1Q8.2 12.0 8.2 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.5 12.1Q9.5 12.0 9.5 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.8 12.1Q10.8 12.0 10.8 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 12.1Q12.0 12.0 12.0 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.2 12.1Q13.2 12.0 13.2 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.5 12.1Q14.5 12.0 14.5 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.8 12.1Q15.8 12.0 15.8 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.0 12.1Q17.0 12.0 17.0 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18.2 12.1Q18.2 12.0 18.2 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.5 12.1Q19.5 12.0 19.5 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.8 12.1Q20.8 12.0 20.8 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 12.1Q22.0 12.0 22.0 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 17.0Q12.0 12.0 12.0 7.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 17.0Q12.0 17.0 11.9 17.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 15.8Q12.0 15.8 11.9 15.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 14.5Q12.0 14.5 11.9 14.5" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 13.2Q12.0 13.2 11.9 13.2" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 12.0Q12.0 12.0 11.9 12.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 10.8Q12.0 10.8 11.9 10.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 9.5Q12.0 9.5 11.9 9.5" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 8.2Q12.0 8.2 11.9 8.2" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 7.0Q12.0 7.0 11.9 7.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ThreeDAxes(Axes):
    dimension: int = 3
    default_z_axis_config: dict = dict()

    def __init__(
        self,
        x_range: RangeSpecifier = (-6.0, 6.0, 1.0),
        y_range: RangeSpecifier = (-5.0, 5.0, 1.0),
        z_range: RangeSpecifier = (-4.0, 4.0, 1.0),
        z_axis_config: AxisConfig = dict(),
        z_normal: Vect3 = DOWN,
        depth: UnsignedFloat | None = None,
        **kwargs
    ):
        Axes.__init__(self, x_range, y_range, **kwargs)

        self.z_range = full_range_specifier(z_range)
        self.z_axis = self.create_axis(
            self.z_range,
            axis_config=merge_dicts_recursively(
                self.default_axis_config,
                self.default_z_axis_config,
                kwargs.get("axis_config", {}),
                z_axis_config
            ),
            length=depth,
        )
        self.z_axis.rotate(-PI / 2, UP, about_point=ORIGIN)
        self.z_axis.rotate(
            angle_of_vector(z_normal), OUT,
            about_point=ORIGIN
        )
        self.z_axis.shift(self.x_axis.n2p(0))
        self.axes.add(self.z_axis)
        self.add(self.z_axis)

    def get_all_ranges(self) -> list[Sequence[float]]:
        return [self.x_range, self.y_range, self.z_range]

    def add_axis_labels(self, x_tex="x", y_tex="y", z_tex="z", font_size=24, buff=0.2):
        x_label, y_label, z_label = labels = VGroup(*(
            Tex(tex, font_size=font_size)
            for tex in [x_tex, y_tex, z_tex]
        ))
        z_label.rotate(PI / 2, RIGHT)
        for label, axis in zip(labels, self):
            label.next_to(axis, normalize(np.round(axis.get_vector()), 2), buff=buff)
            axis.add(label)
        self.axis_labels = labels

    async def add_axis_labels_async(self, x_tex="x", y_tex="y", z_tex="z", font_size=24, buff=0.2):
        import inspect
        label_list = []
        for tex in [x_tex, y_tex, z_tex]:
            lbl = Tex.create(tex, font_size=font_size)
            if inspect.isawaitable(lbl):
                lbl = await lbl
            label_list.append(lbl)
        labels = VGroup(*label_list)
        z_label = labels[2]
        z_label.rotate(PI / 2, RIGHT)
        for label, axis in zip(labels, self):
            label.next_to(axis, normalize(np.round(axis.get_vector()), 2), buff=buff)
            axis.add(label)
        self.axis_labels = labels
        return self

    def get_graph(
        self,
        func,
        color=BLUE_E,
        opacity=0.9,
        u_range=None,
        v_range=None,
        **kwargs
    ) -> ParametricSurface:
        u_range = u_range or self.x_range[:2]
        v_range = v_range or self.y_range[:2]
        # Basis vectors defining the (possibly rotated) axes' linear transform
        matrix = np.array([
            self.x_axis.n2p(1) - self.x_axis.n2p(0),
            self.y_axis.n2p(1) - self.y_axis.n2p(0),
            self.z_axis.n2p(1) - self.z_axis.n2p(0),
        ]).T
        surface = ParametricSurface(
            lambda u, v: [u, v, func(u, v)],
            u_range=u_range,
            v_range=v_range,
            color=color,
            opacity=opacity,
            **kwargs
        )
        surface.apply_matrix(matrix, about_point=ORIGIN)
        surface.shift(self.c2p(0, 0, 0))
        return surface

    def get_parametric_surface(
        self,
        func,
        color=BLUE_E,
        opacity=0.9,
        **kwargs
    ) -> ParametricSurface:
        surface = ParametricSurface(func, color=color, opacity=opacity, **kwargs)
        axes = [self.x_axis, self.y_axis, self.z_axis]
        for dim, axis in zip(range(3), axes):
            surface.stretch(axis.get_unit_size(), dim, about_point=ORIGIN)
        surface.shift(self.get_origin())
        return surface

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3.7 8.0Q12.0 12.0 20.3 16.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.5 8.0Q3.7 8.0 3.9 7.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.9 8.7Q5.1 8.6 5.3 8.6" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.3 9.3Q6.5 9.3 6.7 9.3" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.7 10.0Q7.9 10.0 8.1 9.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.0 10.7Q9.2 10.7 9.4 10.6" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.4 11.4Q10.6 11.3 10.8 11.3" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.8 12.0Q12.0 12.0 12.2 12.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.2 12.7Q13.4 12.7 13.6 12.6" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.6 13.4Q14.8 13.3 15.0 13.3" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.9 14.1Q16.1 14.0 16.3 14.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.3 14.7Q17.5 14.7 17.7 14.7" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18.7 15.4Q18.9 15.4 19.1 15.3" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.1 16.1Q20.3 16.0 20.5 16.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.1 14.4Q12.0 12.0 21.9 9.6" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.3 14.4Q2.1 14.4 2.0 14.3" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.2 14.0Q4.1 13.9 4.0 13.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.2 13.5Q6.1 13.4 5.9 13.3" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.2 13.0Q8.1 12.9 7.9 12.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.2 12.5Q10.0 12.5 9.9 12.4" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.1 12.1Q12.0 12.0 11.9 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.1 11.6Q14.0 11.5 13.8 11.5" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.1 11.1Q15.9 11.1 15.8 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18.1 10.7Q17.9 10.6 17.8 10.5" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.0 10.2Q19.9 10.1 19.8 10.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 9.7Q21.9 9.6 21.7 9.6" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 21.1Q12.0 12.0 12.0 2.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.9 21.0Q12.0 21.1 12.1 21.1" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.9 18.7Q12.0 18.8 12.1 18.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.9 16.5Q12.0 16.5 12.1 16.6" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.9 14.2Q12.0 14.3 12.1 14.3" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.9 11.9Q12.0 12.0 12.1 12.1" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.9 9.7Q12.0 9.7 12.1 9.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.9 7.4Q12.0 7.5 12.1 7.5" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.9 5.1Q12.0 5.2 12.1 5.3" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.9 2.9Q12.0 2.9 12.1 3.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class NumberPlane(Axes):
    default_axis_config: dict = dict(
        stroke_color=DEFAULT_MOBJECT_COLOR,
        stroke_width=2,
        include_ticks=False,
        include_tip=False,
        line_to_number_buff=SMALL_BUFF,
        line_to_number_direction=DL,
    )
    default_y_axis_config: dict = dict(
        line_to_number_direction=DL,
    )

    def __init__(
        self,
        x_range: RangeSpecifier = (-8.0, 8.0, 1.0),
        y_range: RangeSpecifier = (-4.0, 4.0, 1.0),
        background_line_style: StrokeStyle = dict(
            stroke_color=BLUE_D,
            stroke_width=2,
            stroke_opacity=1,
        ),
        # Defaults to a faded version of line_config
        faded_line_style: StrokeStyle = dict(
            stroke_width=1,
            stroke_opacity=0.25,
        ),
        faded_line_ratio: int = 4,
        make_smooth_after_applying_functions: bool = True,
        **kwargs
    ):
        super().__init__(x_range, y_range, **kwargs)
        self.background_line_style = dict(background_line_style)
        self.faded_line_style = dict(faded_line_style)
        self.faded_line_ratio = faded_line_ratio
        self.make_smooth_after_applying_functions = make_smooth_after_applying_functions
        self.init_background_lines()

    def init_background_lines(self) -> None:
        if "stroke_color" not in self.faded_line_style:
            self.faded_line_style["stroke_color"] = self.background_line_style["stroke_color"]

        self.background_lines, self.faded_lines = self.get_lines()
        self.background_lines.set_style(**self.background_line_style)
        self.faded_lines.set_style(**self.faded_line_style)
        self.add_to_back(
            self.faded_lines,
            self.background_lines,
        )

    def get_lines(self) -> tuple[VGroup, VGroup]:
        x_axis = self.get_x_axis()
        y_axis = self.get_y_axis()

        x_lines1, x_lines2 = self.get_lines_parallel_to_axis(x_axis, y_axis)
        y_lines1, y_lines2 = self.get_lines_parallel_to_axis(y_axis, x_axis)
        lines1 = VGroup(*x_lines1, *y_lines1)
        lines2 = VGroup(*x_lines2, *y_lines2)
        return lines1, lines2

    def get_lines_parallel_to_axis(
        self,
        axis1: NumberLine,
        axis2: NumberLine
    ) -> tuple[VGroup, VGroup]:
        freq = axis2.x_step
        ratio = self.faded_line_ratio
        line = Line(axis1.get_start(), axis1.get_end())
        dense_freq = (1 + ratio)
        step = (1 / dense_freq) * freq

        lines1 = VGroup()
        lines2 = VGroup()
        inputs = np.arange(axis2.x_min, axis2.x_max + step, step)
        for i, x in enumerate(inputs):
            if abs(x) < 1e-8:
                continue
            new_line = line.copy()
            new_line.shift(axis2.n2p(x) - axis2.n2p(0))
            if i % (1 + ratio) == 0:
                lines1.add(new_line)
            else:
                lines2.add(new_line)
        return lines1, lines2

    def get_x_unit_size(self) -> float:
        return self.get_x_axis().get_unit_size()

    def get_y_unit_size(self) -> list:
        return self.get_x_axis().get_unit_size()

    def get_axes(self) -> VGroup:
        return self.axes

    def get_vector(self, coords: Iterable[float], **kwargs) -> Arrow:
        kwargs["buff"] = 0
        return Arrow(self.c2p(0, 0), self.c2p(*coords), **kwargs)

    def prepare_for_nonlinear_transform(self, num_inserted_curves: UnsignedInt = 50) -> Self:
        for mob in self.family_members_with_points():
            num_curves = mob.get_num_curves()
            if num_inserted_curves > num_curves:
                mob.insert_n_curves(num_inserted_curves - num_curves)
            mob.make_smooth_after_applying_functions = True
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 2V22M2 3H22" stroke="#29ABCA" stroke-width="0.9" stroke-opacity="0.85"/>'
        '<path d="M7.5 2V22M2 7.5H22" stroke="#29ABCA" stroke-width="0.9" stroke-opacity="0.85"/>'
        '<path d="M16.5 2V22M2 16.5H22" stroke="#29ABCA" stroke-width="0.9" stroke-opacity="0.85"/>'
        '<path d="M21 2V22M2 21H22" stroke="#29ABCA" stroke-width="0.9" stroke-opacity="0.85"/>'
        '<path d="M12 2V22M2 12H22" stroke="#FFFFFF" stroke-width="1.3"/>'
        '</svg>'
    )


class ComplexPlane(NumberPlane):
    def number_to_point(self, number: complex | float | np.array) -> Vect3:
        return self.coords_to_point(np.real(number), np.imag(number))

    def n2p(self, number: complex | float | np.array) -> Vect3:
        return self.number_to_point(number)

    def point_to_number(self, point: Vect3) -> complex:
        x, y = self.point_to_coords(point)
        return complex(x, y)

    def p2n(self, point: Vect3) -> complex:
        return self.point_to_number(point)

    def get_unit_size(self) -> float:
        return self.x_axis.get_unit_size()

    def get_default_coordinate_values(
        self,
        skip_first: bool = True
    ) -> list[complex]:
        x_numbers = self.get_x_axis().get_tick_range()[1:]
        y_numbers = self.get_y_axis().get_tick_range()[1:]
        y_numbers = [complex(0, y) for y in y_numbers if y != 0]
        return [*x_numbers, *y_numbers]

    def add_coordinate_labels(
        self,
        numbers: list[complex] | None = None,
        skip_first: bool = True,
        font_size: FontSize = 36,
        **kwargs
    ) -> Self:
        if numbers is None:
            numbers = self.get_default_coordinate_values(skip_first)

        self.coordinate_labels = VGroup()
        for number in numbers:
            z = complex(number)
            if abs(z.imag) > abs(z.real):
                axis = self.get_y_axis()
                value = z.imag
                kwargs["unit_tex"] = "i"
            else:
                axis = self.get_x_axis()
                value = z.real
            number_mob = axis.get_number_mobject(value, font_size=font_size, **kwargs)
            self.coordinate_labels.add(number_mob)
        # Confirm they can be safely drawn together
        self.coordinate_labels.draw_fills_together_if_disjoint()
        self.add(self.coordinate_labels)
        return self


    async def add_coordinate_labels_async(
        self,
        numbers: list[complex] | None = None,
        skip_first: bool = True,
        font_size: FontSize = 36,
        **kwargs
    ) -> Self:
        """Browser-safe ComplexPlane coordinate labels."""
        if numbers is None:
            numbers = self.get_default_coordinate_values(skip_first)
        self.coordinate_labels = VGroup()
        for number in numbers:
            z = complex(number)
            if abs(z.imag) > abs(z.real):
                axis = self.get_y_axis()
                value = z.imag
                kwargs["unit_tex"] = "i"
            else:
                axis = self.get_x_axis()
                value = z.real
            number_mob = await axis.get_number_mobject_async(value, font_size=font_size, **kwargs)
            self.coordinate_labels.add(number_mob)
        self.coordinate_labels.draw_fills_together_if_disjoint()
        self.add(self.coordinate_labels)
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 2V22M2 3H22" stroke="#29ABCA" stroke-width="0.9" stroke-opacity="0.85"/>'
        '<path d="M7.5 2V22M2 7.5H22" stroke="#29ABCA" stroke-width="0.9" stroke-opacity="0.85"/>'
        '<path d="M16.5 2V22M2 16.5H22" stroke="#29ABCA" stroke-width="0.9" stroke-opacity="0.85"/>'
        '<path d="M21 2V22M2 21H22" stroke="#29ABCA" stroke-width="0.9" stroke-opacity="0.85"/>'
        '<path d="M12 2V22M2 12H22" stroke="#FFFFFF" stroke-width="1.3"/>'
        '<circle cx="16.5" cy="7.5" r="2" fill="#FFFF00"/>'
        '</svg>'
    )
