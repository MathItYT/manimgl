from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Axes & Graphs'

import itertools as it

import numpy as np
from scipy.integrate import solve_ivp

from manimlib.constants import FRAME_HEIGHT, FRAME_WIDTH
from manimlib.constants import DEFAULT_MOBJECT_COLOR
from manimlib.animation.indication import VShowPassingFlash
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.utils.bezier import interpolate
from manimlib.utils.bezier import inverse_interpolate
from manimlib.utils.color import get_colormap_list
from manimlib.utils.color import get_color_map
from manimlib.utils.iterables import cartesian_product
from manimlib.utils.rate_functions import linear
from manimlib.utils.space_ops import get_norm
from manimlib.typing import UnsignedFloat, UnsignedInt

from typing import TYPE_CHECKING
from manimlib.typing import Annotated, Kwargs

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import Opacity, StrokeWidth
    from typing import Callable, Iterable, Sequence, TypeVar, Tuple, Optional
    from manimlib.typing import ManimColor, Vect3, VectN, VectArray, Vect3Array, Vect4Array

    from manimlib.mobject.coordinate_systems import CoordinateSystem
    from manimlib.mobject.mobject import Mobject

    T = TypeVar("T")


#### Delete these two ###
def get_vectorized_rgb_gradient_function(
    min_value: T,
    max_value: T,
    color_map: str
) -> Callable[[VectN], Vect3Array]:
    rgbs = np.array(get_colormap_list(color_map))

    def func(values):
        alphas = inverse_interpolate(
            min_value, max_value, np.array(values)
        )
        alphas = np.clip(alphas, 0, 1)
        scaled_alphas = alphas * (len(rgbs) - 1)
        indices = scaled_alphas.astype(int)
        next_indices = np.clip(indices + 1, 0, len(rgbs) - 1)
        inter_alphas = scaled_alphas % 1
        inter_alphas = inter_alphas.repeat(3).reshape((len(indices), 3))
        result = interpolate(rgbs[indices], rgbs[next_indices], inter_alphas)
        return result

    return func


def get_rgb_gradient_function(
    min_value: T,
    max_value: T,
    color_map: str
) -> Callable[[float], Vect3]:
    vectorized_func = get_vectorized_rgb_gradient_function(min_value, max_value, color_map)
    return lambda value: vectorized_func(np.array([value]))[0]
####


def ode_solution_points(function, state0, time, dt=0.01):
    solution = solve_ivp(
        lambda t, state: function(state),
        t_span=(0, time),
        y0=state0,
        t_eval=np.arange(0, time, dt)
    )
    return solution.y.T


def move_along_vector_field(
    mobject: Mobject,
    func: Callable[[Vect3], Vect3]
) -> Mobject:
    mobject.add_updater(
        lambda m, dt: m.shift(
            func(m.get_center()) * dt
        )
    )
    return mobject


def move_submobjects_along_vector_field(
    mobject: Mobject,
    func: Callable[[Vect3], Vect3]
) -> Mobject:
    def apply_nudge(mob, dt):
        for submob in mob:
            x, y = submob.get_center()[:2]
            if abs(x) < FRAME_WIDTH and abs(y) < FRAME_HEIGHT:
                submob.shift(func(submob.get_center()) * dt)

    mobject.add_updater(apply_nudge)
    return mobject


def move_points_along_vector_field(
    mobject: Mobject,
    func: Callable[[float, float], Iterable[float]],
    coordinate_system: CoordinateSystem
) -> Mobject:
    cs = coordinate_system
    origin = cs.get_origin()

    def apply_nudge(mob, dt):
        mob.apply_function(
            lambda p: p + (cs.c2p(*func(*cs.p2c(p))) - origin) * dt
        )
    mobject.add_updater(apply_nudge)
    return mobject


def get_sample_coords(
    coordinate_system: Annotated[CoordinateSystem, Example("NumberPlane()")],
    density: float = 1.0
) -> it.product[tuple[Vect3, ...]]:
    ranges = []
    for range_args in coordinate_system.get_all_ranges():
        _min, _max, step = range_args
        step /= density
        ranges.append(np.arange(_min, _max + step, step))
    return np.array(list(it.product(*ranges)))


def vectorize(pointwise_function: Callable[[Tuple], Tuple]):
    def v_func(coords_array: VectArray) -> VectArray:
        return np.array([pointwise_function(*coords) for coords in coords_array])

    return v_func


# Mobjects


class VectorField(VMobject):
    def __init__(
        self,
        # Vectorized function: Takes in an array of coordinates, returns an array of outputs.
        func: Annotated[Callable[[VectArray], VectArray], Example('lambda c: np.array([-c[:, 1], c[:, 0]]).T')],
        # Typically a set of Axes or NumberPlane
        coordinate_system: Annotated[CoordinateSystem, Example("NumberPlane()")],
        sample_coords: Optional[VectArray] = None,
        density: float = 2.0,
        magnitude_range: Optional[Tuple[float, float]] = None,
        color: Optional[ManimColor] = None,
        color_map_name: Optional[str] = "3b1b_colormap",
        color_map: Optional[Callable[[Sequence[float]], Vect4Array]] = None,
        stroke_opacity: Opacity = 1.0,
        stroke_width: StrokeWidth = 3,
        tip_width_ratio: float = 4,
        tip_len_to_width: UnsignedFloat = 0.01,
        max_vect_len: float | None = None,
        max_vect_len_to_step_size: UnsignedFloat = 0.8,
        flat_stroke: bool = False,
        norm_to_opacity_func=None,  # TODO, check on this
        **kwargs
    ):
        self.func = func
        self.coordinate_system = coordinate_system
        self.stroke_width = stroke_width
        self.tip_width_ratio = tip_width_ratio
        self.tip_len_to_width = tip_len_to_width
        self.norm_to_opacity_func = norm_to_opacity_func

        # Search for sample_points
        if sample_coords is not None:
            self.sample_coords = sample_coords
        else:
            self.sample_coords = get_sample_coords(coordinate_system, density)
        self.update_sample_points()

        if max_vect_len is None:
            step_size = get_norm(self.sample_points[1] - self.sample_points[0])
            self.max_displayed_vect_len = max_vect_len_to_step_size * step_size
        else:
            self.max_displayed_vect_len = max_vect_len * coordinate_system.x_axis.get_unit_size()

        # Prepare the color map
        if magnitude_range is None:
            max_value = max(map(get_norm, func(self.sample_coords)))
            magnitude_range = (0, max_value)

        self.magnitude_range = magnitude_range

        if color is not None:
            self.color_map = None
        else:
            self.color_map = color_map or get_color_map(color_map_name)

        self.init_base_stroke_width_array(len(self.sample_coords))

        super().__init__(
            stroke_opacity=stroke_opacity,
            flat_stroke=flat_stroke,
            **kwargs
        )
        self.set_stroke(color, stroke_width)
        self.update_vectors()

    def init_points(self):
        n_samples = len(self.sample_coords)
        self.set_points(np.zeros((8 * n_samples - 1, 3)))

    def get_sample_points(
        self,
        center: np.ndarray,
        width: UnsignedFloat,
        height: UnsignedFloat,
        depth: UnsignedFloat,
        x_density: float,
        y_density: float,
        z_density: float
    ) -> np.ndarray:
        to_corner = np.array([width / 2, height / 2, depth / 2])
        spacings = 1.0 / np.array([x_density, y_density, z_density])
        to_corner = spacings * (to_corner / spacings).astype(int)
        lower_corner = center - to_corner
        upper_corner = center + to_corner + spacings
        return cartesian_product(*(
            np.arange(low, high, space)
            for low, high, space in zip(lower_corner, upper_corner, spacings)
        ))

    def init_base_stroke_width_array(self, n_sample_points):
        arr = np.ones(8 * n_sample_points - 1)
        arr[4::8] = self.tip_width_ratio
        arr[5::8] = self.tip_width_ratio * 0.5
        arr[6::8] = 0
        arr[7::8] = 0
        self.base_stroke_width_array = arr

    def set_sample_coords(self, sample_coords: VectArray):
        self.sample_coords = sample_coords
        return self

    def set_stroke(self, color=None, width=None, opacity=None, behind=None, flat=None, recurse=True):
        super().set_stroke(color, None, opacity, behind, flat, recurse)
        if width is not None:
            self.set_stroke_width(float(width))
        return self

    def set_stroke_width(self, width: UnsignedFloat):
        if self.get_num_points() > 0:
            self.data['stroke_width'] = width * self.base_stroke_width_array[:, np.newaxis]
            self.stroke_width = width
        return self

    def update_sample_points(self):
        self.sample_points = self.coordinate_system.c2p(*self.sample_coords.T)

    def update_vectors(self):
        tip_width = self.tip_width_ratio * self.stroke_width
        tip_len = self.tip_len_to_width * tip_width

        # Outputs in the coordinate system
        outputs = self.func(self.sample_coords)
        output_norms = np.linalg.norm(outputs, axis=1)[:, np.newaxis]

        # Corresponding vector values in global coordinates
        out_vects = self.coordinate_system.c2p(*outputs.T) - self.coordinate_system.get_origin()
        out_vect_norms = np.linalg.norm(out_vects, axis=1)[:, np.newaxis]
        unit_outputs = np.zeros_like(out_vects)
        np.true_divide(out_vects, out_vect_norms, out=unit_outputs, where=(out_vect_norms > 0))

        # How long should the arrows be drawn, in global coordinates
        max_len = self.max_displayed_vect_len
        if max_len < np.inf:
            drawn_norms = max_len * np.tanh(out_vect_norms / max_len)
        else:
            drawn_norms = out_vect_norms

        # What's the distance from the base of an arrow to
        # the base of its head?
        dist_to_head_base = np.clip(drawn_norms - tip_len, 0, np.inf)  # Mixing units!

        # Everything below writes through views onto the data rather than replacing fields
        with self.data.being_written():
            # Set all points
            points = self.get_points()
            points[0::8] = self.sample_points
            points[2::8] = self.sample_points + dist_to_head_base * unit_outputs
            points[4::8] = points[2::8]
            points[6::8] = self.sample_points + drawn_norms * unit_outputs
            for i in (1, 3, 5):
                points[i::8] = 0.5 * (points[i - 1::8] + points[i + 1::8])
            points[7::8] = points[6:-1:8]

            # Adjust stroke widths
            width_arr = self.stroke_width * self.base_stroke_width_array
            width_scalars = np.clip(drawn_norms / tip_len, 0, 1)
            width_scalars = np.repeat(width_scalars, 8)[:-1]
            self.get_stroke_widths()[:] = width_scalars * width_arr

            # Potentially adjust opacity and color
            if self.color_map is not None:
                self.get_stroke_colors()  # Ensures the array is updated to appropriate length
                low, high = self.magnitude_range
                self.data['stroke_rgba'][:, :3] = self.color_map(
                    inverse_interpolate(low, high, np.repeat(output_norms, 8)[:-1])
                )[:, :3]

            if self.norm_to_opacity_func is not None:
                self.get_stroke_opacities()[:] = self.norm_to_opacity_func(
                    np.repeat(output_norms, 8)[:-1]
                )
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M20 13.2L18.1 16.4" stroke="#FC6255" stroke-width="1.5" stroke-linecap="round"/>'
        '<path d="M17 18.3L16.8 15.7L19.4 17.2Z" fill="#FC6255"/>'
        '<path d="M15 19.5L11.2 19.5" stroke="#FC6255" stroke-width="1.5" stroke-linecap="round"/>'
        '<path d="M9 19.5L11.2 18L11.2 21Z" fill="#FC6255"/>'
        '<path d="M7 18.3L5.1 15.1" stroke="#FC6255" stroke-width="1.5" stroke-linecap="round"/>'
        '<path d="M4 13.2L6.4 14.3L3.8 15.8Z" fill="#FC6255"/>'
        '<path d="M4 10.8L5.9 7.6" stroke="#FC6255" stroke-width="1.5" stroke-linecap="round"/>'
        '<path d="M7 5.7L7.2 8.3L4.6 6.8Z" fill="#FC6255"/>'
        '<path d="M9 4.5L12.8 4.5" stroke="#FC6255" stroke-width="1.5" stroke-linecap="round"/>'
        '<path d="M15 4.5L12.8 6L12.8 3Z" fill="#FC6255"/>'
        '<path d="M17 5.7L18.9 8.9" stroke="#FC6255" stroke-width="1.5" stroke-linecap="round"/>'
        '<path d="M20 10.8L17.6 9.7L20.2 8.2Z" fill="#FC6255"/>'
        '<path d="M10.5 12L11.3 12" stroke="#58C4DD" stroke-width="1.2" stroke-linecap="round"/>'
        '<path d="M13.5 12L11.3 13.5L11.3 10.5Z" fill="#58C4DD"/>'
        '</svg>'
    )


class TimeVaryingVectorField(VectorField):
    def __init__(
        self,
        # Takes in an array of points and a float for time
        time_func: Annotated[Callable[[VectArray, float], VectArray], Example('lambda c, t: np.array([-c[:, 1], c[:, 0]]).T * np.cos(t)')],
        coordinate_system: Annotated[CoordinateSystem, Example("NumberPlane()")],
        **kwargs
    ):
        self.time = 0

        def func(coords):
            return time_func(coords, self.time)

        super().__init__(func, coordinate_system, **kwargs)
        self.add_updater(lambda m, dt: m.increment_time(dt))
        self.always.update_vectors()

    def increment_time(self, dt):
        self.time += dt

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.5 5L5.3 5" stroke="#58C4DD" stroke-width="1.1" stroke-linecap="round"/>'
        '<path d="M7.5 5L5.3 6.5L5.3 3.5Z" fill="#58C4DD"/>'
        '<path d="M10 3.9L13 5.2" stroke="#FFFF00" stroke-width="1.1" stroke-linecap="round"/>'
        '<path d="M15 6.1L12.4 6.6L13.6 3.8Z" fill="#FFFF00"/>'
        '<path d="M17.5 4.6L20.3 5" stroke="#FC6255" stroke-width="1.1" stroke-linecap="round"/>'
        '<path d="M22.5 5.4L20.1 6.5L20.5 3.6Z" fill="#FC6255"/>'
        '<path d="M2.5 11L5.5 12.2" stroke="#FFFF00" stroke-width="1.1" stroke-linecap="round"/>'
        '<path d="M7.5 13L4.9 13.6L6 10.8Z" fill="#FFFF00"/>'
        '<path d="M10 11.3L12.9 12.1" stroke="#FC6255" stroke-width="1.1" stroke-linecap="round"/>'
        '<path d="M15 12.7L12.5 13.5L13.3 10.6Z" fill="#FC6255"/>'
        '<path d="M17.5 12.8L20.4 11.9" stroke="#58C4DD" stroke-width="1.1" stroke-linecap="round"/>'
        '<path d="M22.5 11.2L20.8 13.3L20 10.4Z" fill="#58C4DD"/>'
        '<path d="M2.5 18.1L5.4 19.2" stroke="#FC6255" stroke-width="1.1" stroke-linecap="round"/>'
        '<path d="M7.5 19.9L4.9 20.6L5.9 17.7Z" fill="#FC6255"/>'
        '<path d="M10 19.5L12.8 18.9" stroke="#58C4DD" stroke-width="1.1" stroke-linecap="round"/>'
        '<path d="M15 18.5L13.1 20.4L12.6 17.5Z" fill="#58C4DD"/>'
        '<path d="M17.5 20.1L20.5 18.8" stroke="#FFFF00" stroke-width="1.1" stroke-linecap="round"/>'
        '<path d="M22.5 17.9L21.1 20.2L19.9 17.4Z" fill="#FFFF00"/>'
        '</svg>'
    )


class StreamLines(VGroup):
    # Drawn 24px wide in the editor's shelf: a few wavy streams read there, rings around a
    # center over the whole plane do not
    editor_thumbnail_args = ('lambda c: np.array([1, 0.6 * np.sin(1.5 * c[0])])', 'NumberPlane(x_range=(-3, 3), y_range=(-2, 2))')
    editor_thumbnail_kwargs = {"density": "0.6", "stroke_width": "2"}

    def __init__(
        self,
        func: Annotated[Callable[[VectArray], VectArray], Example('lambda c: np.array([-c[1], c[0]])')],
        coordinate_system: Annotated[CoordinateSystem, Example("NumberPlane()")],
        density: float = 1.0,
        n_repeats: UnsignedInt = 1,
        noise_factor: float | None = None,
        # Config for drawing lines
        solution_time: float = 3,
        dt: float = 0.05,
        arc_len: float = 3,
        max_time_steps: int = 200,
        n_samples_per_line: UnsignedInt = 10,
        cutoff_norm: float = 15,
        # Style info
        stroke_width: StrokeWidth = 1.0,
        stroke_color: ManimColor = DEFAULT_MOBJECT_COLOR,
        stroke_opacity: Opacity = 1,
        color_by_magnitude: bool = True,
        magnitude_range: Tuple[float, float] = (0, 2.0),
        taper_stroke_width: bool = False,
        color_map: str = "3b1b_colormap",
        **kwargs
    ):
        super().__init__(**kwargs)
        self.func = func
        self.coordinate_system = coordinate_system
        self.density = density
        self.n_repeats = n_repeats
        self.noise_factor = noise_factor
        self.solution_time = solution_time
        self.dt = dt
        self.arc_len = arc_len
        self.max_time_steps = max_time_steps
        self.n_samples_per_line = n_samples_per_line
        self.cutoff_norm = cutoff_norm
        self.stroke_width = stroke_width
        self.stroke_color = stroke_color
        self.stroke_opacity = stroke_opacity
        self.color_by_magnitude = color_by_magnitude
        self.magnitude_range = magnitude_range
        self.taper_stroke_width = taper_stroke_width
        self.color_map = color_map

        self.draw_lines()
        self.init_style()

    def point_func(self, points: Vect3Array) -> Vect3:
        in_coords = np.array(self.coordinate_system.p2c(points)).T
        out_coords = self.func(in_coords)
        origin = self.coordinate_system.get_origin()
        return self.coordinate_system.c2p(*out_coords.T) - origin

    def draw_lines(self) -> None:
        lines = []

        # Todo, it feels like coordinate system should just have
        # the ODE solver built into it, no?
        lines = []
        for coords in self.get_sample_coords():
            solution_coords = ode_solution_points(self.func, coords, self.solution_time, self.dt)
            line = VMobject()
            line.set_points_smoothly(self.coordinate_system.c2p(*solution_coords.T))
            # TODO, account for arc length somehow?
            line.virtual_time = self.solution_time
            lines.append(line)
        self.set_submobjects(lines)

    def get_sample_coords(self):
        cs = self.coordinate_system
        sample_coords = get_sample_coords(cs, self.density)

        noise_factor = self.noise_factor
        if noise_factor is None:
            noise_factor = (cs.x_axis.get_unit_size() / self.density) * 0.5

        return np.array([
            coords + noise_factor * np.random.random(coords.shape)
            for n in range(self.n_repeats)
            for coords in sample_coords
        ])

    def init_style(self) -> None:
        if self.color_by_magnitude:
            values_to_rgbs = get_vectorized_rgb_gradient_function(
                *self.magnitude_range, self.color_map,
            )
            cs = self.coordinate_system
            for line in self.submobjects:
                norms = [
                    get_norm(self.func(cs.p2c(point)))
                    for point in line.get_points()
                ]
                rgbs = values_to_rgbs(norms)
                rgbas = np.zeros((len(rgbs), 4))
                rgbas[:, :3] = rgbs
                rgbas[:, 3] = self.stroke_opacity
                line.set_rgba_array(rgbas, "stroke_rgba")
        else:
            self.set_stroke(self.stroke_color, opacity=self.stroke_opacity)

        if self.taper_stroke_width:
            width = [0, self.stroke_width, 0]
        else:
            width = self.stroke_width
        self.set_stroke(width=width)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 17.4L2.8 17.0L3.6 16.7L4.5 16.8L5.2 17.2L6.1 17.7L6.9 18.1L7.8 18.3" fill="none" stroke="#DFEF1B" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.2 12.8L4.0 12.7L4.8 12.9L5.6 13.4L6.4 13.9L7.3 14.2L8.1 14.3L9.0 14.0" fill="none" stroke="#C7E32E" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.1 10.0L2.9 9.6L3.7 9.4L4.6 9.6L5.4 10.0L6.3 10.5L7.0 10.9L7.9 11.0" fill="none" stroke="#DDEE1C" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.1 7.3L3.9 7.2L4.6 7.4L5.5 7.8L6.3 8.3L7.2 8.7L8.0 8.8L8.9 8.6" fill="none" stroke="#C9E42C" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.0 17.1L6.8 17.5L7.6 17.8L8.5 17.7L9.3 17.4L10.1 16.9L10.9 16.5L11.8 16.2" fill="none" stroke="#DFEF1A" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5.9 14.3L6.7 14.8L7.4 15.0L8.3 15.0L9.1 14.8L10.0 14.3L10.8 13.8L11.7 13.5" fill="none" stroke="#E0EF1A" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5.8 10.4L6.6 10.9L7.3 11.2L8.2 11.2L9.0 11.0L9.9 10.5L10.7 10.1L11.6 9.7" fill="none" stroke="#E0EF1A" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.4 7.4L7.1 7.8L7.9 7.9L8.8 7.7L9.6 7.3L10.5 6.8L11.3 6.5L12.2 6.3" fill="none" stroke="#DCED1D" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.0 16.9L9.8 16.5L10.6 16.0L11.5 15.7L12.3 15.6L13.2 15.9L13.9 16.3L14.8 16.8" fill="none" stroke="#D3E924" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.2 12.9L10.0 12.5L10.8 12.0L11.6 11.7L12.4 11.8L13.3 12.1L14.1 12.5L15.0 13.0" fill="none" stroke="#D7EB21" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.0 10.4L9.8 10.0L10.6 9.5L11.5 9.2L12.3 9.1L13.2 9.4L14.0 9.8L14.8 10.3" fill="none" stroke="#D4E924" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.7 6.2L10.5 5.8L11.3 5.4L12.2 5.3L13.0 5.5L13.9 6.0L14.6 6.4L15.5 6.8" fill="none" stroke="#DFEF1A" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.2 17.4L14.0 17.8L14.7 18.3L15.6 18.6L16.4 18.7L17.3 18.4L18.1 18.0L19.0 17.4" fill="none" stroke="#D4EA24" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.7 13.4L13.5 13.7L14.3 14.2L15.1 14.6L15.9 14.8L16.8 14.7L17.6 14.4L18.5 13.9" fill="none" stroke="#C9E42D" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.4 11.0L14.2 11.5L14.9 11.9L15.8 12.2L16.6 12.2L17.5 11.8L18.3 11.4L19.2 10.9" fill="none" stroke="#D8EC20" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.6 6.8L13.4 7.1L14.2 7.5L15.1 8.0L15.9 8.2L16.7 8.2L17.5 7.9L18.4 7.3" fill="none" stroke="#C8E32E" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.0 16.7L16.8 16.6L17.6 16.3L18.5 15.7L19.3 15.3L20.2 15.1L21.0 15.3L21.8 15.7" fill="none" stroke="#C1E033" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.2 13.5L17.0 13.3L17.8 12.9L18.7 12.4L19.4 12.0L20.3 11.9L21.1 12.0L22.0 12.5" fill="none" stroke="#C1E033" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.1 10.7L15.9 10.9L16.7 10.8L17.6 10.5L18.4 10.0L19.2 9.5L20.0 9.3L20.9 9.4" fill="none" stroke="#D1E826" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.0 7.8L16.8 7.7L17.6 7.4L18.5 6.9L19.2 6.5L20.1 6.2L20.9 6.3L21.8 6.7" fill="none" stroke="#C1E033" stroke-opacity="1.00" stroke-width="0.66" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class AnimatedStreamLines(VGroup):
    # Drawn 24px wide in the editor's shelf, as StreamLines is
    editor_thumbnail_args = ('StreamLines(lambda c: np.array([1, 0.6 * np.sin(1.5 * c[0])]), NumberPlane(x_range=(-3, 3), y_range=(-2, 2)), density=0.6, stroke_width=2)',)

    def __init__(
        self,
        stream_lines: StreamLines,
        lag_range: float = 4,
        rate_multiple: float = 1.0,
        line_anim_config: Annotated[dict, Kwargs("manimlib.animation.indication.VShowPassingFlash", exclude=('vmobject', 'run_time'))] = dict(
            rate_func=linear,
            time_width=1.0,
        ),
        **kwargs
    ):
        super().__init__(**kwargs)
        self.stream_lines = stream_lines

        for line in stream_lines:
            line.anim = VShowPassingFlash(
                line,
                run_time=line.virtual_time / rate_multiple,
                **line_anim_config,
            )
            line.anim.begin()
            line.time = -lag_range * np.random.random()
            self.add(line.anim.mobject)

        self.add_updater(lambda m, dt: m.update(dt))

    def update(self, dt: float = 0, recurse: bool = True, frame_rate: float | None = None):
        stream_lines = self.stream_lines
        for line in stream_lines:
            line.time += dt
            adjusted_time = max(line.time, 0) % line.anim.run_time
            line.anim.update(adjusted_time / line.anim.run_time)
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.9 17.2L3.7 17.1L4.5 17.2L5.4 17.6L6.2 18.1L7.0 18.5L7.8 18.6L8.7 18.5" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.2 13.9L2.9 13.5L3.7 13.4L4.6 13.6L5.4 14.0L6.3 14.5L7.1 14.8L8.0 15.0" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.3 10.5L4.1 10.5L4.9 10.8L5.8 11.3L6.6 11.7L7.5 12.0L8.2 12.0L9.1 11.7" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.0 6.3L2.8 5.9L3.6 5.7L4.5 5.9L5.2 6.2L6.1 6.7L6.9 7.1L7.8 7.3" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.6 16.7L7.3 17.0L8.1 17.0L9.0 16.7L9.8 16.3L10.7 15.8L11.5 15.5L12.3 15.5" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.0 13.2L6.8 13.6L7.6 13.8L8.5 13.7L9.3 13.4L10.1 12.9L10.9 12.5L11.8 12.2" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.6 9.4L7.4 9.7L8.1 9.7L9.0 9.4L9.8 9.0L10.7 8.5L11.5 8.2L12.4 8.2" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.3 6.4L7.1 6.8L7.8 6.9L8.7 6.7L9.5 6.3L10.4 5.8L11.2 5.5L12.1 5.4" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.0 16.8L9.8 16.3L10.6 15.9L11.5 15.5L12.2 15.5L13.1 15.8L13.9 16.2L14.8 16.7" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.8 13.3L10.6 12.8L11.4 12.5L12.3 12.5L13.1 12.8L14.0 13.2L14.7 13.7L15.6 14.0" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.4 9.9L10.2 9.5L11.0 9.1L11.9 8.9L12.7 9.0L13.6 9.4L14.3 9.8L15.2 10.3" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.0 7.5L9.8 7.1L10.6 6.6L11.5 6.3L12.3 6.3L13.2 6.6L14.0 7.0L14.8 7.5" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.4 16.9L13.2 17.2L14.0 17.6L14.9 18.1L15.7 18.3L16.6 18.3L17.3 18.0L18.2 17.5" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.2 13.0L14.0 13.4L14.8 13.9L15.7 14.2L16.5 14.2L17.3 13.9L18.1 13.4L19.0 12.9" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.9 9.5L12.7 9.6L13.5 10.0L14.4 10.5L15.2 10.9L16.1 11.1L16.8 10.9L17.7 10.5" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.9 6.5L13.7 6.9L14.4 7.3L15.3 7.7L16.1 7.8L17.0 7.6L17.8 7.3L18.7 6.7" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.2 16.3L17.0 16.2L17.8 15.8L18.7 15.2L19.4 14.9L20.3 14.8L21.1 15.0L22.0 15.4" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.5 12.8L16.3 12.9L17.1 12.6L18.0 12.2L18.8 11.7L19.7 11.4L20.4 11.3L21.3 11.6" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.7 10.9L16.4 10.9L17.2 10.7L18.1 10.2L18.9 9.7L19.8 9.4L20.6 9.4L21.5 9.7" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.9 7.1L16.7 7.0L17.5 6.7L18.4 6.2L19.2 5.8L20.1 5.6L20.9 5.7L21.7 6.1" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
