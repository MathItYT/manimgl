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
        '<polygon points="2,8 2,17 2,17 2,17 3,17 4,17 4,17 5,17 6,17 6,17 22,17 22,17 22,16 22,7 22,7 22,7 21,7 20,7 20,7 19,7 18,7 18,7 2,7 2,7" fill="#FC6255" fill-opacity="0.70" stroke="#FC6255" stroke-width="0.8"/>'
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
        '<polygon points="2,8 2,17 2,17 2,17 3,17 4,17 4,17 5,17 6,17 6,17 22,17 22,17 22,16 22,7 22,7 22,7 21,7 20,7 20,7 19,7 18,7 18,7 2,7 2,7" fill="#FC6255" fill-opacity="0.70" stroke="#FC6255" stroke-width="0.8"/>'
        '</svg>'
    )


class StreamLines(VGroup):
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
        '<path d="M3 16Q3 17 3 17Q3 17 3 17Q4 17 4 18Q4 18 4 18Q4 18 4 18Q4 19 5 19Q5 19 5 19Q5 19 5 20Q6 20 6 20Q6 20 6 20Q6 20 7 20Q7 21 7 21Q7 21 7 21Q8 21 8 21Q8 21 8 21Q9 21 9 22Q9 22 9 22Q10 22 10 22Q10 22 10 22Q11 22 11 22Q11 22 11 22Q12 22 12 22Q12 22 12 22Q13 22 13 22Q13 22 13 22Q14 22 14 22Q14 22 14 22Q15 22 15 22Q15 22 15 21Q16 21 16 21Q16 21 16 21Q16 21 17 21Q17 21 17 21Q17 20 18 20Q18 20 18 20Q18 20 18 20Q19 20 19 19Q19 19 19 19Q19 19 19 19Q20 18 20 18Q20 18 20 18Q20 18 20 17Q20 17 21 17Q21 17 21 17Q21 16 21 16Q21 16 21 16Q21 15 21 15Q22 15 22 15Q22 15 22 14Q22 14 22 14Q22 14 22 13Q22 13 22 13Q22 13 22 12Q22 12 22 12Q22 12 22 11Q22 11 22 11Q22 11 22 10Q22 10 22 10Q22 10 22 9" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3 8Q3 8 3 8Q3 9 2 9Q2 9 2 9Q2 10 2 10Q2 10 2 10Q2 11 2 11Q2 11 2 11Q2 12 2 12Q2 12 2 12Q2 13 2 13Q2 13 2 13Q2 14 2 14Q2 14 2 14Q2 15 2 15Q3 15 3 15Q3 16 3 16Q3 16 3 16Q3 16 3 17Q3 17 3 17Q4 17 4 17Q4 18 4 18Q4 18 4 18Q4 18 5 19Q5 19 5 19Q5 19 5 19Q6 20 6 20Q6 20 6 20Q6 20 7 20Q7 20 7 21Q7 21 7 21Q8 21 8 21Q8 21 8 21Q8 21 9 21Q9 21 9 21Q9 22 10 22Q10 22 10 22Q10 22 11 22Q11 22 11 22Q11 22 12 22Q12 22 12 22Q12 22 13 22Q13 22 13 22Q13 22 14 22Q14 22 14 22Q14 22 15 22Q15 21 15 21Q15 21 16 21Q16 21 16 21Q16 21 16 21Q17 21 17 21Q17 20 17 20Q18 20 18 20Q18 20 18 20Q18 20 18 19Q19 19 19 19Q19 19 19 19Q19 19 20 18Q20 18 20 18Q20 18 20 18" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4 10Q4 11 4 11Q4 11 3 11Q3 12 3 12Q3 12 3 12Q3 12 3 13Q3 13 4 13Q4 13 4 13Q4 14 4 14Q4 14 4 14Q4 14 4 15Q4 15 4 15Q4 15 4 15Q4 16 4 16Q4 16 5 16Q5 16 5 17Q5 17 5 17Q5 17 5 17Q5 17 6 18Q6 18 6 18Q6 18 6 18Q6 18 6 18Q7 19 7 19Q7 19 7 19Q7 19 8 19Q8 19 8 19Q8 20 8 20Q8 20 9 20Q9 20 9 20Q9 20 9 20Q10 20 10 20Q10 20 10 20Q10 20 11 20Q11 20 11 20Q11 20 12 20Q12 20 12 20Q12 20 12 20Q13 20 13 20Q13 20 13 20Q13 20 14 20Q14 20 14 20Q14 20 14 20Q15 20 15 20Q15 20 15 20Q15 20 16 20Q16 19 16 19Q16 19 16 19Q17 19 17 19Q17 19 17 19Q17 19 17 18Q18 18 18 18Q18 18 18 18Q18 18 18 18Q18 17 19 17Q19 17 19 17Q19 17 19 17Q19 16 19 16Q19 16 20 16Q20 16 20 15Q20 15 20 15" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5 13Q5 13 5 13Q5 13 5 13Q5 13 5 14Q5 14 5 14Q5 14 6 14Q6 14 6 15Q6 15 6 15Q6 15 6 15Q6 15 6 15Q6 16 6 16Q6 16 6 16Q7 16 7 16Q7 16 7 17Q7 17 7 17Q7 17 7 17Q8 17 8 17Q8 17 8 17Q8 18 8 18Q8 18 9 18Q9 18 9 18Q9 18 9 18Q9 18 9 18Q10 18 10 18Q10 18 10 19Q10 19 10 19Q11 19 11 19Q11 19 11 19Q11 19 11 19Q12 19 12 19Q12 19 12 19Q12 19 12 19Q13 19 13 19Q13 19 13 19Q13 19 13 19Q14 19 14 19Q14 18 14 18Q14 18 14 18Q15 18 15 18Q15 18 15 18Q15 18 15 18Q16 18 16 18Q16 18 16 18Q16 17 16 17Q16 17 16 17Q17 17 17 17Q17 17 17 17Q17 16 17 16Q17 16 17 16Q17 16 18 16Q18 16 18 16Q18 15 18 15Q18 15 18 15Q18 15 18 15Q18 14 18 14Q18 14 18 14Q19 14 19 14Q19 13 19 13Q19 13 19 13Q19 13 19 13" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6 15Q7 15 7 15Q7 15 7 16Q7 16 7 16Q7 16 7 16Q7 16 7 16Q8 16 8 16Q8 17 8 17Q8 17 8 17Q8 17 8 17Q8 17 9 17Q9 17 9 17Q9 17 9 18Q9 18 9 18Q10 18 10 18Q10 18 10 18Q10 18 10 18Q10 18 11 18Q11 18 11 18Q11 18 11 18Q11 18 12 18Q12 18 12 18Q12 18 12 18Q12 18 12 18Q13 18 13 18Q13 18 13 18Q13 18 13 18Q14 18 14 18Q14 18 14 18Q14 18 14 18Q14 18 15 18Q15 18 15 17Q15 17 15 17Q15 17 15 17Q16 17 16 17Q16 17 16 17Q16 17 16 17Q16 16 16 16Q16 16 17 16Q17 16 17 16Q17 16 17 16Q17 16 17 15Q17 15 17 15Q17 15 17 15Q18 15 18 15Q18 14 18 14Q18 14 18 14Q18 14 18 14Q18 14 18 13Q18 13 18 13Q18 13 18 13Q18 13 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 11 18 11Q18 11 18 11Q18 11 18 11Q18 10 18 10Q18 10 18 10" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6 7Q6 7 6 7Q6 7 6 7Q6 7 6 8Q6 8 5 8Q5 8 5 8Q5 8 5 9Q5 9 5 9Q5 9 5 9Q5 9 5 10Q5 10 5 10Q5 10 4 10Q4 11 4 11Q4 11 4 11Q4 11 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 13Q4 13 4 13Q4 13 4 13Q4 14 5 14Q5 14 5 14Q5 14 5 15Q5 15 5 15Q5 15 5 15Q5 15 5 16Q5 16 5 16Q6 16 6 16Q6 16 6 17Q6 17 6 17Q6 17 6 17Q6 17 7 17Q7 18 7 18Q7 18 7 18Q7 18 7 18Q8 18 8 18Q8 18 8 19Q8 19 8 19Q9 19 9 19Q9 19 9 19Q9 19 9 19Q10 19 10 19Q10 19 10 19Q10 19 11 19Q11 19 11 20Q11 20 11 20Q12 20 12 20Q12 20 12 20Q12 20 12 20Q13 20 13 20Q13 20 13 19Q13 19 14 19Q14 19 14 19Q14 19 14 19Q15 19 15 19Q15 19 15 19Q15 19 15 19Q16 19 16 19Q16 18 16 18Q16 18 16 18" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7 9Q7 9 7 9Q7 9 7 9Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 11Q6 11 6 11Q6 11 6 11Q6 11 6 11Q6 11 6 12Q6 12 6 12Q6 12 6 12Q6 12 6 12Q6 13 6 13Q6 13 6 13Q6 13 7 13Q7 13 7 14Q7 14 7 14Q7 14 7 14Q7 14 7 14Q7 14 7 15Q7 15 7 15Q7 15 7 15Q7 15 7 15Q8 15 8 16Q8 16 8 16Q8 16 8 16Q8 16 8 16Q8 16 8 16Q9 16 9 16Q9 17 9 17Q9 17 9 17Q9 17 9 17Q9 17 10 17Q10 17 10 17Q10 17 10 17Q10 17 10 17Q11 17 11 17Q11 17 11 17Q11 17 11 18Q11 18 11 18Q12 18 12 18Q12 18 12 18Q12 18 12 18Q12 18 13 18Q13 17 13 17Q13 17 13 17Q13 17 13 17Q14 17 14 17Q14 17 14 17Q14 17 14 17Q14 17 14 17Q15 17 15 17Q15 17 15 17Q15 17 15 17Q15 16 15 16Q16 16 16 16Q16 16 16 16Q16 16 16 16" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8 11Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 13 8 13Q8 13 8 13Q9 13 9 13Q9 13 9 13Q9 13 9 13Q9 13 9 14Q9 14 9 14Q9 14 9 14Q9 14 9 14Q9 14 9 14Q9 14 9 14Q9 14 9 14Q9 14 9 15Q10 15 10 15Q10 15 10 15Q10 15 10 15Q10 15 10 15Q10 15 10 15Q10 15 10 15Q10 15 10 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 12 16Q12 16 12 16Q12 16 12 16Q12 16 12 16Q12 16 12 16Q12 16 12 15Q12 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q14 15 14 15Q14 15 14 15Q14 15 14 15Q14 15 14 15Q14 15 14 15Q14 15 14 15Q14 15 14 14Q15 14 15 14Q15 14 15 14Q15 14 15 14Q15 14 15 14Q15 14 15 14Q15 14 15 14Q15 14 15 13Q15 13 15 13Q15 13 15 13" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 14Q13 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 13Q14 13 14 13Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 11 15 11Q15 11 15 11Q15 11 15 11Q15 11 15 11Q15 11 15 11Q15 11 15 11Q15 11 14 11Q14 10 14 10Q14 10 14 10" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11 16Q11 16 11 16Q11 16 11 16Q11 16 12 16Q12 16 12 16Q12 16 12 16Q12 16 12 16Q12 16 12 16Q13 16 13 16Q13 16 13 16Q13 16 13 16Q13 16 13 16Q13 16 14 16Q14 16 14 16Q14 16 14 16Q14 16 14 16Q14 16 14 16Q14 16 15 16Q15 16 15 15Q15 15 15 15Q15 15 15 15Q15 15 15 15Q15 15 15 15Q15 15 15 15Q16 15 16 14Q16 14 16 14Q16 14 16 14Q16 14 16 14Q16 14 16 14Q16 14 16 14Q16 13 16 13Q16 13 16 13Q16 13 16 13Q16 13 16 13Q16 13 16 12Q16 12 16 12Q16 12 16 12Q16 12 16 12Q16 12 16 12Q16 11 16 11Q16 11 16 11Q16 11 16 11Q16 11 16 11Q16 11 16 10Q16 10 16 10Q16 10 16 10Q16 10 16 10Q16 10 16 10Q16 10 16 9Q16 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 8Q15 8 15 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11 8Q11 8 11 8Q11 8 11 8Q11 8 11 8Q11 8 10 8Q10 8 10 8Q10 8 10 8Q10 8 10 8Q10 9 10 9Q10 9 10 9Q10 9 9 9Q9 9 9 9Q9 9 9 9Q9 9 9 9Q9 9 9 9Q9 9 9 10Q9 10 9 10Q9 10 9 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 13Q8 13 8 13Q8 13 8 13Q8 13 8 13Q8 13 8 13Q8 13 8 14Q8 14 8 14Q8 14 8 14Q8 14 9 14Q9 14 9 14Q9 14 9 14Q9 14 9 15Q9 15 9 15Q9 15 9 15Q9 15 9 15Q9 15 9 15Q10 15 10 15Q10 15 10 15Q10 15 10 15Q10 15 10 16Q10 16 10 16Q10 16 11 16Q11 16 11 16Q11 16 11 16Q11 16 11 16Q11 16 11 16Q11 16 11 16Q12 16 12 16Q12 16 12 16" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 11Q12 11 12 11Q12 11 12 11Q12 11 12 11Q12 11 12 11Q12 11 12 11Q12 11 12 11Q12 11 12 11Q12 11 12 11Q12 11 12 11Q12 11 12 11Q12 11 12 11Q12 11 12 11Q12 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13" fill="none" stroke="#E5F216" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14 13Q14 13 14 13Q14 13 14 13Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 11 14 11Q14 11 14 11Q14 11 14 11Q14 11 14 11Q14 11 14 11Q14 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 10 13 10Q13 10 13 10Q13 10 13 10Q13 10 13 10Q13 10 13 10Q13 10 13 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q10 11 10 11" fill="none" stroke="#FED616" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14 16Q15 15 15 15Q15 15 15 15Q15 15 15 15Q15 15 15 15Q15 15 15 15Q15 15 15 15Q15 15 16 14Q16 14 16 14Q16 14 16 14Q16 14 16 14Q16 14 16 14Q16 14 16 13Q16 13 16 13Q16 13 16 13Q16 13 16 13Q16 13 16 13Q16 13 16 12Q16 12 16 12Q16 12 16 12Q16 12 16 12Q16 12 16 12Q16 11 16 11Q16 11 16 11Q16 11 16 11Q16 11 16 11Q16 11 16 10Q16 10 16 10Q16 10 16 10Q16 10 16 10Q16 10 16 10Q16 10 16 9Q16 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 8 15 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q13 8 13 8Q13 8 13 8Q13 8 13 8Q13 8 13 8Q13 8 12 8Q12 8 12 8Q12 8 12 8Q12 8 12 8Q12 8 12 8Q12 8 11 8Q11 8 11 8Q11 8 11 8Q11 8 11 8Q11 8 11 8Q10 8 10 8Q10 8 10 8" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15 7Q14 7 14 7Q14 7 14 7Q14 6 14 6Q14 6 13 6Q13 6 13 6Q13 6 13 6Q13 6 13 6Q12 6 12 6Q12 6 12 6Q12 6 12 6Q12 6 11 6Q11 6 11 6Q11 6 11 6Q11 6 11 6Q10 6 10 6Q10 6 10 6Q10 7 10 7Q10 7 9 7Q9 7 9 7Q9 7 9 7Q9 7 9 7Q9 7 8 7Q8 7 8 7Q8 8 8 8Q8 8 8 8Q8 8 8 8Q8 8 7 8Q7 8 7 9Q7 9 7 9Q7 9 7 9Q7 9 7 9Q7 9 7 10Q7 10 7 10Q6 10 6 10Q6 10 6 10Q6 10 6 11Q6 11 6 11Q6 11 6 11Q6 11 6 11Q6 12 6 12Q6 12 6 12Q6 12 6 12Q6 12 6 13Q6 13 6 13Q6 13 6 13Q6 13 6 13Q6 14 6 14Q6 14 7 14Q7 14 7 14Q7 14 7 15Q7 15 7 15Q7 15 7 15Q7 15 7 15Q7 15 7 16Q7 16 8 16Q8 16 8 16Q8 16 8 16Q8 16 8 16Q8 16 8 17" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16 10Q16 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 8 15 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q13 8 13 8Q13 8 13 8Q13 8 13 8Q13 8 13 8Q13 8 13 8Q12 8 12 8Q12 8 12 8Q12 8 12 8Q12 8 12 8Q12 8 11 8Q11 8 11 8Q11 8 11 8Q11 8 11 8Q11 8 11 8Q10 8 10 8Q10 8 10 8Q10 8 10 8Q10 8 10 8Q10 8 10 8Q9 8 9 8Q9 8 9 9Q9 9 9 9Q9 9 9 9Q9 9 9 9Q9 9 9 9Q9 9 8 9Q8 9 8 9Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 13 8 13Q8 13 8 13Q8 13 8 13Q8 13 8 13Q8 13 8 13Q8 14 8 14" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17 12Q17 12 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 10Q17 10 17 10Q17 10 16 10Q16 10 16 10Q16 10 16 10Q16 9 16 9Q16 9 16 9Q16 9 16 9Q16 9 16 9Q16 9 16 9Q15 8 15 8Q15 8 15 8Q15 8 15 8Q15 8 15 8Q15 8 15 8Q14 8 14 8Q14 8 14 8Q14 7 14 7Q14 7 14 7Q14 7 13 7Q13 7 13 7Q13 7 13 7Q13 7 13 7Q13 7 12 7Q12 7 12 7Q12 7 12 7Q12 7 12 7Q12 7 12 7Q11 7 11 7Q11 7 11 7Q11 7 11 7Q11 7 11 7Q10 7 10 7Q10 7 10 7Q10 7 10 7Q10 8 10 8Q10 8 9 8Q9 8 9 8Q9 8 9 8Q9 8 9 8Q9 8 9 8Q9 8 8 8Q8 9 8 9Q8 9 8 9Q8 9 8 9Q8 9 8 9Q8 9 8 9Q8 10 8 10Q8 10 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 11Q7 11 7 11Q7 11 7 11Q7 11 7 11" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18 14Q18 14 18 14Q18 14 18 13Q18 13 18 13Q18 13 18 13Q18 13 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 11 18 11Q18 11 18 11Q18 11 18 11Q18 10 18 10Q18 10 18 10Q18 10 18 10Q18 9 18 9Q18 9 18 9Q18 9 18 9Q18 9 17 8Q17 8 17 8Q17 8 17 8Q17 8 17 8Q17 8 17 7Q17 7 16 7Q16 7 16 7Q16 7 16 7Q16 7 16 7Q16 6 15 6Q15 6 15 6Q15 6 15 6Q15 6 14 6Q14 6 14 6Q14 6 14 6Q14 6 14 6Q13 6 13 6Q13 6 13 5Q13 5 13 5Q12 5 12 5Q12 5 12 5Q12 5 12 5Q11 5 11 5Q11 5 11 5Q11 6 11 6Q10 6 10 6Q10 6 10 6Q10 6 10 6Q10 6 9 6Q9 6 9 6Q9 6 9 6Q9 6 9 6Q8 6 8 7Q8 7 8 7Q8 7 8 7Q8 7 7 7Q7 7 7 7Q7 8 7 8Q7 8 7 8Q7 8 7 8Q7 8 6 8Q6 9 6 9" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20 17Q20 16 20 16Q20 16 20 16Q20 16 20 15Q20 15 20 15Q20 15 20 15Q21 14 21 14Q21 14 21 14Q21 13 21 13Q21 13 21 13Q21 13 21 12Q21 12 21 12Q21 12 21 11Q21 11 21 11Q21 11 21 11Q21 10 21 10Q21 10 21 10Q20 9 20 9Q20 9 20 9Q20 9 20 8Q20 8 20 8Q20 8 20 8Q20 7 19 7Q19 7 19 7Q19 7 19 7Q19 6 19 6Q19 6 18 6Q18 6 18 6Q18 5 18 5Q18 5 17 5Q17 5 17 5Q17 5 17 4Q16 4 16 4Q16 4 16 4Q16 4 15 4Q15 4 15 4Q15 4 15 3Q14 3 14 3Q14 3 14 3Q14 3 13 3Q13 3 13 3Q13 3 12 3Q12 3 12 3Q12 3 12 3Q11 3 11 3Q11 3 11 3Q10 3 10 3Q10 3 10 3Q10 3 9 3Q9 3 9 4Q9 4 9 4Q8 4 8 4Q8 4 8 4Q8 4 7 4Q7 4 7 5Q7 5 7 5Q6 5 6 5Q6 5 6 5Q6 6 6 6Q5 6 5 6" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19 8Q19 8 19 8Q19 8 19 8Q19 7 19 7Q19 7 19 7Q18 7 18 7Q18 6 18 6Q18 6 18 6Q18 6 17 6Q17 6 17 5Q17 5 17 5Q17 5 16 5Q16 5 16 5Q16 5 16 5Q15 4 15 4Q15 4 15 4Q15 4 15 4Q14 4 14 4Q14 4 14 4Q14 4 13 4Q13 4 13 4Q13 4 13 4Q12 4 12 4Q12 4 12 4Q11 4 11 4Q11 4 11 4Q11 4 10 4Q10 4 10 4Q10 4 10 4Q9 4 9 4Q9 4 9 4Q9 4 8 4Q8 5 8 5Q8 5 8 5Q8 5 7 5Q7 5 7 5Q7 5 7 6Q7 6 6 6Q6 6 6 6Q6 6 6 6Q6 7 6 7Q5 7 5 7Q5 7 5 7Q5 8 5 8Q5 8 5 8Q5 8 4 8Q4 9 4 9Q4 9 4 9Q4 9 4 10Q4 10 4 10Q4 10 4 10Q4 11 4 11Q4 11 4 11Q4 11 4 12Q4 12 4 12Q4 12 4 12Q4 13 4 13Q4 13 4 13Q4 13 4 14Q4 14 4 14" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21 10Q21 10 21 10Q21 10 20 9Q20 9 20 9Q20 9 20 9Q20 8 20 8Q20 8 20 8Q20 8 20 7Q19 7 19 7Q19 7 19 7Q19 7 19 6Q19 6 19 6Q18 6 18 6Q18 6 18 5Q18 5 18 5Q17 5 17 5Q17 5 17 5Q17 4 16 4Q16 4 16 4Q16 4 16 4Q16 4 15 4Q15 4 15 4Q15 3 14 3Q14 3 14 3Q14 3 14 3Q13 3 13 3Q13 3 13 3Q12 3 12 3Q12 3 12 3Q12 3 11 3Q11 3 11 3Q11 3 11 3Q10 3 10 3Q10 3 10 3Q9 3 9 4Q9 4 9 4Q9 4 8 4Q8 4 8 4Q8 4 8 4Q7 4 7 4Q7 5 7 5Q7 5 6 5Q6 5 6 5Q6 5 6 6Q6 6 5 6Q5 6 5 6Q5 6 5 7Q5 7 5 7Q5 7 4 7Q4 7 4 8Q4 8 4 8Q4 8 4 8Q4 9 4 9Q4 9 3 9Q3 9 3 10Q3 10 3 10Q3 10 3 11Q3 11 3 11Q3 11 3 11Q3 12 3 12" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22 13Q22 13 22 13Q22 12 22 12Q22 12 22 12Q22 11 22 11Q22 11 22 11Q22 10 22 10Q22 10 22 10Q22 9 21 9Q21 9 21 9Q21 8 21 8Q21 8 21 8Q21 8 21 7Q21 7 20 7Q20 7 20 6Q20 6 20 6Q20 6 20 6Q19 5 19 5Q19 5 19 5Q19 5 19 5Q18 4 18 4Q18 4 18 4Q18 4 17 4Q17 4 17 3Q17 3 17 3Q16 3 16 3Q16 3 16 3Q15 3 15 3Q15 2 15 2Q14 2 14 2Q14 2 14 2Q14 2 13 2Q13 2 13 2Q13 2 12 2Q12 2 12 2Q12 2 11 2Q11 2 11 2Q11 2 10 2Q10 2 10 2Q10 2 9 2Q9 2 9 2Q9 3 8 3Q8 3 8 3Q8 3 7 3Q7 3 7 3Q7 3 7 4Q6 4 6 4Q6 4 6 4Q6 4 5 4Q5 5 5 5Q5 5 5 5Q5 5 4 6Q4 6 4 6Q4 6 4 6Q4 7 3 7Q3 7 3 7Q3 7 3 8Q3 8 3 8Q3 8 3 9Q3 9 2 9" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class AnimatedStreamLines(VGroup):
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
        '<path d="M3 16Q3 17 3 17Q3 17 3 17Q4 17 4 18Q4 18 4 18Q4 18 4 18Q4 19 5 19Q5 19 5 19Q5 19 5 20Q6 20 6 20Q6 20 6 20Q6 20 7 20Q7 21 7 21Q7 21 7 21Q8 21 8 21Q8 21 8 21Q9 21 9 21Q9 22 9 22Q10 22 10 22Q10 22 10 22Q11 22 11 22Q11 22 11 22Q12 22 12 22Q12 22 12 22Q13 22 13 22Q13 22 13 22Q14 22 14 22Q14 22 14 22Q15 22 15 21Q15 21 15 21Q16 21 16 21Q16 21 16 21Q17 21 17 21Q17 21 17 20Q17 20 18 20Q18 20 18 20Q18 20 18 20Q19 19 19 19Q19 19 19 19Q19 19 19 18Q20 18 20 18Q20 18 20 18Q20 17 20 17Q21 17 21 17Q21 17 21 16Q21 16 21 16Q21 16 21 15Q21 15 21 15Q22 15 22 14Q22 14 22 14Q22 14 22 13Q22 13 22 13Q22 13 22 12Q22 12 22 12Q22 12 22 11Q22 11 22 11Q22 11 22 10Q22 10 22 10Q22 10 22 9Q22 9 22 9" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3 8Q3 8 3 8Q3 8 3 9Q2 9 2 9Q2 9 2 10Q2 10 2 10Q2 10 2 11Q2 11 2 11Q2 11 2 11Q2 12 2 12Q2 12 2 12Q2 13 2 13Q2 13 2 13Q2 14 2 14Q2 14 2 14Q2 15 3 15Q3 15 3 15Q3 16 3 16Q3 16 3 16Q3 16 3 17Q3 17 4 17Q4 17 4 18Q4 18 4 18Q4 18 4 18Q5 18 5 19Q5 19 5 19Q5 19 6 19Q6 20 6 20Q6 20 6 20Q6 20 7 20Q7 20 7 20Q7 21 8 21Q8 21 8 21Q8 21 8 21Q9 21 9 21Q9 21 9 21Q10 21 10 21Q10 22 10 22Q11 22 11 22Q11 22 11 22Q12 22 12 22Q12 22 12 22Q13 22 13 22Q13 22 13 22Q14 22 14 21Q14 21 14 21Q15 21 15 21Q15 21 15 21Q15 21 16 21Q16 21 16 21Q16 21 17 20Q17 20 17 20Q17 20 17 20Q18 20 18 20Q18 20 18 19Q18 19 19 19Q19 19 19 19Q19 19 19 18Q19 18 20 18Q20 18 20 18" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4 11Q4 11 4 11Q4 11 4 11Q4 12 4 12Q4 12 4 12Q4 12 4 13Q4 13 4 13Q4 13 4 13Q4 14 4 14Q4 14 4 14Q4 14 4 15Q4 15 4 15Q4 15 4 15Q4 16 5 16Q5 16 5 16Q5 16 5 16Q5 17 5 17Q5 17 6 17Q6 17 6 17Q6 18 6 18Q6 18 6 18Q7 18 7 18Q7 18 7 19Q7 19 7 19Q8 19 8 19Q8 19 8 19Q8 19 8 19Q9 19 9 20Q9 20 9 20Q9 20 10 20Q10 20 10 20Q10 20 10 20Q11 20 11 20Q11 20 11 20Q11 20 12 20Q12 20 12 20Q12 20 13 20Q13 20 13 20Q13 20 13 20Q14 20 14 20Q14 20 14 20Q14 20 15 20Q15 20 15 20Q15 19 15 19Q15 19 16 19Q16 19 16 19Q16 19 16 19Q17 19 17 19Q17 18 17 18Q17 18 17 18Q18 18 18 18Q18 18 18 17Q18 17 18 17Q18 17 19 17Q19 17 19 16Q19 16 19 16Q19 16 19 16Q19 16 19 15Q19 15 20 15Q20 15 20 15" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5 13Q5 13 5 13Q5 13 5 13Q5 14 5 14Q5 14 5 14Q6 14 6 14Q6 15 6 15Q6 15 6 15Q6 15 6 15Q6 15 6 16Q6 16 6 16Q7 16 7 16Q7 16 7 16Q7 17 7 17Q7 17 7 17Q7 17 8 17Q8 17 8 17Q8 17 8 18Q8 18 8 18Q9 18 9 18Q9 18 9 18Q9 18 9 18Q10 18 10 18Q10 18 10 18Q10 18 10 18Q11 18 11 19Q11 19 11 19Q11 19 11 19Q12 19 12 19Q12 19 12 19Q12 19 12 19Q13 19 13 19Q13 19 13 19Q13 18 13 18Q14 18 14 18Q14 18 14 18Q14 18 14 18Q15 18 15 18Q15 18 15 18Q15 18 15 18Q15 18 16 18Q16 17 16 17Q16 17 16 17Q16 17 16 17Q17 17 17 17Q17 17 17 16Q17 16 17 16Q17 16 17 16Q17 16 18 16Q18 16 18 15Q18 15 18 15Q18 15 18 15Q18 15 18 14Q18 14 18 14Q18 14 18 14Q18 14 19 13Q19 13 19 13Q19 13 19 13Q19 13 19 12Q19 12 19 12" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6 15Q6 15 7 15Q7 15 7 15Q7 15 7 16Q7 16 7 16Q7 16 7 16Q7 16 7 16Q8 16 8 17Q8 17 8 17Q8 17 8 17Q8 17 8 17Q9 17 9 17Q9 17 9 17Q9 17 9 18Q9 18 10 18Q10 18 10 18Q10 18 10 18Q10 18 10 18Q11 18 11 18Q11 18 11 18Q11 18 11 18Q12 18 12 18Q12 18 12 18Q12 18 12 18Q13 18 13 18Q13 18 13 18Q13 18 13 18Q13 18 14 18Q14 18 14 18Q14 18 14 18Q14 18 14 18Q15 17 15 17Q15 17 15 17Q15 17 15 17Q15 17 16 17Q16 17 16 17Q16 17 16 16Q16 16 16 16Q16 16 17 16Q17 16 17 16Q17 16 17 16Q17 15 17 15Q17 15 17 15Q17 15 17 15Q18 15 18 14Q18 14 18 14Q18 14 18 14Q18 14 18 14Q18 13 18 13Q18 13 18 13Q18 13 18 13Q18 13 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 11Q18 11 18 11Q18 11 18 11Q18 11 18 11Q18 10 18 10Q18 10 18 10" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6 7Q6 7 6 7Q6 7 6 7Q6 7 5 8Q5 8 5 8Q5 8 5 8Q5 8 5 9Q5 9 5 9Q5 9 5 9Q4 9 4 10Q4 10 4 10Q4 10 4 10Q4 11 4 11Q4 11 4 11Q4 11 4 12Q4 12 4 12Q4 12 4 12Q4 13 4 13Q4 13 4 13Q4 13 4 13Q4 14 4 14Q4 14 5 14Q5 14 5 15Q5 15 5 15Q5 15 5 15Q5 15 5 16Q5 16 5 16Q5 16 6 16Q6 16 6 17Q6 17 6 17Q6 17 6 17Q6 17 7 17Q7 18 7 18Q7 18 7 18Q7 18 7 18Q8 18 8 18Q8 19 8 19Q8 19 9 19Q9 19 9 19Q9 19 9 19Q9 19 10 19Q10 19 10 19Q10 19 10 19Q11 19 11 19Q11 19 11 20Q11 20 11 20Q12 20 12 20Q12 20 12 20Q12 20 13 20Q13 20 13 19Q13 19 13 19Q14 19 14 19Q14 19 14 19Q14 19 15 19Q15 19 15 19Q15 19 15 19Q15 19 16 19Q16 19 16 18Q16 18 16 18Q16 18 17 18" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7 9Q7 9 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 11Q7 11 7 11Q7 11 7 11Q7 11 7 11Q7 11 7 12Q7 12 7 12Q7 12 7 12Q7 12 7 12Q7 13 7 13Q7 13 7 13Q7 13 7 13Q7 13 7 13Q7 14 7 14Q7 14 7 14Q7 14 7 14Q7 14 7 14Q7 14 7 15Q8 15 8 15Q8 15 8 15Q8 15 8 15Q8 15 8 15Q8 15 8 16Q8 16 8 16Q9 16 9 16Q9 16 9 16Q9 16 9 16Q9 16 9 16Q9 16 10 16Q10 17 10 17Q10 17 10 17Q10 17 10 17Q10 17 11 17Q11 17 11 17Q11 17 11 17Q11 17 11 17Q11 17 12 17Q12 17 12 17Q12 17 12 17Q12 17 12 17Q12 17 13 17Q13 17 13 17Q13 17 13 17Q13 17 13 17Q14 17 14 17Q14 17 14 17Q14 17 14 17Q14 16 14 16Q14 16 15 16Q15 16 15 16Q15 16 15 16Q15 16 15 16Q15 16 15 16Q15 16 16 15Q16 15 16 15Q16 15 16 15" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 13Q9 13 9 13Q9 13 9 13Q9 13 9 13Q9 13 9 13Q9 13 9 13Q9 13 9 13Q9 14 9 14Q9 14 9 14Q9 14 9 14Q9 14 9 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q10 15 10 15Q10 15 10 15Q10 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q14 15 14 15Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 15 14Q15 14 15 14Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 13 15 12" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q10 14 10 14Q10 14 11 14Q11 14 11 14Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 11 15Q11 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 12 15Q12 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 15Q13 15 13 14Q13 14 13 14Q13 14 13 14Q13 14 13 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 14Q14 14 14 13Q14 13 14 13Q14 13 14 13Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 13 15 13Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 11Q15 11 15 11Q15 11 15 11Q15 11 15 11Q15 11 15 11Q15 11 15 11Q15 11 15 11Q15 11 15 11Q14 10 14 10" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11 16Q11 16 11 16Q12 16 12 16Q12 16 12 16Q12 16 12 16Q12 16 12 16Q12 16 12 16Q13 16 13 16Q13 16 13 16Q13 16 13 16Q13 16 13 16Q13 16 14 16Q14 16 14 16Q14 16 14 16Q14 15 14 15Q14 15 14 15Q14 15 14 15Q15 15 15 15Q15 15 15 15Q15 15 15 15Q15 15 15 15Q15 15 15 14Q15 14 15 14Q15 14 15 14Q16 14 16 14Q16 14 16 14Q16 14 16 14Q16 13 16 13Q16 13 16 13Q16 13 16 13Q16 13 16 13Q16 13 16 13Q16 12 16 12Q16 12 16 12Q16 12 16 12Q16 12 16 12Q16 12 16 11Q16 11 16 11Q16 11 16 11Q16 11 16 11Q16 11 16 11Q16 11 16 10Q16 10 16 10Q16 10 16 10Q16 10 16 10Q16 10 16 10Q16 10 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q13 8 13 8" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11 8Q11 8 11 8Q10 8 10 8Q10 8 10 8Q10 8 10 8Q10 8 10 8Q10 8 10 8Q10 8 9 8Q9 8 9 8Q9 8 9 9Q9 9 9 9Q9 9 9 9Q9 9 9 9Q9 9 8 9Q8 9 8 9Q8 9 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 13 8 13Q8 13 8 13Q8 13 8 13Q8 13 8 13Q8 13 8 13Q8 14 8 14Q8 14 8 14Q8 14 8 14Q8 14 8 14Q8 14 8 14Q9 14 9 15Q9 15 9 15Q9 15 9 15Q9 15 9 15Q9 15 9 15Q9 15 9 15Q9 15 10 15Q10 15 10 15Q10 16 10 16Q10 16 10 16Q10 16 10 16Q10 16 11 16Q11 16 11 16Q11 16 11 16Q11 16 11 16Q11 16 11 16Q11 16 12 16Q12 16 12 16Q12 16 12 16Q12 16 12 16" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 11 12 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 11 11 11Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13Q11 13 11 13" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 12Q13 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 11Q14 11 14 11Q14 11 14 11Q14 11 14 11Q14 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 11 13 11Q13 10 13 10Q13 10 13 10Q13 10 13 10Q13 10 13 10Q13 10 13 10Q13 10 13 10Q13 10 13 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q12 10 12 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10Q11 10 11 10" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15 15Q15 15 15 15Q15 15 15 15Q15 15 15 14Q15 14 15 14Q15 14 15 14Q15 14 15 14Q15 14 15 14Q16 14 16 14Q16 13 16 13Q16 13 16 13Q16 13 16 13Q16 13 16 13Q16 13 16 13Q16 13 16 12Q16 12 16 12Q16 12 16 12Q16 12 16 12Q16 12 16 12Q16 12 16 11Q16 11 16 11Q16 11 16 11Q16 11 16 11Q16 11 16 11Q16 11 16 10Q16 10 16 10Q16 10 16 10Q16 10 15 10Q15 10 15 10Q15 10 15 10Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 15 9Q15 9 14 9Q14 9 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q13 8 13 8Q13 8 13 8Q13 8 13 8Q13 8 13 8Q13 8 13 8Q12 8 12 8Q12 8 12 8Q12 8 12 8Q12 8 12 8Q12 8 12 8Q11 8 11 8Q11 8 11 8Q11 8 11 8Q11 8 11 8Q11 8 11 8Q10 8 10 8Q10 8 10 8Q10 8 10 8Q10 8 10 8" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15 7Q15 7 14 7Q14 7 14 7Q14 7 14 7Q14 6 14 6Q14 6 13 6Q13 6 13 6Q13 6 13 6Q13 6 13 6Q12 6 12 6Q12 6 12 6Q12 6 12 6Q12 6 11 6Q11 6 11 6Q11 6 11 6Q11 6 11 6Q10 6 10 6Q10 6 10 6Q10 6 10 7Q10 7 10 7Q9 7 9 7Q9 7 9 7Q9 7 9 7Q9 7 9 7Q8 7 8 7Q8 7 8 8Q8 8 8 8Q8 8 8 8Q8 8 8 8Q7 8 7 8Q7 8 7 9Q7 9 7 9Q7 9 7 9Q7 9 7 9Q7 9 7 10Q7 10 7 10Q6 10 6 10Q6 10 6 10Q6 11 6 11Q6 11 6 11Q6 11 6 11Q6 11 6 12Q6 12 6 12Q6 12 6 12Q6 12 6 12Q6 13 6 13Q6 13 6 13Q6 13 6 13Q6 13 6 13Q6 14 7 14Q7 14 7 14Q7 14 7 14Q7 14 7 15Q7 15 7 15Q7 15 7 15Q7 15 7 15Q7 15 8 15Q8 16 8 16Q8 16 8 16Q8 16 8 16" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16 9Q16 9 16 9Q16 9 15 9Q15 9 15 9Q15 9 15 9Q15 8 15 8Q15 8 15 8Q15 8 15 8Q15 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q14 8 14 8Q14 7 13 7Q13 7 13 7Q13 7 13 7Q13 7 13 7Q13 7 13 7Q12 7 12 7Q12 7 12 7Q12 7 12 7Q12 7 12 7Q11 7 11 7Q11 7 11 7Q11 7 11 7Q11 7 11 7Q11 7 10 7Q10 7 10 7Q10 7 10 8Q10 8 10 8Q10 8 10 8Q10 8 9 8Q9 8 9 8Q9 8 9 8Q9 8 9 8Q9 8 9 8Q9 9 9 9Q8 9 8 9Q8 9 8 9Q8 9 8 9Q8 9 8 9Q8 9 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q7 10 7 10Q7 11 7 11Q7 11 7 11Q7 11 7 11Q7 11 7 11Q7 11 7 12Q7 12 7 12Q7 12 7 12Q7 12 7 12Q7 12 7 12Q7 13 7 13Q7 13 7 13Q7 13 7 13Q7 13 8 13Q8 13 8 14" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17 12Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 10 17 10Q17 10 17 10Q17 10 17 10Q17 10 17 10Q17 9 17 9Q17 9 17 9Q16 9 16 9Q16 9 16 9Q16 9 16 8Q16 8 16 8Q16 8 16 8Q16 8 15 8Q15 8 15 8Q15 8 15 7Q15 7 15 7Q15 7 15 7Q15 7 14 7Q14 7 14 7Q14 7 14 7Q14 7 14 7Q14 7 13 7Q13 7 13 7Q13 7 13 7Q13 7 13 6Q12 6 12 6Q12 6 12 6Q12 6 12 6Q12 6 12 6Q11 6 11 6Q11 6 11 7Q11 7 11 7Q11 7 10 7Q10 7 10 7Q10 7 10 7Q10 7 10 7Q10 7 9 7Q9 7 9 7Q9 7 9 7Q9 7 9 7Q9 7 9 8Q8 8 8 8Q8 8 8 8Q8 8 8 8Q8 8 8 8Q8 8 8 9Q8 9 7 9Q7 9 7 9Q7 9 7 9Q7 9 7 9Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 11 7 11Q7 11 7 11" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18 14Q18 14 18 14Q18 14 18 13Q18 13 18 13Q18 13 18 13Q19 13 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 11Q19 11 19 11Q18 11 18 11Q18 11 18 10Q18 10 18 10Q18 10 18 10Q18 10 18 9Q18 9 18 9Q18 9 18 9Q18 9 18 9Q18 8 18 8Q17 8 17 8Q17 8 17 8Q17 8 17 7Q17 7 17 7Q17 7 16 7Q16 7 16 7Q16 7 16 7Q16 6 16 6Q16 6 15 6Q15 6 15 6Q15 6 15 6Q15 6 15 6Q14 6 14 6Q14 5 14 5Q14 5 14 5Q13 5 13 5Q13 5 13 5Q13 5 13 5Q12 5 12 5Q12 5 12 5Q12 5 12 5Q11 5 11 5Q11 5 11 5Q11 5 11 5Q10 5 10 5Q10 5 10 5Q10 5 10 6Q9 6 9 6Q9 6 9 6Q9 6 9 6Q9 6 8 6Q8 6 8 6Q8 6 8 6Q8 7 8 7Q7 7 7 7Q7 7 7 7Q7 7 7 7Q7 7 7 8Q7 8 6 8Q6 8 6 8Q6 8 6 8" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19 16Q20 16 20 16Q20 15 20 15Q20 15 20 15Q20 15 20 14Q20 14 20 14Q20 14 20 14Q20 13 20 13Q20 13 20 13Q21 13 21 12Q21 12 21 12Q21 12 21 11Q21 11 21 11Q20 11 20 11Q20 10 20 10Q20 10 20 10Q20 10 20 9Q20 9 20 9Q20 9 20 9Q20 8 20 8Q20 8 20 8Q19 8 19 7Q19 7 19 7Q19 7 19 7Q19 6 19 6Q18 6 18 6Q18 6 18 6Q18 6 18 5Q18 5 17 5Q17 5 17 5Q17 5 17 5Q16 4 16 4Q16 4 16 4Q16 4 16 4Q15 4 15 4Q15 4 15 4Q15 4 14 3Q14 3 14 3Q14 3 13 3Q13 3 13 3Q13 3 13 3Q12 3 12 3Q12 3 12 3Q12 3 11 3Q11 3 11 3Q11 3 10 3Q10 3 10 3Q10 3 10 3Q9 3 9 4Q9 4 9 4Q9 4 8 4Q8 4 8 4Q8 4 8 4Q7 4 7 4Q7 5 7 5Q7 5 7 5Q6 5 6 5Q6 5 6 6Q6 6 6 6Q5 6 5 6" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19 8Q19 8 19 8Q19 8 19 7Q19 7 19 7Q19 7 18 7Q18 7 18 6Q18 6 18 6Q18 6 18 6Q17 6 17 6Q17 5 17 5Q17 5 17 5Q16 5 16 5Q16 5 16 5Q16 4 16 4Q15 4 15 4Q15 4 15 4Q15 4 14 4Q14 4 14 4Q14 4 14 4Q13 4 13 4Q13 4 13 4Q13 4 12 4Q12 4 12 4Q12 4 12 4Q11 4 11 4Q11 4 11 4Q11 4 10 4Q10 4 10 4Q10 4 10 4Q9 4 9 4Q9 4 9 4Q9 4 8 4Q8 4 8 4Q8 5 8 5Q7 5 7 5Q7 5 7 5Q7 5 7 5Q6 6 6 6Q6 6 6 6Q6 6 6 6Q6 6 5 7Q5 7 5 7Q5 7 5 7Q5 7 5 8Q5 8 5 8Q4 8 4 8Q4 9 4 9Q4 9 4 9Q4 9 4 9Q4 10 4 10Q4 10 4 10Q4 11 4 11Q4 11 4 11Q4 11 4 12Q4 12 4 12Q4 12 4 12Q4 13 4 13Q4 13 4 13Q4 13 4 14Q4 14 4 14" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20 11Q20 10 20 10Q20 10 20 10Q20 9 20 9Q20 9 20 9Q20 9 20 8Q20 8 20 8Q19 8 19 8Q19 8 19 7Q19 7 19 7Q19 7 19 7Q19 6 18 6Q18 6 18 6Q18 6 18 6Q18 6 18 5Q17 5 17 5Q17 5 17 5Q17 5 16 5Q16 4 16 4Q16 4 16 4Q16 4 15 4Q15 4 15 4Q15 4 15 4Q14 4 14 4Q14 4 14 3Q14 3 13 3Q13 3 13 3Q13 3 12 3Q12 3 12 3Q12 3 12 3Q11 3 11 3Q11 3 11 3Q11 3 10 3Q10 3 10 3Q10 4 10 4Q9 4 9 4Q9 4 9 4Q9 4 8 4Q8 4 8 4Q8 4 8 4Q7 5 7 5Q7 5 7 5Q7 5 7 5Q6 5 6 5Q6 6 6 6Q6 6 6 6Q5 6 5 6Q5 7 5 7Q5 7 5 7Q5 7 5 7Q4 8 4 8Q4 8 4 8Q4 8 4 9Q4 9 4 9Q4 9 4 9Q4 10 4 10Q4 10 3 10Q3 10 3 11Q3 11 3 11Q3 11 3 11" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22 12Q22 12 22 12Q22 12 22 12Q22 11 22 11Q22 11 22 11Q21 10 21 10Q21 10 21 10Q21 9 21 9Q21 9 21 9Q21 8 21 8Q21 8 21 8Q21 8 21 7Q20 7 20 7Q20 7 20 6Q20 6 20 6Q20 6 19 6Q19 6 19 5Q19 5 19 5Q19 5 18 5Q18 4 18 4Q18 4 18 4Q18 4 17 4Q17 4 17 3Q17 3 16 3Q16 3 16 3Q16 3 16 3Q15 3 15 3Q15 3 15 2Q14 2 14 2Q14 2 14 2Q13 2 13 2Q13 2 13 2Q13 2 12 2Q12 2 12 2Q12 2 11 2Q11 2 11 2Q11 2 10 2Q10 2 10 2Q10 2 9 2Q9 2 9 3Q9 3 8 3Q8 3 8 3Q8 3 8 3Q7 3 7 3Q7 3 7 4Q7 4 6 4Q6 4 6 4Q6 4 6 4Q5 5 5 5Q5 5 5 5Q5 5 5 5Q4 6 4 6Q4 6 4 6Q4 6 4 7Q4 7 3 7Q3 7 3 7Q3 8 3 8Q3 8 3 8Q3 9 3 9Q3 9 3 9" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
