from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Axes & Graphs'

from isosurfaces import plot_isoline
import numpy as np

from manimlib.constants import FRAME_X_RADIUS, FRAME_Y_RADIUS
from manimlib.constants import YELLOW
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.typing import init_redirect
from manimlib.typing import UnsignedInt

from typing import TYPE_CHECKING
from manimlib.typing import PositiveInt

if TYPE_CHECKING:
    from typing import Callable, Sequence, Tuple
    from manimlib.typing import Annotated, Example, ManimColor, RangeSpecifier, Vect3


@init_redirect("CoordinateSystem.get_parametric_curve", label="On axes", arg_map={"t_func": "function"})
class ParametricCurve(VMobject):
    def __init__(
        self,
        t_func: Annotated[Callable[[float], Sequence[float] | Vect3], Example("lambda t: [np.cos(t), np.sin(t), 0]")],
        t_range: RangeSpecifier = (0, 1, 0.1),
        epsilon: float = 1e-8,
        # TODO, automatically figure out discontinuities
        discontinuities: Sequence[float] = [],
        use_smoothing: bool = True,
        **kwargs
    ):
        self.t_func = t_func
        self.t_range = t_range
        self.epsilon = epsilon
        self.discontinuities = discontinuities
        self.use_smoothing = use_smoothing
        super().__init__(**kwargs)

    def get_point_from_function(self, t: float) -> Vect3:
        return np.array(self.t_func(t))

    def init_points(self):
        t_min, t_max, step = self.t_range

        jumps = np.array(self.discontinuities)
        jumps = jumps[(jumps > t_min) & (jumps < t_max)]
        boundary_times = [t_min, t_max, *(jumps - self.epsilon), *(jumps + self.epsilon)]
        boundary_times.sort()
        for t1, t2 in zip(boundary_times[0::2], boundary_times[1::2]):
            t_range = [*np.arange(t1, t2, step), t2]
            points = np.array([self.t_func(t) for t in t_range])
            self.start_new_path(points[0])
            self.add_points_as_corners(points[1:])
        if self.use_smoothing:
            self.make_smooth(approx=True)
        if not self.has_points():
            self.set_points(np.array([self.t_func(t_min)]))
        return self

    def get_t_func(self):
        return self.t_func

    def get_function(self):
        if hasattr(self, "underlying_function"):
            return self.underlying_function
        if hasattr(self, "function"):
            return self.function

    def get_x_range(self):
        if hasattr(self, "x_range"):
            return self.x_range

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M17.5 22.0Q17.5 20.8 17.3 19.6Q17.2 18.4 17.0 17.3Q16.8 16.1 16.4 15.0Q16.0 13.8 15.6 12.7Q15.1 11.6 14.6 10.6Q14.0 9.6 13.3 8.6Q12.6 7.6 11.9 6.7Q11.1 5.8 10.3 4.9Q9.4 4.1 8.5 3.4Q7.5 2.6 6.5 2.0" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


@init_redirect("CoordinateSystem.get_graph", label="On axes", exclude=("t_range",), kwargs_to="ParametricCurve")
class FunctionGraph(ParametricCurve):
    def __init__(
        self,
        function: Annotated[Callable[[float], float], Example("lambda x: np.sin(x)")],
        x_range: RangeSpecifier = (-8, 8, 0.25),
        color: ManimColor = YELLOW,
        **kwargs
    ):
        self.function = function
        self.x_range = x_range

        def parametric_function(t):
            return [t, function(t), 0]

        super().__init__(parametric_function, self.x_range, color=color, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 13.2Q2.2 13.3 2.3 13.2Q2.5 13.2 2.6 13.2Q2.8 13.1 2.9 13.0Q3.1 12.9 3.2 12.8Q3.4 12.7 3.6 12.6Q3.7 12.4 3.9 12.3Q4.0 12.1 4.2 12.0Q4.3 11.8 4.5 11.7Q4.7 11.5 4.8 11.4Q5.0 11.2 5.1 11.1Q5.3 11.0 5.4 10.9Q5.6 10.8 5.8 10.8Q5.9 10.8 6.1 10.8Q6.2 10.7 6.4 10.8Q6.5 10.8 6.7 10.9Q6.8 11.0 7.0 11.1Q7.2 11.2 7.3 11.3Q7.5 11.4 7.6 11.6Q7.8 11.7 7.9 11.9Q8.1 12.0 8.2 12.2Q8.4 12.3 8.6 12.5Q8.7 12.6 8.9 12.7Q9.0 12.9 9.2 13.0Q9.3 13.1 9.5 13.1Q9.7 13.2 9.8 13.2Q10.0 13.3 10.1 13.2Q10.3 13.2 10.4 13.2Q10.6 13.1 10.8 13.1Q10.9 13.0 11.1 12.9Q11.2 12.7 11.4 12.6Q11.5 12.5 11.7 12.3Q11.8 12.2 12.0 12.0Q12.2 11.8 12.3 11.7Q12.5 11.5 12.6 11.4Q12.8 11.3 12.9 11.1Q13.1 11.0 13.2 10.9Q13.4 10.9 13.6 10.8Q13.7 10.8 13.9 10.8Q14.0 10.7 14.2 10.8Q14.3 10.8 14.5 10.9Q14.7 10.9 14.8 11.0Q15.0 11.1 15.1 11.3Q15.3 11.4 15.4 11.5Q15.6 11.7 15.8 11.8Q15.9 12.0 16.1 12.1Q16.2 12.3 16.4 12.4Q16.5 12.6 16.7 12.7Q16.8 12.8 17.0 12.9Q17.2 13.0 17.3 13.1Q17.5 13.2 17.6 13.2Q17.8 13.3 17.9 13.2Q18.1 13.2 18.2 13.2Q18.4 13.2 18.6 13.1Q18.7 13.0 18.9 12.9Q19.0 12.8 19.2 12.6Q19.3 12.5 19.5 12.3Q19.7 12.2 19.8 12.0Q20.0 11.9 20.1 11.7Q20.3 11.6 20.4 11.4Q20.6 11.3 20.8 11.2Q20.9 11.1 21.1 11.0Q21.2 10.9 21.4 10.8Q21.5 10.8 21.7 10.8Q21.8 10.7 22.0 10.8" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


@init_redirect("CoordinateSystem.get_implicit_curve", label="On axes")
class ImplicitFunction(VMobject):
    def __init__(
        self,
        func: Annotated[Callable[[float, float], float], Example("lambda x, y: x**2 + y**2 - 4")],
        x_range: Tuple[float, float] = (-FRAME_X_RADIUS, FRAME_X_RADIUS),
        y_range: Tuple[float, float] = (-FRAME_Y_RADIUS, FRAME_Y_RADIUS),
        min_depth: PositiveInt = 5,
        max_quads: int = 1500,
        use_smoothing: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)

        p_min, p_max = (
            np.array([x_range[0], y_range[0]]),
            np.array([x_range[1], y_range[1]]),
        )
        curves = plot_isoline(
            fn=lambda u: func(u[0], u[1]),
            pmin=p_min,
            pmax=p_max,
            min_depth=min_depth,
            max_quads=max_quads,
        )  # returns a list of lists of 2D points
        curves = [
            np.pad(curve, [(0, 0), (0, 1)])
            for curve in curves
            if curve != []
        ]  # add z coord as 0
        for curve in curves:
            self.start_new_path(curve[0])
            self.add_points_as_corners(curve[1:])
        if use_smoothing:
            self.make_smooth()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,12 2,12 2,12 2,12 2,13 2,13 2,13 2,13 2,13 2,13 2,13 2,13 2,13 2,13 2,13 2,13 2,13 2,13 2,14 2,14 2,14 2,14 2,14 2,14 2,14 2,14 2,14 2,14 2,14 2,14 2,14 2,14 2,15 2,15 2,15 2,15 2,15 2,15 2,15 2,15 2,15 2,15 2,15 3,15 3,15 3,15 3,15 3,15 3,15 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,16 3,17 3,17 3,17 3,17 3,17 3,17 3,17 3,17 3,17 3,17 3,17 3,17 3,17 4,17 4,17 4,17 4,17 4,18 4,18 4,18 4,18 4,18 4,18 4,18 4,18 4,18 4,18 4,18 4,18 4,18 4,18 4,18 4,18 4,19 4,19 5,19 5,19 5,19 5,19 5,19 5,19 5,19 5,19 5,19 5,19 5,19 5,19 5,19 5,19 5,19 5,20 5,20 6,20 6,20 6,20 6,20 6,20 6,20 6,20 6,20 6,20 6,20 6,20 6,20 6,20 6,20 6,20 6,20 7,20 7,20 7,20 7,21 7,21 7,21 7,21 7,21 7,21 7,21 7,21 7,21 7,21 8,21 8,21 8,21 8,21 8,21 8,21 8,21 8,21 8,21 8,21 8,21 8,21 8,21 9,21 9,21 9,21 9,21 9,21 9,22 9,22 9,22 9,22 9,22 10,22 10,22 10,22 10,22 10,22 10,22 10,22 10,22 10,22 10,22 10,22 10,22 10,22 11,22 11,22 11,22 11,22 11,22 11,22 11,22 11,22 11,22 11,22 11,22 11,22 11,22 11,22 11,22 12,22 12,22 12,22 13,22 13,22 13,22 13,22 13,22 13,22 13,22 13,22 13,22 13,22 13,22 13,22 13,22 13,22 13,22 14,22 14,22 14,22 14,22 14,22 14,22 14,22 14,22 14,22 14,22 14,22 14,22 14,22 15,22 15,22 15,22 15,22 15,22 15,21 15,21 15,21 15,21 15,21 16,21 16,21 16,21 16,21 16,21 16,21 16,21 16,21 16,21 16,21 16,21 16,21 16,21 17,21 17,21 17,21 17,21 17,21 17,21 17,21 17,21 17,21 17,21 17,20 17,20 17,20 18,20 18,20 18,20 18,20 18,20 18,20 18,20 18,20 18,20 18,20 18,20 18,20 18,20 18,20 18,20 18,20 19,20 19,20 19,19 19,19 19,19 19,19 19,19 19,19 19,19 19,19 19,19 19,19 19,19 19,19 19,19 19,19 19,19 20,19 20,19 20,18 20,18 20,18 20,18 20,18 20,18 20,18 20,18 20,18 20,18 20,18 20,18 20,18 20,18 20,18 20,18 20,17 20,17 20,17 20,17 21,17 21,17 21,17 21,17 21,17 21,17 21,17 21,17 21,17 21,17 21,17 21,17 21,17 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,16 21,15 21,15 21,15 21,15 21,15 21,15 22,15 22,15 22,15 22,15 22,15 22,15 22,15 22,15 22,15 22,15 22,15 22,14 22,14 22,14 22,14 22,14 22,14 22,14 22,14 22,14 22,14 22,14 22,14 22,14 22,14 22,13 22,13 22,13 22,13 22,13 22,13 22,13 22,13 22,13 22,13 22,13 22,13 22,13 22,13 22,12 22,12 22,12 22,12 22,12 22,12 22,12 22,11 22,11 22,11 22,11 22,11 22,11 22,11 22,11 22,11 22,11 22,11 22,11 22,11 22,11 22,10 22,10 22,10 22,10 22,10 22,10 22,10 22,10 22,10 22,10 22,10 22,10 22,10 22,10 22,9 22,9 22,9 22,9 22,9 22,9 22,9 22,9 22,9 22,9 22,9 21,9 21,9 21,9 21,9 21,9 21,9 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,8 21,7 21,7 21,7 21,7 21,7 21,7 21,7 21,7 21,7 21,7 21,7 21,7 21,7 20,7 20,7 20,7 20,7 20,6 20,6 20,6 20,6 20,6 20,6 20,6 20,6 20,6 20,6 20,6 20,6 20,6 20,6 20,6 20,6 20,5 20,5 19,5 19,5 19,5 19,5 19,5 19,5 19,5 19,5 19,5 19,5 19,5 19,5 19,5 19,5 19,5 19,4 19,4 18,4 18,4 18,4 18,4 18,4 18,4 18,4 18,4 18,4 18,4 18,4 18,4 18,4 18,4 18,4 18,4 17,4 17,4 17,4 17,3 17,3 17,3 17,3 17,3 17,3 17,3 17,3 17,3 17,3 16,3 16,3 16,3 16,3 16,3 16,3 16,3 16,3 16,3 16,3 16,3 16,3 16,3 15,3 15,3 15,3 15,3 15,3 15,2 15,2 15,2 15,2 15,2 14,2 14,2 14,2 14,2 14,2 14,2 14,2 14,2 14,2 14,2 14,2 14,2 14,2 13,2 13,2 13,2 13,2 13,2 13,2 13,2 13,2 13,2 13,2 13,2 13,2 13,2 13,2 13,2 12,2 12,2 12,2 11,2 11,2 11,2 11,2 11,2 11,2 11,2 11,2 11,2 11,2 11,2 11,2 11,2 11,2 11,2 10,2 10,2 10,2 10,2 10,2 10,2 10,2 10,2 10,2 10,2 10,2 10,2 10,2 9,2 9,2 9,2 9,2 9,2 9,3 9,3 9,3 9,3 9,3 8,3 8,3 8,3 8,3 8,3 8,3 8,3 8,3 8,3 8,3 8,3 8,3 8,3 7,3 7,3 7,3 7,3 7,3 7,3 7,3 7,3 7,3 7,3 7,4 7,4 7,4 6,4 6,4 6,4 6,4 6,4 6,4 6,4 6,4 6,4 6,4 6,4 6,4 6,4 6,4 6,4 6,4 5,4 5,4 5,5 5,5 5,5 5,5 5,5 5,5 5,5 5,5 5,5 5,5 5,5 5,5 5,5 5,5 5,5 4,5 4,5 4,6 4,6 4,6 4,6 4,6 4,6 4,6 4,6 4,6 4,6 4,6 4,6 4,6 4,6 4,6 4,6 4,7 4,7 4,7 4,7 3,7 3,7 3,7 3,7 3,7 3,7 3,7 3,7 3,7 3,7 3,7 3,7 3,7 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,8 3,9 3,9 3,9 3,9 3,9 3,9 2,9 2,9 2,9 2,9 2,9 2,9 2,9 2,9 2,9 2,9 2,9 2,10 2,10 2,10 2,10 2,10 2,10 2,10 2,10 2,10 2,10 2,10 2,10 2,10 2,10 2,11 2,11 2,11 2,11 2,11 2,11 2,11 2,11 2,11 2,11 2,11 2,11 2,11 2,11 2,12 2,12 2,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '</svg>'
    )
