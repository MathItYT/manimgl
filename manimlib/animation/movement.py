from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Movement & Rotation'

from manimlib.animation.animation import Animation
from manimlib.utils.rate_functions import linear

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import Duration, RateFunction
    from typing import Callable, Sequence

    import numpy as np

    from manimlib.mobject.mobject import Mobject
    from manimlib.mobject.types.vectorized_mobject import VMobject


class Homotopy(Animation):
    apply_function_config: dict = dict()

    def __init__(
        self,
        homotopy: Annotated[Callable[[float, float, float, float], Sequence[float]], Example('lambda x, y, z, t: [x, y + 0.5 * np.sin(x + t * TAU), z]')],
        mobject: Mobject,
        run_time: Duration = 3.0,
        **kwargs
    ):
        """
        Homotopy is a function from
        (x, y, z, t) to (x', y', z')
        """
        self.homotopy = homotopy
        super().__init__(mobject, run_time=run_time, **kwargs)

    def function_at_time_t(self, t: float) -> Callable[[np.ndarray], Sequence[float]]:
        def result(p):
            return self.homotopy(*p, t)
        return result

    def interpolate_submobject(
        self,
        submob: Mobject,
        start: Mobject,
        alpha: float
    ) -> None:
        submob.match_points(start)
        submob.apply_function(
            self.function_at_time_t(alpha),
            **self.apply_function_config
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 2.3Q8.1 4.4 2.0 7.4Q2.0 13.5 2.0 19.6Q8.1 16.6 14.2 14.5Q14.2 8.4 14.2 2.3Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 9.5Q24.0 7.9 17.9 5.0Q17.9 11.1 17.9 17.2Q24.0 20.1 30.1 21.7Q30.1 15.6 30.1 9.5Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 3.0Q39.9 5.8 33.8 8.5Q33.8 14.6 33.8 20.7Q39.9 18.0 46.0 15.2Q46.0 9.1 46.0 3.0Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class SmoothedVectorizedHomotopy(Homotopy):
    apply_function_config: dict = dict(make_smooth=True)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M12.2 5.4Q8.1 5.1 4.0 8.8Q2.0 13.8 4.0 17.0Q8.1 17.3 12.2 13.6Q14.2 8.6 12.2 5.4Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M28.1 10.3Q24.0 6.7 19.9 7.2Q17.9 10.5 19.9 15.4Q24.0 18.9 28.1 18.4Q30.1 15.1 28.1 10.3Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M44.0 5.9Q39.9 5.7 35.8 9.6Q33.8 14.6 35.8 17.7Q39.9 17.9 44.0 14.1Q46.0 9.1 44.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ComplexHomotopy(Homotopy):
    def __init__(
        self,
        complex_homotopy: Annotated[Callable[[complex, float], complex], Example('lambda z, t: z * (1 + t)')],
        mobject: Mobject,
        **kwargs
    ):
        """
        Given a function form (z, t) -> w, where z and w
        are complex numbers and t is time, this animates
        the state over time
        """
        def homotopy(x, y, z, t):
            c = complex_homotopy(complex(x, y), t)
            return (c.real, c.imag, z)

        super().__init__(homotopy, mobject, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M11.3 8.8Q8.1 8.8 4.9 8.8Q4.9 12.0 4.9 15.2Q8.1 15.2 11.3 15.2Q11.3 12.0 11.3 8.8Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M28.9 7.1Q24.0 7.1 19.1 7.1Q19.1 12.0 19.1 16.9Q24.0 16.9 28.9 16.9Q28.9 12.0 28.9 7.1Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class PhaseFlow(Animation):
    def __init__(
        self,
        function: Annotated[Callable[[np.ndarray], np.ndarray], Example('lambda p: np.array([-p[1], p[0], 0])')],
        mobject: Mobject,
        virtual_time: float | None = None,
        suspend_mobject_updating: bool = False,
        rate_func: RateFunction = linear,
        run_time: Duration =3.0,
        **kwargs
    ):
        self.function = function
        self.virtual_time = virtual_time or run_time
        super().__init__(
            mobject,
            rate_func=rate_func,
            run_time=run_time,
            suspend_mobject_updating=suspend_mobject_updating,
            **kwargs
        )

    def interpolate_mobject(self, alpha: float) -> None:
        if hasattr(self, "last_alpha"):
            dt = self.virtual_time * (alpha - self.last_alpha)
            self.mobject.apply_function(
                lambda p: p + dt * self.function(p)
            )
        self.last_alpha = alpha

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M8.9 8.7Q6.9 9.9 4.8 11.2Q6.1 13.2 7.3 15.3Q9.3 14.1 11.4 12.8Q10.2 10.8 8.9 8.7Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.1 8.7Q20.9 11.8 20.7 14.9Q23.8 15.1 26.9 15.3Q27.1 12.2 27.3 9.1Q24.2 8.9 21.1 8.7Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M33.8 13.9Q37.8 16.0 41.8 18.1Q43.9 14.1 46.0 10.1Q42.0 8.0 38.0 5.9Q35.9 9.9 33.8 13.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class MoveAlongPath(Animation):
    def __init__(
        self,
        mobject: Mobject,
        path: VMobject,
        suspend_mobject_updating: bool = False,
        **kwargs
    ):
        self.path = path
        super().__init__(mobject, suspend_mobject_updating=suspend_mobject_updating, **kwargs)

    def interpolate_mobject(self, alpha: float) -> None:
        point = self.path.quick_point_from_proportion(
            self.rate_func(self.time_spanned_alpha(alpha))
        )
        self.mobject.move_to(point)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.0 7.5Q11.0 7.5 8.0 7.5Q8.0 10.5 8.0 13.5Q11.0 13.5 14.0 13.5Q14.0 10.5 14.0 7.5Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M23.9 10.5Q20.9 10.5 17.9 10.5Q17.9 13.5 17.9 16.5Q20.9 16.5 23.9 16.5Q23.9 13.5 23.9 10.5Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 8.7Q43.0 8.7 40.0 8.7Q40.0 11.7 40.0 14.7Q43.0 14.7 46.0 14.7Q46.0 11.7 46.0 8.7Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
