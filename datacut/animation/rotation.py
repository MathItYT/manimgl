from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Movement & Rotation'

from datacut.animation.animation import Animation
from datacut.constants import ORIGIN, OUT
from datacut.constants import PI, TAU
from datacut.utils.rate_functions import linear
from datacut.utils.rate_functions import smooth

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datacut.typing import Angle, Duration, RateFunction, Vect3
    import numpy as np
    from typing import Callable
    from datacut.mobject.mobject import Mobject


class Rotating(Animation):
    def __init__(
        self,
        mobject: Mobject,
        angle: Angle = TAU,
        axis: Vect3 = OUT,
        about_point: np.ndarray | None = None,
        about_edge: np.ndarray | None = None,
        run_time: Duration = 5.0,
        rate_func: RateFunction = linear,
        suspend_mobject_updating: bool = False,
        **kwargs
    ):
        self.angle = angle
        self.axis = axis
        self.about_point = about_point
        self.about_edge = about_edge
        super().__init__(
            mobject,
            run_time=run_time,
            rate_func=rate_func,
            suspend_mobject_updating=suspend_mobject_updating,
            **kwargs
        )

    def begin(self) -> None:
        super().begin()
        if self.about_point is None and self.about_edge is not None:
            self._resolved_about_point = self.mobject.get_bounding_box_point(self.about_edge).copy()
        else:
            self._resolved_about_point = self.about_point

    def interpolate_mobject(self, alpha: float) -> None:
        pairs = zip(
            self.mobject.family_members_with_points(),
            self.starting_mobject.family_members_with_points(),
        )
        for sm1, sm2 in pairs:
            for key in sm1.pointlike_data_keys:
                sm1.data[key] = sm2.data[key]
        about_pt = getattr(self, "_resolved_about_point", self.about_point)
        self.mobject.rotate(
            self.rate_func(self.time_spanned_alpha(alpha)) * self.angle,
            axis=self.axis,
            about_point=about_pt,
            about_edge=None if about_pt is not None else self.about_edge,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M5.0 5.9Q3.5 10.5 2.0 15.1Q6.6 16.6 11.2 18.1Q12.7 13.5 14.2 8.9Q9.6 7.4 5.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.9 18.1Q25.5 16.6 30.1 15.1Q28.6 10.5 27.1 5.9Q22.5 7.4 17.9 8.9Q19.4 13.5 20.9 18.1Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M44.7 7.2Q39.9 7.2 35.0 7.2Q35.0 12.0 35.0 16.8Q39.9 16.8 44.7 16.8Q44.7 12.0 44.7 7.2Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Rotate(Rotating):
    def __init__(
        self,
        mobject: Mobject,
        angle: Angle = PI,
        axis: Vect3 = OUT,
        run_time: Duration = 1,
        rate_func: RateFunction = smooth,
        about_edge: Vect3 = ORIGIN,
        **kwargs
    ):
        super().__init__(
            mobject, angle, axis,
            run_time=run_time,
            rate_func=rate_func,
            about_edge=about_edge,
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M12.0 6.3Q7.2 7.2 2.4 8.1Q3.3 12.9 4.2 17.7Q9.0 16.8 13.8 15.9Q12.9 11.1 12.0 6.3Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.9 8.7Q19.3 13.4 20.7 18.1Q25.4 16.7 30.1 15.3Q28.7 10.6 27.3 5.9Q22.6 7.3 17.9 8.7Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M35.0 16.9Q39.9 16.9 44.8 16.9Q44.8 12.0 44.8 7.1Q39.9 7.1 35.0 7.1Q35.0 12.0 35.0 16.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
