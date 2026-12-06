from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Media & Shaders'

import numpy as np

from manimlib.constants import BLUE_B, BLUE_D, BLUE_E, GREY_BROWN, DEFAULT_MOBJECT_COLOR
from manimlib.mobject.mobject import Mobject
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.utils.rate_functions import smooth

from typing import TYPE_CHECKING
from manimlib.typing import PositiveFloat

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import Opacity, StrokeWidth
    from typing import Callable, List, Iterable
    from manimlib.typing import ManimColor, Vect3, Self


class AnimatedBoundary(VGroup):
    def __init__(
        self,
        vmobject: VMobject,
        colors: List[ManimColor] = [BLUE_D, BLUE_B, BLUE_E, GREY_BROWN],
        max_stroke_width: StrokeWidth = 3.0,
        cycle_rate: float = 0.5,
        back_and_forth: bool = True,
        draw_rate_func: Callable[[float], float] = smooth,
        fade_rate_func: Callable[[float], float] = smooth,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.vmobject: VMobject = vmobject
        self.colors = colors
        self.max_stroke_width = max_stroke_width
        self.cycle_rate = cycle_rate
        self.back_and_forth = back_and_forth
        self.draw_rate_func = draw_rate_func
        self.fade_rate_func = fade_rate_func

        self.boundary_copies: list[VMobject] = [
            vmobject.copy().set_style(
                stroke_width=0,
                fill_opacity=0
            )
            for x in range(2)
        ]
        self.add(*self.boundary_copies)
        self.total_time: float = 0
        self.add_updater(
            lambda m, dt: self.update_boundary_copies(dt)
        )

    def update_boundary_copies(self, dt: float) -> Self:
        # Not actual time, but something which passes at
        # an altered rate to make the implementation below
        # cleaner
        time = self.total_time * self.cycle_rate
        growing, fading = self.boundary_copies
        colors = self.colors
        msw = self.max_stroke_width
        vmobject = self.vmobject

        index = int(time % len(colors))
        alpha = time % 1
        draw_alpha = self.draw_rate_func(alpha)
        fade_alpha = self.fade_rate_func(alpha)

        if self.back_and_forth and int(time) % 2 == 1:
            bounds = (1 - draw_alpha, 1)
        else:
            bounds = (0, draw_alpha)
        self.full_family_become_partial(growing, vmobject, *bounds)
        growing.set_stroke(colors[index], width=msw)

        if time >= 1:
            self.full_family_become_partial(fading, vmobject, 0, 1)
            fading.set_stroke(
                color=colors[index - 1],
                width=(1 - fade_alpha) * msw
            )

        self.total_time += dt
        return self

    def full_family_become_partial(
        self,
        mob1: VMobject,
        mob2: VMobject,
        a: float,
        b: float
    ) -> Self:
        family1 = mob1.family_members_with_points()
        family2 = mob2.family_members_with_points()
        for sm1, sm2 in zip(family1, family2):
            sm1.pointwise_become_partial(sm2, a, b)
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Q22.0 12.0 22.0 12.0Z" fill="none" stroke="#29ABCA" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 12.0Q22.0 10.0 21.2 8.2Q20.5 6.3 19.1 4.9Q17.7 3.5 15.8 2.8Q14.0 2.0 12.0 2.0Q10.0 2.0 8.2 2.8Q6.3 3.5 4.9 4.9Q3.5 6.3 2.8 8.2Q2.0 10.0 2.0 12.0Q2.0 14.0 2.8 15.8Q3.5 17.7 4.9 19.1Q6.3 20.5 8.2 21.2Q10.0 22.0 12.0 22.0Q14.0 22.0 15.8 21.2Q17.7 20.5 19.1 19.1Q20.5 17.7 21.2 15.8Q22.0 14.0 22.0 12.0Z" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class TracedPath(VMobject):
    def __init__(
        self,
        traced_point_func: Annotated[Callable[[], Vect3], Example('{selected}.get_center')],
        time_traced: float = np.inf,
        time_per_anchor: PositiveFloat = 1.0 / 15,
        stroke_color: ManimColor = DEFAULT_MOBJECT_COLOR,
        stroke_width: StrokeWidth | Iterable[float] = 2.0,
        stroke_opacity: Opacity = 1.0,
        **kwargs
    ):
        self.stroke_config = dict(
            color=stroke_color,
            width=stroke_width,
            opacity=stroke_opacity,
        )

        super().__init__(**kwargs)
        self.traced_point_func = traced_point_func
        self.time_traced = time_traced
        self.time_per_anchor = time_per_anchor
        self.time: float = 0
        self.traced_points: list[np.ndarray] = []
        self.add_updater(lambda m, dt: m.update_path(dt))

    def update_path(self, dt: float) -> Self:
        if dt == 0:
            return self
        point = self.traced_point_func().copy()
        self.traced_points.append(point)

        if self.time_traced < np.inf:
            n_relevant_points = int(self.time_traced / dt + 0.5)
            n_tps = len(self.traced_points)
            if n_tps < n_relevant_points:
                points = self.traced_points + [point] * (n_relevant_points - n_tps)
            else:
                points = self.traced_points[n_tps - n_relevant_points:]
            # Every now and then refresh the list
            if n_tps > 10 * n_relevant_points:
                self.traced_points = self.traced_points[-n_relevant_points:]
        else:
            points = self.traced_points

        if points:
            self.set_points_smoothly(points)

        self.set_stroke(**self.stroke_config)

        self.time += dt
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 19C5 9 9 7 11.5 12.5S17.5 17 19 7" stroke="#FFFF00" stroke-width="1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="19" cy="7" r="2.2" fill="#DDDDDD"/>'
        '</svg>'
    )


class TracingTail(TracedPath):
    def __init__(
        self,
        mobject_or_func: Mobject | Callable[[], np.ndarray],
        time_traced: float = 1.0,
        stroke_color: ManimColor = DEFAULT_MOBJECT_COLOR,
        stroke_width: StrokeWidth | Iterable[float] = (0, 3),
        stroke_opacity: Opacity | Iterable[float] = (0, 1),
        **kwargs
    ):
        if isinstance(mobject_or_func, Mobject):
            func = mobject_or_func.get_center
        else:
            func = mobject_or_func

        super().__init__(
            func,
            time_traced=time_traced,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            stroke_opacity=stroke_opacity,
            **kwargs
        )
        curr_point = self.traced_point_func()
        n_points = int(self.time_traced / self.time_per_anchor)
        self.traced_points: list[np.ndarray] = [curr_point.copy() for _ in range(n_points)]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 12L5 14.6" stroke="#58C4DD" stroke-opacity="0.3" stroke-width="1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M5 14.6L7 16.5" stroke="#58C4DD" stroke-opacity="0.4" stroke-width="1.3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M7 16.5L9 17" stroke="#58C4DD" stroke-opacity="0.5" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M9 17L11 16" stroke="#58C4DD" stroke-opacity="0.6" stroke-width="1.9" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M11 16L13 13.9" stroke="#58C4DD" stroke-opacity="0.7" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M13 13.9L15 11.2" stroke="#58C4DD" stroke-opacity="0.9" stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M15 11.2L17 8.7" stroke="#58C4DD" stroke-opacity="1" stroke-width="2.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="17" cy="8.7" r="2.2" fill="#DDDDDD"/>'
        '</svg>'
    )
