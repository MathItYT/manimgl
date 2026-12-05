from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Indication'

import numpy as np

from manimlib.animation.animation import Animation
from manimlib.animation.composition import AnimationGroup
from manimlib.animation.composition import Succession
from manimlib.animation.creation import ShowCreation
from manimlib.animation.creation import ShowPartial
from manimlib.animation.fading import FadeOut
from manimlib.animation.fading import FadeIn
from manimlib.animation.movement import Homotopy
from manimlib.animation.transform import Transform
from manimlib.constants import FRAME_X_RADIUS, FRAME_Y_RADIUS
from manimlib.constants import ORIGIN, RIGHT, UP
from manimlib.constants import SMALL_BUFF
from manimlib.constants import DEG
from manimlib.constants import TAU
from manimlib.constants import GREY, YELLOW
from manimlib.mobject.geometry import Circle
from manimlib.mobject.geometry import Dot
from manimlib.mobject.geometry import Line
from manimlib.mobject.shape_matchers import SurroundingRectangle
from manimlib.mobject.shape_matchers import Underline
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.utils.bezier import interpolate
from manimlib.utils.rate_functions import smooth
from manimlib.utils.rate_functions import squish_rate_func
from manimlib.utils.rate_functions import there_and_back
from manimlib.utils.rate_functions import wiggle
from manimlib.typing import UnsignedFloat, UnsignedInt

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Angle, Duration, Opacity, RateFunction, StrokeWidth, Vect3
    from typing import Callable, Optional
    from manimlib.typing import ManimColor
    from manimlib.mobject.mobject import Mobject


class FocusOn(Transform):
    def __init__(
        self,
        focus_point: np.ndarray | Mobject,
        opacity: Opacity = 0.2,
        color: ManimColor = GREY,
        run_time: Duration = 2,
        remover: bool = True,
        **kwargs
    ):
        self.focus_point = focus_point
        self.opacity = opacity
        self.color = color
        # Initialize with blank mobject, while create_target
        # and create_starting_mobject handle the meat
        super().__init__(VMobject(), run_time=run_time, remover=remover, **kwargs)

    def create_target(self) -> Dot:
        little_dot = Dot(radius=0)
        little_dot.set_fill(self.color, opacity=self.opacity)
        little_dot.add_updater(lambda d: d.move_to(self.focus_point))
        return little_dot

    def create_starting_mobject(self) -> Dot:
        return Dot(
            radius=FRAME_X_RADIUS + FRAME_Y_RADIUS,
            stroke_width=0,
            fill_color=self.color,
            fill_opacity=0,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 12.0Q14.2 10.8 13.8 9.7Q13.3 8.5 12.4 7.7Q11.6 6.8 10.4 6.4Q9.3 5.9 8.1 5.9Q6.9 5.9 5.8 6.4Q4.6 6.8 3.8 7.7Q2.9 8.5 2.5 9.7Q2.0 10.8 2.0 12.0Q2.0 13.2 2.5 14.3Q2.9 15.5 3.8 16.3Q4.6 17.2 5.8 17.6Q6.9 18.1 8.1 18.1Q9.3 18.1 10.4 17.6Q11.6 17.2 12.4 16.3Q13.3 15.5 13.8 14.3Q14.2 13.2 14.2 12.0Z" fill="#888888" fill-opacity="0.01"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M26.6 12.0Q26.6 11.5 26.4 11.0Q26.2 10.5 25.9 10.1Q25.5 9.8 25.0 9.6Q24.5 9.4 24.0 9.4Q23.5 9.4 23.0 9.6Q22.5 9.8 22.1 10.1Q21.8 10.5 21.6 11.0Q21.4 11.5 21.4 12.0Q21.4 12.5 21.6 13.0Q21.8 13.5 22.1 13.9Q22.5 14.2 23.0 14.4Q23.5 14.6 24.0 14.6Q24.5 14.6 25.0 14.4Q25.5 14.2 25.9 13.9Q26.2 13.5 26.4 13.0Q26.6 12.5 26.6 12.0Z" fill="#888888" fill-opacity="0.12"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Z" fill="#888888" fill-opacity="0.20"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Indicate(Transform):
    def __init__(
        self,
        mobject: Mobject,
        scale_factor: float = 1.2,
        color: Optional[ManimColor] = YELLOW,
        rate_func: RateFunction = there_and_back,
        **kwargs
    ):
        self.scale_factor = scale_factor
        self.color = color
        super().__init__(mobject, rate_func=rate_func, **kwargs)

    def create_target(self) -> Mobject:
        target = self.mobject.copy()
        target.scale(self.scale_factor)
        if self.color is not None:
            target.set_color(self.color)
        return target

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M13.5 6.6Q8.1 6.6 2.7 6.6Q2.7 12.0 2.7 17.4Q8.1 17.4 13.5 17.4Q13.5 12.0 13.5 6.6Z" fill="#8DD797" fill-opacity="0.60" stroke="#D9F0A4" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#FEFE02" fill-opacity="0.60" stroke="#FFFF02" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M45.0 6.9Q39.9 6.9 34.8 6.9Q34.8 12.0 34.8 17.1Q39.9 17.1 45.0 17.1Q45.0 12.0 45.0 6.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Flash(AnimationGroup):
    def __init__(
        self,
        point: np.ndarray | Mobject,
        color: ManimColor = YELLOW,
        line_length: UnsignedFloat = 0.2,
        num_lines: UnsignedInt = 12,
        flash_radius: UnsignedFloat = 0.3,
        line_stroke_width: StrokeWidth = 3.0,
        run_time: Duration = 1.0,
        **kwargs
    ):
        self.point = point
        self.color = color
        self.line_length = line_length
        self.num_lines = num_lines
        self.flash_radius = flash_radius
        self.line_stroke_width = line_stroke_width

        self.lines = self.create_lines()
        animations = self.create_line_anims()
        super().__init__(
            *animations,
            group=self.lines,
            run_time=run_time,
            **kwargs,
        )

    def create_lines(self) -> VGroup:
        lines = VGroup()
        for angle in np.arange(0, TAU, TAU / self.num_lines):
            line = Line(ORIGIN, self.line_length * RIGHT)
            line.shift((self.flash_radius - self.line_length) * RIGHT)
            line.rotate(angle, about_point=ORIGIN)
            lines.add(line)
        lines.set_stroke(
            color=self.color,
            width=self.line_stroke_width
        )
        lines.add_updater(lambda l: l.move_to(self.point))
        return lines

    def create_line_anims(self) -> list[Animation]:
        return [
            ShowCreationThenDestruction(line)
            for line in self.lines
        ]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M10.1 12.0Q10.5 12.0 10.9 12.0" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.9 11.0Q10.2 10.8 10.5 10.6" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.1 10.2Q9.3 9.9 9.5 9.6" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.1 10.0Q8.1 9.6 8.1 9.3" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.1 10.2Q6.9 9.9 6.7 9.6" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.3 11.0Q6.0 10.8 5.7 10.6" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.1 12.0Q5.7 12.0 5.4 12.0" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.3 13.0Q6.0 13.2 5.7 13.4" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.1 13.8Q6.9 14.1 6.7 14.4" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.1 14.0Q8.1 14.4 8.1 14.7" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.1 13.8Q9.3 14.1 9.5 14.4" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.9 13.0Q10.2 13.2 10.5 13.4" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M26.0 12.0Q28.1 12.0 30.1 12.0" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M25.8 11.0Q27.5 10.0 29.3 8.9" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M25.0 10.2Q26.0 8.5 27.1 6.7" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M24.0 10.0Q24.0 7.9 24.0 5.9" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M23.0 10.2Q22.0 8.5 20.9 6.7" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.2 11.0Q20.5 10.0 18.7 8.9" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 12.0Q19.9 12.0 17.9 12.0" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.2 13.0Q20.5 14.0 18.7 15.1" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M23.0 13.8Q22.0 15.5 20.9 17.3" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M24.0 14.0Q24.0 16.1 24.0 18.1" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M25.0 13.8Q26.0 15.5 27.1 17.3" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M25.8 13.0Q27.5 14.0 29.3 15.1" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 12.0Q46.0 12.0 46.0 12.0Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M45.2 8.9Q45.2 8.9 45.2 8.9Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M42.9 6.7Q42.9 6.7 42.9 6.7Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.9 5.9Q39.9 5.9 39.9 5.9Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M36.8 6.7Q36.8 6.7 36.8 6.7Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M34.6 8.9Q34.6 8.9 34.6 8.9Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M33.8 12.0Q33.8 12.0 33.8 12.0Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M34.6 15.1Q34.6 15.1 34.6 15.1Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M36.8 17.3Q36.8 17.3 36.8 17.3Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.9 18.1Q39.9 18.1 39.9 18.1Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M42.9 17.3Q42.9 17.3 42.9 17.3Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M45.2 15.1Q45.2 15.1 45.2 15.1Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class CircleIndicate(Transform):
    def __init__(
        self,
        mobject: Mobject,
        scale_factor: float = 1.2,
        rate_func: RateFunction = there_and_back,
        stroke_color: ManimColor = YELLOW,
        stroke_width: StrokeWidth = 3.0,
        remover: bool = True,
        **kwargs
    ):
        circle = Circle(stroke_color=stroke_color, stroke_width=stroke_width)
        circle.surround(mobject)
        pre_circle = circle.copy().set_stroke(width=0)
        pre_circle.scale(1 / scale_factor)
        super().__init__(
            pre_circle, circle,
            rate_func=rate_func,
            remover=remover,
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M13.5 12.0Q13.5 10.9 13.1 9.9Q12.7 8.9 11.9 8.2Q11.2 7.4 10.2 7.0Q9.2 6.6 8.1 6.6Q7.0 6.6 6.0 7.0Q5.0 7.4 4.3 8.2Q3.5 8.9 3.1 9.9Q2.7 10.9 2.7 12.0Q2.7 13.1 3.1 14.1Q3.5 15.1 4.3 15.8Q5.0 16.6 6.0 17.0Q7.0 17.4 8.1 17.4Q9.2 17.4 10.2 17.0Q11.2 16.6 11.9 15.8Q12.7 15.1 13.1 14.1Q13.5 13.1 13.5 12.0Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 12.0Q30.1 10.8 29.6 9.7Q29.2 8.5 28.3 7.7Q27.5 6.8 26.3 6.4Q25.2 5.9 24.0 5.9Q22.8 5.9 21.7 6.4Q20.5 6.8 19.7 7.7Q18.8 8.5 18.4 9.7Q17.9 10.8 17.9 12.0Q17.9 13.2 18.4 14.3Q18.8 15.5 19.7 16.3Q20.5 17.2 21.7 17.6Q22.8 18.1 24.0 18.1Q25.2 18.1 26.3 17.6Q27.5 17.2 28.3 16.3Q29.2 15.5 29.6 14.3Q30.1 13.2 30.1 12.0Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M45.0 12.0Q45.0 11.0 44.6 10.0Q44.2 9.1 43.5 8.4Q42.8 7.7 41.8 7.3Q40.9 6.9 39.9 6.9Q38.9 6.9 37.9 7.3Q37.0 7.7 36.3 8.4Q35.6 9.1 35.2 10.0Q34.8 11.0 34.8 12.0Q34.8 13.0 35.2 14.0Q35.6 14.9 36.3 15.6Q37.0 16.3 37.9 16.7Q38.9 17.1 39.9 17.1Q40.9 17.1 41.8 16.7Q42.8 16.3 43.5 15.6Q44.2 14.9 44.6 14.0Q45.0 13.0 45.0 12.0Z" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ShowPassingFlash(ShowPartial):
    def __init__(
        self,
        mobject: Mobject,
        time_width: UnsignedFloat = 0.1,
        remover: bool = True,
        **kwargs
    ):
        self.time_width = time_width
        super().__init__(
            mobject,
            remover=remover,
            **kwargs
        )

    def get_bounds(self, alpha: float) -> tuple[float, float]:
        tw = self.time_width
        upper = interpolate(0, 1 + tw, alpha)
        lower = upper - tw
        upper = min(upper, 1)
        lower = max(lower, 0)
        return (lower, upper)

    def finish(self) -> None:
        super().finish()
        for submob, start in self.get_all_families_zipped():
            submob.pointwise_become_partial(start, 0, 1)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 4.3Q12.3 4.3 10.3 4.3Q10.3 4.3 10.3 4.3Q10.3 4.3 10.3 4.3Q10.3 4.3 10.3 4.3" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.9 19.7Q17.9 19.7 17.9 19.7Q17.9 19.7 17.9 19.7Q21.0 19.7 24.1 19.7Q24.1 19.7 24.1 19.7" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 4.3Q46.0 4.3 46.0 4.3Q46.0 4.3 46.0 4.3Q46.0 4.3 46.0 4.3Q46.0 4.3 46.0 4.3Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class VShowPassingFlash(Animation):
    def __init__(
        self,
        vmobject: VMobject,
        time_width: UnsignedFloat = 0.3,
        taper_width: UnsignedFloat = 0.05,
        remover: bool = True,
        **kwargs
    ):
        self.time_width = time_width
        self.taper_width = taper_width
        super().__init__(vmobject, remover=remover, **kwargs)
        self.mobject = vmobject

    def taper_kernel(self, x):
        if x < self.taper_width:
            return x
        elif x > 1 - self.taper_width:
            return 1.0 - x
        return 1.0

    def begin(self) -> None:
        # Compute an array of stroke widths for each submobject
        # which tapers out at either end
        self.submob_to_widths = dict()
        for sm in self.mobject.get_family():
            widths = sm.get_stroke_widths()
            self.submob_to_widths[hash(sm)] = np.array([
                width * self.taper_kernel(x)
                for width, x in zip(widths, np.linspace(0, 1, len(widths)))
            ])
        super().begin()

    def interpolate_submobject(
        self,
        submobject: VMobject,
        starting_sumobject: None,
        alpha: float
    ) -> None:
        widths = self.submob_to_widths[hash(submobject)]

        # Create a gaussian such that 3 sigmas out on either side
        # will equals time_width
        tw = self.time_width
        sigma = tw / 6
        mu = interpolate(-tw / 2, 1 + tw / 2, alpha)
        xs = np.linspace(0, 1, len(widths))
        zs = (xs - mu) / sigma
        gaussian = np.exp(-0.5 * zs * zs)
        gaussian[abs(xs - mu) > 3 * sigma] = 0

        if len(widths * gaussian) !=0:
            submobject.set_stroke(width=widths * gaussian)


    def finish(self) -> None:
        super().finish()
        for submob, start in self.get_all_families_zipped():
            submob.match_style(start)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FlashAround(VShowPassingFlash):
    def __init__(
        self,
        mobject: Mobject,
        time_width: UnsignedFloat = 1.0,
        taper_width: UnsignedFloat = 0.0,
        stroke_width: StrokeWidth = 4.0,
        color: ManimColor = YELLOW,
        buff: float = SMALL_BUFF,
        n_inserted_curves: UnsignedInt = 100,
        **kwargs
    ):
        path = self.get_path(mobject, buff)
        if mobject.is_fixed_in_frame():
            path.fix_in_frame()
        path.insert_n_curves(n_inserted_curves)
        path.set_points(path.get_points_without_null_curves())
        path.set_stroke(color, stroke_width)
        super().__init__(path, time_width=time_width, taper_width=taper_width, **kwargs)

    def get_path(self, mobject: Mobject, buff: float) -> SurroundingRectangle:
        return SurroundingRectangle(mobject, buff=buff)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14 6Q14 6 14 6Q14 6 13 6Q13 6 13 6Q13 6 12 6Q12 6 12 6Q12 6 11 6Q11 6 11 6Q11 6 10 6Q10 6 10 6Q10 6 10 6Q9 6 9 6Q9 6 9 6Q8 6 8 6Q8 6 8 6Q7 6 7 6Q7 6 7 6Q6 6 6 6Q6 6 6 6Q6 6 5 6Q5 6 5 6Q5 6 4 6Q4 6 4 6Q4 6 3 6Q3 6 3 6Q3 6 2 6Q2 6 2 6Q2 6 2 6Q2 7 2 7Q2 7 2 7Q2 8 2 8Q2 8 2 8Q2 8 2 9Q2 9 2 9Q2 9 2 10Q2 10 2 10Q2 10 2 11Q2 11 2 11Q2 11 2 12Q2 12 2 12Q2 12 2 12Q2 13 2 13Q2 13 2 13Q2 14 2 14Q2 14 2 14Q2 15 2 15Q2 15 2 15Q2 16 2 16Q2 16 2 16Q2 16 2 17Q2 17 2 17Q2 17 2 18Q2 18 2 18Q2 18 2 18Q3 18 3 18Q3 18 3 18Q4 18 4 18Q4 18 4 18Q5 18 5 18Q5 18 5 18Q6 18 6 18Q6 18 6 18Q6 18 7 18Q7 18 7 18Q7 18 8 18Q8 18 8 18Q8 18 9 18Q9 18 9 18Q9 18 10 18Q10 18 10 18Q10 18 10 18Q11 18 11 18Q11 18 11 18Q12 18 12 18Q12 18 12 18Q13 18 13 18Q13 18 13 18Q14 18 14 18Q14 18 14 18Q14 18 14 18Q14 17 14 17Q14 17 14 17Q14 16 14 16Q14 16 14 16Q14 16 14 15Q14 15 14 15Q14 15 14 14Q14 14 14 14Q14 14 14 13Q14 13 14 13Q14 13 14 12Q14 12 14 12Q14 12 14 12Q14 11 14 11Q14 11 14 11Q14 10 14 10Q14 10 14 10Q14 9 14 9Q14 9 14 9Q14 8 14 8Q14 8 14 8Q14 8 14 7Q14 7 14 7Q14 7 14 6Q14 6 14 6Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30 6Q30 6 30 6Q29 6 29 6Q29 6 29 6Q28 6 28 6Q28 6 28 6Q28 6 27 6Q27 6 27 6Q27 6 26 6Q26 6 26 6Q26 6 25 6Q25 6 25 6Q25 6 24 6Q24 6 24 6Q24 6 24 6Q23 6 23 6Q23 6 23 6Q22 6 22 6Q22 6 22 6Q21 6 21 6Q21 6 21 6Q20 6 20 6Q20 6 20 6Q20 6 19 6Q19 6 19 6Q19 6 18 6Q18 6 18 6Q18 6 18 6Q18 7 18 7Q18 7 18 7Q18 8 18 8Q18 8 18 8Q18 8 18 9Q18 9 18 9Q18 9 18 10Q18 10 18 10Q18 10 18 11Q18 11 18 11Q18 11 18 12Q18 12 18 12Q18 12 18 12Q18 13 18 13Q18 13 18 13Q18 14 18 14Q18 14 18 14Q18 15 18 15Q18 15 18 15Q18 16 18 16Q18 16 18 16Q18 16 18 17Q18 17 18 17Q18 17 18 18Q18 18 18 18Q18 18 18 18Q19 18 19 18Q19 18 19 18Q20 18 20 18Q20 18 20 18Q20 18 21 18Q21 18 21 18Q21 18 22 18Q22 18 22 18Q22 18 23 18Q23 18 23 18Q23 18 24 18Q24 18 24 18Q24 18 24 18Q25 18 25 18Q25 18 25 18Q26 18 26 18Q26 18 26 18Q27 18 27 18Q27 18 27 18Q28 18 28 18Q28 18 28 18Q28 18 29 18Q29 18 29 18Q29 18 30 18Q30 18 30 18Q30 18 30 18Q30 17 30 17Q30 17 30 17Q30 16 30 16Q30 16 30 16Q30 16 30 15Q30 15 30 15Q30 15 30 14Q30 14 30 14Q30 14 30 13Q30 13 30 13Q30 13 30 12Q30 12 30 12Q30 12 30 12Q30 11 30 11Q30 11 30 11Q30 10 30 10Q30 10 30 10Q30 9 30 9Q30 9 30 9Q30 8 30 8Q30 8 30 8Q30 8 30 7Q30 7 30 7Q30 7 30 6Q30 6 30 6Z" fill="none" stroke="#FFFF00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46 6Q46 6 46 6Q45 6 45 6Q45 6 45 6Q44 6 44 6Q44 6 44 6Q43 6 43 6Q43 6 43 6Q42 6 42 6Q42 6 42 6Q42 6 41 6Q41 6 41 6Q41 6 40 6Q40 6 40 6Q40 6 39 6Q39 6 39 6Q39 6 38 6Q38 6 38 6Q38 6 38 6Q37 6 37 6Q37 6 37 6Q36 6 36 6Q36 6 36 6Q35 6 35 6Q35 6 35 6Q34 6 34 6Q34 6 34 6Q34 6 34 6Q34 7 34 7Q34 7 34 7Q34 8 34 8Q34 8 34 8Q34 8 34 9Q34 9 34 9Q34 9 34 10Q34 10 34 10Q34 10 34 11Q34 11 34 11Q34 11 34 12Q34 12 34 12Q34 12 34 12Q34 13 34 13Q34 13 34 13Q34 14 34 14Q34 14 34 14Q34 15 34 15Q34 15 34 15Q34 16 34 16Q34 16 34 16Q34 16 34 17Q34 17 34 17Q34 17 34 18Q34 18 34 18Q34 18 34 18Q34 18 35 18Q35 18 35 18Q35 18 36 18Q36 18 36 18Q36 18 37 18Q37 18 37 18Q37 18 38 18Q38 18 38 18Q38 18 38 18Q39 18 39 18Q39 18 39 18Q40 18 40 18Q40 18 40 18Q41 18 41 18Q41 18 41 18Q42 18 42 18Q42 18 42 18Q42 18 43 18Q43 18 43 18Q43 18 44 18Q44 18 44 18Q44 18 45 18Q45 18 45 18Q45 18 46 18Q46 18 46 18Q46 18 46 18Q46 17 46 17Q46 17 46 17Q46 16 46 16Q46 16 46 16Q46 16 46 15Q46 15 46 15Q46 15 46 14Q46 14 46 14Q46 14 46 13Q46 13 46 13Q46 13 46 12Q46 12 46 12Q46 12 46 12Q46 11 46 11Q46 11 46 11Q46 10 46 10Q46 10 46 10Q46 9 46 9Q46 9 46 9Q46 8 46 8Q46 8 46 8Q46 8 46 7Q46 7 46 7Q46 7 46 6Q46 6 46 6Z" fill="none" stroke="#FFFF00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FlashUnder(FlashAround):
    def get_path(self, mobject: Mobject, buff: float) -> Underline:
        return Underline(mobject, buff=buff, stretch_factor=1.0)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M2 12Q2 12 2 12Q2 12 2 12Q2 12 2 12Q2 12 2 12Q3 12 3 12Q3 12 3 12Q3 12 3 12Q3 12 3 12Q3 12 3 12Q3 12 3 12Q3 12 3 12Q3 12 3 12Q3 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 5 12Q5 12 5 12Q5 12 5 12Q5 12 5 12Q5 12 5 12Q5 12 5 12Q5 12 5 12Q5 12 5 12Q5 12 5 12Q6 12 6 12Q6 12 6 12Q6 12 6 12Q6 12 6 12Q6 12 6 12Q6 12 6 12Q6 12 6 12Q6 12 6 12Q6 12 7 12Q7 12 7 12Q7 12 7 12Q7 12 7 12Q7 12 7 12Q7 12 7 12Q7 12 7 12Q7 12 7 12Q7 12 7 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q20 12 20 12Q20 12 20 12Q20 12 20 12Q20 12 20 12Q20 12 20 12Q20 12 20 12Q20 12 20 12Q20 12 20 12Q20 12 21 12Q21 12 21 12Q21 12 21 12Q21 12 21 12Q21 12 21 12Q21 12 21 12Q21 12 21 12Q21 12 21 12Q21 12 21 12Q22 12 22 12Q22 12 22 12Q22 12 22 12Q22 12 22 12Q22 12 22 12Q22 12 22 12Q22 12 22 12Q22 12 22 12Q22 12 23 12Q23 12 23 12Q23 12 23 12Q23 12 23 12Q23 12 23 12Q23 12 23 12Q23 12 23 12Q23 12 23 12Q23 12 23 12Q24 12 24 12Q24 12 24 12Q24 12 24 12Q24 12 24 12Q24 12 24 12Q24 12 24 12Q24 12 24 12Q24 12 24 12Q24 12 25 12Q25 12 25 12Q25 12 25 12Q25 12 25 12Q25 12 25 12Q25 12 25 12Q25 12 25 12Q25 12 25 12Q25 12 25 12Q26 12 26 12Q26 12 26 12Q26 12 26 12Q26 12 26 12Q26 12 26 12Q26 12 26 12Q26 12 26 12Q26 12 26 12Q26 12 27 12Q27 12 27 12Q27 12 27 12Q27 12 27 12Q27 12 27 12Q27 12 27 12Q27 12 27 12Q27 12 27 12Q27 12 27 12Q28 12 28 12Q28 12 28 12Q28 12 28 12Q28 12 28 12Q28 12 28 12Q28 12 28 12Q28 12 28 12Q28 12 28 12Q28 12 29 12Q29 12 29 12Q29 12 29 12Q29 12 29 12Q29 12 29 12Q29 12 29 12Q29 12 29 12Q29 12 29 12Q29 12 30 12Q30 12 30 12Q30 12 30 12Q30 12 30 12Q30 12 30 12Q30 12 30 12" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M34 12Q34 12 34 12Q34 12 34 12Q34 12 34 12Q34 12 34 12Q34 12 34 12Q34 12 34 12Q35 12 35 12Q35 12 35 12Q35 12 35 12Q35 12 35 12Q35 12 35 12Q35 12 35 12Q35 12 35 12Q35 12 35 12Q36 12 36 12Q36 12 36 12Q36 12 36 12Q36 12 36 12Q36 12 36 12Q36 12 36 12Q36 12 36 12Q36 12 36 12Q36 12 37 12Q37 12 37 12Q37 12 37 12Q37 12 37 12Q37 12 37 12Q37 12 37 12Q37 12 37 12Q37 12 37 12Q37 12 37 12Q38 12 38 12Q38 12 38 12Q38 12 38 12Q38 12 38 12Q38 12 38 12Q38 12 38 12Q38 12 38 12Q38 12 38 12Q38 12 39 12Q39 12 39 12Q39 12 39 12Q39 12 39 12Q39 12 39 12Q39 12 39 12Q39 12 39 12Q39 12 39 12Q39 12 39 12Q40 12 40 12Q40 12 40 12Q40 12 40 12Q40 12 40 12Q40 12 40 12Q40 12 40 12Q40 12 40 12Q40 12 40 12Q40 12 41 12Q41 12 41 12Q41 12 41 12Q41 12 41 12Q41 12 41 12Q41 12 41 12Q41 12 41 12Q41 12 41 12Q41 12 41 12Q42 12 42 12Q42 12 42 12Q42 12 42 12Q42 12 42 12Q42 12 42 12Q42 12 42 12Q42 12 42 12Q42 12 42 12Q42 12 43 12Q43 12 43 12Q43 12 43 12Q43 12 43 12Q43 12 43 12Q43 12 43 12Q43 12 43 12Q43 12 43 12Q43 12 43 12Q44 12 44 12Q44 12 44 12Q44 12 44 12Q44 12 44 12Q44 12 44 12Q44 12 44 12Q44 12 44 12Q44 12 44 12Q45 12 45 12Q45 12 45 12Q45 12 45 12Q45 12 45 12Q45 12 45 12Q45 12 45 12Q45 12 45 12Q45 12 45 12Q45 12 46 12Q46 12 46 12Q46 12 46 12Q46 12 46 12Q46 12 46 12" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ShowCreationThenDestruction(ShowPassingFlash):
    def __init__(self, vmobject: VMobject, time_width: UnsignedFloat = 2.0, **kwargs):
        super().__init__(vmobject, time_width=time_width, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q10.0 5.9 5.7 5.9Q5.7 5.9 5.7 5.9Q5.7 5.9 5.7 5.9Q5.7 5.9 5.7 5.9" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q46.0 5.9 46.0 5.9Q46.0 5.9 46.0 5.9Q46.0 5.9 46.0 5.9Q46.0 5.9 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ShowCreationThenFadeOut(Succession):
    def __init__(self, mobject: Mobject, remover: bool = True, **kwargs):
        super().__init__(
            ShowCreation(mobject),
            FadeOut(mobject),
            remover=remover,
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 7.5 2.0 9.2Q2.0 9.2 2.0 9.2Q2.0 9.2 2.0 9.2" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.59" stroke="#C7E9F1" stroke-opacity="0.99" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class AnimationOnSurroundingRectangle(AnimationGroup):
    RectAnimationType: type = Animation

    def __init__(
        self,
        mobject: Mobject,
        stroke_width: StrokeWidth = 2.0,
        stroke_color: ManimColor = YELLOW,
        buff: float = SMALL_BUFF,
        **kwargs
    ):
        rect = SurroundingRectangle(
            mobject,
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            buff=buff,
        )
        rect.add_updater(lambda r: r.move_to(mobject))
        super().__init__(self.RectAnimationType(rect, **kwargs))

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ShowPassingFlashAround(AnimationOnSurroundingRectangle):
    RectAnimationType = ShowPassingFlash

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 4.3Q12.3 4.3 10.3 4.3Q10.3 4.3 10.3 4.3Q10.3 4.3 10.3 4.3Q10.3 4.3 10.3 4.3" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.9 19.7Q17.9 19.7 17.9 19.7Q17.9 19.7 17.9 19.7Q21.0 19.7 24.1 19.7Q24.1 19.7 24.1 19.7" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 4.3Q46.0 4.3 46.0 4.3Q46.0 4.3 46.0 4.3Q46.0 4.3 46.0 4.3Q46.0 4.3 46.0 4.3Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ShowCreationThenDestructionAround(AnimationOnSurroundingRectangle):
    RectAnimationType = ShowCreationThenDestruction

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q10.0 5.9 5.7 5.9Q5.7 5.9 5.7 5.9Q5.7 5.9 5.7 5.9Q5.7 5.9 5.7 5.9" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q46.0 5.9 46.0 5.9Q46.0 5.9 46.0 5.9Q46.0 5.9 46.0 5.9Q46.0 5.9 46.0 5.9Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ShowCreationThenFadeAround(AnimationOnSurroundingRectangle):
    RectAnimationType = ShowCreationThenFadeOut

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 7.5 2.0 9.2Q2.0 9.2 2.0 9.2Q2.0 9.2 2.0 9.2" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="none" stroke="#FFFF00" stroke-opacity="0.99" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="none" stroke="#FFFF00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ApplyWave(Homotopy):
    def __init__(
        self,
        mobject: Mobject,
        direction: Vect3 = UP,
        amplitude: float = 0.2,
        run_time: Duration = 1.0,
        **kwargs
    ):

        left_x = mobject.get_left()[0]
        right_x = mobject.get_right()[0]
        vect = amplitude * direction

        def homotopy(x, y, z, t):
            alpha = (x - left_x) / (right_x - left_x)
            power = np.exp(2.0 * (alpha - 0.5))
            nudge = there_and_back(t**power)
            return np.array([x, y, z]) + nudge * vect

        super().__init__(homotopy, mobject, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 6.6Q8.1 6.6 2.0 5.3Q2.0 11.4 2.0 17.6Q8.1 18.8 14.2 18.8Q14.2 12.7 14.2 6.6Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.2 17.9 6.3Q17.9 12.4 17.9 18.5Q24.0 17.4 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 6.6Q39.9 6.6 33.8 6.6Q33.8 12.7 33.8 18.8Q39.9 18.8 46.0 18.8Q46.0 12.7 46.0 6.6Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class WiggleOutThenIn(Animation):
    def __init__(
        self,
        mobject: Mobject,
        scale_value: float = 1.1,
        rotation_angle: Angle = 0.01 * TAU,
        n_wiggles: UnsignedInt = 6,
        scale_about_point: np.ndarray | None = None,
        rotate_about_point: np.ndarray | None = None,
        run_time: Duration = 2,
        **kwargs
    ):
        self.scale_value = scale_value
        self.rotation_angle = rotation_angle
        self.n_wiggles = n_wiggles
        self.scale_about_point = scale_about_point
        self.rotate_about_point = rotate_about_point
        super().__init__(mobject, run_time=run_time, **kwargs)

    def get_scale_about_point(self) -> np.ndarray:
        return self.scale_about_point or self.mobject.get_center()

    def get_rotate_about_point(self) -> np.ndarray:
        return self.rotate_about_point or self.mobject.get_center()

    def interpolate_submobject(
        self,
        submobject: Mobject,
        starting_sumobject: Mobject,
        alpha: float
    ) -> None:
        submobject.match_points(starting_sumobject)
        submobject.scale(
            interpolate(1, self.scale_value, there_and_back(alpha)),
            about_point=self.get_scale_about_point()
        )
        submobject.rotate(
            wiggle(alpha, self.n_wiggles) * self.rotation_angle,
            about_point=self.get_rotate_about_point()
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M13.4 6.7Q8.1 6.7 2.8 6.7Q2.8 12.0 2.8 17.3Q8.1 17.3 13.4 17.3Q13.4 12.0 13.4 6.7Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 6.6Q24.3 6.2 18.6 5.9Q18.2 11.7 17.9 17.4Q23.7 17.8 29.4 18.1Q29.8 12.3 30.1 6.6Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M45.2 6.7Q39.9 6.7 34.6 6.7Q34.6 12.0 34.6 17.3Q39.9 17.3 45.2 17.3Q45.2 12.0 45.2 6.7Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class TurnInsideOut(Transform):
    def __init__(self, mobject: Mobject, path_arc: Angle = 90 * DEG, **kwargs):
        super().__init__(mobject, path_arc=path_arc, **kwargs)

    def create_target(self) -> Mobject:
        return self.mobject.copy().reverse_points()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 6.4 2.1 7.0Q2.0 12.6 2.0 18.1Q8.1 17.6 14.2 17.0Q14.2 11.4 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q26.5 10.8 22.8 15.7Q20.4 16.9 17.9 18.1Q21.5 13.2 25.2 8.3Q27.6 7.1 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q46.0 12.0 46.0 18.1Q39.9 18.1 33.8 18.1Q33.8 12.0 33.8 5.9Q39.9 5.9 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FlashyFadeIn(AnimationGroup):
    def __init__(self,
        vmobject: VMobject,
        stroke_width: StrokeWidth = 2.0,
        fade_lag: float = 0.0,
        time_width: UnsignedFloat = 1.0,
        **kwargs
    ):
        outline = vmobject.copy()
        outline.set_fill(opacity=0)
        outline.set_stroke(width=stroke_width, opacity=1)

        rate_func = kwargs.get("rate_func", smooth)
        super().__init__(
            FadeIn(vmobject, rate_func=squish_rate_func(rate_func, fade_lag, 1)),
            VShowPassingFlash(outline, time_width=time_width),
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.03" stroke="#C7E9F1" stroke-opacity="0.06" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.36" stroke="#C7E9F1" stroke-opacity="0.59" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
