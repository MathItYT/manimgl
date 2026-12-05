from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = '2D Geometry'

from colour import Color

from manimlib.config import manim_config
from manimlib.constants import BLACK, RED, YELLOW, DEFAULT_MOBJECT_COLOR
from manimlib.constants import DL, DOWN, DR, LEFT, RIGHT, UL, UR
from manimlib.constants import SMALL_BUFF
from manimlib.mobject.geometry import Line
from manimlib.mobject.geometry import Rectangle
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.typing import StrokeWidth

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Opacity, StrokeWidth
    from typing import Sequence
    from manimlib.mobject.mobject import Mobject
    from manimlib.typing import ManimColor, Self


class SurroundingRectangle(Rectangle):
    def __init__(
        self,
        mobject: Mobject,
        buff: float = SMALL_BUFF,
        color: ManimColor = YELLOW,
        **kwargs
    ):
        super().__init__(color=color, **kwargs)
        self.buff = buff
        self.surround(mobject)
        if mobject.is_fixed_in_frame():
            self.fix_in_frame()

    def surround(self, mobject, buff=None) -> Self:
        self.mobject = mobject
        self.buff = buff if buff is not None else self.buff
        super().surround(mobject, self.buff)
        return self

    def set_buff(self, buff) -> Self:
        self.buff = buff
        self.surround(self.mobject)
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 2.0Q12.0 2.0 2.0 2.0Q2.0 12.0 2.0 22.0Q12.0 22.0 22.0 22.0Q22.0 12.0 22.0 2.0Z" fill="none" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class BackgroundRectangle(SurroundingRectangle):
    def __init__(
        self,
        mobject: Mobject,
        color: ManimColor = None,
        stroke_width: StrokeWidth = 0,
        stroke_opacity: Opacity = 0,
        fill_opacity: Opacity = 0.75,
        buff: float = 0,
        **kwargs
    ):
        if color is None:
            color = manim_config.camera.background_color
        super().__init__(
            mobject,
            color=color,
            stroke_width=stroke_width,
            stroke_opacity=stroke_opacity,
            fill_opacity=fill_opacity,
            buff=buff,
            **kwargs
        )
        self.original_fill_opacity = fill_opacity

    def pointwise_become_partial(self, mobject: Mobject, a: float, b: float) -> Self:
        self.set_fill(opacity=b * self.original_fill_opacity)
        return self

    def set_style(
        self,
        stroke_color: ManimColor | None = None,
        stroke_width: StrokeWidth | None = None,
        fill_color: ManimColor | None = None,
        fill_opacity: float | None = None,
        family: bool = True,
        **kwargs
    ) -> Self:
        # Unchangeable style, except for fill_opacity
        VMobject.set_style(
            self,
            stroke_color=BLACK,
            stroke_width=0,
            fill_color=BLACK,
            fill_opacity=fill_opacity
        )
        return self

    def get_fill_color(self) -> Color:
        return Color(self.color)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 2.0Q12.0 2.0 2.0 2.0Q2.0 12.0 2.0 22.0Q12.0 22.0 22.0 22.0Q22.0 12.0 22.0 2.0Z" fill="#FFFFFF" fill-opacity="0.75"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Cross(VGroup):
    def __init__(
        self,
        mobject: Mobject,
        stroke_color: ManimColor = RED,
        stroke_width: StrokeWidth | Sequence[float] = [0, 6, 0],
        **kwargs
    ):
        super().__init__(
            Line(UL, DR),
            Line(UR, DL),
        )
        self.insert_n_curves(20)
        self.replace(mobject, stretch=True)
        self.set_stroke(stroke_color, width=stroke_width)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 2.0Q2.5 2.5 3.0 3.0Q3.4 3.4 3.9 3.9Q4.4 4.4 4.9 4.9Q5.3 5.3 5.8 5.8Q6.3 6.3 6.8 6.8Q7.2 7.2 7.7 7.7Q8.2 8.2 8.7 8.7Q9.1 9.1 9.6 9.6Q10.1 10.1 10.6 10.6Q11.0 11.0 11.5 11.5Q12.0 12.0 12.5 12.5Q13.0 13.0 13.4 13.4Q13.9 13.9 14.4 14.4Q14.9 14.9 15.3 15.3Q15.8 15.8 16.3 16.3Q16.8 16.8 17.2 17.2Q17.7 17.7 18.2 18.2Q18.7 18.7 19.1 19.1Q19.6 19.6 20.1 20.1Q20.6 20.6 21.0 21.0Q21.5 21.5 22.0 22.0" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 2.0Q21.5 2.5 21.0 3.0Q20.6 3.4 20.1 3.9Q19.6 4.4 19.1 4.9Q18.7 5.3 18.2 5.8Q17.7 6.3 17.2 6.8Q16.8 7.2 16.3 7.7Q15.8 8.2 15.3 8.7Q14.9 9.1 14.4 9.6Q13.9 10.1 13.4 10.6Q13.0 11.0 12.5 11.5Q12.0 12.0 11.5 12.5Q11.0 13.0 10.6 13.4Q10.1 13.9 9.6 14.4Q9.1 14.9 8.7 15.3Q8.2 15.8 7.7 16.3Q7.2 16.8 6.8 17.2Q6.3 17.7 5.8 18.2Q5.3 18.7 4.9 19.1Q4.4 19.6 3.9 20.1Q3.4 20.6 3.0 21.0Q2.5 21.5 2.0 22.0" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Underline(Line):
    def __init__(
        self,
        mobject: Mobject,
        buff: float = SMALL_BUFF,
        stroke_color: ManimColor = DEFAULT_MOBJECT_COLOR,
        stroke_width: StrokeWidth | Sequence[float] = [0, 3, 3, 0],
        stretch_factor=1.2,
        **kwargs
    ):
        super().__init__(LEFT, RIGHT, **kwargs)
        if not isinstance(stroke_width, (float, int)):
            self.insert_n_curves(len(stroke_width) - 2)
        self.set_stroke(stroke_color, stroke_width)
        self.set_width(mobject.get_width() * stretch_factor)
        self.next_to(mobject, DOWN, buff=buff)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 12.0Q5.3 12.0 8.7 12.0Q12.0 12.0 15.3 12.0Q18.7 12.0 22.0 12.0" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
