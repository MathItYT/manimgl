from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = '2D Geometry'

from manimlib.constants import BLACK, GREY_E
from manimlib.constants import FRAME_HEIGHT
from manimlib.mobject.geometry import Rectangle
from manimlib.typing import UnsignedFloat

from typing import TYPE_CHECKING
from manimlib.typing import PositiveFloat
if TYPE_CHECKING:
    from manimlib.typing import Opacity, StrokeWidth
    from manimlib.typing import ManimColor


class ScreenRectangle(Rectangle):
    def __init__(
        self,
        aspect_ratio: PositiveFloat = 16.0 / 9.0,
        height: PositiveFloat = 4,
        **kwargs
    ):
        super().__init__(
            width=aspect_ratio * height,
            height=height,
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 6.4Q12.0 6.4 2.0 6.4Q2.0 12.0 2.0 17.6Q12.0 17.6 22.0 17.6Q22.0 12.0 22.0 6.4Z" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FullScreenRectangle(ScreenRectangle):
    def __init__(
        self,
        height: PositiveFloat = FRAME_HEIGHT,
        fill_color: ManimColor = GREY_E,
        fill_opacity: Opacity = 1,
        stroke_width: StrokeWidth = 0,
        **kwargs,
    ):
        super().__init__(
            height=height,
            fill_color=fill_color,
            fill_opacity=fill_opacity,
            stroke_width=stroke_width,
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 6.4Q12.0 6.4 2.0 6.4Q2.0 12.0 2.0 17.6Q12.0 17.6 22.0 17.6Q22.0 12.0 22.0 6.4Z" fill="#222222" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FullScreenFadeRectangle(FullScreenRectangle):
    def __init__(
        self,
        stroke_width: StrokeWidth = 0.0,
        fill_color: ManimColor = BLACK,
        fill_opacity: Opacity = 0.7,
        **kwargs,
    ):
        super().__init__(
            stroke_width=stroke_width,
            fill_color=fill_color,
            fill_opacity=fill_opacity,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 6.4Q12.0 6.4 2.0 6.4Q2.0 12.0 2.0 17.6Q12.0 17.6 22.0 17.6Q22.0 12.0 22.0 6.4Z" fill="#000000" fill-opacity="0.70"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
