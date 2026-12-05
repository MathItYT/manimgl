from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Drawings'

import numpy as np
import itertools as it
import random
import math

from manimlib.animation.composition import AnimationGroup
from manimlib.animation.rotation import Rotating
from manimlib.constants import BLACK
from manimlib.constants import BLUE_A
from manimlib.constants import BLUE_B
from manimlib.constants import BLUE_C
from manimlib.constants import BLUE_D
from manimlib.constants import DOWN
from manimlib.constants import DOWN
from manimlib.constants import FRAME_WIDTH
from manimlib.constants import GREEN
from manimlib.constants import GREEN_SCREEN
from manimlib.constants import GREEN_E
from manimlib.constants import GREY
from manimlib.constants import GREY_A
from manimlib.constants import GREY_B
from manimlib.constants import GREY_E
from manimlib.constants import LEFT
from manimlib.constants import LEFT
from manimlib.constants import MED_LARGE_BUFF
from manimlib.constants import MED_SMALL_BUFF
from manimlib.constants import ORIGIN
from manimlib.constants import OUT
from manimlib.constants import PI
from manimlib.constants import RED
from manimlib.constants import RED_E
from manimlib.constants import RIGHT
from manimlib.constants import SMALL_BUFF
from manimlib.constants import SMALL_BUFF
from manimlib.constants import UP
from manimlib.constants import UL
from manimlib.constants import UR
from manimlib.constants import DL
from manimlib.constants import DR
from manimlib.constants import WHITE
from manimlib.constants import YELLOW
from manimlib.constants import TAU
from manimlib.mobject.boolean_ops import Difference
from manimlib.mobject.boolean_ops import Union
from manimlib.mobject.geometry import Arc
from manimlib.mobject.geometry import Circle
from manimlib.mobject.geometry import Dot
from manimlib.mobject.geometry import Line
from manimlib.mobject.geometry import Polygon
from manimlib.mobject.geometry import Rectangle
from manimlib.mobject.geometry import RoundedRectangle
from manimlib.mobject.geometry import Square
from manimlib.mobject.geometry import AnnularSector
from manimlib.mobject.numbers import Integer
from manimlib.mobject.shape_matchers import SurroundingRectangle
from manimlib.mobject.three_dimensions import Prismify
from manimlib.mobject.three_dimensions import VCube
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.mobject.svg.text_mobject import Text
from manimlib.utils.bezier import interpolate
from manimlib.utils.iterables import adjacent_pairs
from manimlib.utils.rate_functions import linear
from manimlib.utils.space_ops import angle_of_vector
from manimlib.utils.space_ops import compass_directions
from manimlib.utils.space_ops import get_norm
from manimlib.utils.space_ops import midpoint
from manimlib.utils.space_ops import rotate_vector
from manimlib.typing import StrokeWidth, UnsignedFloat, UnsignedInt

from typing import TYPE_CHECKING
from manimlib.typing import PositiveFloat, PositiveInt

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import Angle, Duration, Opacity, RateFunction, StrokeWidth
    from typing import Tuple, Sequence, Callable
    from manimlib.typing import ManimColor, Vect3


class _FilledGlyph(VMobject):
    """
    A filled mark drawn from its own outline: OUTLINE lists the path as quadratic Bézier
    pieces, an anchor where it starts and then (handle, anchor) per piece, a handle of None
    making the piece straight.
    """
    OUTLINE: tuple = ()

    def __init__(
        self,
        height: PositiveFloat = 0.4,
        color: ManimColor = WHITE,
        fill_opacity: Opacity = 1.0,
        stroke_width: StrokeWidth = 0.0,
        **kwargs
    ):
        super().__init__(color=color, fill_opacity=fill_opacity, stroke_width=stroke_width, **kwargs)
        start, *pieces = self.OUTLINE
        self.start_new_path(np.array([*start, 0.0]))
        for handle, anchor in pieces:
            if handle is None:
                self.add_line_to(np.array([*anchor, 0.0]))
            else:
                self.add_quadratic_bezier_curve_to(np.array([*handle, 0.0]), np.array([*anchor, 0.0]))
        self.close_path()
        self.set_height(height)
        self.center()


class Checkmark(_FilledGlyph):
    # A heavy tick, its long stroke bowed a little like a pen's
    OUTLINE = (
        (0.00, 0.52),
        (None, (0.15, 0.67)),
        (None, (0.42, 0.40)),
        ((0.70, 0.64), (1.06, 1.00)),
        (None, (1.20, 0.87)),
        ((0.78, 0.42), (0.42, 0.03)),
        (None, (0.00, 0.52)),
    )

    def __init__(self, height: PositiveFloat = 0.4, color: ManimColor = GREEN, **kwargs):
        super().__init__(height=height, color=color, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 11.9Q3.2 10.7 4.5 9.4Q6.8 11.7 9.0 13.9Q13.7 9.9 19.7 3.9Q20.8 5.0 22.0 6.1Q15.0 13.6 9.0 20.1Q5.5 16.0 2.0 11.9Z" fill="#83C167" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Exmark(_FilledGlyph):
    # A cross of two bars, cut square at their ends
    OUTLINE = (
        (-0.50, -0.32),
        (None, (-0.32, -0.50)),
        (None, (0.00, -0.18)),
        (None, (0.32, -0.50)),
        (None, (0.50, -0.32)),
        (None, (0.18, 0.00)),
        (None, (0.50, 0.32)),
        (None, (0.32, 0.50)),
        (None, (0.00, 0.18)),
        (None, (-0.32, 0.50)),
        (None, (-0.50, 0.32)),
        (None, (-0.18, 0.00)),
        (None, (-0.50, -0.32)),
    )

    def __init__(self, height: PositiveFloat = 0.4, color: ManimColor = RED, **kwargs):
        super().__init__(height=height, color=color, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 18.4Q3.8 20.2 5.6 22.0Q8.8 18.8 12.0 15.6Q15.2 18.8 18.4 22.0Q20.2 20.2 22.0 18.4Q18.8 15.2 15.6 12.0Q18.8 8.8 22.0 5.6Q20.2 3.8 18.4 2.0Q15.2 5.2 12.0 8.4Q8.8 5.2 5.6 2.0Q3.8 3.8 2.0 5.6Q5.2 8.8 8.4 12.0Q5.2 15.2 2.0 18.4Z" fill="#FC6255" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Speedometer(VMobject):
    def __init__(
        self,
        arc_angle: Angle = 4 * PI / 3,
        num_ticks: UnsignedInt = 8,
        tick_length: UnsignedFloat = 0.2,
        needle_width: UnsignedFloat = 0.1,
        needle_height: UnsignedFloat = 0.8,
        needle_color: ManimColor = YELLOW,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.arc_angle = arc_angle
        self.num_ticks = num_ticks
        self.tick_length = tick_length
        self.needle_width = needle_width
        self.needle_height = needle_height
        self.needle_color = needle_color

        start_angle = PI / 2 + arc_angle / 2
        end_angle = PI / 2 - arc_angle / 2
        self.arc = Arc(
            start_angle=start_angle,
            angle=-self.arc_angle
        )
        self.add(self.arc)
        tick_angle_range = np.linspace(start_angle, end_angle, num_ticks)
        for index, angle in enumerate(tick_angle_range):
            vect = rotate_vector(RIGHT, angle)
            tick = Line((1 - tick_length) * vect, vect)
            label = Integer(10 * index)
            label.set_height(tick_length)
            label.shift((1 + tick_length) * vect)
            self.add(tick, label)

        needle = Polygon(
            LEFT, UP, RIGHT,
            stroke_width=0,
            fill_opacity=1,
            fill_color=self.needle_color
        )
        needle.stretch_to_fit_width(needle_width)
        needle.stretch_to_fit_height(needle_height)
        needle.rotate(start_angle - np.pi / 2, about_point=ORIGIN)
        self.add(needle)
        self.needle = needle

        self.center_offset = self.get_center()

    @classmethod
    async def create(
        cls,
        arc_angle: float = 4 * PI / 3,
        num_ticks: UnsignedInt = 8,
        tick_length: UnsignedFloat = 0.2,
        needle_width: UnsignedFloat = 0.1,
        needle_height: UnsignedFloat = 0.8,
        needle_color: ManimColor = YELLOW,
        **kwargs,
    ) -> Speedometer:
        import sys
        if sys.platform != "emscripten":
            return cls(
                arc_angle=arc_angle,
                num_ticks=num_ticks,
                tick_length=tick_length,
                needle_width=needle_width,
                needle_height=needle_height,
                needle_color=needle_color,
                **kwargs,
            )
        inst = cls.__new__(cls)
        VMobject.__init__(inst, **kwargs)
        inst.arc_angle = arc_angle
        inst.num_ticks = num_ticks
        inst.tick_length = tick_length
        inst.needle_width = needle_width
        inst.needle_height = needle_height
        inst.needle_color = needle_color

        start_angle = PI / 2 + arc_angle / 2
        end_angle = PI / 2 - arc_angle / 2
        inst.arc = Arc(start_angle=start_angle, angle=-inst.arc_angle)
        inst.add(inst.arc)
        tick_angle_range = np.linspace(start_angle, end_angle, num_ticks)
        for index, angle in enumerate(tick_angle_range):
            vect = rotate_vector(RIGHT, angle)
            tick = Line((1 - tick_length) * vect, vect)
            label = await Integer.create(10 * index)
            label.set_height(tick_length)
            label.shift((1 + tick_length) * vect)
            inst.add(tick, label)

        needle = Polygon(
            LEFT, UP, RIGHT,
            stroke_width=0,
            fill_opacity=1,
            fill_color=inst.needle_color
        )
        needle.stretch_to_fit_width(needle_width)
        needle.stretch_to_fit_height(needle_height)
        needle.rotate(start_angle - np.pi / 2, about_point=ORIGIN)
        inst.add(needle)
        inst.needle = needle
        inst.center_offset = inst.get_center()
        return inst

    def get_center(self):
        result = VMobject.get_center(self)
        if hasattr(self, "center_offset"):
            result -= self.center_offset
        return result

    def get_needle_tip(self):
        return self.needle.get_anchors()[1]

    def get_needle_angle(self):
        return angle_of_vector(
            self.get_needle_tip() - self.get_center()
        )

    def rotate_needle(self, angle):
        self.needle.rotate(angle, about_point=self.arc.get_arc_center())
        return self

    def move_needle_to_velocity(self, velocity):
        max_velocity = 10 * (self.num_ticks - 1)
        proportion = float(velocity) / max_velocity
        start_angle = np.pi / 2 + self.arc_angle / 2
        target_angle = start_angle - self.arc_angle * proportion
        self.rotate_needle(target_angle - self.get_needle_angle())
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="4,14 5,17 6,18 18,18 19,17 20,14 19,11 17,9 15,7 12,6 9,7 7,9 5,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="4,19 4,19 5,19 5,19 5,18 5,18 5,18 5,18 4,18 4,18 4,18 4,18 4,18" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="5,13 6,14 5,14" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="2,14 4,14 4,14 4,14 4,13 4,13 4,13 4,13 4,13 4,13 3,13 3,13 2,13" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="6,9 7,10 7,10" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="4,9 6,9 6,9 6,9 6,8 6,8 6,8 6,8 6,8 6,8 5,8 4,8 4,8 4,8 4,8" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="10,7 10,8 10,8" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="8,6 9,6 10,6 10,6 10,6 10,5 10,5 10,5 10,5 10,5 10,5 9,5 9,5 9,5 8,5 8,5 8,5" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="14,8 14,8 14,7" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="14,6 16,6 16,6 16,6 16,5 16,5 16,5 16,5 15,5 15,5 15,5 14,5 14,5 14,5 14,6" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="17,10 17,10 18,9" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="18,9 18,9 20,9 20,9 20,9 20,8 20,8 20,8 20,8 20,8 20,8 19,8 18,8 18,8" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="18,14 19,13 19,14" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="20,14 20,14 22,14 22,14 22,14 22,13 22,13 22,13 22,13 22,13 22,13 22,13 20,13 20,13 20,13 20,13" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="19,19 19,19 21,19 21,19 21,18 21,18 21,18 21,18 21,18 21,18 20,18 19,18 19,18 19,18" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="6,17 9,16 12,15 11,14 11,14 9,16" fill="#FFFF00" fill-opacity="0.70" stroke="#FFFF00" stroke-width="0.8"/>'
        '</svg>'
    )


class Laptop(VGroup):
    def __init__(
        self,
        width: PositiveFloat = 3,
        body_dimensions: Tuple[float, float, float] = (4.0, 3.0, 0.05),
        screen_thickness: UnsignedFloat = 0.01,
        keyboard_width_to_body_width: UnsignedFloat = 0.9,
        keyboard_height_to_body_height: UnsignedFloat = 0.5,
        screen_width_to_screen_plate_width: UnsignedFloat = 0.9,
        key_color_kwargs: dict = dict(
            stroke_width=0,
            fill_color=BLACK,
            fill_opacity=1,
        ),
        fill_opacity: Opacity = 1.0,
        stroke_width: StrokeWidth = 0.0,
        body_color: ManimColor = GREY_B,
        shaded_body_color: ManimColor = GREY,
        open_angle: Angle = np.pi / 4,
        **kwargs
    ):
        super().__init__(**kwargs)

        body = VCube(side_length=1)
        for dim, scale_factor in enumerate(body_dimensions):
            body.stretch(scale_factor, dim=dim)
        body.set_width(width)
        body.set_fill(shaded_body_color, opacity=1)
        body.sort(lambda p: p[2])
        body[-1].set_fill(body_color)
        screen_plate = body.copy()
        keyboard = VGroup(*[
            VGroup(*[
                Square(**key_color_kwargs)
                for x in range(12 - y % 2)
            ]).arrange(RIGHT, buff=SMALL_BUFF)
            for y in range(4)
        ]).arrange(DOWN, buff=MED_SMALL_BUFF)
        keyboard.stretch_to_fit_width(
            keyboard_width_to_body_width * body.get_width(),
        )
        keyboard.stretch_to_fit_height(
            keyboard_height_to_body_height * body.get_height(),
        )
        keyboard.next_to(body, OUT, buff=0.1 * SMALL_BUFF)
        keyboard.shift(MED_SMALL_BUFF * UP)
        body.add(keyboard)

        screen_plate.stretch(screen_thickness /
                             body_dimensions[2], dim=2)
        screen = Rectangle(
            stroke_width=0,
            fill_color=BLACK,
            fill_opacity=1,
        )
        screen.replace(screen_plate, stretch=True)
        screen.scale(screen_width_to_screen_plate_width)
        screen.next_to(screen_plate, OUT, buff=0.1 * SMALL_BUFF)
        screen_plate.add(screen)
        screen_plate.next_to(body, UP, buff=0)
        screen_plate.rotate(
            open_angle, RIGHT,
            about_point=screen_plate.get_bottom()
        )
        self.screen_plate = screen_plate
        self.screen = screen

        axis = Line(
            body.get_corner(UP + LEFT + OUT),
            body.get_corner(UP + RIGHT + OUT),
            color=BLACK,
            stroke_width=2
        )
        self.axis = axis

        self.add(body, screen_plate, axis)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,10 9,13 13,12 17,11 17,11 10,8 6,9 2,10" fill="#888888" fill-opacity="0.70" stroke="#888888" stroke-width="0.8"/>'
        '<polygon points="10,8 12,10 15,13 22,16 22,16 22,16 19,14 17,11 10,8" fill="#888888" fill-opacity="0.70" stroke="#888888" stroke-width="0.8"/>'
        '<polygon points="10,8 17,11 13,10" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '</svg>'
    )


class Clock(VGroup):
    def __init__(
        self,
        stroke_color: ManimColor = WHITE,
        stroke_width: StrokeWidth = 3.0,
        hour_hand_height: UnsignedFloat = 0.3,
        minute_hand_height: UnsignedFloat = 0.6,
        tick_length: UnsignedFloat = 0.1,
        **kwargs,
    ):
        style = dict(stroke_color=stroke_color, stroke_width=stroke_width)
        circle = Circle(**style)
        self.ticks = VGroup()
        for x, angle in enumerate(np.arange(0, TAU, TAU / 12)):
            point = math.cos(angle) * UP + math.sin(angle) * RIGHT
            length = tick_length
            if x % 3 == 0:
                length *= 2
            self.ticks.add(Line(point, (1 - length) * point, **style))
        self.hour_hand = Line(ORIGIN, hour_hand_height * UP, **style)
        self.minute_hand = Line(ORIGIN, minute_hand_height * UP, **style)

        super().__init__(
            circle, self.hour_hand, self.minute_hand, self.ticks
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 12.0Q22.0 10.0 21.2 8.2Q20.5 6.3 19.1 4.9Q17.7 3.5 15.8 2.8Q14.0 2.0 12.0 2.0Q10.0 2.0 8.2 2.8Q6.3 3.5 4.9 4.9Q3.5 6.3 2.8 8.2Q2.0 10.0 2.0 12.0Q2.0 14.0 2.8 15.8Q3.5 17.7 4.9 19.1Q6.3 20.5 8.2 21.2Q10.0 22.0 12.0 22.0Q14.0 22.0 15.8 21.2Q17.7 20.5 19.1 19.1Q20.5 17.7 21.2 15.8Q22.0 14.0 22.0 12.0Z" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 12.0Q12.0 10.5 12.0 9.0" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 12.0Q12.0 9.0 12.0 6.0" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 2.0Q12.0 3.0 12.0 4.0" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.0 3.3Q16.7 3.8 16.5 4.2" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.7 7.0Q20.2 7.3 19.8 7.5" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 12.0Q21.0 12.0 20.0 12.0" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.7 17.0Q20.2 16.7 19.8 16.5" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.0 20.7Q16.7 20.2 16.5 19.8" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 22.0Q12.0 21.0 12.0 20.0" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.0 20.7Q7.3 20.2 7.5 19.8" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.3 17.0Q3.8 16.7 4.2 16.5" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.0 12.0Q3.0 12.0 4.0 12.0" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.3 7.0Q3.8 7.3 4.2 7.5" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.0 3.3Q7.3 3.8 7.5 4.2" fill="none" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ClockPassesTime(AnimationGroup):
    def __init__(
        self,
        clock: Clock,
        run_time: Duration = 5.0,
        hours_passed: float = 12.0,
        rate_func: RateFunction = linear,
        **kwargs
    ):
        rot_kwargs = dict(
            axis=OUT,
            about_point=clock.get_center()
        )
        hour_radians = -hours_passed * 2 * PI / 12
        super().__init__(
            Rotating(
                clock.hour_hand,
                angle=hour_radians,
                **rot_kwargs
            ),
            Rotating(
                clock.minute_hand,
                angle=12 * hour_radians,
                **rot_kwargs
            ),
            group=clock,
            run_time=run_time,
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M4 20l4-1 11-11-3-3L5 16z M14 7l3 3" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class Bubble(VGroup):
    bubble_center_adjustment_factor = 0.125

    def __init__(
        self,
        content: str | VMobject | None = None,
        buff: float = 1.0,
        filler_shape: Tuple[float, float] = (3.0, 2.0),
        pin_point: Vect3 | None = None,
        direction: Vect3 = LEFT,
        add_content: bool = True,
        fill_color: ManimColor = BLACK,
        fill_opacity: Opacity = 0.8,
        stroke_color: ManimColor = WHITE,
        stroke_width: StrokeWidth = 3.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.direction = direction

        if content is None:
            content = Rectangle(*filler_shape)
            content.set_fill(opacity=0)
            content.set_stroke(width=0)
        elif isinstance(content, str):
            content = Text(content)
        self.content = content

        self.body = self.get_body(content, direction, buff)
        self.body.set_fill(fill_color, fill_opacity)
        self.body.set_stroke(stroke_color, stroke_width)
        self.add(self.body)

        if add_content:
            self.add(self.content)

        if pin_point is not None:
            self.pin_to(pin_point)

    @classmethod
    async def create(
        cls,
        content: str | VMobject | None = None,
        buff: float = 1.0,
        filler_shape: Tuple[float, float] = (3.0, 2.0),
        pin_point: Vect3 | None = None,
        direction: Vect3 = LEFT,
        add_content: bool = True,
        fill_color: ManimColor = BLACK,
        fill_opacity: float = 0.8,
        stroke_color: ManimColor = WHITE,
        stroke_width: StrokeWidth = 3.0,
        **kwargs
    ) -> Bubble:
        import inspect, sys
        if sys.platform == "emscripten" and isinstance(content, str):
            text_mob = Text.create(content)
            content = await text_mob if inspect.isawaitable(text_mob) else text_mob
        return cls(
            content=content,
            buff=buff,
            filler_shape=filler_shape,
            pin_point=pin_point,
            direction=direction,
            add_content=add_content,
            fill_color=fill_color,
            fill_opacity=fill_opacity,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            **kwargs,
        )

    def get_body(self, content: VMobject, direction: Vect3, buff: float) -> VMobject:
        # A rounded box around the content with a tail at its lower corner
        width = content.get_width() + min(buff, content.get_height())
        height = 1.35 * (content.get_height() + buff)
        box = RoundedRectangle(width=width, height=height * 0.8, corner_radius=min(width, height) * 0.2)
        # Counterclockwise like the box: wound the other way, the union would cut it out as a hole
        tail = Polygon(
            box.get_corner(DL) + RIGHT * width * 0.34 + UP * 0.05,
            box.get_corner(DL) + RIGHT * width * 0.18 + UP * 0.05,
            box.get_corner(DL) + DOWN * height * 0.2,
        )
        body = Union(box, tail)
        body.insert_n_curves(20)
        if direction[0] > 0:
            body.flip()
        body.move_to(content)
        body.shift(self.bubble_center_adjustment_factor * body.get_height() * DOWN)
        return body

    def get_tip(self):
        return self.get_corner(DOWN + self.direction)

    def get_bubble_center(self):
        factor = self.bubble_center_adjustment_factor
        return self.get_center() + factor * self.get_height() * UP

    def move_tip_to(self, point):
        self.shift(point - self.get_tip())
        return self

    def flip(self, axis=UP, only_body=True, **kwargs):
        super().flip(axis=axis, **kwargs)
        if only_body:
            # Flip in place, don't use kwargs
            self.content.flip(axis=axis)
        if abs(axis[1]) > 0:
            self.direction = -np.array(self.direction)
        return self

    def pin_to(self, mobject, auto_flip=False):
        mob_center = mobject.get_center()
        want_to_flip = np.sign(mob_center[0]) != np.sign(self.direction[0])
        if want_to_flip and auto_flip:
            self.flip()
        boundary_point = mobject.get_bounding_box_point(UP - self.direction)
        vector_from_center = 1.0 * (boundary_point - mob_center)
        self.move_tip_to(mob_center + vector_from_center)
        return self

    def position_mobject_inside(self, mobject, buff=MED_LARGE_BUFF):
        mobject.set_max_width(self.body.get_width() - 2 * buff)
        mobject.set_max_height(self.body.get_height() / 1.5 - 2 * buff)
        mobject.shift(self.get_bubble_center() - mobject.get_center())
        return mobject

    def add_content(self, mobject):
        self.position_mobject_inside(mobject)
        self.content = mobject
        return self.content

    def write(self, text):
        self.add_content(Text(text))
        return self

    async def write_async(self, text):
        import inspect
        text_mob = Text.create(text)
        if inspect.isawaitable(text_mob):
            text_mob = await text_mob
        self.add_content(text_mob)
        return self

    def resize_to_content(self, buff=1.0):  # TODO
        self.body.match_points(self.get_body(
            self.content, self.direction, buff
        ))

    def clear(self):
        self.remove(self.content)
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M21.9 6.0Q21.9 7.3 21.9 8.7Q21.9 10.0 21.9 11.3Q21.9 12.7 21.9 14.0Q21.9 14.9 21.6 15.6Q21.3 16.3 20.7 16.8Q20.1 17.4 19.4 17.7Q18.7 18.0 17.9 18.0Q16.7 18.0 15.6 18.0Q14.4 18.0 13.2 18.0Q12.0 18.0 10.8 18.0Q9.6 18.0 8.4 18.0Q7.4 18.7 6.3 19.3Q5.3 20.0 4.2 20.7Q3.2 21.3 2.1 22.0Q3.0 21.0 3.8 20.0Q4.7 19.0 5.5 18.0Q4.2 17.8 3.3 16.8Q2.7 16.3 2.4 15.6Q2.1 14.9 2.1 14.0Q2.1 12.7 2.1 11.3Q2.1 10.0 2.1 8.7Q2.1 7.3 2.1 6.0Q2.1 5.1 2.4 4.4Q2.7 3.7 3.3 3.2Q3.9 2.6 4.6 2.3Q5.3 2.0 6.1 2.0Q7.6 2.0 9.0 2.0Q10.5 2.0 12.0 2.0Q13.5 2.0 15.0 2.0Q16.4 2.0 17.9 2.0Q18.7 2.0 19.4 2.3Q20.1 2.6 20.7 3.2Q21.3 3.7 21.6 4.4Q21.9 5.1 21.9 6.0Z" fill="#000000" fill-opacity="0.80" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.4 4.6Q12.0 4.6 4.6 4.6Q4.6 9.5 4.6 14.4Q12.0 14.4 19.4 14.4Q19.4 9.5 19.4 4.6Z" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class SpeechBubble(Bubble):
    def __init__(
        self,
        content: str | VMobject | None = None,
        buff: float = MED_SMALL_BUFF,
        filler_shape: Tuple[float, float] = (2.0, 1.0),
        stem_height_to_bubble_height: UnsignedFloat = 0.5,
        stem_top_x_props: Tuple[float, float] = (0.2, 0.3),
        **kwargs
    ):
        self.stem_height_to_bubble_height = stem_height_to_bubble_height
        self.stem_top_x_props = stem_top_x_props
        super().__init__(content, buff, filler_shape, **kwargs)

    @classmethod
    async def create(
        cls,
        content: str | VMobject | None = None,
        buff: float = MED_SMALL_BUFF,
        filler_shape: Tuple[float, float] = (2.0, 1.0),
        stem_height_to_bubble_height: UnsignedFloat = 0.5,
        stem_top_x_props: Tuple[float, float] = (0.2, 0.3),
        **kwargs
    ) -> SpeechBubble:
        import inspect, sys
        if sys.platform == "emscripten" and isinstance(content, str):
            text_mob = Text.create(content)
            content = await text_mob if inspect.isawaitable(text_mob) else text_mob
        return cls(
            content=content,
            buff=buff,
            filler_shape=filler_shape,
            stem_height_to_bubble_height=stem_height_to_bubble_height,
            stem_top_x_props=stem_top_x_props,
            **kwargs,
        )

    def get_body(self, content: VMobject, direction: Vect3, buff: float) -> VMobject:
        rect = SurroundingRectangle(content, buff=buff)
        rect.round_corners()
        lp = rect.get_corner(DL)
        rp = rect.get_corner(DR)
        stem_height = self.stem_height_to_bubble_height * rect.get_height()
        low_prop, high_prop = self.stem_top_x_props
        # Counterclockwise like the rectangle, so the union fills it rather than cutting it out
        triangle = Polygon(
            interpolate(lp, rp, high_prop),
            interpolate(lp, rp, low_prop),
            lp + stem_height * DOWN,
        )
        result = Union(rect, triangle)
        result.insert_n_curves(20)
        if direction[0] > 0:
            result.flip()

        return result

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 6.0Q22.0 7.0 22.0 8.0Q22.0 9.0 22.0 10.0Q22.0 11.0 22.0 12.0Q22.0 13.2 21.1 14.1Q20.2 15.0 19.0 15.0Q17.9 15.0 16.8 15.0Q15.7 15.0 14.6 15.0Q13.5 15.0 12.4 15.0Q11.3 15.0 10.2 15.0Q9.1 15.0 8.0 15.0Q7.2 15.8 6.5 16.5Q5.8 17.2 5.0 18.0Q4.2 18.8 3.5 19.5Q2.8 20.2 2.0 21.0Q2.5 20.2 3.0 19.5Q3.5 18.8 4.0 18.0Q4.5 17.2 5.0 16.5Q5.5 15.8 6.0 15.0Q5.5 15.0 5.0 15.0Q3.8 15.0 2.9 14.1Q2.0 13.2 2.0 12.0Q2.0 11.0 2.0 10.0Q2.0 9.0 2.0 8.0Q2.0 7.0 2.0 6.0Q2.0 4.8 2.9 3.9Q3.8 3.0 5.0 3.0Q6.0 3.0 7.0 3.0Q8.0 3.0 9.0 3.0Q10.0 3.0 11.0 3.0Q12.0 3.0 13.0 3.0Q14.0 3.0 15.0 3.0Q16.0 3.0 17.0 3.0Q18.0 3.0 19.0 3.0Q20.2 3.0 21.1 3.9Q22.0 4.8 22.0 6.0Z" fill="#000000" fill-opacity="0.80" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.0 5.0Q12.0 5.0 4.0 5.0Q4.0 9.0 4.0 13.0Q12.0 13.0 20.0 13.0Q20.0 9.0 20.0 5.0Z" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ThoughtBubble(Bubble):
    def __init__(
        self,
        content: str | VMobject | None = None,
        buff: float = SMALL_BUFF,
        filler_shape: Tuple[float, float] = (2.0, 1.0),
        bulge_radius: PositiveFloat = 0.35,
        bulge_overlap: float = 0.25,
        noise_factor: float = 0.1,
        circle_radii: list[float] = [0.1, 0.15, 0.2],
        **kwargs
    ):
        self.bulge_radius = bulge_radius
        self.bulge_overlap = bulge_overlap
        self.noise_factor = noise_factor
        self.circle_radii = circle_radii
        super().__init__(content, buff, filler_shape, **kwargs)

    @classmethod
    async def create(
        cls,
        content: str | VMobject | None = None,
        buff: float = SMALL_BUFF,
        filler_shape: Tuple[float, float] = (2.0, 1.0),
        bulge_radius: UnsignedFloat = 0.35,
        bulge_overlap: float = 0.25,
        noise_factor: float = 0.1,
        circle_radii: list[float] = [0.1, 0.15, 0.2],
        **kwargs
    ) -> ThoughtBubble:
        import inspect, sys
        if sys.platform == "emscripten" and isinstance(content, str):
            text_mob = Text.create(content)
            content = await text_mob if inspect.isawaitable(text_mob) else text_mob
        return cls(
            content=content,
            buff=buff,
            filler_shape=filler_shape,
            bulge_radius=bulge_radius,
            bulge_overlap=bulge_overlap,
            noise_factor=noise_factor,
            circle_radii=circle_radii,
            **kwargs,
        )

    def get_body(self, content: VMobject, direction: Vect3, buff: float) -> VMobject:
        rect = SurroundingRectangle(content, buff)
        perimeter = rect.get_arc_length()
        radius = self.bulge_radius
        step = (1 - self.bulge_overlap) * (2 * radius)
        nf = self.noise_factor
        corners = [rect.get_corner(v) for v in [DL, UL, UR, DR]]
        points = []
        for c1, c2 in adjacent_pairs(corners):
            n_alphas = int(get_norm(c1 - c2) / step) + 1
            for alpha in np.linspace(0, 1, n_alphas):
                points.append(interpolate(
                    c1, c2, alpha + nf * (step / n_alphas) * (random.random() - 0.5)
                ))

        cloud = Union(rect, *(
            # Add bulges
            Circle(radius=radius * (1 + nf * random.random())).move_to(point)
            for point in points
        ))
        cloud.set_stroke(WHITE, 2)

        circles = VGroup(Circle(radius=radius) for radius in self.circle_radii)
        circ_buff = 0.25 * self.circle_radii[0]
        circles.arrange(UR, buff=circ_buff)
        circles[1].shift(circ_buff * DR)
        circles.next_to(cloud, DOWN, 4 * circ_buff, aligned_edge=LEFT)
        circles.set_stroke(WHITE, 2)

        result = VGroup(*circles, cloud)

        if direction[0] > 0:
            result.flip()

        return result

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3.5 21.3Q3.5 21.2 3.5 21.1Q3.4 21.0 3.3 20.9Q3.2 20.8 3.1 20.7Q3.0 20.7 2.9 20.7Q2.7 20.7 2.6 20.7Q2.5 20.8 2.4 20.9Q2.3 21.0 2.2 21.1Q2.2 21.2 2.2 21.3Q2.2 21.5 2.2 21.6Q2.3 21.7 2.4 21.8Q2.5 21.9 2.6 21.9Q2.7 22.0 2.9 22.0Q3.0 22.0 3.1 21.9Q3.2 21.9 3.3 21.8Q3.4 21.7 3.5 21.6Q3.5 21.5 3.5 21.3Z" fill="#000000" fill-opacity="0.80" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5.8 19.7Q5.8 19.5 5.8 19.3Q5.7 19.1 5.5 19.0Q5.4 18.8 5.2 18.8Q5.0 18.7 4.8 18.7Q4.6 18.7 4.5 18.8Q4.3 18.8 4.1 19.0Q4.0 19.1 3.9 19.3Q3.9 19.5 3.9 19.7Q3.9 19.9 3.9 20.1Q4.0 20.2 4.1 20.4Q4.3 20.5 4.5 20.6Q4.6 20.7 4.8 20.7Q5.0 20.7 5.2 20.6Q5.4 20.5 5.5 20.4Q5.7 20.2 5.8 20.1Q5.8 19.9 5.8 19.7Z" fill="#000000" fill-opacity="0.80" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.5 17.0Q8.5 16.8 8.4 16.5Q8.3 16.3 8.1 16.1Q7.9 15.9 7.7 15.8Q7.4 15.7 7.2 15.7Q6.9 15.7 6.7 15.8Q6.4 15.9 6.2 16.1Q6.0 16.3 5.9 16.5Q5.8 16.8 5.8 17.0Q5.8 17.3 5.9 17.5Q6.0 17.8 6.2 18.0Q6.4 18.2 6.7 18.3Q6.9 18.4 7.2 18.4Q7.4 18.4 7.7 18.3Q7.9 18.2 8.1 18.0Q8.3 17.8 8.4 17.5Q8.5 17.3 8.5 17.0Z" fill="#000000" fill-opacity="0.80" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.8 4.6Q21.8 4.6 21.8 4.6Q21.8 5.1 21.6 5.5Q21.4 6.0 21.1 6.3Q20.9 6.5 20.7 6.6Q20.9 6.7 21.0 6.8Q21.3 7.2 21.5 7.6Q21.7 8.1 21.7 8.6Q21.7 9.0 21.5 9.5Q21.3 9.9 21.0 10.3Q20.9 10.4 20.7 10.5Q20.9 10.6 21.0 10.8Q21.4 11.1 21.6 11.6Q21.8 12.1 21.8 12.5Q21.8 13.0 21.6 13.5Q21.4 14.0 21.0 14.3Q20.7 14.7 20.2 14.8Q19.8 15.0 19.3 15.0Q18.8 15.0 18.3 14.8Q17.9 14.7 17.5 14.3Q17.5 14.2 17.4 14.2Q17.4 14.2 17.4 14.2Q17.0 14.5 16.6 14.7Q16.2 14.9 15.7 14.9Q15.2 14.9 14.8 14.7Q14.4 14.5 14.0 14.2Q14.0 14.1 13.9 14.1Q13.8 14.2 13.7 14.3Q13.4 14.7 12.9 14.8Q12.4 15.0 11.9 15.0Q11.4 15.0 11.0 14.8Q10.5 14.7 10.1 14.3Q10.1 14.3 10.1 14.2Q9.7 14.5 9.3 14.7Q8.9 14.9 8.4 14.9Q7.9 14.9 7.5 14.7Q7.0 14.5 6.7 14.2Q6.6 14.2 6.6 14.1Q6.5 14.2 6.5 14.3Q6.1 14.6 5.6 14.8Q5.2 15.0 4.7 15.0Q4.2 15.0 3.8 14.8Q3.3 14.6 3.0 14.3Q2.9 14.2 2.9 14.2Q2.6 13.9 2.4 13.4Q2.2 13.0 2.2 12.5Q2.2 12.0 2.4 11.6Q2.6 11.1 2.9 10.8Q3.1 10.6 3.3 10.4Q3.2 10.3 3.0 10.2Q2.7 9.9 2.5 9.4Q2.3 9.0 2.3 8.5Q2.3 8.1 2.5 7.6Q2.7 7.2 3.0 6.9Q3.2 6.7 3.3 6.6Q3.1 6.5 2.9 6.3Q2.6 6.0 2.4 5.5Q2.2 5.0 2.2 4.5Q2.2 4.0 2.4 3.6Q2.6 3.1 2.9 2.7Q3.3 2.4 3.8 2.2Q4.2 2.0 4.7 2.0Q5.2 2.0 5.7 2.2Q6.2 2.4 6.5 2.7Q6.6 2.8 6.6 2.8Q6.6 2.8 6.6 2.8Q6.9 2.4 7.4 2.3Q7.8 2.1 8.3 2.1Q8.8 2.1 9.3 2.3Q9.7 2.4 10.1 2.8Q10.1 2.8 10.2 2.9Q10.2 2.9 10.2 2.8Q10.6 2.5 11.0 2.3Q11.4 2.1 11.9 2.1Q12.4 2.1 12.8 2.3Q13.3 2.5 13.6 2.8Q13.7 2.9 13.8 3.0Q13.8 2.9 13.9 2.8Q14.3 2.5 14.7 2.3Q15.2 2.1 15.7 2.1Q16.1 2.1 16.6 2.3Q17.0 2.5 17.4 2.8Q17.4 2.8 17.4 2.9Q17.5 2.8 17.5 2.8Q17.9 2.4 18.3 2.2Q18.8 2.0 19.3 2.0Q19.8 2.0 20.3 2.2Q20.7 2.4 21.1 2.8Q21.4 3.1 21.6 3.6Q21.8 4.1 21.8 4.6Z" fill="#000000" fill-opacity="0.80" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18.6 5.2Q12.0 5.2 5.4 5.2Q5.4 8.5 5.4 11.8Q12.0 11.8 18.6 11.8Q18.6 8.5 18.6 5.2Z" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Piano(VGroup):
    def __init__(
        self,
        n_white_keys: PositiveInt = 52,
        black_pattern = [0, 2, 3, 5, 6],
        white_keys_per_octave: PositiveInt = 7,
        white_key_dims = (0.15, 1.0),
        black_key_dims = (0.1, 0.66),
        key_buff = 0.02,
        white_key_color: ManimColor = WHITE,
        black_key_color: ManimColor = GREY_E,
        total_width: PositiveFloat = 13,
        **kwargs
    ):
        self.n_white_keys = n_white_keys
        self.black_pattern = black_pattern
        self.white_keys_per_octave = white_keys_per_octave
        self.white_key_dims = white_key_dims
        self.black_key_dims = black_key_dims
        self.key_buff = key_buff
        self.white_key_color = white_key_color
        self.black_key_color = black_key_color
        self.total_width = total_width

        super().__init__(**kwargs)
        self.add_white_keys()
        self.add_black_keys()
        self.sort_keys()
        self[:-1].reverse_points()
        self.set_width(self.total_width)

    def add_white_keys(self):
        key = Rectangle(*self.white_key_dims)
        key.set_fill(self.white_key_color, 1)
        key.set_stroke(width=0)
        self.white_keys = key.get_grid(1, self.n_white_keys, buff=self.key_buff)
        self.add(*self.white_keys)

    def add_black_keys(self):
        key = Rectangle(*self.black_key_dims)
        key.set_fill(self.black_key_color, 1)
        key.set_stroke(width=0)

        self.black_keys = VGroup()
        for i in range(len(self.white_keys) - 1):
            if i % self.white_keys_per_octave not in self.black_pattern:
                continue
            wk1 = self.white_keys[i]
            wk2 = self.white_keys[i + 1]
            bk = key.copy()
            bk.move_to(midpoint(wk1.get_top(), wk2.get_top()), UP)
            big_bk = bk.copy()
            big_bk.stretch((bk.get_width() + self.key_buff) / bk.get_width(), 0)
            big_bk.stretch((bk.get_height() + self.key_buff) / bk.get_height(), 1)
            big_bk.move_to(bk, UP)
            for wk in wk1, wk2:
                wk.become(Difference(wk, big_bk).match_style(wk))
            self.black_keys.add(bk)
        self.add(*self.black_keys)

    def sort_keys(self):
        self.sort(lambda p: p[0])

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2 12Q2 12 2 12Q2 12 2 11Q2 11 2 11Q2 12 2 13Q2 13 2 13Q2 13 2 12Q2 12 2 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3 11Q3 12 3 12Q3 12 3 12Q3 12 3 11Q3 11 3 11Z" fill="#222222" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4 12Q4 12 4 12Q4 12 4 11Q4 11 4 11Q4 12 4 13Q4 13 4 13Q4 13 4 12Q4 12 4 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5 11Q5 11 5 11Q5 12 5 12Q5 12 5 12Q5 13 5 13Q5 13 5 13Q5 13 5 12Q5 12 5 12Q5 12 5 11Q5 11 5 11Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6 11Q6 12 6 12Q6 12 6 12Q6 12 6 11Q6 11 6 11Z" fill="#222222" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7 12Q7 12 7 12Q7 12 7 11Q7 11 7 11Q7 12 7 13Q7 13 7 13Q7 13 7 12Q7 12 7 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8 11Q8 11 8 11Q8 12 8 12Q8 12 8 12Q8 13 8 13Q8 13 8 13Q8 13 8 12Q8 12 8 12Q8 12 8 11Q8 11 8 11Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9 11Q9 12 9 12Q9 12 9 12Q9 12 9 11Q9 11 9 11Z" fill="#222222" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10 12Q10 12 10 12Q10 12 10 11Q10 11 10 11Q10 12 10 13Q10 13 10 13Q10 13 10 12Q10 12 10 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11 11Q11 11 11 11Q11 12 11 12Q10 12 10 12Q10 13 10 13Q11 13 11 13Q11 13 11 12Q11 12 11 12Q11 12 11 11Q11 11 11 11Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 11Q12 12 12 12Q12 12 11 12Q11 12 11 11Q12 11 12 11Z" fill="#222222" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 12Q13 12 13 12Q13 12 13 11Q13 11 12 11Q12 12 12 13Q13 13 13 13Q13 13 13 12Q13 12 13 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 11Q13 11 13 11Q13 12 13 12Q13 12 13 12Q13 13 13 13Q13 13 14 13Q14 13 14 12Q14 12 13 12Q13 12 13 11Q13 11 13 11Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15 11Q15 12 15 12Q14 12 14 12Q14 12 14 11Q14 11 15 11Z" fill="#222222" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16 12Q16 12 15 12Q15 12 15 11Q15 11 15 11Q15 12 15 13Q15 13 16 13Q16 13 16 12Q16 12 16 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16 11Q16 11 16 11Q16 12 16 12Q16 12 16 12Q16 13 16 13Q16 13 16 13Q16 13 16 12Q16 12 16 12Q16 12 16 11Q16 11 16 11Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17 11Q17 12 17 12Q17 12 17 12Q17 12 17 11Q17 11 17 11Z" fill="#222222" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18 12Q18 12 18 12Q18 12 18 11Q18 11 18 11Q18 12 18 13Q18 13 18 13Q18 13 18 12Q18 12 18 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19 11Q19 11 19 11Q19 12 19 12Q19 12 19 12Q19 13 19 13Q19 13 19 13Q19 13 19 12Q19 12 19 12Q19 12 19 11Q19 11 19 11Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20 11Q20 12 20 12Q20 12 20 12Q20 12 20 11Q20 11 20 11Z" fill="#222222" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21 12Q21 12 21 12Q21 12 21 11Q21 11 21 11Q21 12 21 13Q21 13 21 13Q21 13 21 12Q21 12 21 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22 11Q22 11 22 11Q22 12 22 12Q22 12 22 12Q22 13 22 13Q22 13 22 13Q22 13 22 12Q22 12 22 12Q22 12 22 11Q22 11 22 11Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Piano3D(VGroup):
    def __init__(
        self,
        shading: Tuple[float, float, float] = (1.0, 0.2, 0.2),
        stroke_width: StrokeWidth = 0.25,
        stroke_color: ManimColor = BLACK,
        key_depth: UnsignedFloat = 0.1,
        black_key_shift: float = 0.05,
        piano_2d_config: dict = dict(
            white_key_color=GREY_A,
            key_buff=0.001
        ),
        **kwargs
    ):
        piano_2d = Piano(**piano_2d_config)
        super().__init__(*(
            Prismify(key, key_depth)
            for key in piano_2d
        ))
        self.set_stroke(stroke_color, stroke_width)
        self.set_shading(*shading)
        self.apply_depth_test()

        # Elevate black keys
        for i, key in enumerate(self):
            if piano_2d[i] in piano_2d.black_keys:
                key.shift(black_key_shift * OUT)
                key.set_color(BLACK)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,13 2,13 2,12 2,11 2,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="2,12 3,12 3,11 2,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="2,13 3,13 3,11 3,11 2,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="3,13 3,13 3,12 3,11 3,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="3,12 3,12 3,11 3,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="3,13 4,13 4,12 3,11 3,11 3,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="3,12 4,12 4,11 3,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="4,13 4,13 4,11 4,11 4,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="4,13 4,13 4,12 4,11 4,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="4,12 4,12 4,11 4,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="4,13 5,13 5,12 5,11 4,11 4,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="5,12 5,12 5,11 5,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="5,13 5,13 5,12 5,11 5,11 5,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="5,12 5,12 5,11 5,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="5,13 5,13 5,11 5,11 5,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="5,13 6,13 6,12 6,11 5,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="6,12 6,12 6,11 6,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="6,13 6,13 6,12 6,11 6,11 6,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="6,12 6,12 6,11 6,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="6,13 7,13 7,11 6,11 6,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="7,13 7,13 7,12 7,11 7,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="7,12 7,12 7,11 7,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="7,13 7,13 7,12 7,11 7,11 7,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="7,12 8,12 8,11 7,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="7,13 8,13 8,12 8,11 8,11 7,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="8,12 8,12 8,11 8,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="8,13 8,13 8,11 8,11 8,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="8,13 9,13 9,12 8,11 8,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="8,12 9,12 9,11 8,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="9,13 9,13 9,12 9,11 9,11 9,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="9,12 9,12 9,11 9,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="9,13 9,13 9,11 9,11 9,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="9,13 10,13 10,12 10,11 9,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="10,12 10,12 10,11 10,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="10,13 10,13 10,12 10,11 10,11 10,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="10,12 10,12 10,11 10,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="10,13 10,13 10,12 10,11 10,11 10,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="10,12 11,12 11,11 10,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="10,13 11,13 11,11 11,11 10,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="11,13 11,13 11,12 11,11 11,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="11,12 11,12 11,11 11,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="11,13 12,13 12,12 11,11 11,11 11,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="11,12 12,12 12,11 11,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="12,13 12,13 12,11 12,11 12,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="12,13 12,13 12,12 12,11 12,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="12,12 13,12 13,11 12,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="12,13 13,13 13,12 13,11 13,11 12,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="13,12 13,12 13,11 13,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="13,13 13,13 13,12 13,11 13,11 13,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="13,12 13,12 13,11 13,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="13,13 14,13 14,11 13,11 13,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="14,13 14,13 14,12 14,11 14,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="14,12 14,12 14,11 14,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="14,13 14,13 14,12 14,11 14,11 14,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="14,12 14,12 14,11 14,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="14,13 15,13 15,11 14,11 14,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="15,13 15,13 15,12 15,11 15,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="15,12 15,12 15,11 15,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="15,13 15,13 15,12 15,11 15,11 15,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="15,12 16,12 16,11 15,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="15,13 16,13 16,12 16,11 16,11 15,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="16,12 16,12 16,11 16,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="16,13 16,13 16,11 16,11 16,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="16,13 17,13 17,12 16,11 16,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="16,12 17,12 17,11 16,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="17,13 17,13 17,12 17,11 17,11 17,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="17,12 17,12 17,11 17,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="17,13 17,13 17,11 17,11 17,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="17,13 18,13 18,12 18,11 17,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="18,12 18,12 18,11 18,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="18,13 18,13 18,12 18,11 18,11 18,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="18,12 18,12 18,11 18,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="18,13 19,13 19,12 18,11 18,11 18,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="18,12 19,12 19,11 18,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="19,13 19,13 19,11 19,11 19,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="19,13 19,13 19,12 19,11 19,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="19,12 19,12 19,11 19,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="19,13 20,13 20,12 20,11 19,11 19,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="20,12 20,12 20,11 20,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="20,13 20,13 20,11 20,11 20,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="20,13 20,13 20,12 20,11 20,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="20,12 21,12 21,11 20,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="20,13 21,13 21,12 21,11 21,11 20,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="21,12 21,12 21,11 21,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="21,13 21,13 21,12 21,11 21,11 21,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="21,12 21,12 21,11 21,11" fill="#000000" fill-opacity="0.70" stroke="#000000" stroke-width="0.8"/>'
        '<polygon points="21,13 22,13 22,11 21,11 21,12" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '<polygon points="22,13 22,13 22,11 22,11" fill="#DDDDDD" fill-opacity="0.70" stroke="#DDDDDD" stroke-width="0.8"/>'
        '</svg>'
    )


class DieFace(VGroup):
    def __init__(
        self,
        value: Annotated[int, Example('6')],
        side_length: UnsignedFloat = 1.0,
        corner_radius: UnsignedFloat = 0.15,
        stroke_color: ManimColor = WHITE,
        stroke_width: StrokeWidth = 2.0,
        fill_color: ManimColor = GREY_E,
        dot_radius: UnsignedFloat = 0.08,
        dot_color: ManimColor = WHITE,
        dot_coalesce_factor: float = 0.5
    ):
        dot = Dot(radius=dot_radius, fill_color=dot_color)
        square = Square(
            side_length=side_length,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            fill_color=fill_color,
            fill_opacity=1.0,
        )
        square.round_corners(corner_radius)

        if not (1 <= value <= 6):
            raise Exception("DieFace only accepts integer inputs between 1 and 6")

        edge_group = [
            (ORIGIN,),
            (UL, DR),
            (UL, ORIGIN, DR),
            (UL, UR, DL, DR),
            (UL, UR, ORIGIN, DL, DR),
            (UL, UR, LEFT, RIGHT, DL, DR),
        ][value - 1]

        arrangement = VGroup(*(
            dot.copy().move_to(square.get_bounding_box_point(vect))
            for vect in edge_group
        ))
        arrangement.space_out_submobjects(dot_coalesce_factor)

        super().__init__(square, arrangement)
        self.dots = arrangement
        self.value = value
        self.index = value

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 5.0Q22.0 3.8 21.1 2.9Q20.2 2.0 19.0 2.0Q12.0 2.0 5.0 2.0Q3.8 2.0 2.9 2.9Q2.0 3.8 2.0 5.0Q2.0 12.0 2.0 19.0Q2.0 20.2 2.9 21.1Q3.8 22.0 5.0 22.0Q12.0 22.0 19.0 22.0Q20.2 22.0 21.1 21.1Q22.0 20.2 22.0 19.0Q22.0 12.0 22.0 5.0Z" fill="#222222" fill-opacity="1.00" stroke="#FFFFFF" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.6 7.0Q8.6 6.7 8.5 6.4Q8.4 6.1 8.1 5.9Q7.9 5.6 7.6 5.5Q7.3 5.4 7.0 5.4Q6.7 5.4 6.4 5.5Q6.1 5.6 5.9 5.9Q5.6 6.1 5.5 6.4Q5.4 6.7 5.4 7.0Q5.4 7.3 5.5 7.6Q5.6 7.9 5.9 8.1Q6.1 8.4 6.4 8.5Q6.7 8.6 7.0 8.6Q7.3 8.6 7.6 8.5Q7.9 8.4 8.1 8.1Q8.4 7.9 8.5 7.6Q8.6 7.3 8.6 7.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18.6 7.0Q18.6 6.7 18.5 6.4Q18.4 6.1 18.1 5.9Q17.9 5.6 17.6 5.5Q17.3 5.4 17.0 5.4Q16.7 5.4 16.4 5.5Q16.1 5.6 15.9 5.9Q15.6 6.1 15.5 6.4Q15.4 6.7 15.4 7.0Q15.4 7.3 15.5 7.6Q15.6 7.9 15.9 8.1Q16.1 8.4 16.4 8.5Q16.7 8.6 17.0 8.6Q17.3 8.6 17.6 8.5Q17.9 8.4 18.1 8.1Q18.4 7.9 18.5 7.6Q18.6 7.3 18.6 7.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.6 12.0Q8.6 11.7 8.5 11.4Q8.4 11.1 8.1 10.9Q7.9 10.6 7.6 10.5Q7.3 10.4 7.0 10.4Q6.7 10.4 6.4 10.5Q6.1 10.6 5.9 10.9Q5.6 11.1 5.5 11.4Q5.4 11.7 5.4 12.0Q5.4 12.3 5.5 12.6Q5.6 12.9 5.9 13.1Q6.1 13.4 6.4 13.5Q6.7 13.6 7.0 13.6Q7.3 13.6 7.6 13.5Q7.9 13.4 8.1 13.1Q8.4 12.9 8.5 12.6Q8.6 12.3 8.6 12.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18.6 12.0Q18.6 11.7 18.5 11.4Q18.4 11.1 18.1 10.9Q17.9 10.6 17.6 10.5Q17.3 10.4 17.0 10.4Q16.7 10.4 16.4 10.5Q16.1 10.6 15.9 10.9Q15.6 11.1 15.5 11.4Q15.4 11.7 15.4 12.0Q15.4 12.3 15.5 12.6Q15.6 12.9 15.9 13.1Q16.1 13.4 16.4 13.5Q16.7 13.6 17.0 13.6Q17.3 13.6 17.6 13.5Q17.9 13.4 18.1 13.1Q18.4 12.9 18.5 12.6Q18.6 12.3 18.6 12.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.6 17.0Q8.6 16.7 8.5 16.4Q8.4 16.1 8.1 15.9Q7.9 15.6 7.6 15.5Q7.3 15.4 7.0 15.4Q6.7 15.4 6.4 15.5Q6.1 15.6 5.9 15.9Q5.6 16.1 5.5 16.4Q5.4 16.7 5.4 17.0Q5.4 17.3 5.5 17.6Q5.6 17.9 5.9 18.1Q6.1 18.4 6.4 18.5Q6.7 18.6 7.0 18.6Q7.3 18.6 7.6 18.5Q7.9 18.4 8.1 18.1Q8.4 17.9 8.5 17.6Q8.6 17.3 8.6 17.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18.6 17.0Q18.6 16.7 18.5 16.4Q18.4 16.1 18.1 15.9Q17.9 15.6 17.6 15.5Q17.3 15.4 17.0 15.4Q16.7 15.4 16.4 15.5Q16.1 15.6 15.9 15.9Q15.6 16.1 15.5 16.4Q15.4 16.7 15.4 17.0Q15.4 17.3 15.5 17.6Q15.6 17.9 15.9 18.1Q16.1 18.4 16.4 18.5Q16.7 18.6 17.0 18.6Q17.3 18.6 17.6 18.5Q17.9 18.4 18.1 18.1Q18.4 17.9 18.5 17.6Q18.6 17.3 18.6 17.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Dartboard(VGroup):
    radius = 3
    n_sectors = 20

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        n_sectors = self.n_sectors
        angle = TAU / n_sectors

        segments = VGroup(*[
            VGroup(*[
                AnnularSector(
                    inner_radius=in_r,
                    outer_radius=out_r,
                    start_angle=n * angle,
                    angle=angle,
                    fill_color=color,
                )
                for n, color in zip(
                    range(n_sectors),
                    it.cycle(colors)
                )
            ])
            for colors, in_r, out_r in [
                ([GREY_B, GREY_E], 0, 1),
                ([GREEN_E, RED_E], 0.5, 0.55),
                ([GREEN_E, RED_E], 0.95, 1),
            ]
        ])
        segments.rotate(-angle / 2)
        bullseyes = VGroup(*[
            Circle(radius=r)
            for r in [0.07, 0.035]
        ])
        bullseyes.set_fill(opacity=1)
        bullseyes.set_stroke(width=0)
        bullseyes[0].set_color(GREEN_E)
        bullseyes[1].set_color(RED_E)

        self.bullseye = bullseyes[1]
        self.add(*segments, *bullseyes)
        self.scale(self.radius)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,12 2,14 2,15 3,16 4,18 5,19 6,20 8,21 9,22 10,22 12,22 14,22 15,22 16,21 18,20 19,19 20,18 21,16 22,15 22,14 22,12 22,10 22,9 21,8 20,6 19,5 18,4 16,3 15,2 14,2 12,2 10,2 9,2 8,3 6,4 5,5 4,6 3,8 2,9 2,10" fill="#BBBBBB" fill-opacity="0.70" stroke="#BBBBBB" stroke-width="0.8"/>'
        '<polygon points="6,12 7,14 7,14 8,15 8,16 9,16 10,17 10,17 12,18 14,17 14,17 15,16 16,16 16,15 17,14 17,14 18,12 17,10 17,10 16,9 16,8 15,8 14,7 14,7 12,6 10,7 10,7 9,8 8,8 8,9 7,10 7,10" fill="#699C52" fill-opacity="0.70" stroke="#699C52" stroke-width="0.8"/>'
        '<polygon points="2,12 2,14 2,15 3,16 4,18 5,19 6,20 8,21 9,22 10,22 12,22 14,22 15,22 16,21 18,20 19,19 20,18 21,16 22,15 22,14 22,12 22,10 22,9 21,8 20,6 19,5 18,4 16,3 15,2 14,2 12,2 10,2 9,2 8,3 6,4 5,5 4,6 3,8 2,9 2,10" fill="#699C52" fill-opacity="0.70" stroke="#699C52" stroke-width="0.8"/>'
        '<polygon points="11,12 11,12 11,12 12,13 12,13 12,13 12,13 12,13 12,13 13,12 13,12 13,12 13,12 13,12 13,12 12,11 12,11 12,11 12,11 12,11 12,11 11,12 11,12 11,12" fill="#699C52" fill-opacity="0.70" stroke="#699C52" stroke-width="0.8"/>'
        '<polygon points="12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12 12,12" fill="#CF5044" fill-opacity="0.70" stroke="#CF5044" stroke-width="0.8"/>'
        '</svg>'
    )
