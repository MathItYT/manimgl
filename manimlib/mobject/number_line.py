from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Axes & Graphs'

import numpy as np

from manimlib.constants import DOWN, LEFT, RIGHT, UP
from manimlib.constants import DEFAULT_LIGHT_COLOR
from manimlib.constants import MED_SMALL_BUFF, SMALL_BUFF
from manimlib.constants import YELLOW, DEG
from manimlib.mobject.geometry import Line, ArrowTip
from manimlib.mobject.numbers import DecimalNumber
from manimlib.mobject.svg.tex_mobject import Tex
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.value_tracker import ValueTracker
from manimlib.utils.bezier import interpolate
from manimlib.utils.bezier import outer_interpolate
from manimlib.utils.dict_ops import merge_dicts_recursively
from manimlib.utils.simple_functions import fdiv
from manimlib.utils.space_ops import rotate_vector, angle_of_vector
from manimlib.typing import FontSize, UnsignedFloat, UnsignedInt, Annotated, ArrowTipConfig, DecimalNumberConfig, Kwargs

from typing import TYPE_CHECKING
from manimlib.typing import PositiveFloat

if TYPE_CHECKING:
    from manimlib.typing import Angle, FontSize, StrokeWidth
    from typing import Iterable, Optional, Tuple, Dict, Any
    from manimlib.typing import ManimColor, Vect3, Vect3Array, VectN, RangeSpecifier


class NumberLine(Line):
    def __init__(
        self,
        x_range: RangeSpecifier = (-8, 8, 1),
        color: ManimColor = DEFAULT_LIGHT_COLOR,
        stroke_width: StrokeWidth = 2.0,
        # How big is one one unit of this number line in terms of absolute spacial distance
        unit_size: PositiveFloat = 1.0,
        width: Optional[float] = None,
        include_ticks: bool = True,
        tick_size: PositiveFloat = 0.1,
        longer_tick_multiple: float = 1.5,
        tick_offset: float = 0.0,
        # Change name
        big_tick_spacing: PositiveFloat | None = None,
        big_tick_numbers: list[float] = [],
        include_numbers: bool = False,
        line_to_number_direction: Vect3 = DOWN,
        line_to_number_buff: float = MED_SMALL_BUFF,
        include_tip: bool = False,
        tip_config: ArrowTipConfig = dict(
            width=0.25,
            length=0.25,
        ),
        decimal_number_config: DecimalNumberConfig = dict(
            num_decimal_places=0,
            font_size=36,
        ),
        numbers_to_exclude: list | None = None,
        **kwargs,
    ):
        self.x_range = x_range
        self.tick_size = tick_size
        self.longer_tick_multiple = longer_tick_multiple
        self.tick_offset = tick_offset
        if big_tick_spacing is not None:
            self.big_tick_numbers = np.arange(
                x_range[0],
                x_range[1] + big_tick_spacing,
                big_tick_spacing,
            )
        else:
            self.big_tick_numbers = list(big_tick_numbers)
        self.line_to_number_direction = line_to_number_direction
        self.line_to_number_buff = line_to_number_buff
        self.include_tip = include_tip
        self.tip_config = dict(tip_config)
        self.decimal_number_config = dict(decimal_number_config)
        self.numbers_to_exclude = numbers_to_exclude

        self.x_min, self.x_max = x_range[:2]
        self.x_step = 1 if len(x_range) == 2 else x_range[2]

        super().__init__(
            self.x_min * RIGHT, self.x_max * RIGHT,
            color=color,
            stroke_width=stroke_width,
            **kwargs
        )

        if width:
            self.set_width(width)
        else:
            self.scale(unit_size)
        self.center()

        if include_tip:
            self.add_tip()
            self.tip.set_stroke(
                self.stroke_color,
                self.stroke_width,
            )
        if include_ticks:
            self.add_ticks()
        if include_numbers:
            self.add_numbers(excluding=self.numbers_to_exclude)

    def get_tick_range(self) -> np.ndarray:
        if self.include_tip:
            x_max = self.x_max
        else:
            x_max = self.x_max + self.x_step
        result = np.arange(self.x_min, x_max, self.x_step)
        return result[result <= self.x_max]

    def add_ticks(self) -> None:
        ticks = VGroup()
        for x in self.get_tick_range():
            size = self.tick_size
            if np.isclose(self.big_tick_numbers, x).any():
                size *= self.longer_tick_multiple
            ticks.add(self.get_tick(x, size))
        self.add(ticks)
        self.ticks = ticks

    def get_tick(self, x: float, size: UnsignedFloat | None = None) -> Line:
        if size is None:
            size = self.tick_size
        result = Line(size * DOWN, size * UP)
        result.rotate(self.get_angle())
        result.move_to(self.number_to_point(x))
        result.match_style(self)
        return result

    def get_tick_marks(self) -> VGroup:
        return self.ticks

    def number_to_point(self, number: float | VectN) -> Vect3 | Vect3Array:
        start = self.get_points()[0]
        end = self.get_points()[-1]
        alpha = (number - self.x_min) / (self.x_max - self.x_min)
        return outer_interpolate(start, end, alpha)

    def point_to_number(self, point: Vect3 | Vect3Array) -> float | VectN:
        start = self.get_points()[0]
        end = self.get_points()[-1]
        vect = end - start
        proportion = fdiv(
            np.dot(point - start, vect),
            np.dot(end - start, vect),
        )
        return interpolate(self.x_min, self.x_max, proportion)

    def n2p(self, number: float | VectN) -> Vect3 | Vect3Array:
        """Abbreviation for number_to_point"""
        return self.number_to_point(number)

    def p2n(self, point: Vect3 | Vect3Array) -> float | VectN:
        """Abbreviation for point_to_number"""
        return self.point_to_number(point)

    def get_unit_size(self) -> float:
        return self.get_length() / (self.x_max - self.x_min)

    def get_number_mobject(
        self,
        x: float,
        direction: Vect3 | None = None,
        buff: float | None = None,
        unit: float = 1.0,
        unit_tex: str = "",
        **number_config
    ) -> DecimalNumber:
        number_config = merge_dicts_recursively(
            self.decimal_number_config, number_config,
        )
        if direction is None:
            direction = self.line_to_number_direction
        if buff is None:
            buff = self.line_to_number_buff
        if unit_tex:
            number_config["unit"] = unit_tex

        num_mob = DecimalNumber(x / unit, **number_config)
        num_mob.next_to(
            self.number_to_point(x),
            direction=direction,
            buff=buff
        )
        if x < 0 and direction[0] == 0:
            # Align without the minus sign
            num_mob.shift(num_mob[0].get_width() * LEFT / 2)
        if abs(x) == unit and unit_tex:
            center = num_mob.get_center()
            if x > 0:
                num_mob.remove(num_mob[0])
            else:
                num_mob.remove(num_mob[1])
                num_mob[0].next_to(num_mob[1], LEFT, buff=num_mob[0].get_width() / 4)
            num_mob.move_to(center)
        return num_mob

    async def get_number_mobject_async(
        self,
        x: float,
        direction: Vect3 | None = None,
        buff: float | None = None,
        unit: float = 1.0,
        unit_tex: str = "",
        **number_config
    ) -> DecimalNumber:
        """Browser-safe asynchronous counterpart of get_number_mobject."""
        number_config = merge_dicts_recursively(
            self.decimal_number_config, number_config,
        )
        if direction is None:
            direction = self.line_to_number_direction
        if buff is None:
            buff = self.line_to_number_buff
        if unit_tex:
            number_config["unit"] = unit_tex

        num_mob = await DecimalNumber.create(x / unit, **number_config)
        num_mob.next_to(
            self.number_to_point(x),
            direction=direction,
            buff=buff
        )
        if x < 0 and direction[0] == 0:
            num_mob.shift(num_mob[0].get_width() * LEFT / 2)
        if abs(x) == unit and unit_tex:
            center = num_mob.get_center()
            if x > 0:
                num_mob.remove(num_mob[0])
            else:
                num_mob.remove(num_mob[1])
                num_mob[0].next_to(num_mob[1], LEFT, buff=num_mob[0].get_width() / 4)
            num_mob.move_to(center)
        return num_mob

    async def add_numbers_async(
        self,
        x_values: Iterable[float] | None = None,
        excluding: Iterable[float] | None = None,
        font_size: FontSize = 24,
        **kwargs
    ) -> VGroup:
        """Asynchronously create number labels in browser/Pyodide."""
        if x_values is None:
            x_values = self.get_tick_range()
        kwargs["font_size"] = font_size
        if excluding is None:
            excluding = self.numbers_to_exclude

        numbers = VGroup()
        for x in x_values:
            if excluding is not None and x in excluding:
                continue
            numbers.add(await self.get_number_mobject_async(x, **kwargs))
        numbers.draw_fills_together_if_disjoint()
        self.add(numbers)
        self.numbers = numbers
        return numbers

    def add_numbers(
        self,
        x_values: Iterable[float] | None = None,
        excluding: Iterable[float] | None = None,
        font_size: FontSize = 24,
        **kwargs
    ) -> VGroup:
        if x_values is None:
            x_values = self.get_tick_range()

        kwargs["font_size"] = font_size

        if excluding is None:
            excluding = self.numbers_to_exclude

        numbers = VGroup()
        for x in x_values:
            if excluding is not None and x in excluding:
                continue
            numbers.add(self.get_number_mobject(x, **kwargs))
        # Labels typically don't overlap, and hence can be drawn together
        numbers.draw_fills_together_if_disjoint()
        self.add(numbers)
        self.numbers = numbers
        return numbers

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 12.0Q12.0 12.0 22.0 12.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.0 12.1Q2.0 12.0 2.0 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.2 12.1Q3.2 12.0 3.2 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.5 12.1Q4.5 12.0 4.5 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5.8 12.1Q5.8 12.0 5.8 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.0 12.1Q7.0 12.0 7.0 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.2 12.1Q8.2 12.0 8.2 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.5 12.1Q9.5 12.0 9.5 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.8 12.1Q10.8 12.0 10.8 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 12.1Q12.0 12.0 12.0 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.2 12.1Q13.2 12.0 13.2 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.5 12.1Q14.5 12.0 14.5 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.8 12.1Q15.8 12.0 15.8 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.0 12.1Q17.0 12.0 17.0 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18.2 12.1Q18.2 12.0 18.2 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.5 12.1Q19.5 12.0 19.5 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.8 12.1Q20.8 12.0 20.8 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 12.1Q22.0 12.0 22.0 11.9" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class UnitInterval(NumberLine):
    def __init__(
        self,
        x_range: RangeSpecifier = (0, 1, 0.1),
        unit_size: PositiveFloat = 10,
        big_tick_numbers: list[float] = [0, 1],
        decimal_number_config: DecimalNumberConfig = dict(
            num_decimal_places=1,
        ),
        **kwargs
    ):
        super().__init__(
            x_range=x_range,
            unit_size=unit_size,
            big_tick_numbers=big_tick_numbers,
            decimal_number_config=decimal_number_config,
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 12.0Q12.0 12.0 22.0 12.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.0 12.3Q2.0 12.0 2.0 11.7" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.0 12.2Q4.0 12.0 4.0 11.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.0 12.2Q6.0 12.0 6.0 11.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.0 12.2Q8.0 12.0 8.0 11.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.0 12.2Q10.0 12.0 10.0 11.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 12.2Q12.0 12.0 12.0 11.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.0 12.2Q14.0 12.0 14.0 11.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.0 12.2Q16.0 12.0 16.0 11.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18.0 12.2Q18.0 12.0 18.0 11.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.0 12.2Q20.0 12.0 20.0 11.8" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 12.3Q22.0 12.0 22.0 11.7" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Slider(VGroup):
    def __init__(
        self,
        value_tracker: ValueTracker,
        x_range: Tuple[float, float] = (-5, 5),
        var_name: Optional[str] = None,
        width: UnsignedFloat = 3,
        unit_size: UnsignedFloat = 1,
        arrow_width: UnsignedFloat = 0.15,
        arrow_length: UnsignedFloat = 0.15,
        arrow_color: ManimColor = YELLOW,
        font_size: FontSize = 24,
        label_buff: float = SMALL_BUFF,
        num_decimal_places: UnsignedInt = 2,
        tick_size: UnsignedFloat = 0.05,
        number_line_config: Annotated[Dict[str, Any], Kwargs("manimlib.mobject.number_line.NumberLine", exclude=("x_range", "width", "tick_size"))] = dict(),
        arrow_tip_config: Annotated[Dict[str, Any], Kwargs("manimlib.mobject.geometry.ArrowTip", exclude=("width", "length", "fill_color", "angle"))] = dict(),
        decimal_config: Dict[str, Any] = dict(),
        angle: Angle = 0,
        label_direction: Optional[np.ndarray] = None,
        add_tick_labels: bool = True,
        tick_label_font_size: FontSize = 16,
    ):
        get_value = value_tracker.get_value
        if label_direction is None:
            label_direction = np.round(rotate_vector(UP, angle), 2)

        # Initialize number line
        number_line_kw = dict(x_range=x_range, width=width, tick_size=tick_size)
        number_line_kw.update(number_line_config)
        number_line = NumberLine(**number_line_kw)
        number_line.rotate(angle)
        if add_tick_labels:
            number_line.add_numbers(
                font_size=tick_label_font_size,
                buff=2 * tick_size,
                direction=-label_direction
            )

        # Initialize arrow tip
        arrow_tip_kw = dict(
            width=arrow_width,
            length=arrow_length,
            fill_color=arrow_color,
            angle=-180 * DEG + angle_of_vector(label_direction),
        )
        arrow_tip_kw.update(arrow_tip_config)
        tip = ArrowTip(**arrow_tip_kw)
        tip.add_updater(lambda m: m.move_to(number_line.n2p(get_value()), -label_direction))

        # Initialize label
        dec_string = f"{{:.{num_decimal_places}f}}".format(0)
        lhs = f"{var_name} = " if var_name is not None else ""
        label = Tex(lhs + dec_string, font_size=font_size)
        if var_name is not None:
            label[var_name].set_fill(arrow_color)
        decimal = label.make_number_changeable(dec_string)
        decimal.add_updater(lambda m: m.set_value(get_value()))
        label.add_updater(lambda m: m.next_to(tip, label_direction, label_buff))

        # Assemble group
        super().__init__(number_line, tip, label)
        self.set_stroke(behind=True)

    @classmethod
    async def create(
        cls,
        value_tracker: ValueTracker,
        x_range: Tuple[float, float] = (-5, 5),
        var_name: Optional[str] = None,
        width: UnsignedFloat = 3,
        unit_size: UnsignedFloat = 1,
        arrow_width: UnsignedFloat = 0.15,
        arrow_length: UnsignedFloat = 0.15,
        arrow_color: ManimColor = YELLOW,
        font_size: FontSize = 24,
        label_buff: float = SMALL_BUFF,
        num_decimal_places: UnsignedInt = 2,
        tick_size: UnsignedFloat = 0.05,
        number_line_config: Annotated[Dict[str, Any], Kwargs("manimlib.mobject.number_line.NumberLine", exclude=("x_range", "width", "tick_size"))] = dict(),
        arrow_tip_config: Annotated[Dict[str, Any], Kwargs("manimlib.mobject.geometry.ArrowTip", exclude=("width", "length", "fill_color", "angle"))] = dict(),
        decimal_config: Dict[str, Any] = dict(),
        angle: float = 0,
        label_direction: Optional[np.ndarray] = None,
        add_tick_labels: bool = True,
        tick_label_font_size: FontSize = 16,
    ) -> Slider:
        import inspect, sys
        if sys.platform != "emscripten":
            return cls(
                value_tracker,
                x_range=x_range,
                var_name=var_name,
                width=width,
                unit_size=unit_size,
                arrow_width=arrow_width,
                arrow_length=arrow_length,
                arrow_color=arrow_color,
                font_size=font_size,
                label_buff=label_buff,
                num_decimal_places=num_decimal_places,
                tick_size=tick_size,
                number_line_config=number_line_config,
                arrow_tip_config=arrow_tip_config,
                decimal_config=decimal_config,
                angle=angle,
                label_direction=label_direction,
                add_tick_labels=add_tick_labels,
                tick_label_font_size=tick_label_font_size,
            )
        get_value = value_tracker.get_value
        if label_direction is None:
            label_direction = np.round(rotate_vector(UP, angle), 2)

        number_line_kw = dict(x_range=x_range, width=width, tick_size=tick_size)
        number_line_kw.update(number_line_config)
        number_line_kw["include_numbers"] = False
        number_line = NumberLine(**number_line_kw)
        number_line.rotate(angle)
        if add_tick_labels:
            await number_line.add_numbers_async(
                font_size=tick_label_font_size,
                buff=2 * tick_size,
                direction=-label_direction
            )

        arrow_tip_kw = dict(
            width=arrow_width,
            length=arrow_length,
            fill_color=arrow_color,
            angle=-180 * DEG + angle_of_vector(label_direction),
        )
        arrow_tip_kw.update(arrow_tip_config)
        tip = ArrowTip(**arrow_tip_kw)
        tip.add_updater(lambda m: m.move_to(number_line.n2p(get_value()), -label_direction))

        dec_string = f"{{:.{num_decimal_places}f}}".format(0)
        lhs = f"{var_name} = " if var_name is not None else ""
        label = Tex.create(lhs + dec_string, font_size=font_size)
        if inspect.isawaitable(label):
            label = await label
        if var_name is not None:
            label[var_name].set_fill(arrow_color)
        decimal = await label.make_number_changeable_async(dec_string)
        decimal.add_updater(lambda m: m.set_value(get_value()))
        label.add_updater(lambda m: m.next_to(tip, label_direction, label_buff))

        inst = cls.__new__(cls)
        VGroup.__init__(inst, number_line, tip, label)
        inst.set_stroke(behind=True)
        return inst

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 11H21" stroke="#475569" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M3 11H14" stroke="#58C4DD" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M3 16V18.5" stroke="#94A3B8" stroke-width="1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M7.5 16V18.5" stroke="#94A3B8" stroke-width="1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M12 16V18.5" stroke="#94A3B8" stroke-width="1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M16.5 16V18.5" stroke="#94A3B8" stroke-width="1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M21 16V18.5" stroke="#94A3B8" stroke-width="1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="14" cy="11" r="3" fill="#DDDDDD"/>'
        '</svg>'
    )
