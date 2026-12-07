from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Interactive'

import numpy as np

from datacut.constants import FRAME_HEIGHT, FRAME_WIDTH
from datacut.constants import DOWN, LEFT, ORIGIN, RIGHT, UP
from datacut.constants import MED_LARGE_BUFF, MED_SMALL_BUFF, SMALL_BUFF
from datacut.constants import BLACK, BLUE, GREEN, GREY_A, GREY_C, RED, WHITE, DEFAULT_MOBJECT_COLOR
from datacut.event_keys import Keys
from datacut.event_keys import Mods
from datacut.mobject.mobject import Group
from datacut.mobject.mobject import Mobject
from datacut.mobject.geometry import Circle
from datacut.mobject.geometry import Dot
from datacut.mobject.geometry import Line
from datacut.mobject.geometry import Rectangle
from datacut.mobject.geometry import RoundedRectangle
from datacut.mobject.geometry import Square
from datacut.mobject.number_line import NumberLine
from datacut.mobject.svg.text_mobject import Text
from datacut.mobject.types.vectorized_mobject import VGroup
from datacut.mobject.value_tracker import ValueTracker
from datacut.utils.color import rgb_to_hex
from datacut.utils.space_ops import get_closest_point_on_line
from datacut.utils.space_ops import get_norm

from typing import TYPE_CHECKING
from datacut.typing import PositiveFloat
from datacut.typing import Annotated, Kwargs

if TYPE_CHECKING:
    from typing import Callable
    from datacut.typing import ManimColor


# Interactive Mobjects

class MotionMobject(Mobject):
    """
        You could hold and drag this object to any position
    """
    def __init__(self, mobject: Mobject, **kwargs):
        super().__init__(**kwargs)
        assert isinstance(mobject, Mobject)
        self.mobject = mobject
        self.mobject.add_mouse_drag_listner(self.mob_on_mouse_drag)
        # To avoid locking it as static mobject
        self.mobject.add_updater(lambda mob: None)
        self.add(mobject)

    def mob_on_mouse_drag(self, mob: Mobject, event_data: dict[str, np.ndarray]) -> bool:
        # Along the plane it lies in, wherever the camera looks at it from, see picking
        from datacut.event_handler.picking import point_on
        point = point_on(mob, event_data)
        if point is not None:
            mob.move_to(point)
        return False

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 12.0Q22.0 10.0 21.2 8.2Q20.5 6.3 19.1 4.9Q17.7 3.5 15.8 2.8Q14.0 2.0 12.0 2.0Q10.0 2.0 8.2 2.8Q6.3 3.5 4.9 4.9Q3.5 6.3 2.8 8.2Q2.0 10.0 2.0 12.0Q2.0 14.0 2.8 15.8Q3.5 17.7 4.9 19.1Q6.3 20.5 8.2 21.2Q10.0 22.0 12.0 22.0Q14.0 22.0 15.8 21.2Q17.7 20.5 19.1 19.1Q20.5 17.7 21.2 15.8Q22.0 14.0 22.0 12.0Z" fill="#888888" fill-opacity="0.60" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Button(Mobject):
    """
        Pass any mobject and register an on_click method

        The on_click method takes mobject as argument like updater
    """

    def __init__(self, mobject: Mobject, on_click: Callable[[Mobject]], **kwargs):
        super().__init__(**kwargs)
        assert isinstance(mobject, Mobject)
        self.on_click = on_click
        self.mobject = mobject
        self.mobject.add_mouse_press_listner(self.mob_on_mouse_press)
        self.add(self.mobject)

    def mob_on_mouse_press(self, mob: Mobject, event_data) -> bool:
        self.on_click(mob)
        return False

    def disable(self) -> None:
        self.mobject.remove_mouse_press_listner(self.mob_on_mouse_press)

    def enable(self) -> None:
        self.mobject.add_mouse_press_listner(self.mob_on_mouse_press)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 12.0Q22.0 10.0 21.2 8.2Q20.5 6.3 19.1 4.9Q17.7 3.5 15.8 2.8Q14.0 2.0 12.0 2.0Q10.0 2.0 8.2 2.8Q6.3 3.5 4.9 4.9Q3.5 6.3 2.8 8.2Q2.0 10.0 2.0 12.0Q2.0 14.0 2.8 15.8Q3.5 17.7 4.9 19.1Q6.3 20.5 8.2 21.2Q10.0 22.0 12.0 22.0Q14.0 22.0 15.8 21.2Q17.7 20.5 19.1 19.1Q20.5 17.7 21.2 15.8Q22.0 14.0 22.0 12.0Z" fill="#888888" fill-opacity="0.60" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


# Controls

class ControlMobject(ValueTracker):
    def __init__(self, value: float, *mobjects: Mobject, **kwargs):
        super().__init__(value=value, **kwargs)
        self.add(*mobjects)

        # To avoid lock_static_mobject_data while waiting in scene
        self.add_updater(lambda mob: None)
        self.fix_in_frame()

    def set_value(self, value: float):
        self.assert_value(value)
        self.set_value_anim(value)
        return ValueTracker.set_value(self, value)

    def assert_value(self, value):
        # To be implemented in subclasses
        pass

    def set_value_anim(self, value):
        # To be implemented in subclasses
        pass

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M20.0 5.2Q12.0 5.2 4.0 5.2Q4.0 13.2 4.0 21.2Q12.0 21.2 20.0 21.2Q20.0 13.2 20.0 5.2Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.8 13.2Q20.8 11.4 20.1 9.8Q19.5 8.2 18.2 7.0Q17.0 5.7 15.4 5.1Q13.8 4.4 12.0 4.4Q10.2 4.4 8.6 5.1Q7.0 5.7 5.8 7.0Q4.5 8.2 3.9 9.8Q3.2 11.4 3.2 13.2Q3.2 15.0 3.9 16.6Q4.5 18.2 5.8 19.4Q7.0 20.7 8.6 21.3Q10.2 22.0 12.0 22.0Q13.8 22.0 15.4 21.3Q17.0 20.7 18.2 19.4Q19.5 18.2 20.1 16.6Q20.8 15.0 20.8 13.2Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 2.0Q7.8 9.2 3.7 16.4Q12.0 16.4 20.3 16.4Q16.2 9.2 12.0 2.0Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class EnableDisableButton(ControlMobject):
    def __init__(
        self,
        value: bool = True,
        value_type: np.dtype = np.dtype(bool),
        rect_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Rectangle")] = {
            "width": 0.5,
            "height": 0.5,
            "fill_opacity": 1.0
        },
        enable_color: ManimColor = GREEN,
        disable_color: ManimColor = RED,
        **kwargs
    ):
        self.value = value
        self.value_type = value_type
        self.rect_kwargs = rect_kwargs
        self.enable_color = enable_color
        self.disable_color = disable_color

        self.box = Rectangle(**self.rect_kwargs)
        super().__init__(value, self.box, **kwargs)
        self.add_mouse_press_listner(self.on_mouse_press)

    def assert_value(self, value: bool) -> None:
        assert isinstance(value, bool)

    def set_value_anim(self, value: bool) -> None:
        if value:
            self.box.set_fill(self.enable_color)
        else:
            self.box.set_fill(self.disable_color)

    def toggle_value(self) -> None:
        super().set_value(not self.get_value())

    def on_mouse_press(self, mob: Mobject, event_data) -> bool:
        mob.toggle_value()
        return False

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 2.0Q12.0 2.0 2.0 2.0Q2.0 12.0 2.0 22.0Q12.0 22.0 22.0 22.0Q22.0 12.0 22.0 2.0Z" fill="#888888" fill-opacity="1.00" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Checkbox(ControlMobject):
    def __init__(
        self,
        value: bool = True,
        value_type: np.dtype = np.dtype(bool),
        rect_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Rectangle")] = {
            "width": 0.5,
            "height": 0.5,
            "fill_opacity": 0.0
        },
        checkmark_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Line", exclude=('start', 'end'))] = {
            "stroke_color": GREEN,
            "stroke_width": 6,
        },
        cross_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Line", exclude=('start', 'end'))] = {
            "stroke_color": RED,
            "stroke_width": 6,
        },
        box_content_buff: float = SMALL_BUFF,
        **kwargs
    ):
        self.value_type = value_type
        self.rect_kwargs = rect_kwargs
        self.checkmark_kwargs = checkmark_kwargs
        self.cross_kwargs = cross_kwargs
        self.box_content_buff = box_content_buff

        self.box = Rectangle(**self.rect_kwargs)
        self.box_content = self.get_checkmark() if value else self.get_cross()
        super().__init__(value, self.box, self.box_content, **kwargs)
        self.add_mouse_press_listner(self.on_mouse_press)

    def assert_value(self, value: bool) -> None:
        assert isinstance(value, bool)

    def toggle_value(self) -> None:
        super().set_value(not self.get_value())

    def set_value_anim(self, value: bool) -> None:
        if value:
            self.box_content.become(self.get_checkmark())
        else:
            self.box_content.become(self.get_cross())

    def on_mouse_press(self, mob: Mobject, event_data) -> None:
        mob.toggle_value()
        return False

    # Helper methods

    def get_checkmark(self) -> VGroup:
        checkmark = VGroup(
            Line(UP / 2 + 2 * LEFT, DOWN + LEFT, **self.checkmark_kwargs),
            Line(DOWN + LEFT, UP + RIGHT, **self.checkmark_kwargs)
        )

        checkmark.stretch_to_fit_width(self.box.get_width())
        checkmark.stretch_to_fit_height(self.box.get_height())
        checkmark.scale(0.5)
        checkmark.move_to(self.box)
        return checkmark

    def get_cross(self) -> VGroup:
        cross = VGroup(
            Line(UP + LEFT, DOWN + RIGHT, **self.cross_kwargs),
            Line(UP + RIGHT, DOWN + LEFT, **self.cross_kwargs)
        )

        cross.stretch_to_fit_width(self.box.get_width())
        cross.stretch_to_fit_height(self.box.get_height())
        cross.scale(0.5)
        cross.move_to(self.box)
        return cross

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 2.0Q12.0 2.0 2.0 2.0Q2.0 12.0 2.0 22.0Q12.0 22.0 22.0 22.0Q22.0 12.0 22.0 2.0Z" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.0 9.5Q8.7 13.2 10.3 17.0" fill="none" stroke="#83C167" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.3 17.0Q13.7 12.0 17.0 7.0" fill="none" stroke="#83C167" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class LinearNumberSlider(ControlMobject):
    def __init__(
        self,
        value: float = 0,
        value_type: type = np.float64,
        min_value: float = -10.0,
        max_value: float = 10.0,
        step: float = 1.0,
        rounded_rect_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.RoundedRectangle")] = {
            "height": 0.075,
            "width": 2,
            "corner_radius": 0.0375
        },
        circle_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Circle")] = {
            "radius": 0.1,
            "stroke_color": GREY_A,
            "fill_color": GREY_A,
            "fill_opacity": 1.0
        },
        **kwargs
    ):
        self.value_type = value_type
        self.min_value = min_value
        self.max_value = max_value
        self.step = step
        self.rounded_rect_kwargs = rounded_rect_kwargs
        self.circle_kwargs = circle_kwargs

        self.bar = RoundedRectangle(**self.rounded_rect_kwargs)
        self.slider = Circle(**self.circle_kwargs)
        self.slider_axis = Line(
            start=self.bar.get_bounding_box_point(LEFT),
            end=self.bar.get_bounding_box_point(RIGHT)
        )
        self.slider_axis.set_opacity(0.0)
        self.slider.move_to(self.slider_axis)

        # Register the drag interaction on the track as well as on the knob.
        # In the browser the user naturally starts a drag by pressing anywhere
        # on the visible slider, not necessarily exactly on the knob. A drag
        # listener only on the knob therefore makes the control appear inert
        # when the bar is grabbed.
        self.slider.add_mouse_drag_listner(self.slider_on_mouse_drag)
        self.bar.add_mouse_press_listner(self.bar_on_mouse_press)
        self.bar.add_mouse_drag_listner(self.slider_on_mouse_drag)

        super().__init__(value, self.bar, self.slider, self.slider_axis, **kwargs)

    def assert_value(self, value: float) -> None:
        assert self.min_value <= value <= self.max_value

    def set_value_anim(self, value: float) -> None:
        prop = (value - self.min_value) / (self.max_value - self.min_value)
        self.slider.move_to(self.slider_axis.point_from_proportion(prop))

    def bar_on_mouse_press(self, mob, event_data: dict[str, np.ndarray]) -> bool:
        # Clicking the track immediately moves the knob to the clicked value.
        self.set_value(self.get_value_from_point(event_data["point"]))
        return False

    def slider_on_mouse_drag(self, mob, event_data: dict[str, np.ndarray]) -> bool:
        self.set_value(self.get_value_from_point(event_data["point"]))
        return False

    # Helper Methods

    def get_value_from_point(self, point: np.ndarray) -> float:
        start, end = self.slider_axis.get_start_and_end()
        point_on_line = get_closest_point_on_line(start, end, point)
        prop = get_norm(point_on_line - start) / get_norm(end - start)
        value = self.min_value + prop * (self.max_value - self.min_value)
        no_of_steps = int((value - self.min_value) / self.step)
        value_nearest_to_step = self.min_value + no_of_steps * self.step
        return value_nearest_to_step

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 12.0Q22.0 11.8 21.9 11.7Q21.8 11.6 21.6 11.6Q12.0 11.6 2.4 11.6Q2.2 11.6 2.1 11.7Q2.0 11.8 2.0 12.0Q2.0 12.0 2.0 12.0Q2.0 12.2 2.1 12.3Q2.2 12.4 2.4 12.4Q12.0 12.4 21.6 12.4Q21.8 12.4 21.9 12.3Q22.0 12.2 22.0 12.0Q22.0 12.0 22.0 12.0Z" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.0 12.0Q13.0 11.8 12.9 11.6Q12.8 11.4 12.7 11.3Q12.6 11.2 12.4 11.1Q12.2 11.0 12.0 11.0Q11.8 11.0 11.6 11.1Q11.4 11.2 11.3 11.3Q11.2 11.4 11.1 11.6Q11.0 11.8 11.0 12.0Q11.0 12.2 11.1 12.4Q11.2 12.6 11.3 12.7Q11.4 12.8 11.6 12.9Q11.8 13.0 12.0 13.0Q12.2 13.0 12.4 12.9Q12.6 12.8 12.7 12.7Q12.8 12.6 12.9 12.4Q13.0 12.2 13.0 12.0Z" fill="#DDDDDD" fill-opacity="1.00" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.0 12.0Q12.0 12.0 22.0 12.0" fill="none" stroke="#888888" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class NumberLineSlider(ControlMobject):
    def __init__(
        self,
        value: float = 0,
        value_type: type = np.float64,
        min_value: float = -10.0,
        max_value: float = 10.0,
        step: PositiveFloat | None = None,
        number_line_kwargs: Annotated[dict, Kwargs("datacut.mobject.number_line.NumberLine", exclude=('x_range',))] = {
            "width": 2,
        },
        circle_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Circle")] = {
            "radius": 0.1,
            "stroke_color": GREY_A,
            "fill_color": GREY_A,
            "fill_opacity": 1.0
        },
        number_line_step: PositiveFloat | None = None,
        **kwargs
    ):
        nl_kwargs = dict(number_line_kwargs)
        if "x_range" in nl_kwargs:
            raise ValueError("x_range should not be specified in number_line_kwargs. Use min_value, max_value and step instead.")
        else:
            nl_kwargs["x_range"] = (min_value, max_value, number_line_step) if number_line_step is not None else (min_value, max_value, step) if step is not None else (min_value, max_value)

        if "width" not in nl_kwargs and "unit_size" not in nl_kwargs:
            nl_kwargs["width"] = 2

        self.value_type = value_type
        self.min_value = min_value
        self.max_value = max_value
        self.step = step
        self.number_line_kwargs = nl_kwargs
        self.circle_kwargs = dict(circle_kwargs)

        self.bar = NumberLine(**self.number_line_kwargs)
        self.slider = Circle(**self.circle_kwargs)
        self.set_value_anim(value)

        self.slider.add_mouse_drag_listner(self.slider_on_mouse_drag)
        self.bar.add_mouse_press_listner(self.bar_on_mouse_press)
        self.bar.add_mouse_drag_listner(self.slider_on_mouse_drag)

        super().__init__(value, self.bar, self.slider, **kwargs)

    def assert_value(self, value: float) -> None:
        assert self.min_value <= value <= self.max_value

    def set_value_anim(self, value: float) -> None:
        self.slider.move_to(self.bar.n2p(value))

    def bar_on_mouse_press(self, mob, event_data: dict[str, np.ndarray]) -> bool:
        self.set_value(self.get_value_from_point(event_data["point"]))
        return False

    def slider_on_mouse_drag(self, mob, event_data: dict[str, np.ndarray]) -> bool:
        self.set_value(self.get_value_from_point(event_data["point"]))
        return False

    # Helper Methods

    def get_value_from_point(self, point: np.ndarray) -> float:
        value = float(np.clip(self.bar.p2n(point), self.min_value, self.max_value))
        if self.step is not None:
            no_of_steps = int((value - self.min_value) / self.step)
            value_nearest_to_step = self.min_value + no_of_steps * self.step
            return value_nearest_to_step
        return value

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 12.0Q12.0 12.0 22.0 12.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.0 13.0Q2.0 12.0 2.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.0 13.0Q3.0 12.0 3.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4.0 13.0Q4.0 12.0 4.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5.0 13.0Q5.0 12.0 5.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.0 13.0Q6.0 12.0 6.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.0 13.0Q7.0 12.0 7.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.0 13.0Q8.0 12.0 8.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.0 13.0Q9.0 12.0 9.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.0 13.0Q10.0 12.0 10.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.0 13.0Q11.0 12.0 11.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 13.0Q12.0 12.0 12.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.0 13.0Q13.0 12.0 13.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.0 13.0Q14.0 12.0 14.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.0 13.0Q15.0 12.0 15.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.0 13.0Q16.0 12.0 16.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.0 13.0Q17.0 12.0 17.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M18.0 13.0Q18.0 12.0 18.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.0 13.0Q19.0 12.0 19.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.0 13.0Q20.0 12.0 20.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.0 13.0Q21.0 12.0 21.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 13.0Q22.0 12.0 22.0 11.0" fill="none" stroke="#BBBBBB" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.0 12.0Q13.0 11.8 12.9 11.6Q12.8 11.4 12.7 11.3Q12.6 11.2 12.4 11.1Q12.2 11.0 12.0 11.0Q11.8 11.0 11.6 11.1Q11.4 11.2 11.3 11.3Q11.2 11.4 11.1 11.6Q11.0 11.8 11.0 12.0Q11.0 12.2 11.1 12.4Q11.2 12.6 11.3 12.7Q11.4 12.8 11.6 12.9Q11.8 13.0 12.0 13.0Q12.2 13.0 12.4 12.9Q12.6 12.8 12.7 12.7Q12.8 12.6 12.9 12.4Q13.0 12.2 13.0 12.0Z" fill="#DDDDDD" fill-opacity="1.00" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ColorSliders(Group):
    def __init__(
        self,
        sliders_kwargs: Annotated[dict, Kwargs("datacut.mobject.interactive.LinearNumberSlider", exclude=('value', 'min_value', 'max_value', 'step'))] = {},
        rect_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Rectangle")] = {
            "width": 2.0,
            "height": 0.5,
            "stroke_opacity": 1.0
        },
        background_grid_kwargs: dict = {
            "colors": [GREY_A, GREY_C],
            "single_square_len": 0.1
        },
        sliders_buff: float = MED_LARGE_BUFF,
        default_rgb_value: int = 255,
        default_a_value: int = 1,
        **kwargs
    ):
        self.sliders_kwargs = sliders_kwargs
        self.rect_kwargs = rect_kwargs
        self.background_grid_kwargs = background_grid_kwargs
        self.sliders_buff = sliders_buff
        self.default_rgb_value = default_rgb_value
        self.default_a_value = default_a_value

        rgb_kwargs = {"value": self.default_rgb_value, "min_value": 0, "max_value": 255, "step": 1}
        a_kwargs = {"value": self.default_a_value, "min_value": 0, "max_value": 1, "step": 0.04}

        self.r_slider = LinearNumberSlider(**self.sliders_kwargs, **rgb_kwargs)
        self.g_slider = LinearNumberSlider(**self.sliders_kwargs, **rgb_kwargs)
        self.b_slider = LinearNumberSlider(**self.sliders_kwargs, **rgb_kwargs)
        self.a_slider = LinearNumberSlider(**self.sliders_kwargs, **a_kwargs)
        self.sliders = Group(
            self.r_slider,
            self.g_slider,
            self.b_slider,
            self.a_slider
        )
        self.sliders.arrange(DOWN, buff=self.sliders_buff)

        self.r_slider.slider.set_color(RED)
        self.g_slider.slider.set_color(GREEN)
        self.b_slider.slider.set_color(BLUE)
        self.a_slider.slider.set_color_by_gradient(BLACK, WHITE)

        self.selected_color_box = Rectangle(**self.rect_kwargs)
        self.selected_color_box.add_updater(
            lambda mob: mob.set_fill(
                self.get_picked_color(), self.get_picked_opacity()
            )
        )
        self.background = self.get_background()

        super().__init__(
            Group(self.background, self.selected_color_box).fix_in_frame(),
            self.sliders,
            **kwargs
        )

        self.arrange(DOWN)

    def get_background(self) -> VGroup:
        single_square_len = self.background_grid_kwargs["single_square_len"]
        colors = self.background_grid_kwargs["colors"]
        width = self.rect_kwargs["width"]
        height = self.rect_kwargs["height"]
        rows = int(height / single_square_len)
        cols = int(width / single_square_len)
        cols = (cols + 1) if (cols % 2 == 0) else cols

        single_square = Square(single_square_len)
        grid = single_square.get_grid(n_rows=rows, n_cols=cols, buff=0.0)
        grid.stretch_to_fit_width(width)
        grid.stretch_to_fit_height(height)
        grid.move_to(self.selected_color_box)

        for idx, square in enumerate(grid):
            assert isinstance(square, Square)
            square.set_stroke(width=0.0, opacity=0.0)
            square.set_fill(colors[idx % len(colors)], 1.0)

        return grid

    def set_value(self, r: float, g: float, b: float, a: float):
        self.r_slider.set_value(r)
        self.g_slider.set_value(g)
        self.b_slider.set_value(b)
        self.a_slider.set_value(a)

    def get_value(self) -> np.ndarary:
        r = self.r_slider.get_value() / 255
        g = self.g_slider.get_value() / 255
        b = self.b_slider.get_value() / 255
        alpha = self.a_slider.get_value()
        return np.array((r, g, b, alpha))

    def get_picked_color(self) -> str:
        rgba = self.get_value()
        return rgb_to_hex(rgba[:3])

    def get_picked_opacity(self) -> float:
        rgba = self.get_value()
        return rgba[3]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="5,5 19,5 19,2 5,2" fill="#94A3B8" fill-opacity="0.70" stroke="#94A3B8" stroke-width="0.8"/>'
        '<polygon points="5,21 6,22 6,22 12,22 12,22 18,22 18,22 19,21 19,7 18,7 12,7 12,7 6,7 5,7" fill="#94A3B8" fill-opacity="0.70" stroke="#94A3B8" stroke-width="0.8"/>'
        '</svg>'
    )


class Textbox(ControlMobject):
    def __init__(
        self,
        value: str = "",
        value_type: np.dtype = np.dtype(object),
        box_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Rectangle")] = {
            "width": 2.0,
            "height": 1.0,
            "fill_color": DEFAULT_MOBJECT_COLOR,
            "fill_opacity": 1.0,
        },
        text_kwargs: Annotated[dict, Kwargs("datacut.mobject.svg.text_mobject.Text", exclude=('text',))] = {
            "color": BLUE
        },
        text_buff: float = MED_SMALL_BUFF,
        isInitiallyActive: bool = False,
        active_color: ManimColor = BLUE,
        deactive_color: ManimColor = RED,
        **kwargs
    ):
        self.value_type = value_type
        self.box_kwargs = box_kwargs
        self.text_kwargs = text_kwargs
        self.text_buff = text_buff
        self.isInitiallyActive = isInitiallyActive
        self.active_color = active_color
        self.deactive_color = deactive_color

        self.isActive = self.isInitiallyActive
        self.box = Rectangle(**self.box_kwargs)
        self.box.add_mouse_press_listner(self.box_on_mouse_press)
        self.text = Text(value, **self.text_kwargs)
        super().__init__(value, self.box, self.text, **kwargs)
        self.update_text(value)
        self.active_anim(self.isActive)
        self.add_key_press_listner(self.on_key_press)

    @classmethod
    async def create(
        cls,
        value: str = "",
        value_type: np.dtype = np.dtype(object),
        box_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Rectangle")] = {
            "width": 2.0,
            "height": 1.0,
            "fill_color": DEFAULT_MOBJECT_COLOR,
            "fill_opacity": 1.0,
        },
        text_kwargs: Annotated[dict, Kwargs("datacut.mobject.svg.text_mobject.Text", exclude=('text',))] = {
            "color": BLUE
        },
        text_buff: float = MED_SMALL_BUFF,
        isInitiallyActive: bool = False,
        active_color: ManimColor = BLUE,
        deactive_color: ManimColor = RED,
        **kwargs
    ) -> Textbox:
        import inspect, sys
        if sys.platform != "emscripten":
            return cls(
                value=value,
                value_type=value_type,
                box_kwargs=box_kwargs,
                text_kwargs=text_kwargs,
                text_buff=text_buff,
                isInitiallyActive=isInitiallyActive,
                active_color=active_color,
                deactive_color=deactive_color,
                **kwargs,
            )
        inst = cls.__new__(cls)
        inst.value_type = value_type
        inst.box_kwargs = box_kwargs
        inst.text_kwargs = text_kwargs
        inst.text_buff = text_buff
        inst.isInitiallyActive = isInitiallyActive
        inst.active_color = active_color
        inst.deactive_color = deactive_color
        inst.isActive = inst.isInitiallyActive
        inst.box = Rectangle(**inst.box_kwargs)
        inst.box.add_mouse_press_listner(inst.box_on_mouse_press)
        text = Text.create(value, **inst.text_kwargs)
        inst.text = await text if inspect.isawaitable(text) else text
        ControlMobject.__init__(inst, value, inst.box, inst.text, **kwargs)
        await inst.update_text_async(value)
        inst.active_anim(inst.isActive)
        inst.add_key_press_listner(inst.on_key_press)
        return inst

    async def update_text_async(self, value: str) -> None:
        import inspect
        old_text = self.text
        self.remove(old_text)
        text = Text.create(value, **self.text_kwargs)
        text = await text if inspect.isawaitable(text) else text
        height = text.get_height()
        if text.get_width() > 0:
            text.set_width(self.box.get_width() - 2 * self.text_buff)
            if text.get_height() > height:
                text.set_height(height)
        text.add_updater(lambda mob: mob.move_to(self.box))
        text.fix_in_frame()
        self.text = text
        self.add(text)

    def set_value_anim(self, value: str) -> None:
        import sys
        if sys.platform == "emscripten":
            import asyncio
            asyncio.create_task(self.update_text_async(value))
            return
        self.update_text(value)

    def update_text(self, value: str) -> None:
        text = self.text
        self.remove(text)
        text.__init__(value, **self.text_kwargs)
        height = text.get_height()
        text.set_width(self.box.get_width() - 2 * self.text_buff)
        if text.get_height() > height:
            text.set_height(height)
        text.add_updater(lambda mob: mob.move_to(self.box))
        text.fix_in_frame()
        self.add(text)

    def active_anim(self, isActive: bool) -> None:
        if isActive:
            self.box.set_stroke(self.active_color)
        else:
            self.box.set_stroke(self.deactive_color)

    def box_on_mouse_press(self, mob, event_data) -> bool:
        self.isActive = not self.isActive
        self.active_anim(self.isActive)
        return False

    def on_key_press(self, mob: Mobject, event_data: dict[str, int]) -> bool | None:
        symbol = event_data["symbol"]
        modifiers = event_data["modifiers"]
        char = chr(symbol)
        if mob.isActive:
            old_value = mob.get_value()
            new_value = old_value
            if char.isalnum():
                if modifiers & Mods.SHIFT:
                    new_value = old_value + char.upper()
                else:
                    new_value = old_value + char.lower()
            elif symbol == Keys.SPACE:
                new_value = old_value + char
            elif symbol == Keys.TAB:
                new_value = old_value + '\t'
            elif symbol == Keys.BACKSPACE:
                new_value = old_value[:-1] or ''
            mob.set_value(new_value)
            return False

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 7.0Q12.0 7.0 2.0 7.0Q2.0 12.0 2.0 17.0Q12.0 17.0 22.0 17.0Q22.0 12.0 22.0 7.0Z" fill="#FFFFFF" fill-opacity="1.00" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


def _opener_text_kwargs(kwargs: dict) -> dict:
    """ControlPanel's opener text, whose default size stays proportional with legacy_font_scaling"""
    return {"_linear_font_size": kwargs.get("font_size") == 8.33, **kwargs}


class ControlPanel(Group):
    def __init__(
        self,
        *controls: ControlMobject,
        panel_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Rectangle")] = {
            "width": FRAME_WIDTH / 4,
            "height": MED_SMALL_BUFF + FRAME_HEIGHT,
            "fill_color": GREY_C,
            "fill_opacity": 1.0,
            "stroke_width": 0.0
        },
        opener_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Rectangle")] = {
            "width": FRAME_WIDTH / 8,
            "height": 0.5,
            "fill_color": GREY_C,
            "fill_opacity": 1.0
        },
        opener_text_kwargs: Annotated[dict, Kwargs("datacut.mobject.svg.text_mobject.Text")] = {
            "text": "Control Panel",
            "font_size": 8.33
        },
        **kwargs
    ):
        self.panel_kwargs = panel_kwargs
        self.opener_kwargs = opener_kwargs
        self.opener_text_kwargs = opener_text_kwargs

        self.panel = Rectangle(**self.panel_kwargs)
        self.panel.to_corner(UP + LEFT, buff=0)
        self.panel.shift(self.panel.get_height() * UP)
        self.panel.add_mouse_scroll_listner(self.panel_on_mouse_scroll)

        self.panel_opener_rect = Rectangle(**self.opener_kwargs)
        # The default size is proportional even with legacy_font_scaling on
        self.panel_info_text = Text(**_opener_text_kwargs(self.opener_text_kwargs))
        self.panel_info_text.move_to(self.panel_opener_rect)

        self.panel_opener = Group(self.panel_opener_rect, self.panel_info_text)
        self.panel_opener.next_to(self.panel, DOWN, aligned_edge=DOWN)
        self.panel_opener.add_mouse_drag_listner(self.panel_opener_on_mouse_drag)

        self.controls = Group(*controls)
        self.controls.arrange(DOWN, center=False, aligned_edge=ORIGIN)
        self.controls.move_to(self.panel)

        super().__init__(
            self.panel, self.panel_opener,
            self.controls,
            **kwargs
        )

        self.move_panel_and_controls_to_panel_opener()
        self.fix_in_frame()

    @classmethod
    async def create(
        cls,
        *controls: ControlMobject,
        panel_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Rectangle")] = {
            "width": FRAME_WIDTH / 4,
            "height": MED_SMALL_BUFF + FRAME_HEIGHT,
            "fill_color": GREY_C,
            "fill_opacity": 1.0,
            "stroke_width": 0.0
        },
        opener_kwargs: Annotated[dict, Kwargs("datacut.mobject.geometry.Rectangle")] = {
            "width": FRAME_WIDTH / 8,
            "height": 0.5,
            "fill_color": GREY_C,
            "fill_opacity": 1.0
        },
        opener_text_kwargs: Annotated[dict, Kwargs("datacut.mobject.svg.text_mobject.Text")] = {
            "text": "Control Panel",
            "font_size": 8.33
        },
        **kwargs
    ) -> ControlPanel:
        import inspect, sys
        if sys.platform != "emscripten":
            return cls(
                *controls,
                panel_kwargs=panel_kwargs,
                opener_kwargs=opener_kwargs,
                opener_text_kwargs=opener_text_kwargs,
                **kwargs,
            )
        inst = cls.__new__(cls)
        inst.panel_kwargs = panel_kwargs
        inst.opener_kwargs = opener_kwargs
        inst.opener_text_kwargs = opener_text_kwargs

        inst.panel = Rectangle(**inst.panel_kwargs)
        inst.panel.to_corner(UP + LEFT, buff=0)
        inst.panel.shift(inst.panel.get_height() * UP)
        inst.panel.add_mouse_scroll_listner(inst.panel_on_mouse_scroll)

        inst.panel_opener_rect = Rectangle(**inst.opener_kwargs)
        text_mob = Text.create(**_opener_text_kwargs(inst.opener_text_kwargs))
        inst.panel_info_text = await text_mob if inspect.isawaitable(text_mob) else text_mob
        inst.panel_info_text.move_to(inst.panel_opener_rect)

        inst.panel_opener = Group(inst.panel_opener_rect, inst.panel_info_text)
        inst.panel_opener.next_to(inst.panel, DOWN, aligned_edge=DOWN)
        inst.panel_opener.add_mouse_drag_listner(inst.panel_opener_on_mouse_drag)

        inst.controls = Group(*controls)
        inst.controls.arrange(DOWN, center=False, aligned_edge=ORIGIN)
        inst.controls.move_to(inst.panel)

        Group.__init__(inst, inst.panel, inst.panel_opener, inst.controls, **kwargs)
        inst.move_panel_and_controls_to_panel_opener()
        inst.fix_in_frame()
        return inst

    def move_panel_and_controls_to_panel_opener(self) -> None:
        self.panel.next_to(
            self.panel_opener_rect,
            direction=UP,
            buff=0
        )

        controls_old_x = self.controls.get_x()
        self.controls.next_to(
            self.panel_opener_rect,
            direction=UP,
            buff=MED_SMALL_BUFF
        )

        self.controls.set_x(controls_old_x)

    def add_controls(self, *new_controls: ControlMobject) -> None:
        self.controls.add(*new_controls)
        self.move_panel_and_controls_to_panel_opener()

    def remove_controls(self, *controls_to_remove: ControlMobject) -> None:
        self.controls.remove(*controls_to_remove)
        self.move_panel_and_controls_to_panel_opener()

    def open_panel(self):
        panel_opener_x = self.panel_opener.get_x()
        self.panel_opener.to_corner(DOWN + LEFT, buff=0.0)
        self.panel_opener.set_x(panel_opener_x)
        self.move_panel_and_controls_to_panel_opener()
        return self

    def close_panel(self):
        panel_opener_x = self.panel_opener.get_x()
        self.panel_opener.to_corner(UP + LEFT, buff=0.0)
        self.panel_opener.set_x(panel_opener_x)
        self.move_panel_and_controls_to_panel_opener()
        return self

    def panel_opener_on_mouse_drag(self, mob, event_data: dict[str, np.ndarray]) -> bool:
        point = event_data["point"]
        self.panel_opener.match_y(Dot(point))
        self.move_panel_and_controls_to_panel_opener()
        return False

    def panel_on_mouse_scroll(self, mob, event_data: dict[str, np.ndarray]) -> bool:
        offset = event_data["offset"]
        factor = 10 * offset[1]
        self.controls.set_y(self.controls.get_y() + factor)
        return False

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M16 2Q12 2 8 2Q8 11 8 21Q12 21 16 21Q16 11 16 2Z" fill="#888888" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14 21Q12 21 10 21Q10 21 10 22Q12 22 14 22Q14 21 14 21Z" fill="#888888" fill-opacity="1.00" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11 22Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 22 11 22Q11 22 11 22Q11 22 11 22Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21ZM11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 22 11 22Q11 22 11 22Q11 22 11 22Q11 22 11 21Q11 21 11 21Q11 21 11 21Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11 21Q11 21 11 22Q11 22 11 22Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 12 21Q12 21 12 21Q12 21 12 22Q12 22 12 22Q12 21 12 21Q12 21 12 21Q12 21 12 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Q11 21 11 21Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 22Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 22Q12 22 12 22Q12 22 12 22Q12 22 12 22Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 21Q12 21 12 22Q12 22 12 22Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21ZM12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 22 12 22Q12 22 12 22Q12 22 12 22Q12 22 12 21Q12 21 12 21Q12 21 12 21Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 21Q12 21 12 21Q12 21 12 21Q12 22 12 22Q12 22 12 22Q12 22 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21ZM12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 22Q12 22 12 22Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21ZM12 22Q12 22 12 22Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 21Q12 21 12 22Q12 22 12 22Q12 22 12 22Q12 22 12 22Q12 22 12 21Q12 22 12 22Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 21Q12 21 12 22Q12 22 13 22Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 22Q13 22 13 22Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 12 21Q12 21 12 21Q12 21 12 21Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21ZM13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 22 13 22Q13 22 13 22Q13 22 13 22Q13 22 13 22Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 21Q13 21 13 21Q13 21 13 21Q13 22 13 22Q13 22 13 22Q13 22 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Q13 21 13 21Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 12Q12 12 11 12Q11 13 11 15Q12 15 13 15Q13 13 13 12Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 16Q13 16 13 16Q13 16 13 16Q13 15 12 15Q12 15 12 15Q12 15 12 15Q11 15 11 16Q11 16 11 16Q11 16 11 16Q11 17 11 17Q11 17 11 17Q11 17 12 18Q12 18 12 18Q12 18 12 18Q13 17 13 17Q13 17 13 17Q13 17 13 16Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 18Q11 19 11 20Q12 20 13 20Q13 19 12 18Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
