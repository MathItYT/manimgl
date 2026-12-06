from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Numbers & Camera'

from manimlib.animation.animation import Animation
from manimlib.mobject.numbers import DecimalNumber
from manimlib.utils.bezier import interpolate
from manimlib.utils.simple_functions import clip

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from typing import Callable


class ChangingDecimal(Animation):
    def __init__(
        self,
        decimal_mob: DecimalNumber,
        number_update_func: Annotated[Callable[[float], float], Example('lambda a: 100 * a')],
        suspend_mobject_updating: bool = False,
        **kwargs
    ):
        assert isinstance(decimal_mob, DecimalNumber)
        self.number_update_func = number_update_func
        super().__init__(
            decimal_mob,
            suspend_mobject_updating=suspend_mobject_updating,
            **kwargs
        )
        self.mobject = decimal_mob

    def interpolate_mobject(self, alpha: float) -> None:
        true_alpha = self.rate_func(self.time_spanned_alpha(alpha))
        new_value = self.number_update_func(true_alpha)
        self.mobject.set_value(new_value)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<text x="12" y="12.5" text-anchor="middle" fill="#DDDDDD" font-size="10" font-weight="700" font-family="sans-serif">4.2</text>'
        '<path d="M3 18Q6 14.5 9 18T15 18T21 18" stroke="#58C4DD" stroke-width="1.3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class ChangeDecimalToValue(ChangingDecimal):
    def __init__(
        self,
        decimal_mob: DecimalNumber,
        target_number: Annotated[float | complex, Example('100')],
        **kwargs
    ):
        start_number = decimal_mob.number
        super().__init__(
            decimal_mob,
            lambda a: interpolate(start_number, target_number, a),
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<text x="10" y="16" text-anchor="middle" fill="#DDDDDD" font-size="10" font-weight="700" font-family="sans-serif">2.5</text>'
        '<path d="M20 18V8" stroke="#83C167" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M20 6L21.5 8.6L18.5 8.6Z" fill="#83C167"/>'
        '</svg>'
    )


class CountInFrom(ChangingDecimal):
    def __init__(
        self,
        decimal_mob: DecimalNumber,
        source_number: float | complex = 0,
        **kwargs
    ):
        start_number = decimal_mob.get_value()
        super().__init__(
            decimal_mob,
            lambda a: interpolate(source_number, start_number, clip(a, 0, 1)),
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<text x="5.5" y="15.5" text-anchor="middle" fill="#DDDDDD" fill-opacity="0.4" font-size="9" font-weight="700" font-family="sans-serif">0</text>'
        '<path d="M9 12H13.5" stroke="#94A3B8" stroke-width="1.3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M15.5 12L13.4 13.2L13.4 10.8Z" fill="#94A3B8"/>'
        '<text x="19.5" y="16.5" text-anchor="middle" fill="#DDDDDD" font-size="11" font-weight="700" font-family="sans-serif">9</text>'
        '</svg>'
    )
