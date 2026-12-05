from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Text & Math'
from functools import lru_cache

import numpy as np

from manimlib.constants import DOWN, LEFT, RIGHT, UP
from manimlib.constants import DEFAULT_MOBJECT_COLOR
from manimlib.mobject.svg.tex_mobject import Tex
from manimlib.mobject.svg.text_mobject import Text
from manimlib.mobject.types.vectorized_mobject import VGroup, VMobject
from manimlib.utils.paths import straight_path
from manimlib.utils.bezier import interpolate
from manimlib.typing import UnsignedFloat, UnsignedInt

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import FontSize, Opacity, StrokeWidth
    from typing import TypeVar, Callable
    from manimlib.mobject.mobject import Mobject
    from manimlib.typing import ManimColor, Vect3, Self

    T = TypeVar("T", bound=VMobject)


@lru_cache()
def char_to_cahced_mob(char: str, **text_config):
    return Tex(char, **text_config)


class DecimalNumber(VMobject):
    def __init__(
        self,
        number: float | complex = 0,
        color: ManimColor = DEFAULT_MOBJECT_COLOR,
        stroke_width: StrokeWidth = 0,
        fill_opacity: Opacity = 1.0,
        fill_border_width: UnsignedFloat = 0.5,
        num_decimal_places: UnsignedInt = 2,
        min_total_width: Optional[int] = 0,
        include_sign: bool = False,
        group_with_commas: bool = True,
        digit_buff_per_font_unit: float = 0.001,
        show_ellipsis: bool = False,
        unit: str | None = None,  # Aligned to bottom unless it starts with "^"
        include_background_rectangle: bool = False,
        hide_zero_components_on_complex: bool = True,
        edge_to_fix: Vect3 = LEFT,
        font_size: FontSize = 48,
        text_config: dict = dict(),  # Do not pass in font_size here
        **kwargs
    ):
        self.num_decimal_places = num_decimal_places
        self.include_sign = include_sign
        self.group_with_commas = group_with_commas
        self.min_total_width = min_total_width
        self.digit_buff_per_font_unit = digit_buff_per_font_unit
        self.show_ellipsis = show_ellipsis
        self.unit = unit
        self.include_background_rectangle = include_background_rectangle
        self.hide_zero_components_on_complex = hide_zero_components_on_complex
        self.edge_to_fix = edge_to_fix
        self.font_size = font_size
        self.text_config = dict(text_config)
        skip_text_render = kwargs.pop("_skip_text_render", False)

        super().__init__(
            color=color,
            stroke_width=stroke_width,
            fill_opacity=fill_opacity,
            fill_border_width=fill_border_width,
            **kwargs
        )

        if not skip_text_render:
            self.set_submobjects_from_number(number)
        self.init_colors()
        self.draw_fills_together_if_disjoint()

    def set_submobjects_from_number(self, number: float | complex) -> None:
        # Create the submobject list
        self.number = number
        self.num_string = self.get_num_string(number)

        # Submob_templates will be a list of cached Tex and Text mobjects,
        # with the intent of calling .copy or .become on them
        submob_templates = list(map(self.char_to_mob, self.num_string))
        if self.show_ellipsis:
            dots = self.char_to_mob("...")
            dots.arrange(RIGHT, buff=2 * dots[0].get_width())
            submob_templates.append(dots)
        if self.unit is not None:
            submob_templates.append(self.char_to_mob(self.unit))

        # Set internals
        font_size = self.get_font_size()
        if len(submob_templates) == len(self.submobjects):
            for sm, smt in zip(self.submobjects, submob_templates):
                sm.become(smt)
                sm.scale(font_size / smt.font_size)
        else:
            self.set_submobjects([
                smt.copy().scale(font_size / smt.font_size)
                for smt in submob_templates
            ])

        digit_buff = self.digit_buff_per_font_unit * font_size
        self.arrange(RIGHT, buff=digit_buff, aligned_edge=DOWN)

        # Handle alignment of special characters
        for i, c in enumerate(self.num_string):
            if c == "–" and len(self.num_string) > i + 1:
                self[i].align_to(self[i + 1], UP)
                self[i].shift(self[i + 1].get_height() * DOWN / 2)
            elif c == ",":
                self[i].shift(self[i].get_height() * DOWN / 2)
        if self.unit and self.unit.startswith("^"):
            self[-1].align_to(self, UP)

        if self.include_background_rectangle:
            self.add_background_rectangle()

    _glyph_cache_by_font: dict = {}

    async def init_glyph_cache_async(self) -> dict:
        try:
            font_key = (self.get_font_size(), tuple(sorted((k, str(v)) for k, v in self.text_config.items())))
        except Exception:
            font_key = self.get_font_size()
        if font_key not in DecimalNumber._glyph_cache_by_font:
            from manimlib.mobject.svg.typst_mobject import Typst
            chars = "0123456789.-+–, i"
            t = await Typst.create(chars, isolate=tuple(chars), font_size=self.get_font_size(), **self.text_config)
            cache = {}
            for idx, ch in enumerate(chars):
                indices = t.find_submobject_indices_by_span((idx, idx + 1))
                if indices:
                    mob = VGroup(*(t.submobjects[i].copy() for i in indices))
                    mob.font_size = self.get_font_size()
                    cache[ch] = mob
            blank = VMobject()
            blank.font_size = self.get_font_size()
            cache[" "] = blank
            DecimalNumber._glyph_cache_by_font[font_key] = cache
        cache = DecimalNumber._glyph_cache_by_font[font_key]
        if self.show_ellipsis and "..." not in cache:
            from manimlib.mobject.svg.typst_mobject import Typst
            dots = await Typst.create("...", font_size=self.get_font_size(), **self.text_config)
            dots.font_size = self.get_font_size()
            cache["..."] = dots
        if self.unit is not None and self.unit not in cache:
            import inspect
            from manimlib.mobject.svg.tex_mobject import Tex
            unit_mob = Tex.create(self.unit, font_size=self.get_font_size(), **self.text_config)
            if inspect.isawaitable(unit_mob):
                unit_mob = await unit_mob
            unit_mob.font_size = self.get_font_size()
            cache[self.unit] = unit_mob
        self._glyph_cache = cache
        return self._glyph_cache

    @classmethod
    async def create(cls, number: float | complex = 0, **kwargs):
        """Asynchronously construct a DecimalNumber in browser/Pyodide."""
        import sys
        if sys.platform != "emscripten":
            return cls(number, **kwargs)

        obj = cls(number, _skip_text_render=True, **kwargs)
        await obj.init_glyph_cache_async()
        obj.set_submobjects_from_number(number)
        obj.init_colors()
        obj.draw_fills_together_if_disjoint()
        return obj

    async def set_submobjects_from_number_async(self, number: float | complex) -> None:
        """Browser-safe counterpart of set_submobjects_from_number.

        Pyodide cannot use the synchronous Text/Tex renderers here because
        their SVG backend is asynchronous in the browser. Typst.create()
        provides the same awaitable construction path used by the rest of
        the browser text backend and defaults to New Computer Modern.
        """
        self.number = number
        self.num_string = self.get_num_string(number)

        from manimlib.mobject.svg.typst_mobject import Typst

        font_size = self.get_font_size()
        isolate = tuple(self.num_string)
        number_mob = await Typst.create(
            self.num_string,
            isolate=isolate,
            font_size=font_size,
            **self.text_config,
        )

        # Keep the complete number in a single Typst expression so that
        # punctuation uses its natural glyph metrics.  Do not render the
        # characters independently: that would normalize the decimal point
        # to the same nominal size as a digit.
        submob_templates = []
        for index in range(len(self.num_string)):
            indices = number_mob.find_submobject_indices_by_span(
                (index, index + 1)
            )
            if indices:
                submob_templates.append(
                    VGroup(*(number_mob.submobjects[i] for i in indices))
                )

        if self.show_ellipsis:
            dots = await Typst.create(
                "...",
                font_size=font_size,
                **self.text_config,
            )
            dots.arrange(RIGHT, buff=2 * dots[0].get_width())
            submob_templates.append(dots)

        if self.unit is not None:
            unit = await Typst.create(
                self.unit,
                font_size=font_size,
                **self.text_config,
            )
            submob_templates.append(unit)

        # Typst compilation is asynchronous. An animation may move or
        # restyle this object while the browser is awaiting the SVG.
        # Capture both pieces of state immediately before replacing the
        # glyph hierarchy, not before the await above.
        anchor = self.get_edge_center(self.edge_to_fix)
        style = self.get_style()

        self.set_submobjects([
            smt.copy()
            for smt in submob_templates
        ])

        # set_submobjects() detaches the old glyph family. Group VFX such as
        # Glow are bound to the concrete family members by add_vfx(), so the
        # freshly created Typst glyphs must be rebound after every async
        # rebuild. Keep the effect itself on DecimalNumber and only restore
        # the family binding here.
        group_effects = [
            effect
            for effect in self.get_vfx_list()
            if getattr(effect, "is_group_effect", False)
            or getattr(effect, "name", "") in (
                "Glow",
                "Mask",
                "LiquidGlass",
                "DropShadow",
                "GaussianBlur",
                "Vignette",
            )
        ]
        if group_effects:
            for mob in self.get_family():
                mob._vfx_group = self

        # Typst glyphs carry their own default fill color (black), so the
        # DecimalNumber style must be restored after replacing the SVG
        # hierarchy. Use the DecimalNumber's own style rather than a
        # particular glyph, because the glyphs are freshly created.
        self.set_style(**style)

        digit_buff = self.digit_buff_per_font_unit * font_size
        self.arrange(RIGHT, buff=digit_buff, aligned_edge=DOWN)
        self.move_to(anchor, self.edge_to_fix)

        for i, c in enumerate(self.num_string):
            if c == "–" and len(self.num_string) > i + 1:
                self[i].align_to(self[i + 1], UP)
                self[i].shift(self[i + 1].get_height() * DOWN / 2)
            elif c == ",":
                self[i].shift(self[i].get_height() * DOWN / 2)
        if self.unit and self.unit.startswith("^"):
            self[-1].align_to(self, UP)
        if self.include_background_rectangle:
            self.add_background_rectangle()

    def get_num_string(self, number: float | complex) -> str:
        if isinstance(number, complex):
            if self.hide_zero_components_on_complex and number.imag == 0:
                number = number.real
                formatter = self.get_formatter()
            elif self.hide_zero_components_on_complex and number.real == 0:
                number = number.imag
                formatter = self.get_formatter() + "i"
            else:
                formatter = self.get_complex_formatter()
        else:
            formatter = self.get_formatter()
        if self.num_decimal_places == 0 and isinstance(number, float):
            number = int(number)
        num_string = formatter.format(number)

        rounded_num = np.round(number, self.num_decimal_places)
        if num_string.startswith("-") and rounded_num == 0:
            if self.include_sign:
                num_string = "+" + num_string[1:]
            else:
                num_string = num_string[1:]
        num_string = num_string.replace("-", "–")
        return num_string

    def char_to_mob(self, char: str) -> VMobject:
        cache = getattr(self, "_glyph_cache", None)
        if cache and char in cache:
            return cache[char].copy()
        return char_to_cahced_mob(char, **self.text_config)

    def interpolate(
        self,
        mobject1: Mobject,
        mobject2: Mobject,
        alpha: float,
        path_func: Callable[[np.ndarray, np.ndarray, float], np.ndarray] = straight_path
    ) -> Self:
        super().interpolate(mobject1, mobject2, alpha, path_func)
        if hasattr(mobject1, "font_size") and hasattr(mobject2, "font_size"):
            self.font_size = interpolate(mobject1.font_size, mobject2.font_size, alpha)

    def get_font_size(self) -> float:
        return self.font_size

    def get_formatter(self, **kwargs) -> str:
        """
        Configuration is based first off instance attributes,
        but overwritten by any kew word argument.  Relevant
        key words:
        - include_sign
        - group_with_commas
        - num_decimal_places
        - field_name (e.g. 0 or 0.real)
        """
        if not kwargs:
            cached = getattr(self, "_cached_formatter", None)
            if cached is not None:
                return cached
        config = dict([
            (attr, getattr(self, attr))
            for attr in [
                "include_sign",
                "group_with_commas",
                "num_decimal_places",
                "min_total_width",
            ]
        ])
        config.update(kwargs)
        ndp = config["num_decimal_places"]
        formatter = "".join([
            "{",
            config.get("field_name", ""),
            ":",
            "+" if config["include_sign"] else "",
            "0" + str(config.get("min_total_width", "")) if config.get("min_total_width") else "",
            "," if config["group_with_commas"] else "",
            f".{ndp}f" if ndp > 0 else "d",
            "}",
        ])
        if not kwargs:
            self._cached_formatter = formatter
        return formatter

    def get_complex_formatter(self, **kwargs) -> str:
        return "".join([
            self.get_formatter(field_name="0.real"),
            self.get_formatter(field_name="0.imag", include_sign=True),
            "i"
        ])

    def get_tex(self):
        return self.num_string

    def set_value(self, number: float | complex) -> Self:
        move_to_point = self.get_edge_center(self.edge_to_fix)
        style = self.family_members_with_points()[0].get_style()
        self.set_submobjects_from_number(number)
        self.move_to(move_to_point, self.edge_to_fix)
        self.set_style(**style)
        for submob in self.get_family():
            submob.uniforms.update(self.uniforms)
        self.draw_fills_together_if_disjoint()
        return self

    async def set_value_async(self, number: float | complex) -> Self:
        """Browser-safe asynchronous counterpart of set_value."""
        # Position and style are preserved by
        # set_submobjects_from_number_async(). The state is captured after
        # Typst finishes rendering, so animations can move or fade the
        # object while the browser is awaiting the SVG.
        await self.set_submobjects_from_number_async(number)

        for submob in self.get_family():
            submob.uniforms.update(self.uniforms)
        self.draw_fills_together_if_disjoint()
        return self
    def _handle_scale_side_effects(self, scale_factor: float) -> Self:
        self.font_size *= scale_factor
        return self

    def get_value(self) -> float | complex:
        return self.number

    def increment_value(self, delta_t: float | complex = 1) -> Self:
        self.set_value(self.get_value() + delta_t)
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M4.3 15.8Q5.4 15.8 6.0 14.8Q6.6 13.9 6.6 12.0Q6.6 10.8 6.3 9.9Q6.1 9.1 5.6 8.7Q5.3 8.5 5.0 8.4Q4.6 8.2 4.3 8.2Q3.2 8.2 2.6 9.2Q2.0 10.1 2.0 12.0Q2.0 13.7 2.5 14.6Q3.1 15.8 4.3 15.8ZM5.5 9.8Q5.6 10.1 5.6 10.6Q5.6 11.1 5.6 11.9Q5.6 12.6 5.6 13.2Q5.6 13.8 5.5 14.1Q5.4 14.8 5.1 15.1Q4.8 15.4 4.3 15.4Q4.1 15.4 3.9 15.4Q3.7 15.3 3.6 15.1Q3.3 15.0 3.2 14.6Q3.1 14.2 3.0 13.6Q3.0 13.4 3.0 13.0Q3.0 12.6 3.0 11.9Q3.0 11.2 3.0 10.7Q3.0 10.2 3.1 9.9Q3.1 9.5 3.3 9.2Q3.4 8.9 3.7 8.8Q3.8 8.7 4.0 8.6Q4.2 8.6 4.3 8.6Q4.8 8.6 5.1 8.9Q5.4 9.3 5.5 9.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.8 15.2Q9.8 14.9 9.6 14.8Q9.4 14.6 9.2 14.6Q9.0 14.6 8.8 14.8Q8.6 14.9 8.6 15.2Q8.6 15.4 8.8 15.6Q9.0 15.8 9.2 15.8Q9.4 15.8 9.6 15.6Q9.8 15.4 9.8 15.2Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.6 15.8Q14.7 15.8 15.3 14.8Q15.9 13.9 15.9 12.0Q15.9 10.8 15.6 9.9Q15.4 9.1 14.9 8.7Q14.6 8.5 14.2 8.4Q13.9 8.2 13.6 8.2Q12.4 8.2 11.9 9.2Q11.3 10.1 11.3 12.0Q11.3 13.7 11.8 14.6Q12.4 15.8 13.6 15.8ZM14.8 9.8Q14.9 10.1 14.9 10.6Q14.9 11.1 14.9 11.9Q14.9 12.6 14.9 13.2Q14.9 13.8 14.8 14.1Q14.7 14.8 14.4 15.1Q14.1 15.4 13.6 15.4Q13.4 15.4 13.2 15.4Q13.0 15.3 12.9 15.1Q12.6 15.0 12.5 14.6Q12.4 14.2 12.3 13.6Q12.3 13.4 12.3 13.0Q12.3 12.6 12.3 11.9Q12.3 11.2 12.3 10.7Q12.3 10.2 12.4 9.9Q12.4 9.5 12.6 9.2Q12.7 8.9 13.0 8.8Q13.1 8.7 13.3 8.6Q13.4 8.6 13.6 8.6Q14.1 8.6 14.4 8.9Q14.7 9.3 14.8 9.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.7 15.8Q20.8 15.8 21.4 14.8Q22.0 13.9 22.0 12.0Q22.0 10.8 21.7 9.9Q21.5 9.1 21.0 8.7Q20.7 8.5 20.4 8.4Q20.0 8.2 19.7 8.2Q18.5 8.2 18.0 9.2Q17.4 10.1 17.4 12.0Q17.4 13.7 17.9 14.6Q18.5 15.8 19.7 15.8ZM20.9 9.8Q21.0 10.1 21.0 10.6Q21.0 11.1 21.0 11.9Q21.0 12.6 21.0 13.2Q21.0 13.8 20.9 14.1Q20.8 14.8 20.5 15.1Q20.2 15.4 19.7 15.4Q19.5 15.4 19.3 15.4Q19.1 15.3 19.0 15.1Q18.7 15.0 18.6 14.6Q18.5 14.2 18.4 13.6Q18.4 13.4 18.4 13.0Q18.4 12.6 18.4 11.9Q18.4 11.2 18.4 10.7Q18.4 10.2 18.5 9.9Q18.5 9.5 18.7 9.2Q18.8 8.9 19.1 8.8Q19.2 8.7 19.4 8.6Q19.6 8.6 19.7 8.6Q20.2 8.6 20.5 8.9Q20.8 9.3 20.9 9.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Integer(DecimalNumber):
    def __init__(
        self,
        number: int = 0,
        num_decimal_places: UnsignedInt = 0,
        **kwargs,
    ):
        super().__init__(number, num_decimal_places=num_decimal_places, **kwargs)

    def get_value(self) -> int:
        return int(np.round(super().get_value()))

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M12.0 22.0Q15.1 22.0 16.6 19.5Q18.1 17.0 18.1 12.1Q18.1 8.7 17.4 6.5Q16.7 4.3 15.4 3.2Q14.6 2.6 13.8 2.3Q12.9 2.0 12.0 2.0Q8.9 2.0 7.4 4.5Q5.9 7.0 5.9 12.1Q5.9 16.5 7.2 19.0Q8.7 22.0 12.0 22.0ZM15.2 6.1Q15.4 6.9 15.5 8.3Q15.5 9.6 15.5 11.7Q15.5 13.7 15.4 15.2Q15.4 16.7 15.2 17.6Q14.9 19.4 14.1 20.3Q13.3 21.1 12.0 21.1Q11.5 21.1 11.0 20.9Q10.5 20.7 10.0 20.4Q9.5 19.9 9.1 18.8Q8.7 17.8 8.6 16.2Q8.5 15.7 8.5 14.6Q8.5 13.5 8.5 11.7Q8.5 9.8 8.5 8.5Q8.6 7.2 8.7 6.4Q8.9 5.2 9.3 4.5Q9.7 3.7 10.3 3.4Q10.8 3.1 11.2 3.0Q11.6 2.9 12.0 2.9Q13.3 2.9 14.2 3.9Q15.0 4.7 15.2 6.1Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
