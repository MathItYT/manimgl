from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Text & Math'

import re
import sys

from functools import lru_cache

from manimlib.config import manim_config
from manimlib.mobject.svg.string_mobject import StringMobject
from manimlib.mobject.svg.svg_mobject import SVGMobject, get_svg_content_height
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.utils.color import color_to_hex
from manimlib.utils.color import hex_to_int
from manimlib.utils.typst_file_writing import typst_to_svg
from manimlib.utils.tex import num_tex_symbols, parse_tex_submob_map
from manimlib.logger import log

from typing import TYPE_CHECKING
from manimlib.typing import OneOf

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import CompilableText, FontName, FontSize
    from manimlib.typing import ManimColor, Span, Selector, Self


@lru_cache(maxsize=8)
def get_tex_mob_scale_factor(text_mode: bool = False, font: str = "New Computer Modern") -> float:
    # Render a reference "0" and calibrate so that font_size_for_unit_height
    # gives a height of 1 manim unit.
    font_size_for_unit_height = manim_config.tex.font_size_for_unit_height
    svg_string = typst_to_svg(Tex._make_mitex_source("0", text_mode=text_mode, font=font))
    svg_height = get_svg_content_height(svg_string)
    return 1.0 / (font_size_for_unit_height * svg_height)


class Tex(StringMobject):
    tex_environment: str = "align*"

    def __init__(
        self,
        *tex_strings: Annotated[CompilableText, Example('r"E = mc^2"')],
        font_size: FontSize = 48,
        font: FontName = "New Computer Modern",
        alignment: str = R"\centering",
        template: str = "",
        additional_preamble: str = "",
        tex_to_color_map: Annotated[dict, OneOf("color_map")] = dict(),
        t2c: Annotated[dict, OneOf("color_map")] = dict(),
        isolate: Selector = [],
        use_labelled_svg: bool = True,
        **kwargs
    ):
        # Combine multi-string arg, but mark them to isolate
        if len(tex_strings) > 1:
            if isinstance(isolate, (str, re.Pattern, tuple)):
                isolate = [isolate]
            isolate = [*isolate, *tex_strings]

        tex_string = (" ".join(tex_strings)).strip()

        # Prevent from passing an empty string.
        if not tex_string.strip():
            tex_string = R"\\"

        self.tex_string = tex_string
        self.font = font
        self.alignment = alignment
        self.template = template
        self.additional_preamble = additional_preamble
        self.tex_to_color_map = dict(**t2c, **tex_to_color_map)

        text_mode = not bool(self.tex_environment)

        super().__init__(
            tex_string,
            use_labelled_svg=use_labelled_svg,
            isolate=isolate,
            height=None,
            stroke_width=None,
            **kwargs
        )

        self.set_color_by_tex_to_color_map(self.tex_to_color_map)
        # The browser renders TeX through MiTeX inside typst-wasm. Its SVG is
        # asynchronous, so browser scaling is applied by create() after rendering.
        if sys.platform != "emscripten":
            scale_factor = get_tex_mob_scale_factor(text_mode=text_mode, font=self.font) * font_size
            self.scale(scale_factor)
            self.scale_stroke_widths(scale_factor)

        self.font_size = font_size  # Important for this to go after the scale call

    @classmethod
    def create(cls, *tex_strings: str, **kwargs):
        """Create Tex/TexText, using MiTeX."""
        if sys.platform != "emscripten":
            return cls(*tex_strings, **kwargs)
        return cls._create_browser(*tex_strings, **kwargs)

    @staticmethod
    def _make_mitex_source(
        content: str,
        *,
        text_mode: bool = False,
        font: str = "New Computer Modern",
        is_labelled: bool = False,
    ) -> str:
        fill_col = "#000000" if is_labelled else "#ffffff"
        font_rule = f'#set text(font: "{font}")\n' if font else ""
        doc_head = (
            f'#set page(width: auto, height: auto, margin: 0pt, fill: none)\n'
            f'#set text(fill: rgb("{fill_col}"), size: 10pt, ligatures: false)\n'
            f'{font_rule}'
            f'#show math.equation: set text(ligatures: false)\n'
            f'#set line(stroke: rgb("{fill_col}"))\n'
            f'#let _mc(c, it) = if c != "" {{ text(fill: rgb(c), it) }} else {{ it }}\n'
        ).strip()

        delimiter = "`"
        command = "mitext" if text_mode else "mitex"
        return f"#import \"@preview/mitex:0.2.7\": *\n{doc_head}\n" + f'#{command}({delimiter}\n{content}\n{delimiter})\n'

    @classmethod
    async def _create_browser(cls, *tex_strings: str, **kwargs):
        from manimlib.utils.browser_typst import typst_to_svg_async

        use_labelled_svg = kwargs.get("use_labelled_svg", True)
        font_size = kwargs.get("font_size", 48)
        text_mode = not bool(cls.tex_environment)

        # Build a probe with an empty SVG. This preserves Tex's native parsing,
        # isolation spans, color-label insertion, and options without invoking
        # the native LaTeX executable on the browser.
        probe_kwargs = dict(kwargs)
        for private_key in ("_svg_override", "_labelled_svg_override"):
            probe_kwargs.pop(private_key, None)
        probe_kwargs["use_labelled_svg"] = True
        probe_kwargs["_svg_override"] = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1" '
            'viewBox="0 0 1 1"/>'
        )
        probe = cls(*tex_strings, **probe_kwargs)

        async def render(is_labelled: bool) -> str:
            content = probe.get_content(is_labelled=is_labelled)
            # \centering is a layout command rather than equation content and
            # is not needed in Typst's auto-sized SVG page.
            if probe.alignment:
                content = content.replace(probe.alignment, "")
            if probe.additional_preamble:
                content = probe.additional_preamble + "\n" + content
            svg = await typst_to_svg_async(
                cls._make_mitex_source(
                    content,
                    text_mode=text_mode,
                    font=probe.font,
                    is_labelled=is_labelled,
                )
            )
            return svg

        svg = await render(is_labelled=use_labelled_svg)
        labelled_svg = None if use_labelled_svg else await render(is_labelled=True)

        final_kwargs = dict(kwargs)
        final_kwargs.pop("_svg_override", None)
        final_kwargs.pop("_labelled_svg_override", None)
        final_kwargs["_svg_override"] = svg
        final_kwargs["use_labelled_svg"] = use_labelled_svg
        if labelled_svg is not None:
            final_kwargs["_labelled_svg_override"] = labelled_svg

        obj = cls(*tex_strings, **final_kwargs)

        # Calibrate independently for math and text-mode MiTeX output.
        scale_key = (text_mode, cls.tex_environment)
        scale_cache = getattr(Tex, "_browser_scale_cache", None)
        if scale_cache is None:
            scale_cache = {}
            Tex._browser_scale_cache = scale_cache
        if scale_key not in scale_cache:
            reference_svg = await typst_to_svg_async(
                cls._make_mitex_source("0", text_mode=text_mode, font=probe.font)
            )
            svg_height = get_svg_content_height(reference_svg)
            scale_cache[scale_key] = (
                1.0 / (manim_config.tex.font_size_for_unit_height * svg_height)
            )
        obj.scale(scale_cache[scale_key] * font_size)
        obj.scale_stroke_widths(scale_cache[scale_key] * font_size)
        # Native Tex scales before assigning font_size, so retain that behavior.
        obj.font_size = font_size
        return obj

    def get_svg_string_by_content(self, content: str) -> str:
        text_mode = not bool(self.tex_environment)
        is_labelled = "\\color[RGB]{" in content
        if self.alignment and self.alignment in content:
            content = content.replace(self.alignment, "")
        if self.additional_preamble:
            content = self.additional_preamble + "\n" + content
        mitex_src = self._make_mitex_source(
            content,
            text_mode=text_mode,
            font=getattr(self, "font", "New Computer Modern"),
            is_labelled=is_labelled,
        )
        return typst_to_svg(mitex_src)

    def _handle_scale_side_effects(self, scale_factor: float) -> Self:
        if hasattr(self, "font_size"):
            self.font_size *= scale_factor
        return self

    # Parsing

    @staticmethod
    def get_command_matches(string: str) -> list[re.Match]:
        # Lump together adjacent brace pairs
        pattern = re.compile(r"""
            (?P<command>\\(?:[a-zA-Z]+|.))
            |(?P<open>{+)
            |(?P<close>}+)
        """, flags=re.X | re.S)
        result = []
        open_stack = []
        for match_obj in pattern.finditer(string):
            if match_obj.group("open"):
                open_stack.append((match_obj.span(), len(result)))
            elif match_obj.group("close"):
                close_start, close_end = match_obj.span()
                while True:
                    if not open_stack:
                        raise ValueError("Missing '{' inserted")
                    (open_start, open_end), index = open_stack.pop()
                    n = min(open_end - open_start, close_end - close_start)
                    result.insert(index, pattern.fullmatch(
                        string, pos=open_end - n, endpos=open_end
                    ))
                    result.append(pattern.fullmatch(
                        string, pos=close_start, endpos=close_start + n
                    ))
                    close_start += n
                    if close_start < close_end:
                        continue
                    open_end -= n
                    if open_start < open_end:
                        open_stack.append(((open_start, open_end), index))
                    break
            else:
                result.append(match_obj)
        if open_stack:
            raise ValueError("Missing '}' inserted")
        return result

    @staticmethod
    def get_command_flag(match_obj: re.Match) -> int:
        if match_obj.group("open"):
            return 1
        if match_obj.group("close"):
            return -1
        return 0

    @staticmethod
    def replace_for_content(match_obj: re.Match) -> str:
        return match_obj.group()

    @staticmethod
    def replace_for_matching(match_obj: re.Match) -> str:
        if match_obj.group("command"):
            return match_obj.group()
        return ""

    @staticmethod
    def get_attr_dict_from_command_pair(
        open_command: re.Match, close_command: re.Match
    ) -> dict[str, str] | None:
        if len(open_command.group()) >= 2:
            return {}
        return None

    def get_configured_items(self) -> list[tuple[Span, dict[str, str]]]:
        return [
            (span, {})
            for selector in self.tex_to_color_map
            for span in self.find_spans_by_selector(selector)
        ]

    @staticmethod
    def get_color_command(rgb_hex: str) -> str:
        rgb = hex_to_int(rgb_hex)
        rg, b = divmod(rgb, 256)
        r, g = divmod(rg, 256)
        return f"\\color[RGB]{{{r}, {g}, {b}}}"

    @staticmethod
    def get_command_string(
        attr_dict: dict[str, str], is_end: bool, label_hex: str | None
    ) -> str:
        if label_hex is None:
            return ""
        if is_end:
            return "}}"
        return "{{" + Tex.get_color_command(label_hex)

    def get_content_prefix_and_suffix(
        self, is_labelled: bool
    ) -> tuple[str, str]:
        prefix_lines = []
        suffix_lines = []
        if not is_labelled:
            prefix_lines.append(self.get_color_command(
                color_to_hex(self.base_color)
            ))
        if self.alignment:
            prefix_lines.append(self.alignment)
        if self.tex_environment:
            prefix_lines.append(f"\\begin{{{self.tex_environment}}}")
            suffix_lines.append(f"\\end{{{self.tex_environment}}}")
        return (
            "".join([line + "\n" for line in prefix_lines]),
            "".join(["\n" + line for line in suffix_lines])
        )

    # Method alias

    def get_parts_by_tex(self, selector: Selector) -> VGroup:
        return self.select_parts(selector)

    def get_part_by_tex(self, selector: Selector, index: int = 0) -> VMobject:
        return self.select_part(selector, index)

    def set_color_by_tex(self, selector: Selector, color: ManimColor):
        return self.set_parts_color(selector, color)

    def set_color_by_tex_to_color_map(
        self, color_map: dict[Selector, ManimColor]
    ):
        return self.set_parts_color_by_dict(color_map)

    def get_tex(self) -> str:
        return self.get_string()

    # Specific to Tex
    def _get_char_to_submob_indices(self) -> list[list[int]]:
        if not hasattr(self, "_char_to_submob_map"):
            _, self._token_spans, self._char_to_submob_map = parse_tex_submob_map(self.string)
        return self._char_to_submob_map

    def get_token_submob_map(self) -> list[tuple[Span, list[int], str]]:
        if not hasattr(self, "_token_spans"):
            _, self._token_spans, self._char_to_submob_map = parse_tex_submob_map(self.string)
        return sorted(
            [(span, idxs, "/" if tok == "frac_bar" else tok) for span, idxs, tok in self._token_spans if idxs],
            key=lambda item: item[0][0]
        )

    def get_submob_indices_for_span(self, span: Span) -> list[int]:
        mapping = self._get_char_to_submob_indices()
        indices = []
        for c in range(span[0], min(span[1], len(mapping))):
            for idx in mapping[c]:
                if idx not in indices and idx < len(self.submobjects):
                    indices.append(idx)
        return sorted(indices)

    def select_unisolated_substring(self, pattern: str | re.Pattern) -> VGroup:
        spans = self.find_spans_by_selector(pattern)
        indices_list = [self.get_submob_indices_for_span(span) for span in spans]
        indices_list = [idx for idx in indices_list if idx]
        return self.build_parts_from_indices_lists(indices_list)

    def get_submob_indices_list_by_span(self, arbitrary_span: Span) -> list[int]:
        result = super().get_submob_indices_list_by_span(arbitrary_span)
        if not result:
            return self.get_submob_indices_for_span(arbitrary_span)
        return result

    def substr_to_path_count(self, substr: str) -> int:
        return num_tex_symbols(substr)

    def get_symbol_substrings(self):
        pattern = "|".join((
            # Tex commands
            r"\\[a-zA-Z]+",
            # And most single characters, with these exceptions
            r"[^\^\{\}\s\_\$\\\&]",
        ))
        return re.findall(pattern, self.string)

    def make_number_changeable(
        self,
        value: float | int | str,
        index: int = 0,
        replace_all: bool = False,
        **config,
    ) -> VMobject:
        substr = str(value)
        parts = self.select_parts(substr)
        if len(parts) == 0:
            log.warning(f"{value} not found in Tex.make_number_changeable call")
            return VMobject()
        if index > len(parts) - 1:
            log.warning(f"Requested {index}th occurance of {value}, but only {len(parts)} exist")
            return VMobject()
        if not replace_all:
            parts = [parts[index]]

        from manimlib.mobject.numbers import DecimalNumber

        decimal_mobs = []
        for part in parts:
            if "num_decimal_places" not in config:
                ndp = len(substr.split(".")[1]) if "." in substr else 0
                config["num_decimal_places"] = ndp
            decimal_mob = DecimalNumber(float(value), **config)
            decimal_mob.replace(part)
            decimal_mob.match_style(part)
            if len(part) > 1:
                self.remove(*part[1:])
            self.replace_submobject(self.submobjects.index(part[0]), decimal_mob)
            decimal_mobs.append(decimal_mob)

            # Replace substr with something that looks like a tex command. This
            # is to ensure Tex.substr_to_path_count counts it correctly.
            self.string = self.string.replace(substr, R"\decimalmob", 1)

        if replace_all:
            return VGroup(*decimal_mobs)
        return decimal_mobs[index]

    async def make_number_changeable_async(
        self,
        value: float | int | str,
        index: int = 0,
        replace_all: bool = False,
        **config,
    ) -> VMobject:
        substr = str(value)
        parts = self.select_parts(substr)
        if len(parts) == 0:
            log.warning(f"{value} not found in Tex.make_number_changeable call")
            return VMobject()
        if index > len(parts) - 1:
            log.warning(f"Requested {index}th occurance of {value}, but only {len(parts)} exist")
            return VMobject()
        if not replace_all:
            parts = [parts[index]]

        from manimlib.mobject.numbers import DecimalNumber

        decimal_mobs = []
        for part in parts:
            if "num_decimal_places" not in config:
                ndp = len(substr.split(".")[1]) if "." in substr else 0
                config["num_decimal_places"] = ndp
            decimal_mob = await DecimalNumber.create(float(value), **config)
            decimal_mob.replace(part)
            decimal_mob.match_style(part)
            if len(part) > 1:
                self.remove(*part[1:])
            self.replace_submobject(self.submobjects.index(part[0]), decimal_mob)
            decimal_mobs.append(decimal_mob)

            self.string = self.string.replace(substr, R"\decimalmob", 1)

        if replace_all:
            return VGroup(*decimal_mobs)
        return decimal_mobs[index]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.9 10.7Q2.9 10.7 2.9 10.7Q2.9 10.8 3.0 10.8Q3.2 10.8 3.3 10.8Q3.3 10.8 3.3 10.8Q3.3 10.8 3.3 10.9Q3.3 10.9 3.3 11.0Q3.0 12.3 2.6 13.7Q2.6 13.8 2.6 13.9Q2.5 13.9 2.5 13.9Q2.4 13.9 2.4 14.0Q2.3 14.0 2.2 14.0Q2.1 14.0 2.0 14.0Q2.0 14.0 2.0 14.1Q2.0 14.1 2.0 14.1Q2.1 14.2 2.2 14.2Q3.5 14.2 4.9 14.2Q5.0 14.2 5.0 14.1Q5.0 14.1 5.1 14.1Q5.2 13.8 5.3 13.6Q5.4 13.3 5.5 13.2Q5.5 13.0 5.6 12.8Q5.6 12.8 5.6 12.8Q5.5 12.8 5.5 12.8Q5.5 12.8 5.4 12.8Q5.4 12.8 5.4 12.8Q5.3 13.1 5.2 13.3Q5.1 13.4 5.0 13.6Q4.9 13.8 4.6 13.9Q4.4 14.0 4.0 14.0Q3.6 14.0 3.2 14.0Q3.2 14.0 3.2 14.0Q3.1 14.0 3.1 14.0Q3.1 14.0 3.1 13.9Q3.1 13.9 3.1 13.9Q3.1 13.9 3.1 13.9Q3.1 13.8 3.1 13.8Q3.3 13.1 3.4 12.4Q3.7 12.4 3.9 12.4Q4.1 12.4 4.2 12.4Q4.3 12.4 4.4 12.5Q4.4 12.5 4.4 12.5Q4.4 12.6 4.4 12.6Q4.4 12.7 4.4 12.7Q4.4 12.8 4.3 12.9Q4.3 12.9 4.3 12.9Q4.3 12.9 4.3 12.9Q4.3 13.0 4.3 13.0Q4.4 13.0 4.4 13.0Q4.4 13.0 4.5 13.0Q4.5 12.9 4.5 12.9Q4.7 12.3 4.8 11.7Q4.8 11.6 4.8 11.6Q4.8 11.6 4.7 11.6Q4.7 11.6 4.7 11.6Q4.6 11.6 4.6 11.7Q4.6 11.8 4.5 11.9Q4.5 12.0 4.4 12.1Q4.4 12.1 4.2 12.2Q4.1 12.2 4.0 12.2Q3.7 12.2 3.5 12.2Q3.7 11.6 3.8 11.0Q3.8 11.0 3.8 11.0Q3.8 10.8 4.1 10.8Q4.4 10.8 4.8 10.8Q5.0 10.8 5.1 10.8Q5.3 10.8 5.4 10.8Q5.5 10.9 5.5 11.0Q5.6 11.1 5.6 11.3Q5.6 11.4 5.6 11.5Q5.6 11.5 5.6 11.6Q5.6 11.6 5.6 11.6Q5.6 11.6 5.6 11.6Q5.6 11.7 5.6 11.7Q5.6 11.7 5.6 11.8Q5.6 11.8 5.6 11.8Q5.7 11.8 5.7 11.7Q5.7 11.7 5.7 11.6Q5.8 11.2 5.8 10.7Q5.8 10.6 5.8 10.6Q5.8 10.6 5.7 10.6Q4.4 10.6 3.0 10.6Q2.9 10.6 2.9 10.6Q2.9 10.6 2.9 10.7Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.2 12.2Q9.5 12.2 7.9 12.2Q7.8 12.2 7.8 12.3Q7.8 12.3 7.8 12.3Q7.8 12.4 7.8 12.4Q7.8 12.5 7.9 12.5Q9.5 12.5 11.2 12.5Q11.2 12.5 11.3 12.4Q11.3 12.4 11.3 12.3Q11.3 12.3 11.2 12.3Q11.2 12.2 11.2 12.2ZM11.2 13.2Q9.5 13.2 7.9 13.2Q7.8 13.2 7.8 13.2Q7.8 13.3 7.8 13.3Q7.8 13.4 7.8 13.4Q7.8 13.5 7.9 13.5Q9.5 13.5 11.2 13.5Q11.2 13.5 11.3 13.4Q11.3 13.4 11.3 13.3Q11.3 13.3 11.2 13.2Q11.2 13.2 11.2 13.2Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.5 11.8Q16.3 11.8 16.1 11.9Q15.9 12.1 15.7 12.3Q15.7 12.1 15.5 11.9Q15.3 11.8 15.1 11.8Q14.8 11.8 14.6 11.9Q14.4 12.0 14.3 12.2Q14.2 12.1 14.1 11.9Q14.0 11.8 13.8 11.8Q13.6 11.8 13.5 12.0Q13.4 12.1 13.3 12.3Q13.2 12.5 13.2 12.5Q13.2 12.6 13.2 12.6Q13.2 12.7 13.2 12.7Q13.2 12.7 13.3 12.7Q13.3 12.7 13.3 12.7Q13.3 12.7 13.3 12.7Q13.4 12.7 13.4 12.6Q13.4 12.6 13.4 12.6Q13.5 12.3 13.6 12.1Q13.7 12.0 13.8 12.0Q13.8 12.0 13.9 12.0Q13.9 12.1 13.9 12.2Q13.9 12.3 13.9 12.4Q13.9 12.5 13.8 12.6Q13.7 13.2 13.5 13.8Q13.5 13.9 13.5 14.0Q13.5 14.0 13.5 14.1Q13.5 14.1 13.5 14.2Q13.6 14.2 13.6 14.2Q13.7 14.2 13.8 14.2Q13.8 14.1 13.9 14.1Q13.9 14.0 13.9 14.0Q13.9 13.8 14.0 13.7Q14.0 13.4 14.1 13.2Q14.1 12.9 14.2 12.6Q14.3 12.5 14.3 12.4Q14.4 12.3 14.5 12.2Q14.6 12.1 14.7 12.0Q14.9 12.0 15.1 12.0Q15.2 12.0 15.3 12.1Q15.3 12.1 15.3 12.3Q15.3 12.4 15.3 12.5Q15.3 12.6 15.2 12.7Q15.2 13.1 15.1 13.4Q15.1 13.4 15.0 13.7Q15.0 13.9 14.9 14.0Q14.9 14.0 14.9 14.0Q14.9 14.1 14.9 14.1Q14.9 14.1 15.0 14.2Q15.0 14.2 15.1 14.2Q15.1 14.2 15.2 14.2Q15.2 14.2 15.2 14.2Q15.3 14.1 15.4 13.9Q15.4 13.9 15.4 13.9Q15.5 13.3 15.7 12.7Q15.7 12.6 15.7 12.5Q15.8 12.4 15.9 12.3Q16.0 12.1 16.2 12.1Q16.3 12.0 16.5 12.0Q16.6 12.0 16.7 12.1Q16.8 12.1 16.8 12.3Q16.8 12.5 16.7 12.8Q16.6 13.1 16.5 13.5Q16.4 13.6 16.4 13.6Q16.4 13.7 16.4 13.8Q16.4 14.0 16.5 14.1Q16.6 14.2 16.8 14.2Q17.0 14.2 17.1 14.1Q17.3 14.0 17.4 13.8Q17.5 13.7 17.5 13.6Q17.5 13.5 17.5 13.4Q17.5 13.4 17.5 13.3Q17.5 13.3 17.5 13.3Q17.4 13.3 17.4 13.4Q17.4 13.4 17.4 13.4Q17.3 13.8 17.1 13.9Q17.0 14.1 16.8 14.1Q16.8 14.1 16.8 14.0Q16.7 14.0 16.7 13.9Q16.7 13.9 16.8 13.8Q16.8 13.7 16.8 13.6Q17.0 13.1 17.1 12.8Q17.2 12.6 17.2 12.4Q17.2 12.1 17.0 12.0Q16.8 11.8 16.5 11.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.4 12.4Q19.4 12.5 19.5 12.6Q19.5 12.6 19.6 12.6Q19.8 12.6 19.9 12.5Q20.0 12.4 20.0 12.3Q20.0 12.1 19.8 11.9Q19.6 11.8 19.3 11.8Q19.1 11.8 18.8 11.9Q18.6 12.1 18.3 12.3Q18.1 12.5 18.0 12.8Q17.9 13.0 17.9 13.3Q17.9 13.7 18.2 14.0Q18.4 14.2 18.8 14.2Q19.0 14.2 19.2 14.2Q19.4 14.1 19.5 14.0Q19.7 13.9 19.8 13.9Q19.9 13.8 19.9 13.7Q19.9 13.7 20.0 13.6Q20.0 13.6 20.0 13.6Q20.0 13.5 20.0 13.5Q19.9 13.5 19.9 13.5Q19.9 13.5 19.9 13.5Q19.8 13.5 19.8 13.6Q19.7 13.7 19.5 13.8Q19.4 14.0 19.2 14.0Q19.0 14.0 19.0 14.1Q18.9 14.1 18.8 14.1Q18.6 14.1 18.5 13.9Q18.3 13.8 18.3 13.5Q18.3 13.3 18.4 13.0Q18.5 12.7 18.6 12.5Q18.7 12.3 18.9 12.1Q19.1 12.0 19.3 12.0Q19.5 12.0 19.6 12.0Q19.7 12.1 19.7 12.1Q19.6 12.2 19.5 12.2Q19.4 12.3 19.4 12.4Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.6 10.7Q20.7 10.7 20.7 10.6Q20.8 10.6 20.8 10.5Q20.8 10.4 20.7 10.3Q20.7 10.3 20.6 10.3Q20.6 10.1 20.8 10.0Q20.9 9.9 21.1 9.9Q21.3 9.9 21.5 10.1Q21.6 10.3 21.6 10.5Q21.6 10.6 21.6 10.8Q21.5 10.9 21.4 11.0Q21.4 11.1 21.3 11.1Q21.3 11.2 21.3 11.2Q20.8 11.6 20.4 12.1Q20.4 12.1 20.4 12.2Q20.4 12.2 20.4 12.2Q21.1 12.2 21.9 12.2Q21.9 11.9 22.0 11.5Q21.9 11.5 21.8 11.5Q21.8 11.7 21.8 11.8Q21.8 11.9 21.8 11.9Q21.7 11.9 21.7 11.9Q21.6 11.9 21.4 11.9Q21.1 11.9 20.8 11.9Q21.0 11.7 21.1 11.6Q21.3 11.4 21.5 11.3Q21.6 11.2 21.7 11.1Q21.8 11.0 21.8 11.0Q21.9 10.9 22.0 10.7Q22.0 10.6 22.0 10.5Q22.0 10.3 21.9 10.2Q21.9 10.1 21.7 10.0Q21.6 9.9 21.5 9.8Q21.3 9.8 21.1 9.8Q21.0 9.8 20.8 9.8Q20.7 9.9 20.6 10.0Q20.5 10.1 20.4 10.2Q20.4 10.3 20.4 10.5Q20.4 10.5 20.4 10.6Q20.5 10.7 20.6 10.7Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class TexText(Tex):
    tex_environment: str = ""

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3.8 12.7Q3.8 12.7 3.9 12.7Q3.9 12.1 3.9 11.5Q3.8 11.5 3.8 11.5Q3.8 11.8 3.6 11.9Q3.5 12.0 3.1 12.0Q3.0 12.0 2.9 12.0Q2.9 11.4 2.9 10.9Q2.9 10.8 2.9 10.7Q3.0 10.7 3.1 10.7Q3.4 10.7 3.7 10.7Q4.2 10.7 4.4 10.9Q4.5 11.1 4.6 11.6Q4.6 11.6 4.7 11.6Q4.6 11.1 4.6 10.6Q3.3 10.6 2.0 10.6Q2.0 10.6 2.0 10.7Q2.3 10.7 2.4 10.7Q2.5 10.8 2.5 10.9Q2.5 12.1 2.5 13.3Q2.5 13.5 2.4 13.5Q2.3 13.5 2.0 13.5Q2.0 13.6 2.0 13.7Q3.3 13.7 4.6 13.7Q4.7 13.1 4.8 12.5Q4.8 12.5 4.7 12.5Q4.6 13.1 4.4 13.3Q4.2 13.5 3.7 13.5Q3.4 13.5 3.1 13.5Q3.0 13.5 2.9 13.5Q2.9 13.5 2.9 13.4Q2.9 12.7 2.9 12.1Q3.0 12.1 3.1 12.1Q3.5 12.1 3.6 12.2Q3.8 12.3 3.8 12.7Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.7 12.1Q6.7 12.1 6.8 12.1Q6.8 12.2 6.8 12.2Q7.5 12.2 8.3 12.2Q9.3 12.2 9.5 12.2Q9.7 12.2 9.7 12.2Q9.7 12.2 9.8 12.1Q9.8 12.1 9.8 12.1Q9.8 12.1 9.8 12.1Q9.8 12.0 9.8 12.0Q9.7 12.0 9.7 12.0Q8.3 12.0 6.8 12.0Q6.8 12.0 6.8 12.0Q6.7 12.1 6.7 12.1ZM6.7 13.0Q6.7 13.0 6.8 13.0Q6.8 13.1 6.8 13.1Q8.3 13.1 9.7 13.1Q9.7 13.1 9.8 13.0Q9.8 13.0 9.8 13.0Q9.8 13.0 9.8 12.9Q9.8 12.9 9.8 12.9Q9.7 12.9 9.7 12.9Q9.7 12.9 9.5 12.9Q9.3 12.9 8.3 12.9Q7.5 12.9 6.8 12.9Q6.8 12.9 6.8 12.9Q6.7 12.9 6.7 13.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.3 12.3Q13.3 12.8 13.3 13.3Q13.3 13.5 13.3 13.5Q13.2 13.5 13.1 13.5Q13.0 13.5 13.0 13.5Q13.0 13.6 13.0 13.7Q13.0 13.7 13.2 13.7Q13.4 13.7 13.5 13.7Q13.6 13.7 13.8 13.7Q14.0 13.7 14.0 13.7Q14.0 13.6 14.0 13.5Q14.0 13.5 13.9 13.5Q13.8 13.5 13.7 13.5Q13.7 13.5 13.7 13.3Q13.7 12.9 13.7 12.5Q13.7 12.2 13.8 12.0Q14.0 11.8 14.3 11.8Q14.4 11.8 14.5 11.9Q14.6 12.0 14.6 12.2Q14.6 12.8 14.6 13.3Q14.6 13.5 14.6 13.5Q14.5 13.5 14.3 13.5Q14.3 13.5 14.3 13.5Q14.3 13.6 14.3 13.7Q14.3 13.7 14.5 13.7Q14.7 13.7 14.7 13.7Q14.8 13.7 15.1 13.7Q15.2 13.7 15.3 13.7Q15.3 13.6 15.3 13.5Q15.1 13.5 15.0 13.5Q14.9 13.5 14.9 13.4Q14.9 12.8 14.9 12.3Q14.9 11.9 14.8 11.8Q14.6 11.7 14.3 11.7Q14.1 11.7 13.9 11.8Q13.7 11.9 13.6 12.1Q13.6 11.9 13.5 11.8Q13.3 11.7 13.0 11.7Q12.8 11.7 12.6 11.8Q12.5 11.9 12.4 12.1Q12.4 11.9 12.4 11.7Q12.0 11.7 11.7 11.7Q11.7 11.8 11.7 11.8Q12.0 11.8 12.0 11.9Q12.1 11.9 12.1 12.1Q12.1 12.7 12.1 13.4Q12.1 13.5 12.0 13.5Q12.0 13.5 11.8 13.5Q11.7 13.5 11.7 13.5Q11.7 13.6 11.7 13.7Q11.8 13.7 12.0 13.7Q12.1 13.7 12.2 13.7Q12.3 13.7 12.5 13.7Q12.7 13.7 12.7 13.7Q12.7 13.6 12.7 13.5Q12.5 13.5 12.4 13.5Q12.4 13.5 12.4 13.3Q12.4 12.9 12.4 12.5Q12.4 12.2 12.6 12.0Q12.8 11.8 13.0 11.8Q13.2 11.8 13.3 11.9Q13.3 12.0 13.3 12.3Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.5 13.7Q16.9 13.7 17.1 13.5Q17.3 13.3 17.3 13.1Q17.3 13.1 17.3 13.1Q17.2 13.1 17.2 13.1Q17.2 13.1 17.2 13.1Q17.2 13.1 17.2 13.1Q17.1 13.4 16.9 13.5Q16.8 13.6 16.6 13.6Q16.3 13.6 16.1 13.4Q15.9 13.2 15.9 12.7Q15.9 12.4 16.0 12.2Q16.0 12.0 16.2 11.9Q16.2 11.8 16.3 11.8Q16.4 11.7 16.5 11.7Q16.7 11.7 16.8 11.8Q16.9 11.8 17.0 11.9Q16.9 11.9 16.8 12.0Q16.8 12.0 16.8 12.1Q16.8 12.2 16.9 12.3Q16.9 12.3 17.0 12.3Q17.1 12.3 17.2 12.3Q17.2 12.2 17.2 12.1Q17.2 11.9 17.0 11.8Q16.8 11.6 16.5 11.6Q16.1 11.6 15.8 12.0Q15.5 12.3 15.5 12.7Q15.5 13.1 15.8 13.4Q16.1 13.7 16.5 13.7Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.0 11.0Q19.3 10.6 18.7 10.3Q18.0 10.6 17.4 11.0Q17.4 11.1 17.4 11.1Q18.1 10.8 18.7 10.5Q19.3 10.8 19.9 11.1Q19.9 11.1 20.0 11.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.9 13.7Q21.9 13.3 22.0 12.9Q22.0 12.9 22.0 12.9Q21.9 12.9 21.9 12.9Q21.9 13.0 21.9 13.1Q21.8 13.3 21.8 13.3Q21.8 13.3 21.7 13.3Q21.6 13.3 21.3 13.3Q20.9 13.3 20.5 13.3Q20.7 13.2 20.8 13.1Q21.0 12.9 21.3 12.6Q22.0 12.0 22.0 11.5Q22.0 11.1 21.7 10.9Q21.4 10.6 21.0 10.6Q20.7 10.6 20.4 10.9Q20.2 11.1 20.2 11.5Q20.2 11.6 20.3 11.7Q20.3 11.7 20.4 11.7Q20.5 11.7 20.6 11.7Q20.7 11.6 20.7 11.5Q20.7 11.4 20.6 11.3Q20.5 11.2 20.4 11.2Q20.4 11.2 20.4 11.2Q20.4 11.2 20.4 11.2Q20.5 11.0 20.7 10.8Q20.8 10.8 21.0 10.8Q21.3 10.8 21.5 11.1Q21.6 11.3 21.6 11.5Q21.6 11.8 21.4 12.1Q21.3 12.3 21.0 12.6Q20.6 13.1 20.2 13.5Q20.2 13.5 20.2 13.6Q20.2 13.6 20.2 13.7Q21.0 13.7 21.9 13.7Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
