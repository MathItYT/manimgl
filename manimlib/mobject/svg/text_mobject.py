from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Text & Math'

from contextlib import contextmanager
import os
from pathlib import Path
import re
import tempfile
from functools import lru_cache

import sys
if sys.platform != "emscripten":
    import manimpango
import pygments
import pygments.formatters
import pygments.lexers

from manimlib.config import manim_config
from manimlib.constants import DEFAULT_PIXEL_WIDTH, FRAME_WIDTH
from manimlib.constants import NORMAL
from manimlib.logger import log
from manimlib.mobject.svg.string_mobject import StringMobject
from manimlib.mobject.svg.svg_mobject import get_svg_content_height
from manimlib.utils.cache import cache_on_disk
from manimlib.utils.color import color_to_hex
from manimlib.utils.color import int_to_hex
from manimlib.utils.simple_functions import hash_string
from manimlib.typing import UnsignedFloat

from typing import TYPE_CHECKING
from manimlib.typing import OneOf

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import CompilableText, FontName, FontSize
    from typing import Iterable

    from manimlib.mobject.types.vectorized_mobject import VGroup
    from manimlib.typing import ManimColor, Span, Selector


DEFAULT_LINE_SPACING_SCALE = 0.6
# Ensure the canvas is large enough to hold all glyphs.
DEFAULT_CANVAS_WIDTH = 16384
DEFAULT_CANVAS_HEIGHT = 16384


# Temporary handler
class _Alignment:
    VAL_DICT = {
        "LEFT": 0,
        "CENTER": 1,
        "RIGHT": 2
    }

    def __init__(self, s: str):
        self.value = _Alignment.VAL_DICT[s.upper()]


@lru_cache(maxsize=128)
@cache_on_disk
def markup_to_svg(
    markup_str: str,
    justify: bool = False,
    indent: float = 0,
    alignment: str = "CENTER",
    line_width: UnsignedFloat | None = None,
) -> str:
    if sys.platform == "emscripten":
        raise RuntimeError("markup_to_svg() is asynchronous in Pyodide; use await Text.create(...)")

    validate_error = manimpango.MarkupUtils.validate(markup_str)
    if validate_error:
        raise ValueError(
            f"Invalid markup string \"{markup_str}\"\n" + \
            f"{validate_error}"
        )

    # `manimpango` is under construction,
    # so the following code is intended to suit its interface
    alignment = _Alignment(alignment)
    if line_width is None:
        pango_width = -1
    else:
        pango_width = line_width / FRAME_WIDTH * DEFAULT_PIXEL_WIDTH

    # Write the result to a temporary svg file, and return it's contents.
    temp_file = Path(tempfile.gettempdir(), hash_string(markup_str)).with_suffix(".svg")
    manimpango.MarkupUtils.text2svg(
        text=markup_str,
        font="",                     # Already handled
        slant="NORMAL",              # Already handled
        weight="NORMAL",             # Already handled
        size=1,                      # Already handled
        _=0,                         # Empty parameter
        disable_liga=False,
        file_name=str(temp_file),
        START_X=0,
        START_Y=0,
        width=DEFAULT_CANVAS_WIDTH,
        height=DEFAULT_CANVAS_HEIGHT,
        justify=justify,
        indent=indent,
        line_spacing=None,           # Already handled
        alignment=alignment,
        pango_width=pango_width
    )
    result = temp_file.read_text()
    os.remove(temp_file)
    return result


@lru_cache(maxsize=128)
@cache_on_disk
def markup_to_svg_pyodide(markup_str: str, justify: bool = False, indent: float = 0, alignment: str = "CENTER", line_width: UnsignedFloat | None = None) -> str:
    if sys.platform != "emscripten":
        raise RuntimeError("markup_to_svg_pyodide() is only available in Pyodide; use markup_to_svg(...) instead.")
    from js import window
    result = window.manimPangoTextToSvg(
        markup_str,
        justify,
        indent,
        _Alignment(alignment).value,
        -1 if line_width is None else line_width / FRAME_WIDTH * DEFAULT_PIXEL_WIDTH,
    )
    return str(result)


async def markup_to_svg_pyodide_async(
    markup_str: str,
    justify: bool = False,
    indent: float = 0,
    alignment: str = "CENTER",
    line_width: UnsignedFloat | None = None,
) -> str:
    """Render text through the browser Pango worker without blocking the UI."""
    if sys.platform != "emscripten":
        raise RuntimeError(
            "markup_to_svg_pyodide_async() is only available in Pyodide."
        )
    from js import window

    # Use the worker-backed Promise API. Calling the synchronous
    # manimPangoTextToSvg here blocks Pyodide's main thread, even inside async def.
    result = await window.manimPangoTextToSvgAsync(
        markup_str,
        justify,
        indent,
        _Alignment(alignment).value,
        -1 if line_width is None else line_width / FRAME_WIDTH * DEFAULT_PIXEL_WIDTH,
    )
    return str(result)


_BROWSER_EMPTY_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1" '
    'viewBox="0 0 1 1"/>'
)
_browser_text_scale_factor: float | None = None


@lru_cache(maxsize=1)
def get_text_mob_scale_factor() -> float:
    if sys.platform == "emscripten" and _browser_text_scale_factor is not None:
        return _browser_text_scale_factor
    ref_size = 48
    font_size_for_unit_height = manim_config.text.font_size_for_unit_height
    pango_size = str(round(ref_size * 1024))
    if sys.platform == "emscripten":
        svg_string = markup_to_svg_pyodide(f'<span font_size="{pango_size}">0</span>')
    else:
        svg_string = markup_to_svg(f'<span font_size="{pango_size}">0</span>')
    svg_height = get_svg_content_height(svg_string)
    return ref_size / (font_size_for_unit_height * svg_height)



class MarkupText(StringMobject):
    # See https://docs.gtk.org/Pango/pango_markup.html
    MARKUP_TAGS = {
        "b": {"font_weight": "bold"},
        "big": {"font_size": "larger"},
        "i": {"font_style": "italic"},
        "s": {"strikethrough": "true"},
        "sub": {"baseline_shift": "subscript", "font_scale": "subscript"},
        "sup": {"baseline_shift": "superscript", "font_scale": "superscript"},
        "small": {"font_size": "smaller"},
        "tt": {"font_family": "monospace"},
        "u": {"underline": "single"},
    }
    MARKUP_ENTITY_DICT = {
        "<": "&lt;",
        ">": "&gt;",
        "&": "&amp;",
        "\"": "&quot;",
        "'": "&apos;"
    }

    def __init__(
        self,
        text: Annotated[CompilableText, Example('"<b>Bold</b> and <i>italic</i>"')],
        font_size: FontSize = 48,
        height: UnsignedFloat | None = None,
        justify: bool = False,
        indent: float = 0,
        alignment: str = "",
        line_width: UnsignedFloat | None = None,
        font: FontName = "",
        slant: str = NORMAL,
        weight: str = NORMAL,
        gradient: Iterable[ManimColor] | None = None,
        line_spacing_height: Annotated[UnsignedFloat | None, OneOf("lsh")] = None,
        text2color: Annotated[dict, OneOf("t2c")] = {},
        text2font: Annotated[dict, OneOf("t2f")] = {},
        text2gradient: Annotated[dict, OneOf("t2g")] = {},
        text2slant: Annotated[dict, OneOf("t2s")] = {},
        text2weight: Annotated[dict, OneOf("t2w")] = {},
        # For convenience, one can use shortened names
        lsh: Annotated[UnsignedFloat | None, OneOf("lsh")] = None,  # Overrides line_spacing_height
        t2c: Annotated[dict, OneOf("t2c")] = {},  # Overrides text2color if nonempty
        t2f: Annotated[dict, OneOf("t2f")] = {},  # Overrides text2font if nonempty
        t2g: Annotated[dict, OneOf("t2g")] = {},  # Overrides text2gradient if nonempty
        t2s: Annotated[dict, OneOf("t2s")] = {},  # Overrides text2slant if nonempty
        t2w: Annotated[dict, OneOf("t2w")] = {},  # Overrides text2weight if nonempty
        global_config: dict = {},
        local_configs: dict = {},
        disable_ligatures: bool = True,
        isolate: Selector = re.compile(r"\w+", re.U),
        **kwargs
    ):
        text_scale_factor = kwargs.pop("_text_scale_factor", None)
        text_config = manim_config.text
        self.text = text
        self.font_size = font_size
        self.justify = justify
        self.indent = indent
        self.alignment = alignment or text_config.alignment
        self.line_width = line_width
        self.font = font or text_config.font
        self.slant = slant
        self.weight = weight

        self.lsh = line_spacing_height or lsh
        self.t2c = text2color or t2c
        self.t2f = text2font or t2f
        self.t2g = text2gradient or t2g
        self.t2s = text2slant or t2s
        self.t2w = text2weight or t2w

        self.global_config = global_config
        self.local_configs = local_configs
        self.disable_ligatures = disable_ligatures
        self.isolate = isolate

        super().__init__(text, height=height, **kwargs)

        if self.t2g:
            log.warning("""
                Manim currently cannot parse gradient from svg.
                Please set gradient via `set_color_by_gradient`.
            """)
        if gradient:
            self.set_color_by_gradient(*gradient)
        if self.t2c:
            self.set_color_by_text_to_color_map(self.t2c)
        if height is None:
            scale_factor = (
                get_text_mob_scale_factor()
                if text_scale_factor is None else text_scale_factor
            )
            self.scale(scale_factor * self.font_size / 48)

    def get_svg_string_by_content(self, content: str) -> str:
        self.content = content
        if sys.platform == "emscripten":
            return markup_to_svg_pyodide(
                content,
                justify=self.justify,
                indent=self.indent,
                alignment=self.alignment,
                line_width=self.line_width
            )
        else:
            return markup_to_svg(
                content,
                justify=self.justify,
                indent=self.indent,
                alignment=self.alignment,
                line_width=self.line_width
            )

    @classmethod
    def create(cls, text: str, **kwargs):
        # Native callers retain the original synchronous constructor.
        # In Pyodide, all Pango work is awaited from a dedicated Web Worker.
        if sys.platform != "emscripten":
            return cls(text, **kwargs)
        return cls._create_browser(text, **kwargs)

    @classmethod
    async def _create_browser(cls, text: str, **kwargs):
        global _browser_text_scale_factor

        requested_height = kwargs.get("height")
        needs_scale = requested_height is None
        use_labelled_svg = kwargs.get("use_labelled_svg", issubclass(cls, Text))

        # A scratch instance prepares exactly the same Pango markup as the
        # final object, while a tiny SVG override prevents any synchronous
        # Pango call during its construction.
        scratch_kwargs = dict(kwargs)
        for private_key in (
            "_svg_override",
            "_labelled_svg_override",
            "_text_scale_factor",
        ):
            scratch_kwargs.pop(private_key, None)
        scratch_kwargs.pop("height", None)
        scratch_kwargs["height"] = 1
        scratch_kwargs["use_labelled_svg"] = True
        scratch_kwargs["_svg_override"] = _BROWSER_EMPTY_SVG
        scratch = cls(text, **scratch_kwargs)

        async def render(content: str) -> str:
            return await markup_to_svg_pyodide_async(
                content,
                justify=scratch.justify,
                indent=scratch.indent,
                alignment=scratch.alignment,
                line_width=scratch.line_width,
            )

        final_kwargs = dict(kwargs)
        final_kwargs.pop("_svg_override", None)
        final_kwargs.pop("_labelled_svg_override", None)
        final_kwargs.pop("_text_scale_factor", None)
        final_kwargs["use_labelled_svg"] = use_labelled_svg

        if use_labelled_svg:
            final_kwargs["_svg_override"] = await render(
                scratch.get_content(is_labelled=True)
            )
        else:
            final_kwargs["_svg_override"] = await render(
                scratch.get_content(is_labelled=False)
            )
            final_kwargs["_labelled_svg_override"] = await render(
                scratch.get_content(is_labelled=True)
            )

        if needs_scale:
            if _browser_text_scale_factor is None:
                ref_size = 48
                pango_size = str(round(ref_size * 1024))
                reference_svg = await markup_to_svg_pyodide_async(
                    f'<span font_size="{pango_size}">0</span>'
                )
                svg_height = get_svg_content_height(reference_svg)
                if svg_height <= 0:
                    raise ValueError(
                        "Pango returned an invalid reference glyph height"
                    )
                _browser_text_scale_factor = (
                    ref_size
                    / (manim_config.text.font_size_for_unit_height * svg_height)
                )
            final_kwargs["_text_scale_factor"] = _browser_text_scale_factor

        return cls(text, **final_kwargs)

    # Toolkits

    @staticmethod
    def escape_markup_char(substr: str) -> str:
        return MarkupText.MARKUP_ENTITY_DICT.get(substr, substr)

    @staticmethod
    def unescape_markup_char(substr: str) -> str:
        return {
            v: k
            for k, v in MarkupText.MARKUP_ENTITY_DICT.items()
        }.get(substr, substr)

    # Parsing

    @staticmethod
    def get_command_matches(string: str) -> list[re.Match]:
        pattern = re.compile(r"""
            (?P<tag>
                <
                (?P<close_slash>/)?
                (?P<tag_name>\w+)\s*
                (?P<attr_list>(?:\w+\s*\=\s*(?P<quot>["']).*?(?P=quot)\s*)*)
                (?P<elision_slash>/)?
                >
            )
            |(?P<passthrough>
                <\?.*?\?>|<!--.*?-->|<!\[CDATA\[.*?\]\]>|<!DOCTYPE.*?>
            )
            |(?P<entity>&(?P<unicode>\#(?P<hex>x)?)?(?P<content>.*?);)
            |(?P<char>[>"'])
        """, flags=re.X | re.S)
        return list(pattern.finditer(string))

    @staticmethod
    def get_command_flag(match_obj: re.Match) -> int:
        if match_obj.group("tag"):
            if match_obj.group("close_slash"):
                return -1
            if not match_obj.group("elision_slash"):
                return 1
        return 0

    @staticmethod
    def replace_for_content(match_obj: re.Match) -> str:
        if match_obj.group("tag"):
            return ""
        if match_obj.group("char"):
            return MarkupText.escape_markup_char(match_obj.group("char"))
        return match_obj.group()

    @staticmethod
    def replace_for_matching(match_obj: re.Match) -> str:
        if match_obj.group("tag") or match_obj.group("passthrough"):
            return ""
        if match_obj.group("entity"):
            if match_obj.group("unicode"):
                base = 10
                if match_obj.group("hex"):
                    base = 16
                return chr(int(match_obj.group("content"), base))
            return MarkupText.unescape_markup_char(match_obj.group("entity"))
        return match_obj.group()

    @staticmethod
    def get_attr_dict_from_command_pair(
        open_command: re.Match, close_command: re.Match
    ) -> dict[str, str] | None:
        pattern = r"""
            (?P<attr_name>\w+)
            \s*\=\s*
            (?P<quot>["'])(?P<attr_val>.*?)(?P=quot)
        """
        tag_name = open_command.group("tag_name")
        if tag_name == "span":
            return {
                match_obj.group("attr_name"): match_obj.group("attr_val")
                for match_obj in re.finditer(
                    pattern, open_command.group("attr_list"), re.S | re.X
                )
            }
        return MarkupText.MARKUP_TAGS.get(tag_name, {})

    def get_configured_items(self) -> list[tuple[Span, dict[str, str]]]:
        return [
            *(
                (span, {key: val})
                for t2x_dict, key in (
                    (self.t2c, "foreground"),
                    (self.t2f, "font_family"),
                    (self.t2s, "font_style"),
                    (self.t2w, "font_weight")
                )
                for selector, val in t2x_dict.items()
                for span in self.find_spans_by_selector(selector)
            ),
            *(
                (span, local_config)
                for selector, local_config in self.local_configs.items()
                for span in self.find_spans_by_selector(selector)
            )
        ]

    @staticmethod
    def get_command_string(
        attr_dict: dict[str, str], is_end: bool, label_hex: str | None
    ) -> str:
        if is_end:
            return "</span>"

        if label_hex is not None:
            converted_attr_dict = {"foreground": label_hex}
            for key, val in attr_dict.items():
                if key in (
                    "background", "bgcolor",
                    "underline_color", "overline_color", "strikethrough_color"
                ):
                    converted_attr_dict[key] = "black"
                elif key not in ("foreground", "fgcolor", "color"):
                    converted_attr_dict[key] = val
        else:
            converted_attr_dict = attr_dict.copy()
        attrs_str = " ".join([
            f"{key}='{val}'"
            for key, val in converted_attr_dict.items()
        ])
        return f"<span {attrs_str}>"

    def get_content_prefix_and_suffix(
        self, is_labelled: bool
    ) -> tuple[str, str]:
        global_attr_dict = {
            "foreground": color_to_hex(self.base_color),
            "font_family": self.font,
            "font_style": self.slant,
            "font_weight": self.weight,
            "font_size": str(round(self.font_size * 1024)),
        }
        # `line_height` attribute is supported since Pango 1.50.
        if sys.platform == "emscripten":
            # The browser PangoCairo WASM build supports the modern markup
            # attributes used below. Avoid importing native manimpango.
            pango_version = "1.50.0"
        else:
            pango_version = manimpango.pango_version()
        if tuple(map(int, pango_version.split("."))) < (1, 50):
            if self.lsh is not None:
                log.warning(
                    "Pango version %s found (< 1.50), "
                    "unable to set `line_height` attribute",
                    pango_version
                )
        else:
            line_spacing_scale = self.lsh or DEFAULT_LINE_SPACING_SCALE
            global_attr_dict["line_height"] = str(
                ((line_spacing_scale) + 1) * 0.6
            )
        if self.disable_ligatures:
            global_attr_dict["font_features"] = "liga=0,dlig=0,clig=0,hlig=0"

        global_attr_dict.update(self.global_config)
        return tuple(
            self.get_command_string(
                global_attr_dict,
                is_end=is_end,
                label_hex=int_to_hex(0) if is_labelled else None
            )
            for is_end in (False, True)
        )

    # Method alias

    def get_parts_by_text(self, selector: Selector) -> VGroup:
        return self.select_parts(selector)

    def get_part_by_text(self, selector: Selector, **kwargs) -> VGroup:
        return self.select_part(selector, **kwargs)

    def set_color_by_text(self, selector: Selector, color: ManimColor):
        return self.set_parts_color(selector, color)

    def set_color_by_text_to_color_map(
        self, color_map: dict[Selector, ManimColor]
    ):
        return self.set_parts_color_by_dict(color_map)

    def get_text(self) -> str:
        return self.get_string()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,13 3,13 3,13 3,13 3,13 3,12 3,12 3,12 3,11 3,11 3,11 3,11 3,11 2,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="3,12 3,12 3,13 3,13 3,13 3,13 3,13 4,13 4,13 4,13 4,13 4,13 4,13 4,13 4,13 4,13 4,13 4,13 4,13 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 4,12 3,12 3,12 3,12 3,12 3,12 3,12 3,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="5,13 6,13 6,13 5,11 5,11 5,13" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="6,12 6,12 6,13 6,13 6,13 6,13 6,13 6,13 6,13 6,13 7,13 7,11 7,11 6,12 6,12 6,12 6,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="9,13 9,13 9,13 9,13 9,13 9,13 9,13 9,13 9,13 9,13 9,13 9,13 10,13 10,12 10,12 10,12 10,12 10,12 10,12 10,12 10,12 10,12 9,12 9,12 9,12 9,12 9,12 9,12 9,12 9,12 9,12 9,12 9,12 9,12 9,12 9,12 9,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="10,13 11,13 11,12 11,12 11,12 11,12 11,12 11,12 11,12 11,12 10,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="11,12 11,12 11,12 11,13 12,13 12,13 12,13 12,13 12,13 12,13 12,13 12,13 12,13 12,11 12,11 12,12 12,12 12,12 11,12 11,12 11,12 11,12 11,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="14,12 15,13 15,13 15,13 15,13 15,13 15,13 15,13 15,13 15,13 15,13 15,13 15,13 15,13 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 15,11 14,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="16,12 16,13 16,13 16,13 16,13 16,13 16,13 16,13 16,13 16,13 16,13 16,13 16,13 16,13 16,13 16,13 17,12 16,11 16,11 16,11 16,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="17,13 17,13 17,13 17,13 17,13 17,13 17,13 17,13 17,13 17,13 17,13 17,13 18,13 18,12 17,12 17,12 17,12 17,12 17,12 17,12 17,12 17,12 17,12 17,12 17,12 17,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="18,13 18,13 18,13 18,13 18,13 18,13 18,13 19,13 19,13 19,13 19,13 19,13 19,13 19,13 19,13 19,13 19,13 19,11 19,11 18,12 18,12 18,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="20,12 20,13 20,13 20,13 20,13 20,13 20,13 20,13 20,13 20,13 20,13 21,13 21,13 21,13 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,11 20,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="21,13 21,13 21,13 21,13 21,13 21,13 22,13 22,13 22,13 22,13 22,13 22,13 22,12 22,12 22,12 22,12 22,12 22,12 22,12 21,12 21,12 21,12 21,12 21,12 21,12 21,12 21,12 21,12 21,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '</svg>'
    )


class Text(MarkupText):
    def __init__(
        self,
        text: Annotated[CompilableText, Example('"Hello ManimGL"')],
        # For backward compatibility
        isolate: Selector = (re.compile(r"\w+", re.U), re.compile(r"\S+", re.U)),
        use_labelled_svg: bool = True,
        path_string_config: dict = dict(
            use_simple_quadratic_approx=True,
        ),
        **kwargs
    ):
        super().__init__(
            text,
            isolate=isolate,
            use_labelled_svg=use_labelled_svg,
            path_string_config=path_string_config,
            **kwargs
        )

    @staticmethod
    def get_command_matches(string: str) -> list[re.Match]:
        pattern = re.compile(r"""[<>&"']""")
        return list(pattern.finditer(string))

    @staticmethod
    def get_command_flag(match_obj: re.Match) -> int:
        return 0

    @staticmethod
    def replace_for_content(match_obj: re.Match) -> str:
        return Text.escape_markup_char(match_obj.group())

    @staticmethod
    def replace_for_matching(match_obj: re.Match) -> str:
        return match_obj.group()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 13Q3 12 3 11Q3 11 3 11Q3 12 3 12Q3 12 2 12Q2 12 2 11Q2 11 2 11Q2 12 2 13Q2 13 2 13Q2 13 2 12Q3 12 3 12Q3 13 3 13Q3 13 3 13Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M5 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q5 12 5 12Q5 12 5 12ZM5 12Q5 12 5 12Q5 12 5 12Q5 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 12Q4 12 4 13Q4 13 4 13Q4 13 4 13Q4 13 4 13Q4 13 5 13Q5 13 5 13Q5 13 5 13Q5 13 5 13Q5 13 5 13Q4 13 4 13Q4 13 4 13Q4 13 4 13Q4 13 4 13Q4 12 4 12Q4 12 5 12Q5 12 5 12Q5 12 5 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6 11Q6 12 6 13Q5 13 5 13Q5 13 5 13Q6 13 6 13Q6 13 6 13Q6 13 6 13Q6 12 6 11Q6 11 5 11Q5 11 5 11Q5 11 6 11Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7 11Q7 12 7 13Q7 13 7 13Q7 13 7 13Q7 13 8 13Q8 13 8 13Q8 13 7 13Q7 12 7 11Q7 11 7 11Q7 11 7 11Q7 11 7 11Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9 12Q9 12 9 12Q9 13 9 13Q9 13 9 13Q9 13 9 13Q9 13 9 13Q9 13 9 13Q9 13 9 13Q8 12 8 12Q8 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12ZM10 12Q10 12 10 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q8 12 8 12Q8 12 8 12Q8 12 8 12Q8 12 8 13Q8 13 8 13Q8 13 9 13Q9 13 9 13Q9 13 9 13Q9 13 9 13Q9 13 9 13Q10 12 10 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 13Q13 12 13 11Q12 11 12 11Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 11Q12 11 11 11Q11 12 11 13Q11 13 12 13Q12 12 12 12Q12 12 12 11Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 11Q12 12 12 12Q12 12 12 13Q13 13 13 13Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14 12Q14 12 14 13Q14 13 14 13Q14 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 12Q13 12 13 12Q13 12 13 12Q13 12 14 12Q14 12 14 12ZM14 13Q14 13 14 13Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q13 12 13 12Q13 12 13 12Q13 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q14 13 14 13Q14 13 14 13Q14 13 14 13Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15 12Q15 12 15 13Q15 13 15 13Q15 13 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 13 15 13Q16 13 16 13Q16 13 16 12Q16 12 16 12Q16 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11Q17 11 17 11ZM17 12Q17 12 17 13Q16 13 16 13Q16 13 16 13Q17 13 17 13Q17 13 17 13Q17 13 17 13Q17 12 17 12Q17 12 16 12Q16 12 16 12Q16 12 17 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19 13Q19 13 19 13Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 13Q18 13 18 13Q18 13 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 12Q18 12 18 13Q18 13 18 13Q18 13 18 12Q18 12 18 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 13Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20 11Q20 11 20 11Q20 11 20 11Q20 11 20 11Q20 11 20 11Q20 11 19 11Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 13 19 13Q19 13 20 13Q20 13 20 13Q20 13 20 13Q20 13 20 13Q20 13 20 13Q20 13 20 13Q20 12 20 12Q20 12 20 12Q20 12 20 12Q20 12 20 12Q20 12 20 13Q20 13 20 13Q20 13 20 13Q20 13 20 13Q20 13 20 13Q20 13 20 13Q20 13 20 13Q19 13 19 12Q19 12 19 12Q19 12 19 12Q19 12 20 12Q20 11 20 11Q20 11 20 11Q20 11 20 11Q20 11 20 11Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22 13Q22 13 22 13Q22 13 21 13Q21 12 21 11Q21 11 21 11Q21 12 21 13Q21 13 22 13Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Code(MarkupText):
    def __init__(
        self,
        code: Annotated[CompilableText, Example('"print(42)"')],
        font: FontName = "Consolas",
        font_size: FontSize = 24,
        lsh: float = 1.0,
        fill_color: ManimColor = None,
        stroke_color: ManimColor = None,
        language: str = "python",
        # Visit https://pygments.org/demo/ to have a preview of more styles.
        code_style: str = "monokai",
        **kwargs
    ):
        lexer = pygments.lexers.get_lexer_by_name(language)
        formatter = pygments.formatters.PangoMarkupFormatter(
            style=code_style
        )
        markup = pygments.highlight(code, lexer, formatter)
        markup = re.sub(r"</?tt>", "", markup)
        super().__init__(
            markup,
            font=font,
            font_size=font_size,
            lsh=lsh,
            stroke_color=stroke_color,
            fill_color=fill_color,
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 12Q3 12 3 12Q3 13 3 13Q3 13 3 13Q3 13 3 13Q3 13 3 13Q3 13 3 13Q3 13 2 13Q2 13 2 13Q2 12 2 12Q2 12 2 12Q2 12 3 12Q3 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 12Q3 12 3 12Q3 12 3 12Q3 12 3 12Q3 12 3 12ZM4 12Q4 12 4 12Q4 12 4 12Q4 12 4 11Q4 11 4 11Q4 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 11Q3 11 3 11Q2 11 2 11Q2 11 2 11Q2 11 2 11Q2 12 2 14Q2 14 2 14Q2 14 2 13Q2 13 2 13Q3 13 3 13Q3 13 3 13Q3 13 3 13Q3 13 3 13Q3 13 3 13Q3 13 3 13Q3 13 3 13Q4 13 4 13Q4 13 4 13Q4 12 4 12Q4 12 4 12Z" fill="#A6E22E" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M4 11Q4 12 4 13Q5 13 5 13Q5 12 5 12Q5 12 5 12Q5 12 5 12Q5 12 5 11Q5 11 5 11Q5 11 5 11Q5 11 5 11Q5 11 5 11Q5 11 5 11Q6 11 6 11Q6 11 6 11Q6 11 6 12Q6 12 6 12Q6 12 6 12Q6 12 6 11Q6 11 6 11Q6 11 6 11Q6 11 5 11Q5 11 5 11Q5 11 5 11Q5 11 5 11Q5 11 5 11Q5 11 5 11Q5 11 4 11Z" fill="#A6E22E" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7 10Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 10 7 10Q7 11 7 11Q7 11 7 11Q7 11 7 11Q7 11 7 11Q7 11 7 11Q7 11 7 11Q7 11 7 11Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 11Q8 11 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 10 8 10Q8 10 7 10ZM7 11Q7 12 7 13Q7 13 7 13Q7 13 7 13Q8 13 8 13Q8 13 8 13Q8 13 8 13Q8 12 8 11Q7 11 7 11Q7 11 7 11Q7 11 7 11Z" fill="#A6E22E" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9 11Q9 12 9 13Q9 13 9 13Q9 12 9 12Q9 12 9 12Q9 12 10 12Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 12Q10 12 10 12Q10 12 10 13Q10 13 11 13Q11 12 11 12Q11 12 11 11Q11 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 9 11Q9 11 9 11Q9 11 9 11Q9 11 9 11Q9 11 9 11Z" fill="#A6E22E" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q12 13 12 13Q12 13 12 13Q12 13 12 13Q12 12 12 12Q12 12 12 11Q13 11 13 11Q13 11 13 11Q13 11 12 11Q12 11 12 10Q12 10 12 10Q12 11 12 11Q11 11 11 11Q11 11 11 11Q11 11 12 11Q12 12 12 12Q12 13 12 13Q12 13 12 13Q12 13 12 13Q12 13 12 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Q13 13 13 13Z" fill="#A6E22E" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15 14Q15 14 15 14Q15 14 15 13Q15 13 14 13Q14 13 14 12Q14 12 14 12Q14 12 14 11Q15 11 15 10Q15 10 15 10Q15 10 15 10Q15 10 14 11Q14 11 14 11Q14 11 14 11Q14 11 14 11Q14 11 14 12Q14 12 14 12Q14 12 14 12Q14 13 14 13Q14 14 15 14Z" fill="#F8F8F2" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17 11Q17 11 17 12Q17 12 16 12Q17 11 17 11ZM18 13Q18 12 18 12Q18 12 17 12Q17 11 17 10Q17 10 17 10Q16 11 16 12Q16 12 16 13Q16 13 17 13Q17 13 17 13Q17 13 17 13Q17 13 17 13Q18 13 18 13Z" fill="#AE81FF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20 13Q20 13 20 13Q19 13 19 13Q19 13 19 12Q19 12 19 12Q19 12 20 12Q20 12 20 12Q20 12 20 12Q20 12 20 12Q20 12 20 11Q20 11 20 11Q20 11 20 11Q20 11 20 11Q20 11 20 11Q20 11 20 11Q20 11 20 11Q20 11 20 10Q19 10 19 10Q19 10 19 10Q19 10 19 10Q19 10 19 10Q19 10 19 10Q19 11 18 11Q18 11 18 11Q18 11 18 11Q19 11 19 11Q19 11 19 11Q19 11 19 11Q19 11 19 11Q19 11 19 11Q19 11 19 11Q19 11 19 11Q19 11 19 11Q19 11 19 11Q19 11 19 11Q20 11 20 11Q20 11 20 11Q20 11 20 11Q20 11 19 11Q19 11 19 11Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 19 12Q19 12 18 13Q18 13 18 13Q19 13 20 13Z" fill="#AE81FF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21 10Q21 10 21 10Q21 11 21 11Q22 12 22 12Q22 12 22 12Q22 13 21 13Q21 13 21 13Q21 14 21 14Q21 14 21 14Q21 14 21 14Q21 14 22 13Q22 13 22 13Q22 13 22 13Q22 13 22 13Q22 13 22 12Q22 12 22 12Q22 12 22 12Q22 11 22 11Q22 10 21 10Z" fill="#F8F8F2" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


@contextmanager
def register_font(font_file: str | Path):
    """Temporarily add a font file to Pango's search path.
    This searches for the font_file at various places. The order it searches it described below.
    1. Absolute path.
    2. Downloads dir.

    Parameters
    ----------
    font_file :
        The font file to add.
    Examples
    --------
    Use ``with register_font(...)`` to add a font file to search
    path.
    .. code-block:: python
        with register_font("path/to/font_file.ttf"):
           a = Text("Hello", font="Custom Font Name")
    Raises
    ------
    FileNotFoundError:
        If the font doesn't exists.
    AttributeError:
        If this method is used on macOS.
    Notes
    -----
    This method of adding font files also works with :class:`CairoText`.
    .. important ::
        This method is available for macOS for ``ManimPango>=v0.2.3``. Using this
        method with previous releases will raise an :class:`AttributeError` on macOS.
    """

    file_path = Path(font_file).resolve()
    if not file_path.exists():
        error = f"Can't find {font_file}."
        raise FileNotFoundError(error)
    try:
        assert manimpango.register_font(str(file_path))
        yield
    finally:
        manimpango.unregister_font(str(file_path))
