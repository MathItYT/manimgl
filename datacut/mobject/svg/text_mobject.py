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

from datacut.config import manim_config
from datacut.constants import DEFAULT_PIXEL_WIDTH, FRAME_WIDTH
from datacut.constants import NORMAL
from datacut.logger import log
from datacut.mobject.svg.string_mobject import StringMobject
from datacut.mobject.svg.svg_mobject import get_svg_content_height
from datacut.utils.cache import cache_on_disk
from datacut.utils.color import color_to_hex
from datacut.utils.color import int_to_hex
from datacut.utils.simple_functions import hash_string
from datacut.typing import UnsignedFloat

from typing import TYPE_CHECKING
from datacut.typing import OneOf, editor_method

if TYPE_CHECKING:
    from datacut.typing import Annotated, Example, Opacity, Range, Self
    from datacut.typing import CompilableText, FontName, FontSize
    from typing import Iterable

    from datacut.mobject.types.vectorized_mobject import VGroup
    from datacut.typing import ManimColor, Span, Selector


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


_warned_legacy_font_scaling = False


def set_legacy_font_scaling(enabled: bool = True) -> None:
    """
    Migration from DataCut 0.1: with it on, Text, MarkupText and Code made from then on size
    as before 0.2.0, their height growing with the square of font_size (font_size=24 a quarter
    as tall as 48 rather than half). The same as `legacy_font_scaling: True` under `text:` in
    custom_config.yml. Deprecated: it is there so old scenes render as they did while their
    sizes are updated, and will be removed.
    """
    manim_config.text.legacy_font_scaling = bool(enabled)


def legacy_font_scaling() -> bool:
    """Whether Text sizes as before DataCut 0.2.0, see set_legacy_font_scaling"""
    return bool(manim_config.text.get("legacy_font_scaling", False))


def font_size_scale(font_size: float, linear: bool = False) -> float:
    """
    What a Text laid out at font_size is scaled by beyond the units' own scale: 1, as Pango
    lays it out at font_size already, or font_size / 48 with legacy_font_scaling on (unless
    linear, for the engine's own labels, whose sizes were set for proportional sizing).
    """
    global _warned_legacy_font_scaling
    if linear or not legacy_font_scaling():
        return 1.0
    if not _warned_legacy_font_scaling:
        _warned_legacy_font_scaling = True
        log.warning(
            "legacy_font_scaling is on: Text's height grows with the square of font_size, as "
            "before DataCut 0.2.0. It is deprecated and will be removed; turn it off and set "
            "the font sizes your scenes need (old size s looks like s * s / 48 now)."
        )
    return font_size / 48


class MarkupText(StringMobject):
    # See https://docs.gtk.org/Pango/pango_markup.html
    # Drawn 24px wide in the editor's shelf: what reads at that size
    editor_thumbnail_args = ('"<b>A</b><i>a</i>"',)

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
        # The engine's own labels, whose sizes are for proportional sizing even with
        # legacy_font_scaling on, see font_size_scale
        linear_font_size = kwargs.pop("_linear_font_size", False)
        text_config = manim_config.text
        self.text = text
        self.font_size = font_size
        self.justify = justify
        self.indent = indent
        self.alignment = alignment or text_config.alignment
        self.line_width = line_width
        self.font = font or text_config.font
        ensure_bundled_font(self.font)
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
            # The SVG is already laid out at font_size (see get_global_attr_dict), so only the
            # units' scale is applied here; scaling by font_size again made sizes quadratic,
            # which legacy_font_scaling restores for scenes made before 0.2.0
            self.scale(scale_factor * font_size_scale(self.font_size, linear_font_size))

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
        font_family = self.font
        if font_family:
            if "Noto Color Emoji" not in font_family:
                font_family = f"{font_family}, Noto Color Emoji"
        else:
            font_family = "sans, Noto Color Emoji"
        global_attr_dict = {
            "foreground": color_to_hex(self.base_color),
            "font_family": font_family,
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
        '<path d="M7.0 8.1Q7.8 10.9 8.6 13.7Q7.0 13.7 5.5 13.7Q6.2 10.9 7.0 8.1ZM9.7 17.9Q11.0 17.9 12.2 17.9Q10.5 11.9 8.7 5.9Q7.1 5.9 5.5 5.9Q3.8 11.9 2.0 17.9Q3.1 17.9 4.2 17.9Q4.6 16.7 4.9 15.5Q7.0 15.5 9.1 15.5Q9.4 16.7 9.7 17.9Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.7 14.8L14.7 14.4L14.8 13.9L15.0 12.8L15.2 12.3L15.4 11.8L16.1 10.8L16.5 10.5L17.6 10.0L18.3 9.9L18.7 9.9L19.6 10.1L20.1 10.3L19.7 12.2L19.4 13.3L19.1 13.8L18.6 14.8L18.3 15.2L17.9 15.6L17.2 16.3L16.8 16.5L16.4 16.6L15.4 16.6L15.0 16.2L14.7 14.8ZM18.4 8.6Q17.7 8.6 17.2 8.7Q16.6 8.9 16.1 9.1Q15.6 9.4 15.2 9.7Q14.8 10.0 14.5 10.5Q14.1 10.9 13.9 11.4Q13.6 11.9 13.5 12.5Q13.3 13.1 13.2 13.7Q13.1 14.3 13.1 15.0Q13.1 15.3 13.2 15.6Q13.2 16.0 13.3 16.2Q13.3 16.5 13.5 16.8Q13.6 17.0 13.7 17.2Q13.9 17.4 14.1 17.6Q14.3 17.7 14.6 17.8Q14.8 18.0 15.1 18.0Q15.4 18.1 15.7 18.1Q16.2 18.1 16.7 17.9Q17.2 17.8 17.7 17.5Q18.1 17.2 18.5 16.8Q18.9 16.3 19.2 15.8Q19.1 16.8 19.0 17.9Q19.7 17.9 20.5 17.9Q20.5 17.4 20.6 16.9Q20.6 16.5 20.7 16.1Q20.7 15.7 20.7 15.4Q20.8 15.1 20.8 14.9Q20.8 14.7 20.8 14.5Q20.9 14.3 20.9 14.1Q20.9 14.0 20.9 13.9Q20.9 13.8 21.0 13.7Q21.5 11.1 22.0 8.5Q21.3 8.7 20.6 8.9Q20.3 8.8 20.0 8.8Q19.8 8.7 19.5 8.7Q19.2 8.6 19.0 8.6Q18.7 8.6 18.4 8.6Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Text(MarkupText):
    # Drawn 24px wide in the editor's shelf: a whole sentence would be specks there
    editor_thumbnail_args = ('"Aa"',)

    def __init__(
        self,
        text: Annotated[CompilableText, Example('"Hello DataCut"')],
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
        '<path d="M9.4 13.9Q7.3 13.9 5.2 13.9Q6.2 10.6 7.3 7.2Q8.4 10.6 9.4 13.9ZM12.6 18.2Q10.6 11.9 8.5 5.6Q7.4 5.6 6.2 5.6Q4.1 11.9 2.0 18.2Q2.9 18.2 3.8 18.2Q4.2 16.8 4.7 15.5Q7.3 15.5 9.9 15.5Q10.3 16.8 10.8 18.2Q11.7 18.2 12.6 18.2Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.3 13.8Q20.3 14.7 20.3 15.5Q19.5 16.3 18.7 16.6Q18.0 17.0 17.4 17.0Q17.0 17.0 16.7 16.9Q16.4 16.8 16.2 16.6Q16.0 16.4 15.9 16.1Q15.8 15.8 15.8 15.6Q15.8 15.2 15.9 14.8Q16.1 14.5 16.4 14.3Q16.7 14.1 17.1 13.9Q17.6 13.8 18.2 13.8Q19.3 13.8 20.3 13.8ZM20.5 18.2Q21.2 18.2 22.0 18.2Q22.0 14.9 22.0 11.5Q22.0 10.7 21.7 10.1Q21.5 9.5 21.0 9.1Q20.5 8.8 19.8 8.6Q19.1 8.4 18.2 8.4Q17.7 8.4 17.3 8.4Q16.8 8.5 16.4 8.6Q15.9 8.6 15.5 8.8Q15.2 8.9 14.8 9.0Q14.8 9.7 14.8 10.5Q15.7 10.2 16.5 10.0Q17.3 9.8 18.1 9.8Q19.2 9.8 19.8 10.3Q20.0 10.6 20.2 10.9Q20.3 11.2 20.3 11.7Q20.3 12.1 20.3 12.5Q19.3 12.5 18.3 12.5Q16.2 12.5 15.1 13.3Q14.6 13.8 14.3 14.3Q14.0 14.9 14.0 15.6Q14.0 16.2 14.2 16.7Q14.4 17.2 14.8 17.6Q15.1 18.0 15.7 18.2Q16.3 18.4 17.1 18.4Q18.0 18.4 18.9 18.0Q19.7 17.7 20.5 16.9Q20.5 17.6 20.5 18.2Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Code(MarkupText):
    editor_thumbnail_args = ('"</>"',)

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
        # A column of line numbers on the left, right aligned, in a color of their own
        line_numbers: bool = False,
        line_number_color: ManimColor = "#75715E",
        first_line_number: Annotated[int, Range(0, 999, 1)] = 1,
        **kwargs
    ):
        # The source as written, kept for what reads it line by line (TransformCode)
        self.code = code
        self.language = language
        self.code_style = code_style
        self.numbered = line_numbers
        self.first_line_number = first_line_number
        lexer = pygments.lexers.get_lexer_by_name(language)
        formatter = pygments.formatters.PangoMarkupFormatter(
            style=code_style
        )
        markup = pygments.highlight(code, lexer, formatter)
        markup = re.sub(r"</?tt>", "", markup)
        if line_numbers:
            markup = self._numbered_markup(markup, color_to_hex(line_number_color))
        super().__init__(
            markup,
            font=font,
            font_size=font_size,
            lsh=lsh,
            stroke_color=stroke_color,
            fill_color=fill_color,
            **kwargs
        )

    def get_source_lines(self) -> list[str]:
        """The source's lines, as written (a final newline makes no line of its own)"""
        return self.code.rstrip("\n").split("\n") if self.code else []

    def _numbered_markup(self, markup: str, color: str) -> str:
        # Each line's number goes in front of it, in a span of its own: Pango then lays its
        # digits first on the line's own row, so they line up with the code whatever the
        # font does, and a monospaced font keeps the right alignment the padding gives
        segments = markup.split("\n")
        n = len(self.get_source_lines())
        width = len(str(self.first_line_number + max(n - 1, 0)))
        for k in range(min(n, len(segments))):
            label = str(self.first_line_number + k).rjust(width)
            segments[k] = (
                f'<span fgcolor="{color}" weight="normal" style="normal">{label}</span>  '
                + segments[k]
            )
        return "\n".join(segments)

    def _number_labels(self) -> list[str]:
        """Per source line, the digits of its number, none when it has no numbers"""
        n = len(self.get_source_lines())
        if not getattr(self, "numbered", False):
            return ["" for _ in range(n)]
        return [str(self.first_line_number + k) for k in range(n)]

    def _glyph_rows(self) -> list[tuple[list, list]]:
        # Per source line, the (character, glyph) pairs of its number and of its code
        numbers = [list(label) for label in self._number_labels()]
        code_chars = [
            [ch for ch in line if not ch.isspace()] for line in self.get_source_lines()
        ]
        chars = [num + row for num, row in zip(numbers, code_chars)]
        glyphs = list(self.submobjects)
        if sum(map(len, chars)) == len(glyphs):
            # Pango lays one glyph per visible character, in the order they are written
            rows, i = [], 0
            for row in chars:
                rows.append(list(zip(row, glyphs[i:i + len(row)])))
                i += len(row)
        else:
            rows = self._line_glyphs_by_position(chars, glyphs)
        return [(row[:len(num)], row[len(num):]) for num, row in zip(numbers, rows)]

    def get_line_glyphs(self) -> list[list[tuple[str, VMobject]]]:
        """
        Per source line, its (character, glyph) pairs, in reading order. Whitespace draws
        no glyph, so a blank line is an empty list. Line numbers are not in it, see
        get_line_number_glyphs.
        """
        return [code for _, code in self._glyph_rows()]

    def get_line_number_glyphs(self) -> list[list[tuple[str, VMobject]]]:
        """Per source line, the (digit, glyph) pairs of its number, empty without numbers"""
        return [number for number, _ in self._glyph_rows()]

    def get_line_numbers(self) -> VGroup:
        """A VGroup per source line of the glyphs of its number"""
        from datacut.mobject.types.vectorized_mobject import VGroup
        return VGroup(*(
            VGroup(*(g for _, g in row)) for row in self.get_line_number_glyphs()
        ))

    @editor_method(category="Code")
    def focus_lines(
        self,
        lines: Annotated[list[int], Example("[0, 1]")],
        dim_opacity: Opacity = 0.3,
    ) -> Self:
        """
        Dims every line but these, counted from 0, and their numbers with them, so the eye
        goes to what is left. self.play(code.animate.focus_lines([2])) fades the rest
        down, and unfocus brings it back.
        """
        keep = set(lines)
        for k, (number, code) in enumerate(self._glyph_rows()):
            opacity = 1.0 if k in keep else dim_opacity
            for _, glyph in (*number, *code):
                glyph.set_fill(opacity=opacity)
        return self

    @editor_method(category="Code")
    def unfocus(self) -> Self:
        """Every line back at full opacity, after focus_lines or TransformCode(focus=True)"""
        for glyph in self.submobjects:
            glyph.set_fill(opacity=1.0)
        return self

    @staticmethod
    def _line_glyphs_by_position(
        chars: list[list[str]], glyphs: list[VMobject]
    ) -> list[list[tuple[str, VMobject]]]:
        # A font that merged or split glyphs: rows are found from where glyphs sit instead
        out: list[list[tuple[str, VMobject]]] = [[] for _ in chars]
        if not glyphs:
            return out
        filled = [i for i, row in enumerate(chars) if row]
        by_y = sorted(glyphs, key=lambda g: -g.get_center()[1])
        ys = [g.get_center()[1] for g in by_y]
        gaps = sorted(
            range(1, len(ys)), key=lambda k: ys[k - 1] - ys[k], reverse=True
        )[:max(len(filled) - 1, 0)]
        cuts = sorted(gaps)
        rows = [by_y[a:b] for a, b in zip([0, *cuts], [*cuts, len(by_y)])]
        for line_index, row in zip(filled, rows):
            row = sorted(row, key=lambda g: g.get_center()[0])
            names = chars[line_index]
            out[line_index] = [
                (names[k] if k < len(names) else "", g) for k, g in enumerate(row)
            ]
        return out

    def get_lines(self) -> VGroup:
        """A VGroup per source line of its glyphs, empty for a blank line"""
        from datacut.mobject.types.vectorized_mobject import VGroup
        return VGroup(*(
            VGroup(*(g for _, g in row)) for row in self.get_line_glyphs()
        ))

    def get_line(self, index: int) -> VGroup:
        """The glyphs of one source line, counted from 0"""
        return self.get_lines()[index]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M7.0 15.3Q5.3 13.8 3.5 12.3Q5.3 10.9 7.0 9.4Q6.7 9.1 6.3 8.7Q4.2 10.5 2.0 12.3Q4.2 14.2 6.3 16.0Q6.7 15.6 7.0 15.3Z" fill="#FF4689" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.6 6.8Q14.1 6.8 13.5 6.8Q11.3 12.0 9.1 17.2Q9.6 17.2 10.2 17.2Q12.4 12.0 14.6 6.8Z" fill="#FF4689" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.0 9.4Q18.7 10.9 20.5 12.4Q18.7 13.8 17.0 15.3Q17.3 15.6 17.7 16.0Q19.8 14.2 22.0 12.3Q19.8 10.5 17.7 8.7Q17.3 9.1 17.0 9.4Z" fill="#FF4689" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


# Fonts shipped with DataCut (datacut/assets/fonts, under the SIL Open Font License), which
# Text finds by family name whether or not the system has them. The browser editor loads its
# own copies of them before any scene runs.
BUNDLED_FONT_FAMILIES = {
    "Inter": ("Inter-Regular.otf", "Inter-Bold.otf", "Inter-Italic.otf", "Inter-BoldItalic.otf"),
}
_bundled_fonts_registered: set[str] = set()


def ensure_bundled_font(family: str | None) -> None:
    """Hands Pango DataCut's own copy of font `family` once, where it is one of BUNDLED_FONT_FAMILIES"""
    if not family or family in _bundled_fonts_registered or sys.platform == "emscripten":
        return
    files = BUNDLED_FONT_FAMILIES.get(family)
    if not files:
        return
    _bundled_fonts_registered.add(family)
    folder = Path(__file__).resolve().parents[2] / "assets" / "fonts"
    for name in files:
        try:
            manimpango.register_font(str(folder / name))
        except Exception as error:  # A missing font falls back to the system's, as any would
            log.warning("Could not load the bundled font %s: %s", name, error)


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
