from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Text & Math'

from functools import lru_cache
import re
import sys
from typing import Any, TYPE_CHECKING

from manimlib.config import manim_config
from manimlib.constants import WHITE
from manimlib.mobject.svg.string_mobject import StringMobject
from manimlib.mobject.svg.svg_mobject import get_svg_content_height
from manimlib.mobject.types.vectorized_mobject import VGroup, VMobject
from manimlib.utils.color import color_to_hex

from manimlib.utils.typst_file_writing import typst_to_svg
from manimlib.typing import UnsignedFloat
from manimlib.typing import PositiveFloat
from manimlib.typing import OneOf

if sys.platform == 'emscripten':
    from manimlib.utils.browser_typst import typst_to_svg_async

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import CompilableText, FontName, FontSize
    from manimlib.typing import ManimColor, Selector, Span


@lru_cache(maxsize=1)
def get_typst_mob_scale_factor() -> float:
    if sys.platform == "emscripten":
        raise RuntimeError(
            "get_typst_mob_scale_factor() is not available in Pyodide. "
            "Use get_typst_mob_scale_factor_async() instead."
        )
    # Render a reference "0" and calibrate so that font_size_for_unit_height
    # gives a height of 1 manim unit. Compensates for platform dvisvgm differences.
    font_size_for_unit_height = manim_config.tex.font_size_for_unit_height
    svg_string = typst_to_svg("#set page(width: auto, height: auto, fill: none)\n#set text(size: 10pt)\n0")
    svg_height = get_svg_content_height(svg_string)
    return 1.0 / (font_size_for_unit_height * svg_height)


TYPST_MOB_SCALE_FACTOR_ASYNC = None


async def get_typst_mob_scale_factor_async() -> float:
    if sys.platform != "emscripten":
        raise RuntimeError(
            "get_typst_mob_scale_factor_async() is only available in Pyodide. "
            "Use get_typst_mob_scale_factor() instead."
        )
    font_size_for_unit_height = manim_config.tex.font_size_for_unit_height
    svg_string = await typst_to_svg_async("#set page(width: auto, height: auto, margin: 0pt, fill: none)\n#set text(size: 10pt)\n0")
    svg_height = get_svg_content_height(svg_string)
    return 1.0 / (font_size_for_unit_height * svg_height)


@lru_cache(maxsize=512)
def _count_typst_expr_submobjects(doc_head: str, expr: str, in_math: bool) -> int:
    if sys.platform == "emscripten":
        return 1
    body = f"$ {expr} $" if in_math else expr
    content = f"{doc_head}\n{body}\n"
    try:
        svg_string = typst_to_svg(content)
    except Exception:
        return len(re.sub(r"\s", "", expr))
    from manimlib.mobject.svg.svg_mobject import SVGMobject
    probe = SVGMobject(svg_string=svg_string)
    return len(probe.submobjects)


def to_hex(color: Any) -> str:
    if isinstance(color, str):
        if color.startswith("#"):
            return color.lower()
        try:
            return color_to_hex(color).lower()
        except Exception:
            return f"#{color}".lower()
    try:
        return color_to_hex(color).lower()
    except Exception:
        return "#ffffff"


class SingleStringTypst(StringMobject):
    def __init__(
        self,
        typst_string: Annotated[CompilableText, Example('"x^2"')],
        base_color: Annotated[ManimColor, OneOf("color")] = WHITE,
        color: Annotated[ManimColor | None, OneOf("color")] = None,
        isolate: Any = (),
        protect: Any = (),
        math_mode: bool = True,
        preamble: str = "",
        font: FontName | None = "New Computer Modern",
        code_font: FontName | None = "JetBrains Mono",
        code_theme_file: str | None = None,
        font_size: FontSize = 48.0,
        t2c: Annotated[dict[Any, ManimColor] | None, OneOf("color_map")] = None,
        typst_to_color_map: Annotated[dict[Any, ManimColor] | None, OneOf("color_map")] = None,
        typst_width: PositiveFloat | None = None,
        **kwargs,
    ):
        self.font_size = font_size
        self.math_mode = math_mode
        self.preamble = preamble
        self.font = font
        self.code_theme_file = code_theme_file
        self.code_font = code_font
        self.base_color = color if color is not None else base_color
        self.t2c = t2c or typst_to_color_map or {}

        isolate = () if isolate is None else isolate
        protect = () if protect is None else protect

        cleaned_string = typst_string.strip()
        if self.math_mode:
            if cleaned_string.startswith("$") and cleaned_string.endswith("$") and len(cleaned_string) >= 2:
                cleaned_string = cleaned_string[1:-1].strip()

        self.typst_width = typst_width
        super().__init__(
            cleaned_string,
            base_color=self.base_color,
            fill_color=None,
            stroke_color=None,
            isolate=isolate,
            protect=protect,
            stroke_width=None,
            height=None,
            **kwargs,
        )

        if ("height" not in kwargs or kwargs["height"] is None) and ("width" not in kwargs or kwargs["width"] is None):
            # Use exactly the same font-size -> Manim-unit calibration as the
            # native Typst path. Browser Typst SVGs can use different document
            # units, so calibrating from their raw SVG height produces a
            # different scale than native Manim.
            if sys.platform != "emscripten":
                scale = get_typst_mob_scale_factor() * self.font_size
                self.scale(scale)
                self.scale_stroke_widths(scale)
        self._char_to_submob_map = self._build_char_to_submob_map()

    @classmethod
    async def create(cls, typst_string: str, **kwargs):
        """Asynchronously construct a Typst mobject in Pyodide."""
        global TYPST_MOB_SCALE_FACTOR_ASYNC
        import sys
        if sys.platform != "emscripten":
            return cls(typst_string, **kwargs)
        # First build a lightweight parser instance to obtain the exact Typst source,
        # including Manim's color labels and document preamble. The actual geometry is
        # then constructed from the SVG returned by typst-wasm.
        # The StringMobject constructor normally renders a second, labelled
        # SVG for span matching. That path is synchronous, while browser
        # Typst compilation is asynchronous. Build the labelled document
        # directly and tell the final object to use it, so no synchronous
        # Typst compilation is attempted inside __init__.
        probe = cls(
            typst_string,
            _svg_override='<svg xmlns="http://www.w3.org/2000/svg"/>',
            use_labelled_svg=True,
            **kwargs,
        )
        content = probe.get_content(is_labelled=True)
        svg = await typst_to_svg_async(content)
        if not isinstance(svg, str):
            raise TypeError(
                f"Browser Typst compiler returned {type(svg).__name__}; expected SVG text."
            )
        obj = cls(
            typst_string,
            _svg_override=svg,
            **kwargs,
        )
        if ("height" not in kwargs or kwargs["height"] is None) and ("width" not in kwargs or kwargs["width"] is None):
            if TYPST_MOB_SCALE_FACTOR_ASYNC is None:
                TYPST_MOB_SCALE_FACTOR_ASYNC = await get_typst_mob_scale_factor_async()
            scale = TYPST_MOB_SCALE_FACTOR_ASYNC * obj.font_size
            obj.scale(scale)
            obj.scale_stroke_widths(scale)
        return obj

    def _build_char_to_submob_map(self) -> list[list[int]]:
        mapping: list[list[int]] = [[] for _ in range(len(self.string))]
        token_spans: list[tuple[Span, list[int], str]] = []
        total_submobs = len(self.submobjects)
        submob_idx = 0

        # 1. Determine which characters are in math mode
        is_math = []
        curr_math = self.math_mode
        escaped = False
        for ch in self.string:
            if escaped:
                is_math.append(curr_math)
                escaped = False
            elif ch == "\\":
                is_math.append(curr_math)
                escaped = True
            elif ch == "$":
                curr_math = not curr_math
                is_math.append(False)
            else:
                is_math.append(curr_math)

        def find_matching_paren(open_idx: int) -> int:
            depth = 1
            for j in range(open_idx + 1, len(self.string)):
                if self.string[j] == "(":
                    depth += 1
                elif self.string[j] == ")":
                    depth -= 1
                    if depth == 0:
                        return j
            return -1

        # 1b. Detect Typst definitions and function/code calls (#let, #die(n), #{...}, etc.)
        user_defined_names: set[str] = set()
        for m_def in re.finditer(r"#?let\s+([a-zA-Z_][a-zA-Z0-9_-]*)", self.preamble or ""):
            user_defined_names.add(m_def.group(1))

        s = self.string
        n_str = len(s)

        def scan_quoted(idx: int) -> int:
            idx += 1
            while idx < n_str:
                if s[idx] == "\\":
                    idx += 2
                elif s[idx] == '"':
                    return idx + 1
                else:
                    idx += 1
            return n_str

        def scan_balanced(idx: int, open_ch: str, close_ch: str) -> int:
            depth = 1
            idx += 1
            while idx < n_str and depth > 0:
                ch = s[idx]
                if ch == '"':
                    idx = scan_quoted(idx)
                    continue
                if ch == "/" and idx + 1 < n_str and s[idx + 1] == "/":
                    nl = s.find("\n", idx)
                    idx = n_str if nl == -1 else nl + 1
                    continue
                if ch == "/" and idx + 1 < n_str and s[idx + 1] == "*":
                    end_c = s.find("*/", idx + 2)
                    idx = n_str if end_c == -1 else end_c + 2
                    continue
                if ch == "\\" and open_ch == "[":
                    idx += 2
                    continue
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                idx += 1
            return idx

        def scan_code_stmt(idx: int) -> int:
            # Scan an expression/block after '=' in #let or after #set/#show/#import
            while idx < n_str and s[idx] in " \t":
                idx += 1
            if idx >= n_str:
                return idx
            ch = s[idx]
            if ch == "{":
                return scan_balanced(idx, "{", "}")
            if ch == "[":
                return scan_balanced(idx, "[", "]")
            if ch == "(":
                idx = scan_balanced(idx, "(", ")")
                while idx < n_str and s[idx] in ".[(":
                    if s[idx] == ".":
                        m_attr = re.match(r"\.[a-zA-Z_][a-zA-Z0-9_-]*", s[idx:])
                        if m_attr:
                            idx += m_attr.end()
                        else:
                            break
                    elif s[idx] == "(":
                        idx = scan_balanced(idx, "(", ")")
                    elif s[idx] == "[":
                        idx = scan_balanced(idx, "[", "]")
                return idx
            # Up to end of line or ';', respecting parentheses/braces/brackets/quotes
            while idx < n_str:
                ch = s[idx]
                if ch in "\n;":
                    if ch == ";":
                        idx += 1
                    break
                if ch == '"':
                    idx = scan_quoted(idx)
                elif ch == "(":
                    idx = scan_balanced(idx, "(", ")")
                elif ch == "{":
                    idx = scan_balanced(idx, "{", "}")
                elif ch == "[":
                    idx = scan_balanced(idx, "[", "]")
                else:
                    idx += 1
            return idx

        def scan_hash_expr(hash_idx: int) -> tuple[int, str]:
            idx = hash_idx + 1
            if idx >= n_str:
                return hash_idx + 1, "literal"
            if s[idx] == "{":
                return scan_balanced(idx, "{", "}"), "expr"
            if s[idx] == "[":
                return scan_balanced(idx, "[", "]"), "expr"
            m_id = re.match(r"[a-zA-Z_][a-zA-Z0-9_-]*", s[idx:])
            if not m_id:
                return hash_idx + 1, "literal"
            ident = m_id.group(0)
            idx += m_id.end()
            if ident == "let":
                while idx < n_str and s[idx] in " \t":
                    idx += 1
                m_name = re.match(r"[a-zA-Z_][a-zA-Z0-9_-]*", s[idx:])
                if m_name:
                    user_defined_names.add(m_name.group(0))
                    idx += m_name.end()
                while idx < n_str and s[idx] in " \t":
                    idx += 1
                if idx < n_str and s[idx] == "(":
                    idx = scan_balanced(idx, "(", ")")
                while idx < n_str and s[idx] in " \t":
                    idx += 1
                if idx < n_str and s[idx] == "=":
                    idx = scan_code_stmt(idx + 1)
                return idx, "directive"
            if ident in ("set", "show", "import"):
                return scan_code_stmt(idx), "directive"
            # Call or variable: #die(1), #func(a)[b], #var.method()
            while idx < n_str:
                ch = s[idx]
                if ch == "(":
                    idx = scan_balanced(idx, "(", ")")
                elif ch == "[":
                    idx = scan_balanced(idx, "[", "]")
                elif ch == "{":
                    idx = scan_balanced(idx, "{", "}")
                elif ch == "." and idx + 1 < n_str and (s[idx + 1].isalpha() or s[idx + 1] == "_"):
                    m_attr = re.match(r"\.[a-zA-Z_][a-zA-Z0-9_-]*", s[idx:])
                    if m_attr:
                        idx += m_attr.end()
                    else:
                        break
                else:
                    break
            return idx, "expr"

        # code_spans: start -> (end, kind, expr_in_math)
        code_spans: dict[int, tuple[int, str, bool]] = {}
        scan_i = 0
        while scan_i < n_str:
            if s[scan_i] == "\\":
                scan_i += 2
                continue
            if s[scan_i] == "#":
                end_i, kind = scan_hash_expr(scan_i)
                if kind in ("directive", "expr"):
                    code_spans[scan_i] = (end_i, kind, is_math[scan_i])
                    scan_i = end_i
                    continue
            elif is_math[scan_i] and (s[scan_i].isalpha() or s[scan_i] == "_"):
                m_call = re.match(r"([a-zA-Z_][a-zA-Z0-9_-]*)\s*\(", s[scan_i:])
                if m_call and m_call.group(1) in user_defined_names:
                    prev_ok = scan_i == 0 or not (s[scan_i - 1].isalnum() or s[scan_i - 1] in "_-")
                    if prev_ok:
                        open_p = scan_i + m_call.end() - 1
                        end_i = scan_balanced(open_p, "(", ")")
                        code_spans[scan_i] = (end_i, "expr", True)
                        scan_i = end_i
                        continue
            scan_i += 1

        # 2. Identify function parentheses (sqrt, root)
        func_paren_indices = set()
        for func_pat in (r"sqrt\s*\(", r"root\s*\("):
            for m in re.finditer(func_pat, self.string):
                open_paren = m.end() - 1
                if is_math[open_paren]:
                    func_paren_indices.add(open_paren)
                    close_paren = find_matching_paren(open_paren)
                    if close_paren != -1:
                        func_paren_indices.add(close_paren)

        def consume_atom(idx: int) -> tuple[int, tuple[int, int] | None]:
            while idx < len(self.string) and self.string[idx].isspace():
                idx += 1
            if idx >= len(self.string) or not is_math[idx]:
                return idx, None
            if self.string[idx] == "(":
                close_p = find_matching_paren(idx)
                if close_p != -1 and is_math[close_p]:
                    return close_p + 1, (idx, close_p)
                return len(self.string), None
            m_op = re.match(r'op\s*\(\s*"[^"]*"\s*\)', self.string[idx:])
            if m_op:
                return idx + m_op.end(), None
            m = re.match(r"[a-zA-Z0-9_.]+", self.string[idx:])
            if m:
                end = idx + m.end()
                next_k = end
                while next_k < len(self.string) and self.string[next_k].isspace():
                    next_k += 1
                if next_k < len(self.string) and self.string[next_k] == "(" and is_math[next_k]:
                    close_p = find_matching_paren(next_k)
                    if close_p != -1:
                        end = close_p + 1
                return end, None
            return idx + 1, None

        def consume_term(idx: int, strip_unscripted_parens: bool = False) -> tuple[int, tuple[int, int] | None]:
            end, parens = consume_atom(idx)
            has_script = False
            while end < len(self.string) and is_math[end] and self.string[end] in "^_":
                has_script = True
                script_op_idx = end
                end, _ = consume_term(script_op_idx + 1, strip_unscripted_parens=True)
            if strip_unscripted_parens and parens is not None and not has_script:
                func_paren_indices.add(parens[0])
                func_paren_indices.add(parens[1])
            return end, (parens if not has_script else None)

        # Detect grouping parentheses Typst removes after ^ or _
        for idx, ch in enumerate(self.string):
            if is_math[idx] and ch in "^_":
                consume_term(idx + 1, strip_unscripted_parens=True)

        # 3. Analyze fractions: detect invisible parentheses and the end of the denominator
        # slash_info: {slash_idx: denom_end}
        slash_info: dict[int, int] = {}

        for slash_idx in range(len(self.string)):
            if self.string[slash_idx] != "/" or not is_math[slash_idx]:
                continue
            # Skip '//' comments
            if slash_idx + 1 < len(self.string) and self.string[slash_idx + 1] == "/":
                continue
            if slash_idx > 0 and self.string[slash_idx - 1] == "/":
                continue

            # --- Numerator on the left: (...) / ---
            left_idx = slash_idx - 1
            while left_idx >= 0 and self.string[left_idx].isspace():
                left_idx -= 1
            if left_idx >= 0 and self.string[left_idx] == ")" and is_math[left_idx]:
                close_paren = left_idx
                depth = 1
                open_paren = -1
                for j in range(close_paren - 1, -1, -1):
                    if self.string[j] == ")":
                        depth += 1
                    elif self.string[j] == "(":
                        depth -= 1
                        if depth == 0:
                            open_paren = j
                            break
                if open_paren != -1 and is_math[open_paren]:
                    # Unless it is a function call like sin(x) or f(x), these are grouping parentheses
                    prev_char_idx = open_paren - 1
                    while prev_char_idx >= 0 and self.string[prev_char_idx].isspace():
                        prev_char_idx -= 1
                    is_func_call = prev_char_idx >= 0 and (
                        self.string[prev_char_idx].isalnum() or self.string[prev_char_idx] in '_"'
                    )
                    if not is_func_call:
                        func_paren_indices.add(open_paren)
                        func_paren_indices.add(close_paren)

            # --- Denominator on the right: / (...) or / term ---
            right_idx = slash_idx + 1
            while right_idx < len(self.string) and self.string[right_idx].isspace():
                right_idx += 1

            if right_idx < len(self.string) and is_math[right_idx]:
                denom_end, _ = consume_term(right_idx, strip_unscripted_parens=True)
                slash_info[slash_idx] = denom_end

        token_regex = re.compile(
            r'(?P<op_func>op\s*\(\s*"(?P<op_text>[^"]*)"\s*\))|'
            r"(?P<sqrt>sqrt)|"
            r"(?P<root>root)|"
            r"(?P<heading>(?:^|(?<=\n))[ \t]*=+(?=[ \t]+))|"
            r"(?P<syntax>"
            r"\\(?=[*$`_#])"
            r"|\*"
            r"|(?<!\w)_(?!\w)"
            r"|```(?:[a-zA-Z0-9]+)?"
            r"|`"
            r"|\$"
            r"|\^|_"
            r")|"
            r"(?P<multi>"
            r"\b(?:arrow|vec|mat|cases|binom|exists|forall|or|and|"
            r"alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|omicron|pi|rho|sigma|tau|upsilon|phi|chi|psi|omega|"
            r"Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega|"
            r"sum|product|integral|lim|"
            r"oo|infinity|RR|QQ|ZZ|NN|CC|EE|PP|HH|"
            r"notin|in|times|div|cdot|approx|equiv|subset|supset)\b|"
            r"<->|<=>|->|=>|<-|<=|!=|>="
            r")|"
            r"(?P<space>\s+)|"
            r"(?P<char>.)",
            re.DOTALL
        )

        base_doc_head = self.get_content_prefix_and_suffix(False)[0]
        if self.math_mode and base_doc_head.endswith("\n$ "):
            base_doc_head = base_doc_head[:-3]
        inline_defs: list[str] = []

        in_math = self.math_mode
        # Stack of deferred slashes: [(slash_start, slash_end, denom_end, assigned_ref)]
        pending_slashes: list[tuple[int, int, int, list[int]]] = []
        skip_until = -1

        for match in token_regex.finditer(self.string):
            start, end = match.span()
            if start < skip_until:
                continue

            if start in code_spans:
                c_end, kind, expr_in_math = code_spans[start]
                skip_until = c_end
                if kind == "directive":
                    inline_defs.append(self.string[start:c_end])
                    for k in range(start, c_end):
                        mapping[k] = []
                else:
                    doc_head = base_doc_head if not inline_defs else base_doc_head + "\n" + "\n".join(inline_defs)
                    count = _count_typst_expr_submobjects(doc_head, self.string[start:c_end], expr_in_math)
                    assigned = []
                    for _ in range(count):
                        if submob_idx < total_submobs:
                            assigned.append(submob_idx)
                            submob_idx += 1
                    for k in range(start, c_end):
                        mapping[k] = assigned
                    if assigned:
                        token_spans.append(((start, c_end), assigned, self.string[start:c_end]))
                while pending_slashes and c_end >= pending_slashes[-1][2]:
                    slash_start, slash_end, _, slash_assigned = pending_slashes.pop()
                    if submob_idx < total_submobs:
                        slash_assigned.append(submob_idx)
                        submob_idx += 1
                continue

            if match.group("syntax") == "$":
                in_math = not in_math
                for k in range(start, end):
                    mapping[k] = []

            elif match.group("op_func") and in_math:
                text_start, text_end = match.span("op_text")
                for k in range(start, end):
                    if text_start <= k < text_end and not self.string[k].isspace():
                        assigned = []
                        if submob_idx < total_submobs:
                            assigned.append(submob_idx)
                            submob_idx += 1
                        mapping[k] = assigned
                        token_spans.append(((k, k + 1), assigned, self.string[k]))
                    else:
                        mapping[k] = []

            elif (match.group("sqrt") or match.group("root")) and in_math:
                assigned = []
                for _ in range(2):
                    if submob_idx < total_submobs:
                        assigned.append(submob_idx)
                        submob_idx += 1
                for k in range(start, end):
                    mapping[k] = assigned
                token_spans.append(((start, end), assigned, match.group()))

            elif (match.group("heading") and not in_math) or match.group("syntax") or match.group("space"):
                for k in range(start, end):
                    mapping[k] = []

            elif match.group("multi") and in_math:
                assigned = []
                if submob_idx < total_submobs:
                    assigned.append(submob_idx)
                    submob_idx += 1
                for k in range(start, end):
                    mapping[k] = assigned
                token_spans.append(((start, end), assigned, match.group("multi")))

            else:
                if start in func_paren_indices:
                    mapping[start] = []
                elif start in slash_info:
                    # Defer the slash: it is assigned when the denominator ends
                    assigned = []
                    for k in range(start, end):
                        mapping[k] = assigned
                    token_spans.append(((start, end), assigned, "/"))
                    pending_slashes.append((start, end, slash_info[start], assigned))
                else:
                    for k in range(start, end):
                        assigned = []
                        if submob_idx < total_submobs:
                            assigned.append(submob_idx)
                            submob_idx += 1
                        mapping[k] = assigned
                        token_spans.append(((k, k + 1), assigned, self.string[k]))

            # When the denominator ends, assign the submob to the deferred slash
            while pending_slashes and end >= pending_slashes[-1][2]:
                slash_start, slash_end, _, slash_assigned = pending_slashes.pop()
                if submob_idx < total_submobs:
                    slash_assigned.append(submob_idx)
                    submob_idx += 1

        # Ensure assignment if the expression ends right at the denominator
        while pending_slashes:
            slash_start, slash_end, _, slash_assigned = pending_slashes.pop()
            if submob_idx < total_submobs:
                slash_assigned.append(submob_idx)
                submob_idx += 1

        self._token_spans = [item for item in token_spans if item[1]]
        return mapping

    def get_token_submob_map(self) -> list[tuple[Span, list[int], str]]:
        if not hasattr(self, "_token_spans"):
            self._char_to_submob_map = self._build_char_to_submob_map()
        return list(self._token_spans)

    def get_submob_indices_list_by_span(self, arbitrary_span: Span) -> list[int]:
        return self.find_submobject_indices_by_span(arbitrary_span)

    def get_symbol_substrings(self) -> list[str]:
        return [tok for _, _, tok in self.get_token_submob_map()]

    def substr_to_path_count(self, substr: str) -> int:
        if substr in ("sqrt", "root"):
            return 2
        spans = self.find_spans_by_selector(substr)
        if spans:
            return len(self.find_submobject_indices_by_span(spans[0]))
        return len(re.sub(r"\s", "", substr))

    def find_submobject_indices_by_span(self, span: Span) -> list[int]:
        submob_indices = []
        for i in range(span[0], span[1]):
            if i < len(self._char_to_submob_map):
                for idx in self._char_to_submob_map[i]:
                    if idx < len(self.submobjects) and idx not in submob_indices:
                        submob_indices.append(idx)
        return submob_indices

    def find_submobject_indices_by_spans(self, spans: list[Span]) -> list[int]:
        submob_indices = []
        for span in spans:
            for idx in self.find_submobject_indices_by_span(span):
                if idx not in submob_indices:
                    submob_indices.append(idx)
        return submob_indices

    # --- StringMobject abstract methods in ManimGL ---

    def get_command_flag(self, match: re.Match) -> bool:
        return match.group() == "}}"

    def get_command_string(
        self,
        attr_dict: dict[str, str],
        is_end: bool = False,
        label_hex: str | None = None,
        label: int | None = None,
        **kwargs,
    ) -> str:
        if is_end:
            return "$]" if self.math_mode else "]"

        if label_hex is not None:
            color = label_hex
        elif label is not None:
            color = f"#{label:06x}"
        elif "color" in attr_dict:
            color = attr_dict["color"]
        else:
            color = ""

        if self.math_mode:
            return f'#_mc("{color}")[$'
        return f'#_mc("{color}")['

    def get_command_matches(self, string: str) -> list[re.Match]:
        return []

    def replace_for_content(self, match: re.Match) -> str:
        return ""

    def replace_for_matching(self, match: re.Match) -> str:
        return ""

    def get_attr_dict_from_command_pair(
        self,
        open_match: re.Match,
        close_match: re.Match,
    ) -> dict[str, str]:
        return {}

    def get_configured_items(self) -> list[tuple[Selector, dict[str, str]]]:
        return [
            (selector, {"color": to_hex(color)})
            for selector, color in self.t2c.items()
        ]

    def get_content_prefix_and_suffix(self, is_labelled: bool) -> tuple[str, str]:
        hex_color = to_hex(self.base_color)
        font_rule = f'#set text(font: "{self.font}")\n' if self.font else ""
        code_font_rule = f'#show raw: set text(font: "{self.code_font}")\n' if self.code_font else ""
        code_theme_rule = f'#set raw(theme: "{self.code_theme_file}")\n' if self.code_theme_file else ""
        width = "auto" if self.typst_width is None else self.typst_width

        doc_head = (
            f'#set page(width: {width}, height: auto, margin: 0pt, fill: none)\n'
            f'#set text(fill: rgb("{hex_color}"), size: 10pt, ligatures: false)\n'
            f'{font_rule}'
            f'{code_theme_rule}'
            f'{code_font_rule}'
            f'#show raw: set text(ligatures: false)\n'
            f'#show raw: set text(features: (calt: 0))\n'
            f'#show math.equation: set text(ligatures: false)\n'
            f'#let _mc(c, it) = if c != "" {{ text(fill: rgb(c), it) }} else {{ it }}\n'
            f'{self.preamble}'
        ).strip()

        if self.math_mode:
            return f"{doc_head}\n$ ", " $\n"
        return f"{doc_head}\n", "\n"

    def get_svg_string_by_content(self, content: str) -> str:
        if self._svg_override is not None:
            return self._svg_override
        return typst_to_svg(content)

    def select_parts(self, selector: Selector) -> VGroup:
        spans = self.find_spans_by_selector(selector)
        # Each span (word) is packed into its own independent VGroup
        return VGroup(*(
            VGroup(*(self.submobjects[i] for i in self.find_submobject_indices_by_span(span)))
            for span in spans
        ))

    def get_parts_by_string(self, substr: str) -> VGroup:
        return self.select_parts(substr)

    def set_color_by_string(self, substr: str, color: ManimColor):
        self.get_parts_by_string(substr).set_color(color)
        return self

    def set_parts_color(self, selector: Selector, color: ManimColor):
        return self.set_color_by_string(selector, color)

    def get_parts_by_typst(self, typst_str: str) -> VGroup:
        return self.get_parts_by_string(typst_str)

    def get_part_by_typst(self, typst_str: str, index: int = 0) -> VMobject:
        parts = self.get_parts_by_typst(typst_str)
        return parts[index]

    def set_color_by_typst(self, typst_str: str, color: ManimColor):
        return self.set_color_by_string(typst_str, color)

    def __getitem__(self, value):
        if isinstance(value, str):
            return self.get_parts_by_string(value)
        return super().__getitem__(value)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M13.1 12.8Q13.1 12.1 12.5 11.6Q11.9 11.3 11.0 11.3Q10.3 11.3 9.7 11.6Q9.1 12.0 8.7 12.8Q8.3 12.0 7.7 11.6Q7.2 11.3 6.3 11.3Q5.5 11.3 4.8 11.6Q4.1 12.0 3.6 12.8Q3.1 13.4 2.9 13.9Q2.7 14.4 2.7 14.7Q2.7 14.9 2.8 14.9Q2.9 15.0 3.0 15.0Q3.2 15.0 3.3 14.9Q3.4 14.9 3.4 14.7Q3.8 13.6 4.4 12.8Q5.2 11.9 6.3 11.9Q6.8 11.9 7.1 12.2Q7.3 12.6 7.3 13.3Q7.3 13.6 7.1 14.9Q6.8 16.2 6.2 18.5Q5.9 19.6 5.4 20.1Q4.9 20.7 4.2 20.7Q3.9 20.7 3.7 20.7Q3.5 20.6 3.3 20.5Q3.7 20.4 4.0 20.1Q4.2 19.8 4.2 19.3Q4.2 18.9 4.0 18.7Q3.7 18.5 3.3 18.5Q2.7 18.5 2.4 18.9Q2.0 19.3 2.0 19.8Q2.0 20.5 2.7 21.0Q3.3 21.3 4.1 21.3Q4.8 21.3 5.4 21.0Q6.0 20.6 6.4 19.8Q6.8 20.6 7.4 21.0Q8.0 21.3 8.8 21.3Q9.6 21.3 10.3 21.0Q11.0 20.6 11.5 19.8Q12.0 19.2 12.2 18.7Q12.4 18.2 12.4 17.9Q12.4 17.7 12.3 17.7Q12.2 17.6 12.1 17.6Q11.9 17.6 11.8 17.7Q11.7 17.7 11.7 17.9Q11.4 19.0 10.7 19.8Q9.9 20.7 8.9 20.7Q8.3 20.7 8.0 20.4Q7.8 20.0 7.8 19.3Q7.8 19.1 7.8 18.7Q7.9 18.2 8.1 17.4Q8.5 15.9 8.9 14.4Q9.2 13.2 9.7 12.5Q10.2 11.9 11.0 11.9Q11.2 11.9 11.4 11.9Q11.6 12.0 11.8 12.1Q11.4 12.2 11.1 12.5Q10.9 12.8 10.9 13.3Q10.9 13.7 11.1 13.9Q11.4 14.1 11.8 14.1Q12.4 14.1 12.7 13.7Q13.1 13.3 13.1 12.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.0 6.4Q16.3 6.4 16.6 6.1Q16.8 5.9 16.8 5.5Q16.8 5.1 16.6 4.9Q16.4 4.7 16.0 4.6Q16.2 4.1 16.8 3.7Q17.4 3.3 18.1 3.3Q19.1 3.3 19.8 4.0Q20.4 4.7 20.4 5.7Q20.4 6.3 20.2 6.8Q20.0 7.4 19.6 7.9Q19.4 8.2 19.2 8.4Q19.1 8.5 19.0 8.6Q17.1 10.5 15.3 12.3Q15.1 12.5 15.1 12.8Q15.1 13.0 15.1 13.0Q18.3 13.0 21.5 13.0Q21.8 11.5 22.0 10.1Q21.7 10.1 21.3 10.1Q21.3 10.7 21.2 11.1Q21.1 11.4 21.0 11.5Q20.9 11.5 20.5 11.6Q20.2 11.6 19.5 11.6Q18.2 11.6 16.8 11.6Q17.7 10.8 18.3 10.3Q19.1 9.6 19.8 9.1Q20.3 8.7 20.7 8.3Q21.0 8.0 21.3 7.6Q21.6 7.2 21.8 6.7Q22.0 6.2 22.0 5.7Q22.0 5.0 21.7 4.4Q21.4 3.9 20.8 3.4Q20.3 3.0 19.7 2.8Q19.1 2.7 18.3 2.7Q17.7 2.7 17.1 2.8Q16.6 3.0 16.1 3.4Q15.6 3.8 15.3 4.3Q15.1 4.8 15.1 5.5Q15.1 5.9 15.3 6.1Q15.6 6.4 16.0 6.4Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Typst(SingleStringTypst):
    def __init__(
        self,
        *typst_strings: Annotated[CompilableText, Example('"integral_0^infinity e^(-x^2) dif x = sqrt(pi)/2"')],
        arg_separator: str = " ",
        isolate: Any = (),
        protect: Any = (),
        math_mode: bool = True,
        **kwargs,
    ):
        isolate = () if isolate is None else isolate
        protect = () if protect is None else protect

        if len(typst_strings) > 1 and not isolate:
            isolate = tuple(s.strip() for s in typst_strings if s.strip())

        full_string = arg_separator.join(typst_strings) if typst_strings else ""
        super().__init__(
            full_string,
            isolate=isolate,
            protect=protect,
            math_mode=math_mode,
            **kwargs,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,12 2,14 2,15 2,15 3,15 3,14 3,14 4,9 4,9 4,9 4,9 4,9 4,9" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="4,10 5,10 6,10 6,10 6,10 6,10 6,10 6,9 6,9 6,9 6,9 6,9 6,9 6,9 5,9 5,9 5,9 5,9" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="3,15 4,15 4,15 4,15 4,15 4,15 4,14 4,14 4,14 4,14 4,14 4,14 4,14 4,14 3,14" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="7,12 7,12 8,12 8,12 8,12 8,12 8,12 8,12 8,12 8,12 8,11 8,11 8,11 8,11 8,11 7,11 7,12 7,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="8,12 9,11 9,11 9,11 9,11 9,11 8,11 8,11 8,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="10,12 10,12 10,12 10,12 10,11 10,11 10,11 11,11 11,11 10,11 10,11 10,11 10,11 10,11 10,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="11,11 11,11 11,11 11,11 11,10 11,10 11,10 11,10 11,10 11,10 11,10 11,10 11,10 11,10 11,10 11,10" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="12,12 13,12 13,12 13,12 13,12 13,12 13,11 13,11 12,12 12,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="13,12 14,12 14,12 14,12 15,12 15,12 15,12 15,12 15,12 15,12 15,11 15,11 14,11 14,11 14,11 14,12 14,12 14,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="16,12 17,12 17,12 17,12 17,12 16,12 16,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="18,9 19,10 19,11 19,11 19,11 19,11 19,11 19,11 19,11 21,9 21,9 21,9 21,9 21,9 21,9 20,9" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="21,11 21,11 22,11 22,11 22,11 22,10 22,10 22,10 22,10 21,10 21,10 21,10 21,10 21,10 21,10 21,10" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="20,14 21,14 21,14 21,13 20,12 20,12 20,13 20,13 20,13 20,13 20,13" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '</svg>'
    )


class TypstText(SingleStringTypst):
    def __init__(
        self,
        *typst_strings: Annotated[CompilableText, Example('"Typst paragraph"')],
        arg_separator: str = " ",
        isolate: Any = (),
        protect: Any = (),
        math_mode: bool = False,
        **kwargs,
    ):
        isolate = () if isolate is None else isolate
        protect = () if protect is None else protect

        if len(typst_strings) > 1 and not isolate:
            isolate = tuple(s.strip() for s in typst_strings if s.strip())

        full_string = arg_separator.join(typst_strings) if typst_strings else ""
        super().__init__(
            full_string,
            isolate=isolate,
            protect=protect,
            math_mode=math_mode,
            **kwargs,
        )
    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,13 4,13 4,11 4,11 4,11 2,11 2,11 2,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="4,13 4,13 4,13 4,13 4,13 4,13 5,12 5,11 4,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="5,13 5,13 6,13 7,12 7,12 6,11 6,11 5,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="7,13 7,13 7,13 8,13 8,12 8,12 8,11 8,11 8,11 7,11 7,12 7,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="8,13 8,13 9,13 9,13 9,12 9,12 9,11 8,11 8,11 8,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="10,13 10,13 11,13 11,12 11,12 11,11 10,11 10,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="11,13 12,13 12,13 13,13 13,13 13,13 13,12 12,12 12,12 12,11 12,11 12,12 12,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="13,13 14,13 14,12 14,12 14,11 13,11 13,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="14,13 14,13 15,13 15,13 15,13 15,13 15,12 15,12 15,12 15,11 14,11 14,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="15,13 15,13 16,13 16,13 17,13 17,12 17,12 17,11 16,11 16,11 16,11 16,12 15,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="17,13 17,13 18,12 18,12 17,11 17,11 17,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="18,13 18,13 18,13 19,13 19,13 19,13 19,12 19,12 19,12 18,11 18,11 18,12" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="19,13 19,13 20,13 20,12 20,12 20,11 19,11 19,11 19,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="21,13 22,13 22,13 22,12 21,11 21,11 21,11" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '</svg>'
    )
