"""
W3C-inspired CSS3 parser, selector matcher, specificity calculator,
custom property (`--var` / `var()`) resolver, `calc()` evaluator, and unit converter
for DataCut CSS.
"""
from __future__ import annotations
from datacut.typing import UnsignedFloat, UnsignedInt

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

# Default conversion: 100 CSS px == 1.0 Manim world unit (so 800px == 8.0 frame height)
DEFAULT_PX_PER_UNIT: float = 100.0
DEFAULT_REM_PX: float = 16.0

# Properties inherited down the tree per W3C CSS Cascading and Inheritance
INHERITED_PROPERTIES: frozenset[str] = frozenset({
    "color",
    "font-family",
    "font-size",
    "font-weight",
    "font-style",
    "text-align",
    "line-height",
    "letter-spacing",
    "visibility",
    "font-variant",
    "text-transform",
    "word-spacing",
    "white-space",
    "cursor",
    # SVG paint is inherited, so a style on a group reaches the shapes inside it
    "fill",
    "fill-opacity",
    "stroke",
    "stroke-width",
    "stroke-opacity",
})


# =====================================================================
# Data structures
# =====================================================================

@dataclass
class Declaration:
    prop: str
    value: str
    important: bool = False


@dataclass
class SimpleSelector:
    tag: str | None = None
    id: str | None = None
    classes: list[str] = field(default_factory=list)
    attrs: list[tuple[str, str | None, str | None]] = field(default_factory=list)  # (name, op, val)
    pseudos: list[tuple[str, str | None]] = field(default_factory=list)            # (name, arg)

    def specificity(self) -> tuple[int, int, int]:
        a = 1 if self.id else 0
        b = len(self.classes) + len(self.attrs)
        c = 1 if (self.tag and self.tag != "*") else 0
        for name, arg in self.pseudos:
            if name == "where":
                continue
            if name in ("is", "not", "has") and arg:
                inner = max(
                    (parse_selector(x).specificity() for x in _split_top_level(arg, ",")),
                    default=(0, 0, 0),
                )
                a += inner[0]
                b += inner[1]
                c += inner[2]
                continue
            b += 1
        return (a, b, c)


@dataclass
class ComplexSelector:
    """Sequence of `(combinator, SimpleSelector)` where first combinator is None."""
    parts: list[tuple[str | None, SimpleSelector]]
    raw: str = ""

    def specificity(self) -> tuple[int, int, int]:
        a = b = c = 0
        for _, simple in self.parts:
            sa, sb, sc = simple.specificity()
            a += sa
            b += sb
            c += sc
        return (a, b, c)


@dataclass
class CSSRule:
    selectors: list[ComplexSelector]
    declarations: list[Declaration]
    order: int = 0
    media: str | None = None


@dataclass
class KeyframeBlock:
    offsets: list[float]                 # 0..1, one block may name several (`0%, 100%`)
    declarations: list[Declaration]


@dataclass
class Keyframes:
    name: str
    blocks: list[KeyframeBlock] = field(default_factory=list)
    media: str | None = None

    def frames(self) -> list[tuple[float, list[Declaration]]]:
        """(offset, declarations) sorted by offset, one entry per offset."""
        out: list[tuple[float, list[Declaration]]] = []
        for blk in self.blocks:
            for off in blk.offsets:
                out.append((off, blk.declarations))
        out.sort(key=lambda x: x[0])
        return out


def _parse_keyframe_selector(text: str) -> list[float]:
    offs: list[float] = []
    for part in text.split(","):
        p = part.strip().lower()
        if p == "from":
            offs.append(0.0)
        elif p == "to":
            offs.append(1.0)
        elif p.endswith("%"):
            try:
                offs.append(max(0.0, min(1.0, float(p[:-1]) / 100.0)))
            except ValueError:
                pass
    return offs


def parse_keyframes_body(name: str, body: str, media: str | None = None) -> Keyframes:
    kf = Keyframes(name=name.strip().strip("'\""), media=media)
    i = 0
    n = len(body)
    while i < n:
        brace = body.find("{", i)
        if brace == -1:
            break
        end = body.find("}", brace)
        if end == -1:
            break
        sel = body[i:brace].strip()
        decls = parse_declarations(body[brace + 1:end])
        offs = _parse_keyframe_selector(sel)
        if offs:
            kf.blocks.append(KeyframeBlock(offs, decls))
        i = end + 1
    return kf


# =====================================================================
# Comment stripping & CSS rule parsing
# =====================================================================

def _strip_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)


def _split_top_level(text: str, sep: str) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == sep and depth == 0:
            item = "".join(buf).strip()
            if item:
                out.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def parse_declarations(body: str) -> list[Declaration]:
    decls: list[Declaration] = []
    for raw in _split_top_level(body, ";"):
        if ":" not in raw:
            continue
        prop, val = raw.split(":", 1)
        prop = prop.strip()
        if not prop.startswith("--"):
            prop = prop.lower()
        val = val.strip()
        important = False
        if re.search(r"!\s*important\s*$", val, flags=re.IGNORECASE):
            important = True
            val = re.sub(r"!\s*important\s*$", "", val, flags=re.IGNORECASE).strip()
        decls.extend(_expand_shorthand(prop, val, important))
    return decls


def _expand_box_four(prefix: str, val: str, important: bool) -> list[Declaration]:
    parts = val.split()
    if len(parts) == 1:
        t = r = b = l = parts[0]
    elif len(parts) == 2:
        t = b = parts[0]
        r = l = parts[1]
    elif len(parts) == 3:
        t, r, b = parts[0], parts[1], parts[2]
        l = r
    else:
        t, r, b, l = parts[0], parts[1], parts[2], parts[3]
    return [
        Declaration(f"{prefix}-top", t, important),
        Declaration(f"{prefix}-right", r, important),
        Declaration(f"{prefix}-bottom", b, important),
        Declaration(f"{prefix}-left", l, important),
    ]


def _expand_shorthand(prop: str, val: str, important: bool) -> list[Declaration]:
    if prop in ("margin", "padding"):
        return _expand_box_four(prop, val, important)

    if prop == "gap":
        parts = val.split()
        if len(parts) == 1:
            return [
                Declaration("row-gap", parts[0], important),
                Declaration("column-gap", parts[0], important),
            ]
        return [
            Declaration("row-gap", parts[0], important),
            Declaration("column-gap", parts[1], important),
        ]

    if prop == "border":
        if val.lower() in ("none", "0"):
            return [
                Declaration("border-width", "0", important),
                Declaration("border-style", "none", important),
            ]
        # Parse `<width> <style> <color>` in any order
        tokens = _split_tokens_preserving_parens(val)
        decls: list[Declaration] = []
        styles = {"solid", "dashed", "dotted", "double", "none"}
        for tok in tokens:
            low = tok.lower()
            if low in styles:
                decls.append(Declaration("border-style", low, important))
            elif re.match(r"^[+-]?[\d.]+(px|em|rem|u|pt|%)?$", low):
                decls.append(Declaration("border-width", tok, important))
            else:
                decls.append(Declaration("border-color", tok, important))
        return decls or [Declaration("border", val, important)]

    if prop == "background":
        low = val.lower()
        if "gradient(" in low or low.startswith("url("):
            return [Declaration("background-image", val, important)]
        return [Declaration("background-color", val, important)]

    if prop == "flex":
        parts = val.split()
        if len(parts) == 1:
            if parts[0].lower() == "none":
                return [
                    Declaration("flex-grow", "0", important),
                    Declaration("flex-shrink", "0", important),
                ]
            if parts[0].lower() == "auto":
                return [
                    Declaration("flex-grow", "1", important),
                    Declaration("flex-shrink", "1", important),
                ]
            return [Declaration("flex-grow", parts[0], important)]
        if len(parts) == 2:
            return [
                Declaration("flex-grow", parts[0], important),
                Declaration("flex-shrink", parts[1], important),
            ]
        return [
            Declaration("flex-grow", parts[0], important),
            Declaration("flex-shrink", parts[1], important),
            Declaration("flex-basis", parts[2], important),
        ]

    return [Declaration(prop, val, important)]


def _split_tokens_preserving_parens(text: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text.strip():
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch.isspace() and depth == 0:
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


# =====================================================================
# Selector parsing
# =====================================================================

def _parse_simple_selector(token: str) -> SimpleSelector:
    sel = SimpleSelector()
    i = 0
    n = len(token)
    while i < n:
        ch = token[i]
        if ch == "#":
            m = re.match(r"#([\w-]+)", token[i:])
            if m:
                sel.id = m.group(1)
                i += len(m.group(0))
                continue
        elif ch == ".":
            m = re.match(r"\.([\w-]+)", token[i:])
            if m:
                sel.classes.append(m.group(1))
                i += len(m.group(0))
                continue
        elif ch == "[":
            end = token.find("]", i)
            if end != -1:
                inner = token[i + 1:end].strip()
                am = re.match(r"""^([\w-]+)\s*(?:([~|^$*]?=)\s*['"]?([^'"]+)['"]?)?$""", inner)
                if am:
                    sel.attrs.append((am.group(1), am.group(2), am.group(3)))
                i = end + 1
                continue
        elif ch == ":":
            # Support :pseudo and :pseudo(arg), the argument's parentheses balanced
            m = re.match(r"::?([\w-]+)", token[i:])
            if m:
                name = m.group(1).lower()
                j = i + len(m.group(0))
                arg = None
                if j < n and token[j] == "(":
                    depth = 0
                    k = j
                    while k < n:
                        if token[k] == "(":
                            depth += 1
                        elif token[k] == ")":
                            depth -= 1
                            if depth == 0:
                                break
                        k += 1
                    arg = token[j + 1:k]
                    j = k + 1
                sel.pseudos.append((name, arg))
                i = j
                continue
        elif ch == "*":
            sel.tag = "*"
            i += 1
            continue
        else:
            m = re.match(r"([\w-]+)", token[i:])
            if m:
                sel.tag = m.group(1)
                i += len(m.group(0))
                continue
        i += 1
    return sel


def parse_selector(selector_str: str) -> ComplexSelector:
    """Parse a single complex CSS selector with combinators (` `, `>`, `+`, `~`)."""
    return _parse_selector_cached(selector_str.strip())


@lru_cache(maxsize=2048)
def _parse_selector_cached(selector_str: str) -> ComplexSelector:
    raw = selector_str
    # Normalize combinator spacing outside brackets/parens
    parts: list[tuple[str | None, SimpleSelector]] = []
    tokens: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch in "([":
            depth += 1
            cur.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif depth == 0 and ch in ">+~":
            if cur:
                tokens.append("".join(cur))
                cur = []
            tokens.append(ch)
        elif depth == 0 and ch.isspace():
            if cur:
                tokens.append("".join(cur))
                cur = []
            if tokens and tokens[-1] not in (">", "+", "~", " "):
                tokens.append(" ")
        else:
            cur.append(ch)
        i += 1
    if cur:
        tokens.append("".join(cur))

    # Collapse spaces around explicit combinators
    cleaned: list[str] = []
    for tok in tokens:
        if tok == " " and cleaned and cleaned[-1] in (">", "+", "~", " "):
            continue
        if tok in (">", "+", "~") and cleaned and cleaned[-1] == " ":
            cleaned.pop()
        cleaned.append(tok)
    if cleaned and cleaned[-1] == " ":
        cleaned.pop()

    pending_comb: str | None = None
    for tok in cleaned:
        if tok in (" ", ">", "+", "~"):
            pending_comb = tok
        else:
            parts.append((pending_comb, _parse_simple_selector(tok)))
            pending_comb = None
    return ComplexSelector(parts=parts, raw=raw)


def parse_stylesheet(css_text: str, keyframes: dict[str, Keyframes] | None = None) -> list[CSSRule]:
    """
    Parse a full CSS stylesheet (including nested `@media (...) { ... }` blocks).

    `@keyframes name { ... }` blocks go into `keyframes` when a dict is given; `@supports`
    and `@layer` blocks are read as if their condition held.
    """
    text = _strip_comments(css_text)
    rules: list[CSSRule] = []
    order = [0]

    def _parse_block(src: str, media: str | None = None) -> None:
        i = 0
        n = len(src)
        while i < n:
            while i < n and src[i].isspace():
                i += 1
            if i >= n:
                break
            # Find opening '{'
            brace_idx = src.find("{", i)
            if brace_idx == -1:
                break
            header = src[i:brace_idx].strip()
            # Match balanced '}'
            depth = 1
            j = brace_idx + 1
            quote: str | None = None
            while j < n and depth > 0:
                ch = src[j]
                if quote:
                    if ch == quote:
                        quote = None
                elif ch in ("'", '"'):
                    quote = ch
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                j += 1
            body = src[brace_idx + 1:j - 1].strip()
            i = j

            low_header = header.lower()
            if low_header.startswith("@media"):
                cond = header[6:].strip()
                combined_media = f"{media} and {cond}" if media else cond
                _parse_block(body, media=combined_media)
            elif re.match(r"^@(-[a-z]+-)?keyframes\b", low_header):
                name = header.split(None, 1)[1] if len(header.split(None, 1)) > 1 else ""
                kf = parse_keyframes_body(name, body, media=media)
                if keyframes is not None and kf.name:
                    keyframes[kf.name] = kf
            elif low_header.startswith("@supports") or low_header.startswith("@layer"):
                _parse_block(body, media=media)
            elif header.startswith("@"):
                # Skip unsupported at-rules cleanly (e.g. @charset, @import)
                continue
            else:
                sels = [parse_selector(s) for s in _split_top_level(header, ",")]
                decls = parse_declarations(body)
                order[0] += 1
                rules.append(CSSRule(selectors=sels, declarations=decls, order=order[0], media=media))

    _parse_block(text)
    return rules


# =====================================================================
# Media query evaluation, var() resolution, calc() & unit conversion
# =====================================================================

def evaluate_media_query(query: str | None, viewport_w: float, viewport_h: float) -> bool:
    """Evaluate W3C CSS media queries (`orientation`, `min/max-width`, `min/max-aspect-ratio`)."""
    if not query:
        return True
    # Split OR groups by comma
    for branch in query.split(","):
        branch = branch.strip().lower()
        if not branch or branch == "all" or branch == "screen":
            return True
        ok = True
        for cond in re.findall(r"\(([^)]+)\)", branch):
            cond = cond.strip()
            if ":" not in cond:
                continue
            feat, val = [x.strip() for x in cond.split(":", 1)]
            aspect = viewport_w / max(viewport_h, 1e-6)
            if feat == "orientation":
                if val == "portrait" and not (viewport_h > viewport_w):
                    ok = False
                elif val == "landscape" and not (viewport_w >= viewport_h):
                    ok = False
            elif feat == "min-width":
                if viewport_w * DEFAULT_PX_PER_UNIT < _parse_px_raw(val):
                    ok = False
            elif feat == "max-width":
                if viewport_w * DEFAULT_PX_PER_UNIT > _parse_px_raw(val):
                    ok = False
            elif feat == "min-height":
                if viewport_h * DEFAULT_PX_PER_UNIT < _parse_px_raw(val):
                    ok = False
            elif feat == "max-height":
                if viewport_h * DEFAULT_PX_PER_UNIT > _parse_px_raw(val):
                    ok = False
            elif feat in ("min-aspect-ratio", "max-aspect-ratio"):
                if "/" in val:
                    a, b = val.split("/", 1)
                    target = float(a) / max(float(b), 1e-6)
                else:
                    target = float(val)
                if feat == "min-aspect-ratio" and aspect < target:
                    ok = False
                if feat == "max-aspect-ratio" and aspect > target:
                    ok = False
        if ok:
            return True
    return False


def _parse_px_raw(val: str) -> float:
    v = val.strip().lower()
    if v.endswith("px"):
        return float(v[:-2])
    if v.endswith("u"):
        return float(v[:-1]) * DEFAULT_PX_PER_UNIT
    try:
        return float(v)
    except ValueError:
        return 0.0


def _find_var_calls(text: str) -> list[tuple[int, int, str]]:
    """(start, end, inner) of each innermost-first `var(...)`, parentheses balanced."""
    out: list[tuple[int, int, str]] = []
    for m in re.finditer(r"var\(", text):
        start = m.start()
        depth = 0
        j = m.end() - 1
        while j < len(text):
            ch = text[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j < len(text):
            out.append((start, j + 1, text[m.end():j]))
    return out


def resolve_css_vars(value: str, custom_props: dict[str, str], max_depth: UnsignedInt = 8) -> str:
    """Resolve `var(--name, fallback)` recursively per W3C CSS Custom Properties."""
    out = value
    for _ in range(max_depth):
        if "var(" not in out:
            break
        calls = _find_var_calls(out)
        if not calls:
            break
        # Replace the last one first, so earlier offsets stay valid; nested ones are
        # handled on the next pass
        start, end, inner = calls[-1]
        if "," in inner:
            name, fallback = inner.split(",", 1)
            name = name.strip()
            fallback = fallback.strip()
        else:
            name, fallback = inner.strip(), ""
        repl = custom_props.get(name, fallback)
        out = out[:start] + repl + out[end:]
    return out


def parse_length(
    value: Any,
    parent_size: UnsignedFloat = 0.0,
    viewport_w: float = 14.222,
    viewport_h: float = 8.0,
    font_size_px: float = DEFAULT_REM_PX,
    px_per_unit: float = DEFAULT_PX_PER_UNIT,
) -> float | None:
    """
    Convert a W3C CSS length (`px`, `u`, `em`, `rem`, `%`, `vw`, `vh`, `vmin`, `vmax`,
    `pt`, `calc(...)`, or bare float in DataCut units) into Manim world units.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().lower()
    if not s or s in ("auto", "none", "initial", "inherit"):
        return None

    # Handle calc(...)
    if s.startswith("calc(") and s.endswith(")"):
        expr = s[5:-1].strip()
        return _eval_calc(expr, parent_size, viewport_w, viewport_h, font_size_px, px_per_unit)

    m = re.match(r"^([+-]?(?:\d+\.?\d*|\.\d+))([a-z%]*)$", s)
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2)
    if unit == "" or unit == "u":
        return num
    if unit == "px":
        return num / px_per_unit
    if unit == "pt":
        return (num * (96.0 / 72.0)) / px_per_unit
    if unit == "rem":
        return (num * DEFAULT_REM_PX) / px_per_unit
    if unit == "em":
        return (num * font_size_px) / px_per_unit
    if unit == "%":
        return (num / 100.0) * parent_size
    if unit == "vw":
        return (num / 100.0) * viewport_w
    if unit == "vh":
        return (num / 100.0) * viewport_h
    if unit == "vmin":
        return (num / 100.0) * min(viewport_w, viewport_h)
    if unit == "vmax":
        return (num / 100.0) * max(viewport_w, viewport_h)
    return num


def _eval_calc(
    expr: str,
    parent_size: UnsignedFloat,
    viewport_w: float,
    viewport_h: float,
    font_size_px: float,
    px_per_unit: float,
) -> float | None:
    """Safely evaluate a CSS `calc(...)` arithmetic expression (+, -, *, /, parens)."""
    def _replace_unit(m: re.Match) -> str:
        val = parse_length(
            m.group(0),
            parent_size=parent_size,
            viewport_w=viewport_w,
            viewport_h=viewport_h,
            font_size_px=font_size_px,
            px_per_unit=px_per_unit,
        )
        return str(val if val is not None else 0.0)

    converted = re.sub(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:px|pt|rem|em|vw|vh|vmin|vmax|u|%)", _replace_unit, expr)
    if not re.match(r"^[\d\s.+\-*/()eE]+$", converted):
        return None
    try:
        return float(eval(converted, {"__builtins__": {}}, {}))
    except Exception:
        return None


def parse_nth_child(expr: str, index_1based: int) -> bool:
    """Evaluate CSS `:nth-child(an+b | odd | even)` for 1-based child index."""
    s = expr.strip().lower().replace(" ", "")
    if s == "odd":
        return index_1based % 2 == 1
    if s == "even":
        return index_1based % 2 == 0
    if s.isdigit():
        return index_1based == int(s)
    m = re.match(r"^([+-]?\d*)n([+-]\d+)?$", s)
    if not m:
        return False
    a_str = m.group(1)
    a = 1 if a_str in ("", "+") else (-1 if a_str == "-" else int(a_str))
    b = int(m.group(2)) if m.group(2) else 0
    if a == 0:
        return index_1based == b
    diff = index_1based - b
    return diff % a == 0 and (diff // a) >= 0
