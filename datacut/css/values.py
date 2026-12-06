"""
Typed CSS values: tokenizing, interpolating and transform matrices.

What the CSS motion engine (transitions, `@keyframes`) and `StateAnimation` blend between:

- numbers (`0.5`), lengths and percentages (`12px` -> `24px`; mixed units go through Manim
  units, so `1rem` -> `50%` works whenever the length can be resolved),
- colors in any CSS notation, blended in premultiplied sRGB like browsers do,
- transform lists (`translateY(20px) scale(.9)` -> `none`), function by function when both
  lists line up and through matrix decomposition otherwise,
- comma lists (`box-shadow`, gradients' stops, `filter`), padded as CSS pads shadows,
- anything else with the same structure, token by token (e.g. two gradients).

Values that cannot be blended are *discrete*: `interpolate_css_value` returns `None` for
those and the caller decides when to flip (transitions flip at once, keyframes at 50%).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from datacut.css.parser import DEFAULT_PX_PER_UNIT, parse_length


# =====================================================================
# Tokenizer
# =====================================================================

@dataclass(frozen=True)
class Num:
    value: float
    unit: str = ""  # "", "px", "%", "deg", "u", "em", ...


@dataclass(frozen=True)
class Color:
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class Word:
    text: str


@dataclass(frozen=True)
class Func:
    name: str
    # Comma-separated groups, each a tuple of space-separated tokens
    args: tuple[tuple[Any, ...], ...]


_NUM_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([a-z%]*)$", re.IGNORECASE)
_COLOR_FUNCS = ("rgb", "rgba", "hsl", "hsla", "hwb", "lab", "lch", "oklab", "oklch", "color")
_NOT_COLORS = frozenset({
    "none", "auto", "inherit", "initial", "unset", "normal", "solid", "dashed", "dotted",
    "double", "inset", "center", "left", "right", "top", "bottom", "cover", "contain",
    "repeat", "no-repeat", "to", "at", "circle", "ellipse", "from", "hidden", "visible",
    "flex", "grid", "block", "row", "column", "wrap", "nowrap", "start", "end", "stretch",
    "bold", "italic", "linear", "ease", "ease-in", "ease-out", "ease-in-out", "infinite",
    "forwards", "backwards", "both", "alternate", "reverse", "all", "absolute", "relative",
    "currentcolor",
})


def _split_level(text: str, seps: str) -> list[str]:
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
        if ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch in seps:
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


def try_parse_color(token: str) -> tuple[float, float, float, float] | None:
    s = token.strip()
    low = s.lower()
    if not s or low in _NOT_COLORS:
        return None
    is_fn = any(low.startswith(f + "(") for f in _COLOR_FUNCS)
    if not (low.startswith("#") or is_fn or re.match(r"^[a-z_][a-z0-9_]*$", low)):
        return None
    from datacut.css.gradients import parse_css_color_strict
    try:
        rgba = parse_css_color_strict(s)
    except (ValueError, IndexError):
        return None
    if rgba is None:
        return None
    return tuple(float(x) for x in rgba[:4])  # type: ignore[return-value]


def _tokenize_single(tok: str) -> Any:
    m = _NUM_RE.match(tok)
    if m:
        return Num(float(m.group(1)), m.group(2).lower())
    fm = re.match(r"^([a-zA-Z_-][\w-]*)\((.*)\)$", tok, flags=re.DOTALL)
    if fm:
        name = fm.group(1).lower()
        if name in _COLOR_FUNCS:
            c = try_parse_color(tok)
            if c is not None:
                return Color(c)
        if name in ("url", "var", "calc", "env"):
            return Word(tok)
        groups = []
        for grp in _split_level(fm.group(2), ","):
            groups.append(tuple(_tokenize_single(t) for t in _split_level(grp, " \t\n")))
        return Func(name, tuple(groups))
    c = try_parse_color(tok)
    if c is not None:
        return Color(c)
    return Word(tok.lower() if not tok.startswith(("'", '"')) else tok)


@lru_cache(maxsize=4096)
def tokenize_value(value: str) -> tuple[tuple[Any, ...], ...]:
    """A value as comma groups of space-separated typed tokens."""
    groups = []
    for grp in _split_level(str(value).strip(), ","):
        groups.append(tuple(_tokenize_single(t) for t in _split_level(grp, " \t\n")))
    return tuple(groups)


def _fmt_num(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.6g}"


def serialize_token(tok: Any) -> str:
    if isinstance(tok, Num):
        return _fmt_num(tok.value) + tok.unit
    if isinstance(tok, Color):
        r, g, b, a = tok.rgba
        return f"rgba({_fmt_num(r * 255)}, {_fmt_num(g * 255)}, {_fmt_num(b * 255)}, {_fmt_num(a)})"
    if isinstance(tok, Func):
        return f"{tok.name}(" + ", ".join(" ".join(serialize_token(t) for t in g) for g in tok.args) + ")"
    if isinstance(tok, Word):
        return tok.text
    return str(tok)


def serialize_groups(groups: Sequence[Sequence[Any]]) -> str:
    return ", ".join(" ".join(serialize_token(t) for t in g) for g in groups)


# =====================================================================
# Blending context (for resolving mixed units)
# =====================================================================

@dataclass
class ValueContext:
    parent_size: float = 0.0
    viewport: tuple[float, float] = (14.2222, 8.0)
    font_size_px: float = 16.0
    box: tuple[float, float] = (1.0, 1.0)  # own width/height, for transform percentages


_LENGTH_UNITS = frozenset({"", "px", "pt", "rem", "em", "%", "vw", "vh", "vmin", "vmax", "u"})
_ANGLE_TO_DEG = {"deg": 1.0, "rad": 180.0 / math.pi, "turn": 360.0, "grad": 0.9}


def _to_units(n: Num, ctx: ValueContext | None) -> float | None:
    if n.unit not in _LENGTH_UNITS:
        return None
    c = ctx or ValueContext()
    return parse_length(
        _fmt_num(n.value) + n.unit, parent_size=c.parent_size,
        viewport_w=c.viewport[0], viewport_h=c.viewport[1], font_size_px=c.font_size_px,
    )


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _blend_color(a: tuple, b: tuple, t: float) -> Color:
    # Premultiplied, so a fade to `transparent` does not pass through black
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    pa = np.concatenate([a[:3] * a[3], a[3:]])
    pb = np.concatenate([b[:3] * b[3], b[3:]])
    p = pa + (pb - pa) * t
    alpha = float(p[3])
    if alpha > 1e-6:
        rgb = p[:3] / alpha
    else:
        rgb = a[:3] + (b[:3] - a[:3]) * t
    rgb = np.clip(rgb, 0.0, 1.0)
    return Color((float(rgb[0]), float(rgb[1]), float(rgb[2]), float(min(max(alpha, 0.0), 1.0))))


def _blend_num(a: Num, b: Num, t: float, ctx: ValueContext | None) -> Num | None:
    if a.unit == b.unit:
        return Num(_lerp(a.value, b.value, t), a.unit)
    # Zero without unit matches any unit
    if a.unit == "" and a.value == 0:
        return Num(_lerp(0.0, b.value, t), b.unit)
    if b.unit == "" and b.value == 0:
        return Num(_lerp(a.value, 0.0, t), a.unit)
    if a.unit in _ANGLE_TO_DEG and b.unit in _ANGLE_TO_DEG:
        da = a.value * _ANGLE_TO_DEG[a.unit]
        db = b.value * _ANGLE_TO_DEG[b.unit]
        return Num(_lerp(da, db, t), "deg")
    ua = _to_units(a, ctx)
    ub = _to_units(b, ctx)
    if ua is None or ub is None:
        return None
    return Num(_lerp(ua, ub, t), "u")


def _blend_tokens(a: Any, b: Any, t: float, ctx: ValueContext | None) -> Any | None:
    if isinstance(a, Num) and isinstance(b, Num):
        return _blend_num(a, b, t, ctx)
    if isinstance(a, Color) and isinstance(b, Color):
        return _blend_color(a.rgba, b.rgba, t)
    if isinstance(a, Func) and isinstance(b, Func):
        if a.name != b.name or len(a.args) != len(b.args):
            return None
        groups = _blend_groups(a.args, b.args, t, ctx)
        return None if groups is None else Func(a.name, groups)
    if isinstance(a, Word) and isinstance(b, Word):
        return a if a.text == b.text else None
    return None


def _blend_groups(ga, gb, t: float, ctx: ValueContext | None):
    if len(ga) != len(gb):
        return None
    out = []
    for g1, g2 in zip(ga, gb):
        if len(g1) != len(g2):
            return None
        row = []
        for x, y in zip(g1, g2):
            z = _blend_tokens(x, y, t, ctx)
            if z is None:
                return None
            row.append(z)
        out.append(tuple(row))
    return tuple(out)


# =====================================================================
# Shadows
# =====================================================================

@dataclass
class Shadow:
    x: float = 0.0       # px
    y: float = 0.0       # px
    blur: float = 0.0    # px
    spread: float = 0.0  # px
    color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    inset: bool = False


def _len_px(tok: Any) -> float | None:
    if isinstance(tok, Num):
        if tok.unit in ("", "px"):
            return tok.value
        u = _to_units(tok, None)
        return None if u is None else u * DEFAULT_PX_PER_UNIT
    return None


def parse_shadows(value: str | None) -> list[Shadow]:
    """`box-shadow` / `drop-shadow()` list, lengths in CSS px."""
    if not value or str(value).strip().lower() == "none":
        return []
    out = []
    for grp in tokenize_value(str(value)):
        sh = Shadow(color=(0.0, 0.0, 0.0, 0.6))
        nums: list[float] = []
        for tok in grp:
            if isinstance(tok, Word) and tok.text == "inset":
                sh.inset = True
            elif isinstance(tok, Color):
                sh.color = tok.rgba
            else:
                px = _len_px(tok)
                if px is not None:
                    nums.append(px)
        if len(nums) >= 1:
            sh.x = nums[0]
        if len(nums) >= 2:
            sh.y = nums[1]
        if len(nums) >= 3:
            sh.blur = max(0.0, nums[2])
        if len(nums) >= 4:
            sh.spread = nums[3]
        out.append(sh)
    return out


def serialize_shadows(shadows: Sequence[Shadow]) -> str:
    if not shadows:
        return "none"
    parts = []
    for s in shadows:
        c = serialize_token(Color(s.color))
        parts.append(
            ("inset " if s.inset else "")
            + f"{_fmt_num(s.x)}px {_fmt_num(s.y)}px {_fmt_num(s.blur)}px {_fmt_num(s.spread)}px {c}"
        )
    return ", ".join(parts)


def blend_shadows(a: str, b: str, t: float) -> str | None:
    sa = parse_shadows(a)
    sb = parse_shadows(b)
    n = max(len(sa), len(sb))
    if n == 0:
        return "none"

    def _pad(lst: list[Shadow], other: list[Shadow]) -> list[Shadow]:
        out = list(lst)
        for i in range(len(lst), n):
            ref = other[i]
            out.append(Shadow(color=(ref.color[0], ref.color[1], ref.color[2], 0.0), inset=ref.inset))
        return out

    sa = _pad(sa, sb)
    sb = _pad(sb, sa)
    res = []
    for x, y in zip(sa, sb):
        if x.inset != y.inset:
            return None
        res.append(Shadow(
            _lerp(x.x, y.x, t), _lerp(x.y, y.y, t), _lerp(x.blur, y.blur, t),
            _lerp(x.spread, y.spread, t), _blend_color(x.color, y.color, t).rgba, x.inset,
        ))
    return serialize_shadows(res)


# =====================================================================
# Transforms
# =====================================================================

def _angle_rad(tok: Any) -> float:
    if isinstance(tok, Num):
        if tok.unit in _ANGLE_TO_DEG:
            return math.radians(tok.value * _ANGLE_TO_DEG[tok.unit])
        return math.radians(tok.value)
    return 0.0


def _len_units(tok: Any, ref: float, ctx: ValueContext) -> float:
    if isinstance(tok, Num):
        if tok.unit == "%":
            return tok.value / 100.0 * ref
        if tok.unit == "":
            # Bare numbers in translate() are px, as in CSS
            return tok.value / DEFAULT_PX_PER_UNIT
        v = _to_units(tok, ctx)
        return 0.0 if v is None else v
    return 0.0


def _num(tok: Any, default: float = 0.0) -> float:
    if isinstance(tok, Num):
        return tok.value / 100.0 if tok.unit == "%" else tok.value
    return default


def parse_transform_functions(value: str | None) -> list[tuple[str, list[Any]]]:
    if not value or str(value).strip().lower() == "none":
        return []
    toks = tokenize_value(str(value))
    out = []
    for grp in toks:
        for tok in grp:
            if isinstance(tok, Func):
                args = [t for g in tok.args for t in g]
                out.append((tok.name, args))
    return out


def transform_function_matrix(name: str, args: list[Any], ctx: ValueContext) -> np.ndarray:
    """One CSS transform function as a 3x3 matrix in CSS orientation (y down), DataCut units."""
    w, h = ctx.box
    m = np.identity(3)
    n = name.lower()
    if n in ("translate", "translate3d"):
        tx = _len_units(args[0], w, ctx) if args else 0.0
        ty = _len_units(args[1], h, ctx) if len(args) > 1 else 0.0
        m[0, 2], m[1, 2] = tx, ty
    elif n == "translatex":
        m[0, 2] = _len_units(args[0], w, ctx) if args else 0.0
    elif n == "translatey":
        m[1, 2] = _len_units(args[0], h, ctx) if args else 0.0
    elif n in ("scale", "scale3d"):
        sx = _num(args[0], 1.0) if args else 1.0
        sy = _num(args[1], sx) if len(args) > 1 else sx
        m[0, 0], m[1, 1] = sx, sy
    elif n == "scalex":
        m[0, 0] = _num(args[0], 1.0) if args else 1.0
    elif n == "scaley":
        m[1, 1] = _num(args[0], 1.0) if args else 1.0
    elif n in ("rotate", "rotatez"):
        a = _angle_rad(args[0]) if args else 0.0
        c, s = math.cos(a), math.sin(a)
        m[:2, :2] = [[c, -s], [s, c]]
    elif n == "skew":
        ax = _angle_rad(args[0]) if args else 0.0
        ay = _angle_rad(args[1]) if len(args) > 1 else 0.0
        m[0, 1] = math.tan(ax)
        m[1, 0] = math.tan(ay)
    elif n == "skewx":
        m[0, 1] = math.tan(_angle_rad(args[0])) if args else 0.0
    elif n == "skewy":
        m[1, 0] = math.tan(_angle_rad(args[0])) if args else 0.0
    elif n == "matrix" and len(args) >= 6:
        a, b, c, d, e, f = [_num(x) for x in args[:6]]
        m[:2, :] = [[a, c, e / DEFAULT_PX_PER_UNIT], [b, d, f / DEFAULT_PX_PER_UNIT]]
    return m


def transform_to_matrix(value: str | None, ctx: ValueContext | None = None) -> np.ndarray:
    """A CSS `transform` list as one 3x3 matrix (CSS orientation, y down, DataCut units)."""
    c = ctx or ValueContext()
    m = np.identity(3)
    for name, args in parse_transform_functions(value):
        m = m @ transform_function_matrix(name, args, c)
    return m


def css_matrix_to_manim(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CSS (y down) 3x3 affine -> Manim (y up): 2x2 linear part and translation."""
    f = np.diag([1.0, -1.0])
    lin = f @ m[:2, :2] @ f
    t = f @ m[:2, 2]
    return lin, t


def _decompose(m: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """2D unmatrix (CSS Transforms 1, 'decomposing a 2D matrix'): tx, ty, sx, sy, angle, skew."""
    a, b = m[0, 0], m[1, 0]
    c, d = m[0, 1], m[1, 1]
    tx, ty = m[0, 2], m[1, 2]
    sx = math.hypot(a, b)
    if sx > 1e-12:
        a, b = a / sx, b / sx
    skew = a * c + b * d
    c, d = c - a * skew, d - b * skew
    sy = math.hypot(c, d)
    if sy > 1e-12:
        c, d = c / sy, d / sy
        skew /= sy
    if a * d - b * c < 0:
        a, b, sx, skew = -a, -b, -sx, -skew
    angle = math.atan2(b, a)
    return tx, ty, sx, sy, angle, skew


def _recompose(tx, ty, sx, sy, angle, skew) -> np.ndarray:
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
    sk = np.array([[1, skew, 0], [0, 1, 0], [0, 0, 1.0]])
    sc = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1.0]])
    tr = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]])
    return tr @ rot @ sk @ sc


def _identity_args(name: str, args: list[Any]) -> list[Any]:
    n = name.lower()
    if n.startswith("scale"):
        return [Num(1.0) for _ in args]
    if n == "matrix":
        return [Num(1.0), Num(0.0), Num(0.0), Num(1.0), Num(0.0), Num(0.0)]
    return [Num(0.0, a.unit if isinstance(a, Num) else "") for a in args]


def blend_transforms(a: str, b: str, t: float, ctx: ValueContext | None = None) -> str:
    fa = parse_transform_functions(a)
    fb = parse_transform_functions(b)
    # `none` matches any list as the identity version of it
    if not fa and fb:
        fa = [(n, _identity_args(n, args)) for n, args in fb]
    if not fb and fa:
        fb = [(n, _identity_args(n, args)) for n, args in fa]
    if not fa and not fb:
        return "none"
    same = len(fa) == len(fb) and all(
        x[0] == y[0] and len(x[1]) == len(y[1]) for x, y in zip(fa, fb)
    )
    if same:
        parts = []
        for (n, xa), (_, xb) in zip(fa, fb):
            vals = []
            ok = True
            for p, q in zip(xa, xb):
                z = _blend_tokens(p, q, t, ctx)
                if z is None:
                    ok = False
                    break
                vals.append(serialize_token(z))
            if not ok:
                same = False
                break
            parts.append(f"{n}({', '.join(vals)})")
        if same:
            return " ".join(parts)
    c = ctx or ValueContext()
    da = _decompose(transform_to_matrix(a, c))
    db = _decompose(transform_to_matrix(b, c))
    da, db = list(da), list(db)
    # Rotate the short way round
    if abs(da[4] - db[4]) > math.pi:
        if da[4] > db[4]:
            da[4] -= 2 * math.pi
        else:
            db[4] -= 2 * math.pi
    mix = [_lerp(x, y, t) for x, y in zip(da, db)]
    m = _recompose(*mix)
    k = DEFAULT_PX_PER_UNIT
    return (
        f"matrix({_fmt_num(m[0, 0])}, {_fmt_num(m[1, 0])}, {_fmt_num(m[0, 1])}, "
        f"{_fmt_num(m[1, 1])}, {_fmt_num(m[0, 2] * k)}, {_fmt_num(m[1, 2] * k)})"
    )


# =====================================================================
# Public blending entry point
# =====================================================================

DISCRETE_PROPERTIES = frozenset({
    "display", "visibility", "position", "flex-direction", "flex-wrap", "justify-content",
    "align-items", "align-self", "overflow", "font-family", "font-style", "text-align",
    "border-style", "background-repeat", "background-size", "pointer-events", "cursor",
    "transition", "transition-property", "transition-duration", "transition-timing-function",
    "transition-delay", "animation", "animation-name", "animation-duration",
    "animation-timing-function", "animation-delay", "animation-iteration-count",
    "animation-direction", "animation-fill-mode", "animation-play-state", "content",
    "white-space", "text-transform", "grid-template-columns", "grid-template-rows",
})

_TRANSFORM_PROPS = frozenset({"transform"})
_SHADOW_PROPS = frozenset({"box-shadow", "text-shadow"})


def interpolate_css_value(
    prop: str | None,
    a: str,
    b: str,
    t: float,
    ctx: ValueContext | None = None,
) -> str | None:
    """
    Blend two computed values of `prop` at `t`, or None if they are discrete for each other.

    `t` may leave [0, 1] (overshooting easings); numbers then extrapolate.
    """
    if a is None or b is None:
        return None
    sa, sb = str(a).strip(), str(b).strip()
    if sa == sb:
        return sa
    p = (prop or "").lower()
    if p in DISCRETE_PROPERTIES:
        return None
    if p in _TRANSFORM_PROPS:
        return blend_transforms(sa, sb, t, ctx)
    if p in _SHADOW_PROPS:
        return blend_shadows(sa, sb, t)
    if p == "filter" or p == "backdrop-filter":
        fa = tokenize_value(sa) if sa.lower() != "none" else ()
        fb = tokenize_value(sb) if sb.lower() != "none" else ()
        la = [x for g in fa for x in g]
        lb = [x for g in fb for x in g]
        if not la and lb:
            la = [_filter_identity(x) for x in lb]
        if not lb and la:
            lb = [_filter_identity(x) for x in la]
        if len(la) == len(lb):
            out = []
            for x, y in zip(la, lb):
                if isinstance(x, Func) and isinstance(y, Func) and x.name == y.name and x.name == "drop-shadow":
                    xs = " ".join(serialize_token(q) for g in x.args for q in g)
                    ys = " ".join(serialize_token(q) for g in y.args for q in g)
                    bl = blend_shadows(xs, ys, t)
                    if bl is None:
                        return None
                    out.append(f"drop-shadow({bl})")
                    continue
                z = _blend_tokens(x, y, t, ctx)
                if z is None:
                    return None
                out.append(serialize_token(z))
            return " ".join(out) if out else "none"
        return None
    ga = tokenize_value(sa)
    gb = tokenize_value(sb)
    groups = _blend_groups(ga, gb, t, ctx)
    if groups is None:
        return None
    return serialize_groups(groups)


def _filter_identity(tok: Any) -> Any:
    if not isinstance(tok, Func):
        return tok
    n = tok.name
    if n in ("blur",):
        return Func(n, ((Num(0.0, "px"),),))
    if n in ("brightness", "contrast", "saturate", "opacity"):
        return Func(n, ((Num(1.0),),))
    if n in ("grayscale", "sepia", "invert"):
        return Func(n, ((Num(0.0),),))
    if n == "hue-rotate":
        return Func(n, ((Num(0.0, "deg"),),))
    if n == "drop-shadow":
        return Func(n, ((Num(0.0, "px"), Num(0.0, "px"), Num(0.0, "px"), Color((0.0, 0.0, 0.0, 0.0))),))
    return tok


def is_interpolable(prop: str | None, a: str, b: str) -> bool:
    try:
        return interpolate_css_value(prop, a, b, 0.5) is not None
    except Exception:
        return False
