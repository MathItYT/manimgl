"""
W3C CSS Gradients (`linear-gradient`, `radial-gradient`, `conic-gradient`) and
`background-image` (`url(...)`) support for DataCut, DataCut CSS, Layouts, and `SVGMobject`.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence, TYPE_CHECKING

import numpy as np

from datacut.utils.color import color_to_rgba

if TYPE_CHECKING:
    from datacut.typing import Angle
    from datacut.mobject.mobject import Mobject
    from datacut.mobject.types.vectorized_mobject import VMobject


# =====================================================================
# W3C CSS Color parsing (hex, rgb/rgba, hsl/hsla, named CSS + Manim colors)
# =====================================================================

_CSS_EXTRA_COLORS: dict[str, str] = {
    "transparent": "#00000000",
    "rebeccapurple": "#663399",
    "crimson": "#dc143c",
    "coral": "#ff7f50",
    "tomato": "#ff6347",
    "salmon": "#fa8072",
    "turquoise": "#40e0d0",
    "indigo": "#4b0082",
    "violet": "#ee82ee",
    "slate": "#708090",
    "slategray": "#708090",
    "darkslategray": "#2f4f4f",
    "midnightblue": "#191970",
    "dodgerblue": "#1e90ff",
    "deepskyblue": "#00bfff",
    "springgreen": "#00ff7f",
    "limegreen": "#32cd32",
    "forestgreen": "#228b22",
    "goldenrod": "#daa520",
    "hotpink": "#ff69b4",
    "deeppink": "#ff1493",
    "orchid": "#da70d6",
    "plum": "#dda0dd",
    "khaki": "#f0e68c",
    "lavender": "#e6e6fa",
    "ivory": "#fffff0",
    "beige": "#f5f5dc",
    "wheat": "#f5deb3",
    "chocolate": "#d2691e",
    "sienna": "#a0522d",
    "navy": "#000080",
    "olive": "#808000",
    "silver": "#c0c0c0",
    "aqua": "#00ffff",
    "cyan": "#00ffff",
    "fuchsia": "#ff00ff",
    "magenta": "#ff00ff",
    "lime": "#00ff00",
    "teal": "#008080",
    "maroon": "#800000",
    "purple": "#800080",
    "gray": "#808080",
    "grey": "#808080",
}


def _hsl_to_rgb(h_deg: float, s: float, l: float) -> tuple[float, float, float]:
    h = (h_deg % 360.0) / 360.0
    s = max(0.0, min(1.0, s))
    l = max(0.0, min(1.0, l))
    if s == 0.0:
        return (l, l, l)
    q = l * (1.0 + s) if l < 0.5 else l + s - l * s
    p = 2.0 * l - q

    def _hue(t: float) -> float:
        t = t % 1.0
        if t < 1.0 / 6.0:
            return p + (q - p) * 6.0 * t
        if t < 0.5:
            return q
        if t < 2.0 / 3.0:
            return p + (q - p) * (2.0 / 3.0 - t) * 6.0
        return p

    return (_hue(h + 1.0 / 3.0), _hue(h), _hue(h - 1.0 / 3.0))


def parse_css_color(value: str | Sequence[float] | np.ndarray) -> np.ndarray:
    """Parse a W3C CSS color string (hex, rgb/rgba, hsl/hsla, named) into float64 RGBA [0..1].

    Anything that is not a color comes back white, see parse_css_color_strict for None.
    """
    rgba = parse_css_color_strict(value)
    if rgba is None:
        return np.array([1.0, 1.0, 1.0, 1.0], dtype=float)
    return rgba


def _named_color(name: str) -> np.ndarray | None:
    """
    A CSS named color, or a Manim color constant, as RGBA. Lowercase names are CSS's
    (`red` is #FF0000); names written like constants (`RED`, `BLUE_E`) are Manim's.
    """
    raw = name.strip()
    low = raw.lower()
    if low in _CSS_EXTRA_COLORS:
        return parse_css_color_strict(_CSS_EXTRA_COLORS[low])
    if not re.match(r"^[a-z_][a-z0-9_]*$", low):
        return None

    def _manim() -> np.ndarray | None:
        try:
            import datacut.constants as _consts
            val = getattr(_consts, raw.upper(), None)
            if isinstance(val, str) and val.startswith("#"):
                return parse_css_color_strict(val)
        except Exception:
            pass
        return None

    def _web() -> np.ndarray | None:
        try:
            from colour import Color as _Colour
            rgb = _Colour(low).get_rgb()
            return np.array([rgb[0], rgb[1], rgb[2], 1.0], dtype=float)
        except Exception:
            return None

    looks_like_constant = raw != low or "_" in raw
    order = (_manim, _web) if looks_like_constant else (_web, _manim)
    for fn in order:
        rgba = fn()
        if rgba is not None:
            return rgba
    return None


def parse_css_color_strict(value: str | Sequence[float] | np.ndarray) -> np.ndarray | None:
    """Like parse_css_color, but None for anything that is not a color."""
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=float)
        if arr.size == 3:
            return np.array([arr[0], arr[1], arr[2], 1.0], dtype=float)
        return arr[:4].astype(float)

    s = str(value).strip()
    low = s.lower()
    if low == "transparent":
        return np.array([0.0, 0.0, 0.0, 0.0], dtype=float)
    if low in _CSS_EXTRA_COLORS:
        s = _CSS_EXTRA_COLORS[low]
        low = s.lower()

    # Hex: #rgb, #rgba, #rrggbb, #rrggbbaa
    if low.startswith("#"):
        h = low[1:]
        if len(h) == 3:
            r, g, b = (int(c * 2, 16) / 255.0 for c in h)
            return np.array([r, g, b, 1.0], dtype=float)
        if len(h) == 4:
            r, g, b, a = (int(c * 2, 16) / 255.0 for c in h)
            return np.array([r, g, b, a], dtype=float)
        if len(h) == 6:
            return np.array([
                int(h[0:2], 16) / 255.0,
                int(h[2:4], 16) / 255.0,
                int(h[4:6], 16) / 255.0,
                1.0,
            ], dtype=float)
        if len(h) == 8:
            return np.array([
                int(h[0:2], 16) / 255.0,
                int(h[2:4], 16) / 255.0,
                int(h[4:6], 16) / 255.0,
                int(h[6:8], 16) / 255.0,
            ], dtype=float)

    # rgb(...) / rgba(...)
    m = re.match(r"^rgba?\((.+)\)$", low)
    if m:
        body = m.group(1).replace("/", ",")
        parts = [p for p in re.split(r"[\s,]+", body.strip()) if p]
        if len(parts) >= 3:
            def _ch(tok: str) -> float:
                if tok.endswith("%"):
                    return max(0.0, min(1.0, float(tok[:-1]) / 100.0))
                return max(0.0, min(1.0, float(tok) / 255.0))

            r, g, b = _ch(parts[0]), _ch(parts[1]), _ch(parts[2])
            a = 1.0
            if len(parts) >= 4:
                a_tok = parts[3]
                a = float(a_tok[:-1]) / 100.0 if a_tok.endswith("%") else float(a_tok)
            return np.array([r, g, b, max(0.0, min(1.0, a))], dtype=float)

    # hsl(...) / hsla(...)
    m = re.match(r"^hsla?\((.+)\)$", low)
    if m:
        body = m.group(1).replace("/", ",")
        parts = [p for p in re.split(r"[\s,]+", body.strip()) if p]
        if len(parts) >= 3:
            h = _parse_angle_deg(parts[0], default=0.0)
            sat = float(parts[1].rstrip("%")) / 100.0
            lit = float(parts[2].rstrip("%")) / 100.0
            r, g, b = _hsl_to_rgb(h, sat, lit)
            a = 1.0
            if len(parts) >= 4:
                a_tok = parts[3]
                a = float(a_tok[:-1]) / 100.0 if a_tok.endswith("%") else float(a_tok)
            return np.array([r, g, b, max(0.0, min(1.0, a))], dtype=float)

    if low.startswith("#"):
        return None
    if re.match(r"^[a-z]+\(", low):
        return None
    return _named_color(s)


def _parse_angle_deg(token: str, default: float = 180.0) -> float:
    t = token.strip().lower()
    if t.endswith("deg"):
        return float(t[:-3])
    if t.endswith("rad"):
        return math.degrees(float(t[:-3]))
    if t.endswith("turn"):
        return float(t[:-4]) * 360.0
    if t.endswith("grad"):
        return float(t[:-4]) * 0.9
    try:
        return float(t)
    except ValueError:
        return default


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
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
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


# =====================================================================
# Gradient data models (W3C CSS Images Level 3/4)
# =====================================================================

@dataclass
class ColorStop:
    color: np.ndarray  # float64 RGBA [0..1]
    position: float | None = None  # normalized 0..1 (may exceed for repeating)

    def __init__(self, color: str | Sequence[float] | np.ndarray, position: float | None = None):
        self.color = parse_css_color(color)
        self.position = float(position) if position is not None else None


def _normalize_stops(stops: Sequence[ColorStop]) -> tuple[np.ndarray, np.ndarray]:
    """
    Resolve omitted stop positions per W3C CSS Images 3 §3.4.3 and return
    `(positions: (N,), colors: (N, 4))`.
    """
    if not stops:
        return np.array([0.0, 1.0]), np.array([[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    n = len(stops)
    pos = [s.position for s in stops]
    if pos[0] is None:
        pos[0] = 0.0
    if pos[-1] is None:
        pos[-1] = 1.0
    # Fill runs of None linearly
    i = 0
    while i < n:
        if pos[i] is None:
            start = i - 1
            j = i
            while j < n and pos[j] is None:
                j += 1
            p0 = pos[start]
            p1 = pos[j]
            span = j - start
            for k in range(1, span):
                pos[start + k] = p0 + (p1 - p0) * (k / span)
            i = j
        else:
            i += 1
    # Enforce monotonic non-decreasing per W3C spec
    for i in range(1, n):
        if pos[i] < pos[i - 1]:
            pos[i] = pos[i - 1]
    positions = np.asarray(pos, dtype=float)
    colors = np.asarray([s.color for s in stops], dtype=float)
    return positions, colors


def _sample_stops(t: np.ndarray, positions: np.ndarray, colors: np.ndarray, repeating: bool = False) -> np.ndarray:
    """Vectorized RGBA evaluation of `t` (any shape) against normalized stops."""
    flat = np.asarray(t, dtype=float).ravel()
    if repeating and len(positions) >= 2:
        p0, p1 = float(positions[0]), float(positions[-1])
        period = p1 - p0
        if period > 1e-6:
            flat = p0 + np.mod(flat - p0, period)
    out = np.empty((flat.size, 4), dtype=float)
    for ch in range(4):
        out[:, ch] = np.interp(flat, positions, colors[:, ch])
    return out.reshape(np.shape(t) + (4,))


class Gradient:
    """Base class for W3C-compatible CSS / SVG gradients (rendered on GPU via `ShaderFill`)."""

    def evaluate_uv(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        Evaluate RGBA values for normalized coordinates u in [0, 1] (left -> right)
        and v in [0, 1] (top -> bottom, CSS convention).
        """
        raise NotImplementedError


class LinearGradient(Gradient):
    """
    W3C `linear-gradient(angle, stop1, stop2, ...)`.

    CSS angle convention: 0deg = bottom-to-top (`to top`), 90deg = left-to-right (`to right`),
    180deg = top-to-bottom (`to bottom`, default).
    """

    def __init__(
        self,
        stops: Sequence[ColorStop | str | tuple[str, float]],
        angle: Angle = 180.0,
        repeating: bool = False,
    ):
        self.angle = float(angle)
        self.repeating = bool(repeating)
        self.stops = [
            s if isinstance(s, ColorStop)
            else (ColorStop(s[0], s[1]) if isinstance(s, tuple) else ColorStop(s))
            for s in stops
        ]
        self._positions, self._colors = _normalize_stops(self.stops)

    def evaluate_uv(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        # In CSS UV (u right, v down): 0deg points UP (0, -1), 90deg points RIGHT (1, 0)
        rad = math.radians(self.angle)
        dx = math.sin(rad)
        dy = -math.cos(rad)
        # Project centered coords (u-0.5, v-0.5) onto gradient line spanning the box corners
        length = abs(dx) + abs(dy)
        if length < 1e-8:
            t = np.zeros_like(u, dtype=float)
        else:
            t = ((u - 0.5) * dx + (v - 0.5) * dy) / length + 0.5
        return _sample_stops(t, self._positions, self._colors, self.repeating)


class RadialGradient(Gradient):
    """
    W3C `radial-gradient([circle|ellipse] [at x y], stop1, stop2, ...)`.
    """

    def __init__(
        self,
        stops: Sequence[ColorStop | str | tuple[str, float]],
        shape: str = "ellipse",
        center: tuple[float, float] = (0.5, 0.5),
        radius: tuple[float, float] | None = None,
        repeating: bool = False,
    ):
        self.shape = str(shape).lower()
        self.center = (float(center[0]), float(center[1]))
        self.radius = radius
        self.repeating = bool(repeating)
        self.stops = [
            s if isinstance(s, ColorStop)
            else (ColorStop(s[0], s[1]) if isinstance(s, tuple) else ColorStop(s))
            for s in stops
        ]
        self._positions, self._colors = _normalize_stops(self.stops)

    def evaluate_uv(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        cx, cy = self.center
        if self.radius is not None:
            rx, ry = max(float(self.radius[0]), 1e-6), max(float(self.radius[1]), 1e-6)
        else:
            # Default farthest-corner radius
            dx_max = max(cx, 1.0 - cx)
            dy_max = max(cy, 1.0 - cy)
            if self.shape == "circle":
                r = math.hypot(dx_max, dy_max)
                rx = ry = max(r, 1e-6)
            else:
                rx = max(dx_max * math.sqrt(2.0), 1e-6)
                ry = max(dy_max * math.sqrt(2.0), 1e-6)
        t = np.sqrt(((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2)
        return _sample_stops(t, self._positions, self._colors, self.repeating)


class ConicGradient(Gradient):
    """
    W3C `conic-gradient([from angle] [at x y], stop1, stop2, ...)`.
    """

    def __init__(
        self,
        stops: Sequence[ColorStop | str | tuple[str, float]],
        from_angle: Angle = 0.0,
        center: tuple[float, float] = (0.5, 0.5),
        repeating: bool = False,
    ):
        self.from_angle = float(from_angle)
        self.center = (float(center[0]), float(center[1]))
        self.repeating = bool(repeating)
        self.stops = [
            s if isinstance(s, ColorStop)
            else (ColorStop(s[0], s[1]) if isinstance(s, tuple) else ColorStop(s))
            for s in stops
        ]
        self._positions, self._colors = _normalize_stops(self.stops)

    def evaluate_uv(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        cx, cy = self.center
        # 0deg is UP (0, -1), increasing clockwise
        ang = np.degrees(np.arctan2(u - cx, -(v - cy)))
        ang = (ang - self.from_angle) % 360.0
        t = ang / 360.0
        return _sample_stops(t, self._positions, self._colors, self.repeating)


@dataclass
class BackgroundImage:
    """Represents a CSS `background-image: url(...)` with size/position/repeat options."""
    source: str
    size: str = "cover"          # cover | contain | stretch | auto
    position: tuple[float, float] = (0.5, 0.5)
    repeat: str = "no-repeat"    # no-repeat | repeat | repeat-x | repeat-y
    opacity: float = 1.0


# =====================================================================
# CSS Gradient & url() Parsers
# =====================================================================

_DIRECTION_ANGLES: dict[str, float] = {
    "to top": 0.0,
    "to top right": 45.0,
    "to right top": 45.0,
    "to right": 90.0,
    "to bottom right": 135.0,
    "to right bottom": 135.0,
    "to bottom": 180.0,
    "to bottom left": 225.0,
    "to left bottom": 225.0,
    "to left": 270.0,
    "to top left": 315.0,
    "to left top": 315.0,
}


def _parse_position_pair(text: str) -> tuple[float, float]:
    pos_map = {"left": 0.0, "center": 0.5, "right": 1.0, "top": 0.0, "bottom": 1.0}
    tokens = text.strip().lower().split()
    if not tokens:
        return (0.5, 0.5)

    def _val(tok: str) -> float:
        if tok in pos_map:
            return pos_map[tok]
        if tok.endswith("%"):
            return float(tok[:-1]) / 100.0
        try:
            return float(tok)
        except ValueError:
            return 0.5

    if len(tokens) == 1:
        t = tokens[0]
        if t in ("top", "bottom"):
            return (0.5, pos_map[t])
        return (_val(t), 0.5)
    return (_val(tokens[0]), _val(tokens[1]))


def _parse_stop_token(token: str, is_angle_stop: bool = False) -> ColorStop:
    # Split off trailing position(s) without breaking rgb(...) / hsl(...)
    depth = 0
    parts: list[str] = []
    cur: list[str] = []
    for ch in token.strip():
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch.isspace() and depth == 0:
            if cur:
                parts.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))

    color_str = parts[0]
    pos: float | None = None
    if len(parts) >= 2:
        p = parts[1].strip().lower()
        if p.endswith("%"):
            pos = float(p[:-1]) / 100.0
        elif is_angle_stop and any(p.endswith(u) for u in ("deg", "rad", "turn", "grad")):
            pos = _parse_angle_deg(p) / 360.0
        else:
            try:
                pos = float(p)
            except ValueError:
                pos = None
    return ColorStop(color_str, pos)


def parse_gradient(value: str) -> Gradient | None:
    """Parse any W3C CSS gradient function string into a `Gradient` instance."""
    s = value.strip()
    m = re.match(
        r"^(repeating-)?(linear|radial|conic)-gradient\((.+)\)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return None
    repeating = bool(m.group(1))
    kind = m.group(2).lower()
    args = _split_top_level_commas(m.group(3))
    if not args:
        return None

    if kind == "linear":
        angle = 180.0
        first = args[0].strip().lower()
        stop_args = args
        if first in _DIRECTION_ANGLES:
            angle = _DIRECTION_ANGLES[first]
            stop_args = args[1:]
        elif re.match(r"^[+-]?[\d.]+(deg|rad|turn|grad)$", first):
            angle = _parse_angle_deg(first)
            stop_args = args[1:]
        stops = [_parse_stop_token(a) for a in stop_args]
        return LinearGradient(stops=stops, angle=angle, repeating=repeating)

    if kind == "radial":
        shape = "ellipse"
        center = (0.5, 0.5)
        first = args[0].strip().lower()
        stop_args = args
        if any(kw in first for kw in ("circle", "ellipse", "at ", "closest-", "farthest-")):
            if "circle" in first:
                shape = "circle"
            if "at " in first:
                at_part = first.split("at ", 1)[1]
                center = _parse_position_pair(at_part)
            stop_args = args[1:]
        stops = [_parse_stop_token(a) for a in stop_args]
        return RadialGradient(stops=stops, shape=shape, center=center, repeating=repeating)

    if kind == "conic":
        from_angle = 0.0
        center = (0.5, 0.5)
        first = args[0].strip().lower()
        stop_args = args
        if first.startswith("from ") or "at " in first:
            rem = first
            if rem.startswith("from "):
                rem = rem[5:].strip()
                parts = rem.split("at ", 1)
                from_angle = _parse_angle_deg(parts[0].strip())
                if len(parts) == 2:
                    center = _parse_position_pair(parts[1])
            elif "at " in rem:
                center = _parse_position_pair(rem.split("at ", 1)[1])
            stop_args = args[1:]
        stops = [_parse_stop_token(a, is_angle_stop=True) for a in stop_args]
        return ConicGradient(stops=stops, from_angle=from_angle, center=center, repeating=repeating)

    return None


def parse_background_image(value: str) -> BackgroundImage | None:
    """Parse a CSS `url(...)` value into a `BackgroundImage`."""
    m = re.match(r"""^url\(\s*(['"]?)(.+?)\1\s*\)$""", value.strip(), flags=re.IGNORECASE)
    if not m:
        return None
    return BackgroundImage(source=m.group(2).strip())


# =====================================================================
# Applying Gradients & Background Images to Manim Mobjects / VMobjects (GPU Shader)
# =====================================================================

def apply_gradient_to_vmobject(
    vmob: VMobject,
    gradient: Gradient | str,
    opacity: float = 1.0,
    _svg_y_down: bool = False,
) -> VMobject:
    """
    Apply a `Gradient` (or W3C CSS gradient string) to a `VMobject` using the
    GPU-accelerated WGSL `ShaderFill` pass (no CPU Pillow rasterization).
    """
    from datacut.css.shader_fill import ShaderFill, _capture_uv_frame

    grad = parse_gradient(gradient) if isinstance(gradient, str) else gradient
    if grad is None:
        return vmob
    # Ensure the shape renders an opaque stencil fill for the shader pass
    if hasattr(vmob, "has_fill") and not vmob.has_fill():
        vmob.set_fill(color="#FFFFFF", opacity=1.0)
    if hasattr(vmob, "add_vfx"):
        uv_frame = _capture_uv_frame(vmob, y_down=_svg_y_down)
        vmob.add_vfx(ShaderFill(grad, opacity=opacity, uv_frame=uv_frame))
    return vmob


def apply_image_fill_to_vmobject(
    vmob: VMobject,
    image: BackgroundImage | str,
    size: str = "cover",
    position: tuple[float, float] = (0.5, 0.5),
    repeat: str = "no-repeat",
    opacity: float = 1.0,
    _svg_y_down: bool = False,
) -> VMobject:
    """
    Apply a CSS `background-image` (`url(...)` or file path) to a `VMobject` using
    the GPU-accelerated WGSL `ShaderFill` pass.
    """
    from datacut.css.shader_fill import ShaderFill, _capture_uv_frame

    if isinstance(image, BackgroundImage):
        bg = image
    else:
        parsed = parse_background_image(str(image))
        bg = parsed if parsed is not None else BackgroundImage(source=str(image))
        bg.size = size
        bg.position = position
        bg.repeat = repeat
        bg.opacity = opacity

    if hasattr(vmob, "has_fill") and not vmob.has_fill():
        vmob.set_fill(color="#FFFFFF", opacity=1.0)
    if hasattr(vmob, "add_vfx"):
        uv_frame = _capture_uv_frame(vmob, y_down=_svg_y_down)
        vmob.add_vfx(ShaderFill(bg, opacity=opacity, uv_frame=uv_frame))
    return vmob
