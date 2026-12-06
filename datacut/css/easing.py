"""
CSS easing functions and time values as DataCut rate functions.

Every easing here maps progress in [0, 1] to eased progress, so each one can be passed as
`rate_func=` to any animation, not only to the CSS ones:

    self.play(FadeIn(card), rate_func=parse_easing("cubic-bezier(.2, .8, .2, 1)"))

Understood: the CSS keywords (`linear`, `ease`, `ease-in`, `ease-out`, `ease-in-out`,
`step-start`, `step-end`), `cubic-bezier()`, `steps()`, the piecewise `linear(...)` of CSS
Easing Level 2, a `spring(mass, stiffness, damping, velocity)` extension, and the name of any
rate function in `datacut.utils.rate_functions` (`smooth`, `there_and_back`, ...).
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Callable

RateFunc = Callable[[float], float]


# =====================================================================
# Time values
# =====================================================================

def parse_time(value: str | float | int | None, default: float = 0.0) -> float:
    """CSS `<time>` (`300ms`, `0.3s`, bare number = seconds) in seconds."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().lower()
    if not s:
        return default
    try:
        if s.endswith("ms"):
            return float(s[:-2]) / 1000.0
        if s.endswith("s"):
            return float(s[:-1])
        return float(s)
    except ValueError:
        return default


def is_time_token(token: str) -> bool:
    return bool(re.match(r"^[+-]?(\d+\.?\d*|\.\d+)(ms|s)$", token.strip().lower()))


# =====================================================================
# Easing primitives
# =====================================================================

def cubic_bezier(x1: float, y1: float, x2: float, y2: float) -> RateFunc:
    """The CSS `cubic-bezier(x1, y1, x2, y2)` timing function."""
    x1 = min(max(float(x1), 0.0), 1.0)
    x2 = min(max(float(x2), 0.0), 1.0)
    y1 = float(y1)
    y2 = float(y2)

    cx = 3.0 * x1
    bx = 3.0 * (x2 - x1) - cx
    ax = 1.0 - cx - bx
    cy = 3.0 * y1
    by = 3.0 * (y2 - y1) - cy
    ay = 1.0 - cy - by

    def sample_x(s: float) -> float:
        return ((ax * s + bx) * s + cx) * s

    def sample_y(s: float) -> float:
        return ((ay * s + by) * s + cy) * s

    def sample_dx(s: float) -> float:
        return (3.0 * ax * s + 2.0 * bx) * s + cx

    def solve_s(x: float) -> float:
        # Newton first, as browsers do, then bisection where the slope is too flat for it
        s = x
        for _ in range(8):
            err = sample_x(s) - x
            if abs(err) < 1e-7:
                return s
            d = sample_dx(s)
            if abs(d) < 1e-6:
                break
            s -= err / d
        lo, hi = 0.0, 1.0
        s = x
        for _ in range(40):
            v = sample_x(s)
            if abs(v - x) < 1e-7:
                break
            if v < x:
                lo = s
            else:
                hi = s
            s = 0.5 * (lo + hi)
        return s

    def ease(t: float) -> float:
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return sample_y(solve_s(t))

    ease.__name__ = f"cubic_bezier({x1}, {y1}, {x2}, {y2})"
    return ease


def steps(n: int, position: str = "jump-end") -> RateFunc:
    """The CSS `steps(n, <jump-term>)` timing function."""
    n = max(1, int(n))
    pos = position.strip().lower()
    if pos in ("start",):
        pos = "jump-start"
    elif pos in ("end",):
        pos = "jump-end"

    def ease(t: float) -> float:
        t = min(max(t, 0.0), 1.0)
        if pos == "jump-start":
            k = math.ceil(t * n)
            return min(1.0, k / n)
        if pos == "jump-none":
            if n == 1:
                return 0.0 if t < 1.0 else 1.0
            k = math.floor(t * n)
            return min(1.0, min(k, n - 1) / (n - 1)) if t < 1.0 else 1.0
        if pos == "jump-both":
            k = math.floor(t * n) + 1
            return min(1.0, k / (n + 1)) if t < 1.0 else 1.0
        k = math.floor(t * n)
        return min(1.0, k / n) if t < 1.0 else 1.0

    ease.__name__ = f"steps({n}, {pos})"
    return ease


def piecewise_linear(points: list[tuple[float, float]]) -> RateFunc:
    """CSS `linear(0, 0.25 75%, 1)`: output values at input positions, joined by lines."""
    pts = sorted(points, key=lambda p: p[0])

    def ease(t: float) -> float:
        if not pts:
            return t
        if t <= pts[0][0]:
            return pts[0][1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if t <= x1:
                if x1 - x0 < 1e-9:
                    return y1
                return y0 + (y1 - y0) * (t - x0) / (x1 - x0)
        return pts[-1][1]

    ease.__name__ = "linear(...)"
    return ease


def spring_easing(
    mass: float = 1.0,
    stiffness: float = 100.0,
    damping: float = 10.0,
    velocity: float = 0.0,
) -> RateFunc:
    """
    A damped spring from 0 to 1, stretched so the whole run fits the animation: `t = 1` is
    when it has settled to within 0.1% of its target. Overshoots when underdamped.
    """
    m = max(float(mass), 1e-4)
    k = max(float(stiffness), 1e-4)
    c = max(float(damping), 0.0)
    v0 = -float(velocity)
    w0 = math.sqrt(k / m)
    zeta = c / (2.0 * math.sqrt(k * m))

    def x(time: float) -> float:
        # Displacement from target, starting at -1 (i.e. at 0 heading to 1)
        x0 = -1.0
        if zeta < 1.0:
            wd = w0 * math.sqrt(1.0 - zeta * zeta)
            return math.exp(-zeta * w0 * time) * (
                x0 * math.cos(wd * time) + (zeta * w0 * x0 + v0) / wd * math.sin(wd * time)
            )
        if abs(zeta - 1.0) < 1e-9:
            return math.exp(-w0 * time) * (x0 + (v0 + w0 * x0) * time)
        r = math.sqrt(zeta * zeta - 1.0)
        r1 = -w0 * (zeta - r)
        r2 = -w0 * (zeta + r)
        c2 = (v0 - r1 * x0) / (r2 - r1)
        c1 = x0 - c2
        return c1 * math.exp(r1 * time) + c2 * math.exp(r2 * time)

    # Settling time: scan forward until it stays within tolerance
    dt = 1.0 / 240.0
    settle = 0.0
    t = 0.0
    last_out = 0.0
    while t < 20.0:
        if abs(x(t)) > 1e-3:
            last_out = t
        t += dt
        if t - last_out > 0.5:
            break
    settle = max(last_out, dt)

    def ease(p: float) -> float:
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return 1.0
        return 1.0 + x(p * settle)

    ease.__name__ = f"spring({m}, {k}, {c}, {velocity})"
    ease.settle_time = settle  # type: ignore[attr-defined]
    return ease


# =====================================================================
# Parsing
# =====================================================================

NAMED_EASINGS: dict[str, tuple[float, float, float, float]] = {
    "ease": (0.25, 0.1, 0.25, 1.0),
    "ease-in": (0.42, 0.0, 1.0, 1.0),
    "ease-out": (0.0, 0.0, 0.58, 1.0),
    "ease-in-out": (0.42, 0.0, 0.58, 1.0),
    # Popular UI curves, so a stylesheet can name them
    "ease-out-quint": (0.22, 1.0, 0.36, 1.0),
    "ease-out-expo": (0.16, 1.0, 0.3, 1.0),
    "ease-in-out-expo": (0.87, 0.0, 0.13, 1.0),
    "ease-out-back": (0.34, 1.56, 0.64, 1.0),
    "ease-in-back": (0.36, 0.0, 0.66, -0.56),
    "ease-in-out-back": (0.68, -0.6, 0.32, 1.6),
    "emphasized": (0.2, 0.0, 0.0, 1.0),
    "snappy": (0.2, 0.9, 0.1, 1.0),
}

EASING_KEYWORDS = frozenset({
    "linear", "step-start", "step-end", *NAMED_EASINGS.keys(),
})


def _linear(t: float) -> float:
    return min(max(t, 0.0), 1.0)


def is_easing_token(token: str) -> bool:
    low = token.strip().lower()
    if low in EASING_KEYWORDS:
        return True
    return bool(re.match(r"^(cubic-bezier|steps|linear|spring)\(", low))


@lru_cache(maxsize=256)
def _parse_easing_cached(value: str) -> RateFunc:
    s = value.strip()
    low = s.lower()
    if low in ("", "linear"):
        return _linear
    if low in NAMED_EASINGS:
        return cubic_bezier(*NAMED_EASINGS[low])
    if low == "step-start":
        return steps(1, "jump-start")
    if low == "step-end":
        return steps(1, "jump-end")
    m = re.match(r"^([a-z-]+)\((.*)\)$", low, flags=re.DOTALL)
    if m:
        fn, args_str = m.group(1), m.group(2)
        args = [a.strip() for a in args_str.split(",") if a.strip()]
        if fn == "cubic-bezier" and len(args) == 4:
            return cubic_bezier(*[float(a) for a in args])
        if fn == "steps" and args:
            return steps(int(float(args[0])), args[1] if len(args) > 1 else "jump-end")
        if fn == "spring":
            nums = [float(a) for a in args]
            return spring_easing(*nums)
        if fn == "linear":
            pts: list[tuple[float, float]] = []
            raw: list[tuple[float, list[float]]] = []
            for a in args:
                toks = a.split()
                val = float(toks[0])
                poss = [float(t[:-1]) / 100.0 for t in toks[1:] if t.endswith("%")]
                raw.append((val, poss))
            # Positions left out are spread evenly between the ones given (CSS Easing 2)
            n = len(raw)
            xs: list[float | None] = []
            for i, (val, poss) in enumerate(raw):
                if poss:
                    xs.append(poss[0])
                else:
                    xs.append(0.0 if i == 0 else (1.0 if i == n - 1 else None))
            i = 0
            while i < n:
                if xs[i] is None:
                    j = i
                    while xs[j] is None:
                        j += 1
                    x0 = xs[i - 1]
                    x1 = xs[j]
                    for k in range(i, j):
                        xs[k] = x0 + (x1 - x0) * (k - i + 1) / (j - i + 1)
                    i = j
                i += 1
            for (val, poss), x in zip(raw, xs):
                pts.append((float(x), val))
                for extra in poss[1:]:
                    pts.append((extra, val))
            return piecewise_linear(pts)
    # Any DataCut rate function by name, dashes or underscores
    from datacut.utils import rate_functions as rf
    fn_name = low.replace("-", "_")
    func = getattr(rf, fn_name, None)
    if callable(func):
        return func
    return cubic_bezier(*NAMED_EASINGS["ease"])


def parse_easing(value: str | RateFunc | None, default: str = "ease") -> RateFunc:
    """A CSS `<easing-function>` (or DataCut rate function / name) as a rate function."""
    if value is None:
        return _parse_easing_cached(default)
    if callable(value):
        return value
    return _parse_easing_cached(str(value))
