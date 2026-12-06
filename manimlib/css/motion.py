"""
CSS motion for Manim: transitions, `@keyframes` animations, FLIP layout transitions and
`:hover` / `:active` interaction, all as ordinary Manim `Animation`s.

    sheet = '''
        .card { background: #1e293b; border-radius: 16px; transition: transform .25s ease-out-back,
                background-color .2s; }
        .card.active { background: #6366f1; transform: translateY(-8px) scale(1.04); }
        @keyframes rise { from { opacity: 0; transform: translateY(24px) } }
        .item { animation: rise .5s ease-out both; animation-delay: calc(var(--i) * 60ms); }
    '''
    apply_css(ui, sheet)
    self.play(css_animations(ui))                       # every `animation:` in the tree
    self.play(transition_class(card, add="active"))      # honors the `transition:` above
    self.play(LayoutTransition(row, lambda: row.add_child(new_card)))  # FLIP

Transitions and keyframes work the way a browser does: the values a node has are blended
property by property (typed: lengths, colors, transform lists, shadows, gradients) and the
tree is styled again every frame, so layout follows along (animate `gap`, `padding`,
`width`... and siblings move). Discrete properties (`display`, `flex-direction`, a new
child) jump; `LayoutTransition` animates those by blending snapshots instead.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence, TYPE_CHECKING

import numpy as np

from manimlib.animation.animation import Animation
from manimlib.css import engine as _css
from manimlib.css.easing import is_easing_token, is_time_token, parse_easing, parse_time
from manimlib.css.parser import Declaration, Keyframes, parse_declarations, parse_stylesheet
from manimlib.css.values import ValueContext, interpolate_css_value
from manimlib.utils.rate_functions import linear

if TYPE_CHECKING:
    from manimlib.mobject.mobject import Mobject


# =====================================================================
# Parsing `transition` and `animation`
# =====================================================================

@dataclass
class TransitionSpec:
    prop: str
    duration: float = 0.0
    easing: str = "ease"
    delay: float = 0.0


@dataclass
class AnimationSpec:
    name: str
    duration: float = 0.0
    easing: str = "ease"
    delay: float = 0.0
    iterations: float = 1.0
    direction: str = "normal"
    fill_mode: str = "none"
    play_state: str = "running"


def _split_commas(value: str) -> list[str]:
    from manimlib.css.parser import _split_top_level
    return _split_top_level(value, ",")


def _split_spaces(value: str) -> list[str]:
    from manimlib.css.values import _split_level
    return _split_level(value, " \t\n")


def parse_transition(style: dict[str, str]) -> list[TransitionSpec] | None:
    """The `transition` of a computed style (shorthand and longhands), or None if unset."""
    specs: list[TransitionSpec] = []
    raw = style.get("transition")
    if raw and raw.strip().lower() != "none":
        for item in _split_commas(raw):
            spec = TransitionSpec(prop="all")
            times: list[float] = []
            for tok in _split_spaces(item):
                if is_time_token(tok):
                    times.append(parse_time(tok))
                elif is_easing_token(tok):
                    spec.easing = tok
                elif tok.lower() not in ("normal", "allow-discrete"):
                    spec.prop = tok.lower()
            if times:
                spec.duration = times[0]
            if len(times) > 1:
                spec.delay = times[1]
            specs.append(spec)
    elif raw and raw.strip().lower() == "none":
        return []
    longhands = {k: style.get(f"transition-{k}") for k in ("property", "duration", "timing-function", "delay")}
    if any(longhands.values()):
        props = [p.strip().lower() for p in _split_commas(longhands["property"] or "all")]
        durs = [parse_time(x) for x in _split_commas(longhands["duration"] or "0s")]
        eases = _split_commas(longhands["timing-function"] or "ease")
        delays = [parse_time(x) for x in _split_commas(longhands["delay"] or "0s")]
        if not specs:
            specs = [TransitionSpec(prop=p) for p in props]
        for i, s in enumerate(specs):
            if longhands["property"]:
                s.prop = props[i % len(props)]
            if longhands["duration"]:
                s.duration = durs[i % len(durs)]
            if longhands["timing-function"]:
                s.easing = eases[i % len(eases)]
            if longhands["delay"]:
                s.delay = delays[i % len(delays)]
    if not specs and raw is None and not any(longhands.values()):
        return None
    return specs


_DIRECTIONS = {"normal", "reverse", "alternate", "alternate-reverse"}
_FILL_MODES = {"none", "forwards", "backwards", "both"}
_PLAY_STATES = {"running", "paused"}


def parse_animation(style: dict[str, str]) -> list[AnimationSpec]:
    """The `animation` of a computed style (shorthand and longhands)."""
    specs: list[AnimationSpec] = []
    raw = style.get("animation")
    if raw and raw.strip().lower() != "none":
        for item in _split_commas(raw):
            spec = AnimationSpec(name="")
            times: list[float] = []
            for tok in _split_spaces(item):
                low = tok.lower()
                if is_time_token(tok):
                    times.append(parse_time(tok))
                elif is_easing_token(tok):
                    spec.easing = tok
                elif low == "infinite":
                    spec.iterations = math.inf
                elif re.match(r"^\d+(\.\d+)?$", low):
                    spec.iterations = float(low)
                elif low in _DIRECTIONS:
                    spec.direction = low
                elif low in _FILL_MODES:
                    spec.fill_mode = low
                elif low in _PLAY_STATES:
                    spec.play_state = low
                elif low != "none":
                    spec.name = tok
            if times:
                spec.duration = times[0]
            if len(times) > 1:
                spec.delay = times[1]
            if spec.name:
                specs.append(spec)
    keys = ("name", "duration", "timing-function", "delay", "iteration-count", "direction", "fill-mode", "play-state")
    lh = {k: style.get(f"animation-{k}") for k in keys}
    if any(lh.values()):
        names = [n.strip() for n in _split_commas(lh["name"])] if lh["name"] else [s.name for s in specs]
        names = [n for n in names if n and n.lower() != "none"]
        if not specs:
            specs = [AnimationSpec(name=n) for n in names]
        for i, s in enumerate(specs):
            def pick(k: str) -> str | None:
                v = lh[k]
                if not v:
                    return None
                parts = _split_commas(v)
                return parts[i % len(parts)].strip()
            if pick("name"):
                s.name = pick("name")  # type: ignore[assignment]
            if pick("duration"):
                s.duration = parse_time(pick("duration"))
            if pick("timing-function"):
                s.easing = pick("timing-function")  # type: ignore[assignment]
            if pick("delay"):
                s.delay = parse_time(_eval_time_calc(pick("delay")))
            ic = pick("iteration-count")
            if ic:
                s.iterations = math.inf if ic.lower() == "infinite" else float(ic)
            if pick("direction"):
                s.direction = pick("direction").lower()  # type: ignore[union-attr]
            if pick("fill-mode"):
                s.fill_mode = pick("fill-mode").lower()  # type: ignore[union-attr]
            if pick("play-state"):
                s.play_state = pick("play-state").lower()  # type: ignore[union-attr]
    return specs


def _eval_time_calc(value: str) -> str:
    """`calc(3 * 60ms)` -> `0.18s` (times inside calc, for staggered delays)."""
    v = value.strip()
    if not v.lower().startswith("calc("):
        return v
    expr = v[5:-1]
    expr = re.sub(r"([\d.]+)ms", lambda m: str(float(m.group(1)) / 1000.0), expr)
    expr = re.sub(r"([\d.]+)s\b", lambda m: m.group(1), expr)
    if not re.match(r"^[\d\s.+\-*/()eE]+$", expr):
        return "0s"
    try:
        return f"{float(eval(expr, {'__builtins__': {}}, {}))}s"
    except Exception:
        return "0s"


# =====================================================================
# Property families & initial values
# =====================================================================

_SHORTHAND_FAMILIES = {
    "background": ("background-color", "background-image", "background-position", "background-size", "background"),
    "border": ("border-color", "border-width", "border-radius", "border-style"),
    "border-radius": ("border-radius", "border-top-left-radius", "border-top-right-radius",
                      "border-bottom-right-radius", "border-bottom-left-radius"),
    "padding": ("padding-top", "padding-right", "padding-bottom", "padding-left"),
    "margin": ("margin-top", "margin-right", "margin-bottom", "margin-left"),
    "gap": ("row-gap", "column-gap", "gap"),
    "inset": ("top", "right", "bottom", "left"),
    "font": ("font-size", "font-weight", "letter-spacing", "line-height"),
    "transform": ("transform", "translate", "rotate", "scale", "transform-origin"),
    "fill": ("fill", "fill-opacity"),
    "stroke": ("stroke", "stroke-width", "stroke-opacity"),
}

INITIAL_VALUES: dict[str, str] = {
    "opacity": "1",
    "transform": "none",
    "translate": "0px 0px",
    "rotate": "0deg",
    "scale": "1",
    "box-shadow": "none",
    "text-shadow": "none",
    "filter": "none",
    "backdrop-filter": "none",
    "background-color": "transparent",
    "border-color": "transparent",
    "border-width": "0px",
    "border-radius": "0px",
    "fill": "transparent",
    "stroke": "transparent",
    "stroke-width": "0",
    "fill-opacity": "1",
    "stroke-opacity": "1",
    "letter-spacing": "0px",
    "row-gap": "0px",
    "column-gap": "0px",
    "flex-grow": "0",
    "padding-top": "0px", "padding-right": "0px", "padding-bottom": "0px", "padding-left": "0px",
    "margin-top": "0px", "margin-right": "0px", "margin-bottom": "0px", "margin-left": "0px",
    "top": "0px", "right": "0px", "bottom": "0px", "left": "0px",
}

# Properties whose change moves other boxes: animating them lays ancestors out each frame
LAYOUT_PROPERTIES = frozenset({
    "width", "height", "min-width", "min-height", "max-width", "max-height", "row-gap",
    "column-gap", "gap", "padding-top", "padding-right", "padding-bottom", "padding-left",
    "margin-top", "margin-right", "margin-bottom", "margin-left", "font-size",
    "letter-spacing", "flex-grow", "flex-shrink", "flex-basis", "top", "right", "bottom",
    "left", "display", "border-width", "grid-template-columns", "position",
})


def _spec_covers(spec_prop: str, prop: str) -> bool:
    if spec_prop in ("all", prop):
        return True
    return prop in _SHORTHAND_FAMILIES.get(spec_prop, ())


def _value_ctx(node: Mobject) -> ValueContext:
    vp = getattr(node, "_css_viewport", _css.DEFAULT_VIEWPORT)
    return ValueContext(parent_size=vp[0], viewport=vp)


def _blend(prop: str, a: str, b: str, t: float, ctx: ValueContext) -> str:
    v = interpolate_css_value(prop, a, b, t, ctx)
    if v is None:
        return b if t >= 0.5 else a
    return v


# =====================================================================
# Layers (animation values laid over the cascade)
# =====================================================================

def _add_layer(node: Mobject, layer: dict[str, str]) -> None:
    layers = list(getattr(node, "_css_layers", None) or [])
    layers.append(layer)
    node._css_layers = layers


def _remove_layer(node: Mobject, layer: dict[str, str]) -> None:
    layers = [l for l in (getattr(node, "_css_layers", None) or []) if l is not layer]
    node._css_layers = layers


def clear_css_animations(node: Mobject, recursive: bool = True) -> Mobject:
    """Drop every animation layer (e.g. `fill-mode: forwards` holds) and restyle."""
    nodes = list(_css.iter_css_nodes(node)) if recursive else [node]
    for n in nodes:
        n._css_layers = []
    _css.restyle(node)
    return node


def _ensure_styled(node: Mobject) -> Mobject:
    root = _css.find_css_root(node)
    if root is None:
        _css.restyle(node)
        root = _css.find_css_root(node) or node
    elif getattr(node, "_css_current", None) is None:
        _css.restyle(root)
    return root


# =====================================================================
# Base for CSS-driven animations
# =====================================================================

class _CSSDrivenAnimation(Animation):
    """An animation that only writes animation layers and restyles; no mobject copies."""

    def __init__(self, mobject: Mobject, run_time: float | None = None, rate_func=linear, **kwargs):
        self._explicit_run_time = run_time
        super().__init__(mobject, run_time=run_time if run_time is not None else 1.0, rate_func=rate_func, **kwargs)

    def begin(self) -> None:
        if self.time_span is not None:
            start, end = self.time_span
            self.run_time = max(end, self.run_time)
        self.mobject.set_animating_status(True)
        self.families = []
        self.setup()
        self.interpolate(0)

    def setup(self) -> None:
        raise NotImplementedError

    def get_all_mobjects(self) -> list[Mobject]:
        return [self.mobject]

    def get_all_families_zipped(self):
        return zip()

    def prepare_interpolation(self) -> None:
        pass

    def interpolate_mobject(self, alpha: float) -> None:
        t_alpha = self.time_spanned_alpha(alpha)
        self.render_at(self.rate_func(min(max(t_alpha, 0.0), 1.0)) * self.run_time)

    def render_at(self, t: float) -> None:
        raise NotImplementedError

    def finish(self) -> None:
        self.interpolate(self.final_alpha_value)
        self.teardown()
        self.mobject.set_animating_status(False)

    def teardown(self) -> None:
        pass


# =====================================================================
# Transitions
# =====================================================================

@dataclass
class _Track:
    node: Any
    prop: str
    start: str
    end: str
    duration: float
    delay: float
    easing: Callable[[float], float]
    ctx: ValueContext

    def value_at(self, t: float) -> str:
        if self.duration <= 1e-9:
            p = 1.0 if t >= self.delay else 0.0
        else:
            p = (t - self.delay) / self.duration
        p = min(max(p, 0.0), 1.0)
        return _blend(self.prop, self.start, self.end, self.easing(p), self.ctx)


_ACTIVE_TRANSITIONS: list["CSSTransition"] = []


class CSSTransition(_CSSDrivenAnimation):
    """
    Make a change to a styled tree (`change()` adds a class, sets a state, swaps a
    stylesheet...) and transition every node from its old style to its new one, as
    a browser would, following each node's `transition` property.

    Nodes that declare no `transition` use `duration`, `easing` and `delay` given here
    (set `override=True` to use these for every node regardless).
    """

    def __init__(
        self,
        mobject: Mobject,
        change: Callable[[], Any] | None = None,
        duration: float = 0.35,
        easing: str | Callable[[float], float] = "ease",
        delay: float = 0.0,
        properties: Sequence[str] | None = None,
        override: bool = False,
        run_time: float | None = None,
        **kwargs,
    ):
        self.target_node = mobject
        self.change = change
        self.default_duration = float(duration)
        self.default_easing = easing
        self.default_delay = float(delay)
        self.only_properties = set(p.lower() for p in properties) if properties else None
        self.override = override
        root = _css.find_css_root(mobject) or mobject
        super().__init__(root, run_time=run_time, **kwargs)
        if run_time is None:
            self.run_time = self._estimate_run_time(root)

    def _estimate_run_time(self, root: Mobject) -> float:
        """
        How long it will take, known before the change is made (groups time their parts
        when built): the longest `transition` any rule or node declares.
        """
        longest = 0.0
        declared = False
        sheet = _css.get_stylesheet(root)
        decl_sets: list[dict[str, str]] = []
        if sheet is not None:
            for rule in sheet.rules:
                d = {x.prop: x.value for x in rule.declarations if x.prop.startswith("transition")}
                if d:
                    decl_sets.append(d)
        for n in _css.iter_css_nodes(root):
            d = {x.prop: x.value for x in (getattr(n, "_css_inline", None) or []) if x.prop.startswith("transition")}
            if d:
                decl_sets.append(d)
        if not self.override:
            for d in decl_sets:
                if "var(" in "".join(d.values()):
                    continue
                specs = parse_transition(d) or []
                for sp in specs:
                    declared = True
                    longest = max(longest, sp.delay + sp.duration)
        default = self.default_delay + self.default_duration
        return max(longest if declared else 0.0, default, 1e-3)

    def setup(self) -> None:
        root = _ensure_styled(self.target_node)
        self.root = root
        nodes = list(_css.iter_css_nodes(root))
        start = {id(n): (dict(getattr(n, "_css_current", None) or {}), set(getattr(n, "_css_own_props", ()) or ())) for n in nodes}
        # Like a browser, a new transition takes over from running ones where they were
        for other in list(_ACTIVE_TRANSITIONS):
            if other is not self and getattr(other, "root", None) is root:
                other.cancel()
        _ACTIVE_TRANSITIONS.append(self)
        self.cancelled = False
        with _css.css_batch():
            if self.change is not None:
                self.change()
        _css.restyle(root)
        self.tracks: list[_Track] = []
        layers: dict[int, tuple[Any, dict[str, str]]] = {}
        for n in _css.iter_css_nodes(root):
            if id(n) not in start:
                continue
            s_style, s_own = start[id(n)]
            e_style = dict(getattr(n, "_css_current", None) or {})
            e_own = set(getattr(n, "_css_own_props", ()) or ())
            specs = None if self.override else parse_transition(e_style)
            changed = {k for k in set(s_style) | set(e_style) if s_style.get(k) != e_style.get(k)}
            ctx = _value_ctx(n)
            for prop in changed:
                if prop in ("transition", "animation") or prop.startswith(("transition-", "animation-")):
                    continue
                if self.only_properties is not None and not any(_spec_covers(p, prop) for p in self.only_properties):
                    continue
                if prop not in s_own and prop not in e_own:
                    continue  # inherited: follows its parent frame by frame
                a = s_style.get(prop, INITIAL_VALUES.get(prop))
                b = e_style.get(prop, INITIAL_VALUES.get(prop))
                if a is None or b is None:
                    continue
                if interpolate_css_value(prop, a, b, 0.5, ctx) is None:
                    continue
                if specs is None:
                    dur, ease, dly = self.default_duration, self.default_easing, self.default_delay
                else:
                    match = None
                    for sp in specs:
                        if _spec_covers(sp.prop, prop):
                            match = sp
                    if match is None or (match.duration <= 0 and match.delay <= 0):
                        continue
                    dur, ease, dly = match.duration, match.easing, match.delay
                self.tracks.append(_Track(n, prop, a, b, dur, dly, parse_easing(ease), ctx))
                entry = layers.setdefault(id(n), (n, {}))
                entry[1][prop] = a
        self.layers = list(layers.values())
        layer_of = {id(n): l for n, l in self.layers}
        self.track_layers = [layer_of[id(tr.node)] for tr in self.tracks]
        for node, layer in self.layers:
            _add_layer(node, layer)
        self.longest = max([t.delay + t.duration for t in self.tracks] + [0.0])
        _css.restyle(root)

    def cancel(self) -> None:
        """Stop where it is: its layers go, without restyling (the next one restyles)."""
        if getattr(self, "cancelled", True):
            return
        self.cancelled = True
        for node, layer in getattr(self, "layers", []):
            _remove_layer(node, layer)
        self.layers = []
        self.tracks = []
        if self in _ACTIVE_TRANSITIONS:
            _ACTIVE_TRANSITIONS.remove(self)

    def render_at(self, t: float) -> None:
        if not self.tracks or self.cancelled:
            return
        for tr, layer in zip(self.tracks, self.track_layers):
            layer[tr.prop] = tr.value_at(t)
        _css.restyle(self.root)

    def teardown(self) -> None:
        if self in _ACTIVE_TRANSITIONS:
            _ACTIVE_TRANSITIONS.remove(self)
        if getattr(self, "cancelled", False):
            return
        had = bool(getattr(self, "layers", None))
        for node, layer in getattr(self, "layers", []):
            _remove_layer(node, layer)
        self.layers = []
        if had:
            _css.restyle(self.root)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


def transition_class(
    mob: Mobject,
    add: str | Sequence[str] | None = None,
    remove: str | Sequence[str] | None = None,
    toggle: str | Sequence[str] | None = None,
    **kwargs,
) -> CSSTransition:
    """Add / remove / toggle classes on `mob`, transitioning the whole styled tree."""
    def _names(x):
        if x is None:
            return []
        return [x] if isinstance(x, str) else list(x)

    def change() -> None:
        for c in _names(add):
            _css.add_class(mob, c)
        for c in _names(remove):
            _css.remove_class(mob, c)
        for c in _names(toggle):
            _css.toggle_class(mob, c)

    return CSSTransition(mob, change, **kwargs)


def transition_state(mob: Mobject, state: str, on: bool = True, **kwargs) -> CSSTransition:
    """Turn a pseudo-class state (`hover`, `active`, `checked`...) on/off with a transition."""
    return CSSTransition(mob, lambda: _css.set_state(mob, state, on), **kwargs)


def transition_style(mob: Mobject, style: str | dict[str, Any], merge: bool = True, **kwargs) -> CSSTransition:
    """Change `mob`'s inline style with a transition."""
    def change() -> None:
        if merge:
            _css.update_css_style(mob, style)
        else:
            _css.set_css_style(mob, style)
    return CSSTransition(mob, change, **kwargs)


def transition_vars(mob: Mobject, variables: dict[str, Any] | None = None, **kwargs) -> CSSTransition:
    """
    Animate CSS custom properties (`--accent`, `--radius`...) set on `mob`: everything
    using them through `var()` follows. `transition_vars(root, {"--accent": "#f43f5e"})`.
    Keyword arguments other than the transition's own become variables, dashes for
    underscores: `transition_vars(root, accent="#f43f5e", duration=.6)`.
    """
    own = {"duration", "easing", "delay", "properties", "override", "run_time", "rate_func", "time_span"}
    vars_: dict[str, Any] = dict(variables or {})
    anim_kwargs = {}
    for k, v in kwargs.items():
        if k in own:
            anim_kwargs[k] = v
        else:
            vars_["--" + k.replace("_", "-").lstrip("-")] = v
    vars_ = {(k if k.startswith("--") else "--" + k): str(v) for k, v in vars_.items()}

    anim = transition_style(mob, vars_, merge=True, **anim_kwargs)
    # Custom properties declared inline are the node's own, so they get tracks; the
    # values that use them follow from the cascade
    return anim


def transition_stylesheet(root: Mobject, css: str | Any, **kwargs) -> CSSTransition:
    """Swap the stylesheet bound to `root` (e.g. a light/dark theme) with a transition."""
    def change() -> None:
        sheet = css if isinstance(css, _css.StyleSheet) else _css.StyleSheet(css)
        binding = getattr(root, "_css_binding", None)
        vp = binding.viewport if binding is not None else _css.DEFAULT_VIEWPORT
        root._css_binding = _css.CSSBinding(sheet, vp, live=binding.live if binding else True)
    return CSSTransition(root, change, **kwargs)


# =====================================================================
# Keyframe animations
# =====================================================================

def _coerce_keyframes(kf: Any, name: str = "inline") -> Keyframes | None:
    if kf is None or isinstance(kf, Keyframes):
        return kf
    if isinstance(kf, str):
        if "{" in kf:
            store: dict[str, Keyframes] = {}
            text = kf if kf.strip().startswith("@") else f"@keyframes {name} {{ {kf} }}"
            parse_stylesheet(text, store)
            return next(iter(store.values()), None)
        return None
    if isinstance(kf, dict):
        from manimlib.css.parser import KeyframeBlock, _parse_keyframe_selector
        out = Keyframes(name=name)
        for sel, decls in kf.items():
            if isinstance(sel, (int, float)):
                offs = [float(sel) if float(sel) <= 1.0 else float(sel) / 100.0]
            else:
                offs = _parse_keyframe_selector(str(sel))
            if isinstance(decls, str):
                d = parse_declarations(decls)
            else:
                d = []
                for k, v in decls.items():
                    ck = k if k.startswith("--") else k.replace("_", "-")
                    d.extend(parse_declarations(f"{ck}: {v}"))
            out.blocks.append(KeyframeBlock(offs, d))
        return out
    return None


class CSSAnimation(_CSSDrivenAnimation):
    """
    Run a `@keyframes` animation on `node`.

    `keyframes` is a name (looked up in the bound stylesheet, then in the built-in UI
    presets, see `manimlib.css.presets`), a `Keyframes`, a CSS string or a dict like
    `{"from": {"opacity": 0}, "to": {"opacity": 1}}`. Left out, the node's own
    `animation` property is used. Timing arguments default to the node's
    `animation-*` properties, then to CSS defaults.
    """

    def __init__(
        self,
        node: Mobject,
        keyframes: Any = None,
        duration: float | str | None = None,
        easing: str | Callable[[float], float] | None = None,
        delay: float | str | None = None,
        iterations: float | str | None = None,
        direction: str | None = None,
        fill_mode: str | None = None,
        run_time: float | None = None,
        **kwargs,
    ):
        self.node = node
        self.keyframes_arg = keyframes
        self.args = dict(
            duration=duration, easing=easing, delay=delay, iterations=iterations,
            direction=direction, fill_mode=fill_mode,
        )
        super().__init__(node, run_time=run_time, **kwargs)
        # Know the length before begin(), so groups and successions can be timed
        if run_time is None:
            spec = self._resolve_spec(peek=True)
            if spec is not None:
                iters = spec.iterations if math.isfinite(spec.iterations) else 1.0
                self.run_time = max(spec.delay + spec.duration * iters, 1e-3)

    def _resolve_spec(self, peek: bool = False) -> AnimationSpec | None:
        style = dict(getattr(self.node, "_css_current", None) or {})
        own_specs = parse_animation(style)
        name = self.keyframes_arg if isinstance(self.keyframes_arg, str) and "{" not in self.keyframes_arg else None
        base = None
        if name is not None:
            base = next((s for s in own_specs if s.name == name), None)
        elif self.keyframes_arg is None and own_specs:
            base = own_specs[0]
        spec = AnimationSpec(name=name or (base.name if base else "inline"))
        if base is not None:
            spec = AnimationSpec(**vars(base))
        else:
            spec.duration = 0.5 if self.keyframes_arg is not None else 0.0
        a = self.args
        if a["duration"] is not None:
            spec.duration = parse_time(a["duration"])
        if a["easing"] is not None:
            spec.easing = a["easing"]  # type: ignore[assignment]
        if a["delay"] is not None:
            spec.delay = parse_time(a["delay"])
        if a["iterations"] is not None:
            it = a["iterations"]
            spec.iterations = math.inf if str(it).lower() == "infinite" else float(it)
        if a["direction"] is not None:
            spec.direction = a["direction"]
        if a["fill_mode"] is not None:
            spec.fill_mode = a["fill_mode"]
        return spec

    def setup(self) -> None:
        self.root = _ensure_styled(self.node)
        spec = self._resolve_spec()
        self.spec = spec
        kf = _coerce_keyframes(self.keyframes_arg, spec.name)
        if kf is None:
            sheet = _css.get_stylesheet(self.node)
            if sheet is not None:
                kf = sheet.get_keyframes(spec.name)
            if kf is None:
                from manimlib.css.presets import get_preset_keyframes
                kf = get_preset_keyframes(spec.name)
        self.kf = kf
        self.base = dict(getattr(self.node, "_css_current", None) or {})
        self.ctx = _value_ctx(self.node)
        self.easing = parse_easing(spec.easing)
        self.layer: dict[str, str] = {}
        self.tracks: dict[str, list[tuple[float, str, Callable[[float], float] | None]]] = {}
        # Properties whose first / last keyframe was left out (filled from the node's value)
        self.implicit_ends: dict[str, tuple[bool, bool]] = {}
        if kf is not None:
            for off, decls in kf.frames():
                seg_ease = None
                for d in decls:
                    if d.prop == "animation-timing-function":
                        seg_ease = parse_easing(d.value)
                for d in decls:
                    if d.prop.startswith("animation-"):
                        continue
                    val = d.value
                    if "var(" in val:
                        from manimlib.css.parser import resolve_css_vars
                        val = resolve_css_vars(val, {k: v for k, v in self.base.items() if k.startswith("--")})
                    self.tracks.setdefault(d.prop, []).append((off, val, seg_ease))
            # Missing ends come from the node's own value
            for prop, pts in self.tracks.items():
                pts.sort(key=lambda p: p[0])
                underlying = self.base.get(prop, INITIAL_VALUES.get(prop))
                if underlying is None:
                    underlying = pts[0][1]
                implicit = (pts[0][0] > 0.0, pts[-1][0] < 1.0)
                self.implicit_ends[prop] = implicit
                if implicit[0]:
                    pts.insert(0, (0.0, underlying, None))
                if implicit[1]:
                    pts.append((1.0, underlying, None))
        self.layout_affecting = any(p in LAYOUT_PROPERTIES for p in self.tracks)
        if self._explicit_run_time is None:
            iters = spec.iterations if math.isfinite(spec.iterations) else 1.0
            self.run_time = max(spec.delay + spec.duration * iters, 1e-3)
        _add_layer(self.node, self.layer)

    def _progress(self, t: float) -> float | None:
        """Progress through one iteration at time t, or None when not applying."""
        s = self.spec
        local = t - s.delay
        dur = max(s.duration, 1e-9)
        iters = s.iterations
        if local < 0:
            if s.fill_mode in ("backwards", "both"):
                it, p = 0, 0.0
            else:
                return None
        else:
            total = dur * iters if math.isfinite(iters) else math.inf
            if local >= total:
                # Past the end, hold the last frame (teardown drops it unless filling forwards)
                whole = iters if math.isfinite(iters) else 1.0
                it = max(int(math.ceil(whole)) - 1, 0)
                p = whole - it if whole - it > 0 else 1.0
            else:
                it = int(local // dur)
                p = (local - it * dur) / dur
        d = s.direction
        reverse = d == "reverse" or (d == "alternate" and it % 2 == 1) or (d == "alternate-reverse" and it % 2 == 0)
        return 1.0 - p if reverse else p

    def _value(self, prop: str, p: float) -> str:
        pts = self.tracks[prop]
        for (o0, v0, e0), (o1, v1, _) in zip(pts, pts[1:]):
            if p <= o1 or (o1 >= 1.0):
                span = max(o1 - o0, 1e-9)
                local = min(max((p - o0) / span, 0.0), 1.0)
                ease = e0 or self.easing
                return _blend(prop, v0, v1, ease(local), self.ctx)
        return pts[-1][1]

    def render_at(self, t: float) -> None:
        if not self.tracks:
            return
        self._update_layer(t)
        self._restyle()

    def _update_layer(self, t: float) -> None:
        p = self._progress(t)
        if p is None:
            self.layer.clear()
        else:
            for prop in self.tracks:
                self.layer[prop] = self._value(prop, p)

    def _restyle(self) -> None:
        if self.layout_affecting or self.node is self.root:
            _css.restyle(self.root)
        else:
            _css.restyle(self.node, subtree_only=True)

    def teardown(self) -> None:
        if self.spec.fill_mode in ("forwards", "both") and self.tracks:
            # The layer stays, holding the last frame (see clear_css_animations); but a
            # property whose final keyframe was implicit follows the node's own value, as
            # in a browser, so later class or state changes still show through
            p_end = self._progress(self.run_time)
            for prop, (no_start, no_end) in self.implicit_ends.items():
                if (p_end is not None and p_end >= 1.0 and no_end) or (p_end is not None and p_end <= 0.0 and no_start):
                    self.layer.pop(prop, None)
            if self.layer:
                if not getattr(self, "_quiet", False):
                    self._restyle()
                return
        _remove_layer(self.node, self.layer)
        if not getattr(self, "_quiet", False):
            self._restyle()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


def css_animations(root: Mobject, **kwargs) -> Animation:
    """
    Every `animation:` the styled tree under `root` declares, as one group: with
    `animation-delay: calc(var(--i) * 50ms)` (see `split_text`, `stagger_vars`) this is
    how staggered entrances are written in CSS.
    """
    from manimlib.animation.composition import AnimationGroup
    _ensure_styled(root)
    anims = []
    for n in _css.iter_css_nodes(root):
        style = getattr(n, "_css_current", None) or {}
        for spec in parse_animation(style):
            if spec.play_state == "paused":
                continue
            anims.append(CSSAnimation(n, spec.name, **kwargs))
    if not anims:
        return AnimationGroup(Animation(root, run_time=1e-3))
    return AnimationGroup(*anims, lag_ratio=0.0)


def stagger_vars(parent: Mobject, name: str = "--i", start: int = 0) -> Mobject:
    """Give each CSS child of `parent` an index custom property (`--i: 0, 1, 2...`)."""
    for i, child in enumerate(_css._css_children(parent)):
        existing = [d for d in (getattr(child, "_css_inline", None) or []) if d.prop != name]
        child._css_inline = existing + [Declaration(name, str(start + i))]
    _css._notify_css_change(parent)
    return parent


def animate_children(
    parent: Mobject,
    keyframes: Any,
    stagger: float = 0.06,
    duration: float | str = 0.5,
    easing: str = "ease-out-quint",
    fill_mode: str = "both",
    reverse: bool = False,
    **kwargs,
) -> Animation:
    """The same keyframes on every CSS child of `parent`, `stagger` seconds apart."""
    from manimlib.animation.composition import AnimationGroup
    _ensure_styled(parent)
    kids = _css._css_children(parent) or [parent]
    if reverse:
        kids = list(reversed(kids))
    base_delay = parse_time(kwargs.pop("delay", 0.0))
    anims = [
        CSSAnimation(k, keyframes, duration=duration, easing=easing, delay=base_delay + i * stagger,
                     fill_mode=fill_mode, **kwargs)
        for i, k in enumerate(kids)
    ]
    return AnimationGroup(*anims, lag_ratio=0.0)


# =====================================================================
# Text animations: per character / word / line, with lag
# =====================================================================

def text_glyphs(mob: Mobject) -> list[Mobject]:
    """
    The glyphs of `mob` in reading order: the leaves of its family that draw something.
    Any StringMobject (Text, MarkupText, Tex, TexText), Typst / TypstText, and groups of
    them nested however deep, are covered alike.
    """
    out: list[Mobject] = []

    def walk(m: Mobject) -> None:
        if m.submobjects:
            for sm in m.submobjects:
                walk(sm)
        elif len(m.get_points()) and m is not mob:
            out.append(m)

    walk(mob)
    return out


def split_glyphs(mob: Mobject, tag: str = "char") -> list[Mobject]:
    """Make every glyph of `mob` (see text_glyphs) a CSS node tagged `tag`, with `--i` its index."""
    glyphs = text_glyphs(mob)
    leaves = {id(g) for g in glyphs}

    def mark(m: Mobject) -> None:
        if id(m) in leaves:
            return
        m._css_container = True
        for sm in m.submobjects:
            mark(sm)

    mark(mob)
    for i, g in enumerate(glyphs):
        g._css_tag = tag
        existing = [d for d in (getattr(g, "_css_inline", None) or []) if d.prop != "--i"]
        g._css_inline = existing + [Declaration("--i", str(i))]
    _css._notify_css_change(mob)
    return glyphs


def _geometric_units(glyphs: list[Mobject], by: str) -> list[list[int]]:
    """Lines and words of `glyphs` read from where they sit (for anything without a source)."""
    import numpy as np
    n = len(glyphs)
    if n == 0:
        return []
    boxes = []
    for sm in glyphs:
        try:
            lo, hi = sm.get_corner(np.array([-1, -1, 0])), sm.get_corner(np.array([1, 1, 0]))
        except Exception:
            lo = hi = sm.get_center()
        boxes.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))
    heights = sorted(b[3] - b[1] for b in boxes if b[3] > b[1])
    widths = sorted(b[2] - b[0] for b in boxes if b[2] > b[0])
    med_h = heights[len(heights) // 2] if heights else 0.2
    med_w = widths[len(widths) // 2] if widths else 0.1
    # A new line when the next glyph jumps back left and down
    lines: list[list[int]] = [[0]]
    for i in range(1, n):
        prev, cur = boxes[i - 1], boxes[i]
        if cur[0] < prev[0] - med_w * 0.5 and (cur[1] + cur[3]) / 2 < (prev[1] + prev[3]) / 2 - med_h * 0.5:
            lines.append([i])
        else:
            lines[-1].append(i)
    if by == "line":
        return lines
    words: list[list[int]] = []
    for line in lines:
        words.append([line[0]])
        for x, y in zip(line, line[1:]):
            if boxes[y][0] - boxes[x][2] > med_w * 0.55:
                words.append([y])
            else:
                words[-1].append(y)
    return words


# Where a source string breaks lines: a newline, Tex's \\, Typst's backslash at a line end
_LINE_BREAK = re.compile(r"\n|\\\\|\\(?=\s*$)", re.M)


def _source_units(mob: Mobject, by: str) -> list[list[int]] | None:
    """
    Words / lines of a StringMobject (Text, MarkupText, Tex, TexText, Typst, TypstText) read
    from its source string through its token -> glyph map, as indices into its submobjects.
    None when it has no usable map.
    """
    from manimlib.mobject.svg.string_mobject import StringMobject
    if not isinstance(mob, StringMobject):
        return None
    n = len(mob.submobjects)
    try:
        string = mob.get_string()
    except Exception:
        return None
    if not string or n == 0:
        return None
    plain = _plain_text_units(mob, string, by, n)
    if plain is not None:
        return plain
    try:
        tokens = mob.get_token_submob_map()
    except Exception:
        return None
    if not tokens:
        return None
    if by == "line":
        cuts = [0] + [m.end() for m in _LINE_BREAK.finditer(string)] + [len(string)]
        spans = [(x, y) for x, y in zip(cuts, cuts[1:]) if y > x]
    else:
        spans = [m.span() for m in re.finditer(r"\S+", string)]
    owner = [-1] * n
    for (start, _end), idxs, _tok in tokens:
        k = next((i for i, (x, y) in enumerate(spans) if x <= start < y), None)
        if k is None:
            continue
        for gi in idxs:
            if 0 <= gi < n and owner[gi] < 0:
                owner[gi] = k
    if all(o < 0 for o in owner):
        return None
    # A glyph no token claims (a fraction bar, a radical sign) goes with the glyph before it
    last = next(o for o in owner if o >= 0)
    for i in range(n):
        if owner[i] < 0:
            owner[i] = last
        last = owner[i]
    groups: dict[int, list[int]] = {}
    for gi, k in enumerate(owner):
        groups.setdefault(k, []).append(gi)
    return [groups[k] for k in sorted(groups, key=lambda k: min(groups[k]))]


def _plain_text_units(mob: Mobject, string: str, by: str, n: int) -> list[list[int]] | None:
    """
    Text and MarkupText draw one glyph per non-space character of their text (markup tags
    and entities aside): words and lines straight from that text, when the count matches.
    """
    from manimlib.mobject.svg.text_mobject import MarkupText
    if not isinstance(mob, MarkupText):
        return None
    text = string
    if getattr(mob, "is_markup", True) and type(mob).__name__ != "Text":
        import html
        text = html.unescape(re.sub(r"<[^>]*>", "", string))
    chars = [c for c in text if not c.isspace()]
    if len(chars) != n:
        return None
    units: list[list[int]] = []
    gi = 0
    pattern = r"[^\n]+" if by == "line" else r"\S+"
    for m in re.finditer(pattern, text):
        count = sum(1 for c in m.group() if not c.isspace())
        if count:
            units.append(list(range(gi, gi + count)))
            gi += count
    return units if gi == n else None


def text_units(mob: Mobject, by: str = "char") -> list[list[int]]:
    r"""
    The glyph indices of `mob` (see `text_glyphs`) grouped into characters, words or lines.

    A StringMobject (Text, MarkupText, Tex, TexText) or Typst / TypstText reads its words
    (runs of non-space source text: `e^{i\pi}`, `+`, `1`...) and lines (newlines, Tex's
    `\\`) from its source string; groups of them combine their parts, and anything else is
    read from where its glyphs sit.
    """
    by = {"chars": "char", "letter": "char", "letters": "char", "glyph": "char",
          "words": "word", "lines": "line"}.get(by, by)
    glyphs = text_glyphs(mob)
    n = len(glyphs)
    if n == 0:
        return []
    if by == "char":
        return [[i] for i in range(n)]
    index_of = {id(g): i for i, g in enumerate(glyphs)}
    units: list[list[int]] = []
    claimed: set[int] = set()
    # glyph -> (which text it belongs to, which of that text's lines / words)
    place: dict[int, tuple[int, int]] = {}
    parts = 0

    def collect(m: Mobject) -> None:
        nonlocal parts
        own = _source_units(m, by)
        if own is not None and all(id(sm) in index_of for sm in m.submobjects):
            for k, unit in enumerate(own):
                ids = [index_of[id(m.submobjects[i])] for i in unit]
                units.append(ids)
                claimed.update(ids)
                for g in ids:
                    place[g] = (parts, k)
            parts += 1
            return
        if m.submobjects:
            for sm in m.submobjects:
                collect(sm)

    collect(mob)
    if by == "line" and parts > 1:
        # Several texts: a line is where glyphs sit side by side, broken inside a text only
        # where that text breaks its own lines
        merged: list[list[int]] = []
        for line in _geometric_units(glyphs, "line"):
            cur: list[int] = []
            prev = None
            for g in line:
                here = place.get(g)
                if cur and prev is not None and here is not None and here[0] == prev[0] and here[1] != prev[1]:
                    merged.append(cur)
                    cur = []
                cur.append(g)
                prev = here if here is not None else prev
            if cur:
                merged.append(cur)
        return merged
    rest = [i for i in range(n) if i not in claimed]
    if rest:
        sub = [glyphs[i] for i in rest]
        for unit in _geometric_units(sub, by):
            units.append([rest[i] for i in unit])
    units.sort(key=min)
    return units


def _stagger_order(count: int, order: str, seed: int = 0) -> list[float]:
    """Each unit's place in the stagger (0 first), for `order`."""
    if count <= 0:
        return []
    idx = list(range(count))
    if order == "reverse":
        return [float(count - 1 - i) for i in idx]
    if order in ("center", "middle"):
        mid = (count - 1) / 2
        return [abs(i - mid) for i in idx]
    if order == "edges":
        mid = (count - 1) / 2
        return [mid - abs(i - mid) for i in idx]
    if order == "random":
        import random
        rng = random.Random(seed)
        perm = idx[:]
        rng.shuffle(perm)
        return [float(perm.index(i)) for i in idx]
    return [float(i) for i in idx]


class TextAnimation(_CSSDrivenAnimation):
    """
    One `@keyframes` animation (a preset name, keyframes, a CSS string or a dict) played
    on each character, word or line of a text, one after another: what motion design
    tools call a text animator.

        self.play(text_animate(title, "fade-up", by="char", lag_ratio=0.08))
        self.play(text_animate(title, "blur-in", by="word", order="center"))
        self.play(text_animate(title, "fade-out-down", by="line", order="reverse"))

    `lag_ratio` is Manim's: each unit starts `lag_ratio * duration` after the one before;
    `stagger` gives that delay in seconds instead. `order` is forward, reverse, center,
    edges or random. Every unit is restyled at once each frame.
    """

    def __init__(
        self,
        text: Mobject,
        keyframes: Any = "fade-up",
        by: str = "char",
        lag_ratio: float | None = None,
        stagger: float | None = None,
        duration: float | str | None = None,
        easing: str | Callable[[float], float] | None = None,
        delay: float | str = 0.0,
        order: str = "forward",
        fill_mode: str | None = None,
        seed: int = 0,
        run_time: float | None = None,
        **kwargs,
    ):
        from manimlib.css.presets import PRESETS
        entry = PRESETS.get(keyframes) if isinstance(keyframes, str) else None
        self.keyframes_arg = keyframes
        self.by = by
        self.order = order
        self.seed = seed
        self.unit_duration = parse_time(duration) if duration is not None else (entry[1] if entry else 0.5)
        self.easing_arg = easing if easing is not None else (entry[2] if entry else "ease-out-quint")
        self.fill = fill_mode if fill_mode is not None else (entry[3] if entry else "both")
        if stagger is None:
            stagger = (lag_ratio if lag_ratio is not None else 0.06) * self.unit_duration
        self.stagger = float(stagger)
        self.base_delay = parse_time(delay)
        self.units = text_units(text, by)
        places = _stagger_order(len(self.units), order, seed)
        self.places = places
        last = max(places) if places else 0.0
        super().__init__(text, run_time=run_time, **kwargs)
        if run_time is None:
            self.run_time = max(self.base_delay + last * self.stagger + self.unit_duration, 1e-3)

    def setup(self) -> None:
        text = self.mobject
        subs = split_glyphs(text)
        self.root = _ensure_styled(text)
        self._origin_layers: list[tuple[Mobject, dict[str, str]]] = []
        frames = self._resolve_frames()
        self.children: list[CSSAnimation] = []
        for unit, place in zip(self.units, self.places):
            glyphs = [subs[gi] for gi in unit if gi < len(subs)]
            kf = self.keyframes_arg
            box = _union_box(glyphs) if len(glyphs) > 1 else None
            if box is not None and frames is not None:
                # Percentages of a translate mean the word's size, not each glyph's
                kf = _frames_for_box(frames, box[2], box[3])
            for g in glyphs:
                if box is not None:
                    # A word scales, rotates and skews around its own center
                    layer = {"transform-origin": _origin_towards(g, box[0], box[1])}
                    _add_layer(g, layer)
                    self._origin_layers.append((g, layer))
                a = CSSAnimation(
                    g, kf, duration=self.unit_duration, easing=self.easing_arg,
                    delay=self.base_delay + place * self.stagger, fill_mode=self.fill,
                )
                a._quiet = True
                a.setup()
                self.children.append(a)
        self.layout_affecting = any(c.layout_affecting for c in self.children)

    def render_at(self, t: float) -> None:
        for c in self.children:
            if c.tracks:
                c._update_layer(t)
        self._restyle()

    def _restyle(self) -> None:
        if self.layout_affecting or self.mobject is self.root:
            _css.restyle(self.root)
        else:
            _css.restyle(self.mobject, subtree_only=True)

    def _resolve_frames(self) -> list[tuple[float, list]] | None:
        """The keyframes as (offset, declarations), to rewrite per word."""
        kf = _coerce_keyframes(self.keyframes_arg, "text")
        if kf is None and isinstance(self.keyframes_arg, str):
            sheet = _css.get_stylesheet(self.mobject)
            if sheet is not None:
                kf = sheet.get_keyframes(self.keyframes_arg)
            if kf is None:
                from manimlib.css.presets import get_preset_keyframes
                kf = get_preset_keyframes(self.keyframes_arg)
        return list(kf.frames()) if kf is not None else None

    def teardown(self) -> None:
        for c in self.children:
            c.teardown()
        # A word's origin stays only while its glyphs hold a last frame
        for g, layer in self._origin_layers:
            held = any(l is not layer and l for l in (getattr(g, "_css_layers", None) or []))
            if not held:
                _remove_layer(g, layer)
        self._restyle()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


def _union_box(glyphs: list[Mobject]) -> tuple[float, float, float, float] | None:
    """(center x, center y, width, height) around `glyphs`."""
    import numpy as np
    pts = [g.get_all_points() for g in glyphs if len(g.get_all_points())]
    if not pts:
        return None
    allp = np.vstack(pts)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    return float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(hi[0] - lo[0]), float(hi[1] - lo[1])


def _origin_towards(glyph: Mobject, x: float, y: float) -> str:
    """`transform-origin` putting the origin of `glyph`'s transforms at (x, y)."""
    from manimlib.css.parser import DEFAULT_PX_PER_UNIT
    c, w, h = _css._node_rect(glyph)
    left, top = float(c[0]) - w / 2, float(c[1]) + h / 2
    return f"{(x - left) * DEFAULT_PX_PER_UNIT:.3f}px {(top - y) * DEFAULT_PX_PER_UNIT:.3f}px"


_PERCENT_TRANSLATE = re.compile(r"(translate(?:X|Y|3d)?)\(([^)]*)\)", re.I)


def _frames_for_box(frames: list[tuple[float, list]], w: float, h: float) -> dict[str, dict[str, str]]:
    """Keyframes with translate percentages turned into px of a `w` x `h` box."""
    from manimlib.css.parser import DEFAULT_PX_PER_UNIT

    def px(arg: str, size: float) -> str:
        arg = arg.strip()
        if arg.endswith("%"):
            try:
                return f"{float(arg[:-1]) / 100 * size * DEFAULT_PX_PER_UNIT:.3f}px"
            except ValueError:
                return arg
        return arg

    def fix(value: str) -> str:
        def sub(m: re.Match) -> str:
            fn, args = m.group(1), [x for x in m.group(2).split(",")]
            low = fn.lower()
            if low == "translatex":
                args = [px(args[0], w)]
            elif low == "translatey":
                args = [px(args[0], h)]
            else:
                args = [px(args[0], w)] + ([px(args[1], h)] if len(args) > 1 else []) + args[2:]
            return f"{fn}({', '.join(a.strip() for a in args)})"
        return _PERCENT_TRANSLATE.sub(sub, value)

    out: dict[str, dict[str, str]] = {}
    for off, decls in frames:
        key = f"{off * 100:g}%"
        block = out.setdefault(key, {})
        for d in decls:
            block[d.prop] = fix(d.value) if d.prop in ("transform", "translate") else d.value
    return out


def text_animate(text: Mobject, keyframes: Any = "fade-up", by: str = "char", **kwargs) -> TextAnimation:
    """A `TextAnimation` (see there): `keyframes` on each char / word / line of `text`, lagged."""
    return TextAnimation(text, keyframes, by=by, **kwargs)


# =====================================================================
# FLIP layout transitions
# =====================================================================

def _visual_units(root: Mobject) -> list[Mobject]:
    """What a layout tree draws, each a mobject whose family moves as one."""
    out: list[Mobject] = []
    stack = [root]
    while stack:
        m = stack.pop()
        if getattr(m, "_is_layout_box", False):
            kids = set(id(k) for k in m.layout_children)
            for sm in m.submobjects:
                if id(sm) in kids or sm is getattr(m, "_anchor", None) or sm is getattr(m, "_clip_shape", None):
                    continue
                out.append(sm)
            stack.extend(reversed(m.layout_children))
        elif _css._is_container(m):
            stack.extend(reversed(m.submobjects))
        else:
            out.append(m)
    return out


class LayoutTransition(Animation):
    """
    FLIP: make any change to a layout tree (add / remove / reorder children, switch
    `flex-direction`, toggle a class...) and blend everything it draws from where it
    was to where it ends up; colors and sizes blend too. Children that appear fade and
    grow in; children that go away fade and shrink out.
    """

    def __init__(
        self,
        root: Mobject,
        change: Callable[[], Any] | None = None,
        duration: float = 0.5,
        easing: str | Callable[[float], float] = "ease-in-out",
        enter_scale: float = 0.85,
        exit_scale: float = 0.85,
        stagger: float = 0.0,
        run_time: float | None = None,
        **kwargs,
    ):
        self.change = change
        self.easing = parse_easing(easing)
        self.enter_scale = enter_scale
        self.exit_scale = exit_scale
        self.stagger = stagger
        self.duration = float(duration)
        self._explicit_run_time = run_time is not None
        super().__init__(root, run_time=run_time if run_time is not None else duration, rate_func=linear, **kwargs)

    def begin(self) -> None:
        if self.time_span is not None:
            start, end = self.time_span
            self.run_time = max(end, self.run_time)
        root = self.mobject
        root.set_animating_status(True)
        self.families = []
        before = {id(u): (u, u.copy()) for u in _visual_units(root)}
        if self.change is not None:
            with _css.css_batch():
                self.change()
        if _css.find_css_root(root) is not None:
            _css.restyle(root)
        elif getattr(root, "_is_layout_box", False):
            root.relayout()
        after_units = _visual_units(root)
        self.pairs: list[tuple[Mobject, Mobject, Mobject, int]] = []
        self.ghosts: list[Mobject] = []
        order = 0
        for u in after_units:
            end = u.copy()
            if id(u) in before:
                start = before[id(u)][1]
            else:
                start = u.copy()
                start.scale(self.enter_scale)
                start.set_opacity(0.0)
            self.pairs.append((u, start, end, order))
            order += 1
        after_ids = set(id(u) for u in after_units)
        for uid, (u, snap) in before.items():
            if uid in after_ids:
                continue
            ghost = snap.copy()
            end = snap.copy()
            end.scale(self.exit_scale)
            end.set_opacity(0.0)
            self.ghosts.append(ghost)
            self.pairs.append((ghost, snap, end, order))
            order += 1
        for g in self.ghosts:
            root.add(g)
        # Families that cannot blend point by point (a different structure) only move
        self.aligned = []
        for u, s, e, _ in self.pairs:
            ok = len(u.get_family()) == len(s.get_family()) == len(e.get_family()) and all(
                a.get_num_points() == b.get_num_points() == c.get_num_points()
                for a, b, c in zip(u.get_family(), s.get_family(), e.get_family())
            )
            self.aligned.append(ok)
        if self.stagger > 0 and not self._explicit_run_time:
            self.run_time = self.duration + self.stagger * max(len(self.pairs) - 1, 0)
        self.interpolate(0)

    def interpolate_mobject(self, alpha: float) -> None:
        t = self.time_spanned_alpha(alpha) * self.run_time
        for (u, s, e, k), ok in zip(self.pairs, self.aligned):
            p = (t - k * self.stagger) / max(self.duration, 1e-9)
            a = self.easing(min(max(p, 0.0), 1.0))
            if ok:
                for m, ms, me in zip(u.get_family(), s.get_family(), e.get_family()):
                    m.interpolate(ms, me, a)
            else:
                u.become(e if a >= 1.0 else s)
                u.move_to(s.get_center() * (1 - a) + e.get_center() * a)

    def get_all_mobjects(self) -> list[Mobject]:
        return [self.mobject]

    def get_all_families_zipped(self):
        return zip()

    def finish(self) -> None:
        self.interpolate(1.0)
        ghost_ids = set(id(g) for g in self.ghosts)
        for (u, s, e, _), ok in zip(self.pairs, self.aligned):
            if ok and id(u) not in ghost_ids:
                for m, me in zip(u.get_family(), e.get_family()):
                    m.set_data(me.data)
                    m.set_uniforms(me.uniforms)
        for g in self.ghosts:
            self.mobject.remove(g)
        self.mobject.set_animating_status(False)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


# =====================================================================
# Interaction: :hover / :active / :focus in interactive scenes
# =====================================================================

class CSSInteraction:
    """
    Drive `:hover`, `:active` and `:focus` from the mouse in an interactive window (or
    the browser editor's live canvas), running each node's CSS transitions in real time.

        ui = CSSInteraction(root)           # every node is hoverable
        ui.on_click(button, lambda: ...)    # click handlers
    """

    def __init__(self, root: Mobject, selector: str | None = None, transitions: bool = True):
        from manimlib.event_handler import EVENT_DISPATCHER
        from manimlib.event_handler.event_listner import EventListener
        from manimlib.event_handler.event_type import EventType
        from manimlib.mobject.mobject import Mobject as _Mob

        self.root = root
        self.selector = selector
        self.transitions = transitions
        self.running: list[CSSTransition] = []
        self.handlers: dict[int, list[Callable[[], Any]]] = {}
        self.pressed: list[Mobject] = []

        class _Probe(_Mob):
            def is_point_touching(self, point, buff=0.0):  # noqa: D401
                return True

        self.probe = _Probe()
        self.listeners = [
            EventListener(self.probe, EventType.MouseMotionEvent, self._on_motion),
            EventListener(self.probe, EventType.MousePressEvent, self._on_press),
            EventListener(self.probe, EventType.MouseReleaseEvent, self._on_release),
        ]
        for l in self.listeners:
            EVENT_DISPATCHER.add_listner(l)
        self._updater = lambda m, dt: self.step(dt)
        root.add_updater(self._updater)

    def dispose(self) -> None:
        from manimlib.event_handler import EVENT_DISPATCHER
        for l in self.listeners:
            EVENT_DISPATCHER.remove_listner(l)
        self.root.remove_updater(self._updater)

    def on_click(self, node: Mobject, fn: Callable[[], Any]) -> CSSInteraction:
        self.handlers.setdefault(id(node), []).append(fn)
        return self

    def _candidates(self) -> list[Mobject]:
        nodes = list(_css.iter_css_nodes(self.root))
        if self.selector:
            from manimlib.css.parser import parse_selector
            sel = parse_selector(self.selector)
            nodes = [n for n in nodes if getattr(n, "_css_ctx", None) is not None and _css.match_selector(sel, n._css_ctx)]
        return nodes

    @staticmethod
    def _hit(node: Mobject, event: dict) -> bool:
        from manimlib.event_handler.picking import is_touching, point_on
        rect = node.get_layout_rect() if hasattr(node, "get_layout_rect") else None
        if rect is not None:
            p = point_on(node, event)
            if p is None:
                return False
            c, w, h = rect
            return abs(p[0] - c[0]) <= w / 2 and abs(p[1] - c[1]) <= h / 2
        try:
            return is_touching(node, event)
        except Exception:
            return False

    def _set(self, node: Mobject, state: str, on: bool) -> None:
        if _css.has_state(node, state) == on:
            return
        if self.transitions:
            anim = transition_state(node, state, on)
            anim.begin()
            anim._elapsed = 0.0
            self.running.append(anim)
        else:
            _css.set_state(node, state, on)

    def _on_motion(self, mob, event: dict) -> None:
        for n in self._candidates():
            self._set(n, "hover", self._hit(n, event))

    def _on_press(self, mob, event: dict) -> None:
        self.pressed = [n for n in self._candidates() if self._hit(n, event)]
        for n in self.pressed:
            self._set(n, "active", True)
        for n in self._candidates():
            self._set(n, "focus", n in self.pressed)

    def _on_release(self, mob, event: dict) -> None:
        for n in self.pressed:
            self._set(n, "active", False)
            if self._hit(n, event):
                for fn in self.handlers.get(id(n), []):
                    fn()
        self.pressed = []

    def step(self, dt: float) -> None:
        done = []
        for anim in self.running:
            anim._elapsed += dt
            alpha = min(anim._elapsed / max(anim.run_time, 1e-6), 1.0)
            anim.interpolate(alpha)
            if alpha >= 1.0:
                done.append(anim)
        for anim in done:
            anim.finish()
            self.running.remove(anim)
