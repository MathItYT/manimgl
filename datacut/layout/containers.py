"""
Declarative, reactive layout system for DataCut (`LayoutBox`, `Box`, `HStack`,
`VStack`, `ZStack`, `FlexBox`, `Grid`, `Card`, `Spacer`).

Powered underneath by `datacut.reactive` (`State`, `ReactiveStore`, `Effect`, `batch`)
and `datacut.css` (W3C CSS cascade, units, `calc()`, gradients, and GPU `ShaderFill`).

Any layout or visual parameter can be passed either as a plain value or as a reactive
`State` / `Computed` signal. Mutating or animating a signal (e.g. `self.play(gap.animate_to(0.8))`)
automatically updates the layout every frame!

Like CSS, transforms (`transform: scale(1.05)`) do not move anything else in the layout,
children may carry margins, `position: absolute` children are taken out of the flow,
`display: none` children leave no gap, `z-index` orders drawing, flex items grow, shrink
and stretch, and a box whose size changes lays its parent out again.
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Layout & CSS'

import math
import re
from typing import Any, Sequence

import numpy as np

from datacut.constants import ORIGIN
from datacut.css import engine as _css
from datacut.css.engine import (
    DEFAULT_VIEWPORT,
    StyleSheet,
    _shadow_effects,
    _sync_css_vfx,
    add_class,
    apply_css,
    css_px,
    is_transformed,
    layout_size,
    propagate_opacity,
    set_css_style,
    set_id,
    with_untransformed,
)
from datacut.css.gradients import (
    BackgroundImage,
    Gradient,
    _parse_position_pair,
    parse_background_image,
    parse_css_color,
    parse_gradient,
)
from datacut.css.parser import parse_length
from datacut.css.values import parse_shadows, tokenize_value, Func, Num
from datacut.mobject.mobject import Group, Mobject
from datacut.mobject.types.vectorized_mobject import VMobject, VectorizedPoint
from datacut.reactive.signals import Computed, Effect, ReactiveStore, State, batch, untrack
from datacut.utils.color import rgb_to_hex
from datacut.typing import UnsignedFloat, UnsignedInt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datacut.typing import Opacity


def _read_signal(val: Any) -> Any:
    if isinstance(val, (State, Computed)):
        return val.get()
    return val


def _parse_four_sides(val: Any, viewport: tuple[float, float]) -> tuple[float, float, float, float]:
    """Return `(top, right, bottom, left)` in DataCut units."""
    vw, vh = viewport
    if val is None:
        return (0.0, 0.0, 0.0, 0.0)
    if isinstance(val, (int, float)):
        v = float(val)
        return (v, v, v, v)
    if isinstance(val, (tuple, list)):
        nums = [float(parse_length(x, viewport_w=vw, viewport_h=vh) or 0.0) for x in val]
        if not nums:
            return (0.0, 0.0, 0.0, 0.0)
        if len(nums) == 1:
            return (nums[0], nums[0], nums[0], nums[0])
        if len(nums) == 2:
            return (nums[0], nums[1], nums[0], nums[1])
        if len(nums) == 3:
            return (nums[0], nums[1], nums[2], nums[1])
        return (nums[0], nums[1], nums[2], nums[3])
    parts = str(val).strip().split()
    if not parts:
        return (0.0, 0.0, 0.0, 0.0)
    return _parse_four_sides(parts, viewport)


def _parse_radii(val: Any, viewport: tuple[float, float], w: float, h: float) -> tuple[float, float, float, float]:
    """`border-radius` as (top-left, top-right, bottom-right, bottom-left), DataCut units."""
    vw, vh = viewport
    if val is None:
        return (0.0, 0.0, 0.0, 0.0)
    if isinstance(val, (int, float)):
        r = float(val)
        return (r, r, r, r)
    if isinstance(val, (tuple, list)):
        toks = [str(x) if not isinstance(x, (int, float)) else x for x in val]
    else:
        # Elliptical radii (`a / b`) are read as their horizontal part
        toks = str(val).split("/")[0].split()
    nums = []
    for t in toks:
        if isinstance(t, (int, float)):
            nums.append(float(t))
            continue
        if str(t).endswith("%"):
            nums.append(float(str(t)[:-1]) / 100.0 * min(w, h))
        else:
            nums.append(float(parse_length(t, viewport_w=vw, viewport_h=vh) or 0.0))
    if not nums:
        return (0.0, 0.0, 0.0, 0.0)
    if len(nums) == 1:
        return (nums[0],) * 4  # type: ignore[return-value]
    if len(nums) == 2:
        return (nums[0], nums[1], nums[0], nums[1])
    if len(nums) == 3:
        return (nums[0], nums[1], nums[2], nums[1])
    return (nums[0], nums[1], nums[2], nums[3])


_R_EPS = 1e-3
_ARC_HANDLE = 1.0 / math.cos(math.radians(22.5))


def rounded_rect_points(
    width: float,
    height: float,
    radii: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    center: np.ndarray | Sequence[float] = ORIGIN,
) -> np.ndarray:
    """
    The points of a rectangle with its own radius at each corner, always 25 of them
    whatever the radii, so one such shape can become another in place and blend into it.
    """
    w = max(float(width), 4 * _R_EPS)
    h = max(float(height), 4 * _R_EPS)
    hw, hh = w / 2.0, h / 2.0
    tl, tr, br, bl = (max(float(r), 0.0) for r in radii)
    # CSS scales every radius down together when neighbors would overlap
    f = 1.0
    for a, b, side in ((tl, tr, w), (bl, br, w), (tl, bl, h), (tr, br, h)):
        if a + b > side - 2 * _R_EPS and a + b > 0:
            f = min(f, (side - 2 * _R_EPS) / (a + b))
    tl, tr, br, bl = (max(r * f, _R_EPS) for r in (tl, tr, br, bl))
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2]) if len(center) > 2 else 0.0

    pts: list[tuple[float, float]] = []

    def arc(ccx: float, ccy: float, r: float, a0: float) -> None:
        for k in range(2):
            ta = math.radians(a0 + 45.0 * k)
            tb = math.radians(a0 + 45.0 * (k + 1))
            tm = 0.5 * (ta + tb)
            pts.append((ccx + r * _ARC_HANDLE * math.cos(tm), ccy + r * _ARC_HANDLE * math.sin(tm)))
            pts.append((ccx + r * math.cos(tb), ccy + r * math.sin(tb)))

    def line(x: float, y: float) -> None:
        x0, y0 = pts[-1]
        pts.append((0.5 * (x0 + x), 0.5 * (y0 + y)))
        pts.append((x, y))

    pts.append((hw - tr, hh))
    line(-hw + tl, hh)
    arc(-hw + tl, hh - tl, tl, 90.0)
    line(-hw, -hh + bl)
    arc(-hw + bl, -hh + bl, bl, 180.0)
    line(hw - br, -hh)
    arc(hw - br, -hh + br, br, 270.0)
    line(hw, hh - tr)
    arc(hw - tr, hh - tr, tr, 0.0)
    arr = np.zeros((len(pts), 3))
    arr[:, 0] = [p[0] + cx for p in pts]
    arr[:, 1] = [p[1] + cy for p in pts]
    arr[:, 2] = cz
    return arr


class _BoxShape(VMobject):
    """A layout box's background or border, made over in place on every layout."""

    _css_skip_paint = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.set_points(rounded_rect_points(1.0, 1.0))
        self.set_fill(opacity=0.0)
        self.set_stroke(width=0.0, opacity=0.0)


class Spacer(Mobject):
    """Flexible empty space that expands inside `HStack`, `VStack`, and `FlexBox`."""

    def __init__(self, min_size: UnsignedFloat = 0.0, flex_grow: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.min_size = float(min_size)
        self.flex_grow = float(flex_grow)
        self._is_spacer = True

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="3" y="7" width="5" height="10" rx="1" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect x="9.5" y="7" width="5" height="10" rx="1" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect x="16" y="7" width="5" height="10" rx="1" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


# CSS property -> LayoutBox prop
_CSS_TO_PROP: dict[str, str] = {
    "display": "display",
    "flex-direction": "flex_direction",
    "justify-content": "justify_content",
    "align-items": "align_items",
    "flex-wrap": "flex_wrap",
    "row-gap": "row_gap",
    "column-gap": "column_gap",
    "width": "width",
    "height": "height",
    "min-width": "min_width",
    "min-height": "min_height",
    "max-width": "max_width",
    "max-height": "max_height",
    "grid-template-columns": "columns",
    "grid-template-rows": "rows",
    "background-color": "background_color",
    "background-image": "background_image",
    "background-size": "background_size",
    "background-position": "background_position",
    "background-repeat": "background_repeat",
    "border-color": "border_color",
    "border-width": "border_width",
    "border-style": "border_style",
    "border-radius": "border_radius",
    "box-shadow": "box_shadow",
    "opacity": "opacity",
    "flex-grow": "flex_grow",
    "flex-shrink": "flex_shrink",
    "flex-basis": "flex_basis",
    "align-self": "align_self",
    "overflow": "overflow",
    "backdrop-filter": "backdrop_filter",
    "filter": "filter",
    "visibility": "visibility",
}
_CORNER_PROPS = (
    "border-top-left-radius", "border-top-right-radius",
    "border-bottom-right-radius", "border-bottom-left-radius",
)


class LayoutBox(Group):
    """
    Base reactive declarative layout container.

    Internally holds a `ReactiveStore` of layout/style props and a `State` for its
    children list, automatically running a reactive `Effect` to recompute background
    geometry, GPU shader fills, borders, and child positions whenever any signal changes.
    """

    _is_layout_box: bool = True

    def __init__(
        self,
        *children: Mobject,
        display: str | State = "flex",
        flex_direction: str | State = "column",
        justify_content: str | State = "center",
        align_items: str | State = "center",
        flex_wrap: str | State = "nowrap",
        gap: float | str | State = 0.2,
        row_gap: float | str | State | None = None,
        column_gap: float | str | State | None = None,
        padding: float | str | Sequence[float] | State = 0.0,
        margin: float | str | Sequence[float] | State = 0.0,
        width: float | str | State | None = None,
        height: float | str | State | None = None,
        min_width: float | str | State | None = None,
        min_height: float | str | State | None = None,
        max_width: float | str | State | None = None,
        max_height: float | str | State | None = None,
        columns: int | str | State | None = None,
        rows: int | str | State | None = None,
        background: Any = None,
        background_color: Any = None,
        background_image: Any = None,
        background_size: str | State = "cover",
        background_position: str | tuple[float, float] | State = (0.5, 0.5),
        background_repeat: str | State = "no-repeat",
        border_color: Any = None,
        border_width: float | str | State = 0.0,
        border_style: str | State = "solid",
        border_radius: float | str | Sequence[float] | State = 0.0,
        box_shadow: str | State | None = None,
        opacity: Opacity | State = 1.0,
        flex_grow: float | State = 0.0,
        flex_shrink: float | State = 1.0,
        flex_basis: float | str | State | None = None,
        align_self: str | State | None = None,
        overflow: str | State = "visible",
        backdrop_filter: str | State | None = None,
        filter: str | State | None = None,
        visibility: str | State = "visible",
        css_class: str | Sequence[str] | None = None,
        css_id: str | None = None,
        style: str | dict[str, Any] | None = None,
        stylesheet: str | StyleSheet | None = None,
        viewport: tuple[float, float] = DEFAULT_VIEWPORT,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._viewport = viewport
        self._bg_mobject: Mobject | None = None
        self._border_mobject: Mobject | None = None
        self._has_laid_out: bool = False
        self._layout_wh: tuple[float, float] = (0.0, 0.0)
        self._layout_override_w: float | None = None
        self._layout_override_h: float | None = None
        self._layout_suspended: bool = False
        self._anchor = VectorizedPoint()
        self._anchor.set_stroke(width=0.0, opacity=0.0)
        self._anchor._css_skip_paint = True
        self._bg_shape = _BoxShape()
        self._border_shape = _BoxShape()
        self._clip_shape = _BoxShape()
        self._inset_shape = _BoxShape()
        self._dashed_border: Mobject | None = None
        self._css_version: State[int] = State(0, name="css_version")
        self._children_state: State[list[Mobject]] = State(list(children), name="children")

        initial = dict(
            display=display,
            flex_direction=flex_direction,
            justify_content=justify_content,
            align_items=align_items,
            flex_wrap=flex_wrap,
            gap=gap,
            row_gap=row_gap,
            column_gap=column_gap,
            padding=padding,
            margin=margin,
            width=width,
            height=height,
            min_width=min_width,
            min_height=min_height,
            max_width=max_width,
            max_height=max_height,
            columns=columns,
            rows=rows,
            background=background,
            background_color=background_color,
            background_image=background_image,
            background_size=background_size,
            background_position=background_position,
            background_repeat=background_repeat,
            border_color=border_color,
            border_width=border_width,
            border_style=border_style,
            border_radius=border_radius,
            box_shadow=box_shadow,
            opacity=opacity,
            flex_grow=flex_grow,
            flex_shrink=flex_shrink,
            flex_basis=flex_basis,
            align_self=align_self,
            overflow=overflow,
            backdrop_filter=backdrop_filter,
            filter=filter,
            visibility=visibility,
        )
        # Store all layout/style properties in a ReactiveStore (preserving any passed State)
        self.props = ReactiveStore(**initial)
        # What CSS falls back to when a rule that set a prop no longer applies
        self._prop_defaults = {
            k: (v.peek() if isinstance(v, (State, Computed)) else v) for k, v in initial.items()
        }
        self._css_set_props: frozenset[str] = frozenset()

        # Attach CSS metadata
        if css_class:
            if isinstance(css_class, str):
                add_class(self, css_class)
            else:
                add_class(self, *css_class)
        if css_id:
            set_id(self, css_id)
        if style:
            set_css_style(self, style)

        self._stylesheet: StyleSheet | None = (
            stylesheet if isinstance(stylesheet, StyleSheet)
            else (StyleSheet(stylesheet) if isinstance(stylesheet, str) else None)
        )

        # Reactive effect: automatically re-runs whenever any State in props/children changes
        self._layout_effect = Effect(self._run_layout_effect, name=f"layout:{type(self).__name__}")

        if self._stylesheet is not None:
            apply_css(self, self._stylesheet, viewport=self._viewport)
        elif style:
            # Inline styles alone still style the box
            _css.restyle(self)

    # ------------------------------------------------------------------
    # Children management (reactive)
    # ------------------------------------------------------------------

    @property
    def layout_children(self) -> list[Mobject]:
        return self._children_state.peek()

    def set_children(self, *children: Mobject) -> LayoutBox:
        self._children_state.set(list(children), force=True)
        self._restyle_if_bound()
        return self

    def add_child(self, *children: Mobject) -> LayoutBox:
        cur = list(self._children_state.peek())
        cur.extend(children)
        self._children_state.set(cur, force=True)
        self._restyle_if_bound()
        return self

    def insert_child(self, index: int, *children: Mobject) -> LayoutBox:
        cur = list(self._children_state.peek())
        for k, c in enumerate(children):
            cur.insert(index + k, c)
        self._children_state.set(cur, force=True)
        self._restyle_if_bound()
        return self

    def remove_child(self, child: Mobject) -> LayoutBox:
        cur = [c for c in self._children_state.peek() if c is not child]
        self._children_state.set(cur, force=True)
        self._restyle_if_bound()
        return self

    def move_child(self, child: Mobject, index: int) -> LayoutBox:
        cur = [c for c in self._children_state.peek() if c is not child]
        cur.insert(max(0, min(index, len(cur))), child)
        self._children_state.set(cur, force=True)
        self._restyle_if_bound()
        return self

    def _restyle_if_bound(self) -> None:
        # New children (or new places among siblings) can match other rules
        root = _css.find_css_root(self)
        if root is not None and root._css_binding.live and not _css._RESTYLING:
            if _css._BATCH_DEPTH > 0:
                if not any(r is root for r in _css._PENDING_ROOTS):
                    _css._PENDING_ROOTS.append(root)
            else:
                _css.restyle(root)

    def set_prop(self, key: str, value: Any) -> LayoutBox:
        self.props[key] = value
        return self

    def dispose(self) -> None:
        self._layout_effect.dispose()

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def get_layout_rect(self) -> tuple[np.ndarray, float, float] | None:
        """(center, width, height) of the box itself, as laid out (untransformed)."""
        if not self._has_laid_out:
            return None
        return self._anchor.get_center().copy(), self._layout_wh[0], self._layout_wh[1]

    def get_own_opacity(self) -> float:
        try:
            op = float(_read_signal(self.props.opacity))
        except (TypeError, ValueError):
            op = 1.0
        vis = str(_read_signal(self.props.visibility) or "visible").strip().lower()
        if vis in ("hidden", "collapse"):
            return 0.0
        return max(0.0, min(1.0, op))

    # ------------------------------------------------------------------
    # CSS Bridge
    # ------------------------------------------------------------------

    def _apply_computed_css(self, computed: dict[str, str], viewport: tuple[float, float]) -> None:
        self._viewport = viewport
        vw, vh = viewport
        set_now: set[str] = set()
        with batch():
            for css_k, prop_k in _CSS_TO_PROP.items():
                if css_k in computed:
                    self.props[prop_k] = computed[css_k]
                    set_now.add(prop_k)
            if "background" in computed and "background-color" not in computed and "background-image" not in computed:
                self.props["background"] = computed["background"]
                set_now.add("background")
            if any(k in computed for k in _CORNER_PROPS):
                base = computed.get("border-radius", "0").split()
                b4 = (base * 4)[:4] if len(base) == 1 else (base + base[-1:] * 4)[:4]
                vals = [computed.get(k, b4[i]) for i, k in enumerate(_CORNER_PROPS)]
                self.props["border_radius"] = " ".join(vals)
                set_now.add("border_radius")
            if any(k in computed for k in ("padding-top", "padding-right", "padding-bottom", "padding-left")):
                self.props["padding"] = tuple(
                    parse_length(computed.get(f"padding-{s}", "0"), parent_size=vw, viewport_w=vw, viewport_h=vh) or 0.0
                    for s in ("top", "right", "bottom", "left")
                )
                set_now.add("padding")
            if any(k in computed for k in ("margin-top", "margin-right", "margin-bottom", "margin-left")):
                self.props["margin"] = tuple(
                    parse_length(computed.get(f"margin-{s}", "0"), parent_size=vw, viewport_w=vw, viewport_h=vh) or 0.0
                    for s in ("top", "right", "bottom", "left")
                )
                set_now.add("margin")
            # Props a rule set before but no rule sets any more go back to their defaults
            for prop_k in self._css_set_props - set_now:
                self.props[prop_k] = self._prop_defaults.get(prop_k)
        self._css_set_props = frozenset(set_now)

    def relayout(self) -> LayoutBox:
        self._do_layout()
        return self

    # ------------------------------------------------------------------
    # Core Reactive Layout Engine (Flexbox, Grid, ZStack, Box Model)
    # ------------------------------------------------------------------

    _SIGNAL_KEYS = (
        "display", "flex_direction", "justify_content", "align_items", "flex_wrap", "gap",
        "row_gap", "column_gap", "padding", "margin", "width", "height", "min_width",
        "min_height", "max_width", "max_height", "columns", "rows", "background",
        "background_color", "background_image", "background_size", "background_position",
        "background_repeat", "border_color", "border_width", "border_style", "border_radius",
        "box_shadow", "opacity", "flex_grow", "flex_shrink", "flex_basis", "align_self",
        "overflow", "backdrop_filter", "filter", "visibility",
    )

    def _run_layout_effect(self) -> None:
        # Read all reactive signals so Effect subscribes to every prop & child list
        _ = self._css_version.get()
        _ = self._children_state.get()
        for key in self._SIGNAL_KEYS:
            _read_signal(self.props.signal(key).get())
        if _css._RESTYLING or self._layout_suspended:
            # A restyle lays every box out itself, children first
            return

        def run() -> None:
            self._do_layout()
            # A box whose size changed moves its siblings: lay the parents out again
            parent = self._live_layout_parent()
            seen = 0
            while parent is not None and seen < 64:
                parent._do_layout()
                parent = parent._live_layout_parent()
                seen += 1

        if self._has_laid_out:
            with_untransformed(self, run, self._viewport)
        else:
            run()

    def _live_layout_parent(self) -> LayoutBox | None:
        parent = getattr(self, "_layout_parent", None)
        if parent is None or not getattr(parent, "_is_layout_box", False):
            return None
        if not any(c is self for c in parent.layout_children):
            return None
        return parent

    def _child_is_displayed(self, child: Mobject) -> bool:
        if getattr(child, "_css_display_none", False):
            return False
        if getattr(child, "_is_layout_box", False):
            with untrack():
                d = str(_read_signal(child.props.display) or "flex").strip().lower()
            return d != "none"
        return True

    def _child_is_absolute(self, child: Mobject) -> bool:
        return str(getattr(child, "_css_position", None) or "").lower() in ("absolute", "fixed")

    def _measure_child(self, child: Mobject) -> tuple[float, float]:
        if getattr(child, "_is_spacer", False):
            ms = float(getattr(child, "min_size", 0.0))
            return (ms, ms)
        if is_transformed(child):
            return layout_size(child)
        if getattr(child, "_is_layout_box", False):
            r = child.get_layout_rect()
            if r is not None:
                return (r[1], r[2])
        return (float(child.get_width()), float(child.get_height()))

    def _child_margins(self, child: Mobject) -> tuple[float, float, float, float]:
        if getattr(child, "_is_layout_box", False):
            with untrack():
                m = _read_signal(child.props.margin)
            sides = _parse_four_sides(m, self._viewport)
            if any(sides):
                return sides
        return tuple(getattr(child, "_css_margin", None) or (0.0, 0.0, 0.0, 0.0))  # type: ignore[return-value]

    def _place_child(self, child: Mobject, point: np.ndarray) -> None:
        if getattr(child, "_is_spacer", False):
            child.move_to(point)
            return
        xf = getattr(child, "_css_xf", None)
        if xf and xf.get("applied"):
            child.move_to(np.asarray(point) + xf["c_off"])
        elif getattr(child, "_is_layout_box", False) and child._has_laid_out:
            child.shift(np.asarray(point) - child._anchor.get_center())
        else:
            child.move_to(point)
        if getattr(child, "_is_layout_box", False):
            child._layout_parent = self

    def _child_flex_grow(self, child: Mobject) -> float:
        if getattr(child, "_is_spacer", False):
            return float(getattr(child, "flex_grow", 1.0))
        if getattr(child, "_is_layout_box", False):
            with untrack():
                g = _read_signal(child.props.flex_grow)
            try:
                return float(g or 0.0)
            except (TypeError, ValueError):
                return 0.0
        return float(getattr(child, "flex_grow", 0.0) or 0.0)

    def _child_flex_shrink(self, child: Mobject) -> float:
        if getattr(child, "_is_layout_box", False):
            with untrack():
                s = _read_signal(child.props.flex_shrink)
            try:
                return float(1.0 if s is None else s)
            except (TypeError, ValueError):
                return 1.0
        return 0.0  # leaves cannot be squeezed

    def _child_align_self(self, child: Mobject) -> str | None:
        if getattr(child, "_is_layout_box", False):
            with untrack():
                a = _read_signal(child.props.align_self)
            return str(a).strip().lower() if a else None
        a = getattr(child, "_css_align_self", None)
        return str(a).strip().lower() if a else None

    def _resize_child_box(self, child: Mobject, w: float | None, h: float | None) -> None:
        if not getattr(child, "_is_layout_box", False):
            return
        if child._layout_override_w == w and child._layout_override_h == h:
            return
        child._layout_override_w = w
        child._layout_override_h = h
        child._do_layout()

    def _do_layout(self) -> None:
        with untrack():
            self._do_layout_untracked()

    def _do_layout_untracked(self) -> None:
        children = list(self._children_state.peek())
        vw, vh = self._viewport
        P = self.props

        display = str(_read_signal(P.display) or "flex").strip().lower()
        flex_dir = str(_read_signal(P.flex_direction) or "column").strip().lower()
        justify = str(_read_signal(P.justify_content) or "center").strip().lower()
        align = str(_read_signal(P.align_items) or "center").strip().lower()
        wrap = str(_read_signal(P.flex_wrap) or "nowrap").strip().lower()

        gap_val = parse_length(_read_signal(P.gap), viewport_w=vw, viewport_h=vh) or 0.0
        row_gap_raw = _read_signal(P.row_gap)
        col_gap_raw = _read_signal(P.column_gap)
        row_gap = parse_length(row_gap_raw, viewport_w=vw, viewport_h=vh) if row_gap_raw is not None else gap_val
        col_gap = parse_length(col_gap_raw, viewport_w=vw, viewport_h=vh) if col_gap_raw is not None else gap_val
        row_gap = row_gap or 0.0
        col_gap = col_gap or 0.0

        pt, pr, pb, pl = _parse_four_sides(_read_signal(P.padding), self._viewport)

        expl_w = self._layout_override_w if self._layout_override_w is not None else \
            parse_length(_read_signal(P.width), parent_size=vw, viewport_w=vw, viewport_h=vh)
        expl_h = self._layout_override_h if self._layout_override_h is not None else \
            parse_length(_read_signal(P.height), parent_size=vh, viewport_w=vw, viewport_h=vh)
        min_w = parse_length(_read_signal(P.min_width), parent_size=vw, viewport_w=vw, viewport_h=vh)
        min_h = parse_length(_read_signal(P.min_height), parent_size=vh, viewport_w=vw, viewport_h=vh)
        max_w = parse_length(_read_signal(P.max_width), parent_size=vw, viewport_w=vw, viewport_h=vh)
        max_h = parse_length(_read_signal(P.max_height), parent_size=vh, viewport_w=vw, viewport_h=vh)
        if expl_w is not None:
            expl_w = max(min_w or 0.0, min(expl_w, max_w if max_w is not None else expl_w))
        if expl_h is not None:
            expl_h = max(min_h or 0.0, min(expl_h, max_h if max_h is not None else expl_h))

        # Where the box sits stays put across relayouts
        anchor_center = (
            self._anchor.get_center().copy() if self._has_laid_out else ORIGIN.copy()
        )

        if display == "none":
            self.set_submobjects([self._anchor])
            self._anchor.move_to(anchor_center)
            self._layout_wh = (0.0, 0.0)
            self._has_laid_out = True
            return

        shown = [c for c in children if self._child_is_displayed(c)]
        in_flow = [c for c in shown if not self._child_is_absolute(c)]
        absolute = [c for c in shown if self._child_is_absolute(c)]
        visible_children = [c for c in in_flow if not getattr(c, "_is_spacer", False)]

        if display == "grid":
            content_w, content_h = self._layout_grid(
                in_flow, _read_signal(P.columns), col_gap, row_gap, expl_w, expl_h, pt, pr, pb, pl, align, justify
            )
        elif display == "zstack":
            content_w, content_h = self._layout_zstack(
                visible_children, expl_w, expl_h, pt, pr, pb, pl, align, justify
            )
        else:
            content_w, content_h = self._layout_flex(
                in_flow, flex_dir, justify, align, wrap, col_gap, row_gap, expl_w, expl_h, pt, pr, pb, pl
            )

        total_w = expl_w if expl_w is not None else (content_w + pl + pr)
        total_h = expl_h if expl_h is not None else (content_h + pt + pb)
        if min_w is not None:
            total_w = max(total_w, min_w)
        if min_h is not None:
            total_h = max(total_h, min_h)
        if max_w is not None:
            total_w = min(total_w, max_w)
        if max_h is not None:
            total_h = min(total_h, max_h)
        total_w = max(total_w, 1e-4)
        total_h = max(total_h, 1e-4)

        # Children were laid out about the origin; put the whole thing back in place
        self._anchor.move_to(ORIGIN)
        self._layout_wh = (total_w, total_h)
        self._has_laid_out = True

        for c in absolute:
            self._place_absolute(c, total_w, total_h)

        shapes = self._update_background(total_w, total_h)

        ordered = sorted(
            enumerate(visible_children + absolute),
            key=lambda ic: (int(getattr(ic[1], "_css_z", None) or 0), ic[0]),
        )
        new_subs: list[Mobject] = [self._anchor, *shapes]
        new_subs.extend(c for _, c in ordered)
        if self._clip_active():
            new_subs.append(self._clip_shape)
        self.set_submobjects(new_subs)
        self._sync_clip(self._clip_active())

        delta = anchor_center - self._anchor.get_center()
        if np.any(delta):
            self.shift(delta)

        propagate_opacity(self)

    def _place_absolute(self, child: Mobject, total_w: float, total_h: float) -> None:
        vw, vh = self._viewport
        offs = getattr(child, "_css_offsets", None) or {}
        if "inset" in offs:
            parts = str(offs["inset"]).split()
            sides = (parts * 4)[:4] if len(parts) == 1 else (parts + parts[-1:] * 4)[:4]
            offs = dict(zip(("top", "right", "bottom", "left"), sides), **{k: v for k, v in offs.items() if k != "inset"})
        cw, ch = self._measure_child(child)

        def L(key: str, ref: float) -> float | None:
            if key not in offs:
                return None
            v = str(offs[key]).strip().lower()
            if v == "auto":
                return None
            return parse_length(v, parent_size=ref, viewport_w=vw, viewport_h=vh)

        left, right = L("left", total_w), L("right", total_w)
        top, bottom = L("top", total_h), L("bottom", total_h)
        if left is not None:
            x = -total_w / 2 + left + cw / 2
        elif right is not None:
            x = total_w / 2 - right - cw / 2
        else:
            x = 0.0
        if top is not None:
            y = total_h / 2 - top - ch / 2
        elif bottom is not None:
            y = -total_h / 2 + bottom + ch / 2
        else:
            y = 0.0
        self._place_child(child, np.array([x, y, 0.0]))

    def _layout_flex(
        self,
        children: list[Mobject],
        flex_dir: str,
        justify: str,
        align: str,
        wrap: str,
        col_gap: float,
        row_gap: float,
        expl_w: float | None,
        expl_h: float | None,
        pt: float,
        pr: float,
        pb: float,
        pl: float,
    ) -> tuple[float, float]:
        if not children:
            return (0.0, 0.0)

        is_row = flex_dir.startswith("row")
        is_reverse = flex_dir.endswith("reverse")
        ordered = list(reversed(children)) if is_reverse else list(children)
        main_gap = col_gap if is_row else row_gap
        cross_gap = row_gap if is_row else col_gap
        vw, vh = self._viewport

        # Natural sizes: boxes first lose any size a previous layout forced on them
        for c in ordered:
            if getattr(c, "_is_layout_box", False) and (c._layout_override_w is not None or c._layout_override_h is not None):
                self._resize_child_box(c, None, None)
        for c in ordered:
            if getattr(c, "_is_layout_box", False):
                with untrack():
                    basis = _read_signal(c.props.flex_basis)
                if basis not in (None, "auto", "content"):
                    b = parse_length(basis, parent_size=(expl_w or vw) if is_row else (expl_h or vh), viewport_w=vw, viewport_h=vh)
                    if b is not None:
                        self._resize_child_box(c, b if is_row else None, None if is_row else b)
        sizes = [self._measure_child(c) for c in ordered]
        margins = [self._child_margins(c) for c in ordered]
        # Outer sizes, margins included: (main, cross)
        outer = []
        for (cw, ch), (mt, mr, mb, ml) in zip(sizes, margins):
            if is_row:
                outer.append([cw + ml + mr, ch + mt + mb])
            else:
                outer.append([ch + mt + mb, cw + ml + mr])
        grows = [self._child_flex_grow(c) for c in ordered]
        shrinks = [self._child_flex_shrink(c) for c in ordered]

        avail_main = (
            (expl_w - pl - pr) if (is_row and expl_w is not None)
            else ((expl_h - pt - pb) if (not is_row and expl_h is not None) else None)
        )
        lines: list[list[int]] = []
        if wrap in ("wrap", "wrap-reverse") and avail_main is not None and avail_main > 0:
            cur_line: list[int] = []
            cur_len = 0.0
            for idx in range(len(ordered)):
                ms = outer[idx][0]
                add_len = ms + (main_gap if cur_line else 0.0)
                if cur_line and cur_len + add_len > avail_main + 1e-6:
                    lines.append(cur_line)
                    cur_line = [idx]
                    cur_len = ms
                else:
                    cur_line.append(idx)
                    cur_len += add_len
            if cur_line:
                lines.append(cur_line)
            if wrap == "wrap-reverse":
                lines.reverse()
        else:
            lines = [list(range(len(ordered)))]

        # Grow / shrink: final main sizes per item
        final_main = [o[0] for o in outer]
        if avail_main is not None:
            for line in lines:
                used = sum(outer[i][0] for i in line) + main_gap * max(0, len(line) - 1)
                free = avail_main - used
                if free > 1e-9:
                    tg = sum(grows[i] for i in line)
                    if tg > 0:
                        for i in line:
                            final_main[i] = outer[i][0] + free * grows[i] / tg
                elif free < -1e-9:
                    weights = {i: shrinks[i] * outer[i][0] for i in line}
                    tw = sum(weights.values())
                    if tw > 0:
                        for i in line:
                            final_main[i] = max(0.0, outer[i][0] + free * weights[i] / tw)

        line_mains: list[float] = []
        line_crosses: list[float] = []
        for line in lines:
            m_sum = sum(final_main[i] for i in line) + main_gap * max(0, len(line) - 1)
            c_max = max((outer[i][1] for i in line), default=0.0)
            line_mains.append(m_sum)
            line_crosses.append(c_max)

        content_main = max(line_mains) if line_mains else 0.0
        content_cross = sum(line_crosses) + cross_gap * max(0, len(lines) - 1)

        box_main = avail_main if avail_main is not None else content_main
        avail_cross = (
            (expl_h - pt - pb) if (is_row and expl_h is not None)
            else ((expl_w - pl - pr) if (not is_row and expl_w is not None) else content_cross)
        )
        box_cross = max(avail_cross, content_cross)
        if len(lines) == 1:
            line_crosses = [box_cross]

        # Boxes that grow, shrink or stretch are laid out again at their final size
        for line_idx, line in enumerate(lines):
            for i in line:
                c = ordered[i]
                if not getattr(c, "_is_layout_box", False):
                    continue
                mt, mr, mb, ml = margins[i]
                m_main = (ml + mr) if is_row else (mt + mb)
                m_cross = (mt + mb) if is_row else (ml + mr)
                new_main = final_main[i] - m_main
                cur_main = sizes[i][0] if is_row else sizes[i][1]
                a_self = self._child_align_self(c) or align
                stretch = a_self == "stretch"
                with untrack():
                    has_cross = _read_signal(c.props.height if is_row else c.props.width) is not None
                new_cross = (line_crosses[line_idx] - m_cross) if (stretch and not has_cross) else None
                main_changed = abs(new_main - cur_main) > 1e-6
                if main_changed or new_cross is not None:
                    w = (new_main if main_changed else None) if is_row else new_cross
                    h = new_cross if is_row else (new_main if main_changed else None)
                    self._resize_child_box(c, w, h)
                    sizes[i] = self._measure_child(c)

        total_w = (box_main + pl + pr) if is_row else (box_cross + pl + pr)
        total_h = (box_cross + pt + pb) if is_row else (box_main + pt + pb)
        left_edge = -total_w / 2.0 + pl
        top_edge = total_h / 2.0 - pt

        cross_cursor = 0.0
        for line_idx, line in enumerate(lines):
            line_cross = line_crosses[line_idx]
            free_main = max(0.0, box_main - line_mains[line_idx])
            n_items = len(line)
            start_offset = 0.0
            eff_gap = main_gap
            if justify in ("center",):
                start_offset = free_main / 2.0
            elif justify in ("flex-end", "end", "right", "bottom"):
                start_offset = free_main
            elif justify == "space-between" and n_items > 1:
                eff_gap = main_gap + free_main / (n_items - 1)
            elif justify == "space-between" and n_items == 1:
                start_offset = 0.0
            elif justify == "space-around" and n_items > 0:
                pad = free_main / n_items
                start_offset = pad / 2.0
                eff_gap = main_gap + pad
            elif justify == "space-evenly" and n_items > 0:
                pad = free_main / (n_items + 1)
                start_offset = pad
                eff_gap = main_gap + pad

            main_cursor = start_offset
            for i in line:
                child = ordered[i]
                cw, ch = sizes[i]
                mt, mr, mb, ml = margins[i]
                ms = final_main[i]
                cs = (ch + mt + mb) if is_row else (cw + ml + mr)

                c_align = self._child_align_self(child) or align
                if c_align in ("flex-start", "start", "top", "left", "self-start"):
                    cross_off = cs / 2.0
                elif c_align in ("flex-end", "end", "bottom", "right", "self-end"):
                    cross_off = line_cross - cs / 2.0
                else:  # center, stretch, baseline
                    cross_off = line_cross / 2.0

                if is_row:
                    cx = left_edge + main_cursor + ms / 2.0 + (ml - mr) / 2.0
                    cy = top_edge - (cross_cursor + cross_off) + (mb - mt) / 2.0
                else:
                    cx = left_edge + (cross_cursor + cross_off) + (ml - mr) / 2.0
                    cy = top_edge - (main_cursor + ms / 2.0) + (mb - mt) / 2.0
                self._place_child(child, np.array([cx, cy, 0.0]))

                main_cursor += ms + eff_gap

            cross_cursor += line_cross + cross_gap

        return (content_main, content_cross) if is_row else (content_cross, content_main)

    def _layout_zstack(
        self,
        children: list[Mobject],
        expl_w: float | None,
        expl_h: float | None,
        pt: float,
        pr: float,
        pb: float,
        pl: float,
        align: str,
        justify: str,
    ) -> tuple[float, float]:
        if not children:
            return (0.0, 0.0)
        sizes = [self._measure_child(c) for c in children]
        cw = max(s[0] for s in sizes)
        ch = max(s[1] for s in sizes)
        box_w = (expl_w - pl - pr) if expl_w is not None else cw
        box_h = (expl_h - pt - pb) if expl_h is not None else ch
        off_x = (pl - pr) / 2.0
        off_y = (pb - pt) / 2.0
        for c, (w, h) in zip(children, sizes):
            x = 0.0
            y = 0.0
            if justify in ("flex-start", "start", "left"):
                x = -box_w / 2.0 + w / 2.0
            elif justify in ("flex-end", "end", "right"):
                x = box_w / 2.0 - w / 2.0
            if align in ("flex-start", "start", "top"):
                y = box_h / 2.0 - h / 2.0
            elif align in ("flex-end", "end", "bottom"):
                y = -box_h / 2.0 + h / 2.0
            self._place_child(c, np.array([x + off_x, y + off_y, 0.0]))
        return (cw, ch)

    def _parse_grid_tracks(self, spec: Any, fallback_count: UnsignedInt) -> list[tuple[str, float]]:
        """Parse CSS `grid-template-columns` (e.g. `3`, `'1fr 2fr'`, `'repeat(3, 1fr)'`)."""
        if spec is None:
            return [("fr", 1.0)] * max(1, fallback_count)
        if isinstance(spec, int):
            return [("fr", 1.0)] * max(1, spec)
        s = str(spec).strip().lower()
        if s.isdigit():
            return [("fr", 1.0)] * max(1, int(s))
        s = re.sub(
            r"repeat\(\s*(\d+)\s*,\s*([^()]+(?:\([^()]*\)[^()]*)*)\)",
            lambda m: " ".join([m.group(2).strip()] * int(m.group(1))),
            s,
        )
        tracks: list[tuple[str, float]] = []
        vw, vh = self._viewport
        for tok in s.split():
            if tok.endswith("fr"):
                tracks.append(("fr", float(tok[:-2])))
            elif tok in ("auto", "min-content", "max-content"):
                tracks.append(("auto", 0.0))
            else:
                val = parse_length(tok, viewport_w=vw, viewport_h=vh)
                tracks.append(("fixed", val if val is not None else 1.0))
        return tracks or [("fr", 1.0)] * max(1, fallback_count)

    def _layout_grid(
        self,
        children: list[Mobject],
        columns_prop: Any,
        col_gap: float,
        row_gap: float,
        expl_w: float | None,
        expl_h: float | None,
        pt: float,
        pr: float,
        pb: float,
        pl: float,
        align: str,
        justify: str,
    ) -> tuple[float, float]:
        visible = [c for c in children if not getattr(c, "_is_spacer", False)]
        if not visible:
            return (0.0, 0.0)
        tracks = self._parse_grid_tracks(columns_prop, fallback_count=2)
        n_cols = len(tracks)
        n_rows = (len(visible) + n_cols - 1) // n_cols

        sizes = [self._measure_child(c) for c in visible]
        col_w = [0.0] * n_cols
        row_h = [0.0] * n_rows
        for idx, (w, h) in enumerate(sizes):
            r, c = divmod(idx, n_cols)
            col_w[c] = max(col_w[c], w)
            row_h[r] = max(row_h[r], h)

        fixed_total = 0.0
        fr_total = 0.0
        for c, (kind, val) in enumerate(tracks):
            if kind == "fixed":
                col_w[c] = val
                fixed_total += val
            elif kind == "fr":
                fr_total += val
            else:
                fixed_total += col_w[c]

        if expl_w is not None and fr_total > 0:
            avail = max(0.0, expl_w - pl - pr - col_gap * max(0, n_cols - 1) - fixed_total)
            for c, (kind, val) in enumerate(tracks):
                if kind == "fr":
                    col_w[c] = avail * (val / fr_total)
        elif fr_total > 0:
            unit_fr = max(
                (col_w[c] / val for c, (kind, val) in enumerate(tracks) if kind == "fr" and val > 0),
                default=0.0,
            )
            for c, (kind, val) in enumerate(tracks):
                if kind == "fr":
                    col_w[c] = unit_fr * val

        content_w = sum(col_w) + col_gap * max(0, n_cols - 1)
        content_h = sum(row_h) + row_gap * max(0, n_rows - 1)
        total_w = expl_w if expl_w is not None else (content_w + pl + pr)
        total_h = expl_h if expl_h is not None else (content_h + pt + pb)

        left_edge = -total_w / 2.0 + pl
        top_edge = total_h / 2.0 - pt

        col_x = []
        cx = left_edge
        for w in col_w:
            col_x.append(cx)
            cx += w + col_gap

        row_y = []
        cy = top_edge
        for h in row_h:
            row_y.append(cy)
            cy -= h + row_gap

        for idx, child in enumerate(visible):
            r, c = divmod(idx, n_cols)
            cell_w, cell_h = col_w[c], row_h[r]
            w, h = sizes[idx]
            if getattr(child, "_is_layout_box", False) and (justify == "stretch" or align == "stretch"):
                self._resize_child_box(
                    child, cell_w if justify == "stretch" else None, cell_h if align == "stretch" else None,
                )
                w, h = self._measure_child(child)
            if justify in ("flex-start", "start", "left"):
                px = col_x[c] + w / 2.0
            elif justify in ("flex-end", "end", "right"):
                px = col_x[c] + cell_w - w / 2.0
            else:
                px = col_x[c] + cell_w / 2.0

            if align in ("flex-start", "start", "top"):
                py = row_y[r] - h / 2.0
            elif align in ("flex-end", "end", "bottom"):
                py = row_y[r] - cell_h + h / 2.0
            else:
                py = row_y[r] - cell_h / 2.0

            self._place_child(child, np.array([px, py, 0.0]))

        return (content_w, content_h)

    # ------------------------------------------------------------------
    # Background, border, shadows, clipping
    # ------------------------------------------------------------------

    def _clip_active(self) -> bool:
        ov = str(_read_signal(self.props.overflow) or "visible").strip().lower()
        return ov in ("hidden", "clip", "scroll", "auto")

    def refresh_own_paint(self) -> None:
        """Paint the background again (e.g. after the inherited opacity changed)."""
        if not self._has_laid_out:
            return
        inh = float(getattr(self, "_inherited_opacity", 1.0))
        if getattr(self, "_painted_inherited", None) == inh:
            return

        def run() -> None:
            with untrack():
                self._update_background(*self._layout_wh)

        with_untransformed(self, run, self._viewport)

    def _update_background(self, width: float, height: float) -> list[Mobject]:
        """Make the background, border and shadows over in place; the shapes to show."""
        P = self.props
        vw, vh = self._viewport
        center = self._anchor.get_center()
        bg_prop = _read_signal(P.background)
        bg_col_prop = _read_signal(P.background_color)
        bg_img_prop = _read_signal(P.background_image)
        bg_size = str(_read_signal(P.background_size) or "cover")
        bg_pos = _read_signal(P.background_position)
        bg_rep = str(_read_signal(P.background_repeat) or "no-repeat")
        border_col = _read_signal(P.border_color)
        border_w_raw = _read_signal(P.border_width)
        border_style = str(_read_signal(P.border_style) or "solid").strip().lower()
        box_shadow = _read_signal(P.box_shadow)
        backdrop = _read_signal(P.backdrop_filter)
        filt = _read_signal(P.filter)

        self._painted_inherited = float(getattr(self, "_inherited_opacity", 1.0))
        factor = self.get_own_opacity() * self._painted_inherited
        bw = css_px(border_w_raw, self._viewport)
        radii = _parse_radii(_read_signal(P.border_radius), self._viewport, width, height)
        pts = rounded_rect_points(width, height, radii, center)

        bg_source = bg_img_prop if bg_img_prop not in (None, "none") else (bg_prop if bg_prop is not None else bg_col_prop)
        has_bg = bg_source is not None and str(bg_source).strip().lower() not in ("none", "transparent")
        has_border = border_col is not None and bw > 0.0 and border_style not in ("none", "hidden")
        shadows = parse_shadows(box_shadow) if box_shadow else []
        has_backdrop = bool(backdrop) and str(backdrop).strip().lower() != "none"
        if not has_bg and not has_border and not shadows and not has_backdrop:
            self._bg_mobject = None
            self._border_mobject = None
            if self._clip_active():
                self._clip_shape.set_points(pts)
                self._sync_clip(True)
            else:
                self._sync_clip(False)
            return []

        shape = self._bg_shape
        shape.set_points(pts)
        fill_obj: Any = None
        if isinstance(bg_source, (Gradient, BackgroundImage)):
            fill_obj = bg_source
        elif isinstance(bg_source, str):
            fill_obj = parse_gradient(bg_source)
            if fill_obj is None:
                img = parse_background_image(bg_source)
                if img is not None:
                    img.size = bg_size
                    img.repeat = bg_rep
                    if isinstance(bg_pos, str):
                        img.position = _parse_position_pair(bg_pos)
                    elif isinstance(bg_pos, (tuple, list)) and len(bg_pos) >= 2:
                        img.position = (float(bg_pos[0]), float(bg_pos[1]))
                    fill_obj = img
        shader_wanted = []
        if fill_obj is not None:
            from datacut.css.shader_fill import ShaderFill, _coerce_fill
            shape.set_fill(color="#FFFFFF", opacity=1.0 if factor > 1e-4 else 0.0)
            shader_wanted.append(("cssfill:main", lambda f=fill_obj: ShaderFill(f), {
                "fill": _coerce_fill(fill_obj), "fill_b": None, "mix_alpha": 0.0, "opacity": float(factor),
            }))
        elif has_bg:
            rgba = parse_css_color(bg_source)
            shape.set_fill(color=rgb_to_hex(rgba[:3]), opacity=float(rgba[3]) * factor)
        else:
            shape.set_fill(opacity=0.0)
        _sync_css_vfx(shape, "cssfill:", shader_wanted)

        stroke_w = max(0.5, bw)
        s_rgba = parse_css_color(border_col) if has_border else np.zeros(4)
        separate = has_border and (fill_obj is not None or border_style in ("dashed", "dotted"))
        shapes: list[Mobject] = []
        if has_border and not separate:
            shape.set_stroke(color=rgb_to_hex(s_rgba[:3]), width=stroke_w, opacity=float(s_rgba[3]) * factor)
        else:
            shape.set_stroke(width=0.0, opacity=0.0)

        # Shadows: outer ones as drop shadows, inset ones drawn inside, clipped to the box
        wanted = []
        for i, sh in enumerate(shadows):
            if sh.inset:
                continue
            from datacut.utils.vfx_presets import DropShadow
            wanted.append((f"cssfx:shadow{i}", lambda: DropShadow(), {
                "offset": (float(sh.x), float(-sh.y)),
                "radius": max(0.0, float(sh.blur)),
                "opacity": float(sh.color[3]) * factor,
                "color": rgb_to_hex(sh.color[:3]),
            }))
        if has_backdrop:
            r = 0.0
            for grp in tokenize_value(str(backdrop)):
                for tok in grp:
                    if isinstance(tok, Func) and tok.name == "blur":
                        arg = next((t for g in tok.args for t in g if isinstance(t, Num)), None)
                        if arg is not None:
                            r = css_px(f"{arg.value}{arg.unit}", self._viewport)
            from datacut.utils.vfx_presets import LiquidGlass
            wanted.append(("cssfx:backdrop", lambda: LiquidGlass(), {
                "refraction_power": 0.0, "blur_radius": min(30.0, max(0.0, r / 2.0)),
                "blur_iterations": 2 if r > 0 else 0, "noise": 0.0, "glow_weight": 0.0,
                "highlight": 0.0, "inner_shadow_opacity": 0.0, "zoom": 1.0,
                "show_mobject": True, "opacity": float(factor),
            }))
        if filt and str(filt).strip().lower() != "none":
            from datacut.css.engine import _filter_effects
            wanted.extend(_filter_effects("cssfx:f", str(filt), self._viewport))
        _sync_css_vfx(shape, "cssfx:", wanted)
        self._bg_mobject = shape
        shapes.append(shape)

        inset = [sh for sh in shadows if sh.inset]
        if inset:
            sh = inset[0]
            ins = self._inset_shape
            spread = sh.spread / 100.0
            ins.set_points(rounded_rect_points(
                max(width - 2 * spread, 1e-3), max(height - 2 * spread, 1e-3),
                tuple(max(r - spread, 0.0) for r in radii), center + np.array([sh.x / 100.0, -sh.y / 100.0, 0.0]),
            ))
            ins.set_fill(opacity=0.0)
            ins.set_stroke(color=rgb_to_hex(sh.color[:3]), width=max(1.0, sh.blur * 1.5), opacity=float(sh.color[3]) * factor)
            from datacut.utils.vfx_presets import GaussianBlur
            _sync_css_vfx(ins, "cssfx:", [("cssfx:insetblur", lambda: GaussianBlur(), {"radius": max(0.0, sh.blur / 2.0)})])
            self._clip_shape.set_points(pts)
            self._sync_inset_mask(ins, True)
            shapes.append(ins)
        else:
            self._sync_inset_mask(self._inset_shape, False)

        if separate:
            if border_style in ("dashed", "dotted"):
                from datacut.mobject.types.vectorized_mobject import DashedVMobject
                outline = VMobject()
                outline.set_points(pts)
                perim = 2 * (width + height)
                dash_len = (bw * 3 if border_style == "dashed" else bw * 1.2) / 100.0
                n = max(4, int(perim / max(dash_len * 2, 1e-3)))
                dashed = DashedVMobject(outline, num_dashes=n, positive_space_ratio=0.5 if border_style == "dashed" else 0.35)
                dashed.set_fill(opacity=0.0)
                dashed.set_stroke(color=rgb_to_hex(s_rgba[:3]), width=stroke_w, opacity=float(s_rgba[3]) * factor)
                for sm in dashed.get_family():
                    sm._css_skip_paint = True
                self._dashed_border = dashed
                self._border_mobject = dashed
                shapes.append(dashed)
            else:
                border = self._border_shape
                border.set_points(pts)
                border.set_fill(opacity=0.0)
                border.set_stroke(color=rgb_to_hex(s_rgba[:3]), width=stroke_w, opacity=float(s_rgba[3]) * factor)
                self._border_mobject = border
                shapes.append(border)
        else:
            self._border_mobject = None

        if self._clip_active():
            self._clip_shape.set_points(pts)
            self._sync_clip(True)
        else:
            self._sync_clip(False)
        return shapes

    def _sync_clip(self, on: bool) -> None:
        effects = list(getattr(self, "_vfx_effects", None) or [])
        existing = next((e for e in effects if getattr(e, "mask", None) is self._clip_shape), None)
        if on:
            if existing is None:
                from datacut.utils.vfx_presets import Mask
                self._clip_shape.set_fill(color="#FFFFFF", opacity=1.0)
                self._clip_shape.set_stroke(width=0.0)
                eff = Mask(self._clip_shape)
                self.add_vfx(eff)
            else:
                self._clip_shape.set_hidden(True)
                for mob in self.get_family():
                    prev_group = getattr(mob, "_vfx_group", None)
                    if (
                        prev_group is not None
                        and prev_group is not self
                        and getattr(prev_group, "has_vfx", lambda: False)()
                        and getattr(mob, "_vfx_local", None) is None
                    ):
                        mob._vfx_local = prev_group
                    mob._vfx_group = self
        elif existing is not None:
            self._vfx_effects.remove(existing)
            self._clip_shape.set_hidden(False)
            for mob in self.get_family():
                if getattr(mob, "_vfx_group", None) is self:
                    delattr(mob, "_vfx_group")

    def _sync_inset_mask(self, ins: Mobject, on: bool) -> None:
        effects = list(getattr(ins, "_vfx_effects", None) or [])
        existing = next((e for e in effects if getattr(e, "mask", None) is self._clip_shape), None)
        if on and existing is None:
            from datacut.utils.vfx_presets import Mask
            self._clip_shape.set_fill(color="#FFFFFF", opacity=1.0)
            self._clip_shape.set_stroke(width=0.0)
            eff = Mask(self._clip_shape)
            ins.add_vfx(eff)
        elif not on and existing is not None:
            ins._vfx_effects.remove(existing)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M14.9 2.0Q12.0 2.0 9.1 2.0Q9.1 4.9 9.1 7.9Q12.0 7.9 14.9 7.9Q14.9 4.9 14.9 2.0Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.2 12.3Q15.2 11.7 15.0 11.1Q14.7 10.5 14.3 10.0Q13.8 9.6 13.2 9.3Q12.6 9.1 12.0 9.1Q11.4 9.1 10.8 9.3Q10.2 9.6 9.7 10.0Q9.3 10.5 9.0 11.1Q8.8 11.7 8.8 12.3Q8.8 12.9 9.0 13.5Q9.3 14.1 9.7 14.6Q10.2 15.0 10.8 15.3Q11.4 15.5 12.0 15.5Q12.6 15.5 13.2 15.3Q13.8 15.0 14.3 14.6Q14.7 14.1 15.0 13.5Q15.2 12.9 15.2 12.3Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 16.7Q10.5 19.4 8.9 22.0Q12.0 22.0 15.1 22.0Q13.5 19.4 12.0 16.7Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


# =====================================================================
# Ergonomic Declarative Container Shortcuts
# =====================================================================

class Box(LayoutBox):
    """Generic styled layout container (vertical flex by default)."""
    pass

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M14.9 2.0Q12.0 2.0 9.1 2.0Q9.1 4.9 9.1 7.9Q12.0 7.9 14.9 7.9Q14.9 4.9 14.9 2.0Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.2 12.3Q15.2 11.7 15.0 11.1Q14.7 10.5 14.3 10.0Q13.8 9.6 13.2 9.3Q12.6 9.1 12.0 9.1Q11.4 9.1 10.8 9.3Q10.2 9.6 9.7 10.0Q9.3 10.5 9.0 11.1Q8.8 11.7 8.8 12.3Q8.8 12.9 9.0 13.5Q9.3 14.1 9.7 14.6Q10.2 15.0 10.8 15.3Q11.4 15.5 12.0 15.5Q12.6 15.5 13.2 15.3Q13.8 15.0 14.3 14.6Q14.7 14.1 15.0 13.5Q15.2 12.9 15.2 12.3Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 16.7Q10.5 19.4 8.9 22.0Q12.0 22.0 15.1 22.0Q13.5 19.4 12.0 16.7Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class HStack(LayoutBox):
    """Horizontal declarative flex stack (`flex_direction="row"`)."""

    def __init__(self, *children: Mobject, gap: float | str | State = 0.25, **kwargs):
        kwargs.setdefault("display", "flex")
        kwargs.setdefault("flex_direction", "row")
        kwargs.setdefault("align_items", "center")
        kwargs.setdefault("justify_content", "center")
        super().__init__(*children, gap=gap, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M7.5 9.3Q4.7 9.3 2.0 9.3Q2.0 12.0 2.0 14.7Q4.7 14.7 7.5 14.7Q7.5 12.0 7.5 9.3Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.9 12.0Q14.9 11.4 14.7 10.8Q14.5 10.3 14.0 9.9Q13.6 9.4 13.0 9.2Q12.5 9.0 11.9 9.0Q11.3 9.0 10.7 9.2Q10.2 9.4 9.8 9.9Q9.3 10.3 9.1 10.8Q8.9 11.4 8.9 12.0Q8.9 12.6 9.1 13.2Q9.3 13.7 9.8 14.1Q10.2 14.6 10.7 14.8Q11.3 15.0 11.9 15.0Q12.5 15.0 13.0 14.8Q13.6 14.6 14.0 14.1Q14.5 13.7 14.7 13.2Q14.9 12.6 14.9 12.0Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.1 9.5Q17.7 12.0 16.3 14.5Q19.1 14.5 22.0 14.5Q20.6 12.0 19.1 9.5Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class VStack(LayoutBox):
    """Vertical declarative flex stack (`flex_direction="column"`)."""

    def __init__(self, *children: Mobject, gap: float | str | State = 0.25, **kwargs):
        kwargs.setdefault("display", "flex")
        kwargs.setdefault("flex_direction", "column")
        kwargs.setdefault("align_items", "center")
        kwargs.setdefault("justify_content", "center")
        super().__init__(*children, gap=gap, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M14.9 2.0Q12.0 2.0 9.1 2.0Q9.1 4.9 9.1 7.7Q12.0 7.7 14.9 7.7Q14.9 4.9 14.9 2.0Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.1 12.3Q15.1 11.7 14.9 11.1Q14.7 10.5 14.2 10.1Q13.8 9.6 13.2 9.4Q12.6 9.1 12.0 9.1Q11.4 9.1 10.8 9.4Q10.2 9.6 9.8 10.1Q9.3 10.5 9.1 11.1Q8.9 11.7 8.9 12.3Q8.9 12.9 9.1 13.5Q9.3 14.1 9.8 14.5Q10.2 15.0 10.8 15.2Q11.4 15.4 12.0 15.4Q12.6 15.4 13.2 15.2Q13.8 15.0 14.2 14.5Q14.7 14.1 14.9 13.5Q15.1 12.9 15.1 12.3Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 16.9Q10.5 19.4 9.0 22.0Q12.0 22.0 15.0 22.0Q13.5 19.4 12.0 16.9Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ZStack(LayoutBox):
    """Layered overlay stack (`display="zstack"`)."""

    def __init__(self, *children: Mobject, **kwargs):
        kwargs.setdefault("display", "zstack")
        kwargs.setdefault("align_items", "center")
        kwargs.setdefault("justify_content", "center")
        super().__init__(*children, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M21.1 2.9Q12.0 2.9 2.9 2.9Q2.9 12.0 2.9 21.1Q12.0 21.1 21.1 21.1Q21.1 12.0 21.1 2.9Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 12.0Q22.0 10.0 21.2 8.2Q20.5 6.3 19.1 4.9Q17.7 3.5 15.8 2.8Q14.0 2.0 12.0 2.0Q10.0 2.0 8.2 2.8Q6.3 3.5 4.9 4.9Q3.5 6.3 2.8 8.2Q2.0 10.0 2.0 12.0Q2.0 14.0 2.8 15.8Q3.5 17.7 4.9 19.1Q6.3 20.5 8.2 21.2Q10.0 22.0 12.0 22.0Q14.0 22.0 15.8 21.2Q17.7 20.5 19.1 19.1Q20.5 17.7 21.2 15.8Q22.0 14.0 22.0 12.0Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 3.8Q7.3 12.0 2.6 20.2Q12.0 20.2 21.4 20.2Q16.7 12.0 12.0 3.8Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FlexBox(LayoutBox):
    """Full CSS Flexbox container."""

    def __init__(self, *children: Mobject, **kwargs):
        kwargs.setdefault("display", "flex")
        super().__init__(*children, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M14.9 2.0Q12.0 2.0 9.1 2.0Q9.1 4.9 9.1 7.9Q12.0 7.9 14.9 7.9Q14.9 4.9 14.9 2.0Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.2 12.3Q15.2 11.7 15.0 11.1Q14.7 10.5 14.3 10.0Q13.8 9.6 13.2 9.3Q12.6 9.1 12.0 9.1Q11.4 9.1 10.8 9.3Q10.2 9.6 9.7 10.0Q9.3 10.5 9.0 11.1Q8.8 11.7 8.8 12.3Q8.8 12.9 9.0 13.5Q9.3 14.1 9.7 14.6Q10.2 15.0 10.8 15.3Q11.4 15.5 12.0 15.5Q12.6 15.5 13.2 15.3Q13.8 15.0 14.3 14.6Q14.7 14.1 15.0 13.5Q15.2 12.9 15.2 12.3Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 16.7Q10.5 19.4 8.9 22.0Q12.0 22.0 15.1 22.0Q13.5 19.4 12.0 16.7Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Grid(LayoutBox):
    """Declarative CSS Grid container (`columns=3` or `columns="1fr 2fr 1fr"`)."""

    def __init__(
        self,
        *children: Mobject,
        columns: int | str | State = 2,
        gap: float | str | State = 0.25,
        **kwargs,
    ):
        kwargs.setdefault("display", "grid")
        super().__init__(*children, columns=columns, gap=gap, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M10.4 3.1Q6.3 3.1 2.2 3.1Q2.2 7.2 2.2 11.4Q6.3 11.4 10.4 11.4Q10.4 7.2 10.4 3.1Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 7.2Q22.0 6.3 21.7 5.5Q21.3 4.7 20.7 4.0Q20.0 3.4 19.2 3.0Q18.4 2.7 17.5 2.7Q16.5 2.7 15.7 3.0Q14.9 3.4 14.2 4.0Q13.6 4.7 13.3 5.5Q12.9 6.3 12.9 7.2Q12.9 8.2 13.3 9.0Q13.6 9.8 14.2 10.5Q14.9 11.1 15.7 11.4Q16.5 11.8 17.5 11.8Q18.4 11.8 19.2 11.4Q20.0 11.1 20.7 10.5Q21.3 9.8 21.7 9.0Q22.0 8.2 22.0 7.2Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M6.3 13.9Q4.1 17.6 2.0 21.3Q6.3 21.3 10.6 21.3Q8.4 17.6 6.3 13.9Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Card(LayoutBox):
    """Opinionated styled card container with rounded corners, padding, and subtle border."""

    def __init__(self, *children: Mobject, **kwargs):
        kwargs.setdefault("display", "flex")
        kwargs.setdefault("flex_direction", "column")
        kwargs.setdefault("padding", 0.35)
        kwargs.setdefault("gap", 0.2)
        kwargs.setdefault("background", "linear-gradient(145deg, #1e2433, #141824)")
        kwargs.setdefault("border_color", "rgba(255, 255, 255, 0.16)")
        kwargs.setdefault("border_width", 2.0)
        kwargs.setdefault("border_radius", 0.2)
        super().__init__(*children, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M16.4 3.0Q16.4 2.6 16.1 2.3Q15.8 2.0 15.4 2.0Q12.0 2.0 8.6 2.0Q8.2 2.0 7.9 2.3Q7.6 2.6 7.6 3.0Q7.6 12.0 7.6 21.0Q7.6 21.4 7.9 21.7Q8.2 22.0 8.6 22.0Q12.0 22.0 15.4 22.0Q15.8 22.0 16.1 21.7Q16.4 21.4 16.4 21.0Q16.4 12.0 16.4 3.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.4 3.0Q16.4 2.6 16.1 2.3Q15.8 2.0 15.4 2.0Q12.0 2.0 8.6 2.0Q8.2 2.0 7.9 2.3Q7.6 2.6 7.6 3.0Q7.6 12.0 7.6 21.0Q7.6 21.4 7.9 21.7Q8.2 22.0 8.6 22.0Q12.0 22.0 15.4 22.0Q15.8 22.0 16.1 21.7Q16.4 21.4 16.4 21.0Q16.4 12.0 16.4 3.0Z" fill="none" stroke="#FFFFFF" stroke-opacity="0.16" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.4 3.7Q12.0 3.7 9.6 3.7Q9.6 6.1 9.6 8.6Q12.0 8.6 14.4 8.6Q14.4 6.1 14.4 3.7Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.7 12.2Q14.7 11.7 14.5 11.2Q14.3 10.7 13.9 10.3Q13.5 10.0 13.0 9.8Q12.5 9.6 12.0 9.6Q11.5 9.6 11.0 9.8Q10.5 10.0 10.1 10.3Q9.7 10.7 9.5 11.2Q9.3 11.7 9.3 12.2Q9.3 12.8 9.5 13.3Q9.7 13.8 10.1 14.1Q10.5 14.5 11.0 14.7Q11.5 14.9 12.0 14.9Q12.5 14.9 13.0 14.7Q13.5 14.5 13.9 14.1Q14.3 13.8 14.5 13.3Q14.7 12.8 14.7 12.2Z" fill="#888888" fill-opacity="0.50" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.0 15.9Q10.7 18.1 9.5 20.3Q12.0 20.3 14.5 20.3Q13.3 18.1 12.0 15.9Z" fill="#888888" fill-opacity="0.50" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
