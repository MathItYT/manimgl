"""
Declarative, reactive layout system for ManimGL (`LayoutBox`, `Box`, `HStack`,
`VStack`, `ZStack`, `FlexBox`, `Grid`, `Card`, `Spacer`).

Powered underneath by `manimlib.reactive` (`State`, `ReactiveStore`, `Effect`, `batch`)
and `manimlib.css` (W3C CSS cascade, units, `calc()`, gradients, and GPU `ShaderFill`).

Any layout or visual parameter can be passed either as a plain value or as a reactive
`State` / `Computed` signal. Mutating or animating a signal (e.g. `self.play(gap.animate_to(0.8))`)
automatically updates the layout every frame!
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Layout & CSS'

import re
from typing import Any, Sequence

import numpy as np

from manimlib.constants import ORIGIN
from manimlib.css.engine import (
    StyleSheet,
    _apply_css_box_shadow,
    add_class,
    apply_css,
    set_css_style,
    set_id,
)
from manimlib.css.gradients import (
    BackgroundImage,
    Gradient,
    _parse_position_pair,
    apply_gradient_to_vmobject,
    apply_image_fill_to_vmobject,
    parse_background_image,
    parse_css_color,
    parse_gradient,
)
from manimlib.css.parser import parse_length
from manimlib.mobject.geometry import Rectangle, RoundedRectangle
from manimlib.mobject.mobject import Group, Mobject
from manimlib.reactive.signals import Computed, Effect, ReactiveStore, State, batch, untrack
from manimlib.utils.color import rgb_to_hex
from manimlib.typing import UnsignedFloat, UnsignedInt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Opacity


def _read_signal(val: Any) -> Any:
    if isinstance(val, (State, Computed)):
        return val.get()
    return val


def _parse_four_sides(val: Any, viewport: tuple[float, float]) -> tuple[float, float, float, float]:
    """Return `(top, right, bottom, left)` in Manim units."""
    vw, vh = viewport
    if val is None:
        return (0.0, 0.0, 0.0, 0.0)
    if isinstance(val, (int, float)):
        v = float(val)
        return (v, v, v, v)
    if isinstance(val, (tuple, list)):
        nums = [float(parse_length(x, viewport_w=vw, viewport_h=vh) or 0.0) for x in val]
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
        border_radius: float | str | State = 0.0,
        box_shadow: str | State | None = None,
        opacity: Opacity | State = 1.0,
        flex_grow: float | State = 0.0,
        align_self: str | State | None = None,
        css_class: str | Sequence[str] | None = None,
        css_id: str | None = None,
        style: str | dict[str, Any] | None = None,
        stylesheet: str | StyleSheet | None = None,
        viewport: tuple[float, float] = (14.2222, 8.0),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._viewport = viewport
        self._bg_mobject: Mobject | None = None
        self._has_laid_out: bool = False
        self._css_version: State[int] = State(0, name="css_version")
        self._children_state: State[list[Mobject]] = State(list(children), name="children")

        # Store all layout/style properties in a ReactiveStore (preserving any passed State)
        self.props = ReactiveStore(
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
            border_radius=border_radius,
            box_shadow=box_shadow,
            opacity=opacity,
            flex_grow=flex_grow,
            align_self=align_self,
        )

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

    # ------------------------------------------------------------------
    # Children management (reactive)
    # ------------------------------------------------------------------

    @property
    def layout_children(self) -> list[Mobject]:
        return self._children_state.peek()

    def set_children(self, *children: Mobject) -> LayoutBox:
        self._children_state.set(list(children), force=True)
        return self

    def add_child(self, *children: Mobject) -> LayoutBox:
        cur = list(self._children_state.peek())
        cur.extend(children)
        self._children_state.set(cur, force=True)
        return self

    def remove_child(self, child: Mobject) -> LayoutBox:
        cur = [c for c in self._children_state.peek() if c is not child]
        self._children_state.set(cur, force=True)
        return self

    def set_prop(self, key: str, value: Any) -> LayoutBox:
        self.props[key] = value
        return self

    def dispose(self) -> None:
        self._layout_effect.dispose()

    # ------------------------------------------------------------------
    # CSS Bridge
    # ------------------------------------------------------------------

    def _apply_computed_css(self, computed: dict[str, str], viewport: tuple[float, float]) -> None:
        self._viewport = viewport
        vw, vh = viewport
        with batch():
            mapping = {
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
                "border-radius": "border_radius",
                "box-shadow": "box_shadow",
                "opacity": "opacity",
                "flex-grow": "flex_grow",
                "align-self": "align_self",
            }
            for css_k, prop_k in mapping.items():
                if css_k in computed:
                    self.props[prop_k] = computed[css_k]
            if any(k in computed for k in ("padding-top", "padding-right", "padding-bottom", "padding-left")):
                pt = parse_length(computed.get("padding-top", "0"), viewport_w=vw, viewport_h=vh) or 0.0
                pr = parse_length(computed.get("padding-right", "0"), viewport_w=vw, viewport_h=vh) or 0.0
                pb = parse_length(computed.get("padding-bottom", "0"), viewport_w=vw, viewport_h=vh) or 0.0
                pl = parse_length(computed.get("padding-left", "0"), viewport_w=vw, viewport_h=vh) or 0.0
                self.props["padding"] = (pt, pr, pb, pl)
            if any(k in computed for k in ("margin-top", "margin-right", "margin-bottom", "margin-left")):
                mt = parse_length(computed.get("margin-top", "0"), viewport_w=vw, viewport_h=vh) or 0.0
                mr = parse_length(computed.get("margin-right", "0"), viewport_w=vw, viewport_h=vh) or 0.0
                mb = parse_length(computed.get("margin-bottom", "0"), viewport_w=vw, viewport_h=vh) or 0.0
                ml = parse_length(computed.get("margin-left", "0"), viewport_w=vw, viewport_h=vh) or 0.0
                self.props["margin"] = (mt, mr, mb, ml)

    def relayout(self) -> LayoutBox:
        self._run_layout_effect()
        return self

    # ------------------------------------------------------------------
    # Core Reactive Layout Engine (Flexbox, Grid, ZStack, Box Model)
    # ------------------------------------------------------------------

    def _run_layout_effect(self) -> None:
        # Read all reactive signals so Effect subscribes to every prop & child list
        _ = self._css_version.get()
        children = list(self._children_state.get())
        vw, vh = self._viewport

        display = str(_read_signal(self.props.display) or "flex").strip().lower()
        flex_dir = str(_read_signal(self.props.flex_direction) or "column").strip().lower()
        justify = str(_read_signal(self.props.justify_content) or "center").strip().lower()
        align = str(_read_signal(self.props.align_items) or "center").strip().lower()
        wrap = str(_read_signal(self.props.flex_wrap) or "nowrap").strip().lower()

        gap_val = parse_length(_read_signal(self.props.gap), viewport_w=vw, viewport_h=vh) or 0.0
        row_gap_raw = _read_signal(self.props.row_gap)
        col_gap_raw = _read_signal(self.props.column_gap)
        row_gap = parse_length(row_gap_raw, viewport_w=vw, viewport_h=vh) if row_gap_raw is not None else gap_val
        col_gap = parse_length(col_gap_raw, viewport_w=vw, viewport_h=vh) if col_gap_raw is not None else gap_val

        pt, pr, pb, pl = _parse_four_sides(_read_signal(self.props.padding), self._viewport)
        _mt, _mr, _mb, _ml = _parse_four_sides(_read_signal(self.props.margin), self._viewport)

        expl_w = parse_length(_read_signal(self.props.width), parent_size=vw, viewport_w=vw, viewport_h=vh)
        expl_h = parse_length(_read_signal(self.props.height), parent_size=vh, viewport_w=vw, viewport_h=vh)
        min_w = parse_length(_read_signal(self.props.min_width), parent_size=vw, viewport_w=vw, viewport_h=vh)
        min_h = parse_length(_read_signal(self.props.min_height), parent_size=vh, viewport_w=vw, viewport_h=vh)
        max_w = parse_length(_read_signal(self.props.max_width), parent_size=vw, viewport_w=vw, viewport_h=vh)
        max_h = parse_length(_read_signal(self.props.max_height), parent_size=vh, viewport_w=vw, viewport_h=vh)

        columns_prop = _read_signal(self.props.columns)
        bg_prop = _read_signal(self.props.background)
        bg_col_prop = _read_signal(self.props.background_color)
        bg_img_prop = _read_signal(self.props.background_image)
        bg_size_prop = str(_read_signal(self.props.background_size) or "cover")
        bg_pos_prop = _read_signal(self.props.background_position)
        bg_rep_prop = str(_read_signal(self.props.background_repeat) or "no-repeat")
        border_col_prop = _read_signal(self.props.border_color)
        border_w_raw = _read_signal(self.props.border_width)
        border_r_raw = _read_signal(self.props.border_radius)
        box_shadow_prop = _read_signal(self.props.box_shadow)
        opacity_prop = _read_signal(self.props.opacity)

        # Preserve current center across reactive relayouts
        anchor_center = (
            self.get_center().copy()
            if (self._has_laid_out and len(self.submobjects) > 0)
            else ORIGIN.copy()
        )

        if display == "none":
            self.set_submobjects([])
            self._has_laid_out = True
            return

        # Compute child sizes & positions in local coordinates centered around (0, 0)
        visible_children = [c for c in children if not getattr(c, "_is_spacer", False)]

        if display == "grid":
            content_w, content_h = self._layout_grid(
                children, columns_prop, col_gap, row_gap, expl_w, expl_h, pt, pr, pb, pl, align, justify
            )
        elif display == "zstack":
            content_w, content_h = self._layout_zstack(
                visible_children, expl_w, expl_h, pt, pr, pb, pl, align, justify
            )
        else:
            content_w, content_h = self._layout_flex(
                children, flex_dir, justify, align, wrap, col_gap, row_gap, expl_w, expl_h, pt, pr, pb, pl
            )

        # Resolve final box dimensions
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

        # Build / update background & border shape if requested
        bg_mob, border_mob = self._build_background(
            total_w,
            total_h,
            bg_prop=bg_prop,
            bg_col_prop=bg_col_prop,
            bg_img_prop=bg_img_prop,
            bg_size=bg_size_prop,
            bg_pos=bg_pos_prop,
            bg_rep=bg_rep_prop,
            border_col=border_col_prop,
            border_w=border_w_raw,
            border_r=border_r_raw,
            box_shadow=box_shadow_prop,
        )
        self._bg_mobject = bg_mob
        self._border_mobject = border_mob

        new_subs: list[Mobject] = []
        if bg_mob is not None:
            new_subs.append(bg_mob)
        if border_mob is not None:
            new_subs.append(border_mob)
        new_subs.extend(visible_children)
        self.set_submobjects(new_subs)

        if opacity_prop is not None:
            try:
                op = float(opacity_prop)
                if op < 1.0:
                    self.set_opacity(op)
            except (TypeError, ValueError):
                pass

        if self._has_laid_out:
            self.move_to(anchor_center)
        self._has_laid_out = True

    def _measure_child(self, child: Mobject) -> tuple[float, float]:
        if getattr(child, "_is_spacer", False):
            ms = float(getattr(child, "min_size", 0.0))
            return (ms, ms)
        return (float(child.get_width()), float(child.get_height()))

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
        return float(getattr(child, "flex_grow", 0.0))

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

        sizes = [self._measure_child(c) for c in ordered]
        grows = [self._child_flex_grow(c) for c in ordered]

        # Split into lines if flex-wrap: wrap and explicit main size is given
        avail_main = (
            (expl_w - pl - pr) if (is_row and expl_w is not None)
            else ((expl_h - pt - pb) if (not is_row and expl_h is not None) else None)
        )
        lines: list[list[int]] = []
        if wrap == "wrap" and avail_main is not None and avail_main > 0:
            cur_line: list[int] = []
            cur_len = 0.0
            for idx, (cw, ch) in enumerate(sizes):
                ms = cw if is_row else ch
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
        else:
            lines = [list(range(len(ordered)))]

        # Compute line main & cross sizes
        line_mains: list[float] = []
        line_crosses: list[float] = []
        for line in lines:
            m_sum = sum((sizes[i][0] if is_row else sizes[i][1]) for i in line)
            m_sum += main_gap * max(0, len(line) - 1)
            c_max = max(((sizes[i][1] if is_row else sizes[i][0]) for i in line), default=0.0)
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

        # Position each line
        total_w = (box_main + pl + pr) if is_row else (box_cross + pl + pr)
        total_h = (box_cross + pt + pb) if is_row else (box_main + pt + pb)
        left_edge = -total_w / 2.0 + pl
        top_edge = total_h / 2.0 - pt

        cross_cursor = 0.0
        for line_idx, line in enumerate(lines):
            line_cross = line_crosses[line_idx] if len(lines) > 1 else box_cross
            total_grow = sum(grows[i] for i in line)
            raw_main = line_mains[line_idx]
            free_main = max(0.0, box_main - raw_main)

            # Distribute free space via flex-grow or justify-content
            item_extra = [0.0] * len(line)
            if total_grow > 0 and free_main > 0:
                for k, i in enumerate(line):
                    item_extra[k] = free_main * (grows[i] / total_grow)
                free_main = 0.0

            n_items = len(line)
            start_offset = 0.0
            eff_gap = main_gap
            if justify in ("center",):
                start_offset = free_main / 2.0
            elif justify in ("flex-end", "end", "right", "bottom"):
                start_offset = free_main
            elif justify == "space-between" and n_items > 1:
                eff_gap = main_gap + free_main / (n_items - 1)
            elif justify == "space-around" and n_items > 0:
                pad = free_main / n_items
                start_offset = pad / 2.0
                eff_gap = main_gap + pad
            elif justify == "space-evenly" and n_items > 0:
                pad = free_main / (n_items + 1)
                start_offset = pad
                eff_gap = main_gap + pad

            main_cursor = start_offset
            for k, i in enumerate(line):
                child = ordered[i]
                cw, ch = sizes[i]
                ms = (cw if is_row else ch) + item_extra[k]
                cs = ch if is_row else cw

                # Cross-axis alignment
                c_align = align
                if getattr(child, "_is_layout_box", False):
                    with untrack():
                        a_self = _read_signal(child.props.align_self)
                    if a_self:
                        c_align = str(a_self).strip().lower()

                if c_align in ("flex-start", "start", "top", "left"):
                    cross_off = cs / 2.0
                elif c_align in ("flex-end", "end", "bottom", "right"):
                    cross_off = line_cross - cs / 2.0
                else:  # center or stretch
                    cross_off = line_cross / 2.0

                if not getattr(child, "_is_spacer", False):
                    if is_row:
                        cx = left_edge + main_cursor + ms / 2.0
                        cy = top_edge - (cross_cursor + cross_off)
                    else:
                        cx = left_edge + (cross_cursor + cross_off)
                        cy = top_edge - (main_cursor + ms / 2.0)
                    child.move_to(np.array([cx, cy, 0.0]))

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
        cw = max(c.get_width() for c in children)
        ch = max(c.get_height() for c in children)
        box_w = (expl_w - pl - pr) if expl_w is not None else cw
        box_h = (expl_h - pt - pb) if expl_h is not None else ch
        for c in children:
            x = 0.0
            y = 0.0
            if justify in ("flex-start", "start", "left"):
                x = -box_w / 2.0 + c.get_width() / 2.0
            elif justify in ("flex-end", "end", "right"):
                x = box_w / 2.0 - c.get_width() / 2.0
            if align in ("flex-start", "start", "top"):
                y = box_h / 2.0 - c.get_height() / 2.0
            elif align in ("flex-end", "end", "bottom"):
                y = -box_h / 2.0 + c.get_height() / 2.0
            c.move_to(np.array([x, y, 0.0]))
        return (cw, ch)

    def _parse_grid_tracks(self, spec: Any, fallback_count: UnsignedInt) -> list[tuple[str, float]]:
        """Parse CSS `grid-template-columns` (e.g. `3`, `'1fr 2fr'`, `'repeat(3, 1fr)'`)."""
        if spec is None:
            return [("fr", 1.0)] * max(1, fallback_count)
        if isinstance(spec, int):
            return [("fr", 1.0)] * max(1, spec)
        s = str(spec).strip().lower()
        # Expand repeat(N, val)
        m = re.match(r"^repeat\(\s*(\d+)\s*,\s*(.+)\)$", s)
        if m:
            n = int(m.group(1))
            inner = m.group(2).strip()
            s = " ".join([inner] * n)
        tracks: list[tuple[str, float]] = []
        vw, vh = self._viewport
        for tok in s.split():
            if tok.endswith("fr"):
                tracks.append(("fr", float(tok[:-2])))
            elif tok == "auto":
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

        # Measure intrinsic column widths & row heights
        col_w = [0.0] * n_cols
        row_h = [0.0] * n_rows
        for idx, child in enumerate(visible):
            r, c = divmod(idx, n_cols)
            col_w[c] = max(col_w[c], float(child.get_width()))
            row_h[r] = max(row_h[r], float(child.get_height()))

        # Apply fixed & fr track widths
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
            # Uniformly scale fr columns relative to largest fr cell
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

        # Precompute column/row start offsets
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
            if justify in ("flex-start", "start", "left"):
                px = col_x[c] + child.get_width() / 2.0
            elif justify in ("flex-end", "end", "right"):
                px = col_x[c] + cell_w - child.get_width() / 2.0
            else:
                px = col_x[c] + cell_w / 2.0

            if align in ("flex-start", "start", "top"):
                py = row_y[r] - child.get_height() / 2.0
            elif align in ("flex-end", "end", "bottom"):
                py = row_y[r] - cell_h + child.get_height() / 2.0
            else:
                py = row_y[r] - cell_h / 2.0

            child.move_to(np.array([px, py, 0.0]))

        return (content_w, content_h)

    def _build_background(
        self,
        width: UnsignedFloat,
        height: UnsignedFloat,
        bg_prop: Any,
        bg_col_prop: Any,
        bg_img_prop: Any,
        bg_size: str,
        bg_pos: Any,
        bg_rep: str,
        border_col: Any,
        border_w: Any,
        border_r: Any,
        box_shadow: Any,
    ) -> tuple[Mobject | None, Mobject | None]:
        vw, vh = self._viewport
        bw = parse_length(border_w, viewport_w=vw, viewport_h=vh) or 0.0
        br = parse_length(border_r, viewport_w=vw, viewport_h=vh) or 0.0
        br = min(br, min(width, height) / 2.0)

        has_bg = (bg_prop is not None) or (bg_col_prop is not None) or (bg_img_prop is not None)
        has_border = (border_col is not None) and bw > 0.0
        if not has_bg and not has_border and not box_shadow:
            return (None, None)

        def _make_rect():
            if br > 1e-4:
                return RoundedRectangle(width=width, height=height, corner_radius=br)
            return Rectangle(width=width, height=height)

        shape = _make_rect()
        used_shader_fill = False

        # Resolve background: gradient, url(...) image, or solid color
        bg_source = bg_img_prop if bg_img_prop is not None else (bg_prop if bg_prop is not None else bg_col_prop)
        if isinstance(bg_source, Gradient):
            shape.set_fill(color="#FFFFFF", opacity=1.0)
            apply_gradient_to_vmobject(shape, bg_source)
            used_shader_fill = True
        elif isinstance(bg_source, BackgroundImage):
            shape.set_fill(color="#FFFFFF", opacity=1.0)
            apply_image_fill_to_vmobject(shape, bg_source)
            used_shader_fill = True
        elif isinstance(bg_source, str):
            grad = parse_gradient(bg_source)
            if grad is not None:
                shape.set_fill(color="#FFFFFF", opacity=1.0)
                apply_gradient_to_vmobject(shape, grad)
                used_shader_fill = True
            else:
                img_bg = parse_background_image(bg_source)
                if img_bg is not None:
                    img_bg.size = bg_size
                    img_bg.repeat = bg_rep
                    if isinstance(bg_pos, str):
                        img_bg.position = _parse_position_pair(bg_pos)
                    elif isinstance(bg_pos, (tuple, list)) and len(bg_pos) >= 2:
                        img_bg.position = (float(bg_pos[0]), float(bg_pos[1]))
                    shape.set_fill(color="#FFFFFF", opacity=1.0)
                    apply_image_fill_to_vmobject(shape, img_bg)
                    used_shader_fill = True
                else:
                    rgba = parse_css_color(bg_source)
                    shape.set_fill(color=rgb_to_hex(rgba[:3]), opacity=float(rgba[3]))
        elif bg_source is not None:
            rgba = parse_css_color(bg_source)
            shape.set_fill(color=rgb_to_hex(rgba[:3]), opacity=float(rgba[3]))
        else:
            shape.set_fill(opacity=0.0)

        # Border stroke: when ShaderFill paints the fill, place the border on a separate
        # unfilled shape so ShaderFill does not overpaint the border stroke!
        border_shape: Mobject | None = None
        if has_border:
            s_rgba = parse_css_color(border_col)
            stroke_w = max(0.5, bw * 100.0 if isinstance(border_w, str) else float(border_w))
            if used_shader_fill:
                shape.set_stroke(width=0.0, opacity=0.0)
                border_shape = _make_rect()
                border_shape.set_fill(opacity=0.0)
                border_shape.set_stroke(
                    color=rgb_to_hex(s_rgba[:3]),
                    width=stroke_w,
                    opacity=float(s_rgba[3]),
                )
            else:
                shape.set_stroke(
                    color=rgb_to_hex(s_rgba[:3]),
                    width=stroke_w,
                    opacity=float(s_rgba[3]),
                )
        else:
            shape.set_stroke(width=0.0, opacity=0.0)

        if box_shadow and str(box_shadow).lower() != "none" and hasattr(shape, "set_drop_shadow"):
            _apply_css_box_shadow(shape, str(box_shadow))

        return (shape, border_shape)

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
