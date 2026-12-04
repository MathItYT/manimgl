"""
Manim CSS Cascade, Selector Matching, and Style Application Engine.

Applies W3C-style CSS stylesheets (`StyleSheet`) to any `Mobject` or declarative
layout tree (`Box`, `HStack`, `VStack`, `ZStack`, `FlexBox`, `Grid`).
"""
from __future__ import annotations

import math
import re
from typing import Any, Sequence, TYPE_CHECKING

import numpy as np

from manimlib.constants import OUT
from manimlib.css.gradients import (
    BackgroundImage,
    Gradient,
    apply_gradient_to_vmobject,
    apply_image_fill_to_vmobject,
    parse_background_image,
    parse_css_color,
    parse_gradient,
)
from manimlib.css.parser import (
    CSSRule,
    ComplexSelector,
    Declaration,
    INHERITED_PROPERTIES,
    SimpleSelector,
    evaluate_media_query,
    parse_declarations,
    parse_length,
    parse_nth_child,
    parse_selector,
    parse_stylesheet,
    resolve_css_vars,
)
from manimlib.utils.color import rgb_to_hex

if TYPE_CHECKING:
    from manimlib.mobject.mobject import Mobject


# =====================================================================
# Mobject CSS metadata helpers
# =====================================================================

def get_css_tag(mob: Mobject) -> str:
    return getattr(mob, "_css_tag", None) or type(mob).__name__


def get_css_id(mob: Mobject) -> str | None:
    return getattr(mob, "_css_id", None)


def get_css_classes(mob: Mobject) -> list[str]:
    cls = getattr(mob, "_css_classes", None)
    if cls is None:
        cls = []
        mob._css_classes = cls
    return cls


def get_css_attrs(mob: Mobject) -> dict[str, str]:
    attrs = getattr(mob, "_css_attrs", None)
    if attrs is None:
        attrs = {}
        mob._css_attrs = attrs
    return attrs


def get_css_pseudos(mob: Mobject) -> set[str]:
    ps = getattr(mob, "_css_pseudos", None)
    if ps is None:
        ps = set()
        mob._css_pseudos = ps
    return ps


def add_class(mob: Mobject, *class_names: str) -> Mobject:
    classes = get_css_classes(mob)
    for raw in class_names:
        for name in str(raw).split():
            if name and name not in classes:
                classes.append(name)
    _notify_css_change(mob)
    return mob


def remove_class(mob: Mobject, *class_names: str) -> Mobject:
    classes = get_css_classes(mob)
    for raw in class_names:
        for name in str(raw).split():
            if name in classes:
                classes.remove(name)
    _notify_css_change(mob)
    return mob


def toggle_class(mob: Mobject, class_name: str) -> Mobject:
    classes = get_css_classes(mob)
    if class_name in classes:
        classes.remove(class_name)
    else:
        classes.append(class_name)
    _notify_css_change(mob)
    return mob


def has_class(mob: Mobject, class_name: str) -> bool:
    return class_name in get_css_classes(mob)


def set_id(mob: Mobject, css_id: str | None) -> Mobject:
    mob._css_id = css_id
    _notify_css_change(mob)
    return mob


def set_css_style(mob: Mobject, style: str | dict[str, Any]) -> Mobject:
    if isinstance(style, str):
        mob._css_inline = parse_declarations(style)
    elif isinstance(style, dict):
        decls: list[Declaration] = []
        for k, v in style.items():
            css_k = k.replace("_", "-") if not k.startswith("--") else k
            decls.extend(parse_declarations(f"{css_k}: {v}"))
        mob._css_inline = decls
    _notify_css_change(mob)
    return mob


def _notify_css_change(mob: Mobject) -> None:
    sig = getattr(mob, "_css_version", None)
    if sig is not None and hasattr(sig, "update"):
        sig.update(lambda v: v + 1)


# =====================================================================
# Selector Matching
# =====================================================================

class _NodeContext:
    """Lightweight tree wrapper giving parent/sibling/index context during CSS matching."""

    def __init__(
        self,
        mob: Mobject,
        parent: _NodeContext | None = None,
        siblings: list[Mobject] | None = None,
        index: int = 0,
    ):
        self.mob = mob
        self.parent = parent
        self.siblings = siblings if siblings is not None else [mob]
        self.index = index  # 0-based


def _match_attr(attrs: dict[str, str], name: str, op: str | None, val: str | None) -> bool:
    if name not in attrs:
        return False
    if op is None:
        return True
    actual = str(attrs[name])
    target = str(val or "")
    if op == "=":
        return actual == target
    if op == "~=":
        return target in actual.split()
    if op == "|=":
        return actual == target or actual.startswith(target + "-")
    if op == "^=":
        return actual.startswith(target)
    if op == "$=":
        return actual.endswith(target)
    if op == "*=":
        return target in actual
    return False


def _match_simple(sel: SimpleSelector, ctx: _NodeContext) -> bool:
    mob = ctx.mob
    if sel.tag and sel.tag != "*":
        tag = get_css_tag(mob)
        if tag.lower() != sel.tag.lower():
            return False
    if sel.id is not None:
        if get_css_id(mob) != sel.id:
            return False
    if sel.classes:
        mob_classes = get_css_classes(mob)
        for c in sel.classes:
            if c not in mob_classes:
                return False
    if sel.attrs:
        attrs = get_css_attrs(mob)
        for name, op, val in sel.attrs:
            if not _match_attr(attrs, name, op, val):
                return False
    for pname, parg in sel.pseudos:
        if pname == "root":
            if ctx.parent is not None:
                return False
        elif pname == "first-child":
            if ctx.index != 0:
                return False
        elif pname == "last-child":
            if ctx.index != len(ctx.siblings) - 1:
                return False
        elif pname == "only-child":
            if len(ctx.siblings) != 1:
                return False
        elif pname == "nth-child":
            if not parg or not parse_nth_child(parg, ctx.index + 1):
                return False
        elif pname == "empty":
            children = getattr(mob, "layout_children", None)
            if children is None:
                children = mob.submobjects
            if len(children) > 0:
                return False
        elif pname == "not":
            if parg:
                inner_sel = parse_selector(parg)
                if match_selector(inner_sel, ctx):
                    return False
        else:
            # Custom state pseudo-classes like :hover, :active, :focus
            if pname not in get_css_pseudos(mob):
                return False
    return True


def match_selector(selector: ComplexSelector, ctx: _NodeContext) -> bool:
    """Right-to-left W3C complex selector matching."""
    parts = selector.parts
    if not parts:
        return False

    def _match_at(part_idx: int, node_ctx: _NodeContext) -> bool:
        comb, simple = parts[part_idx]
        if not _match_simple(simple, node_ctx):
            return False
        if part_idx == 0:
            return True
        prev_idx = part_idx - 1
        if comb == ">":
            return node_ctx.parent is not None and _match_at(prev_idx, node_ctx.parent)
        if comb == " ":
            anc = node_ctx.parent
            while anc is not None:
                if _match_at(prev_idx, anc):
                    return True
                anc = anc.parent
            return False
        if comb == "+":
            if node_ctx.index <= 0:
                return False
            prev_sib = _NodeContext(
                node_ctx.siblings[node_ctx.index - 1],
                parent=node_ctx.parent,
                siblings=node_ctx.siblings,
                index=node_ctx.index - 1,
            )
            return _match_at(prev_idx, prev_sib)
        if comb == "~":
            for si in range(node_ctx.index - 1, -1, -1):
                prev_sib = _NodeContext(
                    node_ctx.siblings[si],
                    parent=node_ctx.parent,
                    siblings=node_ctx.siblings,
                    index=si,
                )
                if _match_at(prev_idx, prev_sib):
                    return True
            return False
        return False

    return _match_at(len(parts) - 1, ctx)


# =====================================================================
# StyleSheet & Cascade Computation
# =====================================================================

class StyleSheet:
    """
    A parsed Manim CSS stylesheet supporting selectors, specificity, cascade,
    inheritance, `:root` custom properties (`--var` / `var()`), `@media` queries,
    `calc()`, gradients, and background images.
    """

    def __init__(self, css_text: str = ""):
        self.css_text = css_text
        self.rules: list[CSSRule] = parse_stylesheet(css_text)

    def add_css(self, css_text: str) -> StyleSheet:
        offset = len(self.rules)
        new_rules = parse_stylesheet(css_text)
        for r in new_rules:
            r.order += offset
        self.rules.extend(new_rules)
        return self

    def compute_style(
        self,
        ctx: _NodeContext,
        parent_computed: dict[str, str] | None = None,
        viewport: tuple[float, float] = (14.2222, 8.0),
    ) -> dict[str, str]:
        """Compute the final cascaded & inherited property dictionary for `ctx.mob`."""
        vw, vh = viewport
        # Collect winning declarations: prop -> (important, inline, spec_a, spec_b, spec_c, order, value)
        winners: dict[str, tuple[int, int, int, int, int, int, str]] = {}

        def _consider(decl: Declaration, inline: int, spec: tuple[int, int, int], order: int) -> None:
            key = (1 if decl.important else 0, inline, spec[0], spec[1], spec[2], order)
            prev = winners.get(decl.prop)
            if prev is None or key >= prev[:6]:
                winners[decl.prop] = (*key, decl.value)

        for rule in self.rules:
            if rule.media and not evaluate_media_query(rule.media, vw, vh):
                continue
            best_spec: tuple[int, int, int] | None = None
            for sel in rule.selectors:
                if match_selector(sel, ctx):
                    sp = sel.specificity()
                    if best_spec is None or sp > best_spec:
                        best_spec = sp
            if best_spec is not None:
                for decl in rule.declarations:
                    _consider(decl, 0, best_spec, rule.order)

        # Inline styles on the mobject
        inline_decls = getattr(ctx.mob, "_css_inline", None) or []
        for idx, decl in enumerate(inline_decls):
            _consider(decl, 1, (0, 0, 0), 100000 + idx)

        # Start with inherited properties & custom properties from parent
        computed: dict[str, str] = {}
        if parent_computed:
            for k, v in parent_computed.items():
                if k.startswith("--") or k in INHERITED_PROPERTIES:
                    computed[k] = v

        # Apply matched declarations
        for prop, entry in winners.items():
            val = entry[6]
            if val.strip().lower() == "inherit" and parent_computed and prop in parent_computed:
                computed[prop] = parent_computed[prop]
            else:
                computed[prop] = val

        # Resolve var(--...) using all custom properties in scope
        custom_props = {k: v for k, v in computed.items() if k.startswith("--")}
        for k, v in list(computed.items()):
            if not k.startswith("--") and "var(" in v:
                computed[k] = resolve_css_vars(v, custom_props)

        return computed


# =====================================================================
# Applying Computed CSS to Manim Mobjects
# =====================================================================

def _apply_single_mobject_visual_css(
    mob: Mobject,
    style: dict[str, str],
    viewport: tuple[float, float] = (14.2222, 8.0),
) -> None:
    """Apply visual, transform, typography, and filter CSS properties to a `Mobject`."""
    from manimlib.mobject.types.vectorized_mobject import VMobject

    vw, vh = viewport

    # Display / visibility
    if style.get("display", "").strip().lower() == "none" or style.get("visibility", "").strip().lower() == "hidden":
        mob.set_opacity(0.0)
        return

    # Color / fill
    color_val = style.get("color")
    fill_val = style.get("fill") or style.get("background-color")
    bg_img_val = style.get("background-image")

    if isinstance(mob, VMobject):
        if bg_img_val and "gradient(" in bg_img_val.lower():
            grad = parse_gradient(bg_img_val)
            if grad is not None:
                apply_gradient_to_vmobject(mob, grad)
        elif bg_img_val and bg_img_val.strip().lower().startswith("url("):
            bg_img = parse_background_image(bg_img_val)
            if bg_img is not None:
                if "background-size" in style:
                    bg_img.size = style["background-size"].strip().lower()
                if "background-repeat" in style:
                    bg_img.repeat = style["background-repeat"].strip().lower()
                if "background-position" in style:
                    from manimlib.css.gradients import _parse_position_pair
                    bg_img.position = _parse_position_pair(style["background-position"])
                apply_image_fill_to_vmobject(mob, bg_img)
        elif fill_val and fill_val.strip().lower() not in ("none", "transparent"):
            rgba = parse_css_color(fill_val)
            mob.set_fill(rgb_to_hex(rgba[:3]), opacity=float(rgba[3]))
        elif color_val and color_val.strip().lower() != "none":
            rgba = parse_css_color(color_val)
            mob.set_color(rgb_to_hex(rgba[:3]))

        # Stroke / border
        stroke_col = style.get("stroke") or style.get("border-color")
        stroke_w = style.get("stroke-width") or style.get("border-width")
        if stroke_col and stroke_col.strip().lower() != "none":
            s_rgba = parse_css_color(stroke_col)
            mob.set_stroke(color=rgb_to_hex(s_rgba[:3]), opacity=float(s_rgba[3]))
        if stroke_w is not None:
            w_val = parse_length(stroke_w, viewport_w=vw, viewport_h=vh)
            if w_val is not None:
                # CSS px -> Manim stroke_width (~1px = 1.5 stroke_width units)
                mob.set_stroke(width=max(0.0, w_val * 100.0))
    else:
        if color_val:
            rgba = parse_css_color(color_val)
            mob.set_color(rgb_to_hex(rgba[:3]))

    # Opacity
    if "opacity" in style:
        try:
            mob.set_opacity(float(style["opacity"]))
        except ValueError:
            pass

    # Explicit width / height (only for non-layout leaf mobjects)
    if not getattr(mob, "_is_layout_box", False):
        if "width" in style:
            w = parse_length(style["width"], parent_size=vw, viewport_w=vw, viewport_h=vh)
            if w is not None and w > 0:
                mob.set_width(w)
        if "height" in style:
            h = parse_length(style["height"], parent_size=vh, viewport_w=vw, viewport_h=vh)
            if h is not None and h > 0:
                mob.set_height(h)

    # CSS transform: translate(), scale(), rotate()
    transform_str = style.get("transform", "").strip()
    if transform_str and transform_str.lower() != "none":
        for fn, args_str in re.findall(r"([\w-]+)\(([^)]*)\)", transform_str):
            fn = fn.lower()
            args = [a.strip() for a in args_str.split(",") if a.strip()]
            if fn == "translate" and args:
                tx = parse_length(args[0], parent_size=vw, viewport_w=vw, viewport_h=vh) or 0.0
                ty = -(parse_length(args[1], parent_size=vh, viewport_w=vw, viewport_h=vh) or 0.0) if len(args) > 1 else 0.0
                mob.shift(np.array([tx, ty, 0.0]))
            elif fn == "translatex" and args:
                tx = parse_length(args[0], parent_size=vw, viewport_w=vw, viewport_h=vh) or 0.0
                mob.shift(np.array([tx, 0.0, 0.0]))
            elif fn == "translatey" and args:
                ty = -(parse_length(args[0], parent_size=vh, viewport_w=vw, viewport_h=vh) or 0.0)
                mob.shift(np.array([0.0, ty, 0.0]))
            elif fn == "scale" and args:
                sx = float(args[0])
                sy = float(args[1]) if len(args) > 1 else sx
                if abs(sx - sy) < 1e-6:
                    mob.scale(sx)
                else:
                    mob.stretch(sx, 0)
                    mob.stretch(sy, 1)
            elif fn == "rotate" and args:
                a = args[0].lower()
                if a.endswith("deg"):
                    rad = -math.radians(float(a[:-3]))  # CSS clockwise -> Manim CCW
                elif a.endswith("rad"):
                    rad = -float(a[:-3])
                elif a.endswith("turn"):
                    rad = -float(a[:-4]) * 2.0 * math.pi
                else:
                    rad = -math.radians(float(a))
                mob.rotate(rad, axis=OUT)

    # CSS box-shadow -> Manim DropShadow VFX
    box_shadow = style.get("box-shadow", "").strip()
    if box_shadow and box_shadow.lower() != "none" and hasattr(mob, "set_drop_shadow"):
        _apply_css_box_shadow(mob, box_shadow)

    # CSS filter: blur(...) drop-shadow(...)
    filter_str = style.get("filter", "").strip()
    if filter_str and filter_str.lower() != "none":
        for fn, args_str in re.findall(r"([\w-]+)\(([^)]*)\)", filter_str):
            fn = fn.lower()
            if fn == "blur" and hasattr(mob, "set_gaussian_blur"):
                r = parse_length(args_str.strip(), viewport_w=vw, viewport_h=vh)
                if r is not None:
                    mob.set_gaussian_blur(radius=max(0.0, r * 100.0))
            elif fn == "drop-shadow" and hasattr(mob, "set_drop_shadow"):
                _apply_css_box_shadow(mob, args_str.strip())


def _apply_css_box_shadow(mob: Mobject, value: str) -> None:
    """Parse `offset-x offset-y [blur] [color]` and attach `DropShadow`."""
    tokens: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in value.strip():
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch.isspace() and depth == 0:
            if cur:
                tokens.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        tokens.append("".join(cur))

    nums: list[float] = []
    color_tok: str | None = None
    for tok in tokens:
        if re.match(r"^[+-]?[\d.]+(px|u|em|rem)?$", tok.lower()):
            val = parse_length(tok)
            if val is not None:
                nums.append(val * 100.0)  # back to pixel scale for DropShadow
        elif tok.lower() != "inset":
            color_tok = tok
    ox = nums[0] if len(nums) >= 1 else 6.0
    oy = -(nums[1] if len(nums) >= 2 else 6.0)
    blur = nums[2] if len(nums) >= 3 else 12.0
    rgba = parse_css_color(color_tok) if color_tok else np.array([0.0, 0.0, 0.0, 0.6])
    mob.set_drop_shadow(
        offset=(ox, oy),
        radius=max(0.0, blur),
        opacity=float(rgba[3]),
        color=rgb_to_hex(rgba[:3]),
    )


def apply_css(
    root: Mobject,
    css: str | StyleSheet,
    viewport: tuple[float, float] = (14.2222, 8.0),
) -> Mobject:
    """
    Apply a Manim CSS stylesheet (string or `StyleSheet`) recursively to `root`
    and its descendants. For `LayoutBox` trees, delegates layout properties directly
    into their reactive style store and triggers relayout.
    """
    sheet = css if isinstance(css, StyleSheet) else StyleSheet(css)

    def _walk(ctx: _NodeContext, parent_style: dict[str, str] | None) -> None:
        mob = ctx.mob
        computed = sheet.compute_style(ctx, parent_computed=parent_style, viewport=viewport)
        mob._computed_css = computed

        if getattr(mob, "_is_layout_box", False) and hasattr(mob, "_apply_computed_css"):
            mob._apply_computed_css(computed, viewport=viewport)
            children = list(getattr(mob, "layout_children", []))
        else:
            _apply_single_mobject_visual_css(mob, computed, viewport=viewport)
            children = list(mob.submobjects)

        for idx, child in enumerate(children):
            child_ctx = _NodeContext(child, parent=ctx, siblings=children, index=idx)
            _walk(child_ctx, computed)

        if getattr(mob, "_is_layout_box", False) and hasattr(mob, "relayout"):
            mob.relayout()

    _walk(_NodeContext(root), None)
    return root
