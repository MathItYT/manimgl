"""
DataCut CSS Cascade, Selector Matching, and Style Application Engine.

Applies W3C-style CSS stylesheets (`StyleSheet`) to any `Mobject` or declarative
layout tree (`Box`, `HStack`, `VStack`, `ZStack`, `FlexBox`, `Grid`).

How styles land on mobjects
---------------------------
Applying a stylesheet is *idempotent*: applying the same styles twice leaves a mobject
exactly where it was, and removing a class takes back what that class did. That is what
lets classes be toggled, and what transitions and `@keyframes` (see `datacut.css.motion`)
are built on, re-styling a tree every frame:

- `transform` (and `translate`, `rotate`, `scale`, `transform-origin`) is undone before a
  node is styled and laid out, then done again from scratch: it never compounds, and like
  in a browser it does not affect layout.
- Paint (`color`, `fill`, `background`, `stroke`, `opacity`, `filter: brightness(...)`) is
  worked out from the colors the mobject had before CSS first touched it.
- Effects CSS adds (`box-shadow`, `filter: blur()`, gradients) are updated in place, and
  removed when the property goes away.

The tree
--------
Layout boxes contribute their `layout_children`, plain `Group`/`VGroup`s their submobjects,
and anything with `_css_container = True` (see `split_text`); every other mobject is a leaf
that owns the styling of all its own submobjects. Group-level `opacity` multiplies down the
tree, as CSS opacity does.

Stylesheets applied with `apply_css` stay bound to their root: `add_class`, `remove_class`,
`set_state`, `set_css_style` restyle the tree right away (see `css_batch` to group changes).
"""
from __future__ import annotations

import math
import re
import sys
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence, TYPE_CHECKING

import numpy as np

from datacut.css.gradients import (
    BackgroundImage,
    Gradient,
    _parse_position_pair,
    parse_background_image,
    parse_css_color,
    parse_gradient,
)
from datacut.css.parser import (
    CSSRule,
    ComplexSelector,
    DEFAULT_PX_PER_UNIT,
    Declaration,
    INHERITED_PROPERTIES,
    Keyframes,
    SimpleSelector,
    evaluate_media_query,
    parse_declarations,
    parse_length,
    parse_nth_child,
    parse_selector,
    parse_stylesheet,
    resolve_css_vars,
)
from datacut.css.values import (
    ValueContext,
    css_matrix_to_manim,
    parse_shadows,
    tokenize_value,
    Func,
    Num,
    transform_to_matrix,
)
from datacut.utils.color import rgb_to_hex

if TYPE_CHECKING:
    from datacut.mobject.mobject import Mobject


DEFAULT_VIEWPORT: tuple[float, float] = (14.2222, 8.0)
# The viewport a stylesheet applied without one of its own is evaluated in: the frame of the
# scene being made, see Scene.__init__ and set_default_viewport, so @media (orientation:
# portrait) and vw/vh follow --aspect 9:16 and --variants
_current_viewport: tuple[float, float] = DEFAULT_VIEWPORT


def set_default_viewport(width: float, height: float) -> tuple[float, float]:
    """
    The frame size, in units, that stylesheets applied without a viewport of their own are
    evaluated in. A 16:9 frame keeps DEFAULT_VIEWPORT itself. Returns the viewport now used.
    """
    global _current_viewport
    width, height = float(width), float(height)
    dw, dh = DEFAULT_VIEWPORT
    if width <= 0 or height <= 0 or (abs(width / height - dw / dh) < 5e-3 and abs(height - dh) < 1e-6):
        _current_viewport = DEFAULT_VIEWPORT
    else:
        _current_viewport = (width, height)
    return _current_viewport


def get_default_viewport() -> tuple[float, float]:
    return _current_viewport


def resolve_viewport(viewport: tuple[float, float] | None) -> tuple[float, float]:
    """iewport as given, or the current default for None or DEFAULT_VIEWPORT itself"""
    if viewport is None or viewport is DEFAULT_VIEWPORT:
        return _current_viewport
    return viewport
# Text's default `font_size`, which `font-size: 48px` therefore leaves unchanged
DEFAULT_FONT_PX: float = 48.0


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


def _own_list_attr(mob: Mobject, attr: str, factory: Callable[[], Any]) -> Any:
    """A mutable attribute of mob's own: copies share containers, so give each copy one."""
    val = getattr(mob, attr, None)
    owner = getattr(mob, attr + "_owner", None)
    if val is None or owner != id(mob):
        val = factory() if val is None else type(val)(val)
        setattr(mob, attr, val)
        setattr(mob, attr + "_owner", id(mob))
    return val


def add_class(mob: Mobject, *class_names: str) -> Mobject:
    classes = _own_list_attr(mob, "_css_classes", list)
    changed = False
    for raw in class_names:
        for name in str(raw).split():
            if name and name not in classes:
                classes.append(name)
                changed = True
    if changed:
        _notify_css_change(mob)
    return mob


def remove_class(mob: Mobject, *class_names: str) -> Mobject:
    classes = _own_list_attr(mob, "_css_classes", list)
    changed = False
    for raw in class_names:
        for name in str(raw).split():
            if name in classes:
                classes.remove(name)
                changed = True
    if changed:
        _notify_css_change(mob)
    return mob


def toggle_class(mob: Mobject, class_name: str, force: bool | None = None) -> Mobject:
    classes = _own_list_attr(mob, "_css_classes", list)
    want = (class_name not in classes) if force is None else bool(force)
    if want and class_name not in classes:
        classes.append(class_name)
    elif not want and class_name in classes:
        classes.remove(class_name)
    else:
        return mob
    _notify_css_change(mob)
    return mob


def set_classes(mob: Mobject, *class_names: str) -> Mobject:
    """Replace all of `mob`'s classes (`set_classes(card, "card active")`)."""
    names: list[str] = []
    for raw in class_names:
        for name in str(raw).split():
            if name and name not in names:
                names.append(name)
    if list(getattr(mob, "_css_classes", None) or []) == names:
        return mob
    mob._css_classes = names
    mob._css_classes_owner = id(mob)
    _notify_css_change(mob)
    return mob


def has_class(mob: Mobject, class_name: str) -> bool:
    return class_name in get_css_classes(mob)


def set_id(mob: Mobject, css_id: str | None) -> Mobject:
    mob._css_id = css_id
    _notify_css_change(mob)
    return mob


def set_attr(mob: Mobject, name: str, value: Any = "") -> Mobject:
    """Set an attribute for `[name=value]` selectors (`None` removes it)."""
    attrs = _own_list_attr(mob, "_css_attrs", dict)
    if value is None:
        attrs.pop(name, None)
    else:
        attrs[name] = str(value)
    _notify_css_change(mob)
    return mob


def set_state(mob: Mobject, state: str, on: bool = True) -> Mobject:
    """Turn a state pseudo-class (`hover`, `active`, `focus`, `checked`, ...) on or off."""
    ps = _own_list_attr(mob, "_css_pseudos", set)
    name = state.lstrip(":")
    if on and name not in ps:
        ps.add(name)
    elif not on and name in ps:
        ps.discard(name)
    else:
        return mob
    _notify_css_change(mob)
    return mob


def has_state(mob: Mobject, state: str) -> bool:
    return state.lstrip(":") in get_css_pseudos(mob)


def set_css_style(mob: Mobject, style: str | dict[str, Any] | None) -> Mobject:
    if style is None:
        mob._css_inline = []
    elif isinstance(style, str):
        mob._css_inline = parse_declarations(style)
    elif isinstance(style, dict):
        decls: list[Declaration] = []
        for k, v in style.items():
            css_k = k.replace("_", "-") if not k.startswith("--") else k
            decls.extend(parse_declarations(f"{css_k}: {v}"))
        mob._css_inline = decls
    _notify_css_change(mob)
    return mob


def update_css_style(mob: Mobject, style: str | dict[str, Any]) -> Mobject:
    """Merge declarations into the inline style (later ones win)."""
    current = list(getattr(mob, "_css_inline", None) or [])
    if isinstance(style, str):
        new = parse_declarations(style)
    else:
        new = []
        for k, v in style.items():
            css_k = k.replace("_", "-") if not k.startswith("--") else k
            new.extend(parse_declarations(f"{css_k}: {v}"))
    props = {d.prop for d in new}
    mob._css_inline = [d for d in current if d.prop not in props] + new
    _notify_css_change(mob)
    return mob


def split_text(mob: Mobject, tag: str = "char") -> Mobject:
    """
    Make each glyph of a Text (or each submobject of any mobject) its own CSS node,
    tagged `tag`, so `char:nth-child(...)` or `animation-delay: calc(var(--i) * 40ms)` can
    style or stagger them one by one. Every glyph gets `--i` (its index) as inline style.
    """
    mob._css_container = True
    for i, sm in enumerate(mob.submobjects):
        sm._css_tag = tag
        existing = [d for d in (getattr(sm, "_css_inline", None) or []) if d.prop != "--i"]
        sm._css_inline = existing + [Declaration("--i", str(i))]
    _notify_css_change(mob)
    return mob


# =====================================================================
# Live restyling
# =====================================================================

_BATCH_DEPTH = 0
_PENDING_ROOTS: list[Any] = []
_RESTYLING = 0


def _notify_css_change(mob: Mobject) -> None:
    sig = getattr(mob, "_css_version", None)
    if sig is not None and hasattr(sig, "update"):
        sig.update(lambda v: v + 1)
    if _RESTYLING:
        return
    root = find_css_root(mob)
    if root is None:
        return
    binding = getattr(root, "_css_binding", None)
    if binding is None or not binding.live:
        return
    if _BATCH_DEPTH > 0:
        if not any(r is root for r in _PENDING_ROOTS):
            _PENDING_ROOTS.append(root)
        return
    restyle(root)


@contextmanager
def css_batch() -> Iterator[None]:
    """Group several class/state/style changes into one restyle."""
    global _BATCH_DEPTH
    _BATCH_DEPTH += 1
    try:
        yield
    finally:
        _BATCH_DEPTH -= 1
        if _BATCH_DEPTH == 0:
            roots = list(_PENDING_ROOTS)
            _PENDING_ROOTS.clear()
            for r in roots:
                restyle(r)


def find_css_root(mob: Mobject) -> Mobject | None:
    """The root of the bound stylesheet `mob` was styled under, if any."""
    cur = mob
    seen = 0
    while cur is not None and seen < 256:
        if getattr(cur, "_css_binding", None) is not None:
            return cur
        cur = getattr(cur, "_css_parent", None)
        seen += 1
    return None


class CSSBinding:
    def __init__(self, sheet: StyleSheet, viewport: tuple[float, float], live: bool = True):
        self.sheet = sheet
        self.viewport = resolve_viewport(viewport)
        self.live = live


def restyle(mob: Mobject | None = None, subtree_only: bool = False) -> None:
    """
    Apply the bound stylesheet again. With `subtree_only`, only `mob`'s subtree is styled
    (ancestors are laid out again around it); otherwise the whole bound tree is.
    """
    if mob is None:
        return
    root = find_css_root(mob)
    if root is None:
        # No bound sheet: still honor inline styles and animation layers
        root = mob
        if getattr(root, "_css_binding", None) is None:
            root._css_binding = CSSBinding(StyleSheet(""), DEFAULT_VIEWPORT, live=True)
    binding = root._css_binding
    if subtree_only and mob is not root and getattr(mob, "_css_ctx", None) is not None:
        _restyle_subtree(mob, binding)
    else:
        _apply_tree(root, binding)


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


def _same_type_siblings(ctx: _NodeContext) -> tuple[int, int]:
    tag = get_css_tag(ctx.mob)
    same = [i for i, s in enumerate(ctx.siblings) if get_css_tag(s) == tag]
    return same.index(ctx.index) if ctx.index in same else 0, len(same)


def _split_selector_list(arg: str) -> list[str]:
    from datacut.css.parser import _split_top_level
    return _split_top_level(arg, ",")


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
        elif pname == "nth-last-child":
            if not parg or not parse_nth_child(parg, len(ctx.siblings) - ctx.index):
                return False
        elif pname in ("first-of-type", "last-of-type", "nth-of-type", "only-of-type"):
            idx, total = _same_type_siblings(ctx)
            if pname == "first-of-type" and idx != 0:
                return False
            if pname == "last-of-type" and idx != total - 1:
                return False
            if pname == "only-of-type" and total != 1:
                return False
            if pname == "nth-of-type" and (not parg or not parse_nth_child(parg, idx + 1)):
                return False
        elif pname == "empty":
            if len(_css_children(mob)) > 0:
                return False
        elif pname == "not":
            if parg and any(match_selector(parse_selector(s), ctx) for s in _split_selector_list(parg)):
                return False
        elif pname in ("is", "where", "matches"):
            if not parg or not any(match_selector(parse_selector(s), ctx) for s in _split_selector_list(parg)):
                return False
        elif pname == "has":
            if not parg or not _has_descendant_matching(ctx, parg):
                return False
        else:
            # State pseudo-classes like :hover, :active, :focus, :checked
            if pname not in get_css_pseudos(mob):
                return False
    return True


def _has_descendant_matching(ctx: _NodeContext, arg: str) -> bool:
    sels = [parse_selector(s.lstrip("> ").strip()) for s in _split_selector_list(arg)]

    def _walk(node_ctx: _NodeContext) -> bool:
        kids = _css_children(node_ctx.mob)
        for i, k in enumerate(kids):
            kctx = _NodeContext(k, parent=node_ctx, siblings=kids, index=i)
            if any(match_selector(s, kctx) for s in sels):
                return True
            if _walk(kctx):
                return True
        return False

    return _walk(ctx)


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
        # The combinator joining this part to the one before is stored on this part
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
    A parsed DataCut CSS stylesheet supporting selectors, specificity, cascade,
    inheritance, `:root` custom properties (`--var` / `var()`), `@media` queries,
    `calc()`, gradients, background images and `@keyframes`.
    """

    def __init__(self, css_text: str = ""):
        self.css_text = css_text
        self.keyframes: dict[str, Keyframes] = {}
        self.rules: list[CSSRule] = parse_stylesheet(css_text, self.keyframes)

    def add_css(self, css_text: str) -> StyleSheet:
        offset = max((r.order for r in self.rules), default=0)
        new_rules = parse_stylesheet(css_text, self.keyframes)
        for r in new_rules:
            r.order += offset
        self.rules.extend(new_rules)
        self.css_text = (self.css_text + "\n" + css_text).strip()
        return self

    def get_keyframes(self, name: str) -> Keyframes | None:
        kf = self.keyframes.get(name)
        if kf is None:
            from datacut.css.presets import get_preset_keyframes
            kf = get_preset_keyframes(name)
        return kf

    def compute_style(
        self,
        ctx: _NodeContext,
        parent_computed: dict[str, str] | None = None,
        viewport: tuple[float, float] = DEFAULT_VIEWPORT,
        own_out: set[str] | None = None,
        layers: Sequence[dict[str, str]] | None = None,
    ) -> dict[str, str]:
        """
        Compute the final cascaded & inherited property dictionary for `ctx.mob`.

        `own_out` receives the properties set on this node itself (rather than inherited);
        `layers` are animation values laid over everything (later layers win).
        """
        vw, vh = viewport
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

        inline_decls = getattr(ctx.mob, "_css_inline", None) or []
        for idx, decl in enumerate(inline_decls):
            _consider(decl, 1, (0, 0, 0), 100000 + idx)

        computed: dict[str, str] = {}
        if parent_computed:
            for k, v in parent_computed.items():
                if k.startswith("--") or k in INHERITED_PROPERTIES:
                    computed[k] = v

        for prop, entry in winners.items():
            val = entry[6]
            low = val.strip().lower()
            if low == "inherit":
                if parent_computed and prop in parent_computed:
                    computed[prop] = parent_computed[prop]
                continue
            if low in ("initial", "unset", "revert"):
                if low == "unset" and prop in INHERITED_PROPERTIES and parent_computed and prop in parent_computed:
                    computed[prop] = parent_computed[prop]
                else:
                    computed.pop(prop, None)
                continue
            computed[prop] = val
            if own_out is not None:
                own_out.add(prop)

        # Animation layers: custom properties first, so var() sees them
        layer_list = [l for l in (layers or []) if l]
        for layer in layer_list:
            for k, v in layer.items():
                if k.startswith("--"):
                    computed[k] = v

        custom_props = {k: v for k, v in computed.items() if k.startswith("--")}
        for k, v in list(computed.items()):
            if not k.startswith("--") and "var(" in v:
                computed[k] = resolve_css_vars(v, custom_props)

        for layer in layer_list:
            for k, v in layer.items():
                if not k.startswith("--"):
                    computed[k] = v
                    if own_out is not None:
                        own_out.add(k)

        # currentColor
        cur = computed.get("color")
        if cur:
            for k, v in list(computed.items()):
                if k != "color" and "currentcolor" in v.lower():
                    computed[k] = re.sub(r"(?i)currentcolor", cur, v)
        return computed


# =====================================================================
# Tree helpers
# =====================================================================

def _is_container(mob: Mobject) -> bool:
    flag = getattr(mob, "_css_container", None)
    if flag is not None:
        return bool(flag)
    if getattr(mob, "_is_layout_box", False):
        return True
    from datacut.mobject.mobject import Group
    from datacut.mobject.types.vectorized_mobject import VGroup
    t = type(mob)
    if t is Group or t is VGroup:
        return True
    return t.__name__ in ("ReactiveGroup",)


def _css_children(mob: Mobject) -> list[Mobject]:
    if getattr(mob, "_is_layout_box", False):
        return list(mob.layout_children)
    if _is_container(mob):
        return list(mob.submobjects)
    return []


def _font_px(style: dict[str, str] | None, parent_px: float = DEFAULT_FONT_PX) -> float:
    if not style or "font-size" not in style:
        return parent_px
    raw = style["font-size"].strip().lower()
    keywords = {
        "xx-small": 0.5, "x-small": 0.625, "small": 0.8125, "medium": 1.0,
        "large": 1.125, "x-large": 1.5, "xx-large": 2.0, "xxx-large": 3.0,
        "smaller": 0.833, "larger": 1.2,
    }
    if raw in keywords:
        return (parent_px if raw in ("smaller", "larger") else DEFAULT_FONT_PX) * keywords[raw]
    if raw.endswith("em") and not raw.endswith("rem"):
        try:
            return float(raw[:-2]) * parent_px
        except ValueError:
            return parent_px
    if raw.endswith("%"):
        try:
            return float(raw[:-1]) / 100.0 * parent_px
        except ValueError:
            return parent_px
    if re.match(r"^[+-]?(\d+\.?\d*|\.\d+)$", raw):
        return float(raw)
    u = parse_length(raw, font_size_px=parent_px)
    return parent_px if u is None else u * DEFAULT_PX_PER_UNIT


def css_px(value: Any, viewport: tuple[float, float] = DEFAULT_VIEWPORT, default: float = 0.0) -> float:
    """
    A width-like CSS value (stroke and border widths) in CSS px. Python numbers and
    unitless strings are px, as in SVG; other units go through DataCut units.
    """
    if value is None:
        return default
    if isinstance(value, (int, float, np.floating)):
        return float(value)
    s = str(value).strip().lower()
    if s in ("", "none", "auto"):
        return default
    if s in ("thin", "medium", "thick"):
        return {"thin": 1.0, "medium": 3.0, "thick": 5.0}[s]
    if re.match(r"^[+-]?(\d+\.?\d*|\.\d+)$", s):
        return float(s)
    u = parse_length(s, viewport_w=viewport[0], viewport_h=viewport[1])
    return default if u is None else u * DEFAULT_PX_PER_UNIT


def _length(value: Any, ref: float, viewport: tuple[float, float], font_px: float = DEFAULT_FONT_PX) -> float | None:
    return parse_length(value, parent_size=ref, viewport_w=viewport[0], viewport_h=viewport[1], font_size_px=font_px)


# =====================================================================
# Transforms (undo / redo)
# =====================================================================

def _node_rect(mob: Mobject) -> tuple[np.ndarray, float, float]:
    """(center, width, height) of the box a node's transform refers to."""
    rect = getattr(mob, "get_layout_rect", None)
    if callable(rect):
        r = rect()
        if r is not None:
            return r
    return mob.get_center().copy(), float(mob.get_width()), float(mob.get_height())


def _parse_origin(value: str | None, w: float, h: float, viewport) -> tuple[float, float]:
    """transform-origin as an offset (Manim coords) from the box center."""
    if not value:
        return 0.0, 0.0
    toks = value.strip().lower().split()[:2]
    if len(toks) == 1:
        toks.append("center")
    if toks[0] in ("top", "bottom") or toks[1] in ("left", "right"):
        toks = [toks[1], toks[0]]

    def frac(tok: str, size: float, table: dict[str, float]) -> float:
        if tok in table:
            return table[tok]
        if tok.endswith("%"):
            try:
                return float(tok[:-1]) / 100.0
            except ValueError:
                return 0.5
        v = _length(tok, size, viewport)
        return v / size if (v is not None and size > 1e-9) else 0.5

    fx = frac(toks[0], w, {"left": 0.0, "center": 0.5, "right": 1.0})
    fy = frac(toks[1], h, {"top": 0.0, "center": 0.5, "bottom": 1.0})
    return (fx - 0.5) * w, (0.5 - fy) * h


def _transform_spec(style: dict[str, str]) -> dict[str, str] | None:
    keys = ("transform", "translate", "rotate", "scale", "transform-origin")
    spec = {k: style[k] for k in keys if k in style and style[k].strip().lower() != "none"}
    if not any(k in spec for k in ("transform", "translate", "rotate", "scale")):
        return None
    return spec


def _spec_matrix(spec: dict[str, str], w: float, h: float, viewport) -> np.ndarray:
    ctx = ValueContext(box=(w, h), viewport=viewport)
    parts = []
    if "translate" in spec:
        toks = spec["translate"].split()
        parts.append(f"translate({', '.join(toks[:2])})")
    if "rotate" in spec:
        toks = spec["rotate"].split()
        parts.append(f"rotate({toks[-1]})")
    if "scale" in spec:
        toks = spec["scale"].split()
        parts.append(f"scale({', '.join(toks[:2])})")
    if "transform" in spec:
        parts.append(spec["transform"])
    return transform_to_matrix(" ".join(parts), ctx)


def _xf_undo(mob: Mobject) -> None:
    xf = getattr(mob, "_css_xf", None)
    if not xf or not xf.get("applied"):
        return
    base_points = xf.get("base_points")
    if base_points is not None:
        cur_c = mob.get_center() - xf["c_off"]
        for sub, rel_pts in base_points:
            if len(rel_pts):
                sub.set_points(rel_pts + cur_c)
        mob.refresh_bounding_box(recurse_down=True)
    mob._css_xf = dict(xf, applied=False, base_points=None)


def _xf_redo(mob: Mobject, viewport) -> None:
    xf = getattr(mob, "_css_xf", None)
    if not xf or xf.get("applied"):
        return
    spec = xf.get("spec")
    if not spec:
        return
    c, w, h = _node_rect(mob)
    m = _spec_matrix(spec, w, h, viewport)
    lin, t = css_matrix_to_manim(m)
    if np.allclose(lin, np.identity(2)) and np.allclose(t, 0.0):
        mob._css_xf = dict(xf, applied=False, identity=True)
        return
    base_points = [(sub, sub.get_points().copy() - c) for sub in mob.get_family()]
    ox, oy = _parse_origin(spec.get("transform-origin"), w, h, viewport)
    o = np.array([c[0] + ox, c[1] + oy, c[2]])
    m3 = np.identity(3)
    m3[:2, :2] = lin
    t3 = np.array([t[0], t[1], 0.0])
    mob.apply_points_function(lambda q: q @ m3.T + t3, about_point=o)
    new_center = mob.get_center()
    mob._css_xf = {
        "spec": spec, "applied": True,
        "rect": (w, h), "c_off": new_center - c, "base_points": base_points,
    }


def is_transformed(mob: Mobject) -> bool:
    xf = getattr(mob, "_css_xf", None)
    return bool(xf and xf.get("applied"))


def layout_size(mob: Mobject) -> tuple[float, float]:
    """Size a node takes in layout: as if untransformed, like CSS."""
    xf = getattr(mob, "_css_xf", None)
    if xf and xf.get("applied"):
        return xf["rect"]
    return float(mob.get_width()), float(mob.get_height())


def layout_place(mob: Mobject, point: np.ndarray) -> None:
    """Move a node so its untransformed box is centered on `point`."""
    xf = getattr(mob, "_css_xf", None)
    if xf and xf.get("applied"):
        mob.move_to(np.asarray(point) + xf["c_off"])
    else:
        mob.move_to(point)


def css_ancestors(mob: Mobject) -> list[Mobject]:
    """CSS ancestors of `mob`, outermost first."""
    chain = []
    cur = getattr(mob, "_css_parent", None)
    while cur is not None and len(chain) < 256:
        chain.append(cur)
        cur = getattr(cur, "_css_parent", None)
    chain.reverse()
    return chain


def with_untransformed(mob: Mobject, fn: Callable[[], Any], viewport=DEFAULT_VIEWPORT) -> Any:
    """Run `fn` with `mob` and its CSS ancestors' transforms taken off."""
    chain = [a for a in css_ancestors(mob) if is_transformed(a)]
    own = is_transformed(mob)
    for a in chain:
        _xf_undo(a)
    if own:
        _xf_undo(mob)
    try:
        return fn()
    finally:
        if own:
            _xf_redo(mob, viewport)
        for a in reversed(chain):
            _xf_redo(a, viewport)


# =====================================================================
# Paint
# =====================================================================

_PAINT_PROPS = (
    "color", "fill", "background-color", "background-image", "background-size",
    "background-repeat", "background-position", "stroke", "border-color", "stroke-width",
    "border-width", "fill-opacity", "stroke-opacity", "filter",
)


def _color_matrix(filter_value: str | None) -> tuple[np.ndarray | None, float]:
    """CSS color filter functions as a 3x3 matrix on linear-ish sRGB, plus an opacity factor."""
    if not filter_value or filter_value.strip().lower() == "none":
        return None, 1.0
    m = np.identity(3)
    op = 1.0
    used = False
    for grp in tokenize_value(filter_value):
        for tok in grp:
            if not isinstance(tok, Func):
                continue
            args = [t for g in tok.args for t in g]
            a0 = args[0] if args else None
            amt = 1.0
            if isinstance(a0, Num):
                amt = a0.value / 100.0 if a0.unit == "%" else a0.value
            n = tok.name
            if n == "brightness":
                m = np.diag([amt] * 3) @ m
                used = True
            elif n == "contrast":
                # Scaled here, moved about mid gray in _filter_rgb
                m = np.diag([amt] * 3) @ m
                used = True
            elif n == "saturate":
                s = amt
                m = np.array([
                    [0.213 + 0.787 * s, 0.715 - 0.715 * s, 0.072 - 0.072 * s],
                    [0.213 - 0.213 * s, 0.715 + 0.285 * s, 0.072 - 0.072 * s],
                    [0.213 - 0.213 * s, 0.715 - 0.715 * s, 0.072 + 0.928 * s],
                ]) @ m
                used = True
            elif n == "grayscale":
                s = 1.0 - min(max(amt if a0 is not None else 1.0, 0.0), 1.0)
                m = np.array([
                    [0.2126 + 0.7874 * s, 0.7152 - 0.7152 * s, 0.0722 - 0.0722 * s],
                    [0.2126 - 0.2126 * s, 0.7152 + 0.2848 * s, 0.0722 - 0.0722 * s],
                    [0.2126 - 0.2126 * s, 0.7152 - 0.7152 * s, 0.0722 + 0.9278 * s],
                ]) @ m
                used = True
            elif n == "sepia":
                s = 1.0 - min(max(amt if a0 is not None else 1.0, 0.0), 1.0)
                m = np.array([
                    [0.393 + 0.607 * s, 0.769 - 0.769 * s, 0.189 - 0.189 * s],
                    [0.349 - 0.349 * s, 0.686 + 0.314 * s, 0.168 - 0.168 * s],
                    [0.272 - 0.272 * s, 0.534 - 0.534 * s, 0.131 + 0.869 * s],
                ]) @ m
                used = True
            elif n == "hue-rotate":
                ang = 0.0
                if isinstance(a0, Num):
                    k = {"deg": 1.0, "rad": 180 / math.pi, "turn": 360.0}.get(a0.unit, 1.0)
                    ang = math.radians(a0.value * k)
                c, s = math.cos(ang), math.sin(ang)
                m = np.array([
                    [0.213 + c * 0.787 - s * 0.213, 0.715 - c * 0.715 - s * 0.715, 0.072 - c * 0.072 + s * 0.928],
                    [0.213 - c * 0.213 + s * 0.143, 0.715 + c * 0.285 + s * 0.140, 0.072 - c * 0.072 - s * 0.283],
                    [0.213 - c * 0.213 - s * 0.787, 0.715 - c * 0.715 + s * 0.715, 0.072 + c * 0.928 + s * 0.072],
                ]) @ m
                used = True
            elif n == "invert":
                # Not linear in the matrix sense, done in _filter_rgb
                used = True
            elif n == "opacity":
                op *= min(max(amt, 0.0), 1.0)
    return (m if used else None), op


def _filter_rgb(rgb: np.ndarray, filter_value: str | None, matrix: np.ndarray | None) -> np.ndarray:
    if matrix is None or not filter_value:
        return rgb
    out = rgb @ matrix.T
    low = filter_value.lower()
    cm = re.search(r"contrast\(\s*([\d.]+)(%?)\s*\)", low)
    if cm:
        c = float(cm.group(1)) / (100.0 if cm.group(2) else 1.0)
        out = out + (0.5 - 0.5 * c)
    im = re.search(r"invert\(\s*([\d.]*)(%?)\s*\)", low)
    if im:
        amt = 1.0 if not im.group(1) else float(im.group(1)) / (100.0 if im.group(2) else 1.0)
        out = out * (1.0 - amt) + (1.0 - out) * amt
    return np.clip(out, 0.0, 1.0)


def _capture_paint_base(m: Mobject) -> None:
    from datacut.mobject.types.vectorized_mobject import VMobject
    if getattr(m, "_css_paint_base", None) is not None:
        return
    if isinstance(m, VMobject):
        rows = m.data.rows_or_defaults
        m._css_paint_base = (
            np.array(m.uniforms["fill_rgba"], dtype=float).copy(),
            np.array(m.uniforms["fill_rgba_end"], dtype=float).copy(),
            np.array(rows["stroke_rgba"], dtype=float).copy(),
            np.array(rows["stroke_width"], dtype=float).copy(),
        )
    else:
        try:
            op = float(m.get_opacity()) if hasattr(m, "get_opacity") else 1.0
        except Exception:
            op = 1.0
        m._css_paint_base = (op,)


def _restore_paint_base(m: Mobject) -> None:
    from datacut.mobject.types.vectorized_mobject import VMobject
    from datacut.utils.iterables import resize_with_interpolation
    base = getattr(m, "_css_paint_base", None)
    if base is None:
        return
    if isinstance(m, VMobject) and len(base) == 4:
        fill, fill_end, stroke, stroke_w = base
        m.uniforms["fill_rgba"] = fill
        m.uniforms["fill_rgba_end"] = fill_end
        with m.data.being_written() as rows:
            n = len(rows)
            if n == 0:
                return
            rows["stroke_rgba"] = stroke if len(stroke) == n else resize_with_interpolation(stroke, n)
            rows["stroke_width"] = stroke_w if len(stroke_w) == n else resize_with_interpolation(stroke_w, n)
    elif len(base) == 1 and hasattr(m, "set_opacity"):
        try:
            m.set_opacity(base[0])
        except Exception:
            pass


def _paint_members(mob: Mobject) -> list[Mobject]:
    return [m for m in mob.get_family() if not getattr(m, "_css_skip_paint", False)]


def _sync_css_vfx(mob: Mobject, prefix: str, wanted: list[tuple[str, Callable[[], Any], dict[str, Any]]]) -> None:
    """Keep the effects CSS put on `mob` under `prefix` in step with `wanted`, in place."""
    if not hasattr(mob, "add_vfx"):
        return
    effects = list(getattr(mob, "_vfx_effects", None) or [])
    wanted_names = {name for name, _, _ in wanted}
    stale = [e for e in effects if str(getattr(e, "name", "")).startswith(prefix) and e.name not in wanted_names]
    for e in stale:
        try:
            mob._vfx_effects.remove(e)
        except (ValueError, AttributeError):
            pass
    for name, factory, params in wanted:
        existing = next((e for e in getattr(mob, "_vfx_effects", None) or [] if getattr(e, "name", None) == name), None)
        if existing is not None:
            for k, v in params.items():
                setattr(existing, k, v)
            for attached in getattr(existing, "_attached_effects", []) or []:
                for k, v in params.items():
                    setattr(attached, k, v)
        else:
            eff = factory()
            for k, v in params.items():
                setattr(eff, k, v)
            eff.name = name
            eff.allow_multiple = True
            mob.add_vfx(eff)


def _shadow_effects(prefix: str, value: str | None) -> list[tuple[str, Callable[[], Any], dict[str, Any]]]:
    from datacut.utils.vfx_presets import DropShadow
    out = []
    for i, sh in enumerate(parse_shadows(value)):
        if sh.inset:
            continue
        params = {
            "offset": (float(sh.x), float(-sh.y)),
            "radius": max(0.0, float(sh.blur)),
            "opacity": float(sh.color[3]),
            "color": rgb_to_hex(sh.color[:3]),
        }
        out.append((f"{prefix}shadow{i}", lambda: DropShadow(), params))
    return out


def _filter_effects(prefix: str, value: str | None, viewport) -> list[tuple[str, Callable[[], Any], dict[str, Any]]]:
    if not value or value.strip().lower() == "none":
        return []
    out = []
    for grp in tokenize_value(value):
        for tok in grp:
            if not isinstance(tok, Func):
                continue
            if tok.name == "blur":
                from datacut.utils.vfx_presets import GaussianBlur
                arg = " ".join(str(t.value) + t.unit for g in tok.args for t in g if isinstance(t, Num)) or "0"
                r = css_px(arg, viewport)
                out.append((f"{prefix}blur", lambda: GaussianBlur(), {"radius": max(0.0, r)}))
            elif tok.name == "drop-shadow":
                from datacut.css.values import serialize_token
                inner = " ".join(serialize_token(t) for g in tok.args for t in g)
                for name, fac, params in _shadow_effects(f"{prefix}drop", inner):
                    out.append((name, fac, params))
    return out


def refresh_paint(mob: Mobject, force: bool = False) -> None:
    """
    Paint a leaf node from its CSS paint declarations and opacities. Does nothing when
    those have not changed since last time, so colors set from code persist until CSS
    paint changes again.
    """
    from datacut.mobject.types.vectorized_mobject import VMobject
    decls: dict[str, str] = getattr(mob, "_css_paint_decls", None) or {}
    own_op = float(getattr(mob, "_css_own_opacity", 1.0))
    inh_op = float(getattr(mob, "_inherited_opacity", 1.0))
    key = (tuple(sorted(decls.items())), round(own_op, 6), round(inh_op, 6))
    if not force and getattr(mob, "_css_paint_key", None) == key:
        return
    mob._css_paint_key = key
    members = _paint_members(mob)
    has_base = any(getattr(m, "_css_paint_base", None) is not None for m in members)
    factor = own_op * inh_op
    if not decls and abs(factor - 1.0) < 1e-9 and not has_base:
        return
    for m in members:
        _capture_paint_base(m)
        _restore_paint_base(m)

    viewport = getattr(mob, "_css_viewport", None) or get_default_viewport()
    filter_val = decls.get("filter")
    matrix, filter_op = _color_matrix(filter_val)
    factor *= filter_op

    color_val = decls.get("color")
    fill_val = decls.get("fill") or decls.get("background-color")
    bg_img_val = decls.get("background-image")
    stroke_col = decls.get("stroke") or decls.get("border-color")
    stroke_w = decls.get("stroke-width") or decls.get("border-width")

    shader_wanted: list[tuple[str, Callable[[], Any], dict[str, Any]]] = []
    if isinstance(mob, VMobject):
        if bg_img_val and bg_img_val.strip().lower() not in ("none",):
            fill_obj: Any = None
            if "gradient(" in bg_img_val.lower():
                fill_obj = parse_gradient(bg_img_val)
            elif bg_img_val.strip().lower().startswith("url("):
                fill_obj = parse_background_image(bg_img_val)
                if fill_obj is not None:
                    if "background-size" in decls:
                        fill_obj.size = decls["background-size"].strip().lower()
                    if "background-repeat" in decls:
                        fill_obj.repeat = decls["background-repeat"].strip().lower()
                    if "background-position" in decls:
                        fill_obj.position = _parse_position_pair(decls["background-position"])
            if fill_obj is not None:
                if not mob.has_fill():
                    mob.set_fill(color="#FFFFFF", opacity=1.0)
                from datacut.css.shader_fill import ShaderFill, _coerce_fill
                shader_wanted.append((
                    "cssfill:main", lambda f=fill_obj: ShaderFill(f),
                    {"fill": _coerce_fill(fill_obj), "fill_b": None, "mix_alpha": 0.0, "opacity": float(factor)},
                ))
        if fill_val and fill_val.strip().lower() not in ("none",):
            rgba = parse_css_color(fill_val)
            mob.set_fill(rgb_to_hex(_filter_rgb(rgba[:3], filter_val, matrix)), opacity=float(rgba[3]))
        elif fill_val and fill_val.strip().lower() == "none":
            mob.set_fill(opacity=0.0)
        elif color_val and color_val.strip().lower() not in ("none",) and not bg_img_val:
            rgba = parse_css_color(color_val)
            mob.set_color(rgb_to_hex(_filter_rgb(rgba[:3], filter_val, matrix)))
            factor *= float(rgba[3])
        if stroke_col and stroke_col.strip().lower() != "none":
            s_rgba = parse_css_color(stroke_col)
            mob.set_stroke(color=rgb_to_hex(_filter_rgb(s_rgba[:3], filter_val, matrix)), opacity=float(s_rgba[3]))
        elif stroke_col and stroke_col.strip().lower() == "none":
            mob.set_stroke(width=0.0)
        if stroke_w is not None:
            mob.set_stroke(width=max(0.0, css_px(stroke_w, viewport)))
        if "fill-opacity" in decls:
            try:
                mob.set_fill(opacity=float(decls["fill-opacity"]))
            except ValueError:
                pass
        if "stroke-opacity" in decls:
            try:
                mob.set_stroke(opacity=float(decls["stroke-opacity"]))
            except ValueError:
                pass
        # Color filters on colors CSS did not set
        if matrix is not None and not (fill_val or color_val):
            for m in members:
                if isinstance(m, VMobject):
                    for key_name in ("fill_rgba", "fill_rgba_end"):
                        c = np.array(m.uniforms[key_name], dtype=float)
                        c[:3] = _filter_rgb(c[:3], filter_val, matrix)
                        m.uniforms[key_name] = c
        # Opacity multiplies everything
        if abs(factor - 1.0) > 1e-9:
            for m in members:
                if isinstance(m, VMobject):
                    for key_name in ("fill_rgba", "fill_rgba_end"):
                        c = np.array(m.uniforms[key_name], dtype=float)
                        c[3] *= factor
                        m.uniforms[key_name] = c
                    with m.data.being_written() as rows:
                        if len(rows):
                            rows["stroke_rgba"][:, 3] *= factor
                elif hasattr(m, "set_opacity") and not m.get_family()[1:]:
                    base = getattr(m, "_css_paint_base", (1.0,))
                    try:
                        m.set_opacity(float(base[0]) * factor if len(base) == 1 else factor)
                    except Exception:
                        pass
    else:
        if color_val:
            rgba = parse_css_color(color_val)
            try:
                mob.set_color(rgb_to_hex(rgba[:3]))
            except Exception:
                pass
        if abs(factor - 1.0) > 1e-9 or has_base:
            for m in members:
                base = getattr(m, "_css_paint_base", (1.0,))
                if hasattr(m, "set_opacity") and len(base) == 1:
                    try:
                        m.set_opacity(float(base[0]) * factor)
                    except Exception:
                        pass
    _sync_css_vfx(mob, "cssfill:", shader_wanted)


# =====================================================================
# Applying computed CSS to nodes
# =====================================================================

def _apply_typography(mob: Mobject, style: dict[str, str], parent_font_px: float, viewport) -> None:
    if not hasattr(mob, "font_size") or not hasattr(mob, "text"):
        return
    base_px = float(getattr(mob, "_css_base_font_px", None) or getattr(mob, "font_size", DEFAULT_FONT_PX) or DEFAULT_FONT_PX)
    if getattr(mob, "_css_base_font_px", None) is None:
        mob._css_base_font_px = base_px
    current = float(getattr(mob, "_css_font_px", base_px))

    # Weight / family / style: the glyphs themselves change, so the text is built again
    want_font = {
        "weight": _css_weight(style.get("font-weight")),
        "font": style.get("font-family", "").split(",")[0].strip().strip("'\"") or None,
        "slant": _css_slant(style.get("font-style")),
    }
    want_key = tuple(sorted((k, v) for k, v in want_font.items() if v))
    if want_key != getattr(mob, "_css_font_key", ()):
        if _rebuild_text(mob, want_font, current, want_key, viewport):
            mob._css_font_key = want_key

    target = _font_px(style, parent_font_px) if "font-size" in style else base_px
    if abs(target - current) > 1e-6 and current > 1e-9:
        mob.scale(target / current)
        mob._css_font_px = target
        if getattr(mob, "_css_letter_spacing", 0.0):
            mob._css_letter_spacing = float(mob._css_letter_spacing) * target / current

    ls_raw = style.get("letter-spacing")
    prev_ls = float(getattr(mob, "_css_letter_spacing", 0.0))
    ls = 0.0
    if ls_raw and ls_raw.strip().lower() != "normal":
        raw = ls_raw.strip().lower()
        if raw.endswith("em") and not raw.endswith("rem"):
            ls = float(raw[:-2]) * target / DEFAULT_PX_PER_UNIT
        else:
            ls = _length(raw, 0.0, viewport, target) or 0.0
    if abs(ls - prev_ls) > 1e-9 and mob.submobjects:
        delta = ls - prev_ls
        n = len(mob.submobjects)
        center = mob.get_center().copy()
        for i, sm in enumerate(mob.submobjects):
            sm.shift(np.array([delta * (i - (n - 1) / 2.0), 0.0, 0.0]))
        mob.move_to(center)
        mob._css_letter_spacing = ls


def _css_weight(val: str | None) -> str | None:
    if not val:
        return None
    v = val.strip().lower()
    if v in ("bold", "bolder") or (v.isdigit() and int(v) >= 600):
        return "BOLD"
    if v in ("normal", "lighter") or v.isdigit():
        return None
    return None


def _css_slant(val: str | None) -> str | None:
    if not val:
        return None
    v = val.strip().lower()
    if v in ("italic", "oblique"):
        return "ITALIC"
    return None


def _rebuild_text(mob: Mobject, want: dict[str, Any], font_px: float,
                  key: tuple = (), viewport=DEFAULT_VIEWPORT) -> bool:
    """
    Build a text again with another weight/family/slant. In the browser text is only built
    asynchronously: the new glyphs are fetched in the background and swapped in when ready
    (frames wait for them, see `css_fonts_ready`), so this returns False there.
    """
    cls = type(mob)
    text = getattr(mob, "text", None)
    if not isinstance(text, str):
        return False
    kwargs: dict[str, Any] = {"font_size": font_px}
    if want.get("weight"):
        kwargs["weight"] = want["weight"]
    if want.get("font"):
        kwargs["font"] = want["font"]
    if want.get("slant"):
        kwargs["slant"] = want["slant"]
    if sys.platform == "emscripten":
        _rebuild_text_later(mob, cls, text, kwargs, key, viewport)
        return False
    try:
        new = cls(text, **kwargs)
    except Exception:
        return False
    _adopt_text(mob, new)
    return True


def _adopt_text(mob: Mobject, new: Mobject) -> None:
    """Give `mob` the glyphs of `new`, keeping its place and paint."""
    center = mob.get_center().copy()
    try:
        new.match_style(mob)
    except Exception:
        pass
    mob.become(new)
    mob.move_to(center)
    for m in mob.get_family():
        m._css_paint_base = None
    mob._css_paint_key = None
    # Fresh glyphs carry no letter spacing yet
    mob._css_letter_spacing = 0.0


# Text rebuilt in the browser: (class, text, kwargs) -> a built copy, and the builds in flight
_BROWSER_TEXT_CACHE: dict[tuple, Mobject] = {}
_FONT_TASKS: set = set()
_FONT_WAITERS = 0


def _rebuild_text_later(mob: Mobject, cls: type, text: str, kwargs: dict[str, Any],
                        key: tuple, viewport) -> None:
    if getattr(mob, "_css_font_pending", None) == key:
        return
    create = getattr(cls, "create", None)
    if create is None:
        return
    mob._css_font_pending = key
    import asyncio

    async def run() -> None:
        ck = (cls, text, tuple(sorted(kwargs.items())))
        built = _BROWSER_TEXT_CACHE.get(ck)
        if built is None:
            made = create(text, **kwargs)
            built = await made if asyncio.iscoroutine(made) or isinstance(made, asyncio.Future) else made
            _BROWSER_TEXT_CACHE[ck] = built
        if getattr(mob, "_css_font_pending", None) != key:
            return  # the style moved on while this was built
        mob._css_font_pending = None
        with_untransformed(mob, lambda: _adopt_text(mob, built.copy()), viewport)
        mob._css_font_key = key
        restyle(mob)
        if _FONT_WAITERS == 0:
            # Nothing is about to draw a frame: show it now (a paused editor)
            try:
                from datacut.scene.timeline import active_timeline
                from datacut.utils.visual_editor import _redraw
                tl = active_timeline()
                scene = getattr(getattr(tl, "_tl", tl), "scene", None)
                if scene is not None:
                    _redraw(scene)
            except Exception:
                pass

    try:
        task = asyncio.ensure_future(run())
    except Exception:
        mob._css_font_pending = None
        return
    _FONT_TASKS.add(task)
    task.add_done_callback(_FONT_TASKS.discard)


def fonts_pending() -> bool:
    """Whether some text is still being rebuilt for its CSS font (browser only)."""
    return bool(_FONT_TASKS)


async def css_fonts_ready() -> None:
    """Wait until every text restyled with another font-weight/family/style has its glyphs."""
    global _FONT_WAITERS
    import asyncio
    _FONT_WAITERS += 1
    try:
        while _FONT_TASKS:
            await asyncio.gather(*list(_FONT_TASKS), return_exceptions=True)
    finally:
        _FONT_WAITERS -= 1


def _apply_leaf_size(mob: Mobject, style: dict[str, str], viewport, parent_size: tuple[float, float]) -> None:
    applied = getattr(mob, "_css_size_applied", None) or {}
    base = getattr(mob, "_css_base_size", None)
    want_w = _length(style["width"], parent_size[0], viewport) if "width" in style else None
    want_h = _length(style["height"], parent_size[1], viewport) if "height" in style else None
    if (want_w or want_h) and base is None:
        base = (float(mob.get_width()), float(mob.get_height()))
        mob._css_base_size = base
    if base is not None and not want_w and not want_h and applied:
        # Back to the size it had before CSS sized it
        if base[0] > 1e-9 and mob.get_width() > 1e-9:
            mob.set_width(base[0], stretch=bool(applied.get("both")))
        if applied.get("both") and base[1] > 1e-9 and mob.get_height() > 1e-9:
            mob.set_height(base[1], stretch=True)
        mob._css_size_applied = {}
        return
    if want_w and want_h:
        mob.set_width(want_w, stretch=True)
        mob.set_height(want_h, stretch=True)
        mob._css_size_applied = {"w": True, "h": True, "both": True}
    elif want_w and want_w > 0:
        mob.set_width(want_w)
        mob._css_size_applied = {"w": True}
    elif want_h and want_h > 0:
        mob.set_height(want_h)
        mob._css_size_applied = {"h": True}


def _apply_node_box_props(mob: Mobject, style: dict[str, str], viewport) -> None:
    """Layout-facing properties any child can carry: margin, flex, position, z-index."""
    vw, vh = viewport
    if any(k in style for k in ("margin-top", "margin-right", "margin-bottom", "margin-left")):
        mob._css_margin = tuple(
            (_length(style.get(f"margin-{side}", "0"), vw, viewport) or 0.0)
            for side in ("top", "right", "bottom", "left")
        )
    elif hasattr(mob, "_css_margin"):
        mob._css_margin = (0.0, 0.0, 0.0, 0.0)
    if not getattr(mob, "_is_layout_box", False):
        if "flex-grow" in style:
            try:
                mob.flex_grow = float(style["flex-grow"])
            except ValueError:
                pass
        if "flex-shrink" in style:
            try:
                mob._css_flex_shrink = float(style["flex-shrink"])
            except ValueError:
                pass
        mob._css_align_self = style.get("align-self")
    pos = style.get("position", "").strip().lower()
    mob._css_position = pos or None
    mob._css_offsets = {
        side: style[side] for side in ("top", "right", "bottom", "left", "inset") if side in style
    } or None
    z = style.get("z-index")
    try:
        mob._css_z = int(float(z)) if z not in (None, "", "auto") else None
    except ValueError:
        mob._css_z = None
    mob._css_display_none = style.get("display", "").strip().lower() == "none"


def _apply_leaf(mob: Mobject, style: dict[str, str], ctx: _NodeContext, parent_style: dict[str, str] | None, viewport) -> None:
    mob._css_viewport = viewport
    parent_font = _font_px(parent_style, DEFAULT_FONT_PX) if parent_style else DEFAULT_FONT_PX
    _apply_typography(mob, style, parent_font, viewport)
    parent = ctx.parent.mob if ctx.parent is not None else None
    psize = (viewport[0], viewport[1])
    if parent is not None and getattr(parent, "_is_layout_box", False):
        r = parent.get_layout_rect() if hasattr(parent, "get_layout_rect") else None
        if r is not None:
            psize = (r[1], r[2])
    _apply_leaf_size(mob, style, viewport, psize)

    hidden = (
        style.get("display", "").strip().lower() == "none"
        or style.get("visibility", "").strip().lower() in ("hidden", "collapse")
    )
    try:
        own = float(style.get("opacity", "1"))
    except ValueError:
        own = 1.0
    mob._css_own_opacity = 0.0 if hidden else max(0.0, min(1.0, own))
    mob._css_paint_decls = {k: style[k] for k in _PAINT_PROPS if k in style}
    refresh_paint(mob)

    shadow_src = style.get("box-shadow") or style.get("text-shadow")
    wanted = _shadow_effects("cssfx:", shadow_src) + _filter_effects("cssfx:f", style.get("filter"), viewport)
    _sync_css_vfx(mob, "cssfx:", wanted)


def _apply_container(mob: Mobject, style: dict[str, str]) -> None:
    hidden = (
        style.get("display", "").strip().lower() == "none"
        or style.get("visibility", "").strip().lower() in ("hidden", "collapse")
    )
    try:
        own = float(style.get("opacity", "1"))
    except ValueError:
        own = 1.0
    mob._css_own_opacity = 0.0 if hidden else max(0.0, min(1.0, own))


def own_opacity(mob: Mobject) -> float:
    if getattr(mob, "_is_layout_box", False) and hasattr(mob, "get_own_opacity"):
        return float(mob.get_own_opacity())
    return float(getattr(mob, "_css_own_opacity", 1.0))


def propagate_opacity(mob: Mobject) -> None:
    """Hand `mob`'s effective opacity down to its CSS children."""
    factor = own_opacity(mob) * float(getattr(mob, "_inherited_opacity", 1.0))
    for child in _css_children(mob):
        if abs(float(getattr(child, "_inherited_opacity", 1.0)) - factor) < 1e-9 and getattr(child, "_css_paint_key", None) is not None:
            continue
        child._inherited_opacity = factor
        if _is_container(child):
            if getattr(child, "_is_layout_box", False) and hasattr(child, "refresh_own_paint"):
                child.refresh_own_paint()
            propagate_opacity(child)
        else:
            refresh_paint(child)


# =====================================================================
# Tree application
# =====================================================================

def _style_walk(
    ctx: _NodeContext,
    parent_style: dict[str, str] | None,
    binding: CSSBinding,
) -> None:
    global _RESTYLING
    mob = ctx.mob
    viewport = binding.viewport
    sheet = binding.sheet

    _xf_undo(mob)

    own: set[str] = set()
    layers = getattr(mob, "_css_layers", None)
    computed = sheet.compute_style(ctx, parent_computed=parent_style, viewport=viewport, own_out=own, layers=layers)
    mob._computed_css = computed
    mob._css_own_props = frozenset(own)
    mob._css_ctx = ctx
    mob._css_parent_style = parent_style
    mob._css_parent = ctx.parent.mob if ctx.parent is not None else None
    mob._css_viewport = viewport
    if ctx.parent is not None:
        p = ctx.parent.mob
        mob._inherited_opacity = own_opacity(p) * float(getattr(p, "_inherited_opacity", 1.0))
    elif getattr(mob, "_css_binding", None) is not None:
        mob._inherited_opacity = float(getattr(mob, "_inherited_opacity", 1.0))

    _apply_node_box_props(mob, computed, viewport)

    if getattr(mob, "_is_layout_box", False) and hasattr(mob, "_apply_computed_css"):
        mob._apply_computed_css(computed, viewport=viewport)
        mob._css_own_opacity = own_opacity(mob)
    elif _is_container(mob):
        _apply_container(mob, computed)
    else:
        _apply_leaf(mob, computed, ctx, parent_style, viewport)

    children = _css_children(mob)
    for idx, child in enumerate(children):
        child_ctx = _NodeContext(child, parent=ctx, siblings=children, index=idx)
        _style_walk(child_ctx, computed, binding)

    if getattr(mob, "_is_layout_box", False) and hasattr(mob, "relayout"):
        mob.relayout()

    spec = _transform_spec(computed)
    xf = getattr(mob, "_css_xf", None)
    if spec is not None:
        mob._css_xf = {"spec": spec, "applied": False}
        _xf_redo(mob, viewport)
    elif xf is not None:
        mob._css_xf = None


def _apply_tree(root: Mobject, binding: CSSBinding) -> None:
    global _RESTYLING
    _RESTYLING += 1
    try:
        _style_walk(_NodeContext(root), None, binding)
    finally:
        _RESTYLING -= 1
    _record_current(root)


def _restyle_subtree(node: Mobject, binding: CSSBinding) -> None:
    global _RESTYLING
    ctx: _NodeContext = node._css_ctx
    chain = css_ancestors(node)
    _RESTYLING += 1
    try:
        undone = []
        for a in chain:
            if is_transformed(a):
                _xf_undo(a)
                undone.append(a)
        _style_walk(ctx, getattr(node, "_css_parent_style", None), binding)
        for a in reversed(chain):
            if getattr(a, "_is_layout_box", False) and hasattr(a, "relayout"):
                a.relayout()
        for a in reversed(undone):
            _xf_redo(a, binding.viewport)
    finally:
        _RESTYLING -= 1
    _record_current(node)


def _record_current(root: Mobject) -> None:
    """Remember every node's effective style, which transitions start from."""
    stack = [root]
    while stack:
        m = stack.pop()
        comp = getattr(m, "_computed_css", None)
        if comp is not None:
            m._css_current = dict(comp)
        stack.extend(_css_children(m))


def iter_css_nodes(root: Mobject) -> Iterator[Mobject]:
    stack = [root]
    while stack:
        m = stack.pop()
        yield m
        stack.extend(reversed(_css_children(m)))


def apply_css(
    root: Mobject,
    css: str | StyleSheet,
    viewport: tuple[float, float] = DEFAULT_VIEWPORT,
    live: bool = True,
) -> Mobject:
    """
    Apply a DataCut CSS stylesheet (string or `StyleSheet`) recursively to `root`
    and its descendants. For `LayoutBox` trees, delegates layout properties directly
    into their reactive style store and triggers relayout.

    The sheet stays bound to `root`: with `live`, later class, state or inline-style
    changes anywhere in the tree restyle it at once. Applying again is idempotent.
    """
    sheet = css if isinstance(css, StyleSheet) else StyleSheet(css)
    root._css_binding = CSSBinding(sheet, viewport, live=live)
    root._css_parent = None
    _apply_tree(root, root._css_binding)
    return root


def get_stylesheet(mob: Mobject) -> StyleSheet | None:
    root = find_css_root(mob)
    return root._css_binding.sheet if root is not None else None


def get_computed_style(mob: Mobject) -> dict[str, str]:
    """The node's last computed style (cascade + inheritance + animation layers)."""
    return dict(getattr(mob, "_computed_css", None) or {})


def explain_style(mob: Mobject) -> list[dict[str, Any]]:
    """
    Which rules match `mob`, most specific last, with the declarations each one sets and
    whether each declaration won the cascade. What the Visual Editor's style panel shows.
    """
    root = find_css_root(mob)
    ctx = getattr(mob, "_css_ctx", None)
    if root is None or ctx is None:
        return []
    sheet = root._css_binding.sheet
    vw, vh = root._css_binding.viewport
    computed = getattr(mob, "_computed_css", {}) or {}
    out = []
    for rule in sheet.rules:
        if rule.media and not evaluate_media_query(rule.media, vw, vh):
            continue
        matched = [s for s in rule.selectors if match_selector(s, ctx)]
        if not matched:
            continue
        best = max(matched, key=lambda s: s.specificity())
        out.append({
            "selector": best.raw,
            "specificity": best.specificity(),
            "order": rule.order,
            "media": rule.media,
            "declarations": [
                {"prop": d.prop, "value": d.value, "important": d.important}
                for d in rule.declarations
            ],
        })
    inline = getattr(mob, "_css_inline", None) or []
    if inline:
        out.append({
            "selector": "style=\"...\"", "specificity": (1, 0, 0, 0), "order": 10 ** 6, "media": None,
            "declarations": [{"prop": d.prop, "value": d.value, "important": d.important} for d in inline],
        })
    out.sort(key=lambda r: (tuple(r["specificity"]), r["order"]))
    # The winner of each property is the declaration with the highest cascade key
    best: dict[str, tuple] = {}
    for i, r in enumerate(out):
        inline = 1 if r["selector"].startswith("style=") else 0
        for d in r["declarations"]:
            key = (1 if d["important"] else 0, inline, tuple(r["specificity"]), r["order"])
            if d["prop"] not in best or key >= best[d["prop"]][0]:
                best[d["prop"]] = (key, i, id(d))
    for i, r in enumerate(out):
        for d in r["declarations"]:
            d["active"] = best.get(d["prop"], (None, None, None))[2] == id(d)
    return out
