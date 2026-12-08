"""
The Visual Editor's CSS panel, its Python side.

Live (on the running scene, undone by running it again):
    inspect_css_json(scene, ref)          what the panel shows for a mobject: its classes, id,
                                          states, computed style and the rules behind each
                                          value, its box (padding, margin, children) and the
                                          stylesheet bound to its tree
    preview_css_json(scene, ref, action)  try a change at once: hover/active a node, set its
                                          classes or inline style, swap the whole stylesheet,
                                          scrub a `@keyframes` animation

Code (surgical edits, through `apply_visual_operation`, ops named `css_*`):
    css_set_stylesheet   the text of the stylesheet passed to apply_css (made when missing)
    css_set_rule         one declaration of one rule of that stylesheet (rule made if missing)
    css_set_keyframes    one `@keyframes` block of it
    css_set_classes      a mobject's classes: `css_class=` of a layout box, else set_classes(...)
    css_set_id           its id: `css_id=`, else set_id(...)
    css_set_inline       one inline declaration: `style={...}`, else set_css_style(...)
    css_reorder_child    a layout box's children order (its positional arguments)

Mobject refs are the editor's: a top-level index or `[top, sub, sub...]`, with an optional
`css_path` (child indices from the CSS root down) picking a node inside that tree.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

# ---------------------------------------------------------------------------
# Live side
# ---------------------------------------------------------------------------

_SCRUBS: dict[int, Any] = {}


def _resolve(scene: Any, ref: Any) -> Any:
    from datacut.utils.visual_editor import _resolve_live_mob
    if isinstance(ref, dict):
        mob = _resolve_live_mob(scene, ref.get("mob_ref"))
        path = ref.get("css_path")
        if mob is not None and path is not None:
            from datacut.css.engine import find_css_root, _css_children
            root = find_css_root(mob) or mob
            node = root
            for i in path:
                kids = _css_children(node)
                if not 0 <= int(i) < len(kids):
                    return None
                node = kids[int(i)]
            return node
        return mob
    return _resolve_live_mob(scene, ref)


def _nearest_css_node(mob: Any) -> Any:
    """The mobject itself if the CSS engine styles it, else the one it belongs to."""
    if mob is None:
        return None
    if getattr(mob, "_css_ctx", None) is not None or getattr(mob, "_css_binding", None) is not None:
        return mob
    return mob


def css_path_of(node: Any) -> list[int]:
    """Child indices from the CSS root down to `node`."""
    from datacut.css.engine import _css_children
    path: list[int] = []
    cur = node
    while getattr(cur, "_css_parent", None) is not None:
        parent = cur._css_parent
        kids = _css_children(parent)
        idx = next((i for i, k in enumerate(kids) if k is cur), None)
        if idx is None:
            break
        path.append(idx)
        cur = parent
    return list(reversed(path))


def _label(node: Any) -> str:
    from datacut.css.engine import get_css_classes, get_css_id, get_css_tag
    s = get_css_tag(node)
    cid = get_css_id(node)
    if cid:
        s += f"#{cid}"
    for c in get_css_classes(node):
        s += f".{c}"
    return s


def _selector_for(node: Any) -> str:
    """The rule a change to this node is most naturally written into."""
    from datacut.css.engine import get_css_classes, get_css_id, get_css_tag
    cid = get_css_id(node)
    if cid:
        return f"#{cid}"
    classes = get_css_classes(node)
    if classes:
        return "." + ".".join(classes)
    return get_css_tag(node)


def _rect(node: Any) -> dict[str, Any]:
    try:
        if hasattr(node, "get_layout_rect"):
            c, w, h = node.get_layout_rect()
        else:
            c, w, h = node.get_center(), node.get_width(), node.get_height()
        return {"center": [float(c[0]), float(c[1])], "width": float(w), "height": float(h)}
    except Exception:
        return {"center": [0.0, 0.0], "width": 0.0, "height": 0.0}


def _tree(root: Any) -> list[dict[str, Any]]:
    from datacut.css.engine import _css_children
    out: list[dict[str, Any]] = []

    def walk(node: Any, path: list[int], depth: int) -> None:
        if len(out) > 400:
            return
        out.append({"path": path, "label": _label(node), "depth": depth,
                    "is_box": bool(getattr(node, "_is_layout_box", False))})
        for i, kid in enumerate(_css_children(node)):
            walk(kid, path + [i], depth + 1)

    walk(root, [], 0)
    return out


def _layout_info(node: Any) -> dict[str, Any] | None:
    if not getattr(node, "_is_layout_box", False):
        return None
    from datacut.layout.containers import _parse_four_sides
    from datacut.reactive.signals import Computed, State

    def peek(name: str) -> Any:
        try:
            v = node.props.signal(name).peek()
        except Exception:
            v = None
        if isinstance(v, (State, Computed)):
            v = v.peek()
        return v

    props = {}
    for k in ("display", "flex_direction", "justify_content", "align_items", "flex_wrap", "gap",
              "padding", "columns", "width", "height", "border_radius", "background", "overflow"):
        v = peek(k)
        props[k] = v if isinstance(v, (str, int, float, bool)) or v is None else str(v)
    vp = getattr(node, "_viewport", (1920, 1080))
    try:
        pad = list(_parse_four_sides(peek("padding"), vp))
    except Exception:
        pad = [0.0] * 4
    margin = list(getattr(node, "_css_margin", None) or (0.0, 0.0, 0.0, 0.0))
    from datacut.css.engine import _css_children
    kids = [{"index": i, "label": _label(k), "rect": _rect(k)} for i, k in enumerate(_css_children(node))]
    return {"props": props, "padding": pad, "margin": margin, "children": kids,
            "css_set": sorted(getattr(node, "_css_set_props", ()) or ())}


def inspect_css(scene: Any, ref: Any) -> dict[str, Any]:
    from datacut.css import engine as css
    from datacut.css.presets import list_presets
    mob = _nearest_css_node(_resolve(scene, ref))
    if mob is None:
        return {"ok": False, "error": "Nothing selected."}
    root = css.find_css_root(mob)
    computed = dict(getattr(mob, "_computed_css", None) or {})
    import os as _os
    has_brand_css = _os.path.isfile("brand.css")
    info: dict[str, Any] = {
        "ok": True,
        "bound": root is not None,
        "bound_root": (
            "the scene (self.set_stylesheet)" if getattr(root, "_css_scene_sheet", False) else _label(root)
        ) if root is not None else None,
        "scene_sheet": bool(root is not None and getattr(root, "_css_scene_sheet", False)),
        "brand_css": has_brand_css,
        "label": _label(mob),
        "tag": css.get_css_tag(mob),
        "classes": css.get_css_classes(mob),
        "id": css.get_css_id(mob),
        "states": sorted(css.get_css_pseudos(mob)),
        "inline": [{"prop": d.prop, "value": d.value} for d in (getattr(mob, "_css_inline", None) or [])],
        "computed": {k: v for k, v in sorted(computed.items()) if not k.startswith("--")},
        "vars": {k: v for k, v in sorted(computed.items()) if k.startswith("--")},
        "rules": css.explain_style(mob) if root is not None else [],
        "selector": _selector_for(mob),
        "rect": _rect(mob),
        "layout": _layout_info(mob),
        "presets": list_presets(),
        "px_per_unit": 100.0,
        "glyphs": _glyph_counts(mob),
    }
    if root is not None:
        sheet = root._css_binding.sheet
        info["css_path"] = css_path_of(mob)
        info["tree"] = _tree(root)
        info["stylesheet"] = sheet.css_text
        info["keyframes"] = sorted(sheet.keyframes)
        info["keyframes_css"] = {n: _keyframes_text(sheet.keyframes[n]) for n in sheet.keyframes}
    return info


def _glyph_counts(mob: Any) -> dict[str, int]:
    """How many chars, words and lines a text animator would split `mob` into."""
    from datacut.css.motion import text_glyphs, text_units
    try:
        if not text_glyphs(mob) or getattr(mob, "_is_layout_box", False):
            return {}
        return {by: len(text_units(mob, by)) for by in ("char", "word", "line")}
    except Exception:
        return {}


def _keyframes_text(kf: Any) -> list[dict[str, Any]]:
    """A `Keyframes` as [{offset, declarations: {prop: value}}] for the timeline."""
    out = []
    for off, decls in kf.frames():
        out.append({"offset": float(off), "declarations": {d.prop: d.value for d in decls}})
    return out


def inspect_css_json(scene: Any, ref_json: str) -> str:
    try:
        return json.dumps(inspect_css(scene, json.loads(ref_json)), default=str)
    except Exception as exc:  # the panel shows it, the editor goes on
        return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def preview_css(scene: Any, payload: dict[str, Any]) -> dict[str, Any]:
    from datacut.css import engine as css
    from datacut.utils.visual_editor import _redraw
    mob = _nearest_css_node(_resolve(scene, payload.get("ref")))
    if mob is None:
        return {"ok": False, "error": "Nothing selected."}
    action = payload.get("action")
    if action == "state":
        css.set_state(mob, str(payload["state"]), bool(payload.get("on", True)))
    elif action == "classes":
        css.set_classes(mob, *[str(c) for c in payload.get("classes") or []])
    elif action == "id":
        css.set_id(mob, payload.get("id") or None)
    elif action == "inline":
        prop, value = str(payload["prop"]), payload.get("value")
        current = [d for d in (getattr(mob, "_css_inline", None) or []) if d.prop != prop]
        mob._css_inline = current
        if value not in (None, ""):
            css.update_css_style(mob, {prop: value})
        else:
            css._notify_css_change(mob)
    elif action == "sheet":
        root = css.find_css_root(mob) or mob
        text = str(payload.get("css") or "")
        try:
            sheet = css.StyleSheet(text)
        except Exception as exc:
            return {"ok": False, "error": f"CSS: {exc}"}
        binding = getattr(root, "_css_binding", None)
        if getattr(root, "_css_scene_sheet", False) and hasattr(scene, "set_stylesheet"):
            scene.set_stylesheet(sheet)
        elif binding is None:
            css.apply_css(root, sheet)
        else:
            binding.sheet = sheet
            css.restyle(root)
    elif action in ("rule", "keyframes"):
        root = css.find_css_root(mob) or mob
        binding = getattr(root, "_css_binding", None)
        text = binding.sheet.css_text if binding is not None else ""
        if action == "rule":
            text = css_set_declaration(text, str(payload["selector"]), str(payload["prop"]), payload.get("value"))
        else:
            text = css_set_keyframes(text, str(payload["name"]), payload.get("frames"))
        sheet = css.StyleSheet(text)
        if getattr(root, "_css_scene_sheet", False) and hasattr(scene, "set_stylesheet"):
            scene.set_stylesheet(sheet)
        elif binding is None:
            css.apply_css(root, sheet)
        else:
            binding.sheet = sheet
            css.restyle(root)
    elif action == "scrub":
        _scrub(mob, payload)
    elif action == "scrub_stop":
        _scrub_stop(mob)
    else:
        return {"ok": False, "error": f"Unknown CSS preview {action!r}"}
    _redraw(scene)
    return inspect_css(scene, payload.get("ref"))


def _scrub(mob: Any, payload: dict[str, Any]) -> None:
    """
    Show an animation at progress `p` on `mob`: `keyframes` (a name or [{offset,
    declarations}]), with `opts` {by, lag_ratio, order, duration} for a text animator.
    """
    from datacut.css.motion import CSSAnimation, text_animate
    from datacut.css.presets import PRESETS
    key = id(mob)
    spec = payload.get("keyframes")
    opts = dict(payload.get("opts") or {})
    easing = payload.get("easing")
    sig = json.dumps([spec, opts, easing], sort_keys=True, default=str)
    anim = _SCRUBS.get(key)
    if anim is None or getattr(anim, "_scrub_sig", None) != sig:
        _scrub_stop(mob)
        kf = spec
        if isinstance(spec, list):
            kf = {f"{float(f['offset']) * 100:g}%": dict(f.get("declarations") or {}) for f in spec}
        entry = PRESETS.get(spec) if isinstance(spec, str) else None
        dur = float(opts.get("duration") or (entry[1] if entry else 1.0))
        ease = easing or (entry[2] if entry else "linear")
        if opts.get("by"):
            anim = text_animate(mob, kf, by=str(opts["by"]), lag_ratio=float(opts.get("lag_ratio") or 0.0),
                                order=str(opts.get("order") or "forward"), duration=dur, easing=ease, fill_mode="both")
        else:
            anim = CSSAnimation(mob, kf, duration=dur, easing=ease, fill_mode="both")
        anim.setup()
        anim._scrub_sig = sig
        _SCRUBS[key] = anim
    p = min(max(float(payload.get("p", 0.0)), 0.0), 1.0)
    anim.render_at(p * anim.run_time)


def _scrub_stop(mob: Any) -> None:
    anim = _SCRUBS.pop(id(mob), None)
    if anim is None:
        return
    from datacut.css.motion import _remove_layer
    parts = getattr(anim, "children", None) or [anim]
    for a in parts:
        _remove_layer(a.node, a.layer)
    anim._restyle()


def preview_css_json(scene: Any, payload_json: str) -> str:
    try:
        return json.dumps(preview_css(scene, json.loads(payload_json)), default=str)
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


# ---------------------------------------------------------------------------
# CSS text editing
# ---------------------------------------------------------------------------

def _norm_selector(s: str) -> str:
    return re.sub(r"\s*([>+~,])\s*", r"\1", re.sub(r"\s+", " ", s.strip()))


def _blocks(css: str) -> list[tuple[int, int, int, str]]:
    """Top-level blocks as (start, brace, end, prelude): text[start:brace] is the prelude."""
    out = []
    i, n, depth, start = 0, len(css), 0, 0
    brace = -1
    while i < n:
        ch = css[i]
        if ch == "/" and css.startswith("/*", i):
            j = css.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if ch in "\"'":
            j = i + 1
            while j < n and css[j] != ch:
                j += 2 if css[j] == "\\" else 1
            i = j + 1
            continue
        if ch == "{":
            if depth == 0:
                brace = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and brace >= 0:
                out.append((start, brace, i + 1, css[start:brace]))
                start = i + 1
                brace = -1
        elif ch == ";" and depth == 0:
            start = i + 1
        i += 1
    return out


def _split_decls(body: str) -> list[tuple[int, int]]:
    """Spans of the declarations of a rule body (paren- and string-aware)."""
    spans, depth, start, i = [], 0, 0, 0
    while i < len(body):
        ch = body[i]
        if ch in "\"'":
            j = i + 1
            while j < len(body) and body[j] != ch:
                j += 2 if body[j] == "\\" else 1
            i = j + 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == ";" and depth == 0:
            spans.append((start, i))
            start = i + 1
        i += 1
    if body[start:].strip():
        spans.append((start, len(body)))
    return spans


def css_set_declaration(css: str, selector: str, prop: str, value: str | None) -> str:
    """`css` with `prop: value` set in the rule for `selector` (removed when value is None/"")."""
    want = _norm_selector(selector)
    prop = prop.strip()
    for start, brace, end, prelude in _blocks(css):
        if _norm_selector(re.sub(r"/\*.*?\*/", "", prelude, flags=re.S)) != want:
            continue
        body = css[brace + 1:end - 1]
        for a, b in _split_decls(body):
            decl = body[a:b]
            m = re.match(r"(\s*)([-\w]+)(\s*:\s*)(.*?)(\s*)$", decl, re.S)
            if m and m.group(2).lower() == prop.lower():
                if value in (None, ""):
                    # Drop it with its semicolon
                    tail = b + 1 if b < len(body) and body[b] == ";" else b
                    new_body = body[:a] + body[tail:]
                else:
                    new_body = body[:a] + f"{m.group(1)}{m.group(2)}{m.group(3)}{value}{m.group(5)}" + body[b:]
                return css[:brace + 1] + new_body + css[end - 1:]
        if value in (None, ""):
            return css
        multi = "\n" in body
        stripped = body.rstrip()
        sep = "" if not stripped.strip() or stripped.endswith(";") else ";"
        if multi:
            indent = re.search(r"\n([ \t]+)\S", body)
            ind = indent.group(1) if indent else "  "
            new_body = f"{stripped}{sep}\n{ind}{prop}: {value};\n"
        else:
            new_body = f"{stripped}{sep} {prop}: {value}; "
            if not stripped.strip():
                new_body = f" {prop}: {value}; "
        return css[:brace + 1] + new_body + css[end - 1:]
    if value in (None, ""):
        return css
    lead = "" if not css.strip() else ("\n" if css.endswith("\n") else "\n\n")
    return f"{css.rstrip()}{lead}{selector.strip()} {{ {prop}: {value}; }}\n" if css.strip() else f"{selector.strip()} {{ {prop}: {value}; }}\n"


def css_set_keyframes(css: str, name: str, frames: list[dict[str, Any]] | str | None) -> str:
    """`css` with `@keyframes name` replaced (or added; removed when frames is None)."""
    if isinstance(frames, list):
        parts = []
        for f in sorted(frames, key=lambda f: float(f["offset"])):
            decls = "; ".join(f"{k}: {v}" for k, v in (f.get("declarations") or {}).items())
            parts.append(f"  {float(f['offset']) * 100:g}% {{ {decls} }}")
        block = f"@keyframes {name} {{\n" + "\n".join(parts) + "\n}"
    elif isinstance(frames, str):
        block = f"@keyframes {name} {{ {frames.strip()} }}"
    else:
        block = ""
    for start, brace, end, prelude in _blocks(css):
        m = re.match(r"\s*@(?:-\w+-)?keyframes\s+([-\w]+)\s*$", prelude)
        if m and m.group(1) == name:
            lead = css[start:brace][: len(css[start:brace]) - len(css[start:brace].lstrip())]
            return css[:start] + (lead + block if block else "") + css[end:]
    if not block:
        return css
    return (css.rstrip() + "\n\n" if css.strip() else "") + block + "\n"


# ---------------------------------------------------------------------------
# Code side
# ---------------------------------------------------------------------------

def _call_name(call: ast.Call) -> str:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return ""


def _str_literal(text: str, indent: str = "") -> str:
    body = text.strip("\n")
    safe = body.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    return '"""\n' + safe + '\n"""'


def _module_str_assign(tree: ast.Module, name: str, before_line: int | None = None) -> ast.Constant | None:
    """The str constant last assigned to `name` (module level, or in any function before `before_line`)."""
    found = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                if before_line is None or node.lineno <= before_line:
                    if found is None or node.lineno > found.lineno:
                        found = node.value
    return found


def _editable_parts(expr: ast.AST, tree: ast.Module, line: int) -> list[ast.Constant]:
    """The str constants an apply_css stylesheet expression is made of, in order."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr]
    if isinstance(expr, ast.Name):
        c = _module_str_assign(tree, expr.id, line)
        return [c] if c is not None else []
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _editable_parts(expr.left, tree, line) + _editable_parts(expr.right, tree, line)
    return []


def find_stylesheet_site(tree: ast.Module) -> dict[str, Any] | None:
    """Where the scene's stylesheet is written: the str constant(s) given to apply_css (or stylesheet=)."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        expr = None
        name = _call_name(node)
        if name == "apply_css":
            expr = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "css"), None)
        elif name.endswith("set_stylesheet"):
            # self.set_stylesheet(CSS): the whole scene's sheet
            expr = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "css"), None)
        else:
            expr = next((k.value for k in node.keywords if k.arg == "stylesheet"), None)
        if expr is None:
            continue
        parts = _editable_parts(expr, tree, node.lineno)
        if parts:
            # The project's own sheet: the last literal part (UI_CSS + CSS edits CSS)
            return {"call": node, "constant": parts[-1], "text": "\n".join(p.value for p in parts)}
        return {"call": node, "constant": None, "text": ""}
    return None


def stylesheet_from_source(source: str) -> str:
    try:
        site = find_stylesheet_site(ast.parse(source))
    except SyntaxError:
        return ""
    return site["text"] if site else ""


def _replace_constant(lines: list[str], const: ast.Constant, text: str) -> list[str]:
    from datacut.utils.visual_editor import _replace_node_text
    return _replace_node_text(lines, const.lineno, const.end_lineno or const.lineno, const, _str_literal(text))


def _construct_body_indent(lines: list[str], construct_fn: Any) -> str:
    first = construct_fn.body[0]
    line = lines[first.lineno - 1]
    return line[: len(line) - len(line.lstrip())]


def _assign_of(construct_fn: Any, var: str) -> ast.Assign | None:
    for st in construct_fn.body:
        if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var for t in st.targets):
            return st
    return None


def _setup_end(construct_fn: Any, var: str) -> int | None:
    """Last line of `var`'s definition and the setup calls right after it (var.m(...), f(var, ...))."""
    body = construct_fn.body
    for i, st in enumerate(body):
        if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var for t in st.targets):
            end = st.end_lineno or st.lineno
            for nxt in body[i + 1:]:
                if not (isinstance(nxt, ast.Expr) and isinstance(nxt.value, ast.Call)):
                    break
                c = nxt.value
                on_var = isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name) and c.func.value.id == var
                about_var = bool(c.args) and isinstance(c.args[0], ast.Name) and c.args[0].id == var and _call_name(c) in _HELPERS
                if not (on_var or about_var):
                    break
                end = nxt.end_lineno or nxt.lineno
            return end
    return None


_HELPERS = {"set_classes", "add_class", "set_id", "set_css_style", "update_css_style", "set_attr", "apply_css"}


def _helper_stmt(construct_fn: Any, var: str, names: set[str]) -> ast.Expr | None:
    for st in construct_fn.body:
        if (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and _call_name(st.value) in names
                and st.value.args and isinstance(st.value.args[0], ast.Name) and st.value.args[0].id == var):
            return st
    return None


def _accepts_kw(call: ast.Call, kw: str) -> bool:
    try:
        import inspect
        from datacut.utils import editor_signatures as es
        cls = es.find_class(_call_name(call))
        if cls is None:
            return False
        params = inspect.signature(cls.__init__).parameters
        if kw in params:
            return True
        # Components pass css_class/css_id/style on to LayoutBox through **kwargs
        from datacut.layout.containers import LayoutBox
        return isinstance(cls, type) and issubclass(cls, LayoutBox)
    except Exception:
        return False


def _rewrite_call_kw(lines: list[str], stmt: ast.stmt, call: ast.Call, kw: str, value_src: str | None) -> list[str]:
    from datacut.utils.visual_editor import _replace_node_text
    existing = next((k for k in call.keywords if k.arg == kw), None)
    if existing is not None and value_src is not None:
        return _replace_node_text(lines, stmt.lineno, stmt.end_lineno or stmt.lineno, existing.value, value_src)
    pos = [ast.get_source_segment("\n".join(lines), a) or ast.unparse(a) for a in call.args]
    kws = []
    for k in call.keywords:
        if k.arg == kw:
            continue
        seg = ast.get_source_segment("\n".join(lines), k.value) or ast.unparse(k.value)
        kws.append(f"{k.arg}={seg}" if k.arg else f"**{seg}")
    if value_src is not None:
        kws.append(f"{kw}={value_src}")
    func = ast.get_source_segment("\n".join(lines), call.func) or ast.unparse(call.func)
    return _replace_node_text(lines, stmt.lineno, stmt.end_lineno or stmt.lineno, call, f"{func}({', '.join(pos + kws)})")


def _set_line(lines: list[str], construct_fn: Any, var: str, names: set[str], new_line: str | None) -> list[str]:
    """Replace the helper statement about `var` (or insert one after its setup); None deletes it."""
    st = _helper_stmt(construct_fn, var, names)
    if st is not None:
        indent = lines[st.lineno - 1][: len(lines[st.lineno - 1]) - len(lines[st.lineno - 1].lstrip())]
        repl = [indent + new_line] if new_line else []
        return lines[: st.lineno - 1] + repl + lines[st.end_lineno or st.lineno:]
    if not new_line:
        return lines
    end = _setup_end(construct_fn, var)
    if end is None:
        raise ValueError(f"{var} is not defined in construct()")
    indent = _construct_body_indent(lines, construct_fn)
    return lines[:end] + [indent + new_line] + lines[end:]


def _root_call(stmt: ast.Assign) -> ast.Call | None:
    from datacut.utils.visual_editor import _root_constructor_call
    if not isinstance(stmt.value, ast.Call):
        return None
    return _root_constructor_call(stmt.value) or stmt.value


def apply_css_operation(tree: ast.Module, lines: list[str], construct_fn: Any, op: dict[str, Any]) -> list[str]:
    """New source lines for a `css_*` visual operation (raises ValueError with a message)."""
    kind = op["op"]
    if kind in ("css_set_stylesheet", "css_set_rule", "css_set_keyframes"):
        site = find_stylesheet_site(tree)
        current = site["text"] if site else ""
        own = site["constant"].value if site and site["constant"] is not None else ""
        if kind == "css_set_stylesheet":
            new_css = str(op.get("css") or "")
        elif kind == "css_set_rule":
            new_css = css_set_declaration(own, str(op["selector"]), str(op["prop"]), op.get("value"))
        else:
            new_css = css_set_keyframes(own, str(op["name"]), op.get("frames"))
        if site and site["constant"] is not None:
            return _replace_constant(lines, site["constant"], new_css)
        if site and site["constant"] is None:
            raise ValueError("The stylesheet here is computed; edit it in the code.")
        root = str(op.get("root") or "").strip()
        if not root:
            raise ValueError("Pick the mobject the stylesheet styles (the root of the layout).")
        indent = _construct_body_indent(lines, construct_fn)
        if root == "__scene__":
            # First thing in construct(), so it styles everything the scene shows from then on
            body = construct_fn.body
            first = body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str) and len(body) > 1):
                start = first.end_lineno or first.lineno  # after the docstring
            else:
                start = first.lineno - 1
            lines = lines[:start] + [f"{indent}self.set_stylesheet(CSS)"] + lines[start:]
        else:
            end = _setup_end(construct_fn, root)
            if end is None:
                raise ValueError(f"{root} is not defined in construct()")
            lines = lines[:end] + [f"{indent}apply_css({root}, CSS)"] + lines[end:]
        # The stylesheet as a module constant, after the imports
        last_import = 0
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                last_import = node.end_lineno or node.lineno
        literal = _str_literal(new_css).split("\n")
        block = ["", f"CSS = {literal[0]}", *literal[1:], ""]
        return lines[:last_import] + block + lines[last_import:]

    var = str(op.get("target") or "").strip()
    stmt = _assign_of(construct_fn, var) if var else None
    if stmt is None:
        raise ValueError("Select an object with a name of its own (e.g. card = Card(...)), or edit its rule in the stylesheet.")
    call = _root_call(stmt)

    if kind == "css_set_classes":
        classes = [c for c in " ".join(op.get("classes") or []).split() if c]
        if call is not None and (any(k.arg == "css_class" for k in call.keywords) or _accepts_kw(call, "css_class")):
            return _rewrite_call_kw(lines, stmt, call, "css_class", repr(" ".join(classes)) if classes else None)
        line = f"set_classes({var}, {repr(' '.join(classes))})" if classes else f"set_classes({var})"
        if not classes and _helper_stmt(construct_fn, var, {"set_classes", "add_class"}) is None:
            return lines
        return _set_line(lines, construct_fn, var, {"set_classes", "add_class"}, line)

    if kind == "css_set_id":
        cid = str(op.get("id") or "").strip()
        if call is not None and (any(k.arg == "css_id" for k in call.keywords) or _accepts_kw(call, "css_id")):
            return _rewrite_call_kw(lines, stmt, call, "css_id", repr(cid) if cid else None)
        return _set_line(lines, construct_fn, var, {"set_id"}, f"set_id({var}, {cid!r})" if cid else None)

    if kind == "css_set_inline":
        prop, value = str(op["prop"]), op.get("value")
        kw_node = next((k for k in call.keywords if k.arg == "style"), None) if call is not None else None
        helper = _helper_stmt(construct_fn, var, {"set_css_style", "update_css_style"})
        src_node = kw_node.value if kw_node is not None else (helper.value.args[1] if helper is not None and len(helper.value.args) > 1 else None)
        current: dict[str, Any] = {}
        if src_node is not None:
            try:
                lit = ast.literal_eval(src_node)
            except Exception:
                raise ValueError("The inline style here is computed; edit it in the code.")
            if isinstance(lit, str):
                from datacut.css.parser import parse_declarations
                current = {d.prop: d.value for d in parse_declarations(lit)}
            elif isinstance(lit, dict):
                current = dict(lit)
        current = {k: v for k, v in current.items() if k.replace("_", "-") != prop}
        if value not in (None, ""):
            current[prop] = value
        dict_src = "{" + ", ".join(f"{k!r}: {v!r}" for k, v in current.items()) + "}" if current else None
        if call is not None and (kw_node is not None or _accepts_kw(call, "style")):
            return _rewrite_call_kw(lines, stmt, call, "style", dict_src)
        return _set_line(lines, construct_fn, var, {"set_css_style", "update_css_style"},
                         f"set_css_style({var}, {dict_src})" if dict_src else None)

    if kind == "css_reorder_child":
        if call is None:
            raise ValueError(f"{var} is not built by a call.")
        if any(isinstance(a, ast.Starred) for a in call.args):
            raise ValueError(f"{var}'s children are unpacked (*...); reorder them in the code.")
        src = "\n".join(lines)
        segs = [ast.get_source_segment(src, a) or ast.unparse(a) for a in call.args]
        i, j = int(op["from_index"]), int(op["to_index"])
        if not (0 <= i < len(segs) and 0 <= j < len(segs)):
            raise ValueError("No such child.")
        segs.insert(j, segs.pop(i))
        from datacut.utils.visual_editor import _replace_node_text
        kws = [(f"{k.arg}=" if k.arg else "**") + (ast.get_source_segment(src, k.value) or ast.unparse(k.value)) for k in call.keywords]
        func = ast.get_source_segment(src, call.func) or ast.unparse(call.func)
        return _replace_node_text(lines, stmt.lineno, stmt.end_lineno or stmt.lineno, call, f"{func}({', '.join(segs + kws)})")

    raise ValueError(f"Unknown CSS operation {kind!r}")
