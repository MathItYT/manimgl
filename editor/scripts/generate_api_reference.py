"""Generate complete native-only API Reference JSON for the ManimGL web editor.

Uses pure Python stdlib AST parsing (no runtime/GPU dependencies required),
so it runs identically locally and in GitHub Actions CI.
"""
from __future__ import annotations

import ast
import json
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIMLIB_DIR = ROOT / "datacut"
OUT_PATH = ROOT / "editor" / "docs" / "api_reference.json"

BROWSER_ONLY_NAMES = {
    "run_scene_from_class",
    "browser_interaction_loop",
    "next_animation_frame",
    "transform_browser_source",
    "compile_browser_source",
    "complete_python_source",
    "hover_python_source",
    "signature_help_python_source",
    "register_browser_font_path",
    "describe_browser_font_path",
}

CATEGORY_LABELS = {
    "datacut.scene": "Scenes & Timeline",
    "datacut.camera": "Camera & Cinematography",
    "datacut.animation": "Animations",
    "datacut.mobject.svg": "Text, LaTeX, Typst & SVG",
    "datacut.mobject.types": "Core Mobject Types",
    "datacut.mobject": "Mobjects & 3D",
    "datacut.renderer": "Renderer & GPU",
    "datacut.event_handler": "Events & Picking",
    "datacut.utils": "Utilities & VFX",
    "datacut.constants": "Constants & Colors",
    "datacut.typing": "Editor Typing & Hints",
    "datacut.css": "CSS, UI Animations & Motion",
    "datacut.layout.components": "UI Components",
    "datacut.layout": "Layouts & Components",
    "datacut.reactive": "Reactive State",
    "datacut": "Core & Config",
}

# Modules not re-exported by `from datacut import *` but meant to be imported by name,
# listed with their whole __all__: the types and hints classes give the Visual Editor
EXTRA_MODULES = ("datacut.typing",)


def module_all(mod_name: str) -> set[str]:
    py_file = ROOT / pathlib.Path(*mod_name.split(".")).with_suffix(".py")
    for stmt in ast.parse(py_file.read_text(encoding="utf-8")).body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets):
            return {ast.literal_eval(elt) for elt in stmt.value.elts}
    return set()


def is_browser_only(name: str, is_async: bool = False, mod_name: str = "") -> bool:
    low = name.lower()
    if is_async:
        return True
    if name in BROWSER_ONLY_NAMES:
        return True
    if "async" in low or "browser" in low:
        return True
    if "browser_" in mod_name:
        return True
    return False


def categorize_module(mod_name: str) -> str:
    for prefix, label in CATEGORY_LABELS.items():
        if mod_name == prefix or mod_name.startswith(prefix + "."):
            return label
    return "Core & Config"


def comment_above(lines: list[str], lineno: int) -> str:
    """The `#` comment lines right above line `lineno` (1-based), what documents a constant"""
    out: list[str] = []
    i = lineno - 2
    while i >= 0 and lines[i].lstrip().startswith("#"):
        out.insert(0, lines[i].lstrip()[1:].strip())
        i -= 1
    return clean_doc(" ".join(out))


def clean_doc(doc: str | None) -> str:
    if not doc:
        return ""
    text = doc.strip()
    if len(text) > 1200:
        text = text[:1197].rstrip() + "..."
    return text


def format_args(args: ast.arguments, strip_self: bool = False) -> str:
    all_pos = list(args.posonlyargs) + list(args.args)
    num_defaults = len(args.defaults)
    default_offset = len(all_pos) - num_defaults
    parts: list[str] = []

    for idx, arg in enumerate(all_pos):
        if idx == 0 and strip_self and arg.arg in ("self", "cls"):
            continue
        s = arg.arg
        if arg.annotation is not None:
            s += f": {ast.unparse(arg.annotation)}"
        if idx >= default_offset:
            d = ast.unparse(args.defaults[idx - default_offset])
            if len(d) > 36:
                d = d[:33] + "..."
            s += f" = {d}" if arg.annotation is not None else f"={d}"
        parts.append(s)

    if args.vararg is not None:
        s = f"*{args.vararg.arg}"
        if args.vararg.annotation is not None:
            s += f": {ast.unparse(args.vararg.annotation)}"
        parts.append(s)

    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        s = arg.arg
        if arg.annotation is not None:
            s += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            d = ast.unparse(default)
            if len(d) > 36:
                d = d[:33] + "..."
            s += f" = {d}" if arg.annotation is not None else f"={d}"
        parts.append(s)

    if args.kwarg is not None:
        s = f"**{args.kwarg.arg}"
        if args.kwarg.annotation is not None:
            s += f": {ast.unparse(args.kwarg.annotation)}"
        parts.append(s)

    return ", ".join(parts)


def format_func_sig(node: ast.FunctionDef, strip_self: bool = False, is_class: bool = False, class_name: str = "") -> str:
    params = format_args(node.args, strip_self=strip_self)
    if is_class:
        return f"{class_name}({params})"
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"def {node.name}({params}){ret}"


def extract_class_entry(node: ast.ClassDef, mod_name: str) -> dict[str, Any]:
    init_node = next(
        (m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"),
        None,
    )
    sig = (
        format_func_sig(init_node, strip_self=True, is_class=True, class_name=node.name)
        if init_node is not None
        else f"class {node.name}"
    )
    bases = [ast.unparse(b) for b in node.bases]
    doc = clean_doc(ast.get_docstring(node)) or (clean_doc(ast.get_docstring(init_node)) if init_node else "")

    members: list[dict[str, str]] = []
    seen_members: set[str] = set()
    for item in node.body:
        if isinstance(item, ast.AsyncFunctionDef):
            continue
        if isinstance(item, ast.FunctionDef):
            name = item.name
            if name.startswith("_") or name in seen_members:
                continue
            if is_browser_only(name, is_async=False, mod_name=mod_name):
                continue
            seen_members.add(name)
            dec_names = {
                d.id if isinstance(d, ast.Name) else (d.attr if isinstance(d, ast.Attribute) else "")
                for d in item.decorator_list
            }
            if "property" in dec_names:
                ret = ast.unparse(item.returns) if item.returns is not None else ""
                members.append({
                    "name": name,
                    "kind": "property",
                    "signature": f"{name}: {ret}" if ret else name,
                    "doc": clean_doc(ast.get_docstring(item)),
                })
            elif "classmethod" in dec_names:
                members.append({
                    "name": name,
                    "kind": "classmethod",
                    "signature": format_func_sig(item, strip_self=True),
                    "doc": clean_doc(ast.get_docstring(item)),
                })
            elif "staticmethod" in dec_names:
                members.append({
                    "name": name,
                    "kind": "staticmethod",
                    "signature": format_func_sig(item, strip_self=False),
                    "doc": clean_doc(ast.get_docstring(item)),
                })
            else:
                members.append({
                    "name": name,
                    "kind": "method",
                    "signature": format_func_sig(item, strip_self=True),
                    "doc": clean_doc(ast.get_docstring(item)),
                })
    members.sort(key=lambda m: m["name"].lower())
    return {
        "name": node.name,
        "kind": "class",
        "category": categorize_module(mod_name),
        "module": mod_name,
        "bases": bases,
        "signature": sig,
        "doc": doc,
        "members": members,
    }


def extract_module_exports(mod_name: str, allowed_names: set[str] | None = None) -> list[dict[str, Any]]:
    if "browser_" in mod_name:
        return []
    rel = pathlib.Path(*mod_name.split("."))
    py_file = ROOT / rel.with_suffix(".py")
    if not py_file.is_file():
        py_file = ROOT / rel / "__init__.py"
    if not py_file.is_file():
        return []

    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source)
    lines = source.splitlines()

    # Check if module defines static __all__
    explicit_all: set[str] | None = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name) and t.id == "__all__" and isinstance(stmt.value, (ast.List, ast.Tuple)):
                    explicit_all = {
                        elt.value for elt in stmt.value.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    }

    entries: list[dict[str, Any]] = []
    # A package that re-exports its submodules' names (datacut.css, datacut.layout):
    # document those names from where they are defined
    if py_file.name == "__init__.py":
        wanted = allowed_names if allowed_names is not None else explicit_all
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.module.startswith(mod_name + "."):
                names = {a.name for a in stmt.names if a.name != "*" and not a.name.startswith("_")}
                if wanted is not None:
                    names &= wanted
                if names:
                    entries.extend(extract_module_exports(stmt.module, allowed_names=names))
    elif explicit_all is not None and allowed_names is None:
        # A module that re-exports a helper defined elsewhere in datacut (charts' load_table
        # from datacut.utils.data_source): document it from where it is defined
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.module.startswith("datacut."):
                names = {a.name for a in stmt.names if a.asname is None} & explicit_all
                if names:
                    entries.extend(extract_module_exports(stmt.module, allowed_names=names))
    for stmt in tree.body:
        if isinstance(stmt, ast.AsyncFunctionDef):
            continue
        if isinstance(stmt, ast.ClassDef):
            name = stmt.name
            if name.startswith("_") or is_browser_only(name, mod_name=mod_name):
                continue
            if allowed_names is not None and name not in allowed_names:
                continue
            if allowed_names is None and explicit_all is not None and name not in explicit_all:
                continue
            entries.append(extract_class_entry(stmt, mod_name))
        elif isinstance(stmt, ast.FunctionDef):
            name = stmt.name
            if name.startswith("_") or is_browser_only(name, mod_name=mod_name):
                continue
            if allowed_names is not None and name not in allowed_names:
                continue
            if allowed_names is None and explicit_all is not None and name not in explicit_all:
                continue
            entries.append({
                "name": name,
                "kind": "function",
                "category": categorize_module(mod_name),
                "module": mod_name,
                "signature": format_func_sig(stmt, strip_self=False),
                "doc": clean_doc(ast.get_docstring(stmt)),
            })
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = [stmt.target] if isinstance(stmt, ast.AnnAssign) else stmt.targets
            val_node = stmt.value
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                name = target.id
                if name.startswith("_") or is_browser_only(name, mod_name=mod_name):
                    continue
                if allowed_names is not None and name not in allowed_names:
                    continue
                if allowed_names is None and explicit_all is not None and name not in explicit_all:
                    continue
                # Only treat top-level constants (UPPER_CASE or explicitly listed in __init__) as constants
                if allowed_names is None and not name.isupper():
                    continue
                val_str = ast.unparse(val_node) if val_node is not None else "..."
                if len(val_str) > 72:
                    val_str = val_str[:69] + "..."
                ann_str = f": {ast.unparse(stmt.annotation)}" if isinstance(stmt, ast.AnnAssign) and stmt.annotation else ""
                entries.append({
                    "name": name,
                    "kind": "constant",
                    "category": "Constants & Colors" if mod_name == "datacut.constants" or name.isupper() else categorize_module(mod_name),
                    "module": mod_name,
                    "signature": f"{name}{ann_str} = {val_str}",
                    "doc": comment_above(lines, stmt.lineno),
                })
    return entries


def main() -> None:
    init_tree = ast.parse((MANIMLIB_DIR / "__init__.py").read_text(encoding="utf-8"))
    by_name: dict[str, dict[str, Any]] = {}

    for stmt in init_tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.module.startswith("datacut"):
            if "browser_" in stmt.module:
                continue
            if any(a.name == "*" for a in stmt.names):
                for entry in extract_module_exports(stmt.module, allowed_names=None):
                    by_name[entry["name"]] = entry
            else:
                names = {a.name for a in stmt.names if not a.name.startswith("_")}
                for entry in extract_module_exports(stmt.module, allowed_names=names):
                    by_name[entry["name"]] = entry

    for mod_name in EXTRA_MODULES:
        for entry in extract_module_exports(mod_name, allowed_names=module_all(mod_name)):
            by_name.setdefault(entry["name"], entry)

    entries = sorted(by_name.values(), key=lambda e: e["name"].lower())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total": len(entries),
        "classes": sum(1 for e in entries if e["kind"] == "class"),
        "functions": sum(1 for e in entries if e["kind"] == "function"),
        "constants": sum(1 for e in entries if e["kind"] == "constant"),
        "methods": sum(len(e.get("members", [])) for e in entries),
        "entries": entries,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"Generated {OUT_PATH}: {payload['total']} symbols "
        f"({payload['classes']} classes, {payload['functions']} functions, "
        f"{payload['constants']} constants, {payload['methods']} methods/properties), "
        f"{OUT_PATH.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
