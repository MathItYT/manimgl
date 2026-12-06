"""
Exports the Visual Editor's thumbnails to examples/docs/mobject_thumbnails.json from the
`editor_thumbnail` literals in manimlib's source, read as text: without importing manimlib, so
it runs anywhere plain Python does (the Pages deployment runs it before every upload).

generate_thumbnails.py draws thumbnails and writes them into the classes; this only gathers
what the classes hold. Each goes in the section of what it is: an Animation's subclass among
the animations, a PostProcessEffect's (or a VFX function's) among the VFX, the rest among the
mobjects.

    python examples/scripts/export_thumbnails.py
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "manimlib"
OUT_PATH = ROOT / "examples" / "docs" / "mobject_thumbnails.json"


def _literal(node: ast.AST) -> str | None:
    try:
        value = ast.literal_eval(node)
    except Exception:
        return None
    return value if isinstance(value, str) and value else None


def _base_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):  # Generic[T] and the like
        return _base_name(node.value)
    return None


def _export_order() -> list[str]:
    """The modules `from manimlib import *` takes names from, in the order it imports them."""
    tree = ast.parse((SRC / "__init__.py").read_text(encoding="utf-8"))
    return [st.module for st in tree.body if isinstance(st, ast.ImportFrom) and st.module
            and st.module.startswith("manimlib.")]


def _rank(module: str, order: list[str]) -> int:
    # The later a module is imported, the more its names win over another's of the same name
    best = -1
    for i, m in enumerate(order):
        if module == m or module.startswith(m + "."):
            best = i
    return best


def _assigns_own(st: ast.stmt) -> ast.expr | None:
    if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "editor_thumbnail" for t in st.targets):
        return st.value
    if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == "editor_thumbnail":
        return st.value
    return None


def collect() -> dict[str, dict[str, str]]:
    order = _export_order()
    bases: dict[str, set[str]] = {}
    class_thumbs: dict[str, tuple[int, str]] = {}
    func_thumbs: dict[str, str] = {}
    for path in sorted(SRC.rglob("*.py")):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        rank = _rank(module, order)
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases.setdefault(node.name, set()).update(
                    b for b in map(_base_name, node.bases) if b)
                for st in node.body:
                    value = _assigns_own(st)
                    svg = _literal(value) if value is not None else None
                    if svg and rank >= class_thumbs.get(node.name, (-2, ""))[0]:
                        class_thumbs[node.name] = (rank, svg)
        for st in tree.body:
            # A VFX made by a function: `Name.editor_thumbnail = (...)` after it
            if isinstance(st, ast.Assign):
                for t in st.targets:
                    if (isinstance(t, ast.Attribute) and t.attr == "editor_thumbnail"
                            and isinstance(t.value, ast.Name)):
                        svg = _literal(st.value)
                        if svg:
                            func_thumbs[t.value.id] = svg

    def descends(name: str, root: str, seen: set[str] | None = None) -> bool:
        seen = seen or set()
        if name == root:
            return True
        if name in seen:
            return False
        seen.add(name)
        return any(descends(b, root, seen) for b in bases.get(name, ()))

    out: dict[str, dict[str, str]] = {"mobjects": {}, "animations": {}, "vfx": {}}
    for name, (_, svg) in class_thumbs.items():
        if descends(name, "Animation"):
            out["animations"][name] = svg
        elif descends(name, "PostProcessEffect"):
            out["vfx"][name] = svg
        else:
            out["mobjects"][name] = svg
    for name, svg in func_thumbs.items():
        out["vfx"][name] = svg
    return {section: dict(sorted(found.items())) for section, found in out.items()}


def main() -> None:
    thumbs = collect()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(thumbs, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("Exported " + ", ".join(f"{len(v)} {k}" for k, v in thumbs.items()) + f" to {OUT_PATH}")


if __name__ == "__main__":
    main()
