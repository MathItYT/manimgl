"""
Thumbnails of datacut's mobjects, animations and VFX for the Visual Editor live in their
classes, as `editor_thumbnail` (see datacut/utils/editor_thumbnails.py). This script:

- draws the thumbnail of every class in the editor's catalog that has none of its own, from
  the thing itself, and writes it into the class's source as that attribute;
- exports every class's thumbnail to editor/docs/mobject_thumbnails.json, which the
  editor's shelf shows before Python has loaded.

Run it after adding a class, or changing how one looks:

    python editor/scripts/generate_thumbnails.py                  # classes without one
    python editor/scripts/generate_thumbnails.py --redraw Circle  # draw these again
    python editor/scripts/generate_thumbnails.py --redraw-all     # every drawn one again

It builds mobjects, so it needs datacut to run, with LaTeX/Typst for the text classes.
The JSON is also regenerated on every Pages deployment, by export_thumbnails.py, which reads
the classes' editor_thumbnail from their source without importing datacut.
tests/test_editor_signatures.py fails while a catalog class has no thumbnail of its own, or
the JSON is not what the classes hold.
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "editor" / "docs" / "mobject_thumbnails.json"
# Drawn by hand, as what they stand for draws nothing (StrokeArrow's tip is drawn by its
# shader, not its points): never redrawn
HAND_DRAWN = {
    "Mobject", "VMobject", "StrokeArrow",
    # No sample of these reads at 24 pixels: a plane is a solid square, a field a smudge
    "TipableVMobject", "NumberPlane", "ComplexPlane", "VectorField", "TimeVaryingVectorField",
    "Piano3D", "Toast",
    # What these show is not in their points, or they have none (a tracker, a file, a shader,
    # the camera): a glyph of their own, not their category's
    "Slider", "SpringTracker", "VectorizedPoint", "Speedometer", "ImageMobject", "PMobject",
    "PGroup", "SVGMobject", "ShaderMobject", "Sprite", "Subtitles", "TracedPath", "TracingTail",
    "VMobjectFromSVGPath", "VideoMobject",
    "AddTextWordByWord", "CameraPath", "CameraShake", "ChangeDecimalToValue", "ChangingDecimal",
    "CountInFrom", "Fade", "MoveToTarget", "Restore", "RollDice", "StateAnimation",
    "TransformMatchingStrings", "TransformMatchingTex", "VFXAnimation", "ClockPassesTime",
    "AnimateModifier", "ClipAnimation", "SourceAnimation",
    "CustomVFX", "Mask", "RotationalBlur",
}


def attribute_lines(svg: str, indent: str, target: str) -> list[str]:
    """`target = (...)` with the markup split at its tags, one literal per line."""
    pieces = re.split(r"(?<=>)(?=<)", svg)
    return [f"{indent}{target} = (\n", *(f"{indent}    {piece!r}\n" for piece in pieces), f"{indent})\n"]


def write_attributes(drawn: dict[str, object], svgs: dict[str, str]) -> int:
    """Writes each class's thumbnail into its source: in place of the one it has, or at its end."""
    edits: dict[Path, list[tuple[int, int, list[str]]]] = {}
    for name, obj in drawn.items():
        path = Path(inspect.getsourcefile(obj)).resolve()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if inspect.isclass(obj):
            node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name)
            old = next((st for st in node.body if _assigns_thumbnail(st, None)), None)
            indent = " " * node.body[0].col_offset
            lines = attribute_lines(svgs[name], indent, "editor_thumbnail")
            if old is not None:
                edits.setdefault(path, []).append((old.lineno, old.end_lineno, lines))
            else:
                end = node.body[-1].end_lineno
                edits.setdefault(path, []).append((end + 1, end, ["\n", *lines]))
        else:
            # A VFX made by a function: the attribute set on it, after its definition
            func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            old = next((st for st in tree.body if _assigns_thumbnail(st, name)), None)
            lines = attribute_lines(svgs[name], "", f"{name}.editor_thumbnail")
            if old is not None:
                edits.setdefault(path, []).append((old.lineno, old.end_lineno, lines))
            else:
                end = func.end_lineno
                edits.setdefault(path, []).append((end + 1, end, ["\n", "\n", *lines]))
    for path, file_edits in edits.items():
        text = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for start, end, lines in sorted(file_edits, key=lambda e: e[0], reverse=True):
            text[start - 1:end] = lines
        path.write_text("".join(text), encoding="utf-8")
    return len(edits)


def _assigns_thumbnail(st: ast.stmt, owner: str | None) -> bool:
    targets = st.targets if isinstance(st, ast.Assign) else [st.target] if isinstance(st, ast.AnnAssign) else []
    for t in targets:
        if owner is None and isinstance(t, ast.Name) and t.id == "editor_thumbnail":
            return True
        if (owner is not None and isinstance(t, ast.Attribute) and t.attr == "editor_thumbnail"
                and isinstance(t.value, ast.Name) and t.value.id == owner):
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--redraw", nargs="+", default=[], metavar="NAME", help="draw these again")
    parser.add_argument("--redraw-all", action="store_true", help="draw every one again but the hand-drawn")
    args = parser.parse_args()
    # Flags for datacut, which reads none from argv when imported: render nothing, open no window
    os.environ.setdefault("DATACUT_ARGS", "-w")
    sys.path.insert(0, str(ROOT))
    import warnings
    warnings.simplefilter("ignore")
    from datacut.utils.editor_thumbnails import catalog_classes, draw_thumbnail, own_thumbnail

    start = time.time()
    sections = catalog_classes()
    redraw = set(args.redraw)
    to_draw: dict[str, object] = {}
    for found in sections.values():
        for name, obj in found.items():
            if not obj.__module__.startswith("datacut"):
                continue
            if name in HAND_DRAWN and own_thumbnail(obj):
                continue
            if not own_thumbnail(obj) or name in redraw or args.redraw_all:
                to_draw[name] = obj
    svgs = {name: draw_thumbnail(obj) for name, obj in to_draw.items()}
    files = write_attributes(to_draw, svgs) if svgs else 0

    thumbs = {
        section: dict(sorted((name, svgs.get(name) or own_thumbnail(obj) or "") for name, obj in found.items()))
        for section, found in sections.items()
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(thumbs, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"Drew {len(svgs)} thumbnails into {files} files; exported "
        + ", ".join(f"{len(v)} {k}" for k, v in thumbs.items())
        + f" to {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) in {time.time() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
