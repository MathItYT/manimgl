"""Lossless AST-backed Visual Editor bridge for DataCut.

Code is always the single source of truth:
- `parse_scene_visual_model(source, scene_name)` inspects any valid Python file
  (including arbitrary external libraries such as pandas, numpy, custom helpers,
  loops, and comments) and returns a structured JSON-serializable visual model.
- `apply_visual_operation(source, op)` performs surgical line-span edits that
  preserve surrounding code, comments, imports, and external dependencies intact,
  and validates syntax with `ast.parse` before returning.
"""
from __future__ import annotations

import ast
import inspect
import json
import re
from typing import Any


# ---------------------------------------------------------------------------
# What the Visual Editor offers, read from datacut itself
# ---------------------------------------------------------------------------
#
# No class or parameter is listed here: datacut.utils.editor_signatures reads
# every mobject, animation and VFX datacut exports, their parameters from
# their signatures and annotations (datacut.typing), how else they are built
# from init_redirect, and the methods they offer from editor_method.

class _LazyNames:
    """Names of datacut classes (a set, or a mapping to a category), read on first use."""

    def __init__(self, build):
        self._build = build
        self._data = None

    def _get(self):
        if self._data is None:
            try:
                self._data = self._build()
            except Exception:
                self._data = {}
        return self._data

    def __contains__(self, key: object) -> bool:
        return key in self._get()

    def __iter__(self):
        return iter(self._get())

    def __len__(self) -> int:
        return len(self._get())

    def __getitem__(self, key: str):
        return self._get()[key]

    def get(self, key: str, default=None):
        data = self._get()
        return data.get(key, default) if isinstance(data, dict) else (key if key in data else default)

    def __or__(self, other) -> set:
        return set(self._get()) | set(other)

    __ror__ = __or__

    def __and__(self, other) -> set:
        return set(self._get()) & set(other)

    __rand__ = __and__


def _manim_namespace() -> dict[str, Any]:
    import datacut
    return vars(datacut)


def _classes_where(test) -> dict[str, Any]:
    """Every name datacut exports for a class passing `test`, aliases included."""
    out = {}
    for name, obj in _manim_namespace().items():
        if name.startswith("_"):
            continue
        if isinstance(obj, type):
            try:
                if test(obj):
                    out[name] = obj
            except Exception:
                continue
    return out


def _mro_names(cls: type) -> set[str]:
    return {k.__name__ for k in getattr(cls, "__mro__", ())}


def _build_mobject_names() -> dict[str, str]:
    from datacut.mobject.mobject import Mobject
    from datacut.utils.editor_signatures import _category_of
    out = {name: _category_of(cls) for name, cls in _classes_where(lambda c: issubclass(c, Mobject)).items()}
    # Functions that stand for a mobject, and what redirects build, load_model say
    for name, obj in _manim_namespace().items():
        meta = getattr(obj, "__editor_factory__", None) if callable(obj) else None
        if meta and meta.get("kind") == "mobject":
            out[name] = meta.get("category") or "Mobjects"
    return out


def _build_vfx_names() -> set[str]:
    names = set(_classes_where(lambda c: "PostProcessEffect" in _mro_names(c)))
    for name, obj in _manim_namespace().items():
        meta = getattr(obj, "__editor_factory__", None) if callable(obj) else None
        if meta and meta.get("kind") == "vfx":
            names.add(name)
    return names


def _build_reactive_names() -> set[str]:
    """Values with no look of their own: states, signals and trackers, not the controls built on them."""
    return set(_classes_where(
        lambda c: bool(_mro_names(c) & {"_Dependency", "ReactiveStore"})
        or ("ValueTracker" in _mro_names(c) and not c.__module__.endswith("interactive"))
    ))


def _build_light_names() -> set[str]:
    return set(_classes_where(lambda c: "Light" in _mro_names(c)))


def _build_non_vmobject_names() -> set[str]:
    from datacut.mobject.mobject import Mobject
    from datacut.mobject.types.vectorized_mobject import VMobject
    return set(_classes_where(lambda c: issubclass(c, Mobject) and not issubclass(c, VMobject)))


def _build_vmobject_only_anims() -> set[str]:
    """Animations whose mobject must be a VMobject, as their first parameter says."""
    from datacut.animation.animation import Animation
    from datacut.utils.editor_signatures import param_specs
    out = set()
    for name, cls in _classes_where(lambda c: issubclass(c, Animation)).items():
        specs = param_specs(cls)
        if specs and specs[0].get("mobject_base") == "VMobject":
            out.add(name)
    return out


_MOBJECT_NAMES = _LazyNames(_build_mobject_names)
_VFX_NAMES = _LazyNames(_build_vfx_names)
_REACTIVE_NAMES = _LazyNames(_build_reactive_names)
_LIGHT_NAMES = _LazyNames(_build_light_names)
_NON_VMOBJECT_NAMES = _LazyNames(_build_non_vmobject_names)
_VMOBJECT_ONLY_ANIMS = _LazyNames(_build_vmobject_only_anims)
_SCENE_BASES = {"Scene", "ThreeDScene", "InteractiveScene", "PresentationScene"}


def get_visual_catalog() -> dict[str, Any]:
    """Everything the Visual Editor offers, read from datacut (see editor_signatures)."""
    from datacut.utils import editor_signatures as es
    cat = es.build_catalog()
    return {
        "colors": es.color_palette(),
        "directions": es.direction_names(),
        "rate_funcs": es.rate_functions(),
        "mobjects": cat["mobjects"],
        "animations": cat["animations"],
        "vfx": cat["vfx"],
        "materials": cat["materials"],
        "pbr_material": next((m["params"] for m in cat["materials"] if m["name"] == "PBRMaterial"), []),
        "modifiers": cat["modifiers"],
        "reactive": cat["reactive"],
        "updaters": UPDATER_PRESETS,
    }


def get_visual_catalog_json() -> str:
    return json.dumps(get_visual_catalog())


def describe_visual_class_json(
    class_name: str,
    receiver_class: str | None = None,
    custom_entry_json: str | None = None,
) -> str:
    """
    Parameters, ways of building and methods of a class, for the inspector: a
    datacut class from its code, or a project class from what
    discover_custom_classes read of it.
    """
    from datacut.utils import editor_signatures as es
    try:
        if custom_entry_json:
            entry = json.loads(custom_entry_json)
            if entry:
                return json.dumps(es.describe_custom_class(entry))
        return es.describe_class_json(class_name, receiver_class)
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
# Templates of updater code the Expr tab inserts: code, not class parameters

UPDATER_PRESETS: list[dict[str, Any]] = [
    {
        "id": "spin",
        "label": "Continuous Spin",
        "desc": "Rotate continuously at constant angular speed",
        "template": "always_rotate({mob}, rate={speed} * DEG)",
        "params": [{"name": "speed", "label": "Deg/sec", "default": "45"}],
    },
    {
        "id": "orbit",
        "label": "Orbit Around Point",
        "desc": "Orbit around ORIGIN or another mobject",
        "template": "{mob}.add_updater(lambda m, dt: m.rotate(dt * {speed}, about_point={pivot}))",
        "params": [
            {"name": "speed", "label": "Rad/sec", "default": "1.2"},
            {"name": "pivot", "label": "Pivot", "default": "ORIGIN"},
        ],
    },
    {
        "id": "bob_y",
        "label": "Sine Wave Float (Y)",
        "desc": "Smooth vertical sinusoidal floating motion",
        "template": "{mob}.add_updater(lambda m, dt: m.set_y({base} + {amp} * np.sin({freq} * self.time + {phase})))",
        "params": [
            {"name": "base", "label": "Center Y", "default": "0.0"},
            {"name": "amp", "label": "Amplitude", "default": "0.4"},
            {"name": "freq", "label": "Frequency", "default": "3.0"},
            {"name": "phase", "label": "Phase", "default": "0.0"},
        ],
    },
    {
        "id": "pulse_scale",
        "label": "Pulse / Breathing",
        "desc": "Oscillating scale pulse relative to the object's current height",
        "template": "_h0_{mob} = {mob}.get_height()\n{mob}.add_updater(lambda m, dt: m.set_height(_h0_{mob} * (1.0 + {amp} * np.sin({freq} * self.time))))",
        "params": [
            {"name": "amp", "label": "Amplitude", "default": "0.08"},
            {"name": "freq", "label": "Frequency", "default": "3.0"},
        ],
    },
    {
        "id": "drift",
        "label": "Linear Drift",
        "desc": "Shift continuously in a direction",
        "template": "always_shift({mob}, direction={direction}, rate={rate})",
        "params": [
            {"name": "direction", "label": "Direction", "default": "RIGHT"},
            {"name": "rate", "label": "Units/sec", "default": "0.5"},
        ],
    },
    {
        "id": "follow_next_to",
        "label": "Stick Next To Target",
        "desc": "Keep positioned next to another mobject every frame",
        "template": "{mob}.always.next_to({target}, {direction}, buff={buff})",
        "params": [
            {"name": "target", "label": "Target", "default": "target"},
            {"name": "direction", "label": "Direction", "default": "UP"},
            {"name": "buff", "label": "Buff", "default": "0.25"},
        ],
    },
    {
        "id": "spring_follow",
        "label": "Spring Physics Follow",
        "desc": "Attach damped spring following a target mobject or point",
        "template": "attach_spring({mob}, {target}, stiffness={stiffness}, damping={damping}, offset={offset})",
        "params": [
            {"name": "target", "label": "Target", "default": "target"},
            {"name": "stiffness", "label": "Stiffness", "default": "180.0"},
            {"name": "damping", "label": "Damping", "default": "16.0"},
            {"name": "offset", "label": "Offset", "default": "ORIGIN"},
        ],
    },
    {
        "id": "gravity_bounce",
        "label": "Gravity & Floor Bounce",
        "desc": "2D rigid-body gravity & restitution bounce",
        "template": "attach_gravity_bounce({mob}, velocity={velocity}, gravity=DOWN * {gravity}, floor_y={floor_y}, restitution={restitution})",
        "params": [
            {"name": "velocity", "label": "Initial Velocity", "default": "RIGHT * 2.0"},
            {"name": "gravity", "label": "Gravity", "default": "9.8"},
            {"name": "floor_y", "label": "Floor Y", "default": "-3.2"},
            {"name": "restitution", "label": "Bounce", "default": "0.78"},
        ],
    },
    {
        "id": "custom",
        "label": "Custom Python Expression",
        "desc": "Write any updater lambda (m, dt) expression",
        "template": "{mob}.add_updater(lambda m, dt: {expr})",
        "params": [
            {"name": "expr", "label": "Expression (m, dt, self, np)", "default": "m.rotate(dt * 0.5)"},
        ],
    },
]


# ---------------------------------------------------------------------------
# AST Helpers
# ---------------------------------------------------------------------------

def _unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parts = []
        cur: ast.AST = func
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return _unparse(func)


def _call_args_dict(call: ast.Call) -> tuple[list[str], dict[str, str]]:
    pos = [_unparse(a) for a in call.args]
    kw = {k.arg: _unparse(k.value) for k in call.keywords if k.arg is not None}
    return pos, kw


def _string_literal(node: ast.AST | None) -> str | None:
    """A string constant's value, None for anything else"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _kwarg_node(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _word_at_call(node: ast.AST) -> dict[str, Any] | None:
    """`voice.at("phrase", occurrence=2, end=True)`: which sound, phrase and options, or None"""
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "at"
        and isinstance(node.func.value, ast.Name)
    ):
        return None
    phrase = _string_literal(node.args[0] if node.args else _kwarg_node(node, "phrase"))
    if phrase is None:
        return None
    occ_node = node.args[1] if len(node.args) > 1 else _kwarg_node(node, "occurrence")
    end_node = node.args[2] if len(node.args) > 2 else _kwarg_node(node, "end")
    occurrence = occ_node.value if isinstance(occ_node, ast.Constant) and isinstance(occ_node.value, int) else 1
    end = bool(end_node.value) if isinstance(end_node, ast.Constant) else False
    return {"sound_var": node.func.value.id, "phrase": phrase, "occurrence": occurrence, "end": end}


def _parse_word_sync(call: ast.Call, full: str) -> dict[str, Any] | None:
    """
    A step waiting for a word of the narration, `self.wait_until(voice.at("phrase"))` or
    `self.wait_for_word("phrase", clip=voice)`: {sound_var, phrase, occurrence, end, form}
    """
    if full in ("self.wait_until", "self.wait_until_async"):
        arg = call.args[0] if call.args else _kwarg_node(call, "time")
        info = _word_at_call(arg) if arg is not None else None
        if info is not None:
            return {**info, "form": "wait_until"}
        return None
    if full in ("self.wait_for_word", "self.wait_for_word_async"):
        phrase = _string_literal(call.args[0] if call.args else _kwarg_node(call, "phrase"))
        if phrase is None:
            return None
        clip = call.args[1] if len(call.args) > 1 else _kwarg_node(call, "clip")
        occ = call.args[2] if len(call.args) > 2 else _kwarg_node(call, "occurrence")
        end = call.args[3] if len(call.args) > 3 else _kwarg_node(call, "end")
        return {
            "sound_var": clip.id if isinstance(clip, ast.Name) else None,
            "phrase": phrase,
            "occurrence": occ.value if isinstance(occ, ast.Constant) and isinstance(occ.value, int) else None,
            "end": bool(end.value) if isinstance(end, ast.Constant) else False,
            "form": "wait_for_word",
        }
    return None


# Transcripts read for the timeline, kept while their file is unchanged: path -> (mtime, data)
_TRANSCRIPT_CACHE: dict[str, tuple[float, Any]] = {}


def _sound_info(path: str | None) -> dict[str, Any]:
    """
    What the timeline shows of a sound file: where its transcript is, its words and duration
    (from the transcript, else from a WAV's header), all None where it cannot be read
    """
    info: dict[str, Any] = {"transcript_path": None, "has_transcript": False, "words": None,
                            "duration": None, "language": None, "audio_path": None}
    if not path:
        return info
    import os
    try:
        from datacut.scene.transcript import Transcript, transcript_file_for, _full_sound_path
        full = _full_sound_path(path)
        info["audio_path"] = full
        tpath = transcript_file_for(path)
    except Exception:
        return info
    info["transcript_path"] = tpath
    if tpath and os.path.exists(tpath):
        try:
            mtime = os.path.getmtime(tpath)
            cached = _TRANSCRIPT_CACHE.get(tpath)
            if cached is None or cached[0] != mtime:
                cached = (mtime, Transcript.load(tpath))
                _TRANSCRIPT_CACHE[tpath] = cached
            transcript = cached[1]
            info["has_transcript"] = True
            info["words"] = [[w.text, w.start, w.end] for w in transcript.words]
            info["duration"] = transcript.duration or (transcript.words[-1].end if transcript.words else None)
            info["language"] = transcript.language
        except Exception:
            pass
    if info["duration"] is None and full and full.lower().endswith(".wav"):
        try:
            import wave
            with wave.open(full, "rb") as w:
                info["duration"] = w.getnframes() / float(w.getframerate())
        except Exception:
            pass
    return info


def _transcript_time(words: list | None, phrase: str, occurrence: int | None, end: bool, after: float = 0.0) -> float | None:
    """When `phrase` is said in `words` (seconds into the sound), as Transcript.at finds it"""
    if not words:
        return None
    try:
        from datacut.scene.transcript import Transcript, Word
        transcript = Transcript([Word(t, s, e) for t, s, e in words])
        return float(transcript.at(phrase, occurrence or 1, end, after=max(after, 0.0)))
    except Exception:
        return None


def _string_literal_text(expr: str | None) -> str | None:
    """'"Intro"' (the source of a string literal) -> 'Intro'; anything else as it is"""
    if expr is None:
        return None
    try:
        node = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return expr
    value = _string_literal(node)
    return value if value is not None else expr


def _get_source_slice(lines: list[str], lineno: int, end_lineno: int) -> str:
    lo = max(0, lineno - 1)
    hi = min(len(lines), end_lineno)
    return "\n".join(lines[lo:hi])


def _get_indent(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        m = re.match(r"^([ \t]*)", lines[lineno - 1])
        return m.group(1) if m else ""
    return ""


def _find_scenes(tree: ast.Module) -> list[dict[str, Any]]:
    scenes: list[dict[str, Any]] = []
    known = set(_SCENE_BASES)
    # Two passes so subclasses of user Scene subclasses are also found
    for _ in range(2):
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            if any(s["name"] == node.name for s in scenes):
                continue
            bases = [_unparse(b) for b in node.bases]
            base_leafs = [b.split(".")[-1] for b in bases]
            if any(bl in known or bl.endswith("Scene") for bl in base_leafs):
                known.add(node.name)
                construct_node = None
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "construct":
                        construct_node = item
                        break
                scenes.append({
                    "name": node.name,
                    "bases": bases,
                    "lineno": node.lineno,
                    "end_lineno": node.end_lineno or node.lineno,
                    "has_construct": construct_node is not None,
                    "construct_lineno": construct_node.lineno if construct_node else None,
                    "construct_end_lineno": (construct_node.end_lineno or construct_node.lineno) if construct_node else None,
                })
    return scenes


def _find_construct_node(tree: ast.Module, scene_name: str | None) -> tuple[ast.ClassDef | None, ast.FunctionDef | ast.AsyncFunctionDef | None]:
    scenes = _find_scenes(tree)
    if not scenes:
        return None, None
    target_name = scene_name if any(s["name"] == scene_name for s in scenes) else scenes[0]["name"]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == target_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "construct":
                    return node, item
            return node, None
    return None, None


def _parse_vfx_call(call: ast.Call) -> dict[str, Any] | None:
    name = _call_name(call)
    leaf = name.split(".")[-1]
    base = name.split(".")[0] if "." in name else ""
    if leaf in _VFX_NAMES:
        pos, kw = _call_args_dict(call)
        return {"preset": leaf, "call": name, "args": pos, "kwargs": kw}
    if base == "ColorGrading" and leaf in ("cinematic", "teal_orange", "noir", "vintage"):
        pos, kw = _call_args_dict(call)
        return {"preset": f"ColorGrading.{leaf}", "call": name, "args": pos, "kwargs": kw}
    return None


_REPLACING_ANIMS = {
    "ReplacementTransform", "TransformMatchingStrings", "TransformMatchingShapes",
    "TransformMatchingTex", "TransformMatchingParts", "FadeTransform", "FadeTransformPieces",
}


def _parse_play_item(arg: ast.AST) -> dict[str, Any]:
    # Handle *[FadeIn(c) for c in cubes] or *(FadeIn(c) for c in cubes)
    if isinstance(arg, ast.Starred) and isinstance(arg.value, (ast.ListComp, ast.GeneratorExp)):
        elt = arg.value.elt
        gens = arg.value.generators
        if isinstance(elt, ast.Call) and gens:
            iter_expr = _unparse(gens[0].iter)
            inner = _parse_play_item(elt)
            if iter_expr and inner.get("animation"):
                inner["target"] = iter_expr
                inner["expr"] = _unparse(arg)
                return inner
    if isinstance(arg, ast.Call):
        name = _call_name(arg)
        pos, kw = _call_args_dict(arg)
        # Detect mob.animate.method(...)
        if ".animate." in name:
            parts = name.split(".animate.", 1)
            return {
                "kind": "animate",
                "target": parts[0],
                "animation": f"animate.{parts[1]}",
                "args": pos,
                "kwargs": kw,
                "expr": _unparse(arg),
            }
        # Detect state.animate_to(...)
        if name.endswith(".animate_to"):
            return {
                "kind": "state_animate",
                "target": name[:-len(".animate_to")],
                "animation": "animate_to",
                "args": pos,
                "kwargs": kw,
                "expr": _unparse(arg),
            }
        target = pos[0] if pos else ""
        # Unwrap Group(*col) back to col for timeline/visibility matching
        if arg.args and isinstance(arg.args[0], ast.Call) and _call_name(arg.args[0]) in ("Group", "VGroup") and len(arg.args[0].args) == 1 and isinstance(arg.args[0].args[0], ast.Starred):
            target = _unparse(arg.args[0].args[0].value)
        item = {
            "kind": "animation",
            "target": target,
            "animation": name,
            "args": pos,
            "kwargs": kw,
            "expr": _unparse(arg),
        }
        # ReplacementTransform(a, b) and the like put b on screen in a's place
        if name in _REPLACING_ANIMS:
            dst = pos[1] if len(pos) > 1 else kw.get("target_mobject")
            if dst and re.fullmatch(r"[A-Za-z_]\w*", str(dst)):
                item["enters"] = str(dst)
        return item
    return {
        "kind": "expr",
        "target": "",
        "animation": _unparse(arg),
        "args": [],
        "kwargs": {},
        "expr": _unparse(arg),
    }


def _redirect_of(call: ast.Call, receiver_class_of=None) -> dict[str, Any] | None:
    """
    What a call builds when it is another way of building a class, as
    datacut.typing.init_redirect declares: `ax.get_graph(...)` a FunctionGraph,
    `load_model(...)` a Mesh3D.
    """
    from datacut.utils.editor_signatures import redirect_owner, redirect_return_class
    full = _call_name(call)
    leaf = full.split(".")[-1]
    if "." in full:
        receiver = full.rsplit(".", 1)[0]
        recv_cls = receiver_class_of(receiver) if receiver_class_of else None
        is_class_receiver = recv_cls is None and bool(receiver) and receiver[:1].isupper() and "." not in receiver
        lookup_cls = recv_cls or (receiver if is_class_receiver else None)
        try:
            owner = redirect_owner(leaf, lookup_cls, is_method=True)
        except Exception:
            owner = None
        if owner is None and is_class_receiver and leaf.startswith("from_"):
            return {
                "owner": receiver,
                "via": f"{receiver}.{leaf}",
                "callable": leaf,
                "receiver": receiver,
                "receiver_class": receiver,
                "live_class": receiver,
            }
        if owner is None:
            return None
        return {
            "owner": owner,
            "via": f"{receiver}.{leaf}",
            "callable": leaf,
            "receiver": receiver,
            "receiver_class": lookup_cls,
            "live_class": redirect_return_class(owner, leaf, lookup_cls),
        }
    try:
        owner = redirect_owner(leaf, None, is_method=False)
    except Exception:
        owner = None
    if owner is None:
        return None
    return {
        "owner": owner,
        "via": leaf,
        "callable": leaf,
        "receiver": None,
        "receiver_class": None,
        "live_class": redirect_return_class(owner, leaf),
    }


def _classify_object_call(call: ast.Call, receiver_class_of=None) -> tuple[str, str]:
    """Return (class_name, category) for a constructor/factory call."""
    full_name = _call_name(call)
    leaf = full_name.split(".")[-1]
    root = _root_constructor_call(call) or call
    redirect = _redirect_of(root, receiver_class_of)
    if redirect is not None:
        owner = redirect["owner"]
        return owner, _MOBJECT_NAMES.get(owner, "Mobjects")
    if leaf in _MOBJECT_NAMES:
        return leaf, _MOBJECT_NAMES[leaf]
    if leaf in _REACTIVE_NAMES:
        return leaf, "Reactive"
    if leaf in _VFX_NAMES:
        return leaf, "VFX"
    if leaf == "PBRMaterial":
        return leaf, "Material"
    if leaf == "StyleSheet":
        return leaf, "CSS"
    # Method chain on a known constructor e.g. Circle().shift(LEFT)
    cur: ast.AST = call
    while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
        cur = cur.func.value
    if isinstance(cur, ast.Call):
        root_name = _call_name(cur).split(".")[-1]
        if root_name in _MOBJECT_NAMES:
            return root_name, _MOBJECT_NAMES[root_name]
    return full_name, "External / Custom"


def _root_constructor_call(expr: ast.AST) -> ast.Call | None:
    cur = expr
    while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
        if isinstance(cur.func.value, ast.Call):
            cur = cur.func.value
        else:
            break
    return cur if isinstance(cur, ast.Call) else None


_ANIM_RUN_TIME_CACHE: dict[str, float] = {}


def _default_animation_run_time(name: str | None) -> float:
    """
    How long an animation class runs when no run_time is given: its `run_time` default
    (TransformMatchingStrings 2s, DrawBorderThenFill 2s, FadeIn 1s). Defaults worked out
    from the mobject (Write's -1) and anything unknown count as 1s.
    """
    if not name:
        return 1.0
    if name in _ANIM_RUN_TIME_CACHE:
        return _ANIM_RUN_TIME_CACHE[name]
    value = 1.0
    try:
        import inspect
        from datacut.utils import editor_signatures as es
        cls = es.find_class(name)
        if isinstance(cls, type):
            # The nearest class that says, TransformMatchingStrings taking
            # TransformMatchingParts' 2s through **kwargs
            for klass in cls.__mro__:
                init = klass.__dict__.get("__init__")
                if init is None:
                    continue
                param = inspect.signature(init).parameters.get("run_time")
                if param is None:
                    continue
                default = param.default
                if isinstance(default, (int, float)) and not isinstance(default, bool) and default > 0:
                    value = float(default)
                break
    except Exception:
        value = 1.0
    _ANIM_RUN_TIME_CACHE[name] = value
    return value


_TEXT_CLASSES = {"Text", "MarkupText", "Tex", "TexText", "Typst", "TypstText", "MathTex", "Title"}


def _animation_run_time(anim: dict[str, Any], objects_by_var: dict[str, dict[str, Any]]) -> float:
    """
    How long one parsed animation runs with no run_time given. Write works it out from how many
    glyphs it draws, 2s from 15 on (see Write.compute_run_time): counted here from a text's
    literal, as written.
    """
    name = anim.get("animation")
    if name == "Write":
        obj = objects_by_var.get(str(anim.get("target") or ""))
        if obj is not None and obj.get("class_name") in _TEXT_CLASSES and obj.get("args"):
            try:
                text = ast.literal_eval(obj["args"][0])
            except Exception:
                text = None
            if isinstance(text, str):
                glyphs = sum(1 for ch in text if not ch.isspace())
                if obj["class_name"] in ("Tex", "MathTex", "TexText", "Typst", "TypstText"):
                    # Markup such as \frac or ^ draws fewer glyphs than it has characters
                    glyphs = sum(1 for ch in text if ch.isalnum() or ch in "+-=()[]<>/|")
                return 2.0 if glyphs >= 15 else 1.0
        return 1.0
    return _default_animation_run_time(name)


# ---------------------------------------------------------------------------
# Main AST -> Visual Model Parser
# ---------------------------------------------------------------------------

def parse_scene_visual_model(source: str, scene_name: str | None = None) -> dict[str, Any]:
    """Parse Python source into a lossless Visual Editor scene graph.

    Never mutates source. Arbitrary Python (pandas, loops, helpers, etc.) is
    preserved as `custom_code` / `External / Custom` items with exact line spans.
    """
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {
            "ok": False,
            "error": f"SyntaxError (line {exc.lineno}): {exc.msg}",
            "scenes": [],
            "active_scene": None,
            "objects": [],
            "steps": [],
            "vfx": [],
            "reactive": [],
            "camera": [],
            "imports": [],
        }

    imports: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append({
                "lineno": node.lineno,
                "end_lineno": node.end_lineno or node.lineno,
                "source": _get_source_slice(lines, node.lineno, node.end_lineno or node.lineno),
            })

    scenes = _find_scenes(tree)
    scene_cls, construct_fn = _find_construct_node(tree, scene_name)
    active_scene_name = scene_cls.name if scene_cls else None

    objects: list[dict[str, Any]] = []
    objects_by_var: dict[str, dict[str, Any]] = {}
    steps: list[dict[str, Any]] = []
    vfx_entries: list[dict[str, Any]] = []
    reactive_entries: list[dict[str, Any]] = []
    camera_ops: list[dict[str, Any]] = []

    def ensure_object(var_name: str) -> dict[str, Any] | None:
        return objects_by_var.get(var_name)

    body_stmts = construct_fn.body if construct_fn else []
    for idx, stmt in enumerate(body_stmts):
        lineno = stmt.lineno
        end_lineno = stmt.end_lineno or lineno
        src_text = _get_source_slice(lines, lineno, end_lineno)
        step_id = f"step_{idx}_{lineno}"

        # 1. Assignment: var = ... or mob.hidden = True/False
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            # mob.hidden = True / False
            if (
                isinstance(target, ast.Attribute)
                and target.attr == "hidden"
                and isinstance(target.value, ast.Name)
            ):
                var = target.value.id
                val_str = _unparse(stmt.value)
                is_hidden = val_str == "True"
                obj = ensure_object(var)
                if obj is not None:
                    obj["hidden"] = is_hidden
                steps.append({
                    "id": step_id,
                    "kind": "visibility",
                    "label": f"{'Hide' if is_hidden else 'Show'} {var}",
                    "target": var,
                    "hidden": is_hidden,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # Simple variable assignment: x = ...
            if isinstance(target, ast.Name):
                var = target.id
                val = stmt.value
                if isinstance(val, ast.Call):
                    full_val = _call_name(val)
                    pos_v, kw_v = _call_args_dict(val)
                    if full_val == "self.play_background":
                        anims = [_parse_play_item(a) for a in val.args]
                        label = ", ".join(
                            f"{a['animation']}({a['target']})" if a["target"] else a["animation"]
                            for a in anims
                        )
                        steps.append({
                            "id": step_id,
                            "kind": "play_bg",
                            "label": f"BG ({var}): {label}",
                            "task_var": var,
                            "animations": anims,
                            "run_time": kw_v.get("run_time"),
                            "rate_func": kw_v.get("rate_func"),
                            "lag_ratio": kw_v.get("lag_ratio"),
                            "at": kw_v.get("at"),
                            "is_background": True,
                            "lineno": lineno,
                            "end_lineno": end_lineno,
                            "source": src_text,
                        })
                        continue
                    # voice = self.add_sound("narration.wav", voice=True)
                    if full_val in ("self.add_sound", "self.add_sfx"):
                        steps.append({
                            "id": step_id,
                            "kind": "audio",
                            "label": f"{'SFX' if full_val.endswith('sfx') else 'Sound'} ({var}): {pos_v[0] if pos_v else ''}",
                            "method": full_val,
                            "args": pos_v,
                            "kwargs": kw_v,
                            "sound_var": var,
                            "assign_var": var,
                            "lineno": lineno,
                            "end_lineno": end_lineno,
                            "source": src_text,
                        })
                        continue
                    if full_val == "self.schedule":
                        at_expr = pos_v[0] if pos_v else kw_v.get("time")
                        fn_expr = pos_v[1] if len(pos_v) > 1 else kw_v.get("function", "")
                        sched_target = None
                        for v_name in objects_by_var:
                            if re.search(rf"\b{re.escape(v_name)}\b", fn_expr):
                                sched_target = v_name
                                break
                        steps.append({
                            "id": step_id,
                            "kind": "schedule",
                            "label": f"@{at_expr}s ({var}): {fn_expr.replace('lambda:', '').strip()[:30]}",
                            "task_var": var,
                            "target": sched_target,
                            "at": at_expr,
                            "args": pos_v,
                            "kwargs": kw_v,
                            "is_background": True,
                            "lineno": lineno,
                            "end_lineno": end_lineno,
                            "source": src_text,
                        })
                        continue

                    receiver_class_of = lambda v: (objects_by_var.get(v) or {}).get("class_name")
                    cls_name, category = _classify_object_call(val, receiver_class_of)
                    root_call = _root_constructor_call(val) or val
                    pos_args, kw_args = _call_args_dict(root_call)
                    redirect = _redirect_of(root_call, receiver_class_of)
                    # The graph's axes: the receiver of a redirect on a coordinate system
                    parent_axis_detected = redirect["receiver"] if redirect and redirect["receiver"] else None
                    obj_entry = {
                        "var": var,
                        "class_name": cls_name,
                        "category": category,
                        "constructor": redirect,
                        "live_class": (redirect or {}).get("live_class") or cls_name,
                        "call_span": [
                            root_call.lineno, root_call.col_offset,
                            root_call.end_lineno or root_call.lineno, root_call.end_col_offset or 0,
                        ],
                        "parent_axis": parent_axis_detected,
                        "args": pos_args,
                        "kwargs": kw_args,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                        "hidden": False,
                        "in_scene": False,
                        "vfx": [],
                        "updaters": [],
                        "modifiers": [],
                        "bindings": [],
                        "material": kw_args.get("material"),
                        "is_external": category == "External / Custom",
                    }
                    objects.append(obj_entry)
                    objects_by_var[var] = obj_entry

                    if category == "Reactive":
                        reactive_entries.append({
                            "var": var,
                            "kind": cls_name,
                            "args": pos_args,
                            "kwargs": kw_args,
                            "lineno": lineno,
                            "end_lineno": end_lineno,
                            "source": src_text,
                        })
                    if category == "VFX":
                        vfx_info = _parse_vfx_call(root_call)
                        if vfx_info:
                            vfx_entries.append({
                                "id": f"vfx_{lineno}",
                                "var": var,
                                "target": None,
                                **vfx_info,
                                "lineno": lineno,
                                "end_lineno": end_lineno,
                                "source": src_text,
                            })

                    steps.append({
                        "id": step_id,
                        "kind": "reactive" if category == "Reactive" else ("create" if category != "External / Custom" else "custom_code"),
                        "label": f"{var} = {cls_name}(...)",
                        "target": var,
                        "class_name": cls_name,
                        "category": category,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                # Detect list / tuple / list-comprehension of mobjects and treat like a Group
                receiver_class_of = lambda v: (objects_by_var.get(v) or {}).get("class_name")
                col_info = None
                if isinstance(val, (ast.List, ast.Tuple)) and val.elts:
                    elem_classes: list[str] = []
                    all_mobs = True
                    for elt in val.elts:
                        if isinstance(elt, ast.Call):
                            e_cls, e_cat = _classify_object_call(elt, receiver_class_of)
                            if e_cat in ("External / Custom", "Reactive", "VFX"):
                                all_mobs = False
                                break
                            e_redir = _redirect_of(_root_constructor_call(elt) or elt, receiver_class_of)
                            elem_classes.append((e_redir or {}).get("live_class") or e_cls)
                        elif isinstance(elt, ast.Name) and elt.id in objects_by_var and not objects_by_var[elt.id].get("is_external"):
                            eo = objects_by_var[elt.id]
                            if eo.get("category") in ("Reactive", "VFX"):
                                all_mobs = False
                                break
                            elem_classes.append(eo.get("live_class") or eo.get("class_name") or "Mobject")
                        else:
                            all_mobs = False
                            break
                    if all_mobs and elem_classes:
                        uniq = set(elem_classes)
                        col_info = {
                            "kind": "tuple" if isinstance(val, ast.Tuple) else "list",
                            "element_classes": elem_classes,
                            "uniform_class": elem_classes[0] if len(uniq) == 1 else None,
                        }
                elif isinstance(val, ast.ListComp) and isinstance(val.elt, ast.Call):
                    e_cls, e_cat = _classify_object_call(val.elt, receiver_class_of)
                    if e_cat not in ("External / Custom", "Reactive", "VFX"):
                        e_redir = _redirect_of(_root_constructor_call(val.elt) or val.elt, receiver_class_of)
                        u_cls = (e_redir or {}).get("live_class") or e_cls
                        col_info = {
                            "kind": "list",
                            "element_classes": [],
                            "uniform_class": u_cls,
                        }

                if col_info is not None:
                    br_l, br_r = ("(", ")") if col_info["kind"] == "tuple" else ("[", "]")
                    summary = col_info["uniform_class"] or (
                        ", ".join(col_info["element_classes"][:3]) + ("…" if len(col_info["element_classes"]) > 3 else "")
                    )
                    obj_entry = {
                        "var": var,
                        "class_name": "Group",
                        "category": "Groups & Layout",
                        "constructor": None,
                        "live_class": "Group",
                        "is_collection": True,
                        "collection_kind": col_info["kind"],
                        "collection_element_classes": col_info["element_classes"],
                        "collection_uniform_class": col_info["uniform_class"],
                        "args": [],
                        "kwargs": {},
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                        "hidden": False,
                        "in_scene": False,
                        "vfx": [],
                        "updaters": [],
                        "modifiers": [],
                        "bindings": [],
                        "material": None,
                        "is_external": False,
                    }
                    objects.append(obj_entry)
                    objects_by_var[var] = obj_entry
                    steps.append({
                        "id": step_id,
                        "kind": "create",
                        "label": f"{var} = {br_l}{summary}, …{br_r}",
                        "target": var,
                        "class_name": "Group",
                        "category": "Groups & Layout",
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                # Non-call assignment (e.g. constant, CSS string, dict)
                obj_entry = {
                    "var": var,
                    "class_name": type(val).__name__,
                    "category": "External / Custom",
                    "args": [],
                    "kwargs": {},
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                    "hidden": False,
                    "in_scene": False,
                    "vfx": [],
                    "updaters": [],
                    "modifiers": [],
                    "bindings": [],
                    "material": None,
                    "is_external": True,
                }
                objects.append(obj_entry)
                objects_by_var[var] = obj_entry
                steps.append({
                    "id": step_id,
                    "kind": "custom_code",
                    "label": f"{var} = ...",
                    "target": var,
                    "assign_var": var,
                    "assign_expr": _unparse(val),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

        # 2. Expression statement (self.play, self.wait, self.add, mob.add_vfx, etc.)
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            full = _call_name(call)
            pos, kw = _call_args_dict(call)

            # self.play_intro(...) / self.play_outro(...)
            if full in ("self.play_intro", "self.play_intro_async", "self.play_outro", "self.play_outro_async"):
                is_intro = "intro" in full
                card_label = "Intro" if is_intro else "Outro"
                steps.append({
                    "id": step_id,
                    "kind": "play",
                    "label": f"Brand {card_label}",
                    "brand_card": "intro" if is_intro else "outro",
                    "animations": [{"animation": f"Brand{card_label}", "target": None, "kwargs": kw}],
                    "kwargs": kw,
                    "run_time": kw.get("run_time"),
                    "name": kw.get("name") or f'"{card_label}"',
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.play(...)
            if full in ("self.play", "self.play_async"):
                anims = [_parse_play_item(a) for a in call.args]
                label = kw.get("name") or ", ".join(a["animation"] for a in anims[:3])
                if len(anims) > 3:
                    label += f" (+{len(anims) - 3})"
                for a in anims:
                    if a["target"] in objects_by_var and a["animation"] in (
                        "FadeIn", "ShowCreation", "Write", "DrawBorderThenFill",
                        "GrowFromCenter", "GrowFromEdge", "GrowFromPoint", "GrowArrow",
                    ):
                        objects_by_var[a["target"]]["in_scene"] = True
                    elif a["target"] in objects_by_var and a["animation"] in ("FadeOut", "Uncreate", "VFadeOut"):
                        objects_by_var[a["target"]]["in_scene"] = False
                steps.append({
                    "id": step_id,
                    "kind": "play",
                    "label": f"Play: {label}",
                    "animations": anims,
                    "run_time": kw.get("run_time"),
                    "rate_func": kw.get("rate_func"),
                    "lag_ratio": kw.get("lag_ratio"),
                    "name": kw.get("name"),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.mark_chapter("Title"): a chapter of the movie, see datacut/scene/publishing.py
            if full == "self.mark_chapter":
                title_expr = pos[0] if pos else kw.get("name", "")
                title = _string_literal(call.args[0] if call.args else _kwarg_node(call, "name"))
                steps.append({
                    "id": step_id,
                    "kind": "chapter",
                    "label": f"Chapter: {title if title is not None else title_expr}",
                    "title": title if title is not None else title_expr,
                    "title_is_literal": title is not None,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.caption("text", duration=2): a subtitle of your own, in the background
            if full in ("self.caption", "self.caption_async"):
                text = _string_literal(call.args[0] if call.args else _kwarg_node(call, "text"))
                steps.append({
                    "id": step_id,
                    "kind": "caption",
                    "label": f"Caption: {text if text is not None else (pos[0] if pos else '')}",
                    "text": text,
                    "args": pos,
                    "kwargs": kw,
                    "at": kw.get("at"),
                    "is_background": True,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.enable_subtitles(...) / self.add_subtitles(...)
            if full in ("self.enable_subtitles", "self.add_subtitles"):
                steps.append({
                    "id": step_id,
                    "kind": "subtitles",
                    "label": "Subtitles (.srt)" if full == "self.enable_subtitles" else "Subtitles on screen",
                    "method": full,
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # Waiting for a word of the narration: self.wait_until(voice.at("phrase")) or
            # self.wait_for_word("phrase")
            word_sync = _parse_word_sync(call, full)
            if word_sync is not None:
                steps.append({
                    "id": step_id,
                    "kind": "word_sync",
                    "label": f"Wait for “{word_sync['phrase']}”",
                    **word_sync,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.wait_until(t): until the scene's clock reads t
            if full in ("self.wait_until", "self.wait_until_async"):
                until = pos[0] if pos else kw.get("time", "0")
                steps.append({
                    "id": step_id,
                    "kind": "wait",
                    "label": f"Wait until {until}",
                    "until": until,
                    "name": kw.get("name"),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.wait(...)
            if full in ("self.wait", "self.wait_async"):
                dur = pos[0] if pos else kw.get("duration", "1.0")
                steps.append({
                    "id": step_id,
                    "kind": "wait",
                    "label": f"Wait ({dur}s)",
                    "duration": dur,
                    "name": kw.get("name"),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.add(...)
            if full == "self.add":
                add_targets = []
                for p in pos:
                    p_clean = p.lstrip("*").strip()
                    add_targets.append(p_clean)
                    if p_clean in objects_by_var:
                        objects_by_var[p_clean]["in_scene"] = True
                at_expr = kw.get("at")
                steps.append({
                    "id": step_id,
                    "kind": "add",
                    "label": f"Add {', '.join(pos)}" + (f" @{at_expr}s" if at_expr else ""),
                    "targets": add_targets,
                    "at": at_expr,
                    "is_background": bool(at_expr),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.remove(...) / self.clear()
            if full in ("self.remove", "self.clear"):
                rem_targets = []
                for p in pos:
                    p_clean = p.lstrip("*").strip()
                    rem_targets.append(p_clean)
                    if p_clean in objects_by_var:
                        objects_by_var[p_clean]["in_scene"] = False
                at_expr = kw.get("at")
                steps.append({
                    "id": step_id,
                    "kind": "remove",
                    "label": (f"{'Clear Scene' if full == 'self.clear' else 'Remove ' + ', '.join(pos)}") + (f" @{at_expr}s" if at_expr else ""),
                    "targets": rem_targets,
                    "at": at_expr,
                    "is_background": bool(at_expr),
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.add_sound / self.add_sfx
            if full in ("self.add_sound", "self.add_sfx"):
                steps.append({
                    "id": step_id,
                    "kind": "audio",
                    "label": f"{'SFX' if full.endswith('sfx') else 'Sound'}: {pos[0] if pos else ''}",
                    "method": full,
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # self.play_background / self.schedule (continuous parallel timeline tasks)
            if full == "self.play_background":
                anims = [_parse_play_item(a) for a in call.args]
                label = ", ".join(
                    f"{a['animation']}({a['target']})" if a["target"] else a["animation"]
                    for a in anims
                )
                steps.append({
                    "id": step_id,
                    "kind": "play_bg",
                    "label": f"BG: {label}",
                    "animations": anims,
                    "run_time": kw.get("run_time"),
                    "rate_func": kw.get("rate_func"),
                    "lag_ratio": kw.get("lag_ratio"),
                    "at": kw.get("at"),
                    "is_background": True,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            if full == "self.schedule":
                at_expr = pos[0] if pos else kw.get("time")
                fn_expr = pos[1] if len(pos) > 1 else kw.get("function", "")
                sched_target = None
                for v_name in objects_by_var:
                    if re.search(rf"\b{re.escape(v_name)}\b", fn_expr):
                        sched_target = v_name
                        break
                steps.append({
                    "id": step_id,
                    "kind": "schedule",
                    "label": f"@{at_expr}s: {fn_expr.replace('lambda:', '').strip()[:36]}",
                    "target": sched_target,
                    "at": at_expr,
                    "args": pos,
                    "kwargs": kw,
                    "is_background": True,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            if full == "self.tasks.append" and call.args:
                arg0 = call.args[0]
                t_at = None
                t_dur = None
                t_label = _unparse(arg0)[:40]
                if isinstance(arg0, ast.Call):
                    tp, tkw = _call_args_dict(arg0)
                    t_at = tkw.get("at") or tkw.get("start") or tkw.get("time") or (tp[1] if len(tp) > 1 else None)
                    t_dur = tkw.get("duration") or tkw.get("run_time") or (tp[2] if len(tp) > 2 else None)
                steps.append({
                    "id": step_id,
                    "kind": "play_bg",
                    "label": f"Task: {t_label}",
                    "at": t_at,
                    "run_time": t_dur,
                    "is_background": True,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # Camera / Scene environment / safe zones / frame VFX
            if (
                full.startswith("self.frame.")
                or full.startswith("self.camera.frame.")
                or full in ("self.set_background_color", "self.set_environment", "self.set_safe_zones", "self.set_shadow_map_size")
            ):
                method = full.split(".")[-1]
                if method in ("add_vfx", "add_post_process") and call.args:
                    for v_arg in call.args:
                        v_info = _parse_vfx_call(v_arg) if isinstance(v_arg, ast.Call) else {"preset": _unparse(v_arg), "call": _unparse(v_arg), "args": [], "kwargs": {}}
                        if v_info:
                            vfx_entries.append({
                                "id": f"vfx_{lineno}_{len(vfx_entries)}",
                                "var": None,
                                "target": "self.frame",
                                **v_info,
                                "lineno": lineno,
                                "end_lineno": end_lineno,
                                "source": src_text,
                            })
                    steps.append({
                        "id": step_id,
                        "kind": "vfx_add",
                        "label": f"Camera VFX: {', '.join(pos)}",
                        "target": "self.frame",
                        "args": pos,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue
                if method in ("remove_vfx", "clear_vfx", "remove_post_process", "clear_post_process"):
                    steps.append({
                        "id": step_id,
                        "kind": "vfx_remove",
                        "label": f"Camera {method}({', '.join(pos)})",
                        "target": "self.frame",
                        "method": method,
                        "args": pos,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue
                cam_entry = {
                    "method": method,
                    "full": full,
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                }
                camera_ops.append(cam_entry)
                steps.append({
                    "id": step_id,
                    "kind": "camera",
                    "label": f"Camera: {method}({', '.join(pos[:2])})",
                    **cam_entry,
                })
                continue

            # bind(mob, prop=state, ...)
            if full == "bind" and pos:
                target_var = pos[0]
                if target_var in objects_by_var:
                    objects_by_var[target_var]["bindings"].append({"kwargs": kw, "lineno": lineno})
                reactive_entries.append({
                    "var": target_var,
                    "kind": "bind",
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                steps.append({
                    "id": step_id,
                    "kind": "reactive",
                    "label": f"Bind {target_var}: {', '.join(kw.keys())}",
                    "target": target_var,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # apply_css(root, css)
            if full == "apply_css":
                steps.append({
                    "id": step_id,
                    "kind": "css",
                    "label": f"Apply CSS -> {pos[0] if pos else ''}",
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # Updater helper calls: always_rotate(mob, ...), always_shift(mob, ...), attach_spring(mob, ...), attach_gravity_bounce(mob, ...)
            if full in ("always_rotate", "always_shift", "attach_spring", "detach_spring", "attach_gravity_bounce", "always", "f_always"):
                t_var = pos[0] if pos else ""
                if t_var in objects_by_var:
                    objects_by_var[t_var]["updaters"].append({
                        "kind": full, "args": pos, "kwargs": kw,
                        "lineno": lineno, "end_lineno": end_lineno, "source": src_text,
                    })
                steps.append({
                    "id": step_id,
                    "kind": "updater",
                    "label": f"{full}({t_var})",
                    "target": t_var,
                    "method": full,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

            # Method call on a known mobject variable: mob.<method>(...)
            if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                t_var = call.func.value.id
                method = call.func.attr
                obj = ensure_object(t_var)

                if method == "set_hidden":
                    is_hidden = (pos[0] != "False") if pos else (kw.get("hidden", "True") != "False")
                    if obj is not None:
                        obj["hidden"] = is_hidden
                    steps.append({
                        "id": step_id,
                        "kind": "visibility",
                        "label": f"{'Hide' if is_hidden else 'Show'} {t_var}",
                        "target": t_var,
                        "hidden": is_hidden,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                if method in ("add_vfx", "add_post_process"):
                    for v_arg in call.args:
                        v_info = _parse_vfx_call(v_arg) if isinstance(v_arg, ast.Call) else {"preset": _unparse(v_arg), "call": _unparse(v_arg), "args": [], "kwargs": {}}
                        if v_info:
                            entry = {
                                "id": f"vfx_{lineno}_{len(vfx_entries)}",
                                "var": None,
                                "target": t_var,
                                **v_info,
                                "lineno": lineno,
                                "end_lineno": end_lineno,
                                "source": src_text,
                            }
                            vfx_entries.append(entry)
                            if obj is not None:
                                obj["vfx"].append(entry)
                    steps.append({
                        "id": step_id,
                        "kind": "vfx_add",
                        "label": f"VFX on {t_var}: {', '.join(pos)}",
                        "target": t_var,
                        "args": pos,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                if method in ("remove_vfx", "clear_vfx", "remove_post_process", "clear_post_process"):
                    steps.append({
                        "id": step_id,
                        "kind": "vfx_remove",
                        "label": f"{t_var}.{method}({', '.join(pos)})",
                        "target": t_var,
                        "method": method,
                        "args": pos,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                if method in ("add_updater", "remove_updater", "clear_updaters", "suspend_updating", "resume_updating"):
                    if obj is not None:
                        obj["updaters"].append({
                            "kind": method, "args": pos, "kwargs": kw,
                            "lineno": lineno, "end_lineno": end_lineno, "source": src_text,
                        })
                    steps.append({
                        "id": step_id,
                        "kind": "updater",
                        "label": f"{t_var}.{method}(...)",
                        "target": t_var,
                        "method": method,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                if method == "set_material":
                    if obj is not None:
                        obj["material"] = pos[0] if pos else f"PBRMaterial({', '.join(f'{k}={v}' for k, v in kw.items())})"
                    steps.append({
                        "id": step_id,
                        "kind": "material",
                        "label": f"Material on {t_var}",
                        "target": t_var,
                        "args": pos,
                        "kwargs": kw,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                if method in ("add_modifier", "remove_modifier"):
                    if obj is not None and method == "add_modifier":
                        obj["modifiers"].append({"args": pos, "lineno": lineno, "source": src_text})
                    steps.append({
                        "id": step_id,
                        "kind": "modifier",
                        "label": f"{t_var}.{method}({', '.join(pos)})",
                        "target": t_var,
                        "method": method,
                        "args": pos,
                        "lineno": lineno,
                        "end_lineno": end_lineno,
                        "source": src_text,
                    })
                    continue

                steps.append({
                    "id": step_id,
                    "kind": "method_call",
                    "label": f"{t_var}.{method}({', '.join(pos[:2])})",
                    "target": t_var,
                    "method": method,
                    "args": pos,
                    "kwargs": kw,
                    "lineno": lineno,
                    "end_lineno": end_lineno,
                    "source": src_text,
                })
                continue

        # 3. Any other statement (for/if/with/try/custom function/pandas/etc.) — preserved untouched!
        first_line = src_text.splitlines()[0].strip() if src_text else ""
        if len(first_line) > 56:
            first_line = first_line[:53] + "..."
        steps.append({
            "id": step_id,
            "kind": "custom_code",
            "label": first_line or type(stmt).__name__,
            "stmt_type": type(stmt).__name__,
            "lineno": lineno,
            "end_lineno": end_lineno,
            "source": src_text,
        })

    # The sounds added so far, var -> {"start", "words", ...}: `voice.at("phrase")` is when the
    # transcript beside the sound has it said, from when the sound starts
    sounds_by_var: dict[str, dict[str, Any]] = {}

    # Helper to evaluate symbolic timing expressions like `self.get_time() + 1.2`, `t_event`, `at=2.5`
    def _eval_time_expr(expr_str: Any, current_t: float, env: dict[str, float]) -> float | None:
        if expr_str is None:
            return None
        if isinstance(expr_str, (int, float)):
            return float(expr_str)
        try:
            return float(expr_str)
        except (TypeError, ValueError):
            pass
        try:
            node = ast.parse(str(expr_str), mode="eval").body
        except SyntaxError:
            return None

        def _ev(n: ast.AST) -> float | None:
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return float(n.value)
            if isinstance(n, ast.Name) and n.id in env:
                return env[n.id]
            word = _word_at_call(n) if isinstance(n, ast.Call) else None
            if word is not None and word["sound_var"] in sounds_by_var:
                snd = sounds_by_var[word["sound_var"]]
                at = _transcript_time(snd.get("words"), word["phrase"], word["occurrence"], word["end"])
                return None if at is None else snd["start"] + at
            if isinstance(n, ast.Call) and _call_name(n) == "self.get_time":
                return current_t
            if isinstance(n, ast.Attribute) and _unparse(n) == "self.time":
                return current_t
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
                v = _ev(n.operand)
                if v is None:
                    return None
                return v if isinstance(n.op, ast.UAdd) else -v
            if isinstance(n, ast.BinOp):
                lv, rv = _ev(n.left), _ev(n.right)
                if lv is None or rv is None:
                    return None
                if isinstance(n.op, ast.Add):
                    return lv + rv
                if isinstance(n.op, ast.Sub):
                    return lv - rv
                if isinstance(n.op, ast.Mult):
                    return lv * rv
                if isinstance(n.op, ast.Div) and abs(rv) > 1e-9:
                    return lv / rv
            return None

        return _ev(node)

    sound_entries: list[dict[str, Any]] = []
    chapter_entries: list[dict[str, Any]] = []

    # Compute cumulative timeline timing for horizontal multi-track display
    cur_t = 0.0
    max_end = 0.0
    time_vars: dict[str, float] = {}
    task_ends: dict[str, float] = {}
    objects_by_var = {o["var"]: o for o in objects if o.get("var")}

    for st in steps:
        if st.get("assign_var") and st.get("assign_expr"):
            val_t = _eval_time_expr(st["assign_expr"], cur_t, time_vars)
            if val_t is not None:
                time_vars[st["assign_var"]] = val_t

        if st["kind"] == "play_bg":
            ev_at = _eval_time_expr(st.get("at"), cur_t, time_vars)
            s_t = max(cur_t, ev_at) if ev_at is not None else cur_t
            raw_rt = st.get("run_time")
            ev_dur = _eval_time_expr(raw_rt, cur_t, time_vars) if raw_rt is not None else None
            if raw_rt is None:
                for a in st.get("animations") or []:
                    a_rt = (a.get("kwargs") or {}).get("run_time")
                    a_dur = _eval_time_expr(a_rt, cur_t, time_vars) if a_rt else None
                    if a_dur is None:
                        a_dur = _animation_run_time(a, objects_by_var)
                    ev_dur = a_dur if ev_dur is None else max(ev_dur, a_dur)
            dur = max(0.05, ev_dur if ev_dur is not None else 1.0)
            st["start_time"] = round(s_t, 3)
            st["duration"] = round(dur, 3)
            st["end_time"] = round(s_t + dur, 3)
            if st.get("task_var"):
                task_ends[st["task_var"]] = s_t + dur
            max_end = max(max_end, s_t + dur)
            continue

        if st["kind"] == "caption":
            ev_at = _eval_time_expr(st.get("at"), cur_t, time_vars)
            s_t = max(cur_t, ev_at) if ev_at is not None else cur_t
            pos_c = st.get("args") or []
            ev_dur = _eval_time_expr((st.get("kwargs") or {}).get("duration", pos_c[1] if len(pos_c) > 1 else 2.0), cur_t, time_vars)
            dur = max(0.05, ev_dur if ev_dur is not None else 2.0)
            st["start_time"] = round(s_t, 3)
            st["duration"] = round(dur, 3)
            st["end_time"] = round(s_t + dur, 3)
            max_end = max(max_end, s_t + dur)
            continue

        if st["kind"] in ("add", "remove") and st.get("at") is not None:
            ev_at = _eval_time_expr(st.get("at"), cur_t, time_vars)
            s_t = max(cur_t, ev_at) if ev_at is not None else cur_t
            st["start_time"] = round(s_t, 3)
            st["duration"] = 0.0
            st["end_time"] = round(s_t, 3)
            max_end = max(max_end, s_t)
            continue

        if st["kind"] == "schedule":
            ev_at = _eval_time_expr(st.get("at"), cur_t, time_vars)
            s_t = max(cur_t, ev_at) if ev_at is not None else cur_t
            st["start_time"] = round(s_t, 3)
            st["duration"] = 0.0
            st["end_time"] = round(s_t, 3)
            if st.get("task_var"):
                task_ends[st["task_var"]] = s_t
            max_end = max(max_end, s_t)
            continue

        if st["kind"] == "audio":
            # A sound plays on its own from here (or from at=/time_offset): the scene's clock
            # does not wait for it
            kw_a = st.get("kwargs") or {}
            ev_at = _eval_time_expr(kw_a.get("at"), cur_t, time_vars)
            offset = _eval_time_expr(kw_a.get("time_offset"), cur_t, time_vars) or 0.0
            s_t = (ev_at if ev_at is not None else cur_t) + offset
            path_node = None
            try:
                call_node = ast.parse(st["source"].strip()).body[0].value
                path_node = call_node.args[0] if call_node.args else _kwarg_node(call_node, "sound_file")
            except Exception:
                pass
            path = _string_literal(path_node)
            info = _sound_info(path) if st.get("method") == "self.add_sound" else _sound_info(None)
            voice_expr = str(kw_a.get("voice", "False"))
            dur = float(info.get("duration") or 0.0)
            st.update({
                "start_time": round(s_t, 3),
                "duration": round(dur, 3),
                "end_time": round(s_t + dur, 3),
                "is_background": True,
                "path": path,
                "voice": voice_expr == "True",
            })
            sounds_by_var[st.get("sound_var") or f"__sound_{st['lineno']}"] = {
                "start": s_t, "voice": voice_expr == "True", **info,
            }
            sound_entries.append({
                "var": st.get("sound_var"),
                "step_id": st["id"],
                "path": path,
                "voice": voice_expr == "True",
                "start_time": round(s_t, 3),
                "lineno": st["lineno"],
                "end_lineno": st["end_lineno"],
                **info,
            })
            continue

        if st["kind"] == "chapter":
            st["start_time"] = st["end_time"] = round(cur_t, 3)
            st["duration"] = 0.0
            chapter_entries.append({
                "title": st.get("title"), "time": round(cur_t, 3), "step_id": st["id"],
                "lineno": st["lineno"], "end_lineno": st["end_lineno"], "form": "mark",
                "editable": bool(st.get("title_is_literal")),
            })
            continue

        if st["kind"] == "subtitles":
            st["start_time"] = st["end_time"] = round(cur_t, 3)
            st["duration"] = 0.0
            continue

        st["start_time"] = round(cur_t, 3)
        dur = 0.0
        if st.get("name") and st["kind"] in ("play", "wait"):
            chapter_entries.append({
                "title": _string_literal_text(st["name"]), "time": round(cur_t, 3), "step_id": st["id"],
                "lineno": st["lineno"], "end_lineno": st["end_lineno"], "form": "name", "editable": False,
            })
        if st["kind"] == "word_sync":
            # Until the word is said: in the named sound, or for wait_for_word in the first voice
            # that says it from now on
            candidates = [st["sound_var"]] if st.get("sound_var") else [
                v for v, snd in sounds_by_var.items() if snd.get("words") and snd.get("voice")
            ]
            target_t = None
            for v in candidates:
                snd = sounds_by_var.get(v)
                if not snd:
                    continue
                after = 0.0 if st.get("form") == "wait_until" else max(cur_t - snd["start"], 0.0)
                at = _transcript_time(snd.get("words"), st["phrase"], st.get("occurrence"), st.get("end"), after)
                if at is not None:
                    target_t = snd["start"] + at
                    st["resolved_sound_var"] = v
                    break
            st["resolved_time"] = None if target_t is None else round(target_t, 3)
            st["unresolved"] = target_t is None
            dur = max(0.0, target_t - cur_t) if target_t is not None else 0.0
            st["duration"] = round(dur, 3)
            cur_t += dur
            st["end_time"] = round(cur_t, 3)
            max_end = max(max_end, cur_t)
            continue
        if st["kind"] == "wait" and st.get("until") is not None:
            ev_until = _eval_time_expr(st.get("until"), cur_t, time_vars)
            dur = max(0.0, ev_until - cur_t) if ev_until is not None else 0.0
            st["duration"] = round(dur, 3)
            cur_t += dur
            st["end_time"] = round(cur_t, 3)
            max_end = max(max_end, cur_t)
            continue
        if st["kind"] == "play":
            raw_rt = st.get("run_time")
            ev_dur = _eval_time_expr(raw_rt, cur_t, time_vars) if raw_rt is not None else None
            if raw_rt is None and not st.get("brand_card"):
                # The play lasts as long as its longest animation: each one's own run_time,
                # else its class's default (TransformMatchingStrings is 2s, FadeIn 1s)
                longest = None
                for a in st.get("animations") or []:
                    if a.get("animation") in ("BrandIntro", "BrandOutro"):
                        longest = None
                        break
                    a_rt = (a.get("kwargs") or {}).get("run_time")
                    a_dur = _eval_time_expr(a_rt, cur_t, time_vars) if a_rt else None
                    if a_dur is None:
                        a_dur = _animation_run_time(a, objects_by_var)
                    longest = a_dur if longest is None else max(longest, a_dur)
                ev_dur = longest
            if ev_dur is not None:
                dur = max(0.05, ev_dur)
            else:
                # BrandIntro / BrandOutro (via self.play_intro/play_outro or self.play(BrandIntro()))
                brand_which = st.get("brand_card")
                brand_kw = st.get("kwargs") or {}
                if brand_which is None:
                    for a in st.get("animations") or []:
                        if a.get("animation") in ("BrandIntro", "BrandOutro"):
                            brand_which = "intro" if a["animation"] == "BrandIntro" else "outro"
                            brand_kw = a.get("kwargs") or {}
                            break
                if brand_which is not None:
                    defaults = (
                        {"fade_in": 0.8, "hold": 1.5, "fade_out": 0.8}
                        if brand_which == "intro"
                        else {"fade_in": 0.8, "hold": 3.0, "fade_out": 0.0}
                    )
                    spec = {}
                    try:
                        from datacut.brand import Brand
                        b = Brand.current()
                        spec = dict((b.intro if brand_which == "intro" else b.outro) or {})
                    except Exception:
                        spec = {}
                    total_b = 0.0
                    for k_name, d_val in defaults.items():
                        v = _eval_time_expr(brand_kw.get(k_name), cur_t, time_vars)
                        if v is None:
                            raw_s = spec.get(k_name, d_val)
                            v = float(raw_s) if raw_s is not None else 0.0
                        total_b += max(0.0, float(v))
                    dur = max(0.1, total_b)
                else:
                    dur = 1.0
        elif st["kind"] == "wait":
            ev_dur = _eval_time_expr(st.get("duration", 1.0), cur_t, time_vars)
            dur = max(0.05, ev_dur if ev_dur is not None else 1.0)
        elif st["kind"] == "method_call" and st.get("method") == "wait" and st.get("target") in task_ends:
            # e.g. `spin.wait()` waits until the background task finishes!
            dur = max(0.0, task_ends[st["target"]] - cur_t)
            st["kind"] = "wait"
            st["label"] = f"{st['target']}.wait() ({dur:.1f}s)"
        st["duration"] = round(dur, 3)
        cur_t += dur
        st["end_time"] = round(cur_t, 3)
        max_end = max(max_end, cur_t)

    # Sync each object's `create` clip start_time with its actual entry time on screen
    first_entry_time: dict[str, float] = {}
    for st in steps:
        k = st.get("kind")
        if k == "schedule":
            t_var = st.get("target")
            src_s = st.get("source", "")
            if t_var and t_var not in first_entry_time and "self.add(" in src_s:
                first_entry_time[t_var] = st.get("start_time", 0.0)
        elif k == "add":
            for t_var in st.get("targets") or []:
                if t_var not in first_entry_time:
                    first_entry_time[t_var] = st.get("start_time", 0.0)
        elif k in ("play", "play_bg"):
            for a in st.get("animations") or []:
                for t_var in (a.get("target"), a.get("enters")):
                    if t_var and t_var not in first_entry_time:
                        first_entry_time[t_var] = st.get("start_time", 0.0)

    for st in steps:
        if st.get("kind") in ("create", "custom_code", "reactive"):
            t_var = st.get("target") or st.get("assign_var")
            if t_var and t_var in first_entry_time:
                st["start_time"] = first_entry_time[t_var]
                st["end_time"] = first_entry_time[t_var]

    custom_rate_funcs: list[str] = []
    for node in list(tree.body) + (list(construct_fn.body) if construct_fn else []):
        if isinstance(node, ast.FunctionDef) and len(node.args.args) == 1 and not node.name.startswith("_"):
            if node.name not in custom_rate_funcs:
                custom_rate_funcs.append(node.name)

    return {
        "ok": True,
        "scenes": scenes,
        "active_scene": active_scene_name,
        "construct_lineno": construct_fn.lineno if construct_fn else None,
        "construct_end_lineno": (construct_fn.end_lineno or construct_fn.lineno) if construct_fn else None,
        "objects": objects,
        "steps": steps,
        "vfx": vfx_entries,
        "reactive": reactive_entries,
        "camera": camera_ops,
        "imports": imports,
        "custom_rate_funcs": custom_rate_funcs,
        "line_count": len(lines),
        "total_duration": round(max(cur_t, max_end, 1.0), 3),
        "sounds": sound_entries,
        "chapters": chapter_entries,
    }


# ---------------------------------------------------------------------------
# Surgical, Source-Preserving Code Patcher
# ---------------------------------------------------------------------------

def _ensure_construct_indent_and_insert_line(
    lines: list[str],
    tree: ast.Module,
    scene_name: str | None,
    after_lineno: int | None = None,
) -> tuple[int, str]:
    """Return (0-based insertion index in `lines`, indent_str) inside construct()."""
    scene_cls, construct_fn = _find_construct_node(tree, scene_name)
    if construct_fn is None:
        return len(lines), "        "
    if construct_fn.body:
        first_stmt = construct_fn.body[0]
        indent = _get_indent(lines, first_stmt.lineno) or (_get_indent(lines, construct_fn.lineno) + "    ")
        if after_lineno is not None:
            # Clamp inside construct body
            clamped = max(construct_fn.lineno, min(after_lineno, construct_fn.end_lineno or construct_fn.lineno))
            return clamped, indent
        last_end = construct_fn.body[-1].end_lineno or construct_fn.body[-1].lineno
        return last_end, indent
    indent = _get_indent(lines, construct_fn.lineno) + "    "
    return construct_fn.lineno, indent


def _indent_block(code: str, indent: str) -> list[str]:
    out = []
    for ln in code.splitlines():
        out.append((indent + ln) if ln.strip() else "")
    return out


def _unique_var_name(base: str, existing: set[str]) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", base).lower().strip("_") or "mob"
    if clean[0].isdigit():
        clean = "m_" + clean
    if clean not in existing:
        return clean
    n = 2
    while f"{clean}_{n}" in existing:
        n += 1
    return f"{clean}_{n}"


def _resolve_arg_tokens(args: list[str], selected: str | None, scene_vars) -> list[str]:
    """
    The catalog's stand-ins in an argument made concrete: `{selected}` the mobject acted on,
    `{other}` a second one, the scene's latest other mobject (else a copy of the first, moved
    aside). `scene_vars` is called only when an argument needs it.
    """
    if not any("{selected}" in str(a) or "{other}" in str(a) for a in args):
        return list(args)
    names = [v for v in scene_vars() if v and v != selected]
    sel = selected or (names[-1] if names else "Square()")
    other = next((v for v in reversed(names) if v != sel), None) or f"{sel}.copy().shift(RIGHT * 2)"
    return [str(a).replace("{selected}", sel).replace("{other}", other) for a in args]


def _format_call(name: str, pos_args: list[str], kw_args: dict[str, str]) -> str:
    parts = [a for a in pos_args if a != ""]
    for k, v in kw_args.items():
        if v is not None and v != "":
            parts.append(f"{k}={v}")
    return f"{name}({', '.join(parts)})"


def _find_assign_at(construct_fn: Any, lineno: int, var: str) -> ast.Assign | None:
    """The `var = ...` statement of construct() starting on `lineno`."""
    if construct_fn is None:
        return None
    for st in construct_fn.body:
        if (
            isinstance(st, ast.Assign)
            and st.lineno == lineno
            and any(isinstance(t, ast.Name) and t.id == var for t in st.targets)
        ):
            return st
    return None


def _char_col(line: str, byte_col: int) -> int:
    """An AST column, counted in UTF-8 bytes, as a str index."""
    return len(line.encode("utf-8")[:byte_col].decode("utf-8", errors="ignore"))


def _replace_node_text(lines: list[str], lineno: int, end_lineno: int, node: ast.AST, text: str) -> list[str]:
    """Lines with `node`'s source, inside statement lines lineno..end_lineno, replaced by `text`."""
    block = lines[lineno - 1:end_lineno]
    joined = "\n".join(block)

    def offset(ln: int, col: int) -> int:
        rel = ln - lineno
        return sum(len(block[i]) + 1 for i in range(rel)) + _char_col(block[rel], col)

    a = offset(node.lineno, node.col_offset)
    b = offset(node.end_lineno or node.lineno, node.end_col_offset or 0)
    joined = joined[:a] + text + joined[b:]
    return lines[:lineno - 1] + joined.split("\n") + lines[end_lineno:]


def _statement_at(construct_fn: Any, lineno: int) -> ast.stmt | None:
    """The statement of construct() that starts on `lineno`"""
    for stmt in (construct_fn.body if construct_fn is not None else []):
        if stmt.lineno == lineno:
            return stmt
    return None


# The options of add_subtitles the Visual Editor offers, and how each is written
_SUBTITLE_OPTIONS = (
    "highlight_color", "edge", "background_opacity", "background_color", "upcoming_opacity", "outline_width",
    "spoken_opacity", "max_chars", "buff",
)


def _set_subtitles(lines: list[str], construct_fn: Any, indent: str, op: dict[str, Any]) -> list[str] | str:
    """
    Turns the scene's subtitles on or off: op["srt"] for self.enable_subtitles() (an .srt beside
    the movie), op["on_screen"] for self.add_subtitles(...) (drawn in the video, the word being
    said lit up), with op["options"], {name: python source}, for add_subtitles; font_size goes
    into its text_config. A call there already is rewritten in place, keeping options it has
    that are not offered here; a new one goes right after the last voice added, else first.
    """
    body = list(construct_fn.body)
    found: dict[str, ast.stmt] = {}
    last_voice_end = None
    for stmt in body:
        call = stmt.value if isinstance(stmt, (ast.Expr, ast.Assign)) and isinstance(getattr(stmt, "value", None), ast.Call) else None
        if call is None:
            continue
        name = _call_name(call)
        if name in ("self.enable_subtitles", "self.add_subtitles") and isinstance(stmt, ast.Expr):
            found.setdefault(name, stmt)
        if name == "self.add_sound":
            voice = _kwarg_node(call, "voice")
            if isinstance(voice, ast.Constant) and voice.value is True:
                last_voice_end = stmt.end_lineno or stmt.lineno

    def add_subtitles_call(existing: ast.Call | None) -> str:
        options = {k: v for k, v in (op.get("options") or {}).items() if v not in (None, "")}
        parts: list[str] = []
        kept: dict[str, str] = {}
        if existing is not None:
            for kw in existing.keywords:
                if kw.arg and kw.arg not in _SUBTITLE_OPTIONS and kw.arg not in ("text_config", "font_size"):
                    kept[kw.arg] = _unparse(kw.value)
            parts += [_unparse(a) for a in existing.args]
        font_size = options.pop("font_size", None)
        text_config = None
        if existing is not None and _kwarg_node(existing, "text_config") is not None:
            text_config = _unparse(_kwarg_node(existing, "text_config"))
        if font_size is not None:
            text_config = f"dict(font_size={font_size})"
        for key in _SUBTITLE_OPTIONS:
            if key in options:
                parts.append(f"{key}={options[key]}")
        if text_config:
            parts.append(f"text_config={text_config}")
        parts += [f"{k}={v}" for k, v in kept.items()]
        return f"self.add_subtitles({', '.join(parts)})"

    # Edits from the bottom up, so earlier line numbers stay right
    edits: list[tuple[int, int, list[str]]] = []
    inserts: list[str] = []
    for name, want in (("self.enable_subtitles", bool(op.get("srt"))), ("self.add_subtitles", bool(op.get("on_screen")))):
        stmt = found.get(name)
        if stmt is not None and not want:
            edits.append((stmt.lineno, stmt.end_lineno or stmt.lineno, []))
        elif stmt is not None and want and name == "self.add_subtitles":
            ind = _get_indent(lines, stmt.lineno)
            edits.append((stmt.lineno, stmt.end_lineno or stmt.lineno, [ind + add_subtitles_call(stmt.value)]))
        elif stmt is None and want:
            inserts.append("self.enable_subtitles()" if name == "self.enable_subtitles" else add_subtitles_call(None))
    out = list(lines)
    for lo, hi, repl in sorted(edits, reverse=True):
        out = out[:lo - 1] + repl + out[hi:]
    if inserts:
        at = last_voice_end if last_voice_end is not None else construct_fn.lineno
        # Lines removed above the insertion point move it up
        at -= sum((hi - lo + 1) - len(repl) for lo, hi, repl in edits if hi <= at)
        out = out[:at] + [(indent or "        ") + code for code in inserts] + out[at:]
    try:
        ast.parse("\n".join(out))
    except SyntaxError:
        # construct() left with nothing in it
        out.insert(construct_fn.lineno, (indent or "        ") + "pass")
    return out


def _sync_to_word(lines: list[str], construct_fn: Any, existing_vars: set[str], op: dict[str, Any]) -> list[str] | str:
    """
    Makes the step on op["lineno"] start when the narration says op["phrase"]:

    - a step that waits for a word already waits for this one instead;
    - a step that starts at a time of its own (play_background, add, remove with at=, or
      schedule) gets `at=voice.at("phrase")`;
    - any other step is preceded by `self.wait_until(voice.at("phrase"))`, which replaces a
      wait for a word right before it.

    The sound is op["sound_var"], or the one added on op["sound_lineno"], which is given a
    name (and voice=True) where it has none. Hands back the new lines, or why it cannot.
    """
    phrase = str(op.get("phrase") or "").strip()
    if not phrase:
        return "Choose the words to wait for."
    occurrence = int(op.get("occurrence") or 1)
    end = bool(op.get("end"))
    stmt = _statement_at(construct_fn, int(op["lineno"]))
    if stmt is None:
        return "No step starts on that line."

    sound_var = str(op.get("sound_var") or "").strip()
    sound_stmt = _statement_at(construct_fn, int(op["sound_lineno"])) if op.get("sound_lineno") else None
    if sound_stmt is not None and sound_stmt.lineno >= stmt.lineno:
        return "That step comes before the sound is added: move the sound up first."
    out = list(lines)
    if not sound_var:
        if sound_stmt is None:
            return "Which sound? Add the narration with self.add_sound(..., voice=True) first."
        if isinstance(sound_stmt, ast.Assign) and isinstance(sound_stmt.targets[0], ast.Name):
            sound_var = sound_stmt.targets[0].id
        elif isinstance(sound_stmt, ast.Expr) and isinstance(sound_stmt.value, ast.Call):
            # self.add_sound("x.wav") -> voice = self.add_sound("x.wav", voice=True), in place
            sound_var = _unique_var_name("voice", existing_vars)
            call = sound_stmt.value
            if _kwarg_node(call, "voice") is None and _call_name(call) == "self.add_sound":
                end_ln = (call.end_lineno or call.lineno) - 1
                end_col = _char_col(out[end_ln], call.end_col_offset or 0) - 1  # the closing paren
                sep = ", " if call.args or call.keywords else ""
                out[end_ln] = out[end_ln][:end_col] + sep + "voice=True" + out[end_ln][end_col:]
            start_ln = sound_stmt.lineno - 1
            start_col = _char_col(out[start_ln], sound_stmt.col_offset)
            out[start_ln] = out[start_ln][:start_col] + f"{sound_var} = " + out[start_ln][start_col:]
        else:
            return "That line does not add a sound."

    args = [json.dumps(phrase, ensure_ascii=False)]
    if occurrence != 1:
        args.append(f"occurrence={occurrence}")
    if end:
        args.append("end=True")
    at_expr = f"{sound_var}.at({', '.join(args)})"

    call = stmt.value if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) else (
        stmt.value if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call) else None
    )
    lo, hi = stmt.lineno, stmt.end_lineno or stmt.lineno

    def replace(node: ast.AST, text: str) -> list[str]:
        return _replace_node_text(out, lo, hi, node, text)

    if call is not None:
        name = _call_name(call)
        word = _parse_word_sync(call, name)
        if word is not None:
            if word["form"] == "wait_until":
                arg = call.args[0] if call.args else _kwarg_node(call, "time")
                return replace(arg, at_expr)
            return replace(call, f"self.wait_until({at_expr})")
        if name == "self.schedule":
            node = call.args[0] if call.args else _kwarg_node(call, "time")
            if node is not None:
                return replace(node, at_expr)
        if name in ("self.play_background", "self.add", "self.remove", "self.add_sound", "self.add_sfx"):
            node = _kwarg_node(call, "at")
            if node is not None:
                return replace(node, at_expr)
            if name == "self.play_background":
                end_ln = (call.end_lineno or call.lineno) - 1
                end_col = _char_col(out[end_ln], call.end_col_offset or 0) - 1
                sep = ", " if call.args or call.keywords else ""
                out[end_ln] = out[end_ln][:end_col] + sep + f"at={at_expr}" + out[end_ln][end_col:]
                return out

    # Anything else waits for the word first, replacing a wait for a word just before it
    indent = _get_indent(out, lo)
    body = construct_fn.body
    prev = None
    for i, s in enumerate(body):
        if s is stmt and i > 0:
            prev = body[i - 1]
    if (
        prev is not None
        and isinstance(prev, ast.Expr)
        and isinstance(prev.value, ast.Call)
        and _parse_word_sync(prev.value, _call_name(prev.value)) is not None
        and (prev.end_lineno or prev.lineno) == lo - 1
    ):
        return _replace_node_text(out, prev.lineno, prev.end_lineno or prev.lineno, prev.value, f"self.wait_until({at_expr})")
    return out[:lo - 1] + [f"{indent}self.wait_until({at_expr})"] + out[lo - 1:]


def _definition_end(construct_fn: Any, var: str) -> int | None:
    """Last line of `var`'s definition in construct() and the setup calls right after it."""
    for idx_b, st in enumerate(construct_fn.body):
        if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var for t in st.targets):
            end = st.end_lineno or st.lineno
            for nxt in construct_fn.body[idx_b + 1:]:
                if (
                    isinstance(nxt, ast.Expr)
                    and isinstance(nxt.value, ast.Call)
                    and isinstance(nxt.value.func, ast.Attribute)
                    and isinstance(nxt.value.func.value, ast.Name)
                    and nxt.value.func.value.id == var
                ):
                    end = nxt.end_lineno or nxt.lineno
                else:
                    break
            return end
    return None


def apply_visual_operation(source: str, op: dict[str, Any]) -> dict[str, Any]:
    """Apply a surgical visual-editor edit to `source` without disturbing unrelated code.

    Validates the resulting Python with `ast.parse` before returning.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"ok": False, "error": f"Cannot apply visual edit: SyntaxError on line {exc.lineno}: {exc.msg}"}

    lines = source.splitlines()
    had_trailing_nl = source.endswith("\n")
    scene_name = op.get("scene_name")
    kind = op.get("op", "")

    scene_cls, construct_fn = _find_construct_node(tree, scene_name)
    if construct_fn is None and kind != "create_scene":
        return {"ok": False, "error": "No Scene with construct(self) found in this file."}

    def scene_object_vars() -> list[str]:
        model = parsed_now or parse_scene_visual_model(source, scene_name)
        return [o.get("var") for o in (model.get("objects") or []) if not o.get("is_external")]

    existing_vars = set()
    if construct_fn is not None:
        for st in construct_fn.body:
            if isinstance(st, ast.Assign):
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        existing_vars.add(t.id)

    after_lineno = op.get("after_lineno")
    insert_at_time = op.get("insert_at_time")
    continuous = op.get("continuous", True)
    parsed_now: dict[str, Any] | None = None
    t_req: float | None = None
    blocking_dur: float = 0.0
    in_middle_of_blocking: bool = False
    # The scene's clock where the insertion lands, which may be short of t_req in the middle of
    # a play or wait
    insert_clock: float = 0.0

    if construct_fn is not None:
        parsed_now = parse_scene_visual_model(source, scene_name)
        cur_steps = parsed_now.get("steps") or []
        # Always compute blocking clock so ensure_end_time computes the true delta, never an absolute time
        blocking_dur = 0.0
        for st in cur_steps:
            if not st.get("is_background"):
                blocking_dur = max(blocking_dur, float(st.get("end_time") or 0.0))

    if after_lineno is None and insert_at_time is not None and construct_fn is not None:
        try:
            t_req = round(max(0.0, float(insert_at_time)), 2)
        except (TypeError, ValueError):
            t_req = None
        if t_req is not None:
            cur_steps = (parsed_now or {}).get("steps") or []
            if t_req <= 0.01:
                after_lineno = construct_fn.lineno
            else:
                # Find the last line where the blocking scene clock is <= t_req
                chosen_line = construct_fn.lineno
                for st in cur_steps:
                    if st.get("is_background"):
                        continue
                    s0 = float(st.get("start_time") or 0.0)
                    s1 = float(st.get("end_time") or s0)
                    if s1 <= t_req + 0.02:
                        chosen_line = int(st["end_lineno"])
                        insert_clock = s1
                    elif s0 < t_req < s1:
                        in_middle_of_blocking = True
                        break
                    else:
                        break
                after_lineno = chosen_line

    insert_idx, indent = _ensure_construct_indent_and_insert_line(lines, tree, scene_name, after_lineno)

    # Never insert an operation referencing any mobject (`target`, `source`, `src`, `dst`, etc.)
    # before the lines that define and immediately configure those mobjects!
    # Supports both top-level names (`gear`) and indexed submobjects (`eq[0][2]`).
    ref_vars: list[str] = []
    for key in ("target", "target_mob", "target_var", "source", "source_var", "src", "dst", "other", "parent_axis"):
        v = op.get(key)
        if v and v != "self.frame":
            root_v = re.split(r"[\[\.]", str(v), maxsplit=1)[0].strip()
            if root_v and root_v not in ref_vars:
                ref_vars.append(root_v)
    for v in (op.get("targets") or []):
        if v and v != "self.frame":
            root_v = re.split(r"[\[\.]", str(v), maxsplit=1)[0].strip()
            if root_v and root_v not in ref_vars:
                ref_vars.append(root_v)
    if kind == "add_updater" and op.get("code"):
        for tok in re.findall(r"\b([A-Za-z_]\w*)\b", str(op["code"])):
            if tok in existing_vars and tok not in ref_vars:
                ref_vars.append(tok)
    if kind == "add_reactive_bind" and op.get("expr"):
        for tok in re.findall(r"\b([A-Za-z_]\w*)\b", str(op["expr"])):
            if tok in existing_vars and tok not in ref_vars:
                ref_vars.append(tok)

    if ref_vars and construct_fn is not None:
        max_def_end: int | None = None
        for idx_b, st in enumerate(construct_fn.body):
            if isinstance(st, ast.Assign):
                assigned = [t.id for t in st.targets if isinstance(t, ast.Name) and t.id in ref_vars]
                if assigned:
                    end_l = st.end_lineno or st.lineno
                    # Also stay after immediate chained setup calls (`var.move_to(...)`, `var.scale(...)`, etc.)
                    for nxt in construct_fn.body[idx_b + 1:]:
                        if (
                            isinstance(nxt, ast.Expr)
                            and isinstance(nxt.value, ast.Call)
                            and isinstance(nxt.value.func, ast.Attribute)
                            and isinstance(nxt.value.func.value, ast.Name)
                            and nxt.value.func.value.id in assigned
                        ):
                            end_l = nxt.end_lineno or nxt.lineno
                        else:
                            break
                    if max_def_end is None or end_l > max_def_end:
                        max_def_end = end_l
        if max_def_end is not None:
            # For object-attached setup (updaters, bindings, modifiers), insert right after the
            # object's creation block when Insert = End (so it doesn't land after FadeOut)
            if kind in ("add_updater", "add_reactive_bind", "add_modifier") and after_lineno is None and insert_at_time is None:
                insert_idx = max_def_end
                after_lineno = max_def_end
            elif insert_idx < max_def_end:
                insert_idx = max_def_end
                if after_lineno is not None and after_lineno < max_def_end:
                    after_lineno = max_def_end

    # Replace single `pass` placeholder when inserting into an empty construct()
    replace_pass = False
    if (
        construct_fn is not None
        and len(construct_fn.body) == 1
        and isinstance(construct_fn.body[0], ast.Pass)
        and after_lineno is None
    ):
        replace_pass = True
        pass_idx = construct_fn.body[0].lineno - 1

    # Optional auto-import when inserting a custom class defined in another project module
    import_from = op.get("import_from")
    import_name = op.get("import_name")
    auto_import_stmt: str | None = None
    if import_from and import_name:
        already_imported = False
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == import_from:
                if any(alias.name in (import_name, "*") for alias in node.names):
                    already_imported = True
                    break
        if not already_imported:
            auto_import_stmt = f"from {import_from} import {import_name}"

    def commit_insert(code_lines: list[str], ensure_end_time: float | None = None) -> list[str]:
        indented = _indent_block("\n".join(code_lines), indent)
        if replace_pass:
            out = lines[:pass_idx] + indented + lines[pass_idx + 1:]
        else:
            out = lines[:insert_idx] + indented + lines[insert_idx:]
        if ensure_end_time is not None and construct_fn is not None and ensure_end_time > blocking_dur + 0.05:
            extra_wait = round(ensure_end_time - blocking_dur, 2)
            # Append self.wait(extra_wait) at the end of construct() so background/scheduled tasks finish
            end_delta = len(out) - len(lines)
            end_idx = (construct_fn.end_lineno or construct_fn.lineno) + end_delta
            out = out[:end_idx] + _indent_block(f"self.wait({extra_wait})", indent) + out[end_idx:]
        if auto_import_stmt:
            # Insert right after the last top-level import statement (or at line 0)
            imp_idx = 0
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imp_idx = max(imp_idx, node.end_lineno or node.lineno)
            out = out[:imp_idx] + [auto_import_stmt] + out[imp_idx:]
        return out

    collection_vars: set[str] = set()
    for st in construct_fn.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            if isinstance(st.value, (ast.List, ast.Tuple, ast.ListComp)):
                collection_vars.add(st.targets[0].id)

    def _mob_expr(t: str) -> str:
        if t in collection_vars:
            return f"Group(*{t})"
        return t

    new_lines: list[str]

    if kind == "add_object":
        cls_name = op["class_name"]
        # A classmethod the object is built with instead of calling the class, as
        # LineChart.from_data(...) from a data file dropped on the canvas
        via = str(op.get("via") or "").strip()
        if via and not re.fullmatch(r"[A-Za-z_]\w*", via):
            return {"ok": False, "error": f"Invalid constructor method: {via!r}"}
        var = op.get("var") or _unique_var_name(op.get("var_hint") or cls_name, existing_vars)
        pos_args = _resolve_arg_tokens(list(op.get("args") or []), op.get("selected"), scene_object_vars)
        kw_args = dict(op.get("kwargs") or {})
        parent_axis = str(op.get("parent_axis") or "").strip()
        parent_axis_cls = str(op.get("parent_axis_class") or "").strip()
        graph_expr = str(op.get("graph_expr") or "").strip()
        graph_range = str(op.get("graph_range") or "").strip()
        if parent_axis and cls_name in ("FunctionGraph", "ParametricCurve", "ImplicitFunction"):
            if cls_name == "FunctionGraph":
                if parent_axis_cls == "ThreeDAxes":
                    expr = graph_expr or "np.sin(u) * np.cos(v)"
                    fn_arg = expr if expr.startswith("lambda") else f"lambda u, v: {expr}"
                    g_kw = {"color": kw_args.get("color", "BLUE")}
                    ctor = _format_call(f"{parent_axis}.get_graph", [fn_arg], g_kw)
                else:
                    expr = graph_expr or "np.sin(x)"
                    fn_arg = expr if expr.startswith("lambda") else f"lambda x: {expr}"
                    g_kw = {"color": kw_args.get("color", "BLUE")}
                    if graph_range:
                        g_kw["x_range"] = graph_range
                    ctor = _format_call(f"{parent_axis}.get_graph", [fn_arg], g_kw)
            elif cls_name == "ParametricCurve":
                expr = graph_expr or "[np.cos(t), np.sin(t), 0]"
                fn_arg = expr if expr.startswith("lambda") else f"lambda t: {expr}"
                g_kw = {
                    "t_range": graph_range or "[0, TAU, 0.05]",
                    "color": kw_args.get("color", "YELLOW"),
                }
                ctor = _format_call(f"{parent_axis}.get_parametric_curve", [fn_arg], g_kw)
            else:
                expr = graph_expr or "x**2 + y**2 - 4"
                fn_arg = expr if expr.startswith("lambda") else f"lambda x, y: {expr}"
                g_kw = {"color": kw_args.get("color", "GREEN")}
                ctor = f"{_format_call('ImplicitFunction', [fn_arg], g_kw)}.move_to({parent_axis}.c2p(0, 0))"
        else:
            ctor = _format_call(f"{cls_name}.{via}" if via else cls_name, pos_args, kw_args)
            position = op.get("position")
            if position and len(position) >= 2 and cls_name not in _LIGHT_NAMES and cls_name not in _REACTIVE_NAMES:
                px = round(float(position[0]), 2)
                py = round(float(position[1]), 2)
                pz = round(float(position[2]), 2) if len(position) > 2 else 0.0
                if abs(px) > 1e-3 or abs(py) > 1e-3 or abs(pz) > 1e-3:
                    ctor = f"{ctor}.move_to([{px}, {py}, {pz}])"
        code_lines = [f"{var} = {ctor}"]
        add_mode = op.get("add_mode", "add")  # "add" | "fade_in" | "show_creation" | "write" | "none"
        # Safe compatibility fallback: lights/reactive/non-VMobjects (built-in or custom) cannot use VMobject-only animations
        is_custom_non_vmob = op.get("is_vmobject") is False
        if cls_name in _REACTIVE_NAMES:
            add_mode = "none"
        elif cls_name in _LIGHT_NAMES and add_mode in ("fade_in", "show_creation", "write"):
            add_mode = "add"
        elif (cls_name in _NON_VMOBJECT_NAMES or is_custom_non_vmob) and add_mode in ("show_creation", "write"):
            add_mode = "fade_in"
        use_bg = bool(continuous and t_req is not None and t_req > 0.01)
        ensure_t: float | None = None
        if use_bg:
            if add_mode == "add":
                code_lines.append(f"self.add({var}, at={t_req})")
                ensure_t = t_req + 0.1
            elif add_mode == "fade_in":
                code_lines.append(f"self.play_background(FadeIn({var}), at={t_req})")
                ensure_t = t_req + 1.0
            elif add_mode == "show_creation":
                code_lines.append(f"self.play_background(ShowCreation({var}), at={t_req})")
                ensure_t = t_req + 1.0
            elif add_mode == "write":
                code_lines.append(f"self.play_background(Write({var}), at={t_req})")
                ensure_t = t_req + 1.0
        else:
            # At the end of construct() (no explicit insertion point), play_background would never execute,
            # so always emit a blocking self.play(...) unless explicitly anchored earlier in the scene.
            allow_bg_here = bool(op.get("background")) and (after_lineno is not None or t_req is not None)
            if add_mode == "add":
                code_lines.append(f"self.add({var})")
            elif add_mode == "fade_in":
                code_lines.append(f"self.play_background(FadeIn({var}))" if allow_bg_here else f"self.play(FadeIn({var}))")
            elif add_mode == "show_creation":
                code_lines.append(f"self.play_background(ShowCreation({var}))" if allow_bg_here else f"self.play(ShowCreation({var}))")
            elif add_mode == "write":
                code_lines.append(f"self.play_background(Write({var}))" if allow_bg_here else f"self.play(Write({var}))")
        new_lines = commit_insert(code_lines, ensure_end_time=ensure_t)

    elif kind == "set_object_position":
        raw_target = op["target"]
        target = _mob_expr(raw_target)
        match_targets = {raw_target, target}
        pos = op["position"]
        px = round(float(pos[0]), 2)
        py = round(float(pos[1]), 2)
        pz = round(float(pos[2]), 2) if len(pos) > 2 else 0.0
        _POS_METHODS = {
            "move_to", "to_edge", "to_corner", "next_to", "align_to",
            "shift", "center", "set_x", "set_y", "set_z",
        }
        # Compute upper & lower line bounds of the current instantaneous block (between blocking play/wait)
        block_start_lineno = construct_fn.lineno
        block_end_lineno = construct_fn.end_lineno or construct_fn.lineno
        if after_lineno is not None:
            for st in construct_fn.body:
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    fn = _call_name(st.value)
                    if fn in ("self.play", "self.play_async", "self.wait", "self.wait_async", "self.wait_until"):
                        if (st.end_lineno or st.lineno) <= after_lineno:
                            block_start_lineno = st.end_lineno or st.lineno
                        elif st.lineno > after_lineno:
                            block_end_lineno = st.lineno - 1
                            break

        # 1. Find all standalone positioning calls on `target` in this instantaneous block
        pos_stmts = []
        for st in construct_fn.body:
            if st.lineno <= block_start_lineno or st.lineno > block_end_lineno:
                continue
            if (
                isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Attribute)
                and _unparse(st.value.func.value) in match_targets
                and st.value.func.attr in _POS_METHODS
            ):
                pos_stmts.append(st)

        updated_in_place = False
        if pos_stmts:
            # Replace the last positioning call with `target.move_to([...])` and drop earlier ones in the same block
            last_st = pos_stmts[-1]
            edits_list: list[tuple[int, int, list[str]]] = []
            for st in pos_stmts[:-1]:
                edits_list.append((st.lineno, st.end_lineno or st.lineno, []))
            li = _get_indent(lines, last_st.lineno)
            edits_list.append((last_st.lineno, last_st.end_lineno or last_st.lineno, [f"{li}{target}.move_to([{px}, {py}, {pz}])"]))
            edits_list.sort(key=lambda item: item[0], reverse=True)
            new_lines = list(lines)
            for lo, hi, repl_lines in edits_list:
                new_lines = new_lines[:lo - 1] + repl_lines + new_lines[hi:]
            updated_in_place = True

        # 2. Or replace a chained positioning call on `target = Ctor(...).to_edge(...)` / `.move_to(...)`
        if not updated_in_place:
            for st in reversed(construct_fn.body):
                if st.lineno <= block_start_lineno or st.lineno > block_end_lineno:
                    continue
                if (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                    and st.targets[0].id == target
                    and isinstance(st.value, ast.Call)
                    and isinstance(st.value.func, ast.Attribute)
                    and st.value.func.attr in _POS_METHODS
                ):
                    st.value.func.attr = "move_to"
                    st.value.args = [ast.parse(f"[{px}, {py}, {pz}]", mode="eval").body]
                    st.value.keywords = []
                    li = _get_indent(lines, st.lineno)
                    new_lines = lines[:st.lineno - 1] + [f"{li}{ast.unparse(st)}"] + lines[(st.end_lineno or st.lineno):]
                    updated_in_place = True
                    break
        if not updated_in_place:
            new_lines = commit_insert([f"{target}.move_to([{px}, {py}, {pz}])"])

    elif kind == "set_object_scale":
        raw_target = op["target"]
        target = _mob_expr(raw_target)
        match_targets = {raw_target, target}
        factor = max(0.05, float(op.get("factor", 1.0)))
        axis = str(op.get("axis", "ALL") or "ALL").upper()
        dim_map = {"X": 0, "Y": 1, "Z": 2}
        stretch_dim = dim_map.get(axis)
        block_end_lineno = construct_fn.end_lineno or construct_fn.lineno
        if after_lineno is not None:
            for st in construct_fn.body:
                if st.lineno <= after_lineno:
                    continue
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    fn = _call_name(st.value)
                    if fn in ("self.play", "self.play_async", "self.wait", "self.wait_async", "self.wait_until"):
                        block_end_lineno = st.lineno - 1
                        break
        updated_in_place = False
        for st in reversed(construct_fn.body):
            if st.lineno > block_end_lineno:
                continue
            if (
                stretch_dim is None
                and isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Attribute)
                and _unparse(st.value.func.value) in match_targets
                and st.value.func.attr == "scale"
                and len(st.value.args) == 1
                and isinstance(st.value.args[0], ast.Constant)
                and isinstance(st.value.args[0].value, (int, float))
            ):
                prev_f = float(st.value.args[0].value)
                next_f = round(max(0.05, prev_f * factor), 3)
                if abs(next_f - 1.0) < 0.005:
                    # .scale(1) is a no-op -> remove the line cleanly
                    new_lines = lines[:st.lineno - 1] + lines[(st.end_lineno or st.lineno):]
                else:
                    li = _get_indent(lines, st.lineno)
                    new_lines = lines[:st.lineno - 1] + [f"{li}{target}.scale({next_f})"] + lines[(st.end_lineno or st.lineno):]
                updated_in_place = True
                break
            if (
                stretch_dim is not None
                and isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Attribute)
                and _unparse(st.value.func.value) in match_targets
                and st.value.func.attr == "stretch"
                and len(st.value.args) == 2
                and isinstance(st.value.args[0], ast.Constant)
                and isinstance(st.value.args[0].value, (int, float))
                and isinstance(st.value.args[1], ast.Constant)
                and isinstance(st.value.args[1].value, int)
                and int(st.value.args[1].value) == stretch_dim
            ):
                prev_f = float(st.value.args[0].value)
                next_f = round(max(0.05, prev_f * factor), 3)
                if abs(next_f - 1.0) < 0.005:
                    new_lines = lines[:st.lineno - 1] + lines[(st.end_lineno or st.lineno):]
                else:
                    li = _get_indent(lines, st.lineno)
                    new_lines = lines[:st.lineno - 1] + [f"{li}{target}.stretch({next_f}, {stretch_dim})"] + lines[(st.end_lineno or st.lineno):]
                updated_in_place = True
                break
        if not updated_in_place:
            f_round = round(factor, 3)
            if abs(f_round - 1.0) < 0.005:
                new_lines = list(lines)
            elif stretch_dim is not None:
                new_lines = commit_insert([f"{target}.stretch({f_round}, {stretch_dim})"])
            else:
                new_lines = commit_insert([f"{target}.scale({f_round})"])

    elif kind == "set_object_rotation":
        raw_target = op["target"]
        target = _mob_expr(raw_target)
        match_targets = {raw_target, target}
        delta_deg = float(op.get("delta_deg", 0.0))
        axis = str(op.get("axis", "Z")).upper()
        if axis not in ("X", "Y", "Z"):
            axis = "Z"
        _AXIS_CONST = {"X": "RIGHT", "Y": "UP", "Z": "OUT"}
        block_end_lineno = construct_fn.end_lineno or construct_fn.lineno
        if after_lineno is not None:
            for st in construct_fn.body:
                if st.lineno <= after_lineno:
                    continue
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    fn = _call_name(st.value)
                    if fn in ("self.play", "self.play_async", "self.wait", "self.wait_async", "self.wait_until"):
                        block_end_lineno = st.lineno - 1
                        break

        def _parse_rot_deg(arg_node: ast.AST) -> float | None:
            src_a = _unparse(arg_node)
            try:
                import math
                env = {"PI": math.pi, "TAU": math.tau, "DEGREES": math.pi / 180.0}
                val = eval(src_a, {"__builtins__": {}}, env)
                if isinstance(val, (int, float)):
                    return math.degrees(float(val))
            except Exception:
                return None
            return None

        def _call_axis(c: ast.Call) -> str | None:
            axis_node = None
            if len(c.args) >= 2:
                axis_node = c.args[1]
            for kw in c.keywords:
                if kw.arg == "axis":
                    axis_node = kw.value
                elif kw.arg is not None:
                    return None  # Other kwargs (e.g. about_point) -> don't overwrite
            if axis_node is None:
                return "Z"
            s = _unparse(axis_node).replace(" ", "")
            if s in ("RIGHT", "X_AXIS", "[1,0,0]", "(1,0,0)"):
                return "X"
            if s in ("UP", "Y_AXIS", "[0,1,0]", "(0,1,0)"):
                return "Y"
            if s in ("OUT", "Z_AXIS", "[0,0,1]", "(0,0,1)"):
                return "Z"
            return None

        def _format_rot_call(deg: float) -> str:
            d = ((deg + 180.0) % 360.0) - 180.0
            if abs(d + 180.0) < 1e-3:
                d = 180.0
            notable = {
                30.0: "PI / 6", -30.0: "-PI / 6",
                45.0: "PI / 4", -45.0: "-PI / 4",
                60.0: "PI / 3", -60.0: "-PI / 3",
                90.0: "PI / 2", -90.0: "-PI / 2",
                120.0: "2 * PI / 3", -120.0: "-2 * PI / 3",
                135.0: "3 * PI / 4", -135.0: "-3 * PI / 4",
                150.0: "5 * PI / 6", -150.0: "-5 * PI / 6",
                180.0: "PI",
            }
            angle_expr = f"{round(d, 1)} * DEGREES"
            for k, expr in notable.items():
                if abs(d - k) < 0.05:
                    angle_expr = expr
                    break
            if axis == "Z":
                return f"{target}.rotate({angle_expr})"
            return f"{target}.rotate({angle_expr}, axis={_AXIS_CONST[axis]})"

        updated_in_place = False
        for st in reversed(construct_fn.body):
            if st.lineno > block_end_lineno:
                continue
            if (
                isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Attribute)
                and _unparse(st.value.func.value) in match_targets
                and st.value.func.attr == "rotate"
                and len(st.value.args) >= 1
                and _call_axis(st.value) == axis
            ):
                prev_deg = _parse_rot_deg(st.value.args[0])
                if prev_deg is not None:
                    next_deg = ((prev_deg + delta_deg + 180.0) % 360.0) - 180.0
                    if abs(next_deg) < 0.05:
                        new_lines = lines[:st.lineno - 1] + lines[(st.end_lineno or st.lineno):]
                    else:
                        li = _get_indent(lines, st.lineno)
                        new_lines = lines[:st.lineno - 1] + [f"{li}{_format_rot_call(next_deg)}"] + lines[(st.end_lineno or st.lineno):]
                    updated_in_place = True
                    break
        if not updated_in_place:
            norm_deg = ((delta_deg + 180.0) % 360.0) - 180.0
            if abs(norm_deg) < 0.05:
                new_lines = list(lines)
            else:
                new_lines = commit_insert([_format_rot_call(norm_deg)])

    elif kind == "set_play_duration":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        new_dur = round(max(0.05, float(op["duration"])), 2)
        stmt_src = _get_source_slice(lines, lineno, end_lineno)
        li = _get_indent(lines, lineno)
        try:
            st_node = ast.parse(stmt_src.lstrip()).body[0]
        except Exception:
            return {"ok": False, "error": "Could not parse step for duration update."}
        if isinstance(st_node, ast.Expr) and isinstance(st_node.value, ast.Call):
            call = st_node.value
            assign_prefix = ""
        elif isinstance(st_node, ast.Assign) and isinstance(st_node.value, ast.Call):
            call = st_node.value
            assign_prefix = " = ".join(ast.unparse(t) for t in st_node.targets) + " = "
        else:
            return {"ok": False, "error": "Step is not a play/wait call."}
        full = _call_name(call)
        if full in ("self.wait", "self.wait_async"):
            if call.args:
                call.args[0] = ast.Constant(value=new_dur)
            else:
                replaced = False
                for kw in call.keywords:
                    if kw.arg == "duration":
                        kw.value = ast.Constant(value=new_dur)
                        replaced = True
                if not replaced:
                    call.args.insert(0, ast.Constant(value=new_dur))
        elif full in ("self.play", "self.play_async", "self.play_background"):
            replaced = False
            for kw in call.keywords:
                if kw.arg == "run_time":
                    kw.value = ast.Constant(value=new_dur)
                    replaced = True
            if not replaced:
                call.keywords.append(ast.keyword(arg="run_time", value=ast.Constant(value=new_dur)))
        else:
            return {"ok": False, "error": "Duration can only be resized on play/play_background/wait clips."}
        new_stmt = li + assign_prefix + ast.unparse(call)
        new_lines = lines[:lineno - 1] + [new_stmt] + lines[end_lineno:]

    elif kind == "set_clip_start_time":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        new_t = round(max(0.0, float(op["start_time"])), 2)
        stmt_src = _get_source_slice(lines, lineno, end_lineno)
        li = _get_indent(lines, lineno)
        try:
            st_node = ast.parse(stmt_src.lstrip()).body[0]
        except Exception:
            return {"ok": False, "error": "Could not parse clip for start-time update."}

        def _blocking_dur_of(src_lines: list[str]) -> tuple[float, ast.FunctionDef | None]:
            try:
                t_mod = ast.parse("\n".join(src_lines))
            except SyntaxError:
                return blocking_dur, None
            _, c_fn = _find_construct_node(t_mod, scene_name)
            if c_fn is None:
                return blocking_dur, None
            tot = 0.0
            for b in c_fn.body:
                if isinstance(b, ast.Expr) and isinstance(b.value, ast.Call):
                    fn = _call_name(b.value)
                    if fn == "self.play":
                        rt = 1.0
                        for kw in b.value.keywords:
                            if kw.arg == "run_time" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                                rt = max(0.05, float(kw.value.value))
                        tot += rt
                    elif fn == "self.wait":
                        wt = 1.0
                        if b.value.args and isinstance(b.value.args[0], ast.Constant) and isinstance(b.value.args[0].value, (int, float)):
                            wt = max(0.05, float(b.value.args[0].value))
                        tot += wt
            return tot, c_fn

        def _ensure_wait_covers(out_lines: list[str], req_end: float) -> list[str]:
            cur_blocking, c_fn = _blocking_dur_of(out_lines)
            if c_fn is None or req_end <= cur_blocking + 0.05:
                return out_lines
            extra = round(req_end - cur_blocking, 2)
            # If last statement in construct() is a numeric self.wait(w), extend it in place
            if c_fn.body:
                last_st = c_fn.body[-1]
                if (
                    isinstance(last_st, ast.Expr)
                    and isinstance(last_st.value, ast.Call)
                    and _call_name(last_st.value) == "self.wait"
                ):
                    w_val = 1.0
                    if last_st.value.args and isinstance(last_st.value.args[0], ast.Constant) and isinstance(last_st.value.args[0].value, (int, float)):
                        w_val = float(last_st.value.args[0].value)
                    elif not last_st.value.args:
                        w_val = 1.0
                    else:
                        w_val = -1.0
                    if w_val >= 0:
                        l_s = last_st.lineno
                        l_e = last_st.end_lineno or last_st.lineno
                        w_indent = _get_indent(out_lines, l_s)
                        new_w = round(w_val + extra, 2)
                        return out_lines[:l_s - 1] + [f"{w_indent}self.wait({new_w})"] + out_lines[l_e:]
            end_idx = c_fn.end_lineno or c_fn.lineno
            return out_lines[:end_idx] + _indent_block(f"self.wait({extra})", indent) + out_lines[end_idx:]

        def _hoist_earlier_if_needed(out_lines: list[str], var_name: str, target_t: float) -> list[str]:
            """If `var_name`'s declaration/entry sits after blocking plays/waits whose cumulative time > target_t,
            hoist the declaration + its immediate setup + its entry statement earlier so `at=target_t` actually fires at `target_t`."""
            _, c_fn = _blocking_dur_of(out_lines)
            if c_fn is None or not c_fn.body:
                return out_lines
            # Find declaration index and immediate block [decl_i .. block_end_i]
            decl_i = None
            for idx, b in enumerate(c_fn.body):
                if isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name) and b.targets[0].id == var_name:
                    decl_i = idx
                    break
            if decl_i is None or decl_i == 0:
                return out_lines
            # Compute cumulative blocking time before each statement
            cum_t: list[float] = []
            t_acc = 0.0
            for b in c_fn.body:
                cum_t.append(t_acc)
                if isinstance(b, ast.Expr) and isinstance(b.value, ast.Call):
                    fn = _call_name(b.value)
                    if fn == "self.play":
                        rt = 1.0
                        for kw in b.value.keywords:
                            if kw.arg == "run_time" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                                rt = max(0.05, float(kw.value.value))
                        t_acc += rt
                    elif fn == "self.wait":
                        wt = 1.0
                        if b.value.args and isinstance(b.value.args[0], ast.Constant) and isinstance(b.value.args[0].value, (int, float)):
                            wt = max(0.05, float(b.value.args[0].value))
                        t_acc += wt
            if cum_t[decl_i] <= target_t + 0.01:
                return out_lines
            # Collect contiguous block starting at decl_i: decl + var.* setup + var's entry schedule/add/play_background
            end_i = decl_i
            for idx in range(decl_i + 1, len(c_fn.body)):
                b = c_fn.body[idx]
                b_src = _get_source_slice(out_lines, b.lineno, b.end_lineno or b.lineno)
                is_setup = (
                    isinstance(b, ast.Expr)
                    and isinstance(b.value, ast.Call)
                    and isinstance(b.value.func, ast.Attribute)
                    and isinstance(b.value.func.value, ast.Name)
                    and b.value.func.value.id == var_name
                )
                is_entry = (
                    isinstance(b, ast.Expr)
                    and isinstance(b.value, ast.Call)
                    and _call_name(b.value) in ("self.schedule", "self.add", "self.play_background")
                    and bool(re.search(rf"\b{re.escape(var_name)}\b", b_src))
                )
                if is_setup or is_entry:
                    end_i = idx
                    if is_entry:
                        break
                else:
                    break
            # Find local variables referenced by the block (other than var_name & self)
            block_nodes = c_fn.body[decl_i:end_i + 1]
            referenced: set[str] = set()
            for bn in block_nodes:
                for sub in ast.walk(bn):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        if sub.id not in (var_name, "self"):
                            referenced.add(sub.id)
            # Earliest index after any local assignment of a referenced variable
            min_idx = 0
            for idx in range(decl_i):
                b = c_fn.body[idx]
                if isinstance(b, ast.Assign):
                    for tgt in b.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in referenced:
                            min_idx = max(min_idx, idx + 1)
            # Target insertion index: first statement >= min_idx where cum_t[idx] <= target_t + 0.01
            # and the next statement's cum_t exceeds target_t (or just min_idx if all before decl_i exceed)
            dest_i = min_idx
            while dest_i < decl_i and cum_t[dest_i] <= target_t + 0.01:
                if dest_i + 1 < decl_i and cum_t[dest_i + 1] <= target_t + 0.01:
                    dest_i += 1
                else:
                    break
            if dest_i >= decl_i or cum_t[dest_i] > target_t + 0.01:
                return out_lines
            # Splice lines [b_start .. b_end] before c_fn.body[dest_i].lineno
            b_start = c_fn.body[decl_i].lineno
            b_end = c_fn.body[end_i].end_lineno or c_fn.body[end_i].lineno
            dest_line = c_fn.body[dest_i].lineno
            moved_chunk = out_lines[b_start - 1:b_end]
            without_chunk = out_lines[:b_start - 1] + out_lines[b_end:]
            return without_chunk[:dest_line - 1] + moved_chunk + without_chunk[dest_line - 1:]

        def _extract_run_time(call_node: ast.Call) -> float:
            for kw in call_node.keywords:
                if kw.arg == "run_time" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                    return max(0.05, float(kw.value.value))
            return 1.0

        def _set_kw_at(call_node: ast.Call, t_val: float) -> None:
            for kw in call_node.keywords:
                if kw.arg == "at":
                    kw.value = ast.Constant(value=t_val)
                    return
            call_node.keywords.append(ast.keyword(arg="at", value=ast.Constant(value=t_val)))

        def _retime_call_stmt(c_node: ast.Call, c_lineno: int, c_end: int, c_prefix: str) -> tuple[list[str], float] | None:
            c_indent = _get_indent(lines, c_lineno)
            c_full = _call_name(c_node)
            if c_full == "self.play_background":
                _set_kw_at(c_node, new_t)
                stmt_out = c_indent + c_prefix + ast.unparse(c_node)
                return lines[:c_lineno - 1] + [stmt_out] + lines[c_end:], new_t + _extract_run_time(c_node)
            if c_full == "self.schedule":
                if c_node.args:
                    c_node.args[0] = ast.Constant(value=new_t)
                else:
                    c_node.args.insert(0, ast.Constant(value=new_t))
                stmt_out = c_indent + c_prefix + ast.unparse(c_node)
                return lines[:c_lineno - 1] + [stmt_out] + lines[c_end:], new_t + 0.1
            if c_full in ("self.add", "self.remove"):
                if new_t <= 0.01:
                    c_node.keywords = [kw for kw in c_node.keywords if kw.arg != "at"]
                else:
                    _set_kw_at(c_node, new_t)
                stmt_out = c_indent + c_prefix + ast.unparse(c_node)
                return lines[:c_lineno - 1] + [stmt_out] + lines[c_end:], (new_t + 0.1 if new_t > 0.01 else 0.0)
            if c_full == "self.play" and isinstance(c_node.func, ast.Attribute):
                c_node.func.attr = "play_background"
                _set_kw_at(c_node, new_t)
                stmt_out = c_indent + c_prefix + ast.unparse(c_node)
                return lines[:c_lineno - 1] + [stmt_out] + lines[c_end:], new_t + _extract_run_time(c_node)
            return None

        if isinstance(st_node, ast.Expr) and isinstance(st_node.value, ast.Call):
            res = _retime_call_stmt(st_node.value, lineno, end_lineno, "")
            if res is None:
                return {"ok": False, "error": "This clip cannot be dragged horizontally."}
            new_lines = _ensure_wait_covers(res[0], res[1])
        elif isinstance(st_node, ast.Assign) and len(st_node.targets) == 1:
            call_val = st_node.value if isinstance(st_node.value, ast.Call) else None
            full_val = _call_name(call_val) if call_val is not None else ""
            if call_val is not None and full_val in ("self.play_background", "self.schedule"):
                assign_prefix = " = ".join(ast.unparse(t) for t in st_node.targets) + " = "
                res = _retime_call_stmt(call_val, lineno, end_lineno, assign_prefix)
                if res is None:
                    return {"ok": False, "error": "Could not retime clip."}
                new_lines = _ensure_wait_covers(res[0], res[1])
            elif isinstance(st_node.targets[0], ast.Name) and construct_fn is not None:
                # Declaration `mob = ...`: retime when `mob` enters the scene!
                var = st_node.targets[0].id
                matched = False
                req_end = new_t + 0.1
                new_lines = list(lines)
                for b_st in construct_fn.body:
                    if b_st.lineno <= lineno:
                        continue
                    b_s = b_st.lineno
                    b_e = b_st.end_lineno or b_s
                    b_indent = _get_indent(lines, b_s)
                    b_call: ast.Call | None = None
                    b_prefix = ""
                    if isinstance(b_st, ast.Expr) and isinstance(b_st.value, ast.Call):
                        b_call = b_st.value
                    elif isinstance(b_st, ast.Assign) and isinstance(b_st.value, ast.Call):
                        b_call = b_st.value
                        b_prefix = " = ".join(ast.unparse(t) for t in b_st.targets) + " = "
                    if b_call is None:
                        continue
                    b_full = _call_name(b_call)
                    if b_full == "self.schedule":
                        fn_src = ast.unparse(b_call.args[1]) if len(b_call.args) > 1 else ""
                        if "self.add(" in fn_src and re.search(rf"\b{re.escape(var)}\b", fn_src):
                            if b_call.args:
                                b_call.args[0] = ast.Constant(value=new_t)
                            else:
                                b_call.args.insert(0, ast.Constant(value=new_t))
                            new_lines = lines[:b_s - 1] + [b_indent + b_prefix + ast.unparse(b_call)] + lines[b_e:]
                            matched = True
                            break
                    elif b_full == "self.add":
                        arg_names = [ast.unparse(a) for a in b_call.args]
                        if var in arg_names:
                            if len(b_call.args) == 1:
                                if new_t <= 0.01:
                                    b_call.keywords = [kw for kw in b_call.keywords if kw.arg != "at"]
                                else:
                                    _set_kw_at(b_call, new_t)
                                new_lines = lines[:b_s - 1] + [b_indent + ast.unparse(b_call)] + lines[b_e:]
                            else:
                                rem_args = [a for a in b_call.args if ast.unparse(a) != var]
                                b_call.args = rem_args
                                repl = [b_indent + ast.unparse(b_call)]
                                if new_t <= 0.01:
                                    repl.append(f"{b_indent}self.add({var})")
                                else:
                                    repl.append(f"{b_indent}self.add({var}, at={new_t})")
                                new_lines = lines[:b_s - 1] + repl + lines[b_e:]
                            matched = True
                            break
                    elif b_full in ("self.play_background", "self.play"):
                        targets_in_play = [_parse_play_item(a).get("target") for a in b_call.args]
                        b_call_src = ast.unparse(b_call)
                        if var in targets_in_play or re.search(rf"\b{re.escape(var)}\b", b_call_src):
                            if b_full == "self.play" and isinstance(b_call.func, ast.Attribute):
                                b_call.func.attr = "play_background"
                            _set_kw_at(b_call, new_t)
                            req_end = new_t + _extract_run_time(b_call)
                            new_lines = lines[:b_s - 1] + [b_indent + b_prefix + ast.unparse(b_call)] + lines[b_e:]
                            matched = True
                            break
                if not matched:
                    # Not added yet — schedule its appearance right after its setup calls
                    ins_after = end_lineno
                    for b_st in construct_fn.body:
                        if b_st.lineno <= end_lineno:
                            continue
                        if (
                            isinstance(b_st, ast.Expr)
                            and isinstance(b_st.value, ast.Call)
                            and isinstance(b_st.value.func, ast.Attribute)
                            and isinstance(b_st.value.func.value, ast.Name)
                            and b_st.value.func.value.id == var
                        ):
                            ins_after = b_st.end_lineno or b_st.lineno
                        else:
                            break
                    entry_line = f"{li}self.add({var})" if new_t <= 0.01 else f"{li}self.add({var}, at={new_t})"
                    new_lines = lines[:ins_after] + [entry_line] + lines[ins_after:]
                new_lines = _hoist_earlier_if_needed(new_lines, var, new_t)
                new_lines = _ensure_wait_covers(new_lines, req_end)
            else:
                return {"ok": False, "error": "Clip is not a movable declaration or call."}
        else:
            return {"ok": False, "error": "Clip cannot be dragged horizontally."}

    elif kind == "set_graph_axis":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        var = op["var"]
        cls_name = str(op.get("class_name") or "FunctionGraph")
        parent_axis = str(op.get("parent_axis") or "").strip()
        parent_axis_cls = str(op.get("parent_axis_class") or "").strip()
        fn_expr = str(op.get("graph_expr") or "").strip()
        kw_args = dict(op.get("kwargs") or {})
        line_indent = _get_indent(lines, lineno)
        if cls_name == "FunctionGraph":
            if parent_axis:
                if parent_axis_cls == "ThreeDAxes":
                    expr = fn_expr or "lambda u, v: np.sin(u) * np.cos(v)"
                    fn_arg = expr if expr.startswith("lambda") else f"lambda u, v: {expr}"
                else:
                    expr = fn_expr or "lambda x: np.sin(x)"
                    fn_arg = expr if expr.startswith("lambda") else f"lambda x: {expr}"
                ctor = _format_call(f"{parent_axis}.get_graph", [fn_arg], kw_args)
            else:
                expr = fn_expr or "lambda x: np.sin(x)"
                fn_arg = expr if expr.startswith("lambda") else f"lambda x: {expr}"
                ctor = _format_call("FunctionGraph", [fn_arg], kw_args)
        elif cls_name == "ParametricCurve":
            expr = fn_expr or "lambda t: [np.cos(t), np.sin(t), 0]"
            fn_arg = expr if expr.startswith("lambda") else f"lambda t: {expr}"
            if parent_axis:
                ctor = _format_call(f"{parent_axis}.get_parametric_curve", [fn_arg], kw_args)
            else:
                ctor = _format_call("ParametricCurve", [fn_arg], kw_args)
        else:
            expr = fn_expr or "lambda x, y: x**2 + y**2 - 4"
            fn_arg = expr if expr.startswith("lambda") else f"lambda x, y: {expr}"
            ctor = _format_call("ImplicitFunction", [fn_arg], kw_args)
            if parent_axis:
                ctor = f"{ctor}.move_to({parent_axis}.c2p(0, 0))"
        new_stmt = f"{line_indent}{var} = {ctor}"
        # If switching to a `parent_axis` that is defined AFTER `lineno`, relocate `var` after `parent_axis`
        axis_def_end: int | None = None
        if parent_axis and construct_fn is not None:
            for idx_b, st in enumerate(construct_fn.body):
                if isinstance(st, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == parent_axis for t in st.targets
                ):
                    axis_def_end = st.end_lineno or st.lineno
                    for nxt in construct_fn.body[idx_b + 1:]:
                        if (
                            isinstance(nxt, ast.Expr)
                            and isinstance(nxt.value, ast.Call)
                            and isinstance(nxt.value.func, ast.Attribute)
                            and isinstance(nxt.value.func.value, ast.Name)
                            and nxt.value.func.value.id == parent_axis
                        ):
                            axis_def_end = nxt.end_lineno or nxt.lineno
                        else:
                            break
                    break
        if axis_def_end is not None and lineno < axis_def_end:
            # Remove old declaration and insert after `parent_axis` (+ split/relocate any early `self.add(var)`)
            removed_span = end_lineno - lineno + 1
            without_old = lines[:lineno - 1] + lines[end_lineno:]
            ins_pos = axis_def_end - removed_span
            new_lines = without_old[:ins_pos] + [new_stmt] + without_old[ins_pos:]
            # If an earlier `self.add(...)` before `ins_pos` references `var`, move `self.add(var)` right after `new_stmt`
            try:
                t_tmp = ast.parse("\n".join(new_lines))
                _, c_tmp = _find_construct_node(t_tmp, scene_name)
                if c_tmp is not None:
                    new_decl_line = ins_pos + 1
                    for b_st in c_tmp.body:
                        if b_st.lineno >= new_decl_line:
                            break
                        if isinstance(b_st, ast.Expr) and isinstance(b_st.value, ast.Call) and _call_name(b_st.value) == "self.add":
                            arg_names = [ast.unparse(a) for a in b_st.value.args]
                            if var in arg_names:
                                b_s, b_e = b_st.lineno, (b_st.end_lineno or b_st.lineno)
                                b_ind = _get_indent(new_lines, b_s)
                                at_kw = [kw for kw in b_st.value.keywords if kw.arg == "at"]
                                at_suffix = f", at={ast.unparse(at_kw[0].value)}" if at_kw else ""
                                if len(b_st.value.args) == 1:
                                    new_lines = new_lines[:b_s - 1] + new_lines[b_e:]
                                    adj = b_e - b_s + 1
                                    new_lines = new_lines[:new_decl_line - adj] + [f"{b_ind}self.add({var}{at_suffix})"] + new_lines[new_decl_line - adj:]
                                else:
                                    b_st.value.args = [a for a in b_st.value.args if ast.unparse(a) != var]
                                    new_lines = new_lines[:b_s - 1] + [b_ind + ast.unparse(b_st.value)] + new_lines[b_e:]
                                    new_lines = new_lines[:new_decl_line] + [f"{b_ind}self.add({var}{at_suffix})"] + new_lines[new_decl_line:]
                                break
            except SyntaxError:
                pass
        else:
            new_lines = lines[:lineno - 1] + [new_stmt] + lines[end_lineno:]

    elif kind in ("update_object_args", "set_constructor"):
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        var = op["var"]
        cls_name = op["class_name"]
        pos_args = list(op.get("args") or [])
        kw_args = dict(op.get("kwargs") or {})
        stmt = _find_assign_at(construct_fn, lineno, var)
        root = (_root_constructor_call(stmt.value) or stmt.value) if stmt is not None and isinstance(stmt.value, ast.Call) else None
        if kind == "set_constructor":
            # Calling the class itself, or one of its redirects: ax.get_graph, load_model...
            via = str(op.get("via") or "").strip()
            receiver = str(op.get("receiver") or "").strip()
            if via and "." in via and not receiver:
                return {"ok": False, "error": f"{via} needs an object to be called on."}
            callable_name = via.rsplit(".", 1)[-1] if via else cls_name
            callee = f"{receiver}.{callable_name}" if (via and "." in via) else callable_name
            if op.get("remap", True):
                from datacut.utils.editor_signatures import remap_call_args
                old_via = str(op.get("from_via") or "").strip() or None
                pos_args, kw_args, _ = remap_call_args(
                    cls_name, old_via, via or None, pos_args, kw_args,
                    op.get("receiver_class") or None,
                )
        else:
            callee = _unparse(root.func) if root is not None else cls_name
        new_call = _format_call(callee, pos_args, kw_args)
        if root is not None:
            new_lines = _replace_node_text(lines, lineno, end_lineno, root, new_call)
        else:
            line_indent = _get_indent(lines, lineno)
            new_lines = lines[:lineno - 1] + [f"{line_indent}{var} = {new_call}"] + lines[end_lineno:]
        # A receiver defined after this line: move the statement after it
        receiver_var = str(op.get("receiver") or "").strip() if kind == "set_constructor" else ""
        if receiver_var and construct_fn is not None:
            recv_end = _definition_end(construct_fn, receiver_var)
            if recv_end is not None and lineno < recv_end:
                span = end_lineno - lineno + 1
                moved = new_lines[lineno - 1:lineno - 1 + span + (len(new_lines) - len(lines))]
                without = new_lines[:lineno - 1] + new_lines[lineno - 1 + len(moved):]
                ins = recv_end - span
                new_lines = without[:ins] + moved + without[ins:]

    elif kind == "set_visibility":
        target = op["target"]
        hidden = bool(op["hidden"])
        lineno = op.get("lineno")
        end_lineno = op.get("end_lineno")
        if lineno and end_lineno and op.get("in_place"):
            line_indent = _get_indent(lines, int(lineno))
            new_lines = lines[:int(lineno) - 1] + [f"{line_indent}{target}.hidden = {hidden}"] + lines[int(end_lineno):]
        elif continuous and t_req is not None and in_middle_of_blocking:
            new_lines = commit_insert([f"self.schedule({t_req}, lambda: setattr({target}, 'hidden', {hidden}))"])
        else:
            new_lines = commit_insert([f"{target}.hidden = {hidden}"])

    elif kind == "add_to_scene":
        target = op["target"]
        arg_expr = f"*{target}" if target in collection_vars else target
        if continuous and t_req is not None and t_req > 0.01:
            new_lines = commit_insert([f"self.add({arg_expr}, at={t_req})"], ensure_end_time=t_req + 0.1)
        else:
            new_lines = commit_insert([f"self.add({arg_expr})"])

    elif kind == "remove_from_scene":
        target = op["target"]
        arg_expr = f"*{target}" if target in collection_vars else target
        if continuous and t_req is not None and t_req > 0.01:
            new_lines = commit_insert([f"self.remove({arg_expr}, at={t_req})"], ensure_end_time=t_req + 0.1)
        else:
            new_lines = commit_insert([f"self.remove({arg_expr})"])

    elif kind == "destroy_object":
        target = op["target"]
        # Remove creation line + all associated VFX, animations, play_background/schedule tasks, updaters, bindings
        remove_refs = bool(op.get("remove_references", True))

        def _refs_any(node: ast.AST, names: set[str]) -> bool:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in names:
                    return True
            return False

        dead_vars: set[str] = {target}
        if remove_refs:
            # Propagate to task variables (e.g. `spin = self.play_background(Rotate(gear, ...))`)
            changed = True
            while changed:
                changed = False
                for st in construct_fn.body:
                    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        lhs = st.targets[0].id
                        if lhs not in dead_vars and isinstance(st.value, ast.Call):
                            fn = _call_name(st.value)
                            if fn in ("self.play_background", "self.schedule") and _refs_any(st.value, dead_vars):
                                dead_vars.add(lhs)
                                changed = True

        ranges_to_delete: list[tuple[int, int]] = []
        line_replacements: dict[tuple[int, int], str] = {}
        for st in construct_fn.body:
            lo, hi = st.lineno, st.end_lineno or st.lineno
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                t0 = st.targets[0]
                if isinstance(t0, ast.Name) and t0.id in dead_vars:
                    ranges_to_delete.append((lo, hi))
                    continue
                if remove_refs and isinstance(t0, ast.Attribute) and isinstance(t0.value, ast.Name) and t0.value.id in dead_vars:
                    ranges_to_delete.append((lo, hi))
                    continue
            if not remove_refs:
                continue
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                c = st.value
                fn = _call_name(c)
                if fn in ("self.play", "self.play_async", "self.play_background", "self.add", "self.remove"):
                    kept_args = [a for a in c.args if not _refs_any(a, dead_vars)]
                    if len(kept_args) < len(c.args):
                        if not kept_args:
                            ranges_to_delete.append((lo, hi))
                        else:
                            c.args = kept_args
                            li = _get_indent(lines, lo)
                            line_replacements[(lo, hi)] = li + ast.unparse(c)
                    continue
                if _refs_any(c, dead_vars):
                    ranges_to_delete.append((lo, hi))
                    continue

        if not ranges_to_delete and not line_replacements:
            return {"ok": False, "error": f"Object '{target}' not found in construct()."}

        # Apply replacements and deletions from bottom to top so indices stay aligned
        edits_list: list[tuple[int, int, list[str]]] = []
        for lo, hi in ranges_to_delete:
            edits_list.append((lo, hi, []))
        for (lo, hi), repl in line_replacements.items():
            edits_list.append((lo, hi, [repl]))
        edits_list.sort(key=lambda item: item[0], reverse=True)

        remaining = list(lines)
        for lo, hi, repl_lines in edits_list:
            remaining = remaining[:lo - 1] + repl_lines + remaining[hi:]

        # Ensure construct() doesn't become syntactically empty
        if len(ranges_to_delete) >= len(construct_fn.body) and not line_replacements:
            remaining.insert(construct_fn.lineno, indent + "pass")
        new_lines = remaining

    elif kind == "object_method":
        target = _mob_expr(op["target"])
        method = op["method"]
        pos_args = list(op.get("args") or [])
        kw_args = dict(op.get("kwargs") or {})
        new_lines = commit_insert([f"{target}.{_format_call(method, pos_args, kw_args)}"])

    elif kind == "add_animation":
        anim_name = op["animation"]
        target = _mob_expr(op.get("target", ""))
        # Guard against applying restricted animations (built-in OR custom) to incompatible targets
        anim_requires = op.get("requires_type")
        if anim_requires is None and anim_name in _VMOBJECT_ONLY_ANIMS:
            anim_requires = "VMobject"
        if anim_requires is None and target:
            # Also check if anim_name is a custom class defined right in this file
            local_custom = discover_custom_classes({"main.py": source}, active_path="main.py")
            local_anim = next((a for a in local_custom.get("animations", []) if a["name"] == anim_name), None)
            if local_anim:
                anim_requires = local_anim.get("requires_type")

        if anim_requires and target:
            parsed_check = parsed_now or parse_scene_visual_model(source, scene_name)
            t_obj = next((o for o in (parsed_check.get("objects") or []) if o["var"] == target), None)
            if t_obj:
                t_cls = t_obj["class_name"]
                t_is_vmob = op.get("target_is_vmobject")
                if t_is_vmob is None:
                    if t_cls in _NON_VMOBJECT_NAMES or t_cls in _LIGHT_NAMES:
                        t_is_vmob = False
                    elif t_cls in _MOBJECT_NAMES:
                        t_is_vmob = True
                    else:
                        local_custom = discover_custom_classes({"main.py": source}, active_path="main.py")
                        local_mob = next((m for m in local_custom.get("mobjects", []) if m["name"] == t_cls), None)
                        if local_mob is not None:
                            t_is_vmob = local_mob.get("is_vmobject")

                if anim_requires == "VMobject" and t_is_vmob is False:
                    return {
                        "ok": False,
                        "error": f"{anim_name} requires a VMobject and cannot animate {target} ({t_cls}). Use FadeIn or Transform instead.",
                    }
                if anim_requires not in ("Mobject", "VMobject"):
                    # Specific type requirement (e.g. Mesh3D, Surface, Text, Tex)
                    t_bases = set(op.get("target_bases") or []) | {t_cls}
                    if anim_requires not in t_bases and t_cls in (set(_MOBJECT_NAMES) | _NON_VMOBJECT_NAMES | _LIGHT_NAMES):
                        return {
                            "ok": False,
                            "error": f"{anim_name} requires {anim_requires} and cannot animate {target} ({t_cls}).",
                        }
        mob_target = target if target and not target.startswith("self.") else None
        raw_args = list(op.get("args") or [])
        # An animation taking its mobject later (ApplyFunction(function, mobject)) has it in its args
        target_in_args = any(str(a).strip() == "{selected}" for a in raw_args)
        extra_args = _resolve_arg_tokens(raw_args, mob_target, scene_object_vars)
        anim_kwargs = dict(op.get("anim_kwargs") or {})
        play_kwargs = dict(op.get("play_kwargs") or {})
        if anim_name.startswith("animate."):
            method = anim_name.split(".", 1)[1]
            anim_expr = f"{target}.animate.{_format_call(method, extra_args, anim_kwargs)}"
        elif anim_name == "animate_to":
            anim_expr = f"{target}.{_format_call('animate_to', extra_args, anim_kwargs)}"
        else:
            all_pos = ([target] if target and not target_in_args else []) + extra_args
            anim_expr = _format_call(anim_name, all_pos, anim_kwargs)
        # If applying an entrance animation to a simple variable, remove any earlier `self.add(target)`
        # so the object is not already visible before its entrance animation plays.
        _ENTRANCE_ANIMS = {
            "FadeIn", "ShowCreation", "Write", "DrawBorderThenFill",
            "GrowFromCenter", "GrowFromEdge", "GrowFromPoint", "GrowArrow",
            "SpinInFromNothing", "VFadeIn",
        }
        if anim_name in _ENTRANCE_ANIMS and mob_target and re.fullmatch(r"[A-Za-z_]\w*", mob_target) and construct_fn is not None:
            for st in list(construct_fn.body):
                st_end = st.end_lineno or st.lineno
                if st_end > insert_idx:
                    break
                if (
                    isinstance(st, ast.Expr)
                    and isinstance(st.value, ast.Call)
                    and _call_name(st.value) == "self.add"
                ):
                    arg_names = [a.id if isinstance(a, ast.Name) else None for a in st.value.args]
                    if mob_target in arg_names:
                        if len(st.value.args) == 1 and not st.value.keywords:
                            removed = st_end - (st.lineno - 1)
                            lines = lines[:st.lineno - 1] + lines[st_end:]
                            insert_idx = max(0, insert_idx - removed)
                        else:
                            remaining = [_unparse(a) for a in st.value.args if not (isinstance(a, ast.Name) and a.id == mob_target)]
                            kw_pairs = [f"{k.arg}={_unparse(k.value)}" for k in st.value.keywords if k.arg]
                            li = _get_indent(lines, st.lineno)
                            repl_line = _indent_block(f"self.add({', '.join(remaining + kw_pairs)})", li)
                            lines = lines[:st.lineno - 1] + repl_line + lines[st_end:]
                            insert_idx += len(repl_line) - (st_end - (st.lineno - 1))
                        break

        use_bg = bool((op.get("background") and (after_lineno is not None or t_req is not None)) or (continuous and t_req is not None))
        if use_bg:
            if t_req is not None and t_req > 0.01:
                play_kwargs["at"] = str(t_req)
            play_call = _format_call("self.play_background", [anim_expr], play_kwargs)
            try:
                rt_num = float(play_kwargs.get("run_time", 1.0))
            except (TypeError, ValueError):
                rt_num = 1.0
            ensure_t = (t_req or 0.0) + rt_num
            new_lines = commit_insert([play_call], ensure_end_time=ensure_t)
        else:
            play_call = _format_call("self.play", [anim_expr], play_kwargs)
            new_lines = commit_insert([play_call])

    elif kind == "add_wait":
        dur = str(op.get("duration", "1.0"))
        kw = {}
        if op.get("name"):
            kw["name"] = json.dumps(str(op["name"]))
        new_lines = commit_insert([_format_call("self.wait", [dur], kw)])

    elif kind == "add_transform":
        anim_name = op.get("animation") or "Transform"
        src_mob = op["source"]
        dst_mob = op["target_mob"]
        t_kw: dict[str, str] = {}
        path_arc = op.get("path_arc")
        if path_arc is not None and str(path_arc).strip() not in ("", "0", "0.0"):
            t_kw["path_arc"] = str(path_arc).strip()
        path_func = op.get("path_func")
        if path_func and str(path_func).strip() not in ("", "straight_path"):
            t_kw["path_func"] = str(path_func).strip()
        key_map = op.get("key_map")
        if isinstance(key_map, dict) and key_map:
            km_pairs = ", ".join(f"{json.dumps(str(k))}: {json.dumps(str(v))}" for k, v in key_map.items())
            t_kw["key_map"] = "{" + km_pairs + "}"
        play_kw: dict[str, str] = {}
        if op.get("run_time"):
            play_kw["run_time"] = str(op["run_time"])
        if op.get("rate_func") and str(op["rate_func"]) != "smooth":
            play_kw["rate_func"] = str(op["rate_func"])
        anim_expr = _format_call(anim_name, [src_mob, dst_mob], t_kw)
        use_bg = bool((op.get("background") and (after_lineno is not None or t_req is not None)) or (continuous and t_req is not None))
        if use_bg:
            if t_req is not None and t_req > 0.01:
                play_kw["at"] = str(t_req)
            try:
                rt_num = float(play_kw.get("run_time", 1.0))
            except (TypeError, ValueError):
                rt_num = 1.0
            new_lines = commit_insert([_format_call("self.play_background", [anim_expr], play_kw)], ensure_end_time=(t_req or 0.0) + rt_num)
        else:
            new_lines = commit_insert([_format_call("self.play", [anim_expr], play_kw)])

    elif kind == "add_typst_morph":
        src_var = op["source_var"]
        dst_var = op["target_var"]
        mode = op.get("mode", "manual")  # "manual" | "matching_strings" | "matching_shapes"
        from_copy = bool(op.get("from_copy"))
        global_arc = str(op.get("path_arc") or "").strip()
        global_pfunc = str(op.get("path_func") or "").strip()
        play_kw = {}
        if op.get("run_time"):
            play_kw["run_time"] = str(op["run_time"])
        if op.get("rate_func") and str(op["rate_func"]) != "smooth":
            play_kw["rate_func"] = str(op["rate_func"])
        anim_exprs: list[str] = []
        src_arg = f"{src_var}.copy()" if from_copy else src_var
        if mode == "matching_strings":
            t_kw = {}
            km = op.get("key_map") or {}
            if km:
                t_kw["key_map"] = "{" + ", ".join(f"{json.dumps(str(k))}: {json.dumps(str(v))}" for k, v in km.items()) + "}"
            if global_arc and global_arc not in ("0", "0.0"):
                t_kw["path_arc"] = global_arc
            if global_pfunc and global_pfunc != "straight_path":
                t_kw["path_func"] = global_pfunc
            anim_exprs.append(_format_call("TransformMatchingStrings", [src_arg, dst_var], t_kw))
        elif mode == "matching_shapes":
            t_kw = {}
            if global_arc and global_arc not in ("0", "0.0"):
                t_kw["path_arc"] = global_arc
            if global_pfunc and global_pfunc != "straight_path":
                t_kw["path_func"] = global_pfunc
            anim_exprs.append(_format_call("TransformMatchingShapes", [src_arg, dst_var], t_kw))
        else:
            pairs = op.get("pairs") or []
            used_src: set[int] = set()
            used_dst: set[int] = set()
            for p in pairs:
                si = int(p["src_idx"])
                di = int(p["dst_idx"])
                used_src.add(si)
                used_dst.add(di)
                tr_name = "TransformFromCopy" if from_copy else (p.get("transform") or "ReplacementTransform")
                p_kw = {}
                pa = p.get("path_arc")
                pa_s = str(pa).strip() if pa is not None else global_arc
                if pa_s and pa_s not in ("0", "0.0"):
                    p_kw["path_arc"] = pa_s
                pf = p.get("path_func")
                pf_s = str(pf).strip() if pf is not None else global_pfunc
                if pf_s and pf_s != "straight_path":
                    p_kw["path_func"] = pf_s
                anim_exprs.append(_format_call(tr_name, [f"{src_var}[{si}]", f"{dst_var}[{di}]"], p_kw))
            if op.get("fade_unmatched"):
                src_count = int(op.get("src_count") or 0)
                dst_count = int(op.get("dst_count") or 0)
                if not from_copy:
                    for i in range(src_count):
                        if i not in used_src:
                            anim_exprs.append(f"FadeOut({src_var}[{i}])")
                for j in range(dst_count):
                    if j not in used_dst:
                        anim_exprs.append(f"FadeIn({dst_var}[{j}])")
        if not anim_exprs:
            return {"ok": False, "error": "Add at least one part mapping pair or choose Matching mode."}
        use_bg = bool((op.get("background") and (after_lineno is not None or t_req is not None)) or (continuous and t_req is not None))
        if use_bg:
            if t_req is not None and t_req > 0.01:
                play_kw["at"] = str(t_req)
            try:
                rt_num = float(play_kw.get("run_time", 1.0))
            except (TypeError, ValueError):
                rt_num = 1.0
            new_lines = commit_insert([_format_call("self.play_background", anim_exprs, play_kw)], ensure_end_time=(t_req or 0.0) + rt_num)
        else:
            new_lines = commit_insert([_format_call("self.play", anim_exprs, play_kw)])

    elif kind == "configure_axis_numbers":
        target = op["target"]
        cls_name = str(op.get("class_name") or "Axes")
        x_vals = str(op.get("x_values") or "").strip()
        y_vals = str(op.get("y_values") or "").strip()
        excl = str(op.get("excluding") or "").strip()
        fsize = str(op.get("font_size") or "").strip()
        dec = str(op.get("num_decimal_places") or "").strip()
        kw: dict[str, str] = {}
        if cls_name == "NumberLine":
            method = "add_numbers"
            if x_vals:
                kw["x_values"] = x_vals
            if excl:
                kw["excluding"] = excl
            if fsize and fsize != "24":
                kw["font_size"] = fsize
            if dec and dec != "0":
                kw["num_decimal_places"] = dec
        elif cls_name == "ComplexPlane":
            method = "add_coordinate_labels"
            if x_vals:
                kw["numbers"] = x_vals
            if fsize and fsize != "36":
                kw["font_size"] = fsize
        else:
            method = "add_coordinate_labels"
            if x_vals:
                kw["x_values"] = x_vals
            if y_vals:
                kw["y_values"] = y_vals
            if excl and excl != "[0]":
                kw["excluding"] = excl
            if fsize and fsize != "24":
                kw["font_size"] = fsize
            if dec and dec != "0":
                kw["num_decimal_places"] = dec
        call_line = _format_call(f"{target}.{method}", [], kw)
        # Replace an existing call to `target.add_numbers(...)` / `target.add_coordinate_labels(...)` in place if present
        replaced_idx = None
        if construct_fn is not None:
            for st in construct_fn.body:
                if (
                    isinstance(st, ast.Expr)
                    and isinstance(st.value, ast.Call)
                    and _call_name(st.value) == f"{target}.{method}"
                ):
                    replaced_idx = (st.lineno, st.end_lineno or st.lineno)
        if replaced_idx is not None:
            li = _get_indent(lines, replaced_idx[0])
            new_lines = lines[:replaced_idx[0] - 1] + [f"{li}{call_line}"] + lines[replaced_idx[1]:]
        else:
            new_lines = commit_insert([call_line])

    elif kind == "add_axis_custom_numbers":
        target = op["target"]
        axis_kind = str(op.get("axis_kind") or "x_axis")  # "number_line" | "x_axis" | "y_axis" | "point"
        label_cls = str(op.get("label_cls") or "Text")
        if label_cls not in ("Text", "Typst", "Tex"):
            label_cls = "Text"
        fsize = str(op.get("font_size") or "28").strip() or "28"
        direction = str(op.get("direction") or ("LEFT" if axis_kind == "y_axis" else "DOWN")).strip()
        if direction not in ("DOWN", "UP", "LEFT", "RIGHT", "UR", "UL", "DR", "DL"):
            direction = "DOWN"
        entries = op.get("entries") or []
        valid_pairs: list[tuple[str, str]] = []
        for ent in entries:
            pos_s = str(ent.get("pos") or "").strip()
            lbl_s = str(ent.get("label") or "").strip()
            if pos_s and lbl_s:
                valid_pairs.append((pos_s, lbl_s))
        if not valid_pairs:
            return {"ok": False, "error": "Provide at least one (position, label) pair."}
        grp_var = _unique_var_name(f"{target}_labels", existing_vars)
        items_code: list[str] = []
        for pos_s, lbl_s in valid_pairs:
            if axis_kind == "number_line":
                pt_expr = f"{target}.n2p({pos_s})"
            elif axis_kind == "x_axis":
                pt_expr = f"{target}.x_axis.n2p({pos_s})"
            elif axis_kind == "y_axis":
                pt_expr = f"{target}.y_axis.n2p({pos_s})"
            else:
                pt_expr = f"{target}.c2p({pos_s})"
            lbl_lit = json.dumps(lbl_s, ensure_ascii=False)  # π stays π, also inside r"..." for Tex
            if label_cls == "Text":
                lbl_ctor = f"Text({lbl_lit}, font_size={fsize})"
            elif label_cls == "Typst":
                lbl_ctor = f"Typst({lbl_lit}, font_size={fsize})"
            else:
                lbl_ctor = f"Tex(r{lbl_lit}, font_size={fsize})"
            items_code.append(f"{lbl_ctor}.next_to({pt_expr}, {direction}, buff=0.2)")
        grp_line = f"{grp_var} = VGroup(" + ", ".join(items_code) + ")"
        if continuous and t_req is not None and t_req > 0.01:
            add_line = f"self.add({grp_var}, at={t_req})"
            new_lines = commit_insert([grp_line, add_line], ensure_end_time=t_req + 0.1)
        else:
            new_lines = commit_insert([grp_line, f"self.add({grp_var})"])

    elif kind == "add_keyframe":
        target = op["target"]
        props = dict(op.get("props") or {})
        dur = round(max(0.05, float(op.get("duration", 1.0))), 2)
        chain = f"{target}.animate"
        added_any = False
        if props.get("position") is not None:
            pos = props["position"]
            px, py = round(float(pos[0]), 2), round(float(pos[1]), 2)
            pz = round(float(pos[2]), 2) if len(pos) > 2 else 0.0
            chain += f".move_to([{px}, {py}, {pz}])"
            added_any = True
        if props.get("scale") is not None and abs(float(props["scale"]) - 1.0) > 1e-3:
            chain += f".scale({round(float(props['scale']), 3)})"
            added_any = True
        if props.get("rotate_deg") is not None and abs(float(props["rotate_deg"])) > 0.05:
            deg = round(float(props["rotate_deg"]), 1)
            ax = str(props.get("rotate_axis", "Z")).upper()
            ax_str = {"X": ", axis=RIGHT", "Y": ", axis=UP"}.get(ax, "")
            chain += f".rotate({deg} * DEGREES{ax_str})"
            added_any = True
        if props.get("color"):
            chain += f".set_color({props['color']})"
            added_any = True
        if props.get("opacity") is not None:
            chain += f".set_opacity({round(float(props['opacity']), 2)})"
            added_any = True
        if not added_any:
            return {"ok": False, "error": "Set at least one property for the keyframe."}
        play_kw = {"run_time": str(dur)}
        if op.get("rate_func") and str(op["rate_func"]) != "smooth":
            play_kw["rate_func"] = str(op["rate_func"])
        start_t = round(max(0.0, float(op.get("start_time", t_req or 0.0))), 2)
        if continuous:
            if start_t > 0.01:
                play_kw["at"] = str(start_t)
            new_lines = commit_insert([_format_call("self.play_background", [chain], play_kw)], ensure_end_time=start_t + dur)
        else:
            new_lines = commit_insert([_format_call("self.play", [chain], play_kw)])

    elif kind == "add_custom_rate_func":
        fn_name = re.sub(r"[^a-zA-Z0-9_]", "_", str(op.get("name") or "custom_ease")).strip("_") or "custom_ease"
        if fn_name[0].isdigit():
            fn_name = "rf_" + fn_name
        x1 = round(max(0.0, min(1.0, float(op.get("x1", 0.25)))), 3)
        y1 = round(max(-1.0, min(2.0, float(op.get("y1", 0.1)))), 3)
        x2 = round(max(0.0, min(1.0, float(op.get("x2", 0.25)))), 3)
        y2 = round(max(-1.0, min(2.0, float(op.get("y2", 1.0)))), 3)
        fn_lines = [
            f"def {fn_name}(t):",
            f"    x1, y1, x2, y2 = {x1}, {y1}, {x2}, {y2}",
            f"    u = t",
            f"    for _ in range(6):",
            f"        xu = 3 * (1 - u) ** 2 * u * x1 + 3 * (1 - u) * u ** 2 * x2 + u ** 3",
            f"        dx = 3 * (1 - u) ** 2 * x1 + 6 * (1 - u) * u * (x2 - x1) + 3 * u ** 2 * (1 - x2)",
            f"        u = max(0.0, min(1.0, u - (xu - t) / (dx if abs(dx) > 1e-6 else 1e-6)))",
            f"    return 3 * (1 - u) ** 2 * u * y1 + 3 * (1 - u) * u ** 2 * y2 + u ** 3",
        ]
        # Replace existing def fn_name in construct() if already present, else insert at top of construct()
        replaced_def = False
        for st in construct_fn.body:
            if isinstance(st, ast.FunctionDef) and st.name == fn_name:
                li = _get_indent(lines, st.lineno)
                new_lines = lines[:st.lineno - 1] + _indent_block("\n".join(fn_lines), li) + lines[(st.end_lineno or st.lineno):]
                replaced_def = True
                break
        if not replaced_def:
            top_idx = construct_fn.lineno
            new_lines = lines[:top_idx] + _indent_block("\n".join(fn_lines), indent) + lines[top_idx:]

    elif kind == "add_vfx":
        target = op.get("target") or "self.frame"
        preset = op["preset"]
        kw_args = dict(op.get("kwargs") or {})
        pos_args = list(op.get("args") or [])
        vfx_expr = _format_call(preset, pos_args, kw_args)
        if continuous and t_req is not None and in_middle_of_blocking:
            new_lines = commit_insert([f"self.schedule({t_req}, lambda: {target}.add_vfx({vfx_expr}))"])
        else:
            new_lines = commit_insert([f"{target}.add_vfx({vfx_expr})"])

    elif kind == "update_vfx":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        target = op.get("target") or "self.frame"
        preset = op["preset"]
        pos_args = list(op.get("args") or [])
        kw_args = dict(op.get("kwargs") or {})
        line_indent = _get_indent(lines, lineno)
        vfx_expr = _format_call(preset, pos_args, kw_args)
        if op.get("var"):
            stmt_str = f"{line_indent}{op['var']} = {vfx_expr}"
        else:
            stmt_str = f"{line_indent}{target}.add_vfx({vfx_expr})"
        new_lines = lines[:lineno - 1] + [stmt_str] + lines[end_lineno:]

    elif kind == "remove_vfx_at_step":
        target = op.get("target") or "self.frame"
        preset = op.get("preset")
        call_str = f"{target}.remove_vfx({json.dumps(preset)})" if preset else f"{target}.clear_vfx()"
        if continuous and t_req is not None and in_middle_of_blocking:
            new_lines = commit_insert([f"self.schedule({t_req}, lambda: {call_str})"])
        else:
            new_lines = commit_insert([call_str])

    elif kind == "destroy_vfx":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        new_lines = lines[:lineno - 1] + lines[end_lineno:]
        if construct_fn is not None and len(construct_fn.body) == 1:
            new_lines.insert(construct_fn.lineno, indent + "pass")

    elif kind == "set_material":
        target = op["target"]
        kw_args = dict(op.get("kwargs") or {})
        mat_expr = _format_call("PBRMaterial", [], kw_args)
        new_lines = commit_insert([f"{target}.set_material({mat_expr})"])

    elif kind == "add_modifier":
        target = op["target"]
        mod_name = op["modifier"]
        kw_args = dict(op.get("kwargs") or {})
        pos_args = list(op.get("args") or [])
        # Guard: add_modifier only exists on Mesh3D subclasses
        _MESH3D_MOD_CLASSES = {
            "Mesh3D", "Cube3D", "Sphere3D", "Cylinder3D", "Cone3D", "Torus3D",
            "Plane3D", "Prism3D", "Icosphere3D", "ExtrudedMesh", "LatheMesh",
            "LoftMesh", "GLTFMesh", "OBJMesh", "STLMesh", "Mesh",
        }
        parsed_check = parsed_now or parse_scene_visual_model(source, scene_name)
        t_obj = next((o for o in (parsed_check.get("objects") or []) if o["var"] == target), None)
        if t_obj:
            t_cls = t_obj["class_name"]
            t_bases = set(op.get("target_bases") or []) | {t_cls}
            is_known_non_mesh = (
                t_cls not in _MESH3D_MOD_CLASSES
                and "Mesh3D" not in t_bases
                and t_cls in (set(_MOBJECT_NAMES) | _NON_VMOBJECT_NAMES | _LIGHT_NAMES)
            )
            if is_known_non_mesh:
                return {
                    "ok": False,
                    "error": f"{mod_name} modifier requires a 3D mesh (Mesh3D) and cannot be applied to {target} ({t_cls}).",
                }
        new_lines = commit_insert([f"{target}.add_modifier({_format_call(mod_name, pos_args, kw_args)})"])

    elif kind == "add_updater":
        code = op["code"].strip()
        new_lines = commit_insert([code])

    elif kind == "clear_updaters":
        target = op["target"]
        action = op.get("action", "clear")  # clear | suspend | resume
        method = {"clear": "clear_updaters", "suspend": "suspend_updating", "resume": "resume_updating"}.get(action, "clear_updaters")
        new_lines = commit_insert([f"{target}.{method}()"])

    elif kind == "add_reactive_state":
        cls_name = op.get("class_name", "State")
        var = op.get("var") or _unique_var_name("state", existing_vars)
        initial = op.get("initial", "0.0")
        new_lines = commit_insert([f"{var} = {cls_name}({initial})"])

    elif kind == "add_reactive_bind":
        target = op["target"]
        prop = op["prop"]
        expr = op["expr"]
        new_lines = commit_insert([f"bind({target}, {prop}={expr})"])

    elif kind == "camera_action":
        code = op["code"].strip()
        new_lines = commit_insert([code])

    elif kind == "add_audio":
        method = op.get("method", "self.add_sound")
        pos_args = list(op.get("args") or [])
        kw_args = dict(op.get("kwargs") or {})
        call_text = _format_call(method, pos_args, kw_args)
        assign_var = str(op.get("assign_var") or "").strip()
        ensure_end = None
        if continuous and t_req is not None and t_req > 0.01:
            # It starts at t_req exactly: where that is inside a play or a wait, or past the end
            # of the scene, it is put after what comes before and offset by the rest
            offset = round(t_req - insert_clock, 2)
            if offset > 0.01 and "time_offset" not in kw_args:
                kw_args["time_offset"] = repr(offset)
                call_text = _format_call(method, pos_args, kw_args)
            should_wait = bool(op["wait_for_audio"]) if "wait_for_audio" in op else (str(kw_args.get("voice", "")).strip() == "True")
            if should_wait and method == "self.add_sound" and pos_args:
                path = pos_args[0].strip().strip("\"'")
                ensure_end = t_req + float(_sound_info(path).get("duration") or 0.0)
        if assign_var:
            if not re.fullmatch(r"[A-Za-z_]\w*", assign_var):
                return {"ok": False, "error": f"Not a variable name: {assign_var!r}"}
            assign_var = _unique_var_name(assign_var, existing_vars)
            call_text = f"{assign_var} = {call_text}"
        new_lines = commit_insert([call_text], ensure_end_time=ensure_end)

    elif kind == "add_chapter":
        title = str(op.get("title") or "").strip()
        if not title:
            return {"ok": False, "error": "A chapter needs a title."}
        new_lines = commit_insert([f"self.mark_chapter({json.dumps(title, ensure_ascii=False)})"])

    elif kind == "rename_chapter":
        title = str(op.get("title") or "").strip()
        if not title:
            return {"ok": False, "error": "A chapter needs a title."}
        stmt = _statement_at(construct_fn, int(op["lineno"]))
        call = stmt.value if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) else None
        if call is None:
            return {"ok": False, "error": "No chapter on that line."}
        literal = json.dumps(title, ensure_ascii=False)
        if _call_name(call) == "self.mark_chapter" and call.args:
            node = call.args[0]
        else:
            node = _kwarg_node(call, "name")
        if node is None:
            return {"ok": False, "error": "No chapter on that line."}
        new_lines = _replace_node_text(lines, stmt.lineno, stmt.end_lineno or stmt.lineno, node, literal)

    elif kind == "set_subtitles":
        result = _set_subtitles(lines, construct_fn, indent, op)
        if isinstance(result, str):
            return {"ok": False, "error": result}
        new_lines = result

    elif kind == "sync_to_word":
        result = _sync_to_word(lines, construct_fn, existing_vars, op)
        if isinstance(result, str):
            return {"ok": False, "error": result}
        new_lines = result

    elif kind == "insert_custom_code":
        code = op.get("code", "").rstrip()
        if not code:
            return {"ok": False, "error": "Empty code block."}
        new_lines = commit_insert(code.splitlines())

    elif kind == "edit_step_code":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        code = op.get("code", "").rstrip()
        if not code:
            return {"ok": False, "error": "Step code cannot be empty."}
        line_indent = _get_indent(lines, lineno)
        # Preserve indentation if user typed unindented code
        raw_lines = code.splitlines()
        if raw_lines and not raw_lines[0].startswith((" ", "\t")):
            replacement = _indent_block(code, line_indent)
        else:
            replacement = raw_lines
        new_lines = lines[:lineno - 1] + replacement + lines[end_lineno:]

    elif kind == "delete_step":
        lineno = int(op["lineno"])
        end_lineno = int(op["end_lineno"])
        new_lines = lines[:lineno - 1] + lines[end_lineno:]
        if construct_fn is not None and len(construct_fn.body) == 1:
            new_lines.insert(construct_fn.lineno, indent + "pass")

    elif kind == "move_step":
        step_index = int(op["step_index"])
        direction = int(op["direction"])  # -1 (up) or +1 (down)
        stmts = construct_fn.body
        target_index = step_index + direction
        if not (0 <= step_index < len(stmts) and 0 <= target_index < len(stmts)):
            return {"ok": False, "error": "Step index out of range."}
        a_idx, b_idx = sorted((step_index, target_index))
        st_a, st_b = stmts[a_idx], stmts[b_idx]
        a_lo, a_hi = st_a.lineno - 1, st_a.end_lineno or st_a.lineno
        b_lo, b_hi = st_b.lineno - 1, st_b.end_lineno or st_b.lineno
        block_a = lines[a_lo:a_hi]
        between = lines[a_hi:b_lo]
        block_b = lines[b_lo:b_hi]
        new_lines = lines[:a_lo] + block_b + between + block_a + lines[b_hi:]

    elif kind.startswith("css_"):
        from datacut.utils.visual_css import apply_css_operation
        try:
            new_lines = apply_css_operation(tree, lines, construct_fn, op)
        except (ValueError, KeyError) as exc:
            return {"ok": False, "error": str(exc).strip("'\"")}

    else:
        return {"ok": False, "error": f"Unknown visual operation: {kind!r}"}

    new_source = "\n".join(new_lines) + ("\n" if had_trailing_nl else "")

    # Safety gate: never return syntactically invalid Python
    try:
        ast.parse(new_source)
    except SyntaxError as exc:
        return {
            "ok": False,
            "error": f"Generated edit caused SyntaxError (line {exc.lineno}): {exc.msg}",
        }

    model = parse_scene_visual_model(new_source, scene_name)
    return {"ok": True, "source": new_source, "model": model}


def inspect_live_scene_layout(scene: Any, detailed: bool = True) -> dict[str, Any]:
    """Project live top-level scene mobjects into normalized [0..1] canvas bounds.

    Uses the exact same view + perspective projection as `project_point.wgsl`, so
    bounding boxes stay pixel-accurate even when the camera frame is rotated in 3D,
    zoomed, panned, tilted, or when mobjects are fixed in frame.

    Not `detailed`, while the scene moves, only the top-level mobjects are given, from the
    corners of their cached bounding boxes: a walk through every family's points on every
    frame takes the time the frames need, the same thread drawing them
    """
    if scene is None or not hasattr(scene, "frame"):
        return {"objects": [], "frame_width": 14.222, "frame_height": 8.0}
    import numpy as np

    frame = scene.frame
    fw = max(float(frame.get_width()), 1e-6)
    fh = max(float(frame.get_height()), 1e-6)
    frame_scale = max(float(frame.get_scale()), 1e-8)
    unit_w = max(fw / frame_scale, 1e-6)
    unit_h = max(fh / frame_scale, 1e-6)
    focal = max(float(frame.get_focal_distance()), 1e-6)
    view = np.asarray(frame.get_view_matrix(), dtype=float)
    rescale = np.array([2.0 / unit_w, 2.0 / unit_h, frame_scale / focal], dtype=float)

    ignore = set()
    for attr in ("selection", "selection_highlight", "selection_rectangle", "crosshair", "information_label", "color_palette"):
        mob = getattr(scene, attr, None)
        if mob is not None:
            ignore.add(id(mob))
    ignore.add(id(frame))

    def _project_points_to_uv(pts: np.ndarray, fixed_in_frame: bool) -> tuple[float, float, float, float] | None:
        if pts is None or len(pts) == 0:
            return None
        pts = np.asarray(pts, dtype=float)
        if pts.ndim != 2 or pts.shape[1] < 3:
            return None
        if len(pts) > 256:
            step = max(1, len(pts) // 256)
            pts = pts[::step]
        if fixed_in_frame:
            vpts = pts[:, :3]
        else:
            ones = np.ones((len(pts), 1), dtype=float)
            vpts = (np.hstack([pts[:, :3], ones]) @ view.T)[:, :3]
        scaled = vpts * rescale
        w = 1.0 - scaled[:, 2]
        valid = w > 1e-3
        if not np.any(valid):
            return None
        ndc_x = scaled[valid, 0] / w[valid]
        ndc_y = scaled[valid, 1] / w[valid]
        us = (ndc_x + 1.0) * 0.5
        vs = (1.0 - ndc_y) * 0.5
        return float(np.min(us)), float(np.min(vs)), float(np.max(us)), float(np.max(vs))

    def _project_box3d_to_uv(bb: np.ndarray, fixed_in_frame: bool) -> list[list[float] | None] | None:
        if bb is None or len(bb) < 3:
            return None
        x0, y0, z0 = float(bb[0][0]), float(bb[0][1]), float(bb[0][2])
        x1, y1, z1 = float(bb[2][0]), float(bb[2][1]), float(bb[2][2])
        corners = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ], dtype=float)
        if fixed_in_frame:
            vpts = corners
        else:
            ones = np.ones((8, 1), dtype=float)
            vpts = (np.hstack([corners, ones]) @ view.T)[:, :3]
        scaled = vpts * rescale
        ws = 1.0 - scaled[:, 2]
        out: list[list[float] | None] = []
        valid_count = 0
        for i in range(8):
            w = float(ws[i])
            if w <= 1e-3:
                out.append(None)
            else:
                ndc_x = float(scaled[i, 0]) / w
                ndc_y = float(scaled[i, 1]) / w
                out.append([round((ndc_x + 1.0) * 0.5, 4), round((1.0 - ndc_y) * 0.5, 4)])
                valid_count += 1
        return out if valid_count >= 2 else None

    def _collect_mob_entry(m: Any, sub_path: list[int], depth: int, budget: list[int]) -> list[dict[str, Any]]:
        out_subs: list[dict[str, Any]] = []
        subs = getattr(m, "submobjects", None) or []
        if not subs or depth > 6 or budget[0] <= 0:
            return out_subs
        for s_i, sm in enumerate(subs):
            if budget[0] <= 0:
                break
            try:
                s_bb = sm.get_bounding_box()
                s_pts = sm.get_all_points()
                if s_pts is None or len(s_pts) == 0:
                    s_pts = np.array([
                        [x, y, z]
                        for x in (s_bb[0][0], s_bb[2][0])
                        for y in (s_bb[0][1], s_bb[2][1])
                        for z in (s_bb[0][2], s_bb[2][2])
                    ], dtype=float)
                s_fixed = bool(sm.is_fixed_in_frame()) if hasattr(sm, "is_fixed_in_frame") else False
                s_uv = _project_points_to_uv(s_pts, s_fixed)
                if s_uv is None:
                    continue
                s_center = sm.get_center()
                s_is_3d = bool((float(s_bb[2][2]) - float(s_bb[0][2])) > 1e-3)
                s_box3d = _project_box3d_to_uv(s_bb, s_fixed) if s_is_3d else None
                cur_path = sub_path + [s_i]
                budget[0] -= 1
                sub_entry: dict[str, Any] = {
                    "sub_path": cur_path,
                    "depth": depth,
                    "type": type(sm).__name__,
                    "hidden": bool(getattr(sm, "hidden", False)),
                    "is_3d": s_is_3d,
                    "center": [round(float(s_center[0]), 3), round(float(s_center[1]), 3), round(float(s_center[2]), 3)],
                    "bb_min": [round(float(s_bb[0][0]), 3), round(float(s_bb[0][1]), 3), round(float(s_bb[0][2]), 3)],
                    "bb_max": [round(float(s_bb[2][0]), 3), round(float(s_bb[2][1]), 3), round(float(s_bb[2][2]), 3)],
                    "uv": [round(s_uv[0], 4), round(s_uv[1], 4), round(s_uv[2], 4), round(s_uv[3], 4)],
                }
                if s_box3d is not None:
                    sub_entry["box3d"] = s_box3d
                out_subs.append(sub_entry)
                if depth < 6 and budget[0] > 0:
                    out_subs.extend(_collect_mob_entry(sm, cur_path, depth + 1, budget))
            except Exception:
                continue
        return out_subs

    items = []
    for idx, mob in enumerate(getattr(scene, "mobjects", [])):
        if id(mob) in ignore:
            continue
        try:
            bb = mob.get_bounding_box()
            pts = mob.get_all_points() if detailed else None
            if pts is None or len(pts) == 0:
                xs = [bb[0][0], bb[2][0]]
                ys = [bb[0][1], bb[2][1]]
                zs = [bb[0][2], bb[2][2]]
                pts = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=float)
            fixed = bool(mob.is_fixed_in_frame()) if hasattr(mob, "is_fixed_in_frame") else False
            uv = _project_points_to_uv(pts, fixed)
            if uv is None:
                continue
            center = mob.get_center()
            is_3d = bool((float(bb[2][2]) - float(bb[0][2])) > 1e-3)
            box3d = _project_box3d_to_uv(bb, fixed) if is_3d else None
            sub_items = _collect_mob_entry(mob, [], 1, [256]) if detailed else []
            item_entry: dict[str, Any] = {
                "index": idx,
                "type": type(mob).__name__,
                "hidden": bool(getattr(mob, "hidden", False)),
                "is_3d": is_3d,
                "fixed_in_frame": fixed,
                "center": [round(float(center[0]), 3), round(float(center[1]), 3), round(float(center[2]), 3)],
                "bb_min": [round(float(bb[0][0]), 3), round(float(bb[0][1]), 3), round(float(bb[0][2]), 3)],
                "bb_max": [round(float(bb[2][0]), 3), round(float(bb[2][1]), 3), round(float(bb[2][2]), 3)],
                "uv": [round(uv[0], 4), round(uv[1], 4), round(uv[2], 4), round(uv[3], 4)],
                "submobjects": sub_items,
            }
            if box3d is not None:
                item_entry["box3d"] = box3d
            items.append(item_entry)
        except Exception:
            continue
    try:
        inv_view = np.linalg.inv(view)
    except Exception:
        inv_view = np.eye(4, dtype=float)
    try:
        cam_euler = [round(float(a), 5) for a in frame.get_euler_angles()]
    except Exception:
        cam_euler = [0.0, 0.0, 0.0]
    try:
        cam_center = [round(float(c), 5) for c in frame.get_center()]
    except Exception:
        cam_center = [0.0, 0.0, 0.0]
    camera_info = {
        "view": np.round(view, 6).tolist(),
        "inv_view": np.round(inv_view, 6).tolist(),
        "rescale": np.round(rescale, 6).tolist(),
        "center": cam_center,
        "euler": cam_euler,
    }
    bg_hex = None
    try:
        rgba = getattr(getattr(scene, "camera", None), "background_rgba", None)
        if rgba is not None and len(rgba) >= 3:
            r, g, b = [max(0, min(255, int(round(float(c) * 255)))) for c in rgba[:3]]
            bg_hex = f"#{r:02X}{g:02X}{b:02X}"
    except Exception:
        bg_hex = None
    if not bg_hex:
        try:
            from datacut.brand import Brand
            bg_hex = Brand.current().background
        except Exception:
            bg_hex = None
    return {
        "objects": items,
        "frame_width": round(fw, 4),
        "frame_height": round(fh, 4),
        "detailed": bool(detailed),
        "background_color": bg_hex,
        "camera": camera_info,
    }


def live_scene_is_moving(scene: Any, timeline: Any = None) -> bool:
    """Whether the live scene changes from frame to frame by itself: a play or wait under
    way, the past being played back, or, now, updaters or background tasks running and the
    scene not paused"""
    if scene is None:
        return False
    if timeline is not None:
        if getattr(timeline, "playing", False) or getattr(timeline, "advancing", False):
            return True
        if getattr(timeline, "browsing", False):
            return False
    if getattr(scene, "paused", False):
        return False
    try:
        # A mobject which follows the clock but has nothing more to show, the subtitles once
        # the narration is over say, does not keep the scene moving, see Scene.live_scene_moves
        if scene.live_scene_moves():
            return True
    except Exception:
        pass
    return any(not getattr(task, "done", False) for task in getattr(scene, "tasks", None) or [])



def _live_layout_signature(scene: Any) -> str:
    """What a detailed layout depends on, besides edits: the moment shown, the mobjects and
    the camera"""
    try:
        import numpy as np
        frame = scene.frame
        view = np.asarray(frame.get_view_matrix(), dtype=float)
        parts = (
            round(float(scene.time), 4),
            tuple(id(m) for m in scene.mobjects),
            round(float(frame.get_width()), 5),
            round(float(frame.get_height()), 5),
            tuple(np.round(view.ravel(), 5).tolist()),
        )
        return str(hash(parts))
    except Exception:
        return ""


def live_editor_tick(
    want_layout: bool = True,
    previous_signature: str = "",
    force_detailed: bool = False,
) -> str:
    """
    What the browser visual editor follows the live scene by, as JSON, called many times a
    second from the page, on the thread that draws the scene, so it is kept cheap:

    - the timeline's time, whether the past is playing, whether the scene moves by itself
      and whether it is paused, always;
    - while the scene moves, and `want_layout`, a light layout, see inspect_live_scene_layout;
    - while it is still, a detailed layout only when `force_detailed` or something it
      depends on changed since `previous_signature`, which the result gives back.
    """
    import json
    from datacut.scene.timeline import active_timeline

    timeline = active_timeline()
    scene = timeline.scene if timeline is not None else None
    moving = live_scene_is_moving(scene, timeline)
    result: dict[str, Any] = {
        "timeline_time": round(float(timeline.time), 3) if timeline is not None else None,
        "timeline_duration": round(float(timeline.duration), 3) if timeline is not None else None,
        "timeline_playing": bool(getattr(timeline, "playing", False)) if timeline is not None else False,
        "timeline_browsing": bool(getattr(timeline, "browsing", False)) if timeline is not None else False,
        "live_moving": bool(moving),
        "scene_paused": bool(getattr(scene, "paused", False)) if scene is not None else False,
    }
    if scene is None:
        return json.dumps(result)
    if moving:
        if want_layout:
            result["layout"] = inspect_live_scene_layout(scene, detailed=False)
        result["signature"] = ""
    else:
        signature = _live_layout_signature(scene)
        if force_detailed or not signature or signature != previous_signature:
            result["layout"] = inspect_live_scene_layout(scene, detailed=True)
        result["signature"] = signature
    return json.dumps(result)


def toggle_live_playback() -> str:
    """
    The visual editor's play/pause button: pauses whatever moves, the past playing back or
    the live scene running on after construct (its updaters, background animations and
    scheduled calls), and plays again what was paused. A still scene is played back from
    its start, or from the moment shown in the past. 'need_run' when there is nothing to
    play, else 'playing' or 'paused'.
    """
    from datacut.scene.timeline import active_timeline

    timeline = active_timeline()
    if timeline is None:
        return "need_run"
    scene = timeline.scene
    if timeline.playing:
        timeline.pause()
        return "paused"
    if not timeline.browsing:
        if scene.paused:
            scene.resume()
            return "playing"
        if live_scene_is_moving(scene, timeline):
            scene.pause()
            return "paused"
    if not timeline.snapshots:
        return "need_run"
    # A paused scene played back from the past must run on once the playback reaches now
    if scene.paused:
        scene.resume()
    if timeline.time >= timeline.duration - 0.05:
        timeline.seek(0.0)
    elif not timeline.browsing:
        timeline.seek(timeline.time)
    timeline.play()
    return "playing"


# ---------------------------------------------------------------------------
# The render queue's view of the timeline: chapters to export, and playing a stretch of
# the past while the page records the canvas
# ---------------------------------------------------------------------------

def timeline_chapters() -> str:
    """
    JSON of the last run's chapters, each play or wait with where it starts and ends on the
    scene's clock: {"scene", "duration", "chapters": [{"index", "label", "kind", "start", "end"}]}
    """
    from datacut.scene.timeline import active_timeline, short_label

    timeline = active_timeline()
    if timeline is None or not timeline.snapshots:
        return json.dumps({"scene": None, "duration": 0.0, "chapters": []})
    duration = float(timeline.duration)
    checkpoints = timeline.checkpoints
    chapters = []
    for i, checkpoint in enumerate(checkpoints):
        end = float(checkpoints[i + 1].time) if i + 1 < len(checkpoints) else duration
        chapters.append({
            "index": i,
            "label": short_label(checkpoint.label),
            "kind": checkpoint.kind,
            "start": round(float(checkpoint.time), 4),
            "end": round(end, 4),
        })
    return json.dumps({
        "scene": type(timeline.scene).__name__,
        "duration": round(duration, 4),
        "chapters": chapters,
    })


def timeline_seek(t: float) -> bool:
    """Show the moment `t` of the last run, paused there. False if there is no such past."""
    from datacut.scene.timeline import active_timeline

    timeline = active_timeline()
    if timeline is None or not timeline.snapshots:
        return False
    if timeline.playing:
        timeline.pause()
    return bool(timeline.seek(max(0.0, float(t))))


def set_browser_fixed_fps(fps: float | None) -> None:
    """
    Runs scenes from now on with the clock moving 1/fps a frame, silently, instead of by the
    browser's own time: before a video is exported, for the timeline to keep exactly the
    frames the video needs, see Scene.browser_fixed_dt. None goes back to the browser's time.
    """
    from datacut.scene.scene import Scene
    Scene.browser_fixed_dt = (1.0 / float(fps)) if fps else None


def timeline_render_frame(t: float) -> bool:
    """
    Shows the moment `t` of the last run for a video's frame: drawn, with no timeline bar
    over it. False if there is no such past (or `t` is now, which is then drawn as it is).
    """
    from datacut.scene.timeline import active_timeline

    timeline = active_timeline()
    if timeline is None or not timeline.snapshots:
        return False
    timeline.suppress_overlay = True
    timeline._hide_overlay()
    if timeline.playing:
        timeline.pause()
    shown = bool(timeline.seek(max(0.0, float(t))))
    scene = timeline.scene
    if scene is not None:
        # Drawn now, whether in the past or back at now, without the bar
        timeline._hide_overlay()
        scene.draw_frame(force_draw=True)
    return shown


def timeline_end_render() -> None:
    """After a video's frames: the timeline bar is drawn again, see timeline_render_frame"""
    from datacut.scene.timeline import active_timeline

    timeline = active_timeline()
    if timeline is not None:
        timeline.suppress_overlay = False


def timeline_play_from(t: float) -> bool:
    """Play the last run on from `t`, in time and with its sound, as the page records it"""
    from datacut.scene.timeline import active_timeline

    timeline = active_timeline()
    if timeline is None or not timeline.snapshots:
        return False
    scene = timeline.scene
    if timeline.playing:
        timeline.pause()
    if getattr(scene, "paused", False):
        scene.resume()
    if float(t) >= timeline.duration - 1e-3:
        return False
    if not timeline.seek(max(0.0, float(t))):
        return False
    timeline.play()
    return True


def timeline_position() -> str:
    """JSON of where the timeline is: {"time", "duration", "playing", "browsing"}"""
    from datacut.scene.timeline import active_timeline

    timeline = active_timeline()
    if timeline is None:
        return json.dumps({"time": 0.0, "duration": 0.0, "playing": False, "browsing": False})
    return json.dumps({
        "time": round(float(timeline.time), 4),
        "duration": round(float(timeline.duration), 4),
        "playing": bool(timeline.playing),
        "browsing": bool(timeline.browsing),
    })


def timeline_stop_playing(go_live: bool = True) -> None:
    """Pause playing the past, and with go_live back to now"""
    from datacut.scene.timeline import active_timeline

    timeline = active_timeline()
    if timeline is None:
        return
    if timeline.playing:
        timeline.pause()
    if go_live and timeline.browsing:
        timeline.go_live()


def _resolve_live_mob(scene: Any, mob_ref: int | list[int]) -> Any:
    """Resolve a live mobject from either a top-level index or a `[top_idx, s0, s1, ...]` path."""
    if scene is None:
        return None
    mobs = getattr(scene, "mobjects", None)
    if not mobs:
        return None
    if isinstance(mob_ref, (list, tuple)):
        if not mob_ref:
            return None
        top = int(mob_ref[0])
        if top < 0 or top >= len(mobs):
            return None
        cur = mobs[top]
        for sub_i in mob_ref[1:]:
            subs = getattr(cur, "submobjects", None) or []
            si = int(sub_i)
            if si < 0 or si >= len(subs):
                return None
            cur = subs[si]
        return cur
    idx = int(mob_ref)
    if idx < 0 or idx >= len(mobs):
        return None
    return mobs[idx]


def _resolve_live_target(scene: Any, mob_ref: int | list[int] | dict[str, Any]) -> Any:
    """Resolve a single live mobject or a virtual group of live mobjects ({'group': [...]})"""
    if isinstance(mob_ref, dict) and "group" in mob_ref:
        refs = mob_ref.get("group") or []
        members = []
        seen_ids = set()
        for r in refs:
            m = _resolve_live_target(scene, r)
            if m is None:
                continue
            if hasattr(m, "submobjects") and isinstance(r, dict) and "group" in r:
                for sm in m.submobjects:
                    if id(sm) not in seen_ids:
                        seen_ids.add(id(sm))
                        members.append(sm)
            elif id(m) not in seen_ids:
                seen_ids.add(id(m))
                members.append(m)
        if not members:
            return None
        from datacut.mobject.mobject import Group
        return Group(*members)
    return _resolve_live_mob(scene, mob_ref)


def preview_live_object_move(scene: Any, mob_ref: int | list[int] | dict[str, Any], position: list[float]) -> bool:
    """Move a live scene mobject (or nested submobject / multi-object group) immediately on the WebGPU canvas."""
    mob = _resolve_live_target(scene, mob_ref)
    if mob is None:
        return False
    import numpy as np
    px = float(position[0])
    py = float(position[1])
    pz = float(position[2]) if len(position) > 2 else float(mob.get_center()[2])
    mob.move_to(np.array([px, py, pz], dtype=float))
    if hasattr(scene, "update_frame"):
        scene.update_frame(force_draw=True)
    return True


def preview_live_object_scale(scene: Any, mob_ref: int | list[int] | dict[str, Any], factor: float, axis: str = "ALL") -> bool:
    """Scale (uniformly or stretched along X/Y/Z) a live scene mobject or group immediately on the WebGPU canvas."""
    mob = _resolve_live_target(scene, mob_ref)
    if mob is None:
        return False
    f = max(0.05, float(factor))
    ax = str(axis or "ALL").upper()
    dim_map = {"X": 0, "Y": 1, "Z": 2}
    if ax in dim_map:
        mob.stretch(f, dim_map[ax])
    else:
        mob.scale(f)
    if hasattr(scene, "update_frame"):
        scene.update_frame(force_draw=True)
    return True


def preview_live_object_rotate(scene: Any, mob_ref: int | list[int] | dict[str, Any], delta_rad: float, axis: str = "Z") -> bool:
    """Rotate a live scene mobject or group immediately on the WebGPU canvas around X, Y, or Z."""
    mob = _resolve_live_target(scene, mob_ref)
    if mob is None:
        return False
    import numpy as np
    ax = str(axis or "Z").upper()
    axis_vec = {
        "X": np.array([1.0, 0.0, 0.0], dtype=float),
        "Y": np.array([0.0, 1.0, 0.0], dtype=float),
        "Z": np.array([0.0, 0.0, 1.0], dtype=float),
    }.get(ax, np.array([0.0, 0.0, 1.0], dtype=float))
    mob.rotate(float(delta_rad), axis=axis_vec)
    if hasattr(scene, "update_frame"):
        scene.update_frame(force_draw=True)
    return True


# ---------------------------------------------------------------------------
# Live previews of inspector parameters
# ---------------------------------------------------------------------------
#
# Like the move, scale and rotate gizmos, changing a parameter in the inspector
# shows its effect on the canvas before the code changes: the mobject is built
# again with the new arguments and put in the place of the live one, which is
# kept aside untouched. Reverting puts it back; applying edits the code, and the
# scene runs again from it. A text that does not compile shows what was there.

# (id(scene), top index) -> {"original", "current", "base_key"}
_MOB_PREVIEWS: dict[tuple[int, int], dict[str, Any]] = {}
# (id(scene), target key, effect index) -> {"target", "original", "current"}
_VFX_PREVIEWS: dict[tuple[int, str, int], dict[str, Any]] = {}
# What the code as written builds, by its arguments, to see how the scene moved it since
_PREVIEW_BASES: dict[str, Any] = {}


def _preview_env(scene: Any, refs: dict[str, Any] | None) -> dict[str, Any]:
    """Names a preview's arguments are evaluated with: datacut's, numpy, and the scene's mobjects by variable."""
    import math
    import numpy as np
    import datacut
    import sys
    env: dict[str, Any] = dict(vars(datacut))
    # The scene's own module: the project's classes and helpers it imports or defines
    scene_mod = sys.modules.get(type(scene).__module__) if scene is not None else None
    if scene_mod is not None and scene_mod is not datacut:
        env.update({k: v for k, v in vars(scene_mod).items() if not k.startswith("__")})
    env.update({"np": np, "math": math, "numpy": np})
    for var, ref in (refs or {}).items():
        try:
            mob = _resolve_live_mob(scene, ref)
        except Exception:
            mob = None
        if mob is not None:
            # A mobject being previewed is still its original to the others
            st = _MOB_PREVIEWS.get((id(scene), int(ref[0] if isinstance(ref, (list, tuple)) else ref)))
            if st is not None and mob is st["current"] and not (isinstance(ref, (list, tuple)) and len(ref) > 1):
                mob = st["original"]
            env[var] = mob
    if scene is not None:
        env.setdefault("self", scene)
    return env


def _eval_arg(src: str, env: dict[str, Any]) -> Any:
    return eval(compile(str(src), "<inspector>", "eval"), env)


def _split_arg_sources(args: list[str]) -> list[str]:
    """
    The arguments a list of sources stands for: one source may hold several, as the
    vertices of a Polygon written `[0, 0, 0], [1, 0, 0], [0, 1, 0]`, which as one
    expression would be a single tuple.
    """
    if not args:
        return []
    try:
        call = ast.parse("f(" + ", ".join(str(a) for a in args) + ")", mode="eval").body
    except SyntaxError:
        return [str(a) for a in args]
    if not isinstance(call, ast.Call) or call.keywords:
        return [str(a) for a in args]
    return [("*" + ast.unparse(a.value)) if isinstance(a, ast.Starred) else ast.unparse(a) for a in call.args]


async def _build_from_call(
    class_name: str,
    args: list[str],
    kwargs: dict[str, str],
    constructor: dict[str, Any] | None,
    env: dict[str, Any],
) -> Any:
    """What `Class(*args, **kwargs)`, or its redirect `receiver.method(...)`, builds."""
    import inspect
    import sys
    if class_name == "MarkupText":
        import xml.etree.ElementTree as ET
        text_src = args[0] if args else kwargs.get("text")
        if text_src is not None:
            ET.fromstring(f"<markup>{_eval_arg(text_src, env)}</markup>")
    pos = []
    for src in _split_arg_sources(args):
        if src.startswith("*") and not src.startswith("**"):
            pos.extend(_eval_arg(src[1:], env))
        else:
            pos.append(_eval_arg(src, env))
    kw = {k: _eval_arg(v, env) for k, v in kwargs.items()}
    via = (constructor or {}).get("callable")
    receiver = (constructor or {}).get("receiver")
    if via and receiver:
        target = _eval_arg(receiver, env)
        func = getattr(target, via)
    elif via:
        func = env.get(via)
        if func is None:
            raise NameError(f"{via} is not in datacut")
    else:
        func = env.get(class_name)
        if func is None:
            raise NameError(f"{class_name} is not in datacut")
        if sys.platform == "emscripten" and hasattr(func, "create"):
            func = func.create
    result = func(*pos, **kw)
    if inspect.isawaitable(result):
        result = await result
    return result


def _match_placement(new: Any, base: Any, live: Any) -> None:
    """Move and size `new` as the scene moved and sized what the code first built, `base`, into `live`."""
    try:
        bw, lw = float(base.get_width()), float(live.get_width())
        bh, lh = float(base.get_height()), float(live.get_height())
        if bw > 1e-6 and lw > 1e-6:
            ratio = lw / bw
        elif bh > 1e-6 and lh > 1e-6:
            ratio = lh / bh
        else:
            ratio = 1.0
        if abs(ratio - 1.0) > 1e-4:
            new.scale(ratio, about_point=base.get_center())
        new.shift(live.get_center() - base.get_center())
    except Exception:
        pass
    try:
        if live.is_fixed_in_frame() and not new.is_fixed_in_frame():
            new.fix_in_frame()
    except Exception:
        pass
    try:
        if getattr(live, "z_index", 0) != getattr(new, "z_index", 0):
            new.set_z_index(live.z_index)
    except Exception:
        pass
    for eff in list(getattr(live, "_vfx_effects", None) or []):
        try:
            new.add_vfx(getattr(eff, "_source_effect", None) or eff)
        except Exception:
            pass


def _top_index(mob_ref: Any) -> int:
    return int(mob_ref[0]) if isinstance(mob_ref, (list, tuple)) else int(mob_ref)


def _swap_live(scene: Any, top: int, new: Any) -> dict[str, Any]:
    """Put `new` where the scene's mobject `top` is, keeping the original aside."""
    key = (id(scene), top)
    st = _MOB_PREVIEWS.get(key)
    mobs = scene.mobjects
    if st is None or top >= len(mobs) or mobs[top] is not st["current"]:
        st = {"original": mobs[top], "current": mobs[top]}
        _MOB_PREVIEWS[key] = st
    mobs[top] = new
    st["current"] = new
    try:
        scene.id_to_mobject_map.update({id(sm): sm for sm in new.get_family()})
    except Exception:
        pass
    return st


def _redraw(scene: Any) -> None:
    if hasattr(scene, "update_frame"):
        try:
            scene.update_frame(force_draw=True)
        except TypeError:
            scene.update_frame()


def _restore_mob(scene: Any, top: int) -> bool:
    st = _MOB_PREVIEWS.pop((id(scene), top), None)
    if st is None:
        return False
    mobs = scene.mobjects
    if top < len(mobs) and mobs[top] is st["current"]:
        mobs[top] = st["original"]
        return True
    return False


def _preview_bound_violation(class_name: str, constructor: Any, payload: dict[str, Any], env: dict[str, Any]) -> str | None:
    """A previewed argument that crosses its parameter's limits (a negative radius, a font size of 0)."""
    from datacut.utils import editor_signatures as es
    try:
        via = (constructor or {}).get("via") if isinstance(constructor, dict) else None
        if via:
            red = next((r for r in es.redirect_specs(es.find_class(class_name)) if r["via"] == via), None)
            specs = red["params"] if red else []
        else:
            cls = es.find_class(class_name) or env.get(class_name)
            specs = es.param_specs(cls) if cls is not None else []
    except Exception:
        return None
    if not specs:
        return None

    conflict = es.call_conflict(specs, len(payload.get("args") or []), (payload.get("kwargs") or {}).keys())
    if conflict:
        return conflict

    def value(src: Any) -> Any:
        try:
            return _eval_arg(src, env)
        except Exception:
            return None  # the build reports it

    args = [value(a) for a in payload.get("args") or []]
    kwargs = {k: value(v) for k, v in (payload.get("kwargs") or {}).items()}
    return es.call_bound_violation(specs, args, kwargs)


async def preview_live_object_params_async(scene: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """
    Show a mobject as other arguments would build it.

    payload: mob_ref (live index or path, its top one is swapped), class_name,
    args / kwargs (Python source, as the inspector would write them), original_args /
    original_kwargs (as the code has them now), constructor (the redirect it is built
    with, if any) and refs ({variable: live index} of the scene's other mobjects).
    Returns {"ok": True} or {"ok": False, "error"}, the mobject shown as it was.
    """
    if scene is None:
        return {"ok": False, "error": "No live scene."}
    top = _top_index(payload.get("mob_ref", 0))
    if top < 0 or top >= len(scene.mobjects):
        return {"ok": False, "error": "The mobject is not in the scene at this time."}
    st = _MOB_PREVIEWS.get((id(scene), top))
    live = st["original"] if st is not None and scene.mobjects[top] is st["current"] else scene.mobjects[top]
    env = _preview_env(scene, payload.get("refs"))
    class_name = str(payload.get("class_name") or "")
    constructor = payload.get("constructor") or None
    try:
        err = _preview_bound_violation(class_name, constructor, payload, env)
        if err:
            raise ValueError(err)
        new = await _build_from_call(class_name, list(payload.get("args") or []), dict(payload.get("kwargs") or {}), constructor, env)
        validate = getattr(new, "editor_validate", None)
        if callable(validate):
            # What building does not check, a shader compiling, say: raises if it does not
            res = validate()
            if inspect.isawaitable(res):
                await res
        base_key = json.dumps([class_name, payload.get("original_args"), payload.get("original_kwargs"), constructor], sort_keys=True, default=str)
        base = _PREVIEW_BASES.get(base_key)
        if base is None:
            base = await _build_from_call(
                class_name,
                list(payload.get("original_args") or []),
                dict(payload.get("original_kwargs") or {}),
                constructor, env,
            )
            if len(_PREVIEW_BASES) > 64:
                _PREVIEW_BASES.clear()
            _PREVIEW_BASES[base_key] = base
    except Exception as exc:
        if _restore_mob(scene, top):
            _redraw(scene)
        msg = str(exc).strip() or type(exc).__name__
        return {"ok": False, "error": msg[:257] + "..." if len(msg) > 260 else msg}
    _match_placement(new, base, live)
    _swap_live(scene, top, new)
    _redraw(scene)
    return {"ok": True}


async def preview_live_object_params_json(scene: Any, payload_json: str) -> str:
    return json.dumps(await preview_live_object_params_async(scene, json.loads(payload_json)))


def preview_live_object_method(scene: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """
    Show a mobject as a method call would leave it, mob.set_opacity(0.5) say: on a copy
    of the live one, which stays aside. payload: mob_ref, method, args, kwargs, refs.
    """
    if scene is None:
        return {"ok": False, "error": "No live scene."}
    ref = payload.get("mob_ref", 0)
    top = _top_index(ref)
    if top < 0 or top >= len(scene.mobjects):
        return {"ok": False, "error": "The mobject is not in the scene at this time."}
    st = _MOB_PREVIEWS.get((id(scene), top))
    original = st["original"] if st is not None and scene.mobjects[top] is st["current"] else scene.mobjects[top]
    env = _preview_env(scene, payload.get("refs"))
    try:
        new = original.copy()
        target = new
        for i in (list(ref)[1:] if isinstance(ref, (list, tuple)) else []):
            target = target.submobjects[int(i)]
        args = [_eval_arg(a, env) for a in (payload.get("args") or [])]
        kwargs = {k: _eval_arg(v, env) for k, v in (payload.get("kwargs") or {}).items()}
        from datacut.utils import editor_signatures as es
        mspec = next((m for m in es.method_specs(type(target)) if m["name"] == str(payload["method"])), None)
        err = es.call_bound_violation(mspec["params"], args, kwargs) if mspec else None
        if err:
            raise ValueError(err)
        getattr(target, str(payload["method"]))(*args, **kwargs)
    except Exception as exc:
        if _restore_mob(scene, top):
            _redraw(scene)
        return {"ok": False, "error": (str(exc).strip() or type(exc).__name__)[:260]}
    _swap_live(scene, top, new)
    _redraw(scene)
    return {"ok": True}


def preview_live_object_method_json(scene: Any, payload_json: str) -> str:
    return json.dumps(preview_live_object_method(scene, json.loads(payload_json)))


def _vfx_target(scene: Any, target_ref: Any) -> Any:
    if target_ref is None or target_ref == "frame":
        return getattr(scene, "frame", None) or getattr(getattr(scene, "camera", None), "frame", None)
    top = _top_index(target_ref)
    st = _MOB_PREVIEWS.get((id(scene), top))
    mob = _resolve_live_mob(scene, target_ref)
    if st is not None and mob is st["current"]:
        return st["original"]
    return mob


def preview_live_vfx_params(scene: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """
    Show a VFX with other parameters: a new effect takes the live one's place in its
    mobject's stack, which keeps the old one aside. payload: target_ref (a live index,
    or None for the camera frame), preset, kwargs, refs.
    """
    if scene is None:
        return {"ok": False, "error": "No live scene."}
    target_ref = payload.get("target_ref")
    target = _vfx_target(scene, target_ref)
    effects = getattr(target, "_vfx_effects", None) if target is not None else None
    preset = str(payload.get("preset") or "").split(".")[0]
    if not effects:
        return {"ok": False, "error": f"No live {preset} to preview."}
    tkey = "frame" if target_ref in (None, "frame") else json.dumps(target_ref)
    idx = None
    for i, eff in enumerate(effects):
        st = _VFX_PREVIEWS.get((id(scene), tkey, i))
        orig = st["original"] if st is not None and effects[i] is st["current"] else eff
        if getattr(orig, "name", None) == preset or type(orig).__name__ == preset:
            idx = i
            break
    if idx is None:
        return {"ok": False, "error": f"No live {preset} on this target."}
    key = (id(scene), tkey, idx)
    st = _VFX_PREVIEWS.get(key)
    if st is None or effects[idx] is not st["current"]:
        st = {"target": target, "original": effects[idx], "current": effects[idx]}
        _VFX_PREVIEWS[key] = st
    env = _preview_env(scene, payload.get("refs"))
    try:
        factory = env.get(preset) or type(st["original"])
        kwargs = {k: _eval_arg(v, env) for k, v in (payload.get("kwargs") or {}).items()}
        from datacut.utils import editor_signatures as es
        try:
            vspecs = es.param_specs(factory)
        except Exception:
            vspecs = []
        err = es.call_bound_violation(vspecs, [], kwargs)
        if err:
            raise ValueError(err)
        new = factory(**kwargs)
        new._source_effect = getattr(st["original"], "_source_effect", None)
        new.attach(target)
    except Exception as exc:
        effects[idx] = st["original"]
        _VFX_PREVIEWS.pop(key, None)
        _redraw(scene)
        return {"ok": False, "error": (str(exc).strip() or type(exc).__name__)[:260]}
    effects[idx] = new
    st["current"] = new
    _redraw(scene)
    return {"ok": True}


def preview_live_vfx_params_json(scene: Any, payload_json: str) -> str:
    return json.dumps(preview_live_vfx_params(scene, json.loads(payload_json)))


def revert_live_previews(scene: Any, mob_ref: Any = None) -> bool:
    """Put back what previews replaced: of one mobject (and its VFX) given mob_ref, else all of them."""
    changed = False
    if scene is not None:
        sid = id(scene)
        tops = [_top_index(mob_ref)] if mob_ref is not None else [k[1] for k in list(_MOB_PREVIEWS) if k[0] == sid]
        for top in tops:
            changed = _restore_mob(scene, top) or changed
        for key in [k for k in list(_VFX_PREVIEWS) if k[0] == sid]:
            if mob_ref is not None and key[1] != json.dumps(mob_ref) and key[1] != json.dumps([_top_index(mob_ref)]):
                continue
            st = _VFX_PREVIEWS.pop(key)
            effects = getattr(st["target"], "_vfx_effects", None) or []
            if key[2] < len(effects) and effects[key[2]] is st["current"]:
                effects[key[2]] = st["original"]
                changed = True
        if changed:
            _redraw(scene)
    return changed


def forget_live_previews() -> None:
    """The code now says what the previews showed, and the scene runs again from it."""
    _MOB_PREVIEWS.clear()
    _VFX_PREVIEWS.clear()

def _build_text_classes() -> set[str]:
    """Mobjects built from source they compile: a CompilableText parameter says so."""
    from datacut.utils.editor_signatures import param_specs
    from datacut.mobject.mobject import Mobject
    out = set()
    for name, cls in _classes_where(lambda c: issubclass(c, Mobject)).items():
        try:
            if any(sp["widget"] == "compilable_text" for sp in param_specs(cls)):
                out.add(name)
        except Exception:
            continue
    return out


_TEXT_MOBJECT_CLASSES = _LazyNames(_build_text_classes)


async def validate_text_mobject_async(
    class_name: str,
    text_value: str,
    kwargs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compile-check a text/markup/Typst/Tex/Code mobject before applying edits in Visual Mode.

    Returns `{"ok": True}` when Pango/Typst/Tex compiles cleanly, or
    `{"ok": False, "error": "..."}` on markup/syntax/font errors.
    """
    if class_name not in _TEXT_MOBJECT_CLASSES:
        return {"ok": False, "error": f"Unsupported text class: {class_name}"}
    try:
        import inspect
        import sys
        import datacut

        cls = getattr(datacut, class_name, None)
        if cls is None:
            return {"ok": False, "error": f"Class {class_name} is not available."}

        # Evaluate safe literal kwargs (font, font_size, language, etc.)
        eval_kw: dict[str, Any] = {}
        for k, v in (kwargs or {}).items():
            if k in ("text", "code", "tex_string", "content"):
                continue
            try:
                eval_kw[k] = ast.literal_eval(str(v))
            except Exception:
                # Try resolving Manim constants (e.g. WHITE, BLUE)
                if hasattr(datacut, str(v)):
                    eval_kw[k] = getattr(datacut, str(v))

        pos_args: list[Any]
        if class_name == "BulletedList":
            lines_list = [ln for ln in str(text_value).splitlines() if ln.strip()] or [""]
            pos_args = lines_list
        else:
            pos_args = [str(text_value)]

        # Strict XML well-formedness check for Pango MarkupText (catches unclosed/mismatched tags)
        if class_name == "MarkupText":
            import xml.etree.ElementTree as ET
            ET.fromstring(f"<markup>{text_value}</markup>")

        if sys.platform == "emscripten" and hasattr(cls, "create"):
            res = cls.create(*pos_args, **eval_kw)
            if inspect.isawaitable(res):
                await res
        else:
            cls(*pos_args, **eval_kw)
        return {"ok": True}
    except Exception as exc:
        msg = str(exc).strip() or type(exc).__name__
        # Keep the error concise and readable in the inspector
        if len(msg) > 260:
            msg = msg[:257] + "..."
        return {"ok": False, "error": msg}


# ---------------------------------------------------------------------------
# Custom User Class Discovery across all project modules
# ---------------------------------------------------------------------------

def _build_builtin_bases(test) -> set[str]:
    return set(_classes_where(test))


# What a project class derives from, to know what it is: every datacut class of each kind
_BUILTIN_MOBJECT_BASES = _LazyNames(lambda: _build_builtin_bases(lambda c: "Mobject" in _mro_names(c) or "Light" in _mro_names(c)))
_BUILTIN_ANIMATION_BASES = _LazyNames(lambda: _build_builtin_bases(lambda c: "Animation" in _mro_names(c)))
_BUILTIN_VFX_BASES = _LazyNames(lambda: _build_builtin_bases(lambda c: "PostProcessEffect" in _mro_names(c)) | {"VFXPreset"})
_BUILTIN_TASK_BASES = _LazyNames(lambda: _build_builtin_bases(lambda c: bool(_mro_names(c) & {"SceneTask", "BackgroundAnimation", "ScheduledCall"})) | {"SceneTask", "BackgroundAnimation", "ScheduledCall"})
_BUILTIN_MODIFIER_BASES = _LazyNames(lambda: _build_builtin_bases(lambda c: "Modifier" in _mro_names(c)) | {"Modifier"})
_BUILTIN_MATERIAL_BASES = _LazyNames(lambda: _build_builtin_bases(lambda c: bool(_mro_names(c) & {"PBRMaterial", "Material"})) | {"Material"})


def _path_to_module(path: str) -> str:
    clean = str(path or "").replace("\\", "/").lstrip("/")
    if clean.endswith(".py"):
        clean = clean[:-3]
    if clean.endswith("/__init__"):
        clean = clean[:-9]
    return clean.replace("/", ".")


def _extract_init_params(cls_node: ast.ClassDef) -> tuple[list[str], dict[str, str], list[dict[str, Any]]]:
    """Extract positional args, default kwargs, and VFX-style param specs from __init__."""
    init_fn = next(
        (n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"),
        None,
    )
    if init_fn is None:
        return [], {}, []
    args = init_fn.args
    all_pos = list(args.args)
    if all_pos and all_pos[0].arg == "self":
        all_pos = all_pos[1:]
    num_pos = len(all_pos)
    num_def = len(args.defaults)
    req_count = max(0, num_pos - num_def)

    defaults_map: dict[str, str] = {}
    params_list: list[dict[str, Any]] = []

    for i, a in enumerate(all_pos):
        if i >= req_count:
            def_node = args.defaults[i - req_count]
            def_src = _unparse(def_node)
            defaults_map[a.arg] = def_src
            params_list.append({"name": a.arg, "type": "code", "default": def_src})
        else:
            params_list.append({"name": a.arg, "type": "code", "default": None})

    for kw_arg, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        def_src = _unparse(kw_def) if kw_def is not None else None
        if def_src is not None:
            defaults_map[kw_arg.arg] = def_src
        params_list.append({"name": kw_arg.arg, "type": "code", "default": def_src})

    return [], defaults_map, params_list


def _module_type_aliases(tree: ast.Module) -> dict[str, str]:
    """Collect module-level type aliases like `TabularData = Annotated[Any, Widget("tabular_data")]`."""
    aliases: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.startswith("_"):
                continue
            val = node.value
            if isinstance(val, ast.Subscript) and isinstance(val.value, ast.Name) and val.value.id in ("Annotated", "Literal", "Union", "Optional"):
                aliases[name] = ast.unparse(val)
    return aliases


def _custom_init_specs(cls_node: ast.ClassDef, aliases: dict[str, str] | None = None) -> dict[str, Any]:
    """Editor specs of a project class's own __init__ parameters, read from its source."""
    from datacut.utils.editor_signatures import specs_from_source_function
    init_fn = next(
        (n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"),
        None,
    )
    if init_fn is None:
        return {"param_specs": [], "passes_kwargs": True, "super_kwargs": [], "super_positional": 0}
    try:
        specs, extra = specs_from_source_function(init_fn, cls_node.name, aliases=aliases)
    except Exception:
        return {"param_specs": [], "passes_kwargs": True, "super_kwargs": [], "super_positional": 0}
    return {"param_specs": specs, **extra}


def _builtin_first_param_type(ancestors: set[str]) -> str | None:
    """What the nearest datacut animation a project one derives from asks its mobject to be."""
    from datacut.utils.editor_signatures import find_class, param_specs
    for name in ancestors:
        cls = find_class(name)
        if isinstance(cls, type):
            try:
                specs = param_specs(cls)
            except Exception:
                continue
            base = specs[0].get("mobject_base") if specs and specs[0]["widget"] == "mobject" else None
            if base and base != "Mobject":
                return base
    return None


def _extract_first_param_annotation(cls_node: ast.ClassDef) -> str | None:
    """Return the type annotation name of the first non-self __init__ parameter, if any."""
    init_fn = next(
        (n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"),
        None,
    )
    if init_fn is None:
        return None
    all_pos = [a for a in init_fn.args.args if a.arg != "self"]
    if not all_pos or all_pos[0].annotation is None:
        return None
    ann = all_pos[0].annotation
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Attribute):
        return ann.attr
    return None


def _literal_or_none(node: ast.AST | None) -> Any:
    if node is None:
        return None
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _module_editor_meta(tree: ast.Module) -> dict[str, Any]:
    """A project module's `__all__` and `__editor_category__`, when written as literals."""
    meta: dict[str, Any] = {"all": None, "category": None}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "__all__":
                val = _literal_or_none(node.value)
                if isinstance(val, (list, tuple)):
                    meta["all"] = {str(v) for v in val}
            elif name == "__editor_category__":
                val = _literal_or_none(node.value)
                if isinstance(val, str):
                    meta["category"] = val
    return meta


def _decorator_name(dec: ast.AST) -> str:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return _unparse(target).split(".")[-1]


def _custom_class_editor_meta(
    node: ast.ClassDef,
    aliases: dict[str, ast.expr] | None = None,
    init_specs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    What a project class says to the editor in its source, as datacut's own do:
    `editor_category`, `@init_redirect(...)` and methods marked `@editor_method`.
    """
    from datacut.utils.editor_signatures import specs_from_source_function
    out: dict[str, Any] = {"category": None, "redirects": [], "editor_methods": [], "doc": ""}
    doc = ast.get_docstring(node)
    if doc:
        out["doc"] = doc.split("\n\n")[0][:300]
    methods_by_name: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for item in node.body:
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
            if item.targets[0].id == "editor_category":
                val = _literal_or_none(item.value)
                if isinstance(val, str):
                    out["category"] = val
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods_by_name[item.name] = item
            dec = next((d for d in item.decorator_list if _decorator_name(d) == "editor_method"), None)
            if dec is None:
                continue
            kw = {k.arg: _literal_or_none(k.value) for k in getattr(dec, "keywords", []) if k.arg}
            try:
                specs, _ = specs_from_source_function(item, node.name, aliases=aliases)
            except Exception:
                specs = []
            fdoc = ast.get_docstring(item) or ""
            out["editor_methods"].append({
                "name": item.name,
                "label": kw.get("label") or item.name,
                "category": kw.get("category") or "Methods",
                "animatable": kw.get("animatable", True) is not False,
                "owner": node.name,
                "doc": fdoc.split("\n\n")[0],
                "params": specs,
            })
    for dec in node.decorator_list:
        if not (isinstance(dec, ast.Call) and _decorator_name(dec) == "init_redirect"):
            continue
        args = [_literal_or_none(a) for a in dec.args]
        kw = {k.arg: _literal_or_none(k.value) for k in dec.keywords if k.arg}
        via = args[0] if args else kw.get("via")
        if not isinstance(via, str):
            continue
        receiver = via.rsplit(".", 1)[0] if "." in via else None
        callable_name = via.rsplit(".", 1)[-1]
        arg_map = kw.get("arg_map") or {}
        exclude = set(kw.get("exclude") or ())
        static = False
        redir_params: list[dict[str, Any]] = []
        if receiver == node.name and callable_name in methods_by_name:
            fn = methods_by_name[callable_name]
            static = any(_decorator_name(d) in ("classmethod", "staticmethod") for d in fn.decorator_list)
            try:
                own, has_varkw = specs_from_source_function(fn, via, aliases=aliases)
                redir_params = list(own)
                if has_varkw and init_specs:
                    seen_names = {s["name"] for s in redir_params}
                    mapped_back = set(arg_map.values())
                    for s in init_specs:
                        if s["name"] in seen_names or s["name"] in exclude or s["name"] in arg_map or s["name"] in mapped_back:
                            continue
                        if s.get("kind") == "var_positional" or s.get("required"):
                            continue
                        redir_params.append(dict(s, kind="keyword"))
            except Exception:
                redir_params = []
        out["redirects"].append({
            "via": via,
            "label": (args[1] if len(args) > 1 else kw.get("label")) or via,
            "receiver": receiver,
            "static": static,
            "callable": callable_name,
            "arg_map": arg_map,
            "returns": node.name,
            "params": redir_params,
        })
    return out


def _nearest_builtin_base(name: str, bases_by_name: dict[str, list[str]]) -> str | None:
    """The first datacut class up a project class's bases, breadth first as its MRO mostly goes."""
    from datacut.utils.editor_signatures import find_class
    queue = list(bases_by_name.get(name, []))
    seen = set()
    while queue:
        b = queue.pop(0)
        if b in seen:
            continue
        seen.add(b)
        if b in bases_by_name:
            queue.extend(bases_by_name[b])
        elif find_class(b) is not None:
            return b
    return None


def _custom_chain(cls_info: dict[str, Any], raw_classes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    The project classes a class derives from, nearest first along its first
    project base: what each takes, and what it hands on to the next.
    """
    by_name = {r["name"]: r for r in raw_classes}
    chain: list[dict[str, Any]] = []
    seen = {cls_info["name"]}
    cur = cls_info
    while True:
        parent = next((by_name[b] for b in cur.get("bases", []) if b in by_name and b not in seen), None)
        if parent is None:
            return chain
        seen.add(parent["name"])
        chain.append({
            "name": parent["name"],
            "param_specs": parent.get("param_specs", []),
            "passes_kwargs": parent.get("passes_kwargs", True),
            "super_kwargs": parent.get("super_kwargs", []),
            "super_positional": parent.get("super_positional", 0),
            "kw_calls": parent.get("kw_calls", []),
            "editor_methods": parent.get("editor_methods", []),
        })
        cur = parent


def discover_custom_classes(
    sources_by_path: dict[str, str],
    active_path: str = "main.py",
) -> dict[str, list[dict[str, Any]]]:
    """Scan all project Python modules and return custom DataCut classes for the Visual Gallery.

    Resolves inheritance transitively across modules without executing user code.
    """
    active_mod = _path_to_module(active_path)
    # First pass: collect every class definition with its base names and __init__ signature
    raw_classes: list[dict[str, Any]] = []
    for path, src in (sources_by_path or {}).items():
        if not str(path).endswith(".py") or not isinstance(src, str):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        mod_name = _path_to_module(path)
        mod_meta = _module_editor_meta(tree)
        mod_aliases = _module_type_aliases(tree)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            # Exposed: a public name, and in __all__ when the module has one
            exposed = not node.name.startswith("_") and (mod_meta["all"] is None or node.name in mod_meta["all"])
            bases = []
            for b in node.bases:
                if isinstance(b, ast.Name):
                    bases.append(b.id)
                elif isinstance(b, ast.Attribute):
                    bases.append(b.attr)
            pos_args, defaults, params = _extract_init_params(node)
            spec_info = _custom_init_specs(node, aliases=mod_aliases)
            class_meta = _custom_class_editor_meta(node, aliases=mod_aliases, init_specs=spec_info.get("param_specs"))
            try:
                from datacut.utils.editor_signatures import _required_args
                pos_args = _required_args(spec_info.get("param_specs") or [])
            except Exception:
                pass
            raw_classes.append({
                "exposed": exposed,
                "module_category": mod_meta["category"],
                **class_meta,
                "name": node.name,
                "bases": bases,
                "first_param_type": _extract_first_param_annotation(node),
                "path": path,
                "module": mod_name,
                "import_from": None if mod_name == active_mod else mod_name,
                "positional": pos_args,
                "defaults": defaults,
                "params": params,
                **spec_info,
            })

    # Transitive classification & ancestry across all discovered classes
    kind_by_name: dict[str, str] = {}
    ancestors_by_name: dict[str, set[str]] = {c["name"]: set(c["bases"]) for c in raw_classes}
    for _ in range(len(raw_classes) + 1):
        changed = False
        for c in raw_classes:
            name = c["name"]
            for b in list(ancestors_by_name[name]):
                if b in ancestors_by_name:
                    before = len(ancestors_by_name[name])
                    ancestors_by_name[name].update(ancestors_by_name[b])
                    if len(ancestors_by_name[name]) > before:
                        changed = True
            if name in kind_by_name:
                continue
            for b in c["bases"]:
                if b in ("Scene", "InteractiveScene", "ThreeDScene", "PresentationScene"):
                    kind_by_name[name] = "scene"
                    changed = True
                    break
                if b in _BUILTIN_MOBJECT_BASES or kind_by_name.get(b) == "mobject":
                    kind_by_name[name] = "mobject"
                    changed = True
                    break
                if b in _BUILTIN_ANIMATION_BASES or kind_by_name.get(b) == "animation":
                    kind_by_name[name] = "animation"
                    changed = True
                    break
                if b in _BUILTIN_VFX_BASES or kind_by_name.get(b) == "vfx":
                    kind_by_name[name] = "vfx"
                    changed = True
                    break
                if b in _BUILTIN_TASK_BASES or kind_by_name.get(b) == "task":
                    kind_by_name[name] = "task"
                    changed = True
                    break
                if b in _BUILTIN_MODIFIER_BASES or kind_by_name.get(b) == "modifier":
                    kind_by_name[name] = "modifier"
                    changed = True
                    break
                if b in _BUILTIN_MATERIAL_BASES or kind_by_name.get(b) == "material":
                    kind_by_name[name] = "material"
                    changed = True
                    break
        if not changed:
            break

    result: dict[str, list[dict[str, Any]]] = {
        "mobjects": [],
        "animations": [],
        "vfx": [],
        "tasks": [],
        "modifiers": [],
        "materials": [],
    }
    seen: set[tuple[str, str]] = set()
    for c in raw_classes:
        k = kind_by_name.get(c["name"])
        if not k or k == "scene" or not c.get("exposed", True):
            continue
        key = (k, c["name"])
        if key in seen:
            continue
        seen.add(key)
        anc = ancestors_by_name.get(c["name"], set())
        base_entry = {
            "param_specs": c.get("param_specs", []),
            "passes_kwargs": c.get("passes_kwargs", True),
            "super_kwargs": c.get("super_kwargs", []),
            "super_positional": c.get("super_positional", 0),
            "kw_calls": c.get("kw_calls", []),
            "kind": k,
            "name": c["name"],
            "builtin_base": _nearest_builtin_base(c["name"], {r["name"]: r["bases"] for r in raw_classes}),
            "custom_chain": _custom_chain(c, raw_classes),
            "redirects": c.get("redirects", []),
            "editor_methods": c.get("editor_methods", []),
            "doc": c.get("doc", ""),
            "category": c.get("category") or c.get("module_category") or (f"Custom ({c['module']})" if c["import_from"] else "Custom"),
            "module": c["module"],
            "import_from": c["import_from"],
            "is_custom": True,
            "bases": sorted(anc),
        }
        if k == "mobject":
            is_vmob = not bool(anc & (_NON_VMOBJECT_NAMES | _LIGHT_NAMES))
            result["mobjects"].append({
                **base_entry,
                "positional": c["positional"],
                "defaults": c["defaults"],
                "is_vmobject": is_vmob,
            })
        elif k == "animation":
            req_type = c.get("first_param_type") or _builtin_first_param_type(anc)
            result["animations"].append({
                **base_entry,
                "defaults": c["defaults"],
                "requires_type": req_type,
            })
        elif k == "vfx":
            result["vfx"].append({
                **base_entry,
                "params": c["params"],
            })
        elif k == "task":
            result["tasks"].append({
                **base_entry,
                "defaults": c["defaults"],
            })
        elif k == "modifier":
            result["modifiers"].append({
                **base_entry,
                "defaults": c["defaults"],
            })
        elif k == "material":
            result["materials"].append({
                **base_entry,
                "defaults": c["defaults"],
            })
    return result


