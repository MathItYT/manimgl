"""
What the Visual Editor knows about datacut's classes, read from their code.

Nothing here lists a parameter by hand. A class's parameters are those of its
__init__ and, while it passes **kwargs on to super().__init__, of the classes up
its MRO, less those it passes on itself; how each is edited comes from its
annotation (see datacut.typing), its default and the comments above it.

    param_specs(Circle)        -> radius, start_angle... then Arc's, VMobject's, Mobject's
    redirect_specs(FunctionGraph) -> ax.get_graph, see datacut.typing.init_redirect
    method_specs(Mobject)      -> methods marked with datacut.typing.editor_method
    build_catalog()            -> every mobject, animation and VFX datacut exports

Specs are plain JSON-ready dicts; values in them are Python source, as the editor
writes code.
"""
from __future__ import annotations

import ast
import builtins
import collections.abc
import functools
import inspect
import math
import re
import sys
import textwrap
import types
import typing
from typing import Any, Callable

import datacut.typing as mtyping


# ---------------------------------------------------------------------------
# Hints: what an annotation says
# ---------------------------------------------------------------------------

# How much a widget says about a value, to pick one from a union: a
# `ManimColor | None` is a color, a `Vect3 | Mobject` a point
_WIDGET_RANK = {
    "compilable_text": 100, "color": 95, "file": 92, "font": 91, "enum": 90,
    "rate_func": 88, "scene_class": 87, "angle": 85, "point3": 80, "point2": 79, "range": 75, "kwargs": 70,
    "bool": 60, "int": 52, "float": 50, "mobject": 45, "text": 40, "str": 35,
    "callable": 20, "list": 15, "code": 10,
}

_NUMERIC_TYPES = {"float", "int", "complex"}


class _Hint:
    __slots__ = (
        "widget", "options", "min", "max", "step", "strict", "example",
        "lower", "upper", "exclusive", "one_of",
        "hidden", "label", "nullable", "enum", "mobject_base", "accepts_mobject",
    )

    def __init__(self, widget: str = "code"):
        self.widget = widget
        self.options: dict[str, Any] = {}
        self.min = self.max = self.step = None
        self.strict = False
        # Hard limits (datacut.typing.Bounds), apart from the slider's span
        self.lower = self.upper = None
        self.exclusive = False
        # The datacut.typing.OneOf group of parameters it cannot be set together with
        self.one_of: str | None = None
        self.example: str | None = None
        self.hidden = False
        self.label: str | None = None
        self.nullable = False
        self.enum: list[str] | None = None
        self.mobject_base: str | None = None
        self.accepts_mobject = False

    def rank(self) -> int:
        bonus = 6 if (self.widget == "float" and self.min is not None) else 0
        return _WIDGET_RANK.get(self.widget, 0) + bonus

    def merge_meta(self, other: "_Hint") -> None:
        """Metadata of `other` that this one lacks."""
        for k in ("min", "max", "step", "example", "label", "lower", "upper", "one_of"):
            if getattr(self, k) is None and getattr(other, k) is not None:
                setattr(self, k, getattr(other, k))
        self.strict = self.strict or other.strict
        self.exclusive = self.exclusive or other.exclusive
        self.hidden = self.hidden or other.hidden
        for k, v in other.options.items():
            self.options.setdefault(k, v)


def _apply_editor_meta(hint: _Hint, meta: Any) -> None:
    if isinstance(meta, mtyping.Widget):
        hint.widget = meta.kind
        hint.options.update(meta.options)
    elif isinstance(meta, mtyping.Range):
        hint.min, hint.max, hint.step, hint.strict = meta.min, meta.max, meta.step, meta.strict
        if hint.widget not in ("float", "int", "angle"):
            hint.widget = "float"
    elif isinstance(meta, mtyping.Bounds):
        hint.lower, hint.upper, hint.exclusive = meta.lower, meta.upper, meta.exclusive
        if hint.widget not in ("float", "int", "angle"):
            hint.widget = "float"
    elif isinstance(meta, mtyping.OneOf):
        hint.one_of = meta.group
    elif isinstance(meta, mtyping.Kwargs):
        hint.widget = "kwargs"
        hint.options.update(target=meta.target, exclude=meta.exclude, include=meta.include)
    elif isinstance(meta, mtyping.Example):
        hint.example = meta.source
    elif isinstance(meta, mtyping.Hidden):
        hint.hidden = True
    elif isinstance(meta, mtyping.Label):
        hint.label = meta.text


def _combine_union(hints: list[_Hint]) -> _Hint:
    nullable = any(h.nullable and h.widget == "none" for h in hints)
    real = [h for h in hints if h.widget != "none"]
    if not real:
        out = _Hint("code")
        out.nullable = True
        return out
    best = max(real, key=_Hint.rank)
    for h in real:
        if h is not best:
            best.merge_meta(h)
    best.nullable = nullable or best.nullable
    best.accepts_mobject = best.accepts_mobject or any(h.widget == "mobject" for h in real)
    if best.widget == "mobject" and best.mobject_base is None:
        best.mobject_base = next((h.mobject_base for h in real if h.mobject_base), None)
    return best


def _mobject_class() -> type | None:
    mod = sys.modules.get("datacut.mobject.mobject")
    return getattr(mod, "Mobject", None) if mod else None


def _hint_from_class(tp: type) -> _Hint:
    if tp is bool:
        return _Hint("bool")
    if tp is int:
        return _Hint("int")
    if tp is float:
        return _Hint("float")
    if tp is str:
        return _Hint("str")
    if tp is type(None):
        h = _Hint("none")
        h.nullable = True
        return h
    if tp is complex:
        return _Hint("code")
    if tp is mtyping.Color:
        return _Hint("color")
    mob = _mobject_class()
    if mob is not None and isinstance(tp, type) and issubclass(tp, mob):
        h = _Hint("mobject")
        h.mobject_base = tp.__name__
        return h
    return _Hint("code")


def _hint_from_runtime(tp: Any) -> _Hint:
    """A hint from a type object, as datacut.typing's aliases are."""
    if tp is None or tp is type(None):
        return _hint_from_class(type(None))
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is typing.Annotated:
        hint = _hint_from_runtime(args[0])
        for meta in tp.__metadata__:
            _apply_editor_meta(hint, meta)
        return hint
    if origin is typing.Union or (hasattr(types, "UnionType") and isinstance(tp, types.UnionType)):
        return _combine_union([_hint_from_runtime(a) for a in args])
    if origin is typing.Literal:
        h = _Hint("enum")
        h.enum = [repr(a) for a in args]
        return h
    if origin is collections.abc.Callable or tp is typing.Callable:
        return _Hint("callable")
    if origin in (tuple, list, collections.abc.Sequence, collections.abc.Iterable):
        has_ellipsis = any(a is Ellipsis for a in args)
        container = "tuple" if origin is tuple else "list"
        return _sequence_hint(
            [_hint_from_runtime(a) for a in args if a is not Ellipsis],
            container=container,
            is_fixed_tuple=(origin is tuple and not has_ellipsis and len(args) > 0),
        )
    if tp is typing.Any:
        return _Hint("code")
    if isinstance(tp, typing.TypeVar):
        # SubmobjectType, say: what it is bound to
        if tp.__bound__ is not None:
            bound = tp.__bound__
            if isinstance(bound, typing.ForwardRef):
                bound = _Namespace(None).lookup(bound.__forward_arg__)
            return _hint_from_runtime(bound) if bound is not _MISSING else _Hint("code")
        if tp.__constraints__:
            return _combine_union([_hint_from_runtime(c) for c in tp.__constraints__])
        return _Hint("code")
    if isinstance(tp, type):
        return _hint_from_class(tp)
    return _Hint("code")


def _hint_to_item_spec(elem: _Hint) -> dict[str, Any]:
    """Serialize a scalar element _Hint into a mini param spec so the Visual Editor reuses its widget."""
    return {
        "name": "item",
        "label": "",
        "widget": elem.widget,
        "options": dict(elem.options),
        "min": elem.min,
        "max": elem.max,
        "step": elem.step,
        "strict": elem.strict,
        "lower": elem.lower if elem.lower is not None else (elem.min if elem.strict else None),
        "upper": elem.upper if elem.upper is not None else (elem.max if elem.strict else None),
        "exclusive": elem.exclusive,
        "enum": elem.enum,
        "nullable": elem.nullable,
        "accepts_mobject": elem.accepts_mobject,
        "mobject_base": elem.mobject_base,
        "example": elem.example,
        "placeholder": _placeholder(elem, "item"),
    }


def _sequence_hint(
    elems: list[_Hint],
    container: str = "list",
    is_fixed_tuple: bool = False,
) -> _Hint:
    # Preserve 2- or 3-element fixed numeric tuples as "range" (e.g. x_range: tuple[float, float, float])
    if is_fixed_tuple and len(elems) in (2, 3) and all(e.widget in ("float", "int") for e in elems):
        h = _Hint("range")
        h.options["numeric_tuple"] = len(elems)
        return h
    # Homogeneous typed arrays: list[T], Sequence[T], Iterable[T], tuple[T, ...]
    if len(elems) == 1:
        elem = elems[0]
        if elem.widget not in ("unknown", "kwargs", "list"):
            h = _Hint("list")
            h.options["item_spec"] = _hint_to_item_spec(elem)
            h.options["container"] = container
            if elem.widget == "point3":
                h.options["items"] = "point3"
            return h
    h = _Hint("code")
    if elems and elems[0].widget == "point3":
        h.options["items"] = "point3"
    return h


class _Namespace:
    """Where names in an annotation are looked up: datacut.typing first."""

    def __init__(self, module_globals: dict[str, Any] | None):
        self.module_globals = module_globals or {}

    def lookup(self, name: str) -> Any:
        if hasattr(mtyping, name):
            return getattr(mtyping, name)
        if name in self.module_globals:
            return self.module_globals[name]
        if hasattr(typing, name):
            return getattr(typing, name)
        if hasattr(builtins, name):
            return getattr(builtins, name)
        manim = sys.modules.get("datacut")
        if manim is not None and hasattr(manim, name):
            return getattr(manim, name)
        return _MISSING


_MISSING = object()
_BUILTIN_TYPE_NAMES = {"float": float, "int": int, "bool": bool, "str": str, "complex": complex, "None": type(None)}


def _eval_meta(node: ast.AST, ns: _Namespace) -> Any:
    """An Annotated metadata expression, Range(0, 1) say."""
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    env = {}
    for name in names:
        val = ns.lookup(name)
        if val is not _MISSING:
            env[name] = val
    try:
        return eval(compile(ast.Expression(node), "<annotation>", "eval"), {"__builtins__": {}}, env)
    except Exception:
        return None


def _hint_from_node(node: ast.AST, ns: _Namespace) -> _Hint:
    if isinstance(node, ast.Constant):
        if node.value is None:
            return _hint_from_class(type(None))
        if isinstance(node.value, str):
            try:
                return _hint_from_node(ast.parse(node.value, mode="eval").body, ns)
            except SyntaxError:
                return _Hint("code")
        return _Hint("code")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _combine_union([_hint_from_node(node.left, ns), _hint_from_node(node.right, ns)])
    if isinstance(node, ast.Subscript):
        base = ast.unparse(node.value).split(".")[-1]
        sl = node.slice
        items = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
        if base == "Optional":
            h = _hint_from_node(items[0], ns)
            h.nullable = True
            return h
        if base == "Union":
            return _combine_union([_hint_from_node(i, ns) for i in items])
        if base == "Annotated":
            h = _hint_from_node(items[0], ns)
            for meta_node in items[1:]:
                _apply_editor_meta(h, _eval_meta(meta_node, ns))
            return h
        if base == "Literal":
            h = _Hint("enum")
            h.enum = [ast.unparse(i) for i in items]
            return h
        if base == "Callable":
            return _Hint("callable")
        if base in ("tuple", "Tuple", "list", "List", "Sequence", "Iterable"):
            has_ellipsis = any(isinstance(i, ast.Constant) and i.value is Ellipsis for i in items)
            container = "tuple" if base in ("tuple", "Tuple") else "list"
            return _sequence_hint(
                [_hint_from_node(i, ns) for i in items if not (isinstance(i, ast.Constant) and i.value is Ellipsis)],
                container=container,
                is_fixed_tuple=(container == "tuple" and not has_ellipsis and len(items) > 0),
            )
        if base == "type":
            return _Hint("code")
        return _hint_from_node(node.value, ns)
    if isinstance(node, (ast.Name, ast.Attribute)):
        dotted = ast.unparse(node)
        leaf = dotted.split(".")[-1]
        if dotted in _BUILTIN_TYPE_NAMES:
            return _hint_from_class(_BUILTIN_TYPE_NAMES[dotted])
        if dotted in ("np.ndarray", "numpy.ndarray", "npt.ArrayLike", "npt.NDArray"):
            return _Hint("code")
        if leaf in ("Any", "object"):
            return _Hint("code")
        if leaf == "Callable":
            return _Hint("callable")
        val = ns.lookup(leaf) if isinstance(node, ast.Name) else ns.lookup(leaf)
        if val is _MISSING:
            return _Hint("code")
        if isinstance(val, type) and typing.get_origin(val) is None:
            return _hint_from_class(val)
        return _hint_from_runtime(val)
    return _Hint("code")


def hint_from_annotation(annotation: Any, module_globals: dict[str, Any] | None = None) -> _Hint:
    if annotation is None or annotation is inspect.Parameter.empty:
        return _Hint("unknown")
    ns = _Namespace(module_globals)
    if isinstance(annotation, str):
        try:
            node = ast.parse(annotation, mode="eval").body
        except SyntaxError:
            return _Hint("code")
        return _hint_from_node(node, ns)
    return _hint_from_runtime(annotation)


# ---------------------------------------------------------------------------
# Unannotated parameters: what their default and name say
# ---------------------------------------------------------------------------

_NAME_RULES: list[tuple[re.Pattern, Any]] = [
    (re.compile(r"(^|_)colou?rs?$"), mtyping.ManimColor),
    (re.compile(r"opacity$"), mtyping.Opacity),
    (re.compile(r"(^|_)(angle|path_arc|theta|phi)$"), mtyping.Angle),
    (re.compile(r"^font_size$"), mtyping.FontSize),
    (re.compile(r"stroke_width$"), mtyping.StrokeWidth),
    (re.compile(r"^font$"), mtyping.FontName),
    (re.compile(r"^rate_func$"), mtyping.RateFunction),
    (re.compile(r"^(run_time|duration|time_width)$"), mtyping.Duration),
    (re.compile(r"^lag_ratio$"), mtyping.Proportion),
    (re.compile(r"(^|_)(radius|width|height|depth|thickness|side_length|size|length)$"), mtyping.UnsignedFloat),
    (re.compile(r"^(n|num)_[a-z_]+$|(^|_)(count|resolution|samples)$"), mtyping.UnsignedInt),
]


def _hint_from_name_and_default(name: str, default_src: str | None) -> _Hint:
    for pattern, alias in _NAME_RULES:
        if pattern.search(name):
            h = _hint_from_runtime(alias)
            break
    else:
        h = _Hint("code")
        if default_src is not None:
            try:
                val = ast.literal_eval(default_src)
            except Exception:
                val = _MISSING
            if isinstance(val, bool):
                h = _Hint("bool")
            elif isinstance(val, int):
                h = _Hint("int")
            elif isinstance(val, float):
                h = _Hint("float")
            elif isinstance(val, str):
                h = _Hint("str")
            elif isinstance(val, tuple) and val and all(isinstance(v, (int, float)) for v in val) and len(val) in (2, 3):
                h = _Hint("range")
            elif default_src in _DIRECTION_NAMES or re.fullmatch(r"[A-Z_]+ \* [\d.]+", default_src or ""):
                h = _Hint("point3")
    if default_src == "None":
        h.nullable = True
    return h


_DIRECTION_NAMES = {"ORIGIN", "UP", "DOWN", "LEFT", "RIGHT", "UL", "UR", "DL", "DR", "IN", "OUT"}


# ---------------------------------------------------------------------------
# Reading a function's source
# ---------------------------------------------------------------------------

class _FuncInfo:
    __slots__ = ("params", "super_call", "chain_owner", "kw_calls", "docs", "returns")

    def __init__(self):
        # name -> (annotation source, default source, comment)
        self.params: dict[str, tuple[str | None, str | None, str]] = {}
        # (positional count, keyword names, passes **kwargs on) of super().__init__(...)
        self.super_call: tuple[int, set[str], bool] | None = None
        # The class named in an explicit `X.__init__(self, ...)` parent call, else None (super())
        self.chain_owner: str | None = None
        # Every call the function's **kwargs goes to: (callee node, positional count,
        # keys it sets itself, keys popped from kwargs before it)
        self.kw_calls: list[tuple[ast.AST, int, set[str], set[str]]] = []
        self.docs: dict[str, str] = {}
        self.returns: str | None = None


_DOC_LINE = re.compile(r"^\s*(\*{0,2}\w+)\s*:\s*(.+)$")


def _parse_doc_params(doc: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not doc:
        return out
    current = None
    for line in doc.splitlines():
        m = _DOC_LINE.match(line)
        if m and " " not in m.group(1):
            current = m.group(1).lstrip("*")
            out[current] = m.group(2).strip()
        elif current and line.startswith(("    ", "\t")) and line.strip():
            out[current] += " " + line.strip()
        else:
            current = None
    return out


def _unwrap(func: Callable) -> Callable:
    while hasattr(func, "__wrapped__"):
        func = func.__wrapped__
    return getattr(func, "__func__", func)


# A parent's positional parameters a `*splat` in the super call may fill: all of them
ALL_POSITIONAL = 10 ** 6


def _dict_literal_keys(node: ast.AST | None) -> set[str] | None:
    """The keys of `{"a": ...}` or `dict(a=...)`, when they are all literal."""
    if isinstance(node, ast.Dict):
        keys = set()
        for k in node.keys:
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                return None
            keys.add(k.value)
        return keys
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict" and not node.args:
        if any(k.arg is None for k in node.keywords):
            return None
        return {k.arg for k in node.keywords}
    return None


def _super_call_of(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, set[str], bool] | None:
    """
    How an __init__ calls its parent's: how many of the parent's positional parameters
    it fills, the parameters it sets itself, and whether it passes **kwargs on.

    A parameter the subclass sets is one the caller must not: passing it would raise
    "got multiple values for keyword argument", or be overwritten. Besides `name=...`
    in the call, that is the literal keys of `**{...}` / `**dict(...)` (also through a
    local variable), keys the function writes into its **kwargs before the call
    (`kwargs["k"] = ...`, `kwargs.update(k=...)`), and with `*args` in the call, every
    positional parameter of the parent.
    """
    varkw = fn.args.kwarg.arg if fn.args.kwarg is not None else None
    local_dicts: dict[str, set[str]] = {}
    forced: set[str] = set()
    call = None
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name):
                keys = _dict_literal_keys(node.value)
                if keys is not None:
                    local_dicts[tgt.id] = keys
            elif (isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id == varkw
                  and isinstance(tgt.slice, ast.Constant) and isinstance(tgt.slice.value, str)):
                forced.add(tgt.slice.value)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update"
              and isinstance(node.func.value, ast.Name) and node.func.value.id == varkw):
            forced |= {k.arg for k in node.keywords if k.arg}
            for a in node.args:
                forced |= _dict_literal_keys(a) or set()
        elif (call is None and isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "__init__"):
            call = node
    if call is None:
        return None
    owner = call.func.value
    explicit = not (isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name) and owner.func.id == "super")
    if any(isinstance(x, ast.Starred) for x in call.args):
        n_pos = ALL_POSITIONAL
    else:
        n_pos = max(0, len(call.args) - (1 if explicit and call.args else 0))
    consumed = {k.arg for k in call.keywords if k.arg is not None} | forced
    passes = False
    for k in call.keywords:
        if k.arg is not None:
            continue
        v = k.value
        if isinstance(v, ast.Name) and v.id == varkw:
            passes = True
        elif isinstance(v, ast.Name) and v.id in local_dicts:
            consumed |= local_dicts[v.id]
        else:
            keys = _dict_literal_keys(v)
            if keys is not None:
                consumed |= keys
            else:
                # Some other mapping: what it holds is not known, but kwargs may go on in it
                passes = True
    return n_pos, consumed, passes


def _kwargs_calls(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[ast.AST, int, set[str], set[str]]]:
    """Each call that receives the function's own **kwargs, as _FuncInfo.kw_calls holds them."""
    varkw = fn.args.kwarg.arg if fn.args.kwarg is not None else None
    if varkw is None:
        return []
    pops: list[tuple[int, str]] = []
    calls = []
    for node in ast.walk(fn):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "pop"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == varkw
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            pops.append((node.lineno, node.args[0].value))
        elif isinstance(node, ast.Delete):
            for t in node.targets:
                if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == varkw
                        and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str)):
                    pops.append((node.lineno, t.slice.value))
        if isinstance(node, ast.Call) and any(
            k.arg is None and isinstance(k.value, ast.Name) and k.value.id == varkw for k in node.keywords
        ):
            calls.append(node)
    out = []
    for call in calls:
        explicit_init = (isinstance(call.func, ast.Attribute) and call.func.attr == "__init__"
                         and not (isinstance(call.func.value, ast.Call) and isinstance(call.func.value.func, ast.Name)
                                  and call.func.value.func.id == "super"))
        if any(isinstance(x, ast.Starred) for x in call.args):
            n_pos = ALL_POSITIONAL
        else:
            n_pos = max(0, len(call.args) - (1 if explicit_init and call.args else 0))
        consumed = {k.arg for k in call.keywords if k.arg is not None}
        for k in call.keywords:
            if k.arg is None:
                consumed |= _dict_literal_keys(k.value) or set()
        popped = {key for line, key in pops if line < call.lineno}
        out.append((call.func, n_pos, consumed, popped))
    return out


@functools.lru_cache(maxsize=None)
def _func_info(func: Callable) -> _FuncInfo:
    info = _FuncInfo()
    try:
        src = textwrap.dedent(inspect.getsource(func))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError, IndentationError):
        return info
    fn = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if fn is None:
        return info
    lines = src.splitlines()
    a = fn.args
    positional = list(a.posonlyargs) + list(a.args)
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)

    def comment_above(arg: ast.arg) -> str:
        out = []
        i = arg.lineno - 2
        while i >= 0:
            line = lines[i].strip()
            if line.startswith("#"):
                out.insert(0, line.lstrip("#").strip())
                i -= 1
            else:
                break
        trailing = lines[arg.lineno - 1].split("#", 1)
        if len(trailing) == 2 and "'" not in trailing[0][-3:] and '"' not in trailing[0][-3:]:
            out.append(trailing[1].strip())
        return " ".join(out)

    def record(arg: ast.arg, default: ast.AST | None) -> None:
        info.params[arg.arg] = (
            ast.unparse(arg.annotation) if arg.annotation is not None else None,
            ast.unparse(default) if default is not None else None,
            comment_above(arg),
        )

    for arg, d in zip(positional, defaults):
        record(arg, d)
    if a.vararg is not None:
        record(a.vararg, None)
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        record(arg, d)
    if fn.returns is not None:
        info.returns = ast.unparse(fn.returns)

    info.super_call = _super_call_of(fn)
    info.kw_calls = _kwargs_calls(fn)
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "__init__":
            owner = node.func.value
            if isinstance(owner, (ast.Name, ast.Attribute)):
                info.chain_owner = ast.unparse(owner).split(".")[-1]
            break

    info.docs = _parse_doc_params(ast.get_docstring(fn))
    return info


# ---------------------------------------------------------------------------
# Parameter specs
# ---------------------------------------------------------------------------

def _placeholder(h: _Hint, name: str) -> str | None:
    """Python source for a required value no Example gives."""
    if h.example is not None:
        return h.example
    return {
        "compilable_text": '"Text"', "text": '"Text"', "str": '"text"', "font": '"Inter"',
        "file": '"file"', "color": "WHITE", "point3": "ORIGIN", "point2": "(0, 0)",
        "float": "1.0", "int": "1", "bool": "False", "angle": "PI / 2",
        "range": "(-5, 5, 1)", "rate_func": "smooth", "callable": "lambda x: x",
        "enum": (h.enum or [None])[0],
    }.get(h.widget)


def _soft_range(h: _Hint, default_src: str | None) -> None:
    """A slider span for a number with no Range of its own."""
    if h.widget not in ("float", "int") or h.min is not None:
        return
    if default_src in (None, "None") and h.lower is not None:
        default_src = repr(h.lower + 1)
    try:
        val = float(eval(default_src, {"__builtins__": {}}, _math_env())) if default_src else None
    except Exception:
        val = None
    if val is None or not math.isfinite(val):
        return
    mag = abs(val)
    if mag <= 0.5:
        top = 1.0
    else:
        # A round number about twice the default: 1 -> 2, 4 -> 10, 30 -> 100
        k = 10.0 ** math.floor(math.log10(mag * 2))
        top = next(m * k for m in (1, 2, 5, 10) if m * k >= mag * 2 - 1e-9)
    h.min = -top if val < 0 else 0.0
    h.max = top
    if h.lower is not None:
        h.min = max(h.min, h.lower)
    if h.upper is not None:
        h.max = min(h.max, h.upper)
    h.step = 1 if h.widget == "int" else (top / 100.0)
    if h.exclusive and h.lower is not None and h.min <= h.lower:
        # A slider of a strictly positive number starts a step above its limit
        h.min = h.lower + h.step
    h.options["soft"] = True


@functools.lru_cache(maxsize=1)
def _math_env() -> dict[str, Any]:
    env = {"PI": math.pi, "TAU": math.tau, "DEG": math.pi / 180, "DEGREES": math.pi / 180}
    try:
        import datacut.constants as c
        env.update({k: getattr(c, k) for k in dir(c) if k.isupper()})
    except Exception:
        pass
    return env


def _spec(
    name: str,
    kind: str,
    owner: str,
    annotation: str | None,
    default_src: str | None,
    comment: str,
    doc: str,
    module_globals: dict[str, Any],
) -> dict[str, Any]:
    h = hint_from_annotation(annotation, module_globals)
    if h.widget == "unknown":
        h = _hint_from_name_and_default(name, default_src)
    elif h.widget in ("code", "float", "str") and annotation and default_src is not None:
        # An annotation as loose as `float` still takes a name's sense, an angle
        named = _hint_from_name_and_default(name, default_src)
        if named.widget in ("angle", "color", "font", "rate_func") or (named.widget == "float" and named.min is not None and h.widget == "float"):
            named.nullable = h.nullable
            h = named
        elif h.widget in ("float", "int") and named.widget in ("float", "int") and named.lower is not None and h.lower is None:
            # `radius: float` is still no negative number
            h.lower, h.upper, h.exclusive = named.lower, named.upper, named.exclusive
    if default_src == "None":
        h.nullable = True
    _soft_range(h, default_src)
    # *args: T (var_positional) reuses the generic list editor with T's scalar widget
    if kind == "var_positional" and h.widget not in ("unknown", "kwargs", "list"):
        item_spec = _hint_to_item_spec(h)
        wrapped = _Hint("list")
        wrapped.label = h.label
        wrapped.one_of = h.one_of
        wrapped.hidden = h.hidden
        wrapped.example = h.example
        wrapped.options = {"item_spec": item_spec, "container": "varargs"}
        if h.widget == "point3":
            wrapped.options["items"] = "point3"
        h = wrapped
    fields = None
    if h.widget == "kwargs":
        opts = h.options
        fields = kwargs_fields(opts.get("target"), opts.get("exclude") or (), opts.get("include"))
        target = opts.get("target")
        # What reaches the browser: names, not the class itself
        h.options = {
            "target": target if isinstance(target, str) else getattr(target, "__qualname__", str(target)),
            "exclude": list(opts.get("exclude") or ()),
        }
    return {
        "fields": fields,
        "name": name,
        "label": h.label or name,
        "owner": owner,
        "kind": kind,
        "required": default_src is None and kind != "var_positional",
        "default": default_src,
        "annotation": annotation,
        "widget": h.widget,
        "options": h.options,
        "min": h.min,
        "max": h.max,
        "step": h.step,
        "strict": h.strict,
        # Hard limits: a Range's strict span, or Bounds
        "lower": h.lower if h.lower is not None else (h.min if h.strict else None),
        "upper": h.upper if h.upper is not None else (h.max if h.strict else None),
        "exclusive": h.exclusive,
        "one_of": h.one_of,
        "enum": h.enum,
        "nullable": h.nullable,
        "accepts_mobject": h.accepts_mobject,
        "mobject_base": h.mobject_base,
        "hidden": h.hidden,
        "example": h.example,
        "placeholder": _placeholder(h, name),
        "doc": doc or comment,
    }


_KWARGS_IN_PROGRESS: set[tuple] = set()


def _resolve_dotted(path: str) -> Any:
    """datacut.mobject.number_line.NumberLine, or a method: ...VMobject.set_style."""
    import importlib
    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(path)


def kwargs_fields(target: Any, exclude=(), include=None) -> list[dict[str, Any]]:
    """
    The keys a datacut.typing.Kwargs dict may hold: `target`'s parameters as the editor
    shows them, all optional there, less what is excluded or not included.
    """
    key = (target if isinstance(target, str) else id(target), tuple(exclude), tuple(include or ()))
    if key in _KWARGS_IN_PROGRESS:
        return []  # a config holding its own kind: shown once
    _KWARGS_IN_PROGRESS.add(key)
    try:
        obj = _resolve_dotted(target) if isinstance(target, str) else target
        if inspect.isclass(obj):
            specs = param_specs(obj)
        else:
            func = _unwrap(obj)
            qual = getattr(func, "__qualname__", "")
            owner = qual.rsplit(".", 1)[0] if "." in qual else getattr(func, "__name__", "")
            specs, _, _ = _callable_specs(func, owner, 1 if "." in qual else 0, _module_globals(func))
    except Exception:
        return []
    finally:
        _KWARGS_IN_PROGRESS.discard(key)
    out = []
    for spec in specs:
        if spec["kind"] == "var_positional" or spec["name"] in exclude or spec.get("hidden"):
            continue
        if include is not None and spec["name"] not in include:
            continue
        out.append(dict(spec, required=False))
    return out


def _callable_specs(
    func: Callable,
    owner: str,
    skip: int,
    module_globals: dict[str, Any],
    class_doc: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], bool, _FuncInfo]:
    """Specs of a function's parameters, past the first `skip`; and whether it takes **kwargs."""
    func = _unwrap(func)
    info = _func_info(func)
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return [], False, info
    specs: list[dict[str, Any]] = []
    has_varkw = False
    for i, p in enumerate(sig.parameters.values()):
        if i < skip:
            continue
        if p.kind is p.VAR_KEYWORD:
            has_varkw = True
            continue
        ann_src, def_src, comment = info.params.get(p.name, (None, None, ""))
        if ann_src is None and p.annotation is not p.empty:
            ann_src = p.annotation if isinstance(p.annotation, str) else None
        if def_src is None and p.default is not p.empty:
            def_src = repr(p.default) if isinstance(p.default, (int, float, str, bool, type(None), tuple)) else None
        kind = {
            p.VAR_POSITIONAL: "var_positional",
            p.KEYWORD_ONLY: "keyword",
            p.POSITIONAL_ONLY: "positional",
        }.get(p.kind, "positional")
        doc = info.docs.get(p.name) or (class_doc or {}).get(p.name, "")
        specs.append(_spec(p.name, kind, owner, ann_src, def_src, comment, doc, module_globals))
    return specs, has_varkw, info


def _module_globals(obj: Any) -> dict[str, Any]:
    mod = sys.modules.get(getattr(obj, "__module__", "") or "")
    return vars(mod) if mod else {}


_SPECS_IN_PROGRESS: set[type] = set()


def _kw_target_accepts(callee: ast.AST, n_pos: int, klass: type, cls: type) -> set[str] | None:
    """
    The keyword names a callee of **kwargs takes, less the positional parameters the
    call already fills; None when it cannot be told (it takes anything, as far as known).
    """
    target: Any = None
    if isinstance(callee, ast.Attribute) and callee.attr == "__init__":
        owner = callee.value
        if isinstance(owner, ast.Call):  # super().__init__
            mro = cls.__mro__
            i = mro.index(klass) if klass in mro else -1
            target = next((k for k in mro[i + 1:] if "__init__" in k.__dict__ and k is not object), None)
        else:
            target = _module_globals(klass).get(ast.unparse(owner).split(".")[-1])
    elif isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name) and callee.value.id == "self":
        target = getattr(cls, callee.attr, None)
    elif isinstance(callee, ast.Name):
        target = _module_globals(klass).get(callee.id)
    if isinstance(target, type):
        if target in _SPECS_IN_PROGRESS or target is object:
            return None
        specs = param_specs(target)
    elif callable(target):
        try:
            if inspect.signature(target).parameters and any(
                p.kind is p.VAR_KEYWORD for p in inspect.signature(target).parameters.values()
            ):
                return None
        except (TypeError, ValueError):
            return None
        specs = callable_param_specs(target)
    else:
        return None
    names = set()
    n = 0
    for sp in specs:
        if sp["kind"] == "var_positional":
            continue
        if sp["kind"] == "positional":
            n += 1
            if n <= n_pos:
                continue
        names.add(sp["name"])
    return names


@functools.lru_cache(maxsize=None)
def _class_param_specs_cached(cls: type) -> tuple[dict[str, Any], ...]:
    _SPECS_IN_PROGRESS.add(cls)
    try:
        return tuple(_class_param_specs_walk(cls))
    finally:
        _SPECS_IN_PROGRESS.discard(cls)


def _class_param_specs_walk(cls: type) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    skip_positional = 0
    consumed: set[str] = set()
    # What every receiver of the **kwargs passed so far takes; None: no limit known
    allowed: set[str] | None = None
    mro = [k for k in cls.__mro__ if k is not object]
    # The class whose __init__ a call of cls runs: only its positional parameters stay so
    call_owner = next((k for k in mro if "__init__" in k.__dict__), cls)
    klass: type | None = call_owner
    visited: set[type] = set()
    while klass is not None and klass not in visited:
        visited.add(klass)
        init = klass.__dict__.get("__init__")
        class_doc = _parse_doc_params(klass.__doc__)
        own, has_varkw, info = _callable_specs(init, klass.__name__, 1, _module_globals(klass), class_doc)
        n_pos_seen = 0
        for s in own:
            is_pos = s["kind"] == "positional"
            if is_pos:
                n_pos_seen += 1
                if n_pos_seen <= skip_positional:
                    continue
            if s["name"] in seen or s["name"] in consumed:
                continue
            if klass is not call_owner and s["kind"] == "var_positional":
                # A parent's *mobjects are not reachable from a subclass's call
                continue
            if klass is not call_owner and allowed is not None and s["name"] not in allowed:
                # Some other receiver of the same **kwargs would refuse it
                continue
            if klass is not call_owner and is_pos:
                s = dict(s, kind="keyword")
            seen.add(s["name"])
            specs.append(s)
        if not has_varkw or info.super_call is None or not info.super_call[2]:
            break
        n_pos, kw_names, _ = info.super_call
        skip_positional = n_pos
        consumed |= kw_names
        # **kwargs going to several calls: only what each of them takes may be passed
        if len(info.kw_calls) > 1:
            for callee, c_pos, c_consumed, popped in info.kw_calls:
                consumed |= c_consumed
                acc = _kw_target_accepts(callee, c_pos, klass, cls)
                if acc is not None:
                    acc = acc | popped
                    allowed = acc if allowed is None else (allowed & acc)
        # The next __init__: the one named in an explicit call, else the next in the MRO
        nxt = None
        if info.chain_owner:
            named = _module_globals(klass).get(info.chain_owner)
            if isinstance(named, type) and named in mro:
                nxt = named
        if nxt is None:
            i = mro.index(klass) if klass in mro else len(mro)
            nxt = next((k for k in mro[i + 1:] if "__init__" in k.__dict__), None)
        else:
            nxt = named if "__init__" in named.__dict__ else next(
                (k for k in mro[mro.index(named):] if "__init__" in k.__dict__), None)
        klass = nxt
    return specs


def param_specs(cls: type | Callable) -> list[dict[str, Any]]:
    """Every parameter a call of `cls` takes, its own first; `cls` may be an editor_factory."""
    if not isinstance(cls, type):
        specs = callable_param_specs(cls)
        return [dict(s, owner=cls.__name__) for s in specs]
    return [dict(s) for s in _class_param_specs_cached(cls)]


def callable_param_specs(func: Callable, skip_self: bool = False) -> list[dict[str, Any]]:
    owner = getattr(func, "__qualname__", getattr(func, "__name__", "")).split(".")[0]
    specs, _, _ = _callable_specs(func, owner, 1 if skip_self else 0, _module_globals(_unwrap(func)))
    return specs


# ---------------------------------------------------------------------------
# Redirects and methods
# ---------------------------------------------------------------------------

def _resolve_manim_name(name: str) -> Any:
    import datacut
    return getattr(datacut, name, None)


def _class_name_of_return(func: Callable) -> str | None:
    ret = _func_info(_unwrap(func)).returns
    if not ret:
        return None
    leaf = ret.strip("'\"").split("|")[0].strip().split(".")[-1]
    return leaf if re.fullmatch(r"[A-Z]\w*", leaf) else None


def get_init_redirects(cls: type) -> tuple[mtyping.InitRedirect, ...]:
    return tuple(cls.__dict__.get("__init_redirects__", ()))


def redirect_specs(cls: type, receiver_class: str | None = None) -> list[dict[str, Any]]:
    """
    The ways other than calling it that `cls` is built, each with its parameters:
    the redirect's own and, through its **kwargs, those of what it builds.
    `receiver_class` picks the receiver's own override, ThreeDAxes.get_graph say.
    """
    import inspect
    out = []
    for r in get_init_redirects(cls):
        static = False
        if r.receiver:
            recv_cls = _resolve_manim_name(receiver_class or r.receiver)
            if recv_cls is None or (receiver_class and not _is_named_subclass(recv_cls, r.receiver)):
                recv_cls = _resolve_manim_name(r.receiver)
            func = getattr(recv_cls, r.callable_name, None) if recv_cls is not None else None
            # Called on the class itself, VideoMobject.from_scene(...), not on an instance
            static = recv_cls is not None and isinstance(
                inspect.getattr_static(recv_cls, r.callable_name, None), (classmethod, staticmethod)
            )
            skip = 1
        else:
            func = _resolve_manim_name(r.callable_name)
            skip = 0
        if func is None:
            continue
        own, has_varkw, _ = _callable_specs(func, r.via, skip, _module_globals(_unwrap(func)))
        names = {s["name"] for s in own}
        if has_varkw:
            target = _resolve_manim_name(r.kwargs_to) if r.kwargs_to else cls
            mapped_back = set(r.arg_map.values())
            for s in param_specs(target) if isinstance(target, type) else []:
                if s["name"] in names or s["name"] in r.exclude or s["name"] in r.arg_map:
                    continue
                if s["name"] in mapped_back:
                    continue
                if s["kind"] == "var_positional" or s["required"]:
                    # Not passed on through **kwargs: the redirect makes it itself
                    continue
                own.append(dict(s, kind="keyword"))
        out.append({
            "via": r.via,
            "label": r.label,
            "receiver": r.receiver,
            "static": static,
            "callable": r.callable_name,
            "arg_map": r.arg_map,
            "returns": _class_name_of_return(func) or cls.__name__,
            "params": own,
        })
    return out


def _is_named_subclass(cls: type, base_name: str) -> bool:
    return any(k.__name__ == base_name for k in getattr(cls, "__mro__", ()))


@functools.lru_cache(maxsize=None)
def _redirect_index() -> tuple[tuple[str, str | None, str], ...]:
    """(callable name, receiver class or None, owner class) of every redirect datacut declares."""
    import datacut
    out = []
    for name, obj in vars(datacut).items():
        if isinstance(obj, type):
            for r in get_init_redirects(obj):
                out.append((r.callable_name, r.receiver, obj.__name__))
    return tuple(sorted(set(out)))


def redirect_owner(
    callable_name: str,
    receiver_class: str | None = None,
    is_method: bool | None = None,
) -> str | None:
    """
    The class a call is a redirect of: FunctionGraph for `ax.get_graph(...)`,
    Mesh3D for `load_model(...)`. `is_method` says whether the call has a
    receiver; `receiver_class`, when known, narrows a method down, and rules it
    out if that class has no such redirect.
    """
    candidates = [(recv, owner) for name, recv, owner in _redirect_index() if name == callable_name]
    if is_method is not None:
        candidates = [(recv, owner) for recv, owner in candidates if (recv is not None) == is_method]
    if not candidates:
        return None
    if receiver_class:
        recv_cls = _resolve_manim_name(receiver_class)
        if isinstance(recv_cls, type):
            for recv, owner in candidates:
                if recv and _is_named_subclass(recv_cls, recv):
                    return owner
        return None
    return candidates[0][1]


def redirect_return_class(owner: str, callable_name: str, receiver_class: str | None = None) -> str:
    """The class a redirect of `owner` really returns: a ParametricCurve for ax.get_graph."""
    cls = find_class(owner)
    if not isinstance(cls, type):
        return owner
    for r in get_init_redirects(cls):
        if r.callable_name != callable_name:
            continue
        if r.receiver:
            recv = _resolve_manim_name(receiver_class or r.receiver)
            if not isinstance(recv, type) or not _is_named_subclass(recv, r.receiver):
                recv = _resolve_manim_name(r.receiver)
            func = getattr(recv, callable_name, None)
        else:
            func = _resolve_manim_name(callable_name)
        if func is not None:
            return _class_name_of_return(func) or owner
    return owner


@functools.lru_cache(maxsize=None)
def _method_specs_cached(cls: type) -> tuple[dict[str, Any], ...]:
    out: dict[str, dict[str, Any]] = {}
    for klass in reversed(cls.__mro__):
        for name, member in klass.__dict__.items():
            func = _unwrap(member) if callable(member) or isinstance(member, (staticmethod, classmethod)) else None
            meta = getattr(func, "__editor_method__", None) if func is not None else None
            if not meta:
                # An override keeps its parent's mark
                if name in out and func is not None and callable(func):
                    meta = {k: out[name][k] for k in ("category", "animatable", "label")}
                else:
                    continue
            specs, _, info = _callable_specs(func, klass.__name__, 1, _module_globals(func))
            if name in out:
                specs = _merge_override(out[name]["params"], specs)
            own_doc = inspect.cleandoc(func.__doc__) if func.__doc__ else ""
            doc = (own_doc or (out[name]["doc"] if name in out else "")).strip().split("\n\n")[0]
            out[name] = {
                "name": name,
                "label": meta["label"],
                "category": meta["category"],
                "animatable": meta["animatable"],
                "owner": klass.__name__,
                "doc": doc,
                "params": specs,
            }
    return tuple(sorted(out.values(), key=lambda m: (m["category"], m["name"])))


def _merge_override(parent: list[dict[str, Any]], child: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    An override's parameters, keeping what its marked parent says more sharply:
    a VMobject.rotate written `angle: float` is still edited as an angle.
    """
    if not child or all(c["kind"] == "var_positional" and c["widget"] in ("code", "unknown") for c in child):
        return parent
    by_name = {p["name"]: p for p in parent}
    out = []
    for c in child:
        p = by_name.get(c["name"])
        if p is not None and (
            _WIDGET_RANK.get(p["widget"], 0) > _WIDGET_RANK.get(c["widget"], 0)
            or (p["example"] and not c["example"])
            or (p["min"] is not None and c["min"] is None)
        ):
            out.append(dict(p, owner=c["owner"], default=c["default"], required=c["required"], kind=c["kind"]))
        else:
            out.append(c)
    return out


def method_specs(cls: type) -> list[dict[str, Any]]:
    return [dict(m) for m in _method_specs_cached(cls)]


# ---------------------------------------------------------------------------
# The catalog
# ---------------------------------------------------------------------------

def _category_of(cls: type | Callable) -> str:
    factory = getattr(cls, "__editor_factory__", None)
    if factory and factory.get("category"):
        return factory["category"]
    own = cls.__dict__.get("editor_category")
    if isinstance(own, str):
        return own
    mod = sys.modules.get(cls.__module__)
    cat = getattr(mod, "__editor_category__", None) if mod else None
    if isinstance(cat, str):
        return cat
    leaf = cls.__module__.rsplit(".", 1)[-1]
    return leaf.replace("_", " ").title()


def _kind_of(cls: type) -> str | None:
    from datacut.animation.animation import Animation
    from datacut.mobject.mobject import Mobject
    names = {k.__name__ for k in cls.__mro__}
    if issubclass(cls, Animation):
        return "animation"
    if "PostProcessEffect" in names:
        return "vfx"
    if "Light" in names and "Mobject" not in names:
        return "light"
    if issubclass(cls, Mobject):
        return "mobject"
    if "Modifier" in names:
        return "modifier"
    if "Material" in names or "PBRMaterial" in names:
        return "material"
    if names & {"State", "Signal", "Computed", "ReactiveStore"}:
        return "reactive"
    return None


def _is_listed(cls: type, name: str) -> bool:
    if name.startswith("_") or name != cls.__name__:
        return False
    # Bases are listed too, a Mobject being a null layer and an empty VMobject a path to
    # draw; only what cannot be made at all is not: abstract methods left unimplemented,
    # or a VFX whose apply() is still PostProcessEffect's NotImplementedError
    if inspect.isabstract(cls):
        return False
    if cls.__name__ == "PostProcessEffect" or (
        "PostProcessEffect" in {k.__name__ for k in cls.__mro__}
        and not any("apply" in k.__dict__ for k in cls.__mro__ if k.__name__ != "PostProcessEffect")
    ):
        return False
    from datacut.camera.camera_frame import CameraFrame
    if issubclass(cls, CameraFrame):
        return False
    return True


def _required_args(specs: list[dict[str, Any]], first_mobject: str = "{selected}") -> list[str]:
    """
    Source for what a call must be given. A mobject is the one selected in the
    editor, `{selected}`, or for a second one, `{other}`.
    """
    out = []
    mob_token = first_mobject
    for s in specs:
        if s["kind"] == "positional" and s["required"]:
            if s["placeholder"] is None and s["widget"] == "mobject":
                out.append(mob_token)
                mob_token = "{other}"
                continue
            out.append(s["placeholder"] if s["placeholder"] is not None else s["name"])
        elif s["kind"] == "var_positional" and s["example"]:
            out.append(s["example"])
    return out


def _first_param_type(specs: list[dict[str, Any]]) -> str | None:
    if not specs:
        return None
    first = specs[0]
    if first["widget"] == "mobject":
        return first.get("mobject_base")
    return None


def _anim_target(specs: list[dict[str, Any]]) -> str:
    if not specs:
        return "none"
    first = specs[0]
    if first["widget"] == "mobject":
        return "frame" if first.get("mobject_base") == "CameraFrame" else "mob"
    if first["widget"] in ("point3", "point2"):
        return "point"
    if first["kind"] == "var_positional":
        return "mobs"
    return "mob" if first["name"] in ("mobject", "mob", "vmobject", "frame") else "none"


def _needs_target_mobject(cls: type, specs: list[dict[str, Any]]) -> bool:
    """
    A Transform whose target_mobject may be left out only because subclasses make their own
    (Fade, Restore...): one that does not, Transform itself, needs it handed in.
    """
    from datacut.animation.transform import Transform
    if not issubclass(cls, Transform):
        return False
    spec = next((s for s in specs if s["name"] == "target_mobject"), None)
    if spec is None or spec["required"]:
        return False
    return getattr(cls, "create_target") is getattr(Transform, "create_target")


def _own_doc(cls: type) -> str:
    """A class's own docstring, not one it inherits."""
    doc = cls.__dict__.get("__doc__")
    return inspect.cleandoc(doc).split("\n\n")[0] if isinstance(doc, str) else ""


def class_entry(cls: type, kind: str) -> dict[str, Any]:
    """The catalog entry of a class, without its parameters."""
    from datacut.mobject.types.vectorized_mobject import VMobject
    specs = param_specs(cls)
    is_class = isinstance(cls, type)
    flags = getattr(cls, "__editor_factory__", None) or {}
    entry: dict[str, Any] = {
        "name": cls.__name__,
        "kind": kind,
        "category": _category_of(cls),
        "module": cls.__module__,
        "bases": [k.__name__ for k in cls.__mro__[1:] if k is not object] if is_class else [],
        "doc": _own_doc(cls)[:300],
        "redirects": [
            {"via": r.via, "label": r.label, "receiver": r.receiver, "callable": r.callable_name}
            for r in (get_init_redirects(cls) if is_class else ())
        ],
    }
    if kind in ("mobject", "light"):
        entry["positional"] = _required_args(specs)
        entry["defaults"] = {}
        entry["is_vmobject"] = bool(is_class and issubclass(cls, VMobject)) or bool(flags.get("is_vmobject"))
    elif kind == "animation":
        target = _anim_target(specs)
        rest = specs[1:] if target in ("mob", "frame", "point") else specs
        entry["target"] = target
        entry["extra_args"] = _required_args(rest, "{other}" if target in ("mob", "frame") else "{selected}")
        if is_class and _needs_target_mobject(cls, specs):
            entry["extra_args"] = ["{other}", *entry["extra_args"]]
        entry["defaults"] = {}
        entry["requires_type"] = _first_param_type(specs)
    elif kind == "vfx":
        entry["params"] = [_vfx_param(s) for s in specs if not s["hidden"]]
        entry["frame_safe"] = bool(flags.get("frame_safe", getattr(cls, "frame_safe", True)))
        entry["frame_only"] = bool(flags.get("frame_only", getattr(cls, "frame_only", False)))
    else:
        entry["defaults"] = {}
        entry["params"] = [_vfx_param(s) for s in specs if not s["hidden"]]
    return entry


def _vfx_param(s: dict[str, Any]) -> dict[str, Any]:
    """A spec in the shape the VFX inspector has always read, besides its full form."""
    widget = s["widget"]
    typ = {"float": "float", "int": "int", "bool": "bool", "enum": "enum", "angle": "float"}.get(widget)
    if widget == "color":
        typ = "color_opt" if s["nullable"] else "color"
    if typ is None:
        typ = "code" if s["required"] else "expr"
    default = s["default"]
    if typ in ("float", "int"):
        try:
            default = float(eval(default, {"__builtins__": {}}, _math_env())) if default else 0.0
            default = int(default) if typ == "int" else default
        except Exception:
            pass
    elif typ == "bool":
        default = default == "True"
    elif typ == "enum" and default:
        try:
            default = ast.literal_eval(default)
        except Exception:
            pass
    elif default == "None":
        default = None
    out = dict(s, type=typ, default=default, default_src=s["default"])
    if typ == "enum":
        out["options_list"] = [ast.literal_eval(e) if e[:1] in "'\"" else e for e in (s["enum"] or [])]
    return out


@functools.lru_cache(maxsize=1)
def _exported_classes() -> tuple[tuple[str, type, str], ...]:
    import datacut
    out = []
    for name, obj in sorted(vars(datacut).items()):
        factory = getattr(obj, "__editor_factory__", None) if inspect.isfunction(obj) else None
        if factory and name == obj.__name__:
            out.append((name, obj, factory["kind"]))
            continue
        if not isinstance(obj, type) or not obj.__module__.startswith("datacut"):
            continue
        try:
            kind = _kind_of(obj)
        except Exception:
            kind = None
        if kind and _is_listed(obj, name):
            out.append((name, obj, kind))
    return tuple(out)


def find_class(name: str) -> type | None:
    for n, cls, _ in _exported_classes():
        if n == name:
            return cls
    obj = _resolve_manim_name(name)
    if isinstance(obj, type) or getattr(obj, "__editor_factory__", None):
        return obj
    return None


def class_kind(name: str) -> str | None:
    for n, _, kind in _exported_classes():
        if n == name:
            return kind
    cls = _resolve_manim_name(name)
    if isinstance(cls, type):
        try:
            return _kind_of(cls)
        except Exception:
            return None
    return None


@functools.lru_cache(maxsize=1)
def _catalog_cached() -> str:
    import json
    groups: dict[str, list] = {"mobjects": [], "animations": [], "vfx": [], "modifiers": [], "materials": [], "reactive": []}
    key = {"mobject": "mobjects", "light": "mobjects", "animation": "animations", "vfx": "vfx",
           "modifier": "modifiers", "material": "materials", "reactive": "reactive"}
    for name, cls, kind in _exported_classes():
        try:
            entry = class_entry(cls, kind)
        except Exception:
            continue
        groups[key[kind]].append(entry)
    # The `mob.animate.method(...)` builders, from the methods mobjects mark
    from datacut.mobject.mobject import Mobject
    for m in method_specs(Mobject):
        if not m["animatable"]:
            continue
        groups["animations"].append({
            "name": f"animate.{m['name']}",
            "kind": "animation",
            "category": "Animate Builder",
            "target": "mob",
            "extra_args": _required_args(m["params"]),
            "defaults": {},
            "requires_type": None,
            "doc": m["doc"],
        })
    return json.dumps(groups)


def build_catalog() -> dict[str, list[dict[str, Any]]]:
    import json
    return json.loads(_catalog_cached())


def color_palette() -> list[tuple[str, str]]:
    """Every named color in datacut.constants, as (name, hex)."""
    import datacut.constants as c
    out = []
    for name in dir(c):
        val = getattr(c, name)
        if name.isupper() and isinstance(val, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", val):
            out.append((name, val.upper()))
    order = ["WHITE", "BLACK", "GREY", "GRAY"]
    return sorted(out, key=lambda kv: (0 if kv[0] in order else 1, kv[0]))


def direction_names() -> list[str]:
    import numpy as np
    import datacut.constants as c
    out = []
    for name in dir(c):
        val = getattr(c, name)
        if name.isupper() and isinstance(val, np.ndarray) and val.shape == (3,) and np.all(np.abs(val) <= 1.0001) and len(name) <= 6:
            out.append(name)
    first = ["ORIGIN", "UP", "DOWN", "LEFT", "RIGHT", "UL", "UR", "DL", "DR", "IN", "OUT"]
    return [n for n in first if n in out] + sorted(n for n in out if n not in first)


def rate_functions() -> list[dict[str, Any]]:
    """Every rate function datacut exports: a function of t alone in a rate function module."""
    import datacut
    out = []
    for name, obj in vars(datacut).items():
        if name.startswith("_") or not inspect.isfunction(obj):
            continue
        mod = obj.__module__ or ""
        if not mod.endswith(("rate_functions", "physics")):
            continue
        try:
            params = [p for p in inspect.signature(obj).parameters.values() if p.default is p.empty]
        except (TypeError, ValueError):
            continue
        if len(params) != 1 or params[0].name not in ("t", "alpha", "x"):
            continue
        doc = (inspect.getdoc(obj) or "").strip().split("\n")[0]
        group = "Spring Physics" if "spring" in name else (
            getattr(sys.modules.get(mod), "__editor_category__", None) or mod.rsplit(".", 1)[-1].replace("_", " ").title()
        )
        out.append({"name": name, "group": group, "desc": doc})
    return sorted(out, key=lambda r: (r["group"] != "Standard", r["group"], r["name"]))


# ---------------------------------------------------------------------------
# What the editor asks for one class at a time
# ---------------------------------------------------------------------------

def describe_class(name: str, receiver_class: str | None = None) -> dict[str, Any]:
    """Parameters, constructors and methods of a datacut class, for the inspector."""
    cls = find_class(name)
    if cls is None:
        return {"ok": False, "error": f"Unknown class {name}"}
    kind = class_kind(name) or "mobject"
    out: dict[str, Any] = {
        "ok": True,
        "name": name,
        "kind": kind,
        "params": param_specs(cls),
        "redirects": redirect_specs(cls, receiver_class) if isinstance(cls, type) else [],
        "methods": method_specs(cls) if kind in ("mobject", "light") and isinstance(cls, type) else [],
        "bases": [k.__name__ for k in cls.__mro__[1:] if k is not object] if isinstance(cls, type) else [],
        # Its own: Axes is no "Mathematical Object" for having none and Mobject one
        "doc": (_own_doc(cls) if isinstance(cls, type) else (inspect.getdoc(cls) or "").strip().split("\n\n")[0])[:400],
    }
    return out


def describe_class_json(name: str, receiver_class: str | None = None) -> str:
    import json
    try:
        return json.dumps(describe_class(name, receiver_class or None))
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def _custom_level_params(level: dict[str, Any], chain: list[dict[str, Any]], builtin: Any) -> list[dict[str, Any]]:
    """
    The parameters of a project class (`level`) whose project parents are `chain`, nearest
    first, ending at datacut's `builtin`: its own, then what it hands on through **kwargs,
    less what it sets itself and, when **kwargs goes to several calls, what any of them
    would refuse.
    """
    own = [dict(s) for s in level.get("param_specs") or []]
    names = {s["name"] for s in own}
    if not level.get("passes_kwargs", True):
        return own
    if chain:
        parent_specs = _custom_level_params(chain[0], chain[1:], builtin)
    elif isinstance(builtin, type):
        parent_specs = param_specs(builtin)
    else:
        return own

    def accepted(specs: list[dict[str, Any]], n_pos: int) -> set[str]:
        out, n = set(), 0
        for sp in specs:
            if sp["kind"] == "var_positional":
                continue
            if sp["kind"] == "positional":
                n += 1
                if n <= n_pos:
                    continue
            out.add(sp["name"])
        return out

    consumed = set(level.get("super_kwargs") or [])
    allowed: set[str] | None = None
    calls = level.get("kw_calls") or []
    if len(calls) > 1:
        for c in calls:
            consumed |= set(c.get("consumed") or [])
            callee = c.get("callee", "")
            n_pos = int(c.get("n_pos") or 0)
            acc: set[str] | None = None
            if callee.startswith("super()"):
                acc = accepted(parent_specs, n_pos)
            elif not callee.startswith("self."):
                cname = callee.removesuffix(".__init__").split(".")[-1]
                idx = next((i for i, p in enumerate(chain) if p.get("name") == cname), None)
                if idx is not None:
                    acc = accepted(_custom_level_params(chain[idx], chain[idx + 1:], builtin), n_pos)
                else:
                    target = find_class(cname) or _resolve_manim_name(cname)
                    if isinstance(target, type):
                        acc = accepted(param_specs(target), n_pos)
            if acc is not None:
                acc |= set(c.get("popped") or [])
                allowed = acc if allowed is None else (allowed & acc)
    skip = int(level.get("super_positional") or 0)
    n = 0
    for sp in parent_specs:
        if sp["kind"] == "positional":
            n += 1
            if n <= skip:
                continue
        if sp["name"] in names or sp["name"] in consumed or sp["kind"] == "var_positional":
            continue
        if allowed is not None and sp["name"] not in allowed:
            continue
        names.add(sp["name"])
        own.append(dict(sp, kind="keyword"))
    return own


def describe_custom_class(entry: dict[str, Any]) -> dict[str, Any]:
    """
    A class in the user's project, read without running it: the parameters
    discover_custom_classes found in its __init__, then, if it passes **kwargs on,
    those of the nearest datacut class it derives from.
    """
    own = list(entry.get("param_specs") or [])
    names = {s["name"] for s in own}
    builtin = find_class(entry["builtin_base"]) if entry.get("builtin_base") else None
    if builtin is None:
        for b in entry.get("bases") or []:
            builtin = find_class(b)
            if builtin is not None:
                break
    chain = list(entry.get("custom_chain") or [])
    own = _custom_level_params(entry, chain, builtin)
    methods = method_specs(builtin) if isinstance(builtin, type) else []
    # Its own @editor_method methods and its project parents', over what it inherits
    own_methods = list(entry.get("editor_methods") or [])
    for parent in entry.get("custom_chain") or []:
        known = {m["name"] for m in own_methods}
        own_methods += [m for m in parent.get("editor_methods") or [] if m["name"] not in known]
    own_names = {m["name"] for m in own_methods}
    methods = own_methods + [m for m in methods if m["name"] not in own_names]
    redirects = []
    for r in entry.get("redirects") or []:
        func = None
        if r.get("receiver"):
            recv = _resolve_manim_name(r["receiver"])
            func = getattr(recv, r["callable"], None) if recv is not None else None
            skip = 1
        else:
            func = _resolve_manim_name(r["callable"])
            skip = 0
        params = _callable_specs(func, r["via"], skip, _module_globals(_unwrap(func)))[0] if func is not None else list(r.get("params") or [])
        redirects.append(dict(r, returns=entry.get("name"), params=params))
    return {
        "ok": True,
        "name": entry.get("name"),
        "kind": entry.get("kind", "mobject"),
        "params": own,
        "redirects": redirects,
        "methods": methods,
        "bases": entry.get("bases") or [],
        "doc": entry.get("doc", ""),
    }


def specs_from_source_function(
    fn: ast.FunctionDef,
    owner: str,
    skip_self: bool = True,
    aliases: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Specs of a function read from user source, as discover_custom_classes reads
    them: annotations resolve against datacut.typing, datacut, and module-level
    type aliases (e.g. `TabularData = Annotated[Any, Widget("tabular_data")]`).
    """
    a = fn.args
    positional = list(a.posonlyargs) + list(a.args)
    if skip_self and positional:
        positional = positional[1:]
        defaults_all = list(a.defaults)
        n_req = len(positional) - len(defaults_all)
        if n_req < 0:
            defaults_all = defaults_all[-len(positional):] if positional else []
            n_req = 0
    else:
        defaults_all = list(a.defaults)
        n_req = len(positional) - len(defaults_all)
    defaults = [None] * n_req + defaults_all
    doc = _parse_doc_params(ast.get_docstring(fn))
    alias_map = aliases or {}

    def _ann_src(ann: ast.AST | None) -> str | None:
        if ann is None:
            return None
        s = ast.unparse(ann)
        return alias_map.get(s, s)

    specs = []
    for arg, d in zip(positional, defaults):
        specs.append(_spec(arg.arg, "positional", owner, _ann_src(arg.annotation),
                           ast.unparse(d) if d is not None else None, "", doc.get(arg.arg, ""), {}))
    if a.vararg is not None:
        specs.append(_spec(a.vararg.arg, "var_positional", owner, _ann_src(a.vararg.annotation),
                           None, "", doc.get(a.vararg.arg, ""), {}))
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        specs.append(_spec(arg.arg, "keyword", owner, _ann_src(arg.annotation),
                           ast.unparse(d) if d is not None else None, "", doc.get(arg.arg, ""), {}))
    extra: dict[str, Any] = {"passes_kwargs": a.kwarg is not None, "super_kwargs": [], "super_positional": 0}
    sc = _super_call_of(fn)
    if sc is not None:
        extra["super_positional"] = sc[0]
        extra["super_kwargs"] = sorted(sc[1])
        extra["passes_kwargs"] = extra["passes_kwargs"] and sc[2]
    extra["kw_calls"] = [
        {"callee": ast.unparse(callee), "n_pos": min(n_pos, ALL_POSITIONAL), "consumed": sorted(consumed), "popped": sorted(popped)}
        for callee, n_pos, consumed, popped in _kwargs_calls(fn)
    ]
    return specs, extra


# ---------------------------------------------------------------------------
# Switching between ways of building
# ---------------------------------------------------------------------------

def constructor_params(owner: str, via: str | None, receiver_class: str | None = None) -> list[dict[str, Any]]:
    """The parameters of one way of building `owner`: calling it (via None) or a redirect."""
    cls = find_class(owner)
    if cls is None:
        return []
    if not via:
        return param_specs(cls)
    leaf = via.rsplit(".", 1)[-1]
    for r in redirect_specs(cls, receiver_class) if isinstance(cls, type) else []:
        if r["callable"] == leaf:
            return r["params"]
    return []


def remap_call_args(
    owner: str,
    from_via: str | None,
    to_via: str | None,
    args: list[str],
    kwargs: dict[str, str],
    receiver_class: str | None = None,
) -> tuple[list[str], dict[str, str], list[str]]:
    """
    The arguments of a call of one way of building `owner` as another's: what
    has the same name, or one InitRedirect.arg_map pairs it with, carries over.
    Returns (args, kwargs, names dropped for the new one not taking them).
    """
    cls = find_class(owner)
    redirects = {r.callable_name: r for r in get_init_redirects(cls)} if isinstance(cls, type) else {}
    from_specs = constructor_params(owner, from_via, receiver_class)
    to_specs = constructor_params(owner, to_via, receiver_class)

    def to_class_name(name: str, via: str | None) -> str:
        r = redirects.get((via or "").rsplit(".", 1)[-1]) if via else None
        if r is None:
            return name
        inverse = {v: k for k, v in r.arg_map.items()}
        return inverse.get(name, name)

    def from_class_name(name: str, via: str | None) -> str:
        r = redirects.get((via or "").rsplit(".", 1)[-1]) if via else None
        return r.arg_map.get(name, name) if r is not None else name

    named: dict[str, str] = {}
    rest: list[str] = []
    positional = [s for s in from_specs if s["kind"] == "positional"]
    var_pos = next((s for s in from_specs if s["kind"] == "var_positional"), None)
    for i, a in enumerate(args):
        if i < len(positional):
            named[to_class_name(positional[i]["name"], from_via)] = a
        elif var_pos is not None:
            rest.append(a)
    for k, v in kwargs.items():
        named[to_class_name(k, from_via)] = v

    new_args: list[str] = []
    new_kwargs: dict[str, str] = {}
    taken = set()
    for s in to_specs:
        cname = to_class_name(s["name"], to_via)
        if s["kind"] == "positional" and s["required"]:
            if cname in named:
                new_args.append(named[cname])
                taken.add(cname)
            elif s["placeholder"] is not None:
                new_args.append(s["placeholder"])
            else:
                break
        elif s["kind"] == "var_positional":
            new_args.extend(rest)
            rest = []
    accepted = {to_class_name(s["name"], to_via) for s in to_specs}
    dropped = []
    for cname, v in named.items():
        if cname in taken:
            continue
        if cname in accepted:
            new_kwargs[from_class_name(cname, to_via)] = v
        else:
            dropped.append(cname)
    return new_args, new_kwargs, dropped


def remap_call_args_json(payload_json: str) -> str:
    import json
    p = json.loads(payload_json)
    args, kwargs, dropped = remap_call_args(
        p["owner"], p.get("from_via") or None, p.get("to_via") or None,
        list(p.get("args") or []), dict(p.get("kwargs") or {}), p.get("receiver_class") or None,
    )
    return json.dumps({"args": args, "kwargs": kwargs, "dropped": dropped})


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------

def bound_violation(spec: dict[str, Any], value: Any) -> str | None:
    """Why `value` crosses the hard limits of `spec` (Bounds, or a strict Range), or None."""
    lo, hi, excl = spec.get("lower"), spec.get("upper"), spec.get("exclusive")
    if (lo is None and hi is None) or isinstance(value, bool):
        return None
    try:
        vals = [float(v) for v in (value if isinstance(value, (list, tuple)) else [value])]
    except (TypeError, ValueError):
        return None  # not a number (None, an array of points...): nothing to check
    name = spec.get("name", "value")
    for v in vals:
        if lo is not None and (v < lo or (excl and v == lo)):
            return f"{name} must be {'>' if excl else '>='} {lo:g}"
        if hi is not None and (v > hi or (excl and v == hi)):
            return f"{name} must be {'<' if excl else '<='} {hi:g}"
    return None


def call_bound_violation(
    specs: list[dict[str, Any]], args: list[Any], kwargs: dict[str, Any]
) -> str | None:
    """The first argument of a call (values, not source) that crosses its parameter's limits."""
    positional = [s for s in specs if s["kind"] == "positional"]
    for s, v in zip(positional, args):
        err = bound_violation(s, v)
        if err:
            return err
    by_name = {s["name"]: s for s in specs}
    for k, v in kwargs.items():
        if k in by_name:
            err = bound_violation(by_name[k], v)
            if err:
                return err
    return None


def call_conflict(specs: list[dict[str, Any]], n_args: int, kwarg_names: Any) -> str | None:
    """Two parameters of one OneOf group set by the same call, as "file_name and svg_string"."""
    given = set(kwarg_names)
    positional = [s for s in specs if s["kind"] == "positional"]
    given |= {s["name"] for s in positional[:n_args]}
    groups: dict[str, list[str]] = {}
    for s in specs:
        if s.get("one_of") and s["name"] in given:
            groups.setdefault(s["one_of"], []).append(s["name"])
    for names in groups.values():
        if len(names) > 1:
            return f"{' and '.join(names)} cannot be set together"
    return None
