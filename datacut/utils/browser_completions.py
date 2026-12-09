from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import json
import keyword
import os
import re
import sys
import typing
from dataclasses import dataclass
from typing import Any


# Caches for runtime introspection so repeated completions stay fast.
_MODULE_STAR_EXPORTS_CACHE: dict[str, list[dict[str, str]]] = {}
_MODULE_MEMBERS_CACHE: dict[str, list[dict[str, str]]] = {}
_CLASS_MEMBERS_CACHE: dict[int, list[dict[str, str]]] = {}
_BUILTIN_MEMBERS_CACHE: dict[int, list[dict[str, str]]] = {}

_MAX_EXPORT_ITEMS = 5000
_MAX_MEMBER_ITEMS = 1000


@dataclass(frozen=True)
class ModuleRef:
    module: Any
    name: str


@dataclass(frozen=True)
class RuntimeClassRef:
    cls: type


@dataclass(frozen=True)
class InstanceType:
    cls: type
    type_args: tuple[Any, ...] = ()


@dataclass(frozen=True)
class RuntimeCallableRef:
    func: Any
    owner_type: InstanceType | None = None


@dataclass(frozen=True)
class RuntimeValueRef:
    value: Any


@dataclass(frozen=True)
class UserClassRef:
    node: ast.ClassDef


@dataclass(frozen=True)
class UserClassInstance:
    node: ast.ClassDef


@dataclass(frozen=True)
class UserFuncRef:
    node: ast.FunctionDef | ast.AsyncFunctionDef
    enclosing_class: ast.ClassDef | None = None


@dataclass(frozen=True)
class AnimateProxy:
    target: Any


@dataclass(frozen=True)
class UnionType:
    options: tuple[Any, ...]


def _is_browser_internal_member(name: str, owner_cls: type | None = None) -> bool:
    """Return True for internal browser/WASM async bridge methods on DataCut classes."""
    if owner_cls is not None:
        mod = getattr(owner_cls, "__module__", "") or ""
        if not mod.startswith("datacut"):
            return False
    low = name.lower()
    return (
        name.endswith("_async")
        or name.startswith("browser_")
        or name in ("create", "has_async_updaters")
        or "pyodide" in low
        or "wasm" in low
    )


def _classify_runtime_obj(name: str, obj: Any) -> tuple[str, str]:
    """Return (monaco_kind_name, detail) for a runtime Python object."""
    if inspect.ismodule(obj):
        return "Module", f"module {getattr(obj, '__name__', name)}"
    if inspect.isclass(obj):
        return "Class", f"class {getattr(obj, '__name__', name)}"
    if isinstance(obj, property):
        ret = _format_return_hint(obj.fget)
        return "Property", f"property -> {ret}" if ret else "property"
    if callable(obj):
        sig = _format_callable_detail(obj)
        kind = "Function"
        if inspect.ismethod(obj) or inspect.ismethoddescriptor(obj):
            kind = "Method"
        return kind, sig
    if name.isupper() and not name.startswith("_"):
        return "Constant", type(obj).__name__
    return "Variable", type(obj).__name__


def _format_return_hint(func: Any) -> str:
    if func is None:
        return ""
    try:
        ann = getattr(func, "__annotations__", None)
        if isinstance(ann, dict) and "return" in ann:
            ret = ann["return"]
            if isinstance(ret, str):
                return ret
            return getattr(ret, "__name__", str(ret))
    except Exception:
        pass
    return ""


def _format_callable_detail(func: Any) -> str:
    try:
        sig = str(inspect.signature(func))
        if len(sig) > 80:
            sig = sig[:77] + "..."
        return sig
    except Exception:
        return "callable"


def invalidate_module_cache(module_name: str | None = None) -> None:
    """Clear cached exports/members for a module (or all modules if None)."""
    if module_name is None:
        _MODULE_STAR_EXPORTS_CACHE.clear()
        _MODULE_MEMBERS_CACHE.clear()
        return
    for cache in (_MODULE_STAR_EXPORTS_CACHE, _MODULE_MEMBERS_CACHE):
        cache.pop(module_name, None)
        prefix = module_name + "."
        for key in list(cache.keys()):
            if key.startswith(prefix):
                cache.pop(key, None)


def _import_module_safe(module_name: str) -> Any | None:
    if not module_name or not all(part.isidentifier() for part in module_name.split(".")):
        return None
    if os.path.isdir("/assets") and "/assets" not in sys.path:
        sys.path.insert(0, "/assets")
    mod = sys.modules.get(module_name)
    if mod is not None:
        return mod
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def get_module_star_exports(module_name: str) -> list[dict[str, str]]:
    """Return all symbols exported by `from <module_name> import *`."""
    cached = _MODULE_STAR_EXPORTS_CACHE.get(module_name)
    if cached is not None:
        return cached

    mod = _import_module_safe(module_name)
    if mod is None:
        return []

    raw_all = getattr(mod, "__all__", None)
    if isinstance(raw_all, (list, tuple, set)) and len(raw_all) > 0:
        names = [n for n in raw_all if isinstance(n, str) and n]
    else:
        try:
            names = [n for n in dir(mod) if not n.startswith("_")]
        except Exception:
            names = []

    items: list[dict[str, str]] = []
    for name in names[:_MAX_EXPORT_ITEMS]:
        try:
            obj = getattr(mod, name)
            kind, detail = _classify_runtime_obj(name, obj)
            detail = f"{detail} ({module_name})" if detail else f"from {module_name}"
        except Exception:
            kind, detail = "Variable", f"from {module_name}"
        items.append({"label": name, "kind": kind, "detail": detail})

    _MODULE_STAR_EXPORTS_CACHE[module_name] = items
    return items


def get_module_members(module_name: str) -> list[dict[str, str]]:
    """Return all public attributes of a module (for `mod.<tab>` or `from mod import <tab>`)."""
    cached = _MODULE_MEMBERS_CACHE.get(module_name)
    if cached is not None:
        return cached

    mod = _import_module_safe(module_name)
    if mod is None:
        return []

    try:
        names = [n for n in dir(mod) if not n.startswith("_")]
    except Exception:
        names = []

    items: list[dict[str, str]] = []
    for name in names[:_MAX_EXPORT_ITEMS]:
        try:
            obj = getattr(mod, name)
            kind, detail = _classify_runtime_obj(name, obj)
        except Exception:
            kind, detail = "Variable", module_name
        items.append({"label": name, "kind": kind, "detail": detail})

    _MODULE_MEMBERS_CACHE[module_name] = items
    return items


def get_runtime_class_members(cls: type, include_private: bool = False) -> list[dict[str, str]]:
    """Return attributes, properties, and methods of a runtime class (including inherited)."""
    if not include_private:
        cached = _CLASS_MEMBERS_CACHE.get(id(cls))
        if cached is not None:
            return cached

    seen: set[str] = set()
    items: list[dict[str, str]] = []
    owner_name = getattr(cls, "__name__", str(cls))

    # 1. Inspect class MRO for raw descriptors (properties, methods, class/static methods)
    #    and type annotations on attributes.
    mro = getattr(cls, "__mro__", (cls,))
    for base in mro:
        base_dict = getattr(base, "__dict__", {})
        for name, raw in base_dict.items():
            if name in seen:
                continue
            if not include_private and name.startswith("_"):
                continue
            if name.startswith("__") and name.endswith("__") and not (include_private and name in _OVERRIDE_DUNDER_ALLOW):
                continue
            if _is_browser_internal_member(name, cls):
                continue
            seen.add(name)
            if isinstance(raw, property):
                ret = _format_return_hint(raw.fget)
                detail = f"property -> {ret}" if ret else f"property ({owner_name})"
                items.append({"label": name, "kind": "Property", "detail": detail})
            elif isinstance(raw, (classmethod, staticmethod)):
                fn = raw.__func__
                items.append({"label": name, "kind": "Method", "detail": _format_callable_detail(fn)})
            elif inspect.isfunction(raw) or inspect.ismethoddescriptor(raw) or inspect.isbuiltin(raw) or callable(raw):
                items.append({"label": name, "kind": "Method", "detail": _format_callable_detail(raw)})
            elif inspect.isclass(raw):
                items.append({"label": name, "kind": "Class", "detail": f"class {raw.__name__}"})
            else:
                kind = "Constant" if name.isupper() else "Field"
                items.append({"label": name, "kind": kind, "detail": type(raw).__name__})

        annotations = base_dict.get("__annotations__")
        if isinstance(annotations, dict):
            for name, ann in annotations.items():
                if name in seen:
                    continue
                if not include_private and name.startswith("_"):
                    continue
                if _is_browser_internal_member(name, base):
                    continue
                seen.add(name)
                ann_str = ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann))
                items.append({"label": name, "kind": "Field", "detail": ann_str})

    # 2. Catch any dynamic attributes exposed by dir(cls)
    try:
        for name in dir(cls):
            if name in seen:
                continue
            if not include_private and name.startswith("_"):
                continue
            if name.startswith("__") and name.endswith("__") and not (include_private and name in _OVERRIDE_DUNDER_ALLOW):
                continue
            if _is_browser_internal_member(name, cls):
                continue
            seen.add(name)
            try:
                val = getattr(cls, name)
                kind, detail = _classify_runtime_obj(name, val)
                if kind == "Function":
                    kind = "Method"
            except Exception:
                kind, detail = "Field", owner_name
            items.append({"label": name, "kind": kind, "detail": detail})
    except Exception:
        pass

    items.sort(key=lambda it: it["label"].lower())
    if len(items) > _MAX_MEMBER_ITEMS:
        items = items[:_MAX_MEMBER_ITEMS]

    if not include_private:
        _CLASS_MEMBERS_CACHE[id(cls)] = items
    return items


def _parse_source_tolerant(source: str, cursor_line: int) -> ast.Module | None:
    """Parse Python source, tolerating incomplete syntax on/near the cursor line."""
    try:
        return ast.parse(source)
    except SyntaxError:
        pass

    lines = source.splitlines()
    if not lines:
        return ast.Module(body=[], type_ignores=[])

    patched = list(lines)

    def _replace_with_pass(line_idx: int) -> None:
        if 0 <= line_idx < len(patched):
            raw = patched[line_idx]
            indent = raw[: len(raw) - len(raw.lstrip(" \t"))]
            patched[line_idx] = indent + "pass"

    # First replace the cursor line with `pass` (e.g. `x.` or `from datacut import `)
    if 1 <= cursor_line <= len(patched):
        _replace_with_pass(cursor_line - 1)
        try:
            return ast.parse("\n".join(patched))
        except SyntaxError:
            pass

    # Iteratively patch any remaining syntax error lines (up to 8 attempts)
    for _ in range(8):
        try:
            return ast.parse("\n".join(patched))
        except SyntaxError as err:
            err_line = err.lineno
            if err_line is None or err_line < 1 or err_line > len(patched):
                break
            if patched[err_line - 1].strip() == "pass":
                # Could be an incomplete header (e.g. `if x:` with empty body) or unclosed paren
                if err_line >= 2:
                    _replace_with_pass(err_line - 2)
                else:
                    break
            else:
                _replace_with_pass(err_line - 1)

    # Final fallback: parse only the prefix before cursor_line
    prefix_lines = lines[: max(0, cursor_line - 1)]
    while prefix_lines:
        try:
            return ast.parse("\n".join(prefix_lines))
        except SyntaxError:
            prefix_lines.pop()

    return ast.Module(body=[], type_ignores=[])


def _extract_member_expression(line_prefix: str) -> tuple[str, str] | None:
    """If line_prefix ends with `<expr>.<partial_ident>`, return `(expr, partial_ident)`."""
    # Extract optional trailing identifier being typed after the dot
    i = len(line_prefix)
    while i > 0 and (line_prefix[i - 1].isalnum() or line_prefix[i - 1] == "_"):
        i -= 1
    partial = line_prefix[i:]

    # Skip whitespace before partial (unlikely, usually empty)
    j = i
    while j > 0 and line_prefix[j - 1] in " \t":
        j -= 1

    if j <= 0 or line_prefix[j - 1] != ".":
        return None
    # Reject ellipsis or double-dot
    if j >= 2 and line_prefix[j - 2] == ".":
        return None

    dot_pos = j - 1
    k = dot_pos
    while k > 0 and line_prefix[k - 1] in " \t":
        k -= 1
    if k <= 0:
        return None

    # Walk backwards over a Python postfix expression:
    # names, attributes, calls (...), subscripts [...], and parenthesized expressions (...)
    depth_paren = 0
    depth_bracket = 0
    in_quote: str | None = None
    pos = k - 1
    while pos >= 0:
        ch = line_prefix[pos]
        if in_quote is not None:
            if ch == in_quote and (pos == 0 or line_prefix[pos - 1] != "\\"):
                in_quote = None
            pos -= 1
            continue

        if ch in ("'", '"'):
            in_quote = ch
            pos -= 1
            continue

        if ch == ")":
            depth_paren += 1
            pos -= 1
            continue
        if ch == "(":
            if depth_paren > 0:
                depth_paren -= 1
                pos -= 1
                continue
            break
        if ch == "]":
            depth_bracket += 1
            pos -= 1
            continue
        if ch == "[":
            if depth_bracket > 0:
                depth_bracket -= 1
                pos -= 1
                continue
            break

        if depth_paren > 0 or depth_bracket > 0:
            pos -= 1
            continue

        if ch.isalnum() or ch in ("_", "."):
            pos -= 1
            continue

        break

    expr = line_prefix[pos + 1 : k].strip()
    if not expr:
        return None
    # Avoid triggering on numeric literals like `3.`
    if expr.replace("_", "").isdigit():
        return None
    return expr, partial


def _wrap_runtime_object(obj: Any) -> Any:
    if obj is None:
        return None
    if inspect.ismodule(obj):
        return ModuleRef(obj, getattr(obj, "__name__", ""))
    if inspect.isclass(obj):
        return RuntimeClassRef(obj)
    if callable(obj):
        return RuntimeCallableRef(obj)
    return InstanceType(type(obj))


def _unwrap_optional_union(tp: Any) -> Any:
    if isinstance(tp, UnionType):
        non_none = [o for o in tp.options if o is not None and o != InstanceType(type(None))]
        if not non_none:
            return None
        if len(non_none) == 1:
            return non_none[0]
        return UnionType(tuple(non_none))
    return tp


class _TypeAnalyzer:
    """Lightweight static + runtime type analyzer for browser editor completions."""

    def __init__(self, tree: ast.Module, cursor_line: int):
        self.tree = tree
        self.cursor_line = cursor_line
        self.star_modules: list[str] = []
        self.module_env: dict[str, Any] = {}
        self.user_classes: dict[str, ast.ClassDef] = {}
        self.user_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        self._inferring_funcs: set[int] = set()
        self._build_module_env()

    def _build_module_env(self) -> None:
        # Builtins
        for name in dir(builtins):
            if not name.startswith("_"):
                val = getattr(builtins, name, None)
                if inspect.isclass(val):
                    self.module_env[name] = RuntimeClassRef(val)
                elif callable(val):
                    self.module_env[name] = RuntimeCallableRef(val)

        # First pass: imports, top-level class/func definitions
        for stmt in self.tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                self._apply_import(stmt, self.module_env, record_star=True)
            elif isinstance(stmt, ast.ClassDef):
                self.user_classes[stmt.name] = stmt
                self.module_env[stmt.name] = UserClassRef(stmt)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.user_funcs[stmt.name] = stmt
                self.module_env[stmt.name] = UserFuncRef(stmt)

        # Second pass: top-level assignments & annotations up to cursor_line
        for stmt in self.tree.body:
            if getattr(stmt, "lineno", 0) > self.cursor_line:
                continue
            if not isinstance(stmt, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                self._apply_stmt(stmt, self.module_env, enclosing_class=None)

    def _apply_import(self, stmt: ast.Import | ast.ImportFrom, env: dict[str, Any], record_star: bool = False) -> None:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                mod_name = alias.name
                if alias.asname:
                    mod = _import_module_safe(mod_name)
                    if mod is not None:
                        env[alias.asname] = ModuleRef(mod, mod_name)
                else:
                    top = mod_name.split(".")[0]
                    mod = _import_module_safe(top)
                    if mod is not None:
                        env[top] = ModuleRef(mod, top)
        elif isinstance(stmt, ast.ImportFrom):
            mod_name = stmt.module
            if not mod_name or stmt.level > 0:
                return
            mod = _import_module_safe(mod_name)
            for alias in stmt.names:
                if alias.name == "*":
                    if record_star and mod_name not in self.star_modules:
                        self.star_modules.append(mod_name)
                    if mod is not None:
                        raw_all = getattr(mod, "__all__", None)
                        if isinstance(raw_all, (list, tuple, set)) and len(raw_all) > 0:
                            export_names = [n for n in raw_all if isinstance(n, str)]
                        else:
                            export_names = [n for n in dir(mod) if not n.startswith("_")]
                        for exp_name in export_names:
                            try:
                                env[exp_name] = _wrap_runtime_object(getattr(mod, exp_name))
                            except Exception:
                                pass
                else:
                    local_name = alias.asname or alias.name
                    if mod is not None and hasattr(mod, alias.name):
                        try:
                            env[local_name] = _wrap_runtime_object(getattr(mod, alias.name))
                            continue
                        except Exception:
                            pass
                    # Submodule import: `from pkg import submod`
                    submod = _import_module_safe(f"{mod_name}.{alias.name}")
                    if submod is not None:
                        env[local_name] = ModuleRef(submod, f"{mod_name}.{alias.name}")

    def _find_enclosing_scopes(self) -> tuple[ast.ClassDef | None, list[ast.FunctionDef | ast.AsyncFunctionDef]]:
        enclosing_class: ast.ClassDef | None = None
        enclosing_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

        def _contains(node: ast.AST) -> bool:
            start = getattr(node, "lineno", None)
            end = getattr(node, "end_lineno", None)
            if start is None:
                return False
            if end is None:
                return start <= self.cursor_line
            return start <= self.cursor_line <= end

        def _walk_body(stmts: list[ast.stmt]) -> None:
            nonlocal enclosing_class
            for stmt in stmts:
                if isinstance(stmt, ast.ClassDef) and _contains(stmt):
                    enclosing_class = stmt
                    _walk_body(stmt.body)
                    return
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and _contains(stmt):
                    enclosing_funcs.append(stmt)
                    _walk_body(stmt.body)
                    return

        _walk_body(self.tree.body)
        return enclosing_class, enclosing_funcs

    def build_cursor_env(self) -> tuple[dict[str, Any], ast.ClassDef | None]:
        env = dict(self.module_env)
        enclosing_class, enclosing_funcs = self._find_enclosing_scopes()

        if enclosing_class is not None:
            env["self"] = UserClassInstance(enclosing_class)
            env["cls"] = UserClassRef(enclosing_class)

        for func in enclosing_funcs:
            self._apply_func_params(func, env, enclosing_class)
            for stmt in func.body:
                if getattr(stmt, "lineno", 0) > self.cursor_line:
                    continue
                self._apply_stmt(stmt, env, enclosing_class=enclosing_class)

        return env, enclosing_class

    def _apply_func_params(
        self,
        func: ast.FunctionDef | ast.AsyncFunctionDef,
        env: dict[str, Any],
        enclosing_class: ast.ClassDef | None,
    ) -> None:
        args = func.args
        all_pos = list(args.posonlyargs) + list(args.args)
        num_defaults = len(args.defaults)
        default_offset = len(all_pos) - num_defaults

        for idx, arg in enumerate(all_pos):
            if idx == 0 and enclosing_class is not None and arg.arg in ("self", "cls"):
                env[arg.arg] = (
                    UserClassInstance(enclosing_class)
                    if arg.arg == "self"
                    else UserClassRef(enclosing_class)
                )
                continue
            if arg.annotation is not None:
                tp = self._eval_annotation(arg.annotation, env)
                if tp is not None:
                    env[arg.arg] = tp
                    continue
            if idx >= default_offset:
                default_expr = args.defaults[idx - default_offset]
                tp = self.eval_expr(default_expr, env, enclosing_class)
                if tp is not None:
                    env[arg.arg] = tp
                    continue
            env.setdefault(arg.arg, None)

        for arg, default_expr in zip(args.kwonlyargs, args.kw_defaults):
            if arg.annotation is not None:
                tp = self._eval_annotation(arg.annotation, env)
                if tp is not None:
                    env[arg.arg] = tp
                    continue
            if default_expr is not None:
                tp = self.eval_expr(default_expr, env, enclosing_class)
                if tp is not None:
                    env[arg.arg] = tp
                    continue
            env.setdefault(arg.arg, None)

        if args.vararg and args.vararg.annotation is not None:
            tp = self._eval_annotation(args.vararg.annotation, env)
            if tp is not None:
                env[args.vararg.arg] = InstanceType(tuple, (tp,))
        if args.kwarg and args.kwarg.annotation is not None:
            tp = self._eval_annotation(args.kwarg.annotation, env)
            if tp is not None:
                env[args.kwarg.arg] = InstanceType(dict, (InstanceType(str), tp))

    def _apply_stmt(
        self,
        stmt: ast.stmt,
        env: dict[str, Any],
        enclosing_class: ast.ClassDef | None,
    ) -> None:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            self._apply_import(stmt, env, record_star=False)
        elif isinstance(stmt, ast.ClassDef):
            env[stmt.name] = UserClassRef(stmt)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            env[stmt.name] = UserFuncRef(stmt, enclosing_class=enclosing_class)
        elif isinstance(stmt, ast.AnnAssign):
            tp = self._eval_annotation(stmt.annotation, env)
            if tp is None and stmt.value is not None:
                tp = self.eval_expr(stmt.value, env, enclosing_class)
            if tp is not None and isinstance(stmt.target, ast.Name):
                env[stmt.target.id] = tp
        elif isinstance(stmt, ast.Assign):
            val_tp = self.eval_expr(stmt.value, env, enclosing_class)
            for target in stmt.targets:
                if val_tp is not None:
                    self._bind_target(target, val_tp, env)
                elif isinstance(target, ast.Name):
                    env.setdefault(target.id, None)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            iter_tp = self.eval_expr(stmt.iter, env, enclosing_class)
            elem_tp = self._element_type(iter_tp)
            if elem_tp is not None:
                self._bind_target(stmt.target, elem_tp, env)
            for sub in stmt.body:
                if getattr(sub, "lineno", 0) <= self.cursor_line:
                    self._apply_stmt(sub, env, enclosing_class)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if item.optional_vars is not None:
                    ctx_tp = self.eval_expr(item.context_expr, env, enclosing_class)
                    if ctx_tp is not None:
                        self._bind_target(item.optional_vars, ctx_tp, env)
            for sub in stmt.body:
                if getattr(sub, "lineno", 0) <= self.cursor_line:
                    self._apply_stmt(sub, env, enclosing_class)
        elif isinstance(stmt, ast.If):
            for sub in stmt.body:
                if getattr(sub, "lineno", 0) <= self.cursor_line:
                    self._apply_stmt(sub, env, enclosing_class)
            for sub in stmt.orelse:
                if getattr(sub, "lineno", 0) <= self.cursor_line:
                    self._apply_stmt(sub, env, enclosing_class)
        elif isinstance(stmt, ast.Try):
            for sub in stmt.body:
                if getattr(sub, "lineno", 0) <= self.cursor_line:
                    self._apply_stmt(sub, env, enclosing_class)
            for handler in stmt.handlers:
                if handler.name and handler.type is not None:
                    exc_tp = self._eval_annotation(handler.type, env)
                    if exc_tp is not None:
                        env[handler.name] = exc_tp
                for sub in handler.body:
                    if getattr(sub, "lineno", 0) <= self.cursor_line:
                        self._apply_stmt(sub, env, enclosing_class)
            for sub in stmt.orelse:
                if getattr(sub, "lineno", 0) <= self.cursor_line:
                    self._apply_stmt(sub, env, enclosing_class)
            for sub in stmt.finalbody:
                if getattr(sub, "lineno", 0) <= self.cursor_line:
                    self._apply_stmt(sub, env, enclosing_class)
        elif isinstance(stmt, ast.While):
            for sub in stmt.body:
                if getattr(sub, "lineno", 0) <= self.cursor_line:
                    self._apply_stmt(sub, env, enclosing_class)

    def _bind_target(self, target: ast.AST, tp: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = tp
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(tp, InstanceType) and tp.cls is tuple and tp.type_args:
                for idx, elt in enumerate(target.elts):
                    if idx < len(tp.type_args):
                        self._bind_target(elt, tp.type_args[idx], env)
                    elif len(tp.type_args) == 1:
                        self._bind_target(elt, tp.type_args[0], env)

    def _element_type(self, container_tp: Any) -> Any:
        container_tp = _unwrap_optional_union(container_tp)
        if isinstance(container_tp, InstanceType):
            if container_tp.cls in (list, set, frozenset, tuple) and container_tp.type_args:
                return container_tp.type_args[0]
            if container_tp.cls is dict and container_tp.type_args:
                return container_tp.type_args[0]
            if container_tp.cls is range:
                return InstanceType(int)
            if container_tp.cls is str:
                return InstanceType(str)
        return None

    def _eval_annotation(self, node: ast.AST, env: dict[str, Any]) -> Any:
        # String forward-ref annotation like `x: "StringMobject"`
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                parsed = ast.parse(node.value, mode="eval").body
                return self._eval_annotation(parsed, env)
            except SyntaxError:
                return None

        if isinstance(node, ast.Constant) and node.value is None:
            return InstanceType(type(None))

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left = self._eval_annotation(node.left, env)
            right = self._eval_annotation(node.right, env)
            opts = [o for o in (left, right) if o is not None and o != InstanceType(type(None))]
            if not opts:
                return None
            return opts[0] if len(opts) == 1 else UnionType(tuple(opts))

        if isinstance(node, ast.Subscript):
            base_name = self._annotation_base_name(node.value)
            slice_node = node.slice
            if base_name in ("Optional", "typing.Optional"):
                return self._eval_annotation(slice_node, env)
            if base_name in ("Union", "typing.Union"):
                elts = slice_node.elts if isinstance(slice_node, ast.Tuple) else [slice_node]
                opts = [
                    self._eval_annotation(e, env)
                    for e in elts
                ]
                opts = [o for o in opts if o is not None and o != InstanceType(type(None))]
                if not opts:
                    return None
                return opts[0] if len(opts) == 1 else UnionType(tuple(opts))
            if base_name in ("Annotated", "typing.Annotated"):
                if isinstance(slice_node, ast.Tuple) and slice_node.elts:
                    return self._eval_annotation(slice_node.elts[0], env)
            if base_name in ("ClassVar", "Final", "typing.ClassVar", "typing.Final"):
                return self._eval_annotation(slice_node, env)
            if base_name in ("list", "List", "typing.List", "Sequence", "typing.Sequence", "Iterable", "typing.Iterable"):
                arg = self._eval_annotation(slice_node, env)
                return InstanceType(list, (arg,) if arg is not None else ())
            if base_name in ("set", "Set", "typing.Set"):
                arg = self._eval_annotation(slice_node, env)
                return InstanceType(set, (arg,) if arg is not None else ())
            if base_name in ("dict", "Dict", "typing.Dict", "Mapping", "typing.Mapping"):
                if isinstance(slice_node, ast.Tuple) and len(slice_node.elts) == 2:
                    k_tp = self._eval_annotation(slice_node.elts[0], env)
                    v_tp = self._eval_annotation(slice_node.elts[1], env)
                    return InstanceType(dict, (k_tp, v_tp))
                return InstanceType(dict)
            if base_name in ("tuple", "Tuple", "typing.Tuple"):
                elts = slice_node.elts if isinstance(slice_node, ast.Tuple) else [slice_node]
                args = tuple(self._eval_annotation(e, env) for e in elts if not (isinstance(e, ast.Constant) and e.value is Ellipsis))
                return InstanceType(tuple, args)
            # Generic user/runtime class like `MyBox[Typst]` -> resolve base
            return self._eval_annotation(node.value, env)

        # Plain Name or Attribute (e.g. `StringMobject`, `datacut.StringMobject`)
        ref = self.eval_expr(node, env, enclosing_class=None)
        return self._as_instance_type(ref)

    def _annotation_base_name(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = self._annotation_base_name(node.value)
            return f"{parent}.{node.attr}" if parent else node.attr
        return ""

    def _as_instance_type(self, ref: Any) -> Any:
        if isinstance(ref, RuntimeClassRef):
            return InstanceType(ref.cls)
        if isinstance(ref, UserClassRef):
            return UserClassInstance(ref.node)
        if isinstance(ref, (InstanceType, UserClassInstance, UnionType)):
            return ref
        return None

    def eval_expr(
        self,
        node: ast.AST,
        env: dict[str, Any],
        enclosing_class: ast.ClassDef | None,
    ) -> Any:
        if isinstance(node, ast.Await):
            return self.eval_expr(node.value, env, enclosing_class)

        if isinstance(node, ast.Constant):
            return InstanceType(type(node.value))

        if isinstance(node, ast.List):
            if node.elts:
                elem_tp = self.eval_expr(node.elts[0], env, enclosing_class)
                return InstanceType(list, (elem_tp,) if elem_tp is not None else ())
            return InstanceType(list)

        if isinstance(node, ast.Tuple):
            args = tuple(self.eval_expr(e, env, enclosing_class) for e in node.elts)
            return InstanceType(tuple, args)

        if isinstance(node, ast.Set):
            if node.elts:
                elem_tp = self.eval_expr(node.elts[0], env, enclosing_class)
                return InstanceType(set, (elem_tp,) if elem_tp is not None else ())
            return InstanceType(set)

        if isinstance(node, ast.Dict):
            if node.keys and node.values and node.keys[0] is not None:
                k_tp = self.eval_expr(node.keys[0], env, enclosing_class)
                v_tp = self.eval_expr(node.values[0], env, enclosing_class)
                return InstanceType(dict, (k_tp, v_tp))
            return InstanceType(dict)

        if isinstance(node, ast.ListComp):
            comp_env = dict(env)
            for gen in node.generators:
                iter_tp = self.eval_expr(gen.iter, comp_env, enclosing_class)
                elem_tp = self._element_type(iter_tp)
                if elem_tp is not None:
                    self._bind_target(gen.target, elem_tp, comp_env)
            elt_tp = self.eval_expr(node.elt, comp_env, enclosing_class)
            return InstanceType(list, (elt_tp,) if elt_tp is not None else ())

        if isinstance(node, ast.JoinedStr):
            return InstanceType(str)

        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in self.module_env:
                return self.module_env[node.id]
            return None

        if isinstance(node, ast.Attribute):
            owner = self.eval_expr(node.value, env, enclosing_class)
            return self._resolve_attribute(owner, node.attr, env)

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "super":
                target_cls_node = enclosing_class
                if node.args:
                    arg0 = self.eval_expr(node.args[0], env, enclosing_class)
                    if isinstance(arg0, UserClassRef):
                        target_cls_node = arg0.node
                if target_cls_node is not None and target_cls_node.bases:
                    base_instances: list[Any] = []
                    for base_ast in target_cls_node.bases:
                        base_ref = self.eval_expr(base_ast, env, None)
                        if isinstance(base_ref, RuntimeClassRef):
                            base_instances.append(InstanceType(base_ref.cls))
                        elif isinstance(base_ref, UserClassRef):
                            base_instances.append(UserClassInstance(base_ref.node))
                    if len(base_instances) == 1:
                        return base_instances[0]
                    if len(base_instances) > 1:
                        return UnionType(tuple(base_instances))
                return None
            callee = self.eval_expr(node.func, env, enclosing_class)
            return self._resolve_call(callee, node, env, enclosing_class)

        if isinstance(node, ast.Subscript):
            container = self.eval_expr(node.value, env, enclosing_class)
            return self._resolve_subscript(container, node.slice)

        if isinstance(node, ast.IfExp):
            body_tp = self.eval_expr(node.body, env, enclosing_class)
            else_tp = self.eval_expr(node.orelse, env, enclosing_class)
            if body_tp is not None and else_tp is not None and body_tp != else_tp:
                return UnionType((body_tp, else_tp))
            return body_tp or else_tp

        if isinstance(node, ast.BoolOp):
            for val in node.values:
                tp = self.eval_expr(val, env, enclosing_class)
                if tp is not None and tp != InstanceType(type(None)):
                    return tp
            return None

        if isinstance(node, ast.UnaryOp):
            return self.eval_expr(node.operand, env, enclosing_class)

        if isinstance(node, ast.BinOp):
            left = self.eval_expr(node.left, env, enclosing_class)
            if left is not None:
                return left
            return self.eval_expr(node.right, env, enclosing_class)

        return None

    def _resolve_subscript(self, container: Any, slice_node: ast.AST) -> Any:
        container = _unwrap_optional_union(container)
        if isinstance(container, InstanceType):
            if container.cls is list and container.type_args:
                return container.type_args[0]
            if container.cls is dict and len(container.type_args) == 2:
                return container.type_args[1]
            if container.cls is tuple and container.type_args:
                if isinstance(slice_node, ast.Constant) and isinstance(slice_node.value, int):
                    idx = slice_node.value
                    if -len(container.type_args) <= idx < len(container.type_args):
                        return container.type_args[idx]
                return container.type_args[0]
            if container.cls is str:
                return InstanceType(str)
        return None

    def _resolve_attribute(self, owner: Any, attr: str, env: dict[str, Any]) -> Any:
        owner = _unwrap_optional_union(owner)
        if owner is None:
            return None

        if isinstance(owner, ModuleRef):
            if hasattr(owner.module, attr):
                try:
                    return _wrap_runtime_object(getattr(owner.module, attr))
                except Exception:
                    pass
            submod = _import_module_safe(f"{owner.name}.{attr}")
            if submod is not None:
                return ModuleRef(submod, f"{owner.name}.{attr}")
            return None

        if isinstance(owner, RuntimeClassRef):
            cls = owner.cls
            raw = self._lookup_mro_raw(cls, attr)
            if isinstance(raw, classmethod):
                return RuntimeCallableRef(raw.__func__, owner_type=InstanceType(cls))
            if isinstance(raw, staticmethod):
                return RuntimeCallableRef(raw.__func__, owner_type=None)
            if raw is not None:
                if inspect.isclass(raw):
                    return RuntimeClassRef(raw)
                if callable(raw):
                    return RuntimeCallableRef(raw, owner_type=InstanceType(cls))
                return _wrap_runtime_object(raw)
            if hasattr(cls, attr):
                try:
                    return _wrap_runtime_object(getattr(cls, attr))
                except Exception:
                    return None
            return None

        if isinstance(owner, InstanceType):
            cls = owner.cls
            if attr == "animate":
                return AnimateProxy(owner)
            raw = self._lookup_mro_raw(cls, attr)
            if isinstance(raw, property):
                return self._resolve_runtime_return_type(raw.fget, owner_type=owner)
            if isinstance(raw, classmethod):
                return RuntimeCallableRef(raw.__func__, owner_type=owner)
            if isinstance(raw, staticmethod):
                return RuntimeCallableRef(raw.__func__, owner_type=None)
            if raw is not None:
                if inspect.isclass(raw):
                    return RuntimeClassRef(raw)
                if callable(raw):
                    return RuntimeCallableRef(raw, owner_type=owner)
                return _wrap_runtime_object(raw)
            # Check class annotations along MRO
            ann = self._lookup_mro_annotation(cls, attr)
            if ann is not None:
                return self._resolve_runtime_annotation_value(ann, cls, owner_type=owner)
            return None

        if isinstance(owner, AnimateProxy):
            # `mob.animate.shift(...)` returns an animation or chained builder; keep target for chaining
            return RuntimeCallableRef(lambda *a, **kw: None, owner_type=owner.target)

        if isinstance(owner, UserClassRef):
            return self._resolve_user_class_attr(owner.node, attr, is_instance=False)

        if isinstance(owner, UserClassInstance):
            if attr == "animate":
                return AnimateProxy(owner)
            return self._resolve_user_class_attr(owner.node, attr, is_instance=True)

        if isinstance(owner, UnionType):
            opts = []
            for opt in owner.options:
                resolved = self._resolve_attribute(opt, attr, env)
                if resolved is not None and resolved not in opts:
                    opts.append(resolved)
            if not opts:
                return None
            return opts[0] if len(opts) == 1 else UnionType(tuple(opts))

        return None

    def _lookup_mro_raw(self, cls: type, attr: str) -> Any:
        for base in getattr(cls, "__mro__", (cls,)):
            base_dict = getattr(base, "__dict__", {})
            if attr in base_dict:
                return base_dict[attr]
        return None

    def _lookup_mro_annotation(self, cls: type, attr: str) -> Any:
        for base in getattr(cls, "__mro__", (cls,)):
            ann = getattr(base, "__dict__", {}).get("__annotations__")
            if isinstance(ann, dict) and attr in ann:
                return ann[attr]
        return None

    def _resolve_user_class_attr(self, cls_node: ast.ClassDef, attr: str, is_instance: bool) -> Any:
        # 1. Check methods & class-level annotations/assignments
        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == attr:
                # Check @property
                is_prop = any(
                    isinstance(d, ast.Name) and d.id == "property"
                    for d in item.decorator_list
                )
                if is_prop and is_instance:
                    return self._infer_user_func_return(item, enclosing_class=cls_node)
                return UserFuncRef(item, enclosing_class=cls_node)
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == attr:
                tp = self._eval_annotation(item.annotation, self.module_env)
                if tp is not None:
                    return tp
                if item.value is not None:
                    return self.eval_expr(item.value, self.module_env, cls_node)
            if isinstance(item, ast.Assign):
                for t in item.targets:
                    if isinstance(t, ast.Name) and t.id == attr:
                        return self.eval_expr(item.value, self.module_env, cls_node)

        # 2. Check `self.<attr>` assignments/annotations in methods (especially __init__, setup)
        if is_instance:
            self_attrs = self._collect_user_class_self_attrs(cls_node)
            if attr in self_attrs:
                return self_attrs[attr]

        # 3. Check base classes
        for base_expr in cls_node.bases:
            base_ref = self.eval_expr(base_expr, self.module_env, enclosing_class=None)
            base_owner = self._as_instance_type(base_ref) if is_instance else base_ref
            if base_owner is not None:
                res = self._resolve_attribute(base_owner, attr, self.module_env)
                if res is not None:
                    return res

        return None

    def _collect_user_class_self_attrs(self, cls_node: ast.ClassDef) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        # Prefer __init__ and setup first, then other methods
        methods = [m for m in cls_node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
        methods.sort(key=lambda m: (0 if m.name == "__init__" else 1 if m.name == "setup" else 2))

        for method in methods:
            local_env = dict(self.module_env)
            self._apply_func_params(method, local_env, cls_node)
            for stmt in ast.walk(method):
                if isinstance(stmt, ast.AnnAssign):
                    if (
                        isinstance(stmt.target, ast.Attribute)
                        and isinstance(stmt.target.value, ast.Name)
                        and stmt.target.value.id == "self"
                    ):
                        tp = self._eval_annotation(stmt.annotation, local_env)
                        if tp is None and stmt.value is not None:
                            tp = self.eval_expr(stmt.value, local_env, cls_node)
                        if tp is not None and stmt.target.attr not in attrs:
                            attrs[stmt.target.attr] = tp
                elif isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if (
                            isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == "self"
                        ):
                            if target.attr not in attrs:
                                tp = self.eval_expr(stmt.value, local_env, cls_node)
                                if tp is not None:
                                    attrs[target.attr] = tp
        return attrs

    def _resolve_call(
        self,
        callee: Any,
        call_node: ast.Call,
        env: dict[str, Any],
        enclosing_class: ast.ClassDef | None,
    ) -> Any:
        if callee is None:
            return None

        if isinstance(callee, RuntimeClassRef):
            return InstanceType(callee.cls)

        if isinstance(callee, UserClassRef):
            return UserClassInstance(callee.node)

        if isinstance(callee, UserFuncRef):
            return self._infer_user_func_return(callee.node, enclosing_class=callee.enclosing_class)

        if isinstance(callee, RuntimeCallableRef):
            fn = callee.func
            owner_type = callee.owner_type

            # Special-case common builtin/container methods that lack Python annotations
            if owner_type is not None and owner_type.cls is dict and getattr(fn, "__name__", "") == "get":
                if len(owner_type.type_args) == 2:
                    return owner_type.type_args[1]
            if owner_type is not None and owner_type.cls is list and getattr(fn, "__name__", "") == "pop":
                if owner_type.type_args:
                    return owner_type.type_args[0]
            if fn is range:
                return InstanceType(range)
            if fn is list:
                return InstanceType(list)
            if fn is dict:
                return InstanceType(dict)
            if fn is set:
                return InstanceType(set)
            if fn is tuple:
                return InstanceType(tuple)
            if fn is str:
                return InstanceType(str)
            if fn is int:
                return InstanceType(int)
            if fn is float:
                return InstanceType(float)
            if fn is bool:
                return InstanceType(bool)

            # Check bound classmethod (e.g. `Typst.create(...)`)
            if inspect.ismethod(fn) and inspect.isclass(fn.__self__):
                owner_type = InstanceType(fn.__self__)
                ret = self._resolve_runtime_return_type(fn.__func__, owner_type=owner_type)
                return ret if ret is not None else owner_type

            ret = self._resolve_runtime_return_type(fn, owner_type=owner_type)
            if ret is not None:
                return ret

            # If a classmethod like `Typst.create` had no return annotation, assume it returns owner_type
            if owner_type is not None and getattr(fn, "__name__", "") in ("create", "from_file", "copy", "deepcopy"):
                return owner_type

            return None

        return None

    def _infer_user_func_return(
        self,
        func_node: ast.FunctionDef | ast.AsyncFunctionDef,
        enclosing_class: ast.ClassDef | None,
    ) -> Any:
        # 1. Explicit return annotation takes priority
        if func_node.returns is not None:
            tp = self._eval_annotation(func_node.returns, self.module_env)
            if tp is not None:
                return tp

        # Guard against recursive functions
        func_id = id(func_node)
        if func_id in self._inferring_funcs:
            return None
        self._inferring_funcs.add(func_id)
        try:
            local_env = dict(self.module_env)
            self._apply_func_params(func_node, local_env, enclosing_class)

            return_types: list[Any] = []

            def _scan(stmts: list[ast.stmt]) -> None:
                for stmt in stmts:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if isinstance(stmt, ast.Return) and stmt.value is not None:
                        tp = self.eval_expr(stmt.value, local_env, enclosing_class)
                        if tp is not None and tp != InstanceType(type(None)) and tp not in return_types:
                            return_types.append(tp)
                        continue
                    # Apply local assignments so `t = Typst("x"); return t` works
                    self._apply_stmt_unbounded(stmt, local_env, enclosing_class)
                    for child_body in _iter_child_bodies(stmt):
                        _scan(child_body)

            _scan(func_node.body)
            if not return_types:
                return None
            return return_types[0] if len(return_types) == 1 else UnionType(tuple(return_types))
        finally:
            self._inferring_funcs.discard(func_id)

    def _apply_stmt_unbounded(
        self,
        stmt: ast.stmt,
        env: dict[str, Any],
        enclosing_class: ast.ClassDef | None,
    ) -> None:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            self._apply_import(stmt, env, record_star=False)
        elif isinstance(stmt, ast.AnnAssign):
            tp = self._eval_annotation(stmt.annotation, env)
            if tp is None and stmt.value is not None:
                tp = self.eval_expr(stmt.value, env, enclosing_class)
            if tp is not None and isinstance(stmt.target, ast.Name):
                env[stmt.target.id] = tp
        elif isinstance(stmt, ast.Assign):
            val_tp = self.eval_expr(stmt.value, env, enclosing_class)
            for target in stmt.targets:
                if val_tp is not None:
                    self._bind_target(target, val_tp, env)
                elif isinstance(target, ast.Name):
                    env.setdefault(target.id, None)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            iter_tp = self.eval_expr(stmt.iter, env, enclosing_class)
            elem_tp = self._element_type(iter_tp)
            if elem_tp is not None:
                self._bind_target(stmt.target, elem_tp, env)

    def _resolve_runtime_return_type(self, func: Any, owner_type: InstanceType | None = None) -> Any:
        if func is None:
            return None
        ann = getattr(func, "__annotations__", None)
        if not isinstance(ann, dict) or "return" not in ann:
            return None
        return self._resolve_runtime_annotation_value(ann["return"], func, owner_type=owner_type)

    def _resolve_runtime_annotation_value(
        self,
        ret: Any,
        context_obj: Any,
        owner_type: InstanceType | None = None,
    ) -> Any:
        if ret is None:
            return None

        # String annotation (e.g. from `from __future__ import annotations`)
        if isinstance(ret, str):
            cleaned = ret.strip()
            if cleaned in ("None", "NoReturn"):
                return None
            if cleaned in ("Self", "typing.Self", "typing_extensions.Self"):
                return owner_type
            # Build a namespace from the defining module + builtins + datacut
            ns: dict[str, Any] = {}
            fn_globals = getattr(context_obj, "__globals__", None)
            if isinstance(fn_globals, dict):
                ns.update(fn_globals)
            else:
                mod = sys.modules.get(getattr(context_obj, "__module__", ""))
                if mod is not None:
                    ns.update(vars(mod))
            if "datacut" in sys.modules:
                for k, v in vars(sys.modules["datacut"]).items():
                    ns.setdefault(k, v)
            try:
                parsed = ast.parse(cleaned, mode="eval").body
            except SyntaxError:
                return None
            temp_env = dict(self.module_env)
            for k, v in ns.items():
                if not k.startswith("_"):
                    if inspect.isclass(v):
                        temp_env[k] = RuntimeClassRef(v)
                    elif inspect.ismodule(v):
                        temp_env[k] = ModuleRef(v, getattr(v, "__name__", k))
            if owner_type is not None:
                # Handle TypeVar like `T` bound to a superclass of owner_type
                if isinstance(parsed, ast.Name) and parsed.id in ns:
                    val = ns[parsed.id]
                    if isinstance(val, typing.TypeVar):
                        return owner_type
            return self._eval_annotation(parsed, temp_env)

        # Runtime type object
        if ret is typing.Self:
            return owner_type
        if isinstance(ret, typing.TypeVar):
            if owner_type is not None:
                return owner_type
            if ret.__bound__ is not None and inspect.isclass(ret.__bound__):
                return InstanceType(ret.__bound__)
            return None
        if inspect.isclass(ret):
            if ret is type(None):
                return None
            return InstanceType(ret)

        origin = typing.get_origin(ret)
        args = typing.get_args(ret)
        if origin is typing.Union or str(origin) == "<class 'types.UnionType'>":
            opts = []
            for a in args:
                resolved = self._resolve_runtime_annotation_value(a, context_obj, owner_type=owner_type)
                if resolved is not None and resolved not in opts:
                    opts.append(resolved)
            if not opts:
                return None
            return opts[0] if len(opts) == 1 else UnionType(tuple(opts))
        if origin is not None and inspect.isclass(origin):
            resolved_args = tuple(
                self._resolve_runtime_annotation_value(a, context_obj, owner_type=owner_type)
                for a in args
            )
            return InstanceType(origin, resolved_args)

        return None

    def get_members_for_type(self, target: Any, include_private: bool = False) -> list[dict[str, str]]:
        if target is None:
            return []

        if isinstance(target, ModuleRef):
            return get_module_members(target.name)

        if isinstance(target, RuntimeClassRef):
            return get_runtime_class_members(target.cls, include_private=include_private)

        if isinstance(target, InstanceType):
            return get_runtime_class_members(target.cls, include_private=include_private)

        if isinstance(target, AnimateProxy):
            members = self.get_members_for_type(target.target, include_private=include_private)
            return [m for m in members if m.get("kind") == "Method"]

        if isinstance(target, (UserClassRef, UserClassInstance)):
            return self._get_user_class_members(
                target.node,
                is_instance=isinstance(target, UserClassInstance),
                include_private=include_private,
            )

        if isinstance(target, UnionType):
            seen: set[str] = set()
            merged: list[dict[str, str]] = []
            for opt in target.options:
                for item in self.get_members_for_type(opt, include_private=include_private):
                    if item["label"] not in seen:
                        seen.add(item["label"])
                        merged.append(item)
            merged.sort(key=lambda it: it["label"].lower())
            return merged

        return []

    def _get_user_class_members(
        self,
        cls_node: ast.ClassDef,
        is_instance: bool,
        include_private: bool = False,
        _visited: set[int] | None = None,
    ) -> list[dict[str, str]]:
        if _visited is None:
            _visited = set()
        if id(cls_node) in _visited:
            return []
        _visited.add(id(cls_node))

        seen: set[str] = set()
        items: list[dict[str, str]] = []

        # 1. Own methods & class attributes
        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = item.name
                if name in seen or (not include_private and name.startswith("_")):
                    continue
                seen.add(name)
                is_prop = any(isinstance(d, ast.Name) and d.id == "property" for d in item.decorator_list)
                kind = "Property" if is_prop else "Method"
                items.append({"label": name, "kind": kind, "detail": f"{cls_node.name}.{name}"})
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                name = item.target.id
                if name in seen or (not include_private and name.startswith("_")):
                    continue
                seen.add(name)
                items.append({"label": name, "kind": "Field", "detail": cls_node.name})
            elif isinstance(item, ast.Assign):
                for t in item.targets:
                    if isinstance(t, ast.Name):
                        name = t.id
                        if name in seen or (not include_private and name.startswith("_")):
                            continue
                        seen.add(name)
                        items.append({"label": name, "kind": "Field", "detail": cls_node.name})

        # 2. Instance attributes assigned via `self.<attr>`
        if is_instance:
            for attr_name in self._collect_user_class_self_attrs(cls_node):
                if attr_name in seen or (not include_private and attr_name.startswith("_")):
                    continue
                seen.add(attr_name)
                items.append({"label": attr_name, "kind": "Field", "detail": f"self.{attr_name}"})

        # 3. Inherited members from bases
        for base_expr in cls_node.bases:
            base_ref = self.eval_expr(base_expr, self.module_env, enclosing_class=None)
            if isinstance(base_ref, UserClassRef):
                base_items = self._get_user_class_members(
                    base_ref.node,
                    is_instance=is_instance,
                    include_private=include_private,
                    _visited=_visited,
                )
            elif isinstance(base_ref, RuntimeClassRef):
                base_items = get_runtime_class_members(base_ref.cls, include_private=include_private)
            else:
                base_items = []
            for base_item in base_items:
                if base_item["label"] not in seen:
                    seen.add(base_item["label"])
                    items.append(base_item)

        items.sort(key=lambda it: it["label"].lower())
        return items


def _iter_child_bodies(stmt: ast.stmt):
    if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
        yield stmt.body
        if stmt.orelse:
            yield stmt.orelse
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        yield stmt.body
    elif isinstance(stmt, ast.Try):
        yield stmt.body
        for h in stmt.handlers:
            yield h.body
        if stmt.orelse:
            yield stmt.orelse
        if stmt.finalbody:
            yield stmt.finalbody


_OVERRIDE_DUNDER_ALLOW = {
    "__init__", "__repr__", "__str__", "__eq__", "__len__",
    "__getitem__", "__setitem__", "__iter__", "__contains__", "__call__",
}


def _escape_snippet_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("$", "\\$").replace("}", "\\}")


def _format_default_expr(default: Any) -> str:
    if default is None or isinstance(default, (bool, int, float)):
        return repr(default)
    if isinstance(default, str):
        r = repr(default)
        return r if len(r) <= 24 else '""'
    if isinstance(default, (tuple, list)):
        if len(default) <= 3 and all(isinstance(x, (int, float, bool, str, type(None))) for x in default):
            return repr(default)
    return "..."


def _sig_and_super_args_from_runtime(func: Any, is_classmethod: bool = False, is_staticmethod: bool = False) -> tuple[str, str]:
    """Return (def_param_list, super_call_args) for a runtime method."""
    first_name = "cls" if is_classmethod else "self"
    try:
        sig = inspect.signature(func)
    except Exception:
        if is_staticmethod:
            return "*args, **kwargs", "*args, **kwargs"
        return f"{first_name}, *args, **kwargs", "*args, **kwargs"

    def_params: list[str] = []
    call_args: list[str] = []
    params = list(sig.parameters.values())
    if not is_staticmethod and params:
        # Ensure first param is self/cls
        def_params.append(params[0].name)
        rest = params[1:]
    else:
        if not is_staticmethod:
            def_params.append(first_name)
        rest = params

    need_kw_star = False
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in rest)
    for p in rest:
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            def_params.append(f"*{p.name}")
            call_args.append(f"*{p.name}")
        elif p.kind == inspect.Parameter.VAR_KEYWORD:
            def_params.append(f"**{p.name}")
            call_args.append(f"**{p.name}")
        elif p.kind == inspect.Parameter.KEYWORD_ONLY:
            if not has_var_pos and not need_kw_star:
                def_params.append("*")
                need_kw_star = True
            if p.default is inspect.Parameter.empty:
                def_params.append(p.name)
            else:
                def_params.append(f"{p.name}={_format_default_expr(p.default)}")
            call_args.append(f"{p.name}={p.name}")
        else:
            if p.default is inspect.Parameter.empty:
                def_params.append(p.name)
            else:
                def_params.append(f"{p.name}={_format_default_expr(p.default)}")
            call_args.append(p.name)

    return ", ".join(def_params), ", ".join(call_args)


def _sig_and_super_args_from_ast(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, str]:
    """Return (def_param_list, super_call_args) for a user-defined AST method."""
    args = fn.args
    pos_all = list(args.posonlyargs) + list(args.args)
    n_pos = len(pos_all)
    n_def = len(args.defaults)
    def_offset = n_pos - n_def

    def_params: list[str] = []
    call_args: list[str] = []
    for idx, a in enumerate(pos_all):
        if idx == 0:
            def_params.append(a.arg)
            continue
        if idx >= def_offset:
            d_expr = ast.unparse(args.defaults[idx - def_offset])
            def_params.append(f"{a.arg}={d_expr}")
        else:
            def_params.append(a.arg)
        call_args.append(a.arg)

    if args.vararg:
        def_params.append(f"*{args.vararg.arg}")
        call_args.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        def_params.append("*")

    for a, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        if kw_def is not None:
            def_params.append(f"{a.arg}={ast.unparse(kw_def)}")
        else:
            def_params.append(a.arg)
        call_args.append(f"{a.arg}={a.arg}")

    if args.kwarg:
        def_params.append(f"**{args.kwarg.arg}")
        call_args.append(f"**{args.kwarg.arg}")

    return ", ".join(def_params), ", ".join(call_args)


def _method_override_items(
    analyzer: _TypeAnalyzer,
    env: dict[str, Any],
    enclosing_class: ast.ClassDef,
    partial: str,
    is_async_prefix: bool = False,
    prev_decorator: str = "",
) -> list[dict[str, Any]]:
    """Collect overridable methods and @property getters from all parent classes of `enclosing_class`."""
    if not enclosing_class.bases:
        return []

    partial_lower = partial.lower()
    include_private = partial.startswith("_")
    seen: set[str] = set()
    items: list[dict[str, Any]] = []

    def _emit(
        name: str,
        owner_name: str,
        sig_str: str,
        call_args: str,
        is_async: bool,
        kind_tag: str = "method",
    ) -> None:
        if not name or name in seen:
            return
        if name.startswith("_") and not include_private and name != "__init__":
            return
        if name.startswith("__") and name.endswith("__") and name not in _OVERRIDE_DUNDER_ALLOW and not partial.startswith("__"):
            return
        if partial_lower and not name.lower().startswith(partial_lower):
            return
        seen.add(name)
        if kind_tag == "property":
            header = f"def {name}(self):"
            body_default = _escape_snippet_text(f"return super().{name}")
            prefix_dec = "" if prev_decorator == "property" else "@property\n"
            snippet = f"{prefix_dec}{_escape_snippet_text(header)}\n    ${{1:{body_default}}}"
            items.append({
                "label": f"def {name}(self):  # @property",
                "kind": "Property",
                "detail": f"override @property {owner_name}.{name}",
                "insertText": snippet,
                "filterText": f"def {name}",
                "isSnippet": True,
            })
            return

        async_kw = "async " if (is_async or is_async_prefix) else ""
        await_kw = "await " if (is_async or is_async_prefix) else ""
        header = f"{async_kw}def {name}({sig_str}):"
        body_default = _escape_snippet_text(f"{await_kw}super().{name}({call_args})")
        prefix_dec = ""
        if kind_tag == "classmethod" and prev_decorator != "classmethod":
            prefix_dec = "@classmethod\n"
        elif kind_tag == "staticmethod" and prev_decorator != "staticmethod":
            prefix_dec = "@staticmethod\n"
        snippet = f"{prefix_dec}{_escape_snippet_text(header)}\n    ${{1:{body_default}}}"
        short_sig = sig_str if len(sig_str) <= 44 else sig_str[:41] + "..."
        items.append({
            "label": f"{async_kw}def {name}({short_sig}):",
            "kind": "Method",
            "detail": f"override {owner_name}.{name}",
            "insertText": snippet,
            "filterText": f"{async_kw}def {name}",
            "isSnippet": True,
        })

    visited_user_classes: set[int] = set()

    def _ast_decorator_kind(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        for dec in fn.decorator_list:
            dname = dec.id if isinstance(dec, ast.Name) else (dec.attr if isinstance(dec, ast.Attribute) else "")
            if dname in ("property", "classmethod", "staticmethod"):
                return dname
        return "method"

    def _collect_from_ref(ref: Any) -> None:
        if isinstance(ref, RuntimeClassRef):
            for cls in ref.cls.__mro__:
                if cls is object and not include_private:
                    continue
                for attr_name, attr_val in cls.__dict__.items():
                    if _is_browser_internal_member(attr_name, cls):
                        continue
                    if isinstance(attr_val, property):
                        _emit(attr_name, cls.__name__, "self", "", False, kind_tag="property")
                    elif isinstance(attr_val, classmethod):
                        fn = attr_val.__func__
                        sig_str, call_args = _sig_and_super_args_from_runtime(fn, is_classmethod=True)
                        _emit(attr_name, cls.__name__, sig_str, call_args, inspect.iscoroutinefunction(fn), kind_tag="classmethod")
                    elif isinstance(attr_val, staticmethod):
                        fn = attr_val.__func__
                        sig_str, call_args = _sig_and_super_args_from_runtime(fn, is_staticmethod=True)
                        _emit(attr_name, cls.__name__, sig_str, call_args, inspect.iscoroutinefunction(fn), kind_tag="staticmethod")
                    elif inspect.isfunction(attr_val):
                        sig_str, call_args = _sig_and_super_args_from_runtime(attr_val)
                        _emit(attr_name, cls.__name__, sig_str, call_args, inspect.iscoroutinefunction(attr_val))
        elif isinstance(ref, UserClassRef):
            if id(ref.node) in visited_user_classes:
                return
            visited_user_classes.add(id(ref.node))
            for st in ref.node.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    d_kind = _ast_decorator_kind(st)
                    sig_str, call_args = _sig_and_super_args_from_ast(st)
                    _emit(st.name, ref.node.name, sig_str, call_args, isinstance(st, ast.AsyncFunctionDef), kind_tag=d_kind)
            for parent_base in ref.node.bases:
                parent_ref = analyzer.eval_expr(parent_base, env, None)
                if parent_ref is not None:
                    _collect_from_ref(parent_ref)

    for base_ast in enclosing_class.bases:
        base_ref = analyzer.eval_expr(base_ast, env, None)
        if base_ref is not None:
            _collect_from_ref(base_ref)

    return items[:250]


def complete_python_source(source: str, line: int, column: int) -> str:
    """Compute Monaco completion items for `source` at 1-based `(line, column)`.

    Returns a JSON object: `{"mode": "member"|"global"|"override", "items": [{"label", "kind", "detail"}]}`.
    Import statements (`import ...`, `from ... import ...`) are handled by the caller or
    via `get_module_members`.
    """
    lines = source.splitlines()
    line_text = lines[line - 1] if 1 <= line <= len(lines) else ""
    line_prefix = line_text[: max(0, column - 1)]

    tree = _parse_source_tolerant(source, line)
    if tree is None:
        return json.dumps({"mode": "global", "items": []})

    analyzer = _TypeAnalyzer(tree, line)
    env, enclosing_class = analyzer.build_cursor_env()

    # 0. Method / @property override completion inside a subclass: `    def <partial>`
    def_override_match = re.match(r"^(\s*)(async\s+)?def\s+([A-Za-z_0-9]*)$", line_prefix)
    if def_override_match is not None and enclosing_class is not None and enclosing_class.bases:
        _, enclosing_funcs = analyzer._find_enclosing_scopes()
        if not enclosing_funcs:
            is_async_prefix = bool(def_override_match.group(2))
            partial_method = def_override_match.group(3) or ""
            prev_decorator = ""
            for prev_idx in range(line - 2, -1, -1):
                prev_s = lines[prev_idx].strip()
                if not prev_s:
                    continue
                if prev_s.startswith("@"):
                    dec_m = re.match(r"^@([A-Za-z_][A-Za-z0-9_]*)", prev_s)
                    if dec_m:
                        prev_decorator = dec_m.group(1)
                break
            override_items = _method_override_items(
                analyzer,
                env,
                enclosing_class,
                partial_method,
                is_async_prefix=is_async_prefix,
                prev_decorator=prev_decorator,
            )
            if override_items:
                return json.dumps({"mode": "override", "items": override_items})

    # 1. Attribute / method completion (`<expr>.<partial>`)
    member_info = _extract_member_expression(line_prefix)
    if member_info is not None:
        expr_str, partial = member_info
        include_private = partial.startswith("_")
        try:
            expr_ast = ast.parse(expr_str, mode="eval").body
        except SyntaxError:
            return json.dumps({"mode": "member", "resolved": False, "items": []})

        target_type = analyzer.eval_expr(expr_ast, env, enclosing_class)
        if target_type is None:
            return json.dumps({"mode": "member", "resolved": False, "items": []})

        members = analyzer.get_members_for_type(target_type, include_private=include_private)
        prefix_lower = partial.lower()
        if prefix_lower:
            members = [m for m in members if m["label"].lower().startswith(prefix_lower)]
        return json.dumps({"mode": "member", "resolved": True, "items": members})

    # 2. Global / local completion (including ALL symbols from every `from <lib> import *`)
    i = len(line_prefix)
    while i > 0 and (line_prefix[i - 1].isalnum() or line_prefix[i - 1] == "_"):
        i -= 1
    prefix_lower = line_prefix[i:].lower()

    seen: set[str] = set()
    items: list[dict[str, str]] = []

    def _add(label: str, kind: str, detail: str) -> None:
        if not label or label in seen:
            return
        if prefix_lower and not label.lower().startswith(prefix_lower):
            return
        seen.add(label)
        items.append({"label": label, "kind": kind, "detail": detail})

    # Keyword arguments of the call the cursor is in, first: `Circle(rad|` offers `radius=`
    if line_prefix[:i].rstrip().endswith(("(", ",")):
        for item in _keyword_argument_items(analyzer, env, enclosing_class, source, line, column, prefix_lower):
            seen.add(item["label"])
            items.append(item)

    # Local & module-scoped variables, functions, classes, explicit imports
    for name, ref in env.items():
        if name.startswith("_"):
            continue
        # Builtins are added below with proper detail; prioritize user/imported symbols
        if hasattr(builtins, name) and name not in analyzer.user_classes and name not in analyzer.user_funcs:
            continue
        if isinstance(ref, ModuleRef):
            _add(name, "Module", f"module {ref.name}")
        elif isinstance(ref, UserClassRef):
            _add(name, "Class", f"class {ref.node.name}")
        elif isinstance(ref, UserFuncRef):
            _add(name, "Function", f"def {ref.node.name}")
        elif isinstance(ref, RuntimeClassRef):
            _add(name, "Class", f"class {ref.cls.__name__}")
        elif isinstance(ref, RuntimeCallableRef):
            _add(name, "Function", _format_callable_detail(ref.func))
        elif isinstance(ref, InstanceType):
            kind = "Constant" if name.isupper() else "Variable"
            _add(name, kind, ref.cls.__name__)
        elif isinstance(ref, UserClassInstance):
            _add(name, "Variable", ref.node.name)
        else:
            _add(name, "Variable", "Current file")

    # Star-imported symbols from ALL `from <mod> import *` statements
    for mod_name in analyzer.star_modules:
        for exp in get_module_star_exports(mod_name):
            _add(exp["label"], exp["kind"], exp["detail"])

    # Python keywords & builtins
    for kw in keyword.kwlist:
        _add(kw, "Keyword", "keyword")
    for bname in dir(builtins):
        if not bname.startswith("_"):
            val = getattr(builtins, bname, None)
            kind = "Class" if inspect.isclass(val) else "Function" if callable(val) else "Variable"
            _add(bname, kind, "builtin")

    return json.dumps({"mode": "global", "items": items})


def _extract_hover_expression(line_text: str, column: int) -> tuple[str, str, int, int] | None:
    """Return `(full_expr, hovered_word, start_col_1based, end_col_1based)` at 1-based `column`."""
    if not line_text or column < 1:
        return None
    col_idx = min(column - 1, len(line_text))

    # Find identifier spanning cursor
    if col_idx < len(line_text) and (line_text[col_idx].isalnum() or line_text[col_idx] == "_"):
        pivot = col_idx
    elif col_idx > 0 and (line_text[col_idx - 1].isalnum() or line_text[col_idx - 1] == "_"):
        pivot = col_idx - 1
    else:
        return None

    start = pivot
    while start > 0 and (line_text[start - 1].isalnum() or line_text[start - 1] == "_"):
        start -= 1
    end = pivot + 1
    while end < len(line_text) and (line_text[end].isalnum() or line_text[end] == "_"):
        end += 1

    word = line_text[start:end]
    if not word or word[0].isdigit() or keyword.iskeyword(word):
        return None

    member_info = _extract_member_expression(line_text[:end])
    if member_info is not None:
        owner_expr, attr_word = member_info
        return f"{owner_expr}.{attr_word}", word, start + 1, end + 1

    return word, word, start + 1, end + 1


def _clean_annotation_str(ann: Any) -> str:
    if ann is inspect.Parameter.empty or ann is inspect.Signature.empty:
        return ""
    if isinstance(ann, str):
        return ann.strip()
    if ann is type(None):
        return "None"
    if isinstance(ann, type):
        return ann.__name__
    text = str(ann)
    # Strip module noise like `typing.` or `datacut.xxx.` where clean
    if text.startswith("typing."):
        text = text[len("typing."):]
    return text


def _format_default_val(val: Any) -> str:
    if val is inspect.Parameter.empty:
        return ""
    try:
        r = repr(val)
        if len(r) > 40:
            r = r[:37] + "..."
        return r
    except Exception:
        return "..."


def _format_runtime_signature(
    name: str,
    func: Any,
    kind_label: str,
    strip_self: bool = False,
    is_class: bool = False,
) -> str:
    try:
        sig = inspect.signature(func)
    except Exception:
        prefix = f"({kind_label}) "
        return f"{prefix}{name}(...)" if is_class else f"{prefix}def {name}(...)"

    params = list(sig.parameters.values())
    if strip_self and params and params[0].name in ("self", "cls"):
        params = params[1:]

    formatted_params: list[str] = []
    for p in params:
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            part = f"*{p.name}"
        elif p.kind == inspect.Parameter.VAR_KEYWORD:
            part = f"**{p.name}"
        else:
            part = p.name

        ann_str = _clean_annotation_str(p.annotation)
        if ann_str:
            part += f": {ann_str}"
        if p.default is not inspect.Parameter.empty:
            default_str = _format_default_val(p.default)
            part += f" = {default_str}" if ann_str else f"={default_str}"
        formatted_params.append(part)

    ret_str = ""
    if not is_class:
        ret_clean = _clean_annotation_str(sig.return_annotation)
        if ret_clean:
            ret_str = f" -> {ret_clean}"

    header = f"({kind_label}) {name}" if is_class else f"({kind_label}) def {name}"
    single_line = f"{header}({', '.join(formatted_params)}){ret_str}"
    if len(single_line) <= 72 and len(formatted_params) <= 2:
        return single_line

    body = ",\n    ".join(formatted_params)
    return f"{header}(\n    {body}\n){ret_str}"


def _format_type_name(tp: Any) -> str:
    if tp is None:
        return "Any"
    if isinstance(tp, InstanceType):
        base = tp.cls.__name__
        if tp.type_args:
            args_str = ", ".join(_format_type_name(a) for a in tp.type_args)
            return f"{base}[{args_str}]"
        return base
    if isinstance(tp, RuntimeClassRef):
        return f"type[{tp.cls.__name__}]"
    if isinstance(tp, UserClassInstance):
        return tp.node.name
    if isinstance(tp, UserClassRef):
        return f"type[{tp.node.name}]"
    if isinstance(tp, ModuleRef):
        return f"module {tp.name}"
    if isinstance(tp, UnionType):
        return " | ".join(_format_type_name(o) for o in tp.options)
    if isinstance(tp, AnimateProxy):
        return "_AnimationBuilder"
    return "Any"


def _format_user_func_signature(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    analyzer: _TypeAnalyzer,
    enclosing_class: ast.ClassDef | None,
) -> str:
    kind_label = "method" if enclosing_class is not None else "function"
    async_kw = "async " if isinstance(func_node, ast.AsyncFunctionDef) else ""
    args = func_node.args
    all_pos = list(args.posonlyargs) + list(args.args)
    num_defaults = len(args.defaults)
    default_offset = len(all_pos) - num_defaults

    formatted: list[str] = []
    for idx, arg in enumerate(all_pos):
        if idx == 0 and enclosing_class is not None and arg.arg in ("self", "cls"):
            continue
        part = arg.arg
        if arg.annotation is not None:
            part += f": {ast.unparse(arg.annotation)}"
        if idx >= default_offset:
            default_src = ast.unparse(args.defaults[idx - default_offset])
            part += f" = {default_src}" if arg.annotation is not None else f"={default_src}"
        formatted.append(part)

    if args.vararg is not None:
        part = f"*{args.vararg.arg}"
        if args.vararg.annotation is not None:
            part += f": {ast.unparse(args.vararg.annotation)}"
        formatted.append(part)

    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        part = arg.arg
        if arg.annotation is not None:
            part += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            default_src = ast.unparse(default)
            part += f" = {default_src}" if arg.annotation is not None else f"={default_src}"
        formatted.append(part)

    if args.kwarg is not None:
        part = f"**{args.kwarg.arg}"
        if args.kwarg.annotation is not None:
            part += f": {ast.unparse(args.kwarg.annotation)}"
        formatted.append(part)

    ret_str = ""
    if func_node.returns is not None:
        ret_str = f" -> {ast.unparse(func_node.returns)}"
    else:
        inferred = analyzer._infer_user_func_return(func_node, enclosing_class=enclosing_class)
        if inferred is not None:
            ret_str = f" -> {_format_type_name(inferred)}"

    header = f"({kind_label}) {async_kw}def {func_node.name}"
    single_line = f"{header}({', '.join(formatted)}){ret_str}"
    if len(single_line) <= 72 and len(formatted) <= 2:
        return single_line
    body = ",\n    ".join(formatted)
    return f"{header}(\n    {body}\n){ret_str}"


def _clean_docstring(doc: str | None) -> str:
    if not doc:
        return ""
    cleaned = inspect.cleandoc(doc).strip()
    if len(cleaned) > 1800:
        cleaned = cleaned[:1797].rstrip() + "..."
    return cleaned


def _lookup_property_hover(analyzer: _TypeAnalyzer, owner: Any, attr: str) -> tuple[str, str] | None:
    if isinstance(owner, InstanceType):
        raw = analyzer._lookup_mro_raw(owner.cls, attr)
        if isinstance(raw, property):
            ret_tp = analyzer._resolve_runtime_return_type(raw.fget, owner_type=owner)
            ret_name = _format_type_name(ret_tp)
            sig = f"(property) {attr}: {ret_name}"
            doc = _clean_docstring(inspect.getdoc(raw) or inspect.getdoc(raw.fget))
            return sig, doc
        return None

    if isinstance(owner, UserClassInstance):
        for item in owner.node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == attr:
                is_prop = any(isinstance(d, ast.Name) and d.id == "property" for d in item.decorator_list)
                if is_prop:
                    ret_tp = analyzer._infer_user_func_return(item, enclosing_class=owner.node)
                    sig = f"(property) {attr}: {_format_type_name(ret_tp)}"
                    doc = _clean_docstring(ast.get_docstring(item))
                    return sig, doc
        for base_expr in owner.node.bases:
            base_ref = analyzer.eval_expr(base_expr, analyzer.module_env, enclosing_class=None)
            base_inst = analyzer._as_instance_type(base_ref)
            if base_inst is not None:
                found = _lookup_property_hover(analyzer, base_inst, attr)
                if found is not None:
                    return found
    return None


def hover_python_source(source: str, line: int, column: int) -> str:
    """Compute Pylance-style hover information (signature + docstring) at 1-based `(line, column)`.

    Returns JSON: `{"signature": str, "doc": str, "startColumn": int, "endColumn": int}` or `null`.
    """
    lines = source.splitlines()
    if line < 1 or line > len(lines):
        return "null"

    extracted = _extract_hover_expression(lines[line - 1], column)
    if extracted is None:
        return "null"
    full_expr, word, start_col, end_col = extracted

    tree = _parse_source_tolerant(source, line)
    if tree is None:
        return "null"

    analyzer = _TypeAnalyzer(tree, line)
    env, enclosing_class = analyzer.build_cursor_env()

    try:
        expr_ast = ast.parse(full_expr, mode="eval").body
    except SyntaxError:
        return "null"

    # Special case: hovering on a property attribute (e.g. `self.frame`) to preserve property docstring
    if isinstance(expr_ast, ast.Attribute):
        owner = analyzer.eval_expr(expr_ast.value, env, enclosing_class)
        owner = _unwrap_optional_union(owner)
        prop_info = _lookup_property_hover(analyzer, owner, expr_ast.attr)
        if prop_info is not None:
            sig, doc = prop_info
            return json.dumps({
                "signature": sig,
                "doc": doc,
                "startColumn": start_col,
                "endColumn": end_col,
            })

    resolved = analyzer.eval_expr(expr_ast, env, enclosing_class)
    if resolved is None:
        return "null"

    sig = ""
    doc = ""

    if isinstance(resolved, RuntimeCallableRef):
        fn = resolved.func
        is_method = (
            resolved.owner_type is not None
            or inspect.ismethod(fn)
            or inspect.ismethoddescriptor(fn)
        )
        kind_label = "method" if is_method else "function"
        fn_name = getattr(fn, "__name__", word)
        sig = _format_runtime_signature(fn_name, fn, kind_label, strip_self=is_method, is_class=False)
        doc = _doc_with_params(_clean_docstring(inspect.getdoc(fn)), _editor_params_markdown(fn, is_method))
    elif isinstance(resolved, RuntimeClassRef):
        cls = resolved.cls
        init_fn = getattr(cls, "__init__", None)
        if init_fn is not None and init_fn is not object.__init__:
            sig = _format_runtime_signature(cls.__name__, init_fn, "class", strip_self=True, is_class=True)
        else:
            sig = f"(class) {cls.__name__}"
        doc = _doc_with_params(
            _clean_docstring(inspect.getdoc(cls) or (inspect.getdoc(init_fn) if init_fn is not object.__init__ else None)),
            _editor_params_markdown(cls),
        )
    elif isinstance(resolved, UserFuncRef):
        sig = _format_user_func_signature(resolved.node, analyzer, resolved.enclosing_class)
        doc = _clean_docstring(ast.get_docstring(resolved.node))
    elif isinstance(resolved, UserClassRef):
        cls_node = resolved.node
        init_node = next(
            (m for m in cls_node.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"),
            None,
        )
        if init_node is not None:
            raw_sig = _format_user_func_signature(init_node, analyzer, cls_node)
            sig = raw_sig.replace("(method) def __init__", f"(class) {cls_node.name}", 1)
        else:
            bases = ", ".join(ast.unparse(b) for b in cls_node.bases)
            sig = f"(class) {cls_node.name}({bases})" if bases else f"(class) {cls_node.name}"
        doc = _clean_docstring(ast.get_docstring(cls_node))
    elif isinstance(resolved, ModuleRef):
        sig = f"(module) {resolved.name}"
        doc = _clean_docstring(inspect.getdoc(resolved.module))
    elif isinstance(resolved, AnimateProxy):
        sig = "(property) animate: _AnimationBuilder"
    elif isinstance(resolved, (InstanceType, UserClassInstance, UnionType)):
        kind_label = "constant" if word.isupper() else "variable"
        sig = f"({kind_label}) {word}: {_format_type_name(resolved)}"
    else:
        return "null"

    if not sig:
        return "null"

    return json.dumps({
        "signature": sig,
        "doc": doc,
        "startColumn": start_col,
        "endColumn": end_col,
    })


def _line_col_to_offset(source: str, line: int, column: int) -> int:
    lines = source.splitlines(keepends=True)
    if line < 1:
        return 0
    if line > len(lines):
        return len(source)
    offset = sum(len(lines[i]) for i in range(line - 1))
    return min(offset + max(0, column - 1), len(source))


def _find_enclosing_call(source: str, offset: int) -> tuple[str, int, str | None] | None:
    """Find the innermost call enclosing `offset`.

    Returns `(callee_expr, positional_arg_index, active_kwarg_name)` or `None`.
    """
    prefix = source[:offset]
    # Walk backwards from offset to find the matching unmatched `(`
    depth_paren = 0
    depth_bracket = 0
    depth_brace = 0
    in_quote: str | None = None
    open_paren_pos = -1

    # Track positions of commas at depth 0 inside the enclosing call
    top_commas: list[int] = []

    i = len(prefix) - 1
    while i >= 0:
        ch = prefix[i]
        if in_quote is not None:
            if ch == in_quote and (i == 0 or prefix[i - 1] != "\\"):
                in_quote = None
            i -= 1
            continue

        if ch in ("'", '"'):
            in_quote = ch
            i -= 1
            continue

        if ch == ")":
            depth_paren += 1
        elif ch == "(":
            if depth_paren == 0 and depth_bracket == 0 and depth_brace == 0:
                open_paren_pos = i
                break
            if depth_paren > 0:
                depth_paren -= 1
        elif ch == "]":
            depth_bracket += 1
        elif ch == "[":
            if depth_bracket > 0:
                depth_bracket -= 1
        elif ch == "}":
            depth_brace += 1
        elif ch == "{":
            if depth_brace > 0:
                depth_brace -= 1
        elif ch == "," and depth_paren == 0 and depth_bracket == 0 and depth_brace == 0:
            top_commas.append(i)
        i -= 1

    if open_paren_pos < 0:
        return None

    # Extract callee expression immediately before `(`
    k = open_paren_pos
    while k > 0 and prefix[k - 1] in " \t":
        k -= 1
    if k <= 0:
        return None

    # Walk backwards over postfix expression (ident, attr, call, subscript)
    d_paren = 0
    d_bracket = 0
    q: str | None = None
    pos = k - 1
    while pos >= 0:
        ch = prefix[pos]
        if q is not None:
            if ch == q and (pos == 0 or prefix[pos - 1] != "\\"):
                q = None
            pos -= 1
            continue
        if ch in ("'", '"'):
            q = ch
            pos -= 1
            continue
        if ch == ")":
            d_paren += 1
            pos -= 1
            continue
        if ch == "(":
            if d_paren > 0:
                d_paren -= 1
                pos -= 1
                continue
            break
        if ch == "]":
            d_bracket += 1
            pos -= 1
            continue
        if ch == "[":
            if d_bracket > 0:
                d_bracket -= 1
                pos -= 1
                continue
            break
        if d_paren > 0 or d_bracket > 0:
            pos -= 1
            continue
        if ch.isalnum() or ch in ("_", "."):
            pos -= 1
            continue
        break

    callee_expr = prefix[pos + 1 : k].strip()
    if not callee_expr or keyword.iskeyword(callee_expr):
        return None

    # Current argument slice is from last top-level comma (or open_paren_pos) to offset
    arg_start = (top_commas[0] + 1) if top_commas else (open_paren_pos + 1)
    current_arg_text = prefix[arg_start:]
    kw_match = re.match(r"^\s*([A-Za-z_]\w*)\s*=(?!=)", current_arg_text)
    active_kw = kw_match.group(1) if kw_match else None

    return callee_expr, len(top_commas), active_kw


def _extract_runtime_params(
    func: Any,
    strip_self: bool = False,
    include_return: bool = True,
) -> tuple[list[tuple[str, str, str]], str]:
    """Return `(params_info, return_str)` where each item is `(name, kind, formatted_label)`.

    `kind` is one of `"pos"`, `"var_pos"`, `"kw_only"`, `"var_kw"`.
    """
    try:
        sig = inspect.signature(func)
    except Exception:
        return [], ""

    params = list(sig.parameters.values())
    if strip_self and params and params[0].name in ("self", "cls"):
        params = params[1:]

    result: list[tuple[str, str, str]] = []
    for p in params:
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            part = f"*{p.name}"
            pkind = "var_pos"
        elif p.kind == inspect.Parameter.VAR_KEYWORD:
            part = f"**{p.name}"
            pkind = "var_kw"
        elif p.kind == inspect.Parameter.KEYWORD_ONLY:
            part = p.name
            pkind = "kw_only"
        else:
            part = p.name
            pkind = "pos"

        ann_str = _clean_annotation_str(p.annotation)
        if ann_str:
            part += f": {ann_str}"
        if p.default is not inspect.Parameter.empty:
            default_str = _format_default_val(p.default)
            part += f" = {default_str}" if ann_str else f"={default_str}"
        result.append((p.name, pkind, part))

    ret_str = ""
    if include_return:
        ret_clean = _clean_annotation_str(sig.return_annotation)
        if ret_clean:
            ret_str = f" -> {ret_clean}"

    return result, ret_str


def _extract_user_func_params(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    analyzer: _TypeAnalyzer,
    enclosing_class: ast.ClassDef | None,
    include_return: bool = True,
) -> tuple[list[tuple[str, str, str]], str]:
    args = func_node.args
    all_pos = list(args.posonlyargs) + list(args.args)
    num_defaults = len(args.defaults)
    default_offset = len(all_pos) - num_defaults

    result: list[tuple[str, str, str]] = []
    for idx, arg in enumerate(all_pos):
        if idx == 0 and enclosing_class is not None and arg.arg in ("self", "cls"):
            continue
        part = arg.arg
        if arg.annotation is not None:
            part += f": {ast.unparse(arg.annotation)}"
        if idx >= default_offset:
            default_src = ast.unparse(args.defaults[idx - default_offset])
            part += f" = {default_src}" if arg.annotation is not None else f"={default_src}"
        result.append((arg.arg, "pos", part))

    if args.vararg is not None:
        part = f"*{args.vararg.arg}"
        if args.vararg.annotation is not None:
            part += f": {ast.unparse(args.vararg.annotation)}"
        result.append((args.vararg.arg, "var_pos", part))

    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        part = arg.arg
        if arg.annotation is not None:
            part += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            default_src = ast.unparse(default)
            part += f" = {default_src}" if arg.annotation is not None else f"={default_src}"
        result.append((arg.arg, "kw_only", part))

    if args.kwarg is not None:
        part = f"**{args.kwarg.arg}"
        if args.kwarg.annotation is not None:
            part += f": {ast.unparse(args.kwarg.annotation)}"
        result.append((args.kwarg.arg, "var_kw", part))

    ret_str = ""
    if include_return:
        if func_node.returns is not None:
            ret_str = f" -> {ast.unparse(func_node.returns)}"
        else:
            inferred = analyzer._infer_user_func_return(func_node, enclosing_class=enclosing_class)
            if inferred is not None:
                ret_str = f" -> {_format_type_name(inferred)}"

    return result, ret_str


# ---------------------------------------------------------------------------
# Editor metadata (datacut.typing's Annotated hints) in hover, signature help and completions
# ---------------------------------------------------------------------------

_MAX_META_PARAMS = 16

_WIDGET_WORDS = {
    "color": "color", "font": "font", "angle": "angle", "rate_func": "rate function",
    "compilable_text": "text, previewed live", "point2": "point", "point3": "point",
    "file": "file", "scene_class": "scene class",
}


def _is_datacut_object(obj: Any) -> bool:
    module = getattr(obj, "__module__", "") or ""
    return module == "datacut" or module.startswith("datacut.")


def _format_number(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _editor_param_specs(target: Any, strip_self: bool = False) -> list[dict[str, Any]]:
    """The Visual Editor's specs of a datacut class's or callable's parameters, [] for others"""
    if not _is_datacut_object(target):
        return []
    try:
        from datacut.utils import editor_signatures
        if isinstance(target, type):
            return editor_signatures.param_specs(target)
        return editor_signatures.callable_param_specs(target, skip_self=strip_self)
    except Exception:
        return []


def _param_meta_summary(spec: dict[str, Any]) -> str:
    """What a parameter's annotation tells the editor (`*Label* · range 0–1 · e.g. ...`), or ''"""
    parts: list[str] = []
    label = spec.get("label")
    if label and label != spec.get("name"):
        parts.append(f"*{label}*")
    lo, hi, step = spec.get("min"), spec.get("max"), spec.get("step")
    if lo is not None and hi is not None:
        text = f"range {_format_number(lo)}–{_format_number(hi)}"
        if step:
            text += f" (step {_format_number(step)})"
        parts.append(text)
    lower, upper = spec.get("lower"), spec.get("upper")
    if (lower is not None or upper is not None) and (lower, upper) != (lo, hi):
        if lower is not None and upper is not None:
            parts.append(f"limits {_format_number(lower)} to {_format_number(upper)}")
        elif lower is not None:
            parts.append(f"{'>' if spec.get('exclusive') else '≥'} {_format_number(lower)}")
        else:
            parts.append(f"{'<' if spec.get('exclusive') else '≤'} {_format_number(upper)}")
    enum = spec.get("enum")
    if enum:
        parts.append("one of " + ", ".join(f"`{e}`" for e in enum[:8]))
    widget = spec.get("widget")
    if widget in _WIDGET_WORDS:
        word = _WIDGET_WORDS[widget]
        accept = (spec.get("options") or {}).get("accept")
        if widget == "file" and accept:
            word += f" ({accept})"
        parts.append(word)
    example = spec.get("example")
    if example:
        parts.append(f"e.g. `{example}`")
    if spec.get("one_of"):
        parts.append(f"either/or group “{spec['one_of']}”")
    return " · ".join(parts)


def _param_meta_line(spec: dict[str, Any]) -> str:
    line = f"- `{spec['name']}`"
    default = spec.get("default")
    if default is not None and len(default) <= 32:
        line += f" = `{default}`"
    summary = _param_meta_summary(spec)
    if summary:
        line += f": {summary}"
    doc = (spec.get("doc") or "").strip().splitlines()
    if doc and len(doc[0]) <= 90:
        line += f" — {doc[0]}"
    return line


def _editor_params_markdown(target: Any, strip_self: bool = False) -> str:
    """A Markdown list of a datacut object's parameters with their editor metadata, or ''"""
    specs = [s for s in _editor_param_specs(target, strip_self) if not s.get("hidden")]
    if not specs:
        return ""
    lines = [_param_meta_line(s) for s in specs[:_MAX_META_PARAMS]]
    if len(specs) > _MAX_META_PARAMS:
        lines.append(f"- … and {len(specs) - _MAX_META_PARAMS} more")
    return "**Parameters**\n\n" + "\n".join(lines)


def _join_docs(*parts: str) -> str:
    return "\n\n".join(p for p in parts if p)


def _doc_with_params(doc: str, params: str) -> str:
    """The docstring's first paragraph, the parameters, then the rest of it: a long
    docstring would otherwise push the parameters out of the hover's view"""
    if not params:
        return doc
    head, sep, rest = doc.partition("\n\n")
    return _join_docs(head, params, rest.strip())


def _runtime_target(ref: Any) -> tuple[Any, bool] | None:
    """(class or callable, whether it is a method) of a resolved name, None for others"""
    if isinstance(ref, RuntimeClassRef):
        return ref.cls, False
    if isinstance(ref, RuntimeCallableRef):
        fn = ref.func
        return fn, ref.owner_type is not None or inspect.ismethod(fn) or inspect.ismethoddescriptor(fn)
    return None


def _keyword_argument_items(
    analyzer: "_TypeAnalyzer",
    env: dict[str, Any],
    enclosing_class: Any,
    source: str,
    line: int,
    column: int,
    prefix_lower: str,
) -> list[dict[str, str]]:
    """`name=` completions for the call the cursor is in, documented with editor metadata"""
    call_info = _find_enclosing_call(source, _line_col_to_offset(source, line, column))
    if call_info is None:
        return []
    callee_expr, _arg_index, active_kw = call_info
    if active_kw is not None:
        return []
    try:
        callee = analyzer.eval_expr(ast.parse(callee_expr, mode="eval").body, env, enclosing_class)
    except Exception:
        return []
    target = _runtime_target(callee)
    if target is None:
        return []
    obj, is_method = target
    specs = _editor_param_specs(obj, is_method)
    if not specs:
        fn = getattr(obj, "__init__", None) if isinstance(obj, type) else obj
        params, _ = _extract_runtime_params(fn, strip_self=isinstance(obj, type) or is_method, include_return=False)
        specs = [{"name": name} for name, kind, _label in params if kind in ("pos", "kw_only")]
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for spec in specs:
        name = spec.get("name") or ""
        if not name or name in seen or spec.get("hidden") or spec.get("kind") in ("var_positional", "var_keyword"):
            continue
        if prefix_lower and not name.lower().startswith(prefix_lower):
            continue
        seen.add(name)
        detail = spec.get("annotation") or ""
        if spec.get("default") is not None:
            detail = f"{detail} = {spec['default']}" if detail else f"= {spec['default']}"
        item = {"label": f"{name}=", "kind": "Property", "detail": detail, "insertText": f"{name}="}
        documentation = _join_docs(_param_meta_summary(spec), (spec.get("doc") or "").strip())
        if documentation:
            item["documentation"] = documentation
        items.append(item)
    return items


def _choose_active_parameter(
    params_info: list[tuple[str, str, str]],
    arg_index: int,
    active_kw: str | None,
) -> int:
    if not params_info:
        return 0

    if active_kw is not None:
        for idx, (pname, _pkind, _label) in enumerate(params_info):
            if pname == active_kw:
                return idx
        for idx, (_pname, pkind, _label) in enumerate(params_info):
            if pkind == "var_kw":
                return idx
        return len(params_info) - 1

    # Positional argument
    pos_count = 0
    for idx, (_pname, pkind, _label) in enumerate(params_info):
        if pkind == "var_pos":
            return idx
        if pkind == "pos":
            if pos_count == arg_index:
                return idx
            pos_count += 1
        elif pkind in ("kw_only", "var_kw"):
            break

    return min(arg_index, len(params_info) - 1)


def signature_help_python_source(source: str, line: int, column: int) -> str:
    """Compute Monaco SignatureHelp for the call enclosing 1-based `(line, column)`.

    Returns JSON: `{"label": str, "doc": str, "parameters": [{"label": [start, end]}], "activeParameter": int}`
    or `"null"`.
    """
    offset = _line_col_to_offset(source, line, column)
    call_info = _find_enclosing_call(source, offset)
    if call_info is None:
        return "null"
    callee_expr, arg_index, active_kw = call_info

    tree = _parse_source_tolerant(source, line)
    if tree is None:
        return "null"

    analyzer = _TypeAnalyzer(tree, line)
    env, enclosing_class = analyzer.build_cursor_env()

    try:
        expr_ast = ast.parse(callee_expr, mode="eval").body
    except SyntaxError:
        return "null"

    callee = analyzer.eval_expr(expr_ast, env, enclosing_class)
    if callee is None:
        return "null"

    params_info: list[tuple[str, str, str]] = []
    ret_str = ""
    doc = ""

    if isinstance(callee, RuntimeCallableRef):
        fn = callee.func
        is_method = (
            callee.owner_type is not None
            or inspect.ismethod(fn)
            or inspect.ismethoddescriptor(fn)
        )
        params_info, ret_str = _extract_runtime_params(fn, strip_self=is_method, include_return=True)
        doc = _clean_docstring(inspect.getdoc(fn))
    elif isinstance(callee, RuntimeClassRef):
        cls = callee.cls
        init_fn = getattr(cls, "__init__", None)
        if init_fn is not None and init_fn is not object.__init__:
            params_info, _ = _extract_runtime_params(init_fn, strip_self=True, include_return=False)
        ret_str = f" -> {cls.__name__}"
        doc = _clean_docstring(inspect.getdoc(cls) or (inspect.getdoc(init_fn) if init_fn is not object.__init__ else None))
    elif isinstance(callee, UserFuncRef):
        params_info, ret_str = _extract_user_func_params(
            callee.node, analyzer, callee.enclosing_class, include_return=True
        )
        doc = _clean_docstring(ast.get_docstring(callee.node))
    elif isinstance(callee, UserClassRef):
        cls_node = callee.node
        init_node = next(
            (m for m in cls_node.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"),
            None,
        )
        if init_node is not None:
            params_info, _ = _extract_user_func_params(init_node, analyzer, cls_node, include_return=False)
        ret_str = f" -> {cls_node.name}"
        doc = _clean_docstring(ast.get_docstring(cls_node))
    else:
        return "null"

    # Editor metadata of datacut's parameters, those **kwargs passes on included
    target = _runtime_target(callee)
    meta_specs: dict[str, dict[str, Any]] = {}
    if target is not None:
        for spec in _editor_param_specs(*target):
            meta_specs.setdefault(spec["name"], spec)

    # Build full signature label with exact [start, end] offsets for each parameter
    parts: list[str] = ["("]
    param_ranges: list[dict[str, Any]] = []
    cursor = 1
    for idx, (_pname, _pkind, plabel) in enumerate(params_info):
        if idx > 0:
            parts.append(", ")
            cursor += 2
        start = cursor
        parts.append(plabel)
        cursor += len(plabel)
        param = {"label": [start, cursor]}
        spec = meta_specs.get(_pname)
        if spec is not None:
            summary = _param_meta_summary(spec)
            if summary:
                # Monaco's ParameterInformation.documentation, as Markdown
                param["documentation"] = {"value": summary}
        param_ranges.append(param)
    parts.append(")")
    if ret_str:
        parts.append(ret_str)

    full_label = "".join(parts)
    active_param = _choose_active_parameter(params_info, arg_index, active_kw)

    # A keyword that only **kwargs takes: its own metadata, above the docstring
    if active_kw and active_kw in meta_specs and not any(p[0] == active_kw for p in params_info):
        spec = meta_specs[active_kw]
        summary = _param_meta_summary(spec)
        line = f"`{active_kw}`" + (f" = `{spec['default']}`" if spec.get("default") is not None else "")
        if spec.get("annotation"):
            line += f" ({spec['annotation']})"
        doc = _join_docs(line + (f": {summary}" if summary else ""), doc)

    return json.dumps({
        "label": full_label,
        "doc": doc,
        "parameters": param_ranges,
        "activeParameter": active_param,
    })


__all__ = [
    "complete_python_source",
    "hover_python_source",
    "signature_help_python_source",
    "invalidate_module_cache",
    "get_module_members",
    "get_module_star_exports",
    "get_runtime_class_members",
]
