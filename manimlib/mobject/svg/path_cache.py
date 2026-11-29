"""
What tracing an svg path into a VMobject leaves behind, kept on disk between runs, see
VMobjectFromSVGPath.init_points.

Tracing a path, curve by curve, is most of what making a piece of text or an svg costs, and a
run that shows the same text as the last one traces the same paths again. Tracing touches
nothing of the mobject but its data, so what is kept is that data exactly as tracing left it,
records, defaults and write count, under a key made of everything tracing reads: the exact
value of every number in the path's segments and the data as it stood before. Restoring it is
then indistinguishable from tracing again.

Entries are grouped a file per svg, see bundle_for, so that making one opens one file.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import threading

import numpy as np
from manimlib.mobject.svg import svg_parse as se

from manimlib.utils.directories import get_cache_dir

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any
    from manimlib.utils.structured_array import StructuredArray


# Changed whenever what is kept, or how a key is made, changes
FORMAT = 1

# The attributes of each kind of segment tracing reads, see handle_commands
SEGMENT_ATTRS = {
    se.Move: ("end",),
    se.Close: (),
    se.Line: ("end",),
    se.QuadraticBezier: ("control", "end"),
    se.CubicBezier: ("control1", "control2", "end"),
}

_local = threading.local()


def get_path_cache_dir() -> str:
    path = os.path.join(get_cache_dir(), "svg_paths")
    os.makedirs(path, exist_ok=True)
    return path


class Bundle(object):
    """The entries for the paths of one svg, read from and written back to one file"""

    def __init__(self, path: str):
        self.path = path
        self.entries: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        self.dirty = False
        try:
            with open(path, "rb") as f:
                stored = pickle.load(f)
            if stored.get("format") == FORMAT:
                self.entries = stored["entries"]
        except Exception:
            pass

    def save(self) -> None:
        if not self.dirty:
            return
        tmp = f"{self.path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp, "wb") as f:
                pickle.dump(dict(format=FORMAT, entries=self.entries), f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
        self.dirty = False


class bundle_for(object):
    """
    While held, the paths traced are looked up in, and added to, the bundle for this svg.
    Nested uses, an svg made while making another, each keep their own.
    """

    def __init__(self, svg_text: str):
        digest = hashlib.sha256(svg_text.encode("utf-8")).hexdigest()[:32]
        self.svg_digest = digest

    def __enter__(self) -> Bundle | None:
        try:
            bundle = Bundle(os.path.join(get_path_cache_dir(), f"{self.svg_digest}.pkl"))
        except Exception:
            bundle = None
        stack = getattr(_local, "stack", None)
        if stack is None:
            stack = _local.stack = []
        stack.append(bundle)
        return bundle

    def __exit__(self, *exc) -> None:
        bundle = _local.stack.pop()
        if bundle is not None and exc[0] is None:
            bundle.save()


def active_bundle() -> Bundle | None:
    stack = getattr(_local, "stack", None)
    return stack[-1] if stack else None


def trace_key(path_obj: se.Path, data: StructuredArray) -> str | None:
    """
    Everything tracing path_obj into a mobject holding data reads, or None for a path with
    anything tracing reads beyond its segments (arcs read the path's transform too)
    """
    h = hashlib.sha256()
    h.update(f"{FORMAT}|{data.array.dtype.descr!r}|{data.version}|".encode())
    h.update(data.array.tobytes())
    h.update(data.defaults.tobytes())
    try:
        for segment in path_obj:
            attrs = SEGMENT_ATTRS.get(segment.__class__)
            if attrs is None:
                return None
            h.update(segment.__class__.__name__.encode())
            for name in attrs:
                x, y = getattr(segment, name)
                h.update(f"|{float(x).hex()},{float(y).hex()}".encode())
            h.update(b";")
    except Exception:
        return None
    return h.hexdigest()


def take(data: StructuredArray) -> tuple[np.ndarray, np.ndarray, int]:
    return (data.array.copy(), data.defaults.copy(), data.version)


def restore(data: StructuredArray, entry: Any) -> bool:
    array, defaults, version = entry
    if array.dtype != data.array.dtype or defaults.dtype != data.defaults.dtype:
        return False
    if data.defaults.shape != defaults.shape:
        return False
    data.set_array(array.copy())
    data.defaults[:] = defaults
    data.version = version
    return True

