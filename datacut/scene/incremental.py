"""
Writing a movie again after a change, only what the change touched is drawn again: every play and
wait, a chapter of the movie, see Scene.chapters, is kept as a piece of its own, and a chapter
whose frames could not have changed is not drawn but taken from the last time.

    datacut scene.py MyScene -w --incremental

Whether a chapter's frames could have changed is told by a fingerprint of everything they come
from, taken as it begins: every mobject in the scene as it then stands, its arrays, what else it
holds, and its updaters' code; the animations played, with what they blend between; whatever the
scene's clock is to do meanwhile; the random numbers still to come; the time; and how the movie is
written. The same fingerprint as before, the same frames as before.

A chapter taken from before is still played, every animation and updater as ever, only nothing is
drawn, so that the next one begins from where it would have; that takes a fraction of the time
drawing would. What cannot be fingerprinted is what an updater reads from beyond the scene, a
variable of its own changed by the scene's code say: a scene leaning on that is best written
whole, without --incremental.

The pieces are kept beside the movie, in .incremental/<Scene>/, those not used by the last
movie written being deleted then; deleting the folder starts over.
"""
from __future__ import annotations

import hashlib
import random
import types

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datacut.scene.scene import Scene


def stable(value):
    """
    What repr would say of a value, said the same way in every run: sets in order, the strings
    in them being hashed differently by every Python process, and objects by their kind rather
    than where they happen to be in memory
    """
    if isinstance(value, (set, frozenset)):
        return ("set", sorted(repr(stable(v)) for v in value))
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, [stable(v) for v in value])
    if isinstance(value, dict):
        return ("dict", sorted((repr(stable(k)), repr(stable(v))) for k, v in value.items()))
    if isinstance(value, (int, float, complex, str, bytes, bool, type(None))):
        return value
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
    if isinstance(value, types.CodeType):
        return ("code", value.co_name)
    return ("object", type(value).__qualname__)


class Fingerprint(object):
    """A hash fed with whatever a chapter's frames come from"""

    def __init__(self):
        self.hash = hashlib.sha256()
        self._seen: set[int] = set()

    def add(self, *items) -> None:
        for item in items:
            self.hash.update(repr(stable(item)).encode("utf-8", "replace"))
            self.hash.update(b"\x1f")

    def array(self, array) -> None:
        array = np.ascontiguousarray(array)
        self.add(array.dtype.str, array.shape)
        self.hash.update(array.tobytes())

    def function(self, func, depth: int = 0) -> None:
        """A function by what it does: its code, its constants, and what it closes over"""
        if depth > 4:
            return
        # What holds a function, an Updater or a functools.partial, by the function it holds
        inner = getattr(func, "func", None)
        if inner is not None and inner is not func and callable(inner):
            for value in getattr(func, "args", ()) or ():
                self.value(value, depth + 1)
            for name, value in sorted((getattr(func, "keywords", None) or {}).items()):
                self.add(name)
                self.value(value, depth + 1)
            self.function(inner, depth + 1)
            return
        func = getattr(func, "__func__", func)
        code = getattr(func, "__code__", None)
        if code is None:
            self.add(type(func).__qualname__)
            return
        self.code(code)
        for value in getattr(func, "__defaults__", None) or ():
            self.value(value, depth + 1)
        for cell in getattr(func, "__closure__", None) or ():
            try:
                self.value(cell.cell_contents, depth + 1)
            except ValueError:
                self.add("<empty cell>")

    def code(self, code: types.CodeType) -> None:
        self.add(code.co_name, code.co_names, code.co_varnames)
        self.hash.update(code.co_code)
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                self.code(const)
            else:
                self.add(const)

    def value(self, value, depth: int = 0) -> None:
        """Something a function closes over or defaults to, as far as it can be told"""
        from datacut.mobject.mobject import Mobject
        if isinstance(value, (int, float, complex, str, bool, type(None))):
            self.add(value)
        elif isinstance(value, np.ndarray):
            self.array(value)
        elif isinstance(value, (tuple, list)):
            self.add(type(value).__name__, len(value))
            for item in value[:64]:
                self.value(item, depth)
        elif isinstance(value, (set, frozenset)):
            self.add(value)
        elif isinstance(value, dict):
            self.add("dict", len(value))
            for k, v in sorted(value.items(), key=lambda kv: repr(stable(kv[0])))[:64]:
                self.add(k)
                self.value(v, depth + 1)
        elif isinstance(value, Mobject):
            # Its state is the scene's, fingerprinted with it where it is in it
            self.mobject(value)
        elif callable(value) and hasattr(value, "__code__"):
            self.function(value, depth)
        else:
            # An object of the scene's own: what it holds, so far as it can be told
            self.add(type(value).__qualname__)
            attributes = getattr(value, "__dict__", None)
            if attributes is not None and depth < 3 and id(value) not in self._seen:
                self._seen.add(id(value))
                for k, v in sorted(attributes.items())[:64]:
                    if not k.startswith("__"):
                        self.add(k)
                        self.value(v, depth + 1)

    def mobject(self, mob) -> None:
        from datacut.scene.scene import SceneState
        for member in mob.get_family():
            key = id(member)
            if key in self._seen:
                self.add("seen", type(member).__qualname__)
                continue
            self._seen.add(key)
            self.add(type(member).__qualname__)
            self.array(member.data.array)
            self.array(member.uniforms.array)
            # As asked for, a cached one perhaps only being worked out when the mobject is drawn,
            # which a chapter taken from before is not
            self.array(member.get_bounding_box())
            for name, value in sorted(SceneState._simple_attributes(member).items()):
                if name == "bounding_box":
                    continue
                self.add(name)
                if isinstance(value, np.ndarray):
                    self.array(value)
                else:
                    self.add(value)
            self.add(sorted(
                v if isinstance(v, str) else type(v).__qualname__
                for v in getattr(member, "textures", {}).values()
            ))
            for updater in member.updaters:
                self.function(updater)
            for effect in getattr(member, "_vfx_effects", []):
                self.add(type(effect).__qualname__, sorted(
                    (k, v) for k, v in vars(effect).items()
                    if isinstance(v, (int, float, str, bool)) and not k.startswith("_")
                ))

    def animation(self, animation) -> None:
        self.add(type(animation).__qualname__, animation.get_run_time(), getattr(animation, "lag_ratio", None))
        rate = getattr(animation, "rate_func", None)
        if rate is not None:
            self.function(rate)
        path = getattr(animation, "path_func", None)
        if path is not None:
            self.function(path)
        try:
            mobjects = animation.get_all_mobjects()
        except AttributeError:
            mobjects = [getattr(animation, "mobject", None)]
        for mob in mobjects:
            if mob is not None:
                self.mobject(mob)
        for name in ("update_function", "func", "function", "methods"):
            value = getattr(animation, name, None)
            if value is not None:
                self.value(value)
        for part in getattr(animation, "animations", []):
            self.animation(part)

    def task(self, task) -> None:
        self.add(type(task).__qualname__, round(task.start, 9), task.done)
        for animation in getattr(task, "animations", []):
            self.animation(animation)
        function = getattr(task, "function", None)
        if function is not None:
            self.function(function)
        recording = getattr(task, "recording", None)
        if recording is not None:
            self.add(recording.to_json())


def chapter_key(scene: Scene, animations: list, settings: tuple, extra=None) -> str:
    """
    The fingerprint of a chapter about to be played, see the module's docstring; `extra` is
    what else its frames depend on, a wait's duration and stop condition say
    """
    fp = Fingerprint()
    fp.add("v1", settings, round(scene.time, 9), scene.num_plays)
    if extra is not None:
        fp.value(extra)
    state = random.getstate()
    fp.add(state[0], state[2])
    fp.array(np.asarray(state[1]))
    np_state = np.random.get_state()
    fp.add(np_state[0], np_state[2], np_state[3], np_state[4])
    fp.array(np_state[1])
    camera = scene.camera
    fp.add(list(camera.background_rgba), getattr(camera, "samples", None))
    fp.add(str(getattr(camera, "environment", None)))
    for mob in scene.mobjects:
        fp.mobject(mob)
    for animation in animations:
        fp.animation(animation)
    for task in scene.tasks:
        fp.task(task)
    return fp.hash.hexdigest()
