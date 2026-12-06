"""
Fine-grained reactive state system for ManimGL.

Provides `State` (a.k.a. `Signal`), `Computed`, `Effect`, `batch`, `untrack`,
`ReactiveStore`, `StateAnimation`, `bind`, and `ReactiveGroup`.

This system powers ManimGL's declarative layout engine and Manim CSS, and can also
be used directly in scenes to drive reactive mobjects, dashboards, and animations:

    count = State(0)
    label = ReactiveGroup(lambda: Text(f"Count: {int(count.value)}"))
    self.add(label)
    self.play(count.animate_to(10, run_time=2))
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Generic, Iterator, TypeVar, TYPE_CHECKING

import numpy as np

from manimlib.animation.animation import Animation
from manimlib.mobject.mobject import Group, Mobject
from manimlib.utils.color import color_to_rgba, rgb_to_hex
from manimlib.utils.rate_functions import smooth
from manimlib.typing import Annotated, Example

if TYPE_CHECKING:
    from manimlib.typing import Duration, RateFunction
    pass

T = TypeVar("T")

# =====================================================================
# Global dependency tracking & batching stack
# =====================================================================

_tracking_stack: list[_Observer | None] = []
_batch_depth: int = 0
_pending_effects: list[Effect] = []
_pending_effect_ids: set[int] = set()


def _current_observer() -> _Observer | None:
    return _tracking_stack[-1] if _tracking_stack else None


@contextmanager
def untrack() -> Iterator[None]:
    """Read reactive signals inside this block without subscribing to them."""
    _tracking_stack.append(None)
    try:
        yield
    finally:
        _tracking_stack.pop()


@contextmanager
def batch() -> Iterator[None]:
    """
    Coalesce multiple `State.set(...)` calls so downstream `Effect`s run only once
    after the outermost `batch()` block exits.
    """
    global _batch_depth
    _batch_depth += 1
    try:
        yield
    finally:
        _batch_depth -= 1
        if _batch_depth == 0:
            _flush_effects()


def _schedule_effect(effect: Effect) -> None:
    if effect._disposed:
        return
    if _batch_depth > 0:
        eid = id(effect)
        if eid not in _pending_effect_ids:
            _pending_effect_ids.add(eid)
            _pending_effects.append(effect)
    else:
        effect._run()


def _flush_effects() -> None:
    # Iterate until queue drains (effects may trigger further state updates)
    guard = 0
    while _pending_effects and guard < 1000:
        guard += 1
        queue = list(_pending_effects)
        _pending_effects.clear()
        _pending_effect_ids.clear()
        for eff in queue:
            if not eff._disposed:
                eff._run()


def _values_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return bool(np.array_equal(a, b))
        except Exception:
            return False
    try:
        eq = a == b
        if isinstance(eq, (bool, np.bool_)):
            return bool(eq)
        return False
    except Exception:
        return False


class _Observer:
    """Internal base for `Computed` and `Effect` dependency tracking."""

    def __init__(self) -> None:
        self._deps: set[_Dependency] = set()

    def _clear_deps(self) -> None:
        for dep in list(self._deps):
            dep._remove_observer(self)
        self._deps.clear()

    def _on_dep_changed(self) -> None:
        raise NotImplementedError


class _Dependency:
    """Internal base for reactive sources (`State` and `Computed`)."""

    def __init__(self) -> None:
        self._observers: list[_Observer] = []

    def _track(self) -> None:
        obs = _current_observer()
        if obs is not None and obs is not self:
            if obs not in self._observers:
                self._observers.append(obs)
            obs._deps.add(self)

    def _remove_observer(self, obs: _Observer) -> None:
        try:
            self._observers.remove(obs)
        except ValueError:
            pass

    def _notify_observers(self) -> None:
        # Snapshot list because observers may re-subscribe/unsubscribe during notification
        for obs in list(self._observers):
            obs._on_dep_changed()


# =====================================================================
# Core primitives: State, Computed, Effect
# =====================================================================

class State(_Dependency, Generic[T]):
    """
    A reactive state container (signal).

    Reading `.value` or `.get()` inside a `Computed` or `Effect` automatically
    subscribes that observer. Updating `.value = ...` or `.set(...)` notifies
    all dependents.
    """

    def __init__(self, initial: T, name: str | None = None):
        super().__init__()
        self._value: T = initial
        self.name = name
        self._manual_subs: list[Callable[[T], Any]] = []

    def get(self) -> T:
        self._track()
        return self._value

    def peek(self) -> T:
        """Read the current value without subscribing the active observer."""
        return self._value

    def set(self, new_value: T, force: bool = False) -> State[T]:
        if not force and _values_equal(self._value, new_value):
            return self
        self._value = new_value
        with batch():
            self._notify_observers()
            for cb in list(self._manual_subs):
                cb(new_value)
        return self

    def update(self, fn: Callable[[T], T]) -> State[T]:
        return self.set(fn(self._value))

    @property
    def value(self) -> T:
        return self.get()

    @value.setter
    def value(self, new_value: T) -> None:
        self.set(new_value)

    def subscribe(self, callback: Callable[[T], Any], immediate: bool = False) -> Callable[[], None]:
        """Subscribe a plain callback `fn(new_value)`. Returns an unsubscribe callable."""
        self._manual_subs.append(callback)
        if immediate:
            callback(self._value)

        def _unsub() -> None:
            try:
                self._manual_subs.remove(callback)
            except ValueError:
                pass

        return _unsub

    def animate_to(
        self,
        target: T,
        run_time: float = 1.0,
        rate_func: Callable[[float], float] = smooth,
        **kwargs,
    ) -> StateAnimation:
        """Return a Manim `Animation` that smoothly interpolates this `State` to `target`."""
        return StateAnimation(self, target, run_time=run_time, rate_func=rate_func, **kwargs)

    def __repr__(self) -> str:
        label = f" {self.name!r}" if self.name else ""
        return f"State({self._value!r}{label})"


# Alias for familiarity with SolidJS / Angular / Preact Signals
Signal = State


class Computed(_Dependency, _Observer, Generic[T]):
    """
    A lazily-evaluated, cached reactive computation whose dependencies are
    discovered automatically on execution.
    """

    def __init__(self, fn: Callable[[], T], name: str | None = None):
        _Dependency.__init__(self)
        _Observer.__init__(self)
        self._fn = fn
        self.name = name
        self._dirty: bool = True
        self._value: Any = None
        self._computing: bool = False

    def _on_dep_changed(self) -> None:
        if not self._dirty:
            self._dirty = True
            self._notify_observers()

    def _recompute(self) -> None:
        if self._computing:
            raise RuntimeError(f"Circular reactive dependency detected in Computed({self.name or ''})")
        self._computing = True
        self._clear_deps()
        _tracking_stack.append(self)
        try:
            self._value = self._fn()
            self._dirty = False
        finally:
            _tracking_stack.pop()
            self._computing = False

    def get(self) -> T:
        self._track()
        if self._dirty:
            self._recompute()
        return self._value

    def peek(self) -> T:
        if self._dirty:
            self._recompute()
        return self._value

    @property
    def value(self) -> T:
        return self.get()

    def dispose(self) -> None:
        self._clear_deps()
        self._observers.clear()

    def __repr__(self) -> str:
        state_str = "dirty" if self._dirty else repr(self._value)
        return f"Computed({state_str})"


class Effect(_Observer):
    """
    A reactive side effect that automatically re-runs whenever any `State` or
    `Computed` read during its execution changes.
    """

    def __init__(
        self,
        fn: Callable[[], Any],
        immediate: bool = True,
        name: str | None = None,
    ):
        super().__init__()
        self._fn = fn
        self.name = name
        self._disposed: bool = False
        self._cleanup: Callable[[], Any] | None = None
        self._running: bool = False
        if immediate:
            self._run()

    def _on_dep_changed(self) -> None:
        _schedule_effect(self)

    def _run(self) -> None:
        if self._disposed or self._running:
            return
        self._running = True
        try:
            if callable(self._cleanup):
                try:
                    self._cleanup()
                finally:
                    self._cleanup = None
            self._clear_deps()
            _tracking_stack.append(self)
            try:
                res = self._fn()
                if callable(res):
                    self._cleanup = res
            finally:
                _tracking_stack.pop()
        finally:
            self._running = False

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        if callable(self._cleanup):
            try:
                self._cleanup()
            finally:
                self._cleanup = None
        self._clear_deps()


# =====================================================================
# ReactiveStore
# =====================================================================

class ReactiveStore:
    """
    Attribute- and dict-style reactive store where each field is backed by a `State`.

        store = ReactiveStore(gap=0.4, color="#58C4DD", count=3)
        store.gap = 0.8  # triggers all dependent layouts/effects
    """

    def __init__(self, initial: dict[str, Any] | None = None, **kwargs: Any):
        fields: dict[str, State[Any]] = {}
        merged = dict(initial or {})
        merged.update(kwargs)
        for k, v in merged.items():
            fields[k] = v if isinstance(v, State) else State(v, name=k)
        object.__setattr__(self, "_fields", fields)

    def signal(self, key: str) -> State[Any]:
        fields = object.__getattribute__(self, "_fields")
        if key not in fields:
            fields[key] = State(None, name=key)
        return fields[key]

    def __getattr__(self, key: str) -> Any:
        fields = object.__getattribute__(self, "_fields")
        if key in fields:
            return fields[key].get()
        raise AttributeError(f"ReactiveStore has no field {key!r}")

    def __setattr__(self, key: str, value: Any) -> None:
        fields = object.__getattribute__(self, "_fields")
        if key in fields:
            fields[key].set(value)
        else:
            fields[key] = value if isinstance(value, State) else State(value, name=key)

    def __getitem__(self, key: str) -> Any:
        return self.signal(key).get()

    def __setitem__(self, key: str, value: Any) -> None:
        self.signal(key).set(value)

    def update(self, values: dict[str, Any] | None = None, **kwargs: Any) -> ReactiveStore:
        merged = dict(values or {})
        merged.update(kwargs)
        with batch():
            for k, v in merged.items():
                self.signal(k).set(v)
        return self

    def to_dict(self) -> dict[str, Any]:
        fields = object.__getattribute__(self, "_fields")
        return {k: s.peek() for k, s in fields.items()}

    def __repr__(self) -> str:
        return f"ReactiveStore({self.to_dict()!r})"


# =====================================================================
# StateAnimation & Mobject reactive bindings
# =====================================================================

class StateAnimation(Animation):
    """
    Smoothly animates a `State` (numeric, numpy vector, or hex color string)
    inside `Scene.play(...)`, triggering all reactive dependents every frame.
    """

    def __init__(
        self,
        state: State[Any],
        target: Any,
        run_time: Duration = 1.0,
        rate_func: RateFunction = smooth,
        **kwargs,
    ):
        self.state = state
        self.target_value = target
        self._dummy = Mobject()
        self._start_value: Any = None
        self._mode: str = "numeric"
        super().__init__(self._dummy, run_time=run_time, rate_func=rate_func, **kwargs)

    def begin(self) -> None:
        self._start_value = self.state.peek()
        if isinstance(self._start_value, str) and isinstance(self.target_value, str) and                 self._start_value.strip().startswith("#") and self.target_value.strip().startswith("#"):
            try:
                self._c0 = np.asarray(color_to_rgba(self._start_value), dtype=float)
                self._c1 = np.asarray(color_to_rgba(self.target_value), dtype=float)
                self._mode = "color"
                super().begin()
                return
            except Exception:
                pass
        if isinstance(self._start_value, str) and isinstance(self.target_value, str):
            # CSS values: lengths with units, transforms, shadows, gradients...
            from manimlib.css.values import interpolate_css_value
            if interpolate_css_value(None, self._start_value, self.target_value, 0.5) is not None:
                self._mode = "css"
                super().begin()
                return
        if isinstance(self._start_value, (int, float, np.number)) and isinstance(
            self.target_value, (int, float, np.number)
        ):
            self._mode = "scalar"
        elif isinstance(self._start_value, (list, tuple, np.ndarray)):
            self._v0 = np.asarray(self._start_value, dtype=float)
            self._v1 = np.asarray(self.target_value, dtype=float)
            self._mode = "array"
        else:
            self._mode = "step"
        super().begin()

    def interpolate_mobject(self, alpha: float) -> None:
        if self._mode == "scalar":
            val = float(self._start_value) + (float(self.target_value) - float(self._start_value)) * alpha
            self.state.set(val)
        elif self._mode == "array":
            val = self._v0 + (self._v1 - self._v0) * alpha
            self.state.set(val)
        elif self._mode == "color":
            rgba = np.clip(self._c0 + (self._c1 - self._c0) * alpha, 0.0, 1.0)
            self.state.set(rgb_to_hex(rgba[:3]))
        elif self._mode == "css":
            from manimlib.css.values import interpolate_css_value
            val = interpolate_css_value(None, self._start_value, self.target_value, alpha)
            self.state.set(self.target_value if val is None else val)
        else:
            self.state.set(self.target_value if alpha >= 0.5 else self._start_value)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M10 10.3L15.5 7M10 13.7L15.5 17" stroke="#94A3B8" stroke-width="1.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="7" cy="12" r="4" fill="#58C4DD"/>'
        '<circle cx="18.5" cy="5.5" r="2.6" fill="#5CD0B3"/>'
        '<circle cx="18.5" cy="18.5" r="2.6" fill="#5CD0B3"/>'
        '</svg>'
    )


def bind(mobject: Mobject, **bindings: State[Any] | Computed[Any] | Callable[[], Any]) -> list[Effect]:
    """
    Bind reactive signals or callables to properties of `mobject`.

    Supported binding keys:
    - `color`, `fill_color`, `stroke_color`, `opacity`, `fill_opacity`, `stroke_opacity`,
      `stroke_width`, `position` / `center`, `x`, `y`, `z`, `width`, `height`, `scale`
    - Or any setter method name `set_<key>` on `mobject`.
    """
    effects: list[Effect] = []

    def _read(src: Any) -> Any:
        if isinstance(src, (State, Computed)):
            return src.get()
        if callable(src):
            return src()
        return src

    for key, source in bindings.items():
        def _make_effect(k: str, src: Any) -> Effect:
            base_scale = [1.0]

            def _apply() -> None:
                val = _read(src)
                if k == "color":
                    mobject.set_color(val)
                elif k == "fill_color":
                    mobject.set_fill(color=val)
                elif k == "stroke_color":
                    mobject.set_stroke(color=val)
                elif k == "opacity":
                    mobject.set_opacity(float(val))
                elif k == "fill_opacity":
                    mobject.set_fill(opacity=float(val))
                elif k == "stroke_opacity":
                    mobject.set_stroke(opacity=float(val))
                elif k == "stroke_width":
                    mobject.set_stroke(width=float(val))
                elif k in ("position", "center"):
                    mobject.move_to(val)
                elif k == "x":
                    mobject.set_x(float(val))
                elif k == "y":
                    mobject.set_y(float(val))
                elif k == "z":
                    mobject.set_z(float(val))
                elif k == "width":
                    if float(val) > 0:
                        mobject.set_width(float(val))
                elif k == "height":
                    if float(val) > 0:
                        mobject.set_height(float(val))
                elif k == "scale":
                    target_s = max(float(val), 1e-6)
                    mobject.scale(target_s / base_scale[0])
                    base_scale[0] = target_s
                else:
                    setter = getattr(mobject, f"set_{k}", None)
                    if callable(setter):
                        setter(val)
                    else:
                        setattr(mobject, k, val)

            return Effect(_apply, name=f"bind:{k}")

        effects.append(_make_effect(key, source))

    existing = getattr(mobject, "_reactive_effects", None)
    if existing is None:
        mobject._reactive_effects = list(effects)
    else:
        existing.extend(effects)
    return effects


class ReactiveGroup(Group):
    """
    A `Group` whose contents are built declaratively from `builder()` and
    automatically rebuilt whenever any `State` or `Computed` read inside
    `builder()` changes.

    Preserves the group's center position across rebuilds unless `keep_position=False`.
    """

    def __init__(
        self,
        builder: Annotated[Callable[[], Mobject | list[Mobject] | tuple[Mobject, ...]], Example("lambda: VGroup(Square(), Circle()).arrange(RIGHT)")],
        keep_position: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._builder = builder
        self._keep_position = keep_position
        self._has_built = False
        self._effect = Effect(self._rebuild, name="ReactiveGroup")

    def _rebuild(self) -> None:
        prev_center = self.get_center().copy() if (self._has_built and self._keep_position and len(self.submobjects) > 0) else None
        built = self._builder()
        if isinstance(built, Mobject):
            new_children = [built]
        else:
            new_children = list(built)
        self.set_submobjects(new_children)
        if prev_center is not None and len(self.submobjects) > 0:
            self.move_to(prev_center)
        self._has_built = True

    def dispose(self) -> None:
        self._effect.dispose()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M11.4 7.3Q6.7 7.3 2.0 7.3Q2.0 12.0 2.0 16.7Q6.7 16.7 11.4 16.7Q11.4 12.0 11.4 7.3Z" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.0 12.0Q22.0 11.1 21.6 10.2Q21.3 9.3 20.6 8.7Q20.0 8.0 19.1 7.7Q18.2 7.3 17.3 7.3Q16.4 7.3 15.5 7.7Q14.6 8.0 14.0 8.7Q13.3 9.3 12.9 10.2Q12.6 11.1 12.6 12.0Q12.6 12.9 12.9 13.8Q13.3 14.7 14.0 15.3Q14.6 16.0 15.5 16.3Q16.4 16.7 17.3 16.7Q18.2 16.7 19.1 16.3Q20.0 16.0 20.6 15.3Q21.3 14.7 21.6 13.8Q22.0 12.9 22.0 12.0Z" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
