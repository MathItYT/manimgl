"""
Real physics & spring-driven animations for ManimGL.

Provides:
- Analytical damped harmonic oscillator rate functions (`spring_rate_func`, `spring`,
  `bouncy_spring`, `snappy_spring`, `gentle_spring`, `stiff_spring`, `critically_damped_spring`)
- Continuous spring physics trackers (`SpringValue`, `SpringTracker`) that preserve momentum
  when targets change mid-flight
- `SpringAnimation` with automatic settling time
- `attach_spring` / `detach_spring` / `SpringChain` for spring-coupled mobjects
- `GravityBounce` for simple 2D projectile / bounce simulations
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Physics'

import math
from typing import Callable, Sequence, TYPE_CHECKING

import numpy as np

from manimlib.animation.transform import Transform
from manimlib.constants import DOWN, ORIGIN, RIGHT
from manimlib.mobject.value_tracker import ValueTracker
from manimlib.typing import Duration

if TYPE_CHECKING:
    from manimlib.typing import Duration
    from manimlib.mobject.mobject import Mobject


def spring_displacement(
    t: float,
    stiffness: float = 180.0,
    damping: float = 18.0,
    mass: float = 1.0,
    initial_velocity: float = 0.0,
) -> float:
    """
    Exact analytical position x(t) of a 1D damped harmonic oscillator moving from
    x(0) = 0 toward target x = 1 with x'(0) = initial_velocity.

    Handles underdamped (zeta < 1), critically damped (zeta == 1), and overdamped (zeta > 1).
    """
    if t <= 0.0:
        return 0.0
    m = max(float(mass), 1e-6)
    k = max(float(stiffness), 1e-6)
    c = max(float(damping), 0.0)
    v0 = float(initial_velocity)

    omega0 = math.sqrt(k / m)
    zeta = c / (2.0 * math.sqrt(k * m))
    # Solve for error y(t) = x(t) - 1 with y(0) = -1, y'(0) = v0
    y0 = -1.0

    if zeta < 1.0 - 1e-6:
        # Underdamped
        omega_d = omega0 * math.sqrt(1.0 - zeta * zeta)
        envelope = math.exp(-zeta * omega0 * t)
        A = y0
        B = (v0 + zeta * omega0 * y0) / omega_d
        y = envelope * (A * math.cos(omega_d * t) + B * math.sin(omega_d * t))
    elif abs(zeta - 1.0) <= 1e-6:
        # Critically damped
        envelope = math.exp(-omega0 * t)
        A = y0
        B = v0 + omega0 * y0
        y = envelope * (A + B * t)
    else:
        # Overdamped
        root = math.sqrt(zeta * zeta - 1.0)
        r1 = -omega0 * (zeta - root)
        r2 = -omega0 * (zeta + root)
        c1 = (v0 - r2 * y0) / (r1 - r2)
        c2 = y0 - c1
        y = c1 * math.exp(r1 * t) + c2 * math.exp(r2 * t)

    return 1.0 + y


def spring_settling_time(
    stiffness: float = 180.0,
    damping: float = 18.0,
    mass: float = 1.0,
    threshold: float = 1e-3,
    max_time: float = 10.0,
) -> float:
    """
    Estimate the time (in seconds) for a spring to settle within `threshold` of 1.0.
    """
    m = max(float(mass), 1e-6)
    k = max(float(stiffness), 1e-6)
    c = max(float(damping), 1e-4)
    omega0 = math.sqrt(k / m)
    zeta = c / (2.0 * math.sqrt(k * m))

    if zeta < 1.0:
        decay = max(zeta * omega0, 1e-4)
    else:
        decay = max(omega0 * (zeta - math.sqrt(max(0.0, zeta * zeta - 1.0))), 1e-4)

    est = -math.log(max(threshold, 1e-6)) / decay
    return float(min(max(est, 0.2), max_time))


def spring_rate_func(
    stiffness: float = 180.0,
    damping: float = 18.0,
    mass: float = 1.0,
    initial_velocity: float = 0.0,
    duration: Duration | None = None,
) -> Callable[[float], float]:
    """
    Create a Manim `rate_func(t)` (for t in [0, 1]) backed by real spring physics.

    Note: Because springs can naturally overshoot 1.0, the returned function may
    exceed 1.0 mid-animation and is guaranteed to equal 0.0 at t=0 and 1.0 at t=1.
    """
    T = float(duration) if duration is not None else spring_settling_time(stiffness, damping, mass)
    end_val = spring_displacement(T, stiffness, damping, mass, initial_velocity)
    # Small linear correction near the tail so t=1 is exact 1.0 without a pop
    residual = 1.0 - end_val

    def rate_func(t: float) -> float:
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        val = spring_displacement(t * T, stiffness, damping, mass, initial_velocity)
        return val + residual * (t * t * t)

    return rate_func


# Ready-to-use spring rate_func presets
spring = spring_rate_func(stiffness=180.0, damping=18.0, mass=1.0)
bouncy_spring = spring_rate_func(stiffness=220.0, damping=11.0, mass=1.0)
snappy_spring = spring_rate_func(stiffness=340.0, damping=26.0, mass=1.0)
gentle_spring = spring_rate_func(stiffness=110.0, damping=16.0, mass=1.0)
stiff_spring = spring_rate_func(stiffness=420.0, damping=32.0, mass=1.0)
critically_damped_spring = spring_rate_func(stiffness=200.0, damping=2.0 * math.sqrt(200.0), mass=1.0)


class SpringValue:
    """
    Continuous scalar or vector damped spring state.

    Call `step(dt)` each frame; changing `target` mid-flight smoothly redirects the
    object while preserving its velocity and momentum.
    """

    def __init__(
        self,
        initial: float | Sequence[float] | np.ndarray = 0.0,
        target: float | Sequence[float] | np.ndarray | None = None,
        stiffness: float = 180.0,
        damping: float = 18.0,
        mass: float = 1.0,
        max_substep: float = 1.0 / 120.0,
    ):
        self._is_scalar = np.ndim(initial) == 0
        self._value = np.array(initial, dtype=float)
        self._target = self._value.copy() if target is None else np.array(target, dtype=float)
        self._velocity = np.zeros_like(self._value, dtype=float)
        self.stiffness = float(stiffness)
        self.damping = float(damping)
        self.mass = max(float(mass), 1e-6)
        self.max_substep = float(max_substep)

    @property
    def value(self) -> float | np.ndarray:
        return float(self._value) if self._is_scalar else self._value.copy()

    @value.setter
    def value(self, val: float | Sequence[float] | np.ndarray) -> None:
        self._value = np.array(val, dtype=float)

    @property
    def target(self) -> float | np.ndarray:
        return float(self._target) if self._is_scalar else self._target.copy()

    @target.setter
    def target(self, val: float | Sequence[float] | np.ndarray) -> None:
        self._target = np.array(val, dtype=float)

    @property
    def velocity(self) -> float | np.ndarray:
        return float(self._velocity) if self._is_scalar else self._velocity.copy()

    @velocity.setter
    def velocity(self, val: float | Sequence[float] | np.ndarray) -> None:
        self._velocity = np.array(val, dtype=float)

    def impulse(self, dv: float | Sequence[float] | np.ndarray) -> None:
        """Apply an instantaneous velocity kick."""
        self._velocity = self._velocity + np.array(dv, dtype=float)

    def is_settled(self, pos_tol: float = 1e-4, vel_tol: float = 1e-4) -> bool:
        pos_err = float(np.max(np.abs(self._value - self._target)))
        vel_err = float(np.max(np.abs(self._velocity)))
        return pos_err <= pos_tol and vel_err <= vel_tol

    def step(self, dt: float) -> float | np.ndarray:
        if dt <= 0.0:
            return self.value
        steps = max(1, int(math.ceil(dt / self.max_substep)))
        h = dt / steps
        k = self.stiffness
        c = self.damping
        inv_m = 1.0 / self.mass
        for _ in range(steps):
            force = -k * (self._value - self._target) - c * self._velocity
            self._velocity = self._velocity + (force * inv_m) * h
            self._value = self._value + self._velocity * h
        return self.value


class SpringTracker(ValueTracker):
    """
    A `ValueTracker` whose value chases a target using real spring physics via an updater.

    Usage:
        tracker = SpringTracker(0.0, stiffness=200, damping=14)
        self.add(tracker)
        tracker.set_target(5.0)
        self.wait(1.5)
    """

    def __init__(
        self,
        value: float = 0.0,
        stiffness: float = 180.0,
        damping: float = 18.0,
        mass: float = 1.0,
        **kwargs,
    ):
        super().__init__(value=value, **kwargs)
        self.spring_state = SpringValue(
            initial=value,
            target=value,
            stiffness=stiffness,
            damping=damping,
            mass=mass,
        )
        self.add_updater(self._step_spring)

    def _step_spring(self, mobject: Mobject, dt: float) -> None:
        if dt > 0:
            new_val = self.spring_state.step(dt)
            super().set_value(new_val)

    def set_target(self, value: float | Sequence[float] | np.ndarray) -> SpringTracker:
        self.spring_state.target = value
        return self

    def get_target(self) -> float | np.ndarray:
        return self.spring_state.target

    def impulse(self, dv: float | Sequence[float] | np.ndarray) -> SpringTracker:
        self.spring_state.impulse(dv)
        return self

    def snap_to_target(self) -> SpringTracker:
        self.spring_state.value = self.spring_state.target
        self.spring_state.velocity = 0.0 if self.spring_state._is_scalar else np.zeros_like(self.spring_state._value)
        super().set_value(self.spring_state.value)
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.2 5V19" stroke="#94A3B8" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M3 12L4.5 15.2L6 8.8L7.5 15.2L9 8.8L10.5 15.2L12 8.8L13.5 15.2L15 12" stroke="#DDDDDD" stroke-width="1.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="18.5" cy="12" r="3.3" fill="#58C4DD"/>'
        '</svg>'
    )


class SpringAnimation(Transform):
    """
    Transform a mobject to `target_mobject` using a real damped spring curve and
    automatically computed settling `run_time` (unless explicitly overridden).
    """

    def __init__(
        self,
        mobject: Mobject,
        target_mobject: Mobject,
        stiffness: float = 180.0,
        damping: float = 18.0,
        mass: float = 1.0,
        initial_velocity: float = 0.0,
        run_time: Duration | None = None,
        **kwargs,
    ):
        computed_rt = (
            float(run_time)
            if run_time is not None
            else spring_settling_time(stiffness, damping, mass)
        )
        rf = spring_rate_func(
            stiffness=stiffness,
            damping=damping,
            mass=mass,
            initial_velocity=initial_velocity,
            duration=computed_rt,
        )
        kwargs.pop("rate_func", None)
        super().__init__(
            mobject,
            target_mobject,
            run_time=computed_rt,
            rate_func=rf,
            **kwargs,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<g opacity="0.18">'
        '<path d="M21.9 3.2Q19.7 3.2 17.5 3.2Q15.3 3.2 13.1 3.2Q10.9 3.2 8.7 3.2Q6.5 3.2 4.3 3.2Q4.3 5.4 4.3 7.6Q4.3 9.8 4.3 12.0Q4.3 14.2 4.3 16.4Q4.3 18.6 4.3 20.8Q6.5 20.8 8.7 20.8Q10.9 20.8 13.1 20.8Q15.3 20.8 17.5 20.8Q19.7 20.8 21.9 20.8Q21.9 18.6 21.9 16.4Q21.9 14.2 21.9 12.0Q21.9 9.8 21.9 7.6Q21.9 5.4 21.9 3.2Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.32">'
        '<path d="M43.6 12.4Q43.7 10.3 43.0 8.4Q42.3 6.6 40.9 5.1Q39.6 3.7 37.8 2.9Q36.0 2.1 34.0 2.1Q32.0 2.0 30.1 2.7Q28.2 3.4 26.8 4.7Q25.3 6.1 24.5 7.9Q23.8 9.7 23.8 11.6Q23.7 13.7 24.4 15.6Q25.0 17.4 26.4 18.9Q27.7 20.3 29.5 21.1Q31.3 21.9 33.3 21.9Q35.3 22.0 37.2 21.3Q39.1 20.6 40.6 19.3Q42.0 17.9 42.8 16.1Q43.6 14.3 43.6 12.4Z" fill="#106102" fill-opacity="0.60" stroke="#101F1B" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.55">'
        '<path d="M42.7 12.0Q42.7 10.0 42.0 8.2Q41.2 6.4 39.8 5.0Q38.4 3.6 36.6 2.9Q34.8 2.1 32.9 2.1Q30.9 2.1 29.1 2.9Q27.3 3.6 25.9 5.0Q24.5 6.4 23.7 8.2Q23.0 10.0 23.0 12.0Q23.0 14.0 23.7 15.8Q24.5 17.6 25.9 19.0Q27.2 20.4 29.1 21.1Q30.9 21.9 32.8 21.9Q34.8 21.9 36.6 21.1Q38.4 20.4 39.8 19.0Q41.2 17.6 42.0 15.8Q42.7 14.0 42.7 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<path d="M42.7 12.0Q42.7 10.0 41.9 8.2Q41.2 6.4 39.8 5.0Q38.4 3.6 36.6 2.9Q34.8 2.1 32.8 2.1Q30.9 2.1 29.0 2.9Q27.2 3.6 25.8 5.0Q24.5 6.4 23.7 8.2Q23.0 10.0 23.0 12.0Q23.0 14.0 23.7 15.8Q24.5 17.6 25.8 19.0Q27.2 20.4 29.0 21.1Q30.9 21.9 32.8 21.9Q34.8 21.9 36.6 21.1Q38.4 20.4 39.8 19.0Q41.2 17.6 41.9 15.8Q42.7 14.0 42.7 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


def attach_spring(
    mobject: Mobject,
    target: Mobject | Callable[[], np.ndarray] | Sequence[float],
    stiffness: float = 180.0,
    damping: float = 16.0,
    mass: float = 1.0,
    offset: Sequence[float] = ORIGIN,
) -> SpringValue:
    """
    Attach a continuous spring-physics follower updater to `mobject`.
    Returns the underlying `SpringValue` so you can inspect velocity or apply impulses.
    """
    detach_spring(mobject)
    offset_arr = np.asarray(offset, dtype=float)
    state = SpringValue(
        initial=mobject.get_center(),
        target=mobject.get_center(),
        stiffness=stiffness,
        damping=damping,
        mass=mass,
    )

    def _resolve_target() -> np.ndarray:
        if hasattr(target, "get_center"):
            return np.asarray(target.get_center(), dtype=float) + offset_arr
        if callable(target):
            return np.asarray(target(), dtype=float) + offset_arr
        return np.asarray(target, dtype=float) + offset_arr

    def _updater(mob: Mobject, dt: float) -> None:
        if dt <= 0:
            return
        state.target = _resolve_target()
        pos = state.step(dt)
        mob.move_to(pos)

    mobject._spring_updater = _updater
    mobject._spring_state = state
    mobject.add_updater(_updater)
    return state


def detach_spring(mobject: Mobject) -> Mobject:
    """Remove a previously attached spring follower updater from `mobject`."""
    upd = getattr(mobject, "_spring_updater", None)
    if upd is not None:
        mobject.remove_updater(upd)
        mobject._spring_updater = None
    return mobject


def SpringChain(
    mobjects: Sequence[Mobject],
    stiffness: float = 160.0,
    damping: float = 14.0,
    mass: float = 1.0,
    offset: Sequence[float] = ORIGIN,
) -> list[SpringValue]:
    """
    Connect a sequence of mobjects so each follows the previous one with spring physics.
    Returns the list of `SpringValue` states for mobjects[1:].
    """
    states: list[SpringValue] = []
    for prev, curr in zip(mobjects, mobjects[1:]):
        states.append(
            attach_spring(
                curr,
                prev,
                stiffness=stiffness,
                damping=damping,
                mass=mass,
                offset=offset,
            )
        )
    return states


def attach_gravity_bounce(
    mobject: Mobject,
    velocity: Sequence[float] = RIGHT * 2.0,
    gravity: Sequence[float] = DOWN * 9.8,
    floor_y: float = -3.2,
    walls_x: tuple[float, float] | None = None,
    restitution: float = 0.78,
    floor_friction: float = 0.985,
) -> dict[str, np.ndarray]:
    """
    Attach a lightweight 2D gravity + elastic bounce physics updater to `mobject`.
    Returns a mutable state dict `{"velocity": np.ndarray}`.
    """
    vel = np.asarray(velocity, dtype=float).copy()
    grav = np.asarray(gravity, dtype=float)
    state = {"velocity": vel}
    half_h = mobject.get_height() / 2.0
    half_w = mobject.get_width() / 2.0

    def _updater(mob: Mobject, dt: float) -> None:
        if dt <= 0:
            return
        vel[:] += grav * dt
        pos = mob.get_center() + vel * dt
        min_y = floor_y + half_h
        if pos[1] < min_y:
            pos[1] = min_y
            if vel[1] < 0:
                vel[1] = -vel[1] * restitution
                vel[0] *= floor_friction
        if walls_x is not None:
            left_x, right_x = walls_x
            if pos[0] - half_w < left_x:
                pos[0] = left_x + half_w
                vel[0] = abs(vel[0]) * restitution
            elif pos[0] + half_w > right_x:
                pos[0] = right_x - half_w
                vel[0] = -abs(vel[0]) * restitution
        mob.move_to(pos)

    mobject._gravity_updater = _updater
    mobject.add_updater(_updater)
    return state
