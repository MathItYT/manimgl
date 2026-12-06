"""
Built-in UI motion presets: a library of `@keyframes` every stylesheet can name.

    self.play(ui_animate(card, "pop-in"))
    self.play(ui_animate(list_box, "fade-up", stagger=0.06))   # each child in turn
    self.play(ui_animate(badge, "pulse", iterations=3))

or straight from CSS, since stylesheets fall back to these names:

    .toast { animation: slide-in-right .5s ease-out-back both; }

Each preset has a sensible default duration, easing and fill mode (see `PRESETS`).
"""
from __future__ import annotations

from typing import Any, TYPE_CHECKING

from manimlib.css.parser import Keyframes, parse_stylesheet

if TYPE_CHECKING:
    from manimlib.animation.animation import Animation
    from manimlib.mobject.mobject import Mobject


# name: (keyframes body, duration, easing, fill mode, category, description)
PRESETS: dict[str, tuple[str, float, str, str, str, str]] = {
    # --- Entrances ---
    "fade-in": ("from { opacity: 0 }", 0.4, "ease-out", "both", "Enter", "Fade in"),
    "fade-up": ("from { opacity: 0; transform: translateY(24px) }", 0.55, "ease-out-quint", "both", "Enter", "Fade in rising from below"),
    "fade-down": ("from { opacity: 0; transform: translateY(-24px) }", 0.55, "ease-out-quint", "both", "Enter", "Fade in dropping from above"),
    "fade-left": ("from { opacity: 0; transform: translateX(32px) }", 0.55, "ease-out-quint", "both", "Enter", "Fade in from the right"),
    "fade-right": ("from { opacity: 0; transform: translateX(-32px) }", 0.55, "ease-out-quint", "both", "Enter", "Fade in from the left"),
    "slide-in-left": ("from { transform: translateX(-120%) }", 0.6, "ease-out-expo", "both", "Enter", "Slide in from the left"),
    "slide-in-right": ("from { transform: translateX(120%) }", 0.6, "ease-out-expo", "both", "Enter", "Slide in from the right"),
    "slide-in-up": ("from { transform: translateY(120%) }", 0.6, "ease-out-expo", "both", "Enter", "Slide in from below"),
    "slide-in-down": ("from { transform: translateY(-120%) }", 0.6, "ease-out-expo", "both", "Enter", "Slide in from above"),
    "scale-in": ("from { opacity: 0; transform: scale(.85) }", 0.45, "ease-out-quint", "both", "Enter", "Grow in"),
    "pop-in": ("0% { opacity: 0; transform: scale(.5) } 70% { opacity: 1; transform: scale(1.08) } 100% { transform: scale(1) }", 0.5, "ease-out", "both", "Enter", "Pop in with overshoot"),
    "zoom-in": ("from { opacity: 0; transform: scale(1.6) }", 0.5, "ease-out-expo", "both", "Enter", "Zoom in from large"),
    "blur-in": ("from { opacity: 0; filter: blur(16px); transform: scale(1.04) }", 0.6, "ease-out", "both", "Enter", "Focus in from a blur"),
    "rotate-in": ("from { opacity: 0; transform: rotate(-12deg) scale(.9) }", 0.55, "ease-out-back", "both", "Enter", "Swing in"),
    "drop-in": ("0% { opacity: 0; transform: translateY(-80px) } 60% { opacity: 1; transform: translateY(8px) } 80% { transform: translateY(-3px) } 100% { transform: translateY(0) }", 0.7, "ease-out", "both", "Enter", "Drop in and settle"),
    "unfold": ("from { opacity: 0; transform: scaleY(0) }", 0.45, "ease-out-quint", "both", "Enter", "Unfold vertically"),
    # --- Exits ---
    "fade-out": ("to { opacity: 0 }", 0.35, "ease-in", "both", "Exit", "Fade out"),
    "fade-out-down": ("to { opacity: 0; transform: translateY(24px) }", 0.4, "ease-in", "both", "Exit", "Fade out sinking"),
    "fade-out-up": ("to { opacity: 0; transform: translateY(-24px) }", 0.4, "ease-in", "both", "Exit", "Fade out rising"),
    "scale-out": ("to { opacity: 0; transform: scale(.85) }", 0.35, "ease-in", "both", "Exit", "Shrink out"),
    "slide-out-left": ("to { transform: translateX(-120%) }", 0.5, "ease-in-out-expo", "both", "Exit", "Slide out to the left"),
    "slide-out-right": ("to { transform: translateX(120%) }", 0.5, "ease-in-out-expo", "both", "Exit", "Slide out to the right"),
    "blur-out": ("to { opacity: 0; filter: blur(16px) }", 0.5, "ease-in", "both", "Exit", "Dissolve into a blur"),
    # --- Attention ---
    "pulse": ("0%, 100% { transform: scale(1) } 50% { transform: scale(1.06) }", 0.8, "ease-in-out", "none", "Attention", "Gentle pulse"),
    "heartbeat": ("0%, 28%, 70% { transform: scale(1) } 14%, 42% { transform: scale(1.15) }", 1.2, "ease-in-out", "none", "Attention", "Double beat"),
    "shake": ("0%, 100% { transform: translateX(0) } 15%, 45%, 75% { transform: translateX(-10px) } 30%, 60%, 90% { transform: translateX(10px) }", 0.5, "ease-in-out", "none", "Attention", "Shake side to side (error)"),
    "wiggle": ("0%, 100% { transform: rotate(0deg) } 20% { transform: rotate(-8deg) } 40% { transform: rotate(7deg) } 60% { transform: rotate(-5deg) } 80% { transform: rotate(3deg) }", 0.6, "ease-in-out", "none", "Attention", "Wiggle"),
    "bounce": ("0%, 100% { transform: translateY(0) } 40% { transform: translateY(-24px) } 60% { transform: translateY(-12px) } 80% { transform: translateY(-4px) }", 0.8, "ease-out", "none", "Attention", "Bounce in place"),
    "jello": ("0%, 100% { transform: skewX(0deg) } 30% { transform: skewX(-12deg) } 50% { transform: skewX(8deg) } 70% { transform: skewX(-4deg) } 85% { transform: skewX(2deg) }", 0.8, "ease-in-out", "none", "Attention", "Jello wobble"),
    "rubber-band": ("0%, 100% { transform: scale(1, 1) } 30% { transform: scale(1.25, .75) } 45% { transform: scale(.8, 1.2) } 60% { transform: scale(1.1, .9) } 75% { transform: scale(.97, 1.03) }", 0.8, "ease-in-out", "none", "Attention", "Rubber band stretch"),
    "tada": ("0%, 100% { transform: scale(1) rotate(0deg) } 10%, 20% { transform: scale(.9) rotate(-3deg) } 30%, 50%, 70%, 90% { transform: scale(1.1) rotate(3deg) } 40%, 60%, 80% { transform: scale(1.1) rotate(-3deg) }", 1.0, "ease-in-out", "none", "Attention", "Celebrate"),
    "ping": ("0% { opacity: 1; transform: scale(1) } 100% { opacity: 0; transform: scale(1.8) }", 0.9, "ease-out", "none", "Attention", "Ping outwards and fade"),
    "glow-pulse": ("0%, 100% { box-shadow: 0 0 0px rgba(99, 102, 241, 0) } 50% { box-shadow: 0 0 28px rgba(99, 102, 241, .9) }", 1.4, "ease-in-out", "none", "Attention", "Pulsing glow"),
    "press": ("0%, 100% { transform: scale(1) } 40% { transform: scale(.94) }", 0.25, "ease-out", "none", "Attention", "Button press"),
    "nudge-right": ("0%, 100% { transform: translateX(0) } 50% { transform: translateX(8px) }", 0.6, "ease-in-out", "none", "Attention", "Nudge right (call to action)"),
    # --- Loops ---
    "spin": ("from { transform: rotate(0deg) } to { transform: rotate(360deg) }", 1.0, "linear", "none", "Loop", "Spin (loading)"),
    "float": ("0%, 100% { transform: translateY(0) } 50% { transform: translateY(-10px) }", 2.4, "ease-in-out", "none", "Loop", "Float up and down"),
    "breathe": ("0%, 100% { opacity: .55; transform: scale(.98) } 50% { opacity: 1; transform: scale(1) }", 2.0, "ease-in-out", "none", "Loop", "Breathe (idle)"),
    "skeleton": ("0%, 100% { opacity: .45 } 50% { opacity: 1 }", 1.2, "ease-in-out", "none", "Loop", "Skeleton loading pulse"),
    "blink": ("0%, 49% { opacity: 1 } 50%, 100% { opacity: 0 }", 1.0, "linear", "none", "Loop", "Blink (cursor)"),
    "sway": ("0%, 100% { transform: rotate(-3deg) } 50% { transform: rotate(3deg) }", 2.0, "ease-in-out", "none", "Loop", "Sway"),
}

_CACHE: dict[str, Keyframes] = {}


def get_preset_keyframes(name: str) -> Keyframes | None:
    """The built-in `@keyframes` of that name, or None."""
    if name in _CACHE:
        return _CACHE[name]
    entry = PRESETS.get(name)
    if entry is None:
        return None
    store: dict[str, Keyframes] = {}
    parse_stylesheet(f"@keyframes {name} {{ {entry[0]} }}", store)
    kf = store.get(name)
    if kf is not None:
        _CACHE[name] = kf
    return kf


def preset_css() -> str:
    """Every preset as a CSS string of `@keyframes` (to read or to copy into a sheet)."""
    return "\n".join(f"@keyframes {n} {{ {body} }}" for n, (body, *_rest) in PRESETS.items())


def list_presets() -> list[dict[str, Any]]:
    """Name, category, description and default timing of every preset (for editors)."""
    return [
        {"name": n, "duration": d, "easing": e, "fill": f, "category": c, "description": desc}
        for n, (_, d, e, f, c, desc) in PRESETS.items()
    ]


def ui_animate(
    mob: Mobject,
    preset: str,
    duration: float | None = None,
    easing: str | None = None,
    delay: float = 0.0,
    stagger: float | None = None,
    iterations: float | str | None = None,
    fill_mode: str | None = None,
    reverse_order: bool = False,
    lag_ratio: float | None = None,
    by: str | None = None,
    order: str | None = None,
    **kwargs,
) -> Animation:
    """
    Play a built-in preset (or any `@keyframes` name the bound sheet defines) on `mob`.
    With `stagger` (seconds) or `lag_ratio` (of the duration), it plays on each of `mob`'s
    CSS children in turn instead; with `by="char"`, `"word"` or `"line"`, on each piece of
    a text (see `text_animate`), in `order` (forward, reverse, center, edges, random).
    """
    from manimlib.css.motion import CSSAnimation, animate_children, text_animate
    entry = PRESETS.get(preset)
    d = duration if duration is not None else (entry[1] if entry else 0.5)
    e = easing if easing is not None else (entry[2] if entry else "ease")
    f = fill_mode if fill_mode is not None else (entry[3] if entry else "none")
    if by is not None:
        return text_animate(
            mob, preset, by=by, lag_ratio=lag_ratio, stagger=stagger, duration=d, easing=e,
            delay=delay, order=order or ("reverse" if reverse_order else "forward"), fill_mode=f, **kwargs,
        )
    if stagger is None and lag_ratio is not None:
        stagger = float(lag_ratio) * float(d)
    if stagger is not None:
        return animate_children(
            mob, preset, stagger=stagger, duration=d, easing=e, fill_mode=f,
            reverse=reverse_order, delay=delay, iterations=iterations, **kwargs,
        )
    return CSSAnimation(mob, preset, duration=d, easing=e, delay=delay, iterations=iterations, fill_mode=f, **kwargs)
