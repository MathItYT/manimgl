"""
Ready-made UI components on top of the layout boxes and the CSS engine: `Button`, `Badge`,
`Toggle`, `ProgressBar`, `Toast` and `Avatar`.

Each one is a `LayoutBox` that looks right with no stylesheet at all, and carries CSS
classes (`btn btn-primary`, `badge`, `toggle on`, `progress`, `toast toast-success`,
`avatar`) so a stylesheet can restyle it. `UI_CSS` adds hover, press and focus states and
transitions for all of them:

    app = VStack(Button("Save"), Toggle(on=True), ProgressBar(0.4))
    apply_css(app, UI_CSS + my_css)
    self.play(app[1].toggle())                      # knob slides, track recolors
    self.play(app[2].value.animate_to(0.9))         # the bar fills
    self.play(Toast("Saved", kind="success").show())

Labels are a string or any mobject. In the browser, build components with
`await Button.create("Save")` (the editor and the browser runner do that for you).
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'UI Components'

import sys
from typing import Any, Literal, Sequence

from datacut.layout.containers import HStack, LayoutBox, VStack, ZStack
from datacut.mobject.mobject import Mobject
from datacut.reactive.signals import Computed, State

ButtonVariant = Literal["primary", "secondary", "ghost", "outline", "danger", "success"]
ComponentSize = Literal["sm", "md", "lg"]
ToastKind = Literal["info", "success", "warning", "error"]

_BUTTON_COLORS: dict[str, tuple[str, str, str]] = {
    # variant: (background, text, border)
    "primary": ("#6366f1", "#ffffff", "rgba(255, 255, 255, 0.0)"),
    "secondary": ("#1e293b", "#e2e8f0", "rgba(255, 255, 255, 0.12)"),
    "ghost": ("rgba(255, 255, 255, 0.0)", "#c7d2fe", "rgba(255, 255, 255, 0.0)"),
    "outline": ("rgba(255, 255, 255, 0.0)", "#e2e8f0", "rgba(226, 232, 240, 0.45)"),
    "danger": ("#ef4444", "#ffffff", "rgba(255, 255, 255, 0.0)"),
    "success": ("#22c55e", "#052e16", "rgba(255, 255, 255, 0.0)"),
}
_SIZES: dict[str, tuple[float, str, str]] = {
    # size: (font size, padding, radius)
    "sm": (14.08, "8px 16px", "9px"),
    "md": (18.75, "13px 26px", "12px"),
    "lg": (33.33, "18px 36px", "16px"),
}
_TOAST_ACCENTS = {"info": "#38bdf8", "success": "#22c55e", "warning": "#f59e0b", "error": "#ef4444"}
_AVATAR_COLORS = ["#6366f1", "#ec4899", "#14b8a6", "#f59e0b", "#8b5cf6", "#0ea5e9", "#ef4444", "#22c55e"]

UI_CSS = """
.btn { transition: transform .18s ease-out-back, box-shadow .2s ease, background .2s ease, opacity .2s; }
.btn:hover { transform: translateY(-2px); box-shadow: 0 10px 24px rgba(0, 0, 0, .35); }
.btn:active { transform: scale(.96); box-shadow: 0 2px 6px rgba(0, 0, 0, .3); }
.btn-primary:hover { background: #818cf8; }
.btn-primary:hover, .btn-primary:focus { box-shadow: 0 10px 28px rgba(99, 102, 241, .55); }
.btn-secondary:hover { background: #273449; }
.btn-ghost:hover { background: rgba(199, 210, 254, .1); }
.btn-outline:hover { border-color: #e2e8f0; }
.btn-danger:hover { background: #f87171; box-shadow: 0 10px 28px rgba(239, 68, 68, .5); }
.btn-success:hover { background: #4ade80; }
.btn:disabled, .btn.disabled { opacity: .45; transform: none; box-shadow: none; }
.badge { transition: background .25s, transform .2s ease-out-back; }
.toggle { transition: background .25s ease, box-shadow .25s ease; }
.toggle:hover { box-shadow: 0 0 0 6px rgba(99, 102, 241, .18); }
.toggle-knob { transition: transform .2s ease-out-back; }
.toggle:active .toggle-knob { transform: scale(.88); }
.progress-fill { transition: background .3s; }
.toast { transition: transform .25s ease-out-back, box-shadow .25s; }
.toast:hover { transform: translateY(-3px); box-shadow: 0 22px 48px rgba(0, 0, 0, .55); }
.avatar { transition: transform .2s ease-out-back, box-shadow .2s; }
.avatar:hover { transform: scale(1.08); box-shadow: 0 0 0 4px rgba(99, 102, 241, .5); }
"""


def _is_browser() -> bool:
    return sys.platform == "emscripten"


def _make_text(text: str, font_size: float, color: str, weight: str = "NORMAL") -> Mobject:
    from datacut.mobject.svg.text_mobject import Text
    return Text(text, font_size=font_size, weight=weight, _linear_font_size=True).set_fill(color, 1.0).set_stroke(width=0)


async def _make_text_async(text: str, font_size: float, color: str, weight: str = "NORMAL") -> Mobject:
    import inspect
    from datacut.mobject.svg.text_mobject import Text
    mob = Text.create(text, font_size=font_size, weight=weight, _linear_font_size=True)
    if inspect.isawaitable(mob):
        mob = await mob
    return mob.set_fill(color, 1.0).set_stroke(width=0)


def _label(label: str | Mobject | None, font_size: float, color: str, weight: str = "NORMAL") -> Mobject | None:
    if label is None or isinstance(label, Mobject):
        return label
    return _make_text(str(label), font_size, color, weight)


def _classes(*names: str | Sequence[str] | None) -> list[str]:
    out: list[str] = []
    for n in names:
        if not n:
            continue
        out.extend(n.split() if isinstance(n, str) else list(n))
    return out


class Button(HStack):
    """
    A clickable-looking button: a label (and an optional icon) on a rounded, filled box.
    `variant` picks the colors, `size` the scale. With `UI_CSS` bound it lifts on hover and
    presses down when clicked; `press()` plays that press as an animation.
    """

    def __init__(
        self,
        label: str | Mobject = "Button",
        variant: ButtonVariant = "primary",
        size: ComponentSize = "md",
        icon: Mobject | None = None,
        disabled: bool = False,
        css_class: str | Sequence[str] | None = None,
        **kwargs,
    ):
        bg, fg, border = _BUTTON_COLORS.get(variant, _BUTTON_COLORS["primary"])
        font, padding, radius = _SIZES.get(size, _SIZES["md"])
        self.variant = variant
        self.size = size
        self.label = _label(label, font, fg, "MEDIUM")
        self.icon = icon
        children = [m for m in (icon, self.label) if m is not None]
        kwargs.setdefault("padding", padding)
        kwargs.setdefault("gap", "10px")
        kwargs.setdefault("border_radius", radius)
        kwargs.setdefault("background", bg)
        kwargs.setdefault("border_color", border)
        kwargs.setdefault("border_width", "2px" if variant in ("secondary", "outline") else 0.0)
        kwargs.setdefault("opacity", 0.45 if disabled else 1.0)
        super().__init__(
            *children,
            css_class=_classes("btn", f"btn-{variant}", f"btn-{size}", "disabled" if disabled else None, css_class),
            **kwargs,
        )

    @classmethod
    async def create(cls, label: str | Mobject = "Button", variant: ButtonVariant = "primary",
                     size: ComponentSize = "md", **kwargs) -> "Button":
        if isinstance(label, str) and _is_browser():
            fg = _BUTTON_COLORS.get(variant, _BUTTON_COLORS["primary"])[1]
            label = await _make_text_async(label, _SIZES.get(size, _SIZES["md"])[0], fg, "MEDIUM")
        return cls(label, variant=variant, size=size, **kwargs)

    def press(self, **kwargs):
        """The press animation (scale down and back)."""
        from datacut.css.presets import ui_animate
        return ui_animate(self, "press", **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2" y="7" width="20" height="10" rx="3" fill="#6366f1"/>'
        '<rect x="7" y="11" width="10" height="2" rx="1" fill="#ffffff"/>'
        '</svg>'
    )


class Badge(HStack):
    """A small pill-shaped label, e.g. a status or a count."""

    def __init__(
        self,
        label: str | Mobject = "New",
        color: str = "#6366f1",
        text_color: str = "#ffffff",
        font_size: float = 14.08,
        css_class: str | Sequence[str] | None = None,
        **kwargs,
    ):
        self.label = _label(label, font_size, text_color, "BOLD")
        kwargs.setdefault("padding", "6px 14px")
        kwargs.setdefault("border_radius", "999px")
        kwargs.setdefault("background", color)
        super().__init__(self.label, css_class=_classes("badge", css_class), **kwargs)

    @classmethod
    async def create(cls, label: str | Mobject = "New", text_color: str = "#ffffff",
                     font_size: float = 14.08, **kwargs) -> "Badge":
        if isinstance(label, str) and _is_browser():
            label = await _make_text_async(label, font_size, text_color, "BOLD")
        return cls(label, text_color=text_color, font_size=font_size, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="3" y="8" width="18" height="8" rx="4" fill="#6366f1"/>'
        '<rect x="8" y="11" width="8" height="2" rx="1" fill="#ffffff"/>'
        '</svg>'
    )


class Toggle(HStack):
    """
    An on/off switch: a knob in a rounded track. `toggle()` (or `set_on(..., animate=True)`)
    returns the animation of the knob sliding over and the track recoloring.
    """

    def __init__(
        self,
        on: bool = False,
        width: float = 1.1,
        height: float = 0.6,
        on_color: str = "#6366f1",
        off_color: str = "#334155",
        knob_color: str = "#ffffff",
        css_class: str | Sequence[str] | None = None,
        **kwargs,
    ):
        self.on_color = on_color
        self.off_color = off_color
        pad = height * 0.12
        knob_d = height - 2 * pad
        self.knob = LayoutBox(
            width=knob_d, height=knob_d, border_radius="50%", background=knob_color,
            box_shadow="0 2px 6px rgba(0, 0, 0, .35)", css_class="toggle-knob",
        )
        self.on = bool(on)
        kwargs.setdefault("padding", pad)
        kwargs.setdefault("border_radius", "999px")
        super().__init__(
            self.knob,
            width=width, height=height,
            justify_content="flex-end" if self.on else "flex-start",
            background=on_color if self.on else off_color,
            css_class=_classes("toggle", "on" if self.on else None, css_class),
            **kwargs,
        )

    def _apply_on(self, on: bool) -> None:
        from datacut.css.engine import toggle_class
        self.on = bool(on)
        self._prop_defaults["justify_content"] = "flex-end" if self.on else "flex-start"
        self._prop_defaults["background"] = self.on_color if self.on else self.off_color
        self.props.justify_content = self._prop_defaults["justify_content"]
        if "background" not in self._css_set_props:
            self.props.background = self._prop_defaults["background"]
        toggle_class(self, "on", force=self.on)

    def set_on(self, on: bool = True, animate: bool = False, duration: float = 0.3, **kwargs):
        """Switch on or off; with `animate`, returns the animation of it instead."""
        if not animate:
            self._apply_on(on)
            return self
        from datacut.css.motion import LayoutTransition
        kwargs.setdefault("easing", "ease-out-back")
        return LayoutTransition(self, lambda: self._apply_on(on), duration=duration, **kwargs)

    def toggle(self, duration: float = 0.3, **kwargs):
        """The animation of flipping the switch."""
        return self.set_on(not self.on, animate=True, duration=duration, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2" y="7" width="20" height="10" rx="5" fill="#6366f1"/>'
        '<circle cx="17" cy="12" r="3.6" fill="#ffffff"/>'
        '</svg>'
    )


class ProgressBar(HStack):
    """
    A horizontal bar filled to `value` (0 to 1). `value` is a reactive `State`, so
    `self.play(bar.value.animate_to(0.8))` fills it smoothly, and anything bound to it follows.
    """

    def __init__(
        self,
        value: float | State = 0.5,
        width: float = 4.0,
        height: float = 0.22,
        color: str = "#6366f1",
        track_color: str = "#1e293b",
        css_class: str | Sequence[str] | None = None,
        **kwargs,
    ):
        self.value: State = value if isinstance(value, State) else State(float(value), name="progress")
        self.bar_width = float(width)
        self.fill = LayoutBox(
            width=Computed(lambda: max(min(float(self.value.get()), 1.0), 0.0) * self.bar_width),
            height=height, border_radius="999px", background=color, css_class="progress-fill",
        )
        kwargs.setdefault("border_radius", "999px")
        kwargs.setdefault("background", track_color)
        super().__init__(
            self.fill, width=width, height=height, justify_content="flex-start", gap=0,
            overflow="hidden", css_class=_classes("progress", css_class), **kwargs,
        )

    def set_value(self, value: float) -> "ProgressBar":
        self.value.set(float(value))
        return self

    def animate_value(self, value: float, run_time: float = 1.0, **kwargs):
        """The animation of the bar filling (or emptying) to `value`."""
        return self.value.animate_to(float(value), run_time=run_time, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2" y="10" width="20" height="4" rx="2" fill="#1e293b"/>'
        '<rect x="2" y="10" width="13" height="4" rx="2" fill="#6366f1"/>'
        '</svg>'
    )


class Toast(HStack):
    """
    A notification card: an accent stripe colored by `kind`, a title and a message.
    `show()` slides it in, `dismiss()` fades it out.
    """

    def __init__(
        self,
        message: str | Mobject = "Changes saved",
        title: str | Mobject | None = None,
        kind: ToastKind = "info",
        css_class: str | Sequence[str] | None = None,
        **kwargs,
    ):
        accent = _TOAST_ACCENTS.get(kind, _TOAST_ACCENTS["info"])
        self.kind = kind
        self.title = _label(title, 21.33, "#f8fafc", "BOLD")
        self.message = _label(message, 14.08, "#cbd5e1")
        self.stripe = LayoutBox(width="6px", border_radius="3px", background=accent,
                                align_self="stretch", css_class="toast-accent")
        texts = [m for m in (self.title, self.message) if m is not None]
        self.body = VStack(*texts, gap="6px", align_items="flex-start", css_class="toast-body")
        kwargs.setdefault("padding", "18px 26px 18px 18px")
        kwargs.setdefault("gap", "18px")
        kwargs.setdefault("border_radius", "14px")
        kwargs.setdefault("background", "#111827")
        kwargs.setdefault("border_color", "rgba(255, 255, 255, 0.08)")
        kwargs.setdefault("border_width", "1px")
        kwargs.setdefault("box_shadow", "0 16px 40px rgba(0, 0, 0, .5)")
        kwargs.setdefault("align_items", "stretch")
        super().__init__(self.stripe, self.body, css_class=_classes("toast", f"toast-{kind}", css_class), **kwargs)

    @classmethod
    async def create(cls, message: str | Mobject = "Changes saved", title: str | Mobject | None = None,
                     **kwargs) -> "Toast":
        if _is_browser():
            if isinstance(message, str):
                message = await _make_text_async(message, 26, "#cbd5e1")
            if isinstance(title, str):
                title = await _make_text_async(title, 32, "#f8fafc", "BOLD")
        return cls(message, title=title, **kwargs)

    def show(self, preset: str = "slide-in-right", **kwargs):
        from datacut.css.presets import ui_animate
        return ui_animate(self, preset, **kwargs)

    def dismiss(self, preset: str = "fade-out-up", **kwargs):
        from datacut.css.presets import ui_animate
        return ui_animate(self, preset, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="1.5" y="7" width="21" height="10" rx="3" fill="#1E293B" stroke="#475569" stroke-width="0.8"/>'
        '<circle cx="6" cy="12" r="2" fill="#4ADE80"/>'
        '<path d="M10 10.3H19M10 13.7H16" stroke="#E2E8F0" stroke-width="1.3" stroke-linecap="round"/>'
        '</svg>'
    )


class Avatar(ZStack):
    """
    A round avatar showing initials (or any mobject, e.g. an image), with an optional
    status dot. With no `color`, one is picked from the name.
    """

    def __init__(
        self,
        name: str | Mobject = "Ada Lovelace",
        size: float = 0.9,
        color: str | None = None,
        status: str | None = None,
        css_class: str | Sequence[str] | None = None,
        **kwargs,
    ):
        if isinstance(name, str):
            initials = "".join(w[0] for w in name.split()[:2]).upper() or "?"
            color = color or _AVATAR_COLORS[sum(map(ord, name)) % len(_AVATAR_COLORS)]
            content: Mobject | None = _make_text(initials, 24.08 * size / 0.9, "#ffffff", "BOLD")
        else:
            content = name
        self.content = content
        border_radius = kwargs.setdefault("border_radius", "50%")
        kwargs.setdefault("background", color or "#6366f1")
        children: list[Mobject] = []
        self.clip_box: ZStack | None = None
        if content is not None:
            self.clip_box = ZStack(
                content,
                width=size,
                height=size,
                border_radius=border_radius,
                overflow="hidden",
            )
            children.append(self.clip_box)
        self.status_dot: LayoutBox | None = None
        if status:
            d = size * 0.28
            self.status_dot = LayoutBox(
                width=d, height=d, border_radius="50%", background=status,
                border_color="#0f172a", border_width="3px", css_class="avatar-status",
                style={"position": "absolute", "right": "0px", "bottom": "0px"},
            )
            children.append(self.status_dot)
        super().__init__(*children, width=size, height=size, css_class=_classes("avatar", css_class), **kwargs)

    @classmethod
    async def create(cls, name: str | Mobject = "Ada Lovelace", size: float = 0.9,
                     color: str | None = None, **kwargs) -> "Avatar":
        if isinstance(name, str) and _is_browser():
            initials = "".join(w[0] for w in name.split()[:2]).upper() or "?"
            color = color or _AVATAR_COLORS[sum(map(ord, name)) % len(_AVATAR_COLORS)]
            name = await _make_text_async(initials, 34 * size / 0.9, "#ffffff", "BOLD")
        return cls(name, size=size, color=color, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="12" cy="12" r="9" fill="#6366f1"/>'
        '<rect x="8.5" y="10.8" width="7" height="2.4" rx="1.2" fill="#ffffff"/>'
        '<circle cx="18.5" cy="18" r="2.6" fill="#22c55e" stroke="#0f172a" stroke-width="1"/>'
        '</svg>'
    )
