"""
Aspect-ratio presets (16:9, 9:16 vertical, 1:1 square, 4:5, 21:9) and preview-only
safe-zone overlays for YouTube Shorts, TikTok, Instagram Reels, and broadcast title-safe.

    Shift + G        toggle safe-zone guides in the interactive preview window

Safe-zone overlays are drawn strictly in preview mode and are never written to
exported videos or images.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

# Nothing from datacut.constants at import: this module is read while the configuration is
# being made, see datacut.config.update_camera_config, which constants depends on

if TYPE_CHECKING:
    from datacut.scene.scene import Scene


# Canonical aspect ratios (width, height) and default 1080p-tier resolutions
ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "landscape": (1920, 1080),
    "9:16": (1080, 1920),
    "vertical": (1080, 1920),
    "shorts": (1080, 1920),
    "reels": (1080, 1920),
    "tiktok": (1080, 1920),
    "1:1": (1080, 1080),
    "square": (1080, 1080),
    "4:5": (1080, 1350),
    "portrait": (1080, 1350),
    "21:9": (2560, 1080),
    "cinema": (2560, 1080),
}


@dataclass(frozen=True)
class SafeZoneSpec:
    """Fractional margins (0..1) from each edge that UI chrome occupies."""
    name: str
    top: float
    bottom: float
    left: float
    right: float
    # Optional secondary inner guide (e.g. broadcast title-safe inside action-safe)
    inner_margin: float = 0.0
    accent_color: str = "#FF4D4F"
    safe_color: str = "#52C41A"


SAFE_ZONE_PRESETS: dict[str, SafeZoneSpec] = {
    "youtube_shorts": SafeZoneSpec(
        name="YouTube Shorts",
        top=0.14,
        bottom=0.21,
        left=0.05,
        right=0.17,
        accent_color="#FF4D4F",
        safe_color="#52C41A",
    ),
    "shorts": SafeZoneSpec(
        name="YouTube Shorts",
        top=0.14,
        bottom=0.21,
        left=0.05,
        right=0.17,
        accent_color="#FF4D4F",
        safe_color="#52C41A",
    ),
    "tiktok": SafeZoneSpec(
        name="TikTok",
        top=0.12,
        bottom=0.23,
        left=0.05,
        right=0.19,
        accent_color="#FE2C55",
        safe_color="#25F4EE",
    ),
    "reels": SafeZoneSpec(
        name="Instagram Reels",
        top=0.14,
        bottom=0.22,
        left=0.05,
        right=0.18,
        accent_color="#E1306C",
        safe_color="#52C41A",
    ),
    "instagram_reels": SafeZoneSpec(
        name="Instagram Reels",
        top=0.14,
        bottom=0.22,
        left=0.05,
        right=0.18,
        accent_color="#E1306C",
        safe_color="#52C41A",
    ),
    "title_safe": SafeZoneSpec(
        name="Broadcast Safe",
        top=0.05,
        bottom=0.05,
        left=0.05,
        right=0.05,
        inner_margin=0.05,
        accent_color="#FAAD14",
        safe_color="#52C41A",
    ),
}


def parse_aspect_ratio(aspect: str) -> tuple[float, float]:
    """Parse an aspect preset name or 'W:H' string into (w, h) ratio."""
    key = aspect.strip().lower()
    if key in ASPECT_PRESETS:
        w, h = ASPECT_PRESETS[key]
        return float(w), float(h)
    if ":" in key:
        parts = key.split(":")
        if len(parts) == 2:
            w, h = float(parts[0]), float(parts[1])
            if w > 0 and h > 0:
                return w, h
    raise ValueError(
        f"Unknown aspect ratio '{aspect}'. Use a preset ({', '.join(ASPECT_PRESETS)}) "
        f"or 'W:H' (e.g. '9:16')."
    )


def apply_aspect_preset(
    aspect: str,
    base_resolution: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """
    Compute an even pixel resolution (width, height) for `aspect`.

    If `base_resolution` is provided, preserves its shorter dimension (quality tier,
    e.g. 480 / 720 / 1080 / 2160) so `-l`/`-m`/`--hd`/`--uhd` work naturally with
    `--aspect 9:16`.
    """
    key = aspect.strip().lower()
    if base_resolution is None and key in ASPECT_PRESETS:
        return ASPECT_PRESETS[key]

    rw, rh = parse_aspect_ratio(aspect)
    short_side = min(base_resolution) if base_resolution else 1080
    if rw >= rh:
        h = int(short_side)
        w = int(round(h * (rw / rh)))
    else:
        w = int(short_side)
        h = int(round(w * (rh / rw)))
    # Video encoders (H.264/HEVC) require even dimensions
    w = max(2, w + (w % 2))
    h = max(2, h + (h % 2))
    return (w, h)


def get_safe_zone_bounds(
    preset: str,
    frame_width: float,
    frame_height: float,
) -> dict[str, float]:
    """
    Return the safe-area coordinates in Manim world units for a given frame size:
    `left`, `right`, `top`, `bottom`, `width`, `height`, `center_x`, `center_y`.
    """
    key = preset.strip().lower()
    if key not in SAFE_ZONE_PRESETS:
        raise ValueError(
            f"Unknown safe zone preset '{preset}'. "
            f"Choose from: {', '.join(SAFE_ZONE_PRESETS)}"
        )
    spec = SAFE_ZONE_PRESETS[key]
    half_w = frame_width / 2.0
    half_h = frame_height / 2.0
    left = -half_w + frame_width * spec.left
    right = half_w - frame_width * spec.right
    top = half_h - frame_height * spec.top
    bottom = -half_h + frame_height * spec.bottom
    return {
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "width": max(0.0, right - left),
        "height": max(0.0, top - bottom),
        "center_x": (left + right) / 2.0,
        "center_y": (top + bottom) / 2.0,
    }


class SafeZoneOverlay:
    """
    Preview-only safe-zone guide overlay for `Scene`.

    Never included when `scene.file_writer.write_to_movie` or `save_last_frame` is active.
    """

    def __init__(self, scene: Scene, preset: str | None = None):
        self.scene = scene
        self.preset: str | None = self._normalize_preset(preset)
        self.visible: bool = self.preset is not None
        self._cached_key: tuple[str, float, float] | None = None
        self._cached_mobjects: tuple = ()

    @staticmethod
    def _normalize_preset(preset: str | None) -> str | None:
        if not preset:
            return None
        key = str(preset).strip().lower()
        if key in ("none", "off", "false"):
            return None
        if key not in SAFE_ZONE_PRESETS:
            raise ValueError(
                f"Unknown safe zone preset '{preset}'. "
                f"Available: {', '.join(SAFE_ZONE_PRESETS)}"
            )
        return key

    def set_preset(self, preset: str | None) -> None:
        self.preset = self._normalize_preset(preset)
        self.visible = self.preset is not None
        self._cached_key = None

    def toggle(self) -> bool:
        if self.preset is None:
            # Pick a sensible default based on frame aspect ratio
            fw = self.scene.frame.get_width()
            fh = self.scene.frame.get_height()
            self.preset = "youtube_shorts" if fh > fw else "title_safe"
            self.visible = True
        else:
            self.visible = not self.visible
        return self.visible

    def overlay(self) -> tuple:
        if not self.visible or not self.preset:
            return ()
        fw_obj = getattr(self.scene, "file_writer", None)
        if fw_obj is not None and (
            getattr(fw_obj, "write_to_movie", False)
            or getattr(fw_obj, "save_last_frame", False)
        ):
            return ()

        frame = self.scene.frame
        fw = round(float(frame.get_width()), 4)
        fh = round(float(frame.get_height()), 4)
        cache_key = (self.preset, fw, fh)
        if self._cached_key != cache_key:
            self._cached_mobjects = self._build_guides(self.preset, fw, fh)
            self._cached_key = cache_key
        return self._cached_mobjects

    def _build_guides(self, preset: str, fw: float, fh: float) -> tuple:
        from datacut.mobject.geometry import DashedVMobject, Rectangle
        from datacut.mobject.types.vectorized_mobject import VGroup

        spec = SAFE_ZONE_PRESETS[preset]
        bounds = get_safe_zone_bounds(preset, fw, fh)
        half_w = fw / 2.0
        half_h = fh / 2.0

        guides = VGroup()

        # Semi-transparent danger strips around the edges
        danger_style = dict(
            fill_color=spec.accent_color,
            fill_opacity=0.18,
            stroke_width=0,
        )
        top_h = fh * spec.top
        bot_h = fh * spec.bottom
        left_w = fw * spec.left
        right_w = fw * spec.right
        mid_h = max(0.0, fh - top_h - bot_h)
        mid_y = (-half_h + bot_h + half_h - top_h) / 2.0

        if top_h > 0:
            r = Rectangle(width=fw, height=top_h, **danger_style)
            r.move_to(np.array([0.0, half_h - top_h / 2.0, 0.0]))
            guides.add(r)
        if bot_h > 0:
            r = Rectangle(width=fw, height=bot_h, **danger_style)
            r.move_to(np.array([0.0, -half_h + bot_h / 2.0, 0.0]))
            guides.add(r)
        if left_w > 0 and mid_h > 0:
            r = Rectangle(width=left_w, height=mid_h, **danger_style)
            r.move_to(np.array([-half_w + left_w / 2.0, mid_y, 0.0]))
            guides.add(r)
        if right_w > 0 and mid_h > 0:
            r = Rectangle(width=right_w, height=mid_h, **danger_style)
            r.move_to(np.array([half_w - right_w / 2.0, mid_y, 0.0]))
            guides.add(r)

        # Safe-area dashed border
        safe_rect = Rectangle(
            width=bounds["width"],
            height=bounds["height"],
            fill_opacity=0,
            stroke_color=spec.safe_color,
            stroke_width=2.0,
            stroke_opacity=0.85,
        )
        safe_rect.move_to(np.array([bounds["center_x"], bounds["center_y"], 0.0]))
        guides.add(DashedVMobject(safe_rect, num_dashes=48))

        if spec.inner_margin > 0:
            inner_rect = Rectangle(
                width=max(0.0, fw * (1.0 - 2 * (spec.left + spec.inner_margin))),
                height=max(0.0, fh * (1.0 - 2 * (spec.top + spec.inner_margin))),
                fill_opacity=0,
                stroke_color=spec.accent_color,
                stroke_width=1.5,
                stroke_opacity=0.7,
            )
            guides.add(DashedVMobject(inner_rect, num_dashes=36))

        guides.fix_in_frame()
        return (guides,)


def vertical_camera_framing(
    aspect: str = "9:16",
    safe_zone: str | None = "youtube_shorts",
    fit: str = "safe_zone",
    source_aspect: float = 16.0 / 9.0,
    source_height: float = 8.0,
) -> dict[str, float]:
    """
    Compute camera framing (`frame_width`, `frame_height`, `center_x`, `center_y`, `scale`)
    for rendering a landscape scene in a vertical aspect ratio such as 9:16.

    - `fit="safe_zone"`: zooms out and shifts the camera so the full landscape region
      (`source_height * source_aspect` by `source_height`) sits centered inside the platform's
      safe zone (`youtube_shorts`, `tiktok`, `reels`, ...), avoiding UI chrome.
    - `fit="contain"`: zooms out so the full landscape width fits inside the vertical frame.
    - `fit="crop"`: standard center crop (keeps `frame_height == source_height`).
    """
    if fit not in ("safe_zone", "contain", "crop"):
        raise ValueError(f"fit must be 'safe_zone', 'contain', or 'crop', not {fit!r}")

    rw, rh = parse_aspect_ratio(aspect)
    target_aspect = rw / rh
    base_h = float(source_height)
    base_w = base_h * target_aspect

    if fit == "crop":
        return {
            "frame_width": base_w,
            "frame_height": base_h,
            "center_x": 0.0,
            "center_y": 0.0,
            "scale": 1.0,
        }

    src_w = base_h * float(source_aspect)
    src_h = base_h

    if fit == "contain" or not safe_zone:
        needed_h = max(src_h, src_w / target_aspect)
        needed_w = needed_h * target_aspect
        return {
            "frame_width": needed_w,
            "frame_height": needed_h,
            "center_x": 0.0,
            "center_y": 0.0,
            "scale": needed_h / base_h,
        }

    key = safe_zone.strip().lower()
    if key not in SAFE_ZONE_PRESETS:
        raise ValueError(
            f"Unknown safe zone preset '{safe_zone}'. "
            f"Choose from: {', '.join(SAFE_ZONE_PRESETS)}"
        )
    spec = SAFE_ZONE_PRESETS[key]
    usable_w = max(0.1, 1.0 - spec.left - spec.right)
    usable_h = max(0.1, 1.0 - spec.top - spec.bottom)

    needed_w = src_w / usable_w
    needed_h = max(src_h / usable_h, needed_w / target_aspect)
    needed_w = needed_h * target_aspect

    # Safe zone center relative to frame center is ((left - right)/2 * w, (bottom - top)/2 * h).
    # Moving the camera by the opposite offset puts world (0, 0) at the safe zone's center.
    center_x = -0.5 * (spec.left - spec.right) * needed_w
    center_y = -0.5 * (spec.bottom - spec.top) * needed_h
    return {
        "frame_width": needed_w,
        "frame_height": needed_h,
        "center_x": center_x,
        "center_y": center_y,
        "scale": needed_h / base_h,
    }


def fit_to_safe_zone(
    mobject,
    preset: str = "youtube_shorts",
    frame_width: float | None = None,
    frame_height: float | None = None,
    margin: float = 0.05,
):
    """
    Scale `mobject` down (if wider or taller than the safe area) and move it so it sits
    centered inside `preset`'s safe zone. Never scales a mobject up. Returns `mobject`.
    """
    if frame_width is None or frame_height is None:
        from datacut.constants import FRAME_WIDTH, FRAME_HEIGHT
        frame_width = float(FRAME_WIDTH if frame_width is None else frame_width)
        frame_height = float(FRAME_HEIGHT if frame_height is None else frame_height)

    bounds = get_safe_zone_bounds(preset, frame_width, frame_height)
    pad = max(0.0, float(margin))
    avail_w = max(1e-3, bounds["width"] - 2.0 * pad)
    avail_h = max(1e-3, bounds["height"] - 2.0 * pad)

    w = float(mobject.get_width())
    h = float(mobject.get_height())
    factor = 1.0
    if w > avail_w:
        factor = min(factor, avail_w / w)
    if h > avail_h:
        factor = min(factor, avail_h / h)
    if factor < 1.0:
        mobject.scale(factor)

    mobject.move_to(np.array([bounds["center_x"], bounds["center_y"], float(mobject.get_center()[2])]))
    return mobject
