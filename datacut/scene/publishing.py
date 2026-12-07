"""
What a written movie is published with, beside the movie itself:

- YouTube chapters, `<movie>.chapters.txt`, timestamps ready to paste in a video's
  description, from the chapters the scene names: `self.play(..., name="Intro")`,
  `self.wait(name=...)` or `self.mark_chapter("Results")`.

      00:00 Intro
      00:42 The sample space
      02:10 Events

  YouTube asks that the first starts at 00:00, that there are at least three, and that
  each lasts at least ten seconds: the first is moved to 00:00 (named `intro_name` if the
  scene names nothing there), and the rest is warned about rather than changed.

- Thumbnails, see Scene.thumbnail and the --thumbnail flag: a frame of the scene saved as a
  PNG, cropped and scaled to cover `resolution`, 1280x720 by default.

- Aspect variants, see the --variants flag: the same scene written in several aspect ratios,
  each movie named after its own, `Scene_9x16.mp4` say.
"""
from __future__ import annotations

import math
import re

from datacut.logger import log

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Iterable
    from PIL.Image import Image


# What YouTube asks of chapters before it shows them
YOUTUBE_MIN_CHAPTERS = 3
YOUTUBE_MIN_CHAPTER_SECONDS = 10.0


def format_timestamp(seconds: float, hours: bool | None = None) -> str:
    """
    A time as YouTube reads it in a description: m:ss below ten minutes would do, but mm:ss
    is what it writes itself, and h:mm:ss from an hour on. `hours` forces the hour (or its
    absence) so that every line of one list looks alike.
    """
    total = max(0, int(math.floor(float(seconds) + 1e-6)))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    if hours is None:
        hours = h > 0
    if hours:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def youtube_chapter_list(
    named: Iterable[tuple[float, str]],
    duration: float,
    time_range: tuple[float, float] | None = None,
    intro_name: str = "Intro",
) -> list[tuple[float, float, str]]:
    """
    (start, end, name) of every named chapter, as the written movie has them: offset by a
    --time_range cut, those past the end dropped, those starting together merged (the last
    name wins), and the first moved to 0, or `intro_name` put there before it.
    """
    offset, limit = 0.0, float(duration)
    if time_range is not None:
        offset = float(time_range[0])
        end = float(time_range[1])
        limit = min(float(duration), end if end >= 0 else float(duration)) - offset
    starts: list[tuple[float, str]] = []
    for time, name in sorted(named, key=lambda tn: tn[0]):
        t = float(time) - offset
        if t >= limit - 1e-6:
            continue
        name = " ".join(str(name).split())
        if t <= 1e-6:
            # Everything before the cut is the cut's first chapter, under the latest name
            starts = [(0.0, name)]
        elif starts and abs(starts[-1][0] - t) < 1e-6:
            starts[-1] = (t, name)
        else:
            starts.append((t, name))
    if not starts:
        return []
    if starts[0][0] > 1e-6:
        starts.insert(0, (0.0, intro_name))
    ends = [t for t, _ in starts[1:]] + [limit]
    return [(t, e, n) for (t, n), e in zip(starts, ends) if e - t > 1e-6]


def youtube_chapter_problems(chapters: list[tuple[float, float, str]]) -> list[str]:
    """Why YouTube would not show these as chapters, none if it would"""
    problems = []
    if len(chapters) < YOUTUBE_MIN_CHAPTERS:
        problems.append(f"YouTube shows chapters only when there are at least {YOUTUBE_MIN_CHAPTERS}")
    short = [name for start, end, name in chapters if end - start < YOUTUBE_MIN_CHAPTER_SECONDS]
    if short:
        problems.append(
            f"YouTube needs every chapter to last {YOUTUBE_MIN_CHAPTER_SECONDS:g}s or more: "
            + ", ".join(repr(n) for n in short)
        )
    return problems


def youtube_chapters_text(chapters: list[tuple[float, float, str]]) -> str:
    """The lines to paste in a YouTube description, one chapter each"""
    if not chapters:
        return ""
    hours = chapters[-1][0] >= 3600
    return "\n".join(f"{format_timestamp(start, hours)} {name}" for start, _, name in chapters) + "\n"


# ---------------------------------------------------------------------------
# Thumbnails
# ---------------------------------------------------------------------------

def parse_resolution(value) -> tuple[int, int]:
    """(w, h) from a tuple, "1280x720" or "1280,720" """
    if isinstance(value, str):
        parts = re.split(r"[x,X ]+", value.strip().strip("()"))
        value = tuple(int(float(p)) for p in parts if p)
    w, h = (int(v) for v in value)
    if w <= 0 or h <= 0:
        raise ValueError(f"A resolution is two positive sizes, not {value!r}")
    return (w, h)


def cover_resize(image: Image, resolution: tuple[int, int]) -> Image:
    """The image scaled to cover `resolution`, and its overflow cropped evenly off both sides"""
    from PIL import Image as PILImage
    w, h = resolution
    iw, ih = image.size
    if (iw, ih) == (w, h):
        return image
    scale = max(w / iw, h / ih)
    nw, nh = max(w, round(iw * scale)), max(h, round(ih * scale))
    resized = image.resize((nw, nh), PILImage.LANCZOS)
    left, top = (nw - w) // 2, (nh - h) // 2
    return resized.crop((left, top, left + w, top + h))


def thumbnail_file_suffix(name: str | None) -> str:
    """`_thumbnail` or `_thumbnail_<name>`, made fit to name a file with"""
    if not name:
        return "_thumbnail"
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", str(name)).strip().rstrip(".")
    clean = re.sub(r"\s+", "_", clean)[:60]
    return f"_thumbnail_{clean}" if clean else "_thumbnail"


def parse_thumbnail_target(text: str | float | None) -> float | str | None:
    """--thumbnail's value: seconds ("12.5", "1:05", "1:02:03") or else a chapter's name"""
    if text is None or text == "":
        return None
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip()
    try:
        return float(s)
    except ValueError:
        pass
    if re.fullmatch(r"\d+(:\d{1,2}){1,2}(\.\d+)?", s):
        seconds = 0.0
        for part in s.split(":"):
            seconds = seconds * 60 + float(part)
        return seconds
    return s


# ---------------------------------------------------------------------------
# Aspect variants
# ---------------------------------------------------------------------------

def parse_variants(text: str | Iterable[str] | None) -> list[str]:
    """--variants' aspect ratios, "16:9,9:16" or a list, each once and in order"""
    if not text:
        return []
    items = text.split(",") if isinstance(text, str) else list(text)
    seen, out = set(), []
    for item in items:
        item = str(item).strip()
        if item and item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out


def variant_suffix(aspect: str) -> str:
    """What a variant's file name ends in: `_9x16` for 9:16, `_shorts` for shorts"""
    return "_" + re.sub(r"[^0-9A-Za-z]+", "x", aspect.strip()).strip("x")


def warn_youtube_problems(chapters: list[tuple[float, float, str]]) -> None:
    for problem in youtube_chapter_problems(chapters):
        log.warning(f"Chapters: {problem}")


# ---------------------------------------------------------------------------
# Vertical export (Shorts / Reels / TikTok)
# ---------------------------------------------------------------------------

from dataclasses import dataclass


@dataclass(frozen=True)
class VerticalExportResult:
    """Files written by `export_vertical`."""
    movie_path: str
    chapters_path: str | None
    thumbnail_path: str | None
    resolution: tuple[int, int]
    aspect: str
    platform: str | None
    fit: str


def export_vertical(
    scene_cls: type,
    *,
    aspect: str = "9:16",
    platform: str | None = "youtube_shorts",
    fit: str = "safe_zone",
    resolution: tuple[int, int] | str | None = None,
    fps: int | None = None,
    output_dir: str | None = None,
    file_name: str | None = None,
    chapters: bool = True,
    thumbnail: bool = True,
    thumbnail_at: float | str | None = None,
    thumbnail_resolution: tuple[int, int] | str | None = None,
    quality: str | None = None,
    scene_kwargs: dict | None = None,
) -> VerticalExportResult:
    """
    Render `scene_cls` to a vertical video (9:16 by default) for YouTube Shorts, TikTok, or
    Instagram Reels, reframing the camera to respect `platform`'s safe zones and writing
    YouTube chapters (`.chapters.txt`) and a vertical PNG thumbnail in the same pass.

    - `fit="safe_zone"` (default): zooms out and offsets the camera so a 16:9 scene fits
      centered inside `platform`'s safe zone (clear of top/bottom/right UI overlays).
    - `fit="contain"`: zooms out so the full 16:9 width fits inside the vertical frame.
    - `fit="crop"`: standard 9:16 center crop (ideal for scenes built natively for 9:16).
    """
    import os
    import numpy as np
    from datacut.scene.safe_zones import apply_aspect_preset, vertical_camera_framing

    res = parse_resolution(resolution) if resolution is not None else apply_aspect_preset(aspect)
    thumb_res = parse_resolution(thumbnail_resolution) if thumbnail_resolution is not None else res
    framing = vertical_camera_framing(aspect=aspect, safe_zone=platform, fit=fit)

    extra = dict(scene_kwargs or {})
    camera_config = dict(extra.pop("camera_config", {}) or {})
    camera_config["resolution"] = res
    if fps is not None:
        camera_config["fps"] = int(fps)

    file_writer_config = dict(extra.pop("file_writer_config", {}) or {})
    file_writer_config["write_to_movie"] = True
    file_writer_config["youtube_chapters"] = bool(chapters)
    file_writer_config["thumbnail_resolution"] = thumb_res
    if output_dir is not None:
        file_writer_config["output_directory"] = os.fspath(output_dir)
    if file_name is not None:
        file_writer_config["file_name"] = file_name
    else:
        file_writer_config.setdefault("file_name_suffix", "_vertical")
    if quality is not None:
        file_writer_config["quality"] = quality

    want_fallback_thumb = bool(thumbnail) and thumbnail_at is None

    class _VerticalScene(scene_cls):
        def setup(self):
            if fit != "crop":
                self.frame.set_height(framing["frame_height"])
                self.frame.move_to(np.array([framing["center_x"], framing["center_y"], 0.0]))
                try:
                    from datacut.css.engine import set_default_viewport
                    set_default_viewport(self.frame.get_width(), self.frame.get_height())
                except Exception:
                    pass
            super().setup()

        def construct(self):
            super().construct()
            if want_fallback_thumb and not self._thumbnail_taken and not self.file_writer.thumbnail_paths:
                self.thumbnail(resolution=thumb_res)

    _VerticalScene.__name__ = scene_cls.__name__
    _VerticalScene.__qualname__ = scene_cls.__qualname__

    scene = _VerticalScene(
        window=None,
        camera_config=camera_config,
        file_writer_config=file_writer_config,
        safe_zones_preset=platform,
        thumbnail_at=thumbnail_at if thumbnail else None,
        **extra,
    )
    scene.run()

    movie_path = scene.file_writer.get_movie_file_path()
    chapters_candidate = os.path.splitext(movie_path)[0] + ".chapters.txt"
    chapters_path = chapters_candidate if (chapters and os.path.exists(chapters_candidate)) else None
    thumb_paths = list(getattr(scene.file_writer, "thumbnail_paths", []) or [])
    thumbnail_path = thumb_paths[-1] if thumb_paths else None

    return VerticalExportResult(
        movie_path=movie_path,
        chapters_path=chapters_path,
        thumbnail_path=thumbnail_path,
        resolution=res,
        aspect=aspect,
        platform=platform,
        fit=fit,
    )
