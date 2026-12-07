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
