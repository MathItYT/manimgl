"""
Where each frame's time goes, shown in the window and told at the end of writing a movie.

    Shift + P        show or hide it in the window

A frame runs from one drawing of the scene to the next, its time split into

    scene      what the scene's code, animations and updaters do
    draw       the processor's part of drawing: gathering what is drawn and telling the gpu
    present    handing the frame to the window, which waits on the gpu and the screen's refresh
    video      reading the frame back and handing it to ffmpeg, writing a movie
    pause      waiting so as not to run ahead of the scene's frame rate

so that whichever is the largest is what holds the scene back. Shown in a corner of the window,
drawn over the scene and never part of it, nor of a movie; writing a movie, how fast it went
and which part held it back are told at the end, and shown beside the progress bar meanwhile.
"""
from __future__ import annotations

import sys
import time
from collections import deque
from contextlib import contextmanager

from datacut.constants import LEFT, RIGHT
from datacut.logger import log

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datacut.scene.scene import Scene

STAGES = ("scene", "draw", "present", "video", "pause")
# What a stage's bar fills at, in milliseconds, a frame at 60 fps
BUDGET_MS = 1000 / 60
COLORS = {
    "scene": "#58C4DD", "draw": "#83C167", "present": "#FFFF00",
    "video": "#FC6255", "pause": "#888888",
}


class PerformanceMonitor(object):
    def __init__(self, scene: Scene):
        self.scene = scene
        self.visible = False
        self._current: dict[str, float] = {}
        self._last_boundary: float | None = None
        # (when it ended, how long it took, its stages) for the last few seconds of frames
        self.frames: deque = deque(maxlen=2000)
        # Over the whole run, for the summary at the end of a movie
        self.total_frames = 0
        self.total_ms = 0.0
        self.total_stages = {stage: 0.0 for stage in STAGES}
        self._hud = None
        self._hud_making = False
        self._last_refresh = 0.0
        self._last_postfix = 0.0

    # Measuring

    def add(self, stage: str, ms: float) -> None:
        self._current[stage] = self._current.get(stage, 0.0) + ms

    @contextmanager
    def measure(self, stage: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(stage, (time.perf_counter() - start) * 1000)

    def frame_boundary(self) -> None:
        """A new frame is being drawn: the time since the last one is the last frame's"""
        now = time.perf_counter()
        if self._last_boundary is not None:
            total = (now - self._last_boundary) * 1000
            stages = {stage: self._current.get(stage, 0.0) for stage in STAGES}
            # Whatever is not accounted for is the scene's own: its code, animations, updaters
            stages["scene"] = max(0.0, total - sum(v for k, v in stages.items() if k != "scene"))
            self.frames.append((now, total, stages))
            self.total_frames += 1
            self.total_ms += total
            for stage in STAGES:
                self.total_stages[stage] += stages[stage]
            self._show_on_progress_bar()
        self._current = {}
        self._last_boundary = now

    def stats(self, span: float = 1.0) -> dict | None:
        """fps, the mean and worst frame, and the mean of each stage, over the last `span` s"""
        if not self.frames:
            return None
        end = self.frames[-1][0]
        recent = [f for f in self.frames if f[0] >= end - span]
        if len(recent) < 2:
            return None
        totals = [f[1] for f in recent]
        elapsed = sum(totals)
        return {
            "fps": 1000 * len(recent) / elapsed if elapsed > 0 else 0.0,
            "frame": elapsed / len(recent),
            "worst": max(totals),
            "stages": {s: sum(f[2][s] for f in recent) / len(recent) for s in STAGES},
        }

    @staticmethod
    def bottleneck(stages: dict[str, float]) -> str:
        working = {k: v for k, v in stages.items() if k != "pause"}
        return max(working, key=working.get)

    def summary(self) -> str | None:
        """How fast the whole run went, and which part held it back"""
        if self.total_frames < 2 or self.total_ms <= 0:
            return None
        mean = {s: v / self.total_frames for s, v in self.total_stages.items()}
        fps = 1000 * self.total_frames / self.total_ms
        parts = ", ".join(f"{s} {mean[s]:.1f}" for s in STAGES if mean[s] >= 0.05)
        return f"{fps:.0f} fps ({parts} ms a frame); held back by {self.bottleneck(mean)}"

    def _show_on_progress_bar(self) -> None:
        writer = getattr(self.scene, "file_writer", None)
        display = getattr(writer, "progress_display", None)
        if display is None:
            return
        now = time.perf_counter()
        if now - self._last_postfix < 0.5:
            return
        self._last_postfix = now
        stats = self.stats()
        if stats is not None:
            try:
                display.set_postfix_str(f"{stats['fps']:.0f} fps, {self.bottleneck(stats['stages'])}")
            except Exception:
                pass

    # Showing

    def toggle(self) -> None:
        self.visible = not self.visible
        if self.visible:
            log.info("Performance: shown (Shift + P to hide)")
        self.scene.draw_frame(force_draw=True) if self.scene.window is not None else None

    def overlay(self) -> list:
        """What is drawn over the scene, never part of it, while shown in a window"""
        scene = self.scene
        if not self.visible or scene.window is None:
            return []
        if getattr(scene.file_writer, "write_to_movie", False):
            # Not to end up in the movie
            return []
        if self._hud is None:
            self._make_hud()
            return []
        now = time.perf_counter()
        if now - self._last_refresh > 0.5:
            self._last_refresh = now
            self._refresh()
        return [self._hud["group"]]

    def _make_hud(self) -> None:
        if self._hud_making:
            return
        self._hud_making = True
        from datacut.mobject.numbers import DecimalNumber
        from datacut.mobject.svg.text_mobject import Text
        names = ["fps", "frame ms", "worst ms", *STAGES]

        def build(labels, values):
            from datacut.constants import FRAME_HEIGHT, FRAME_WIDTH
            from datacut.mobject.geometry import Rectangle
            from datacut.mobject.types.vectorized_mobject import VGroup
            top = FRAME_HEIGHT / 2 - 0.3
            right = FRAME_WIDTH / 2 - 0.25
            row = 0.27
            panel = Rectangle(3.0, row * len(names) + 0.3)
            panel.set_fill("#000000", 0.65).set_stroke(width=0)
            panel.move_to([right - 1.5, top - (row * len(names) + 0.3) / 2 + 0.15, 0])
            bars = {}
            for i, (name, label, value) in enumerate(zip(names, labels, values)):
                y = top - i * row
                label.set_fill(COLORS.get(name, "#FFFFFF"), 1).set_stroke(width=0)
                label.move_to([right - 2.85, y, 0], aligned_edge=LEFT)
                value.set_fill("#FFFFFF", 1).set_stroke(width=0)
                if name in STAGES:
                    bar = Rectangle(1.0, 0.1).set_fill(COLORS[name], 0.8).set_stroke(width=0)
                    bars[name] = bar
            group = VGroup(panel, *labels, *values, *bars.values()).fix_in_frame()
            self._hud = dict(
                group=group, names=names, values=dict(zip(names, values)), labels=labels,
                bars=bars, top=top, right=right, row=row,
            )
            self._refresh()

        if sys.platform == "emscripten":
            import asyncio

            async def make():
                labels = [await Text.create(name, font_size=18.75, _linear_font_size=True) for name in names]
                values = [await DecimalNumber.create(0, num_decimal_places=1, font_size=18) for _ in names]
                build(labels, values)

            asyncio.ensure_future(make())
        else:
            build(
                [Text(name, font_size=18.75, _linear_font_size=True) for name in names],
                [DecimalNumber(0, num_decimal_places=1, font_size=18) for _ in names],
            )

    def _refresh(self) -> None:
        hud = self._hud
        stats = self.stats()
        if hud is None or stats is None:
            return
        shown = {"fps": stats["fps"], "frame ms": stats["frame"], "worst ms": stats["worst"], **stats["stages"]}
        for i, name in enumerate(hud["names"]):
            y = hud["top"] - i * hud["row"]
            value = hud["values"][name]
            value.set_value(shown[name])
            value.move_to([hud["right"] - 1.1, y, 0], aligned_edge=RIGHT)
            bar = hud["bars"].get(name)
            if bar is not None:
                width = max(0.02, min(shown[name] / BUDGET_MS, 1.0) * 0.85)
                bar.stretch_to_fit_width(width)
                bar.move_to([hud["right"] - 0.97, y, 0], aligned_edge=LEFT)
        hud["group"].fix_in_frame()
