"""
A scene's past, kept so that its window can go back to any moment of it, look, and play it again
with its sound.

    p                            into the past at the frame now is, the bar shown, or back to now
    Shift + R                    record what is done in the window, see datacut.scene.recording
    Shift + M                    play back what was recorded in the window, or not
    Shift + O                    turn what was recorded into code, see datacut.scene.recording
    Shift + P                    where each frame's time goes, see datacut.scene.performance
    [  /  ]                      mark where a stretch to be written to a movie begins / ends
    Shift + E                    write the stretch marked, or the whole scene, to a movie
    Shift + Delete, in the past  erase the future: what is shown becomes now, and the scene's code
                                 goes on from there (Shift + Backspace too)
    ,  /  .                      one frame back / forward, back from now going into the past
    Ctrl + Left / Right          the start of the previous / next play or wait
    Home / End                   the first one / back to now (Ctrl + Shift + Left / Right too)
    Space, in the past           play from there, with sound, or pause; played up to now it
                                 simply goes on being now
    the bar along the bottom     shown while in the past: click or drag on it to go anywhere

    self.timeline.seek(4.2)      the same, from code
    self.timeline.go_to(3)       the fourth play or wait
    self.timeline.go_to_line(42) the play or wait at line 42 of the scene's file, or the next after it

Every play and wait is a chapter of the bar, named after its animations, or as named:

    self.play(Write(title), name="Title")       or Write(title, name="Title")
    self.wait(2, name="Pause")

and noted with the line of code it was played from, which the bar shows with its name, and
which the browser's editor is told of, see on_change, so as to light that line up.
    self.timeline.go_live()
    self.timeline.erase_future(4.2)  the scene as it was at 4.2s is now, all after it gone

What is kept is a snapshot of the scene at the start of every play and wait, just after its
animations have begun, and at the end of every play; and also whenever something the scene was
told to do on its own clock happens, a call made at a word of the narration, a background
animation beginning or ending, see datacut.scene.scene_task. Any moment between two snapshots
is worked out from the first: the scene put as it was there, then moved on frame by frame as it
was then, each animation playing then interpolated at where it was, and every updater run, but
nothing drawn on the way. Animations interpolate from where they began, so this lands where the
scene was; updaters which add up what each frame gives them land there because they are handed
the same frames. Moments worked out are kept every second or so, so that going back and forth
does not start over from the snapshot each time.

The past is only looked at, never changed. Everything that can be done in a window can be done
there, turning the camera, grabbing and moving things, but none of it stays: going back to now
puts the scene exactly as it was when it was left, as moving an object in Blender without keying
it is undone by changing frame. The scene's code always goes on from now, so whatever makes it go
on, a play or wait, a cell run in the embed shell, a key letting a presenter's wait end, first
comes back to now.

Keys and the bar are seen to by the window before the scene hears of them, so that they work the
same whatever the scene makes of keys and the mouse, on the desktop and in the browser. Snapshots
are only kept for a scene with a window, there being no one to look back otherwise, and a mobject
unchanged since the last snapshot is not copied again but shares its copy.
"""
from __future__ import annotations

import bisect
import os
import sys
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from datacut.event_keys import Keys, Mods
from datacut.logger import log
from datacut.utils.sounds import play_sound

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable
    from datacut.animation.animation import Animation
    from datacut.mobject.mobject import Mobject
    from datacut.scene.scene import Scene, SceneState
    from datacut.scene.scene_task import SceneTask

# Where datacut itself is, so that the line a play was called from is found as the first
# outside it, see caller_source
MANIMLIB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RIGHT_VECT = np.array([1.0, 0.0, 0.0])
# How long a chapter's name is shown at most
MAX_LABEL = 48
# The timeline of the scene with a window made last, for an editor to reach, see active_timeline
_active: SceneTimeline | None = None


def active_timeline() -> SceneTimeline | None:
    """The timeline of the scene being shown in a window, the browser's editor's say"""
    return _active


def caller_source() -> tuple[str, int, int] | None:
    """The file, start line, and end line of the code outside datacut which led here, the scene's construct"""
    frame = sys._getframe(1)
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith("<") or not os.path.abspath(name).startswith(MANIMLIB_DIR):
            start_line = frame.f_lineno
            end_line = start_line
            try:
                idx = frame.f_lasti // 2
                for i, pos in enumerate(frame.f_code.co_positions()):
                    if i == idx:
                        if pos.lineno is not None:
                            start_line = pos.lineno
                        if pos.end_lineno is not None:
                            end_line = pos.end_lineno
                        break
            except Exception:
                pass
            return name, start_line, max(start_line, end_line)
        frame = frame.f_back
    return None


def short_label(label: str) -> str:
    return label if len(label) <= MAX_LABEL else label[:MAX_LABEL - 1] + "…"


# What a snapshot was taken at: the start of a play or wait, which are what a window steps
# through as checkpoints, the end of a play, or something done on the scene's own clock
CHECKPOINT_KINDS = ("play", "wait")
# How many moments worked out between snapshots are kept, and how far apart, in frames, the
# frame rate itself meaning a second
REPLAY_CACHE_SIZE = 240
EPSILON = 1e-6


class AnimationState(object):
    """
    What an animation keeps of its own from frame to frame, kept so that it can be put back:
    which part of a succession is under way, which families it last put where, and the
    mobjects it blends between, which their updaters move on every frame, see
    Animation.update_reference_mobjects. Kept for the animations it is made of too.
    """

    def __init__(self, animation: Animation):
        self.animation = animation
        self.attributes = dict(animation.__dict__)
        self.references = []
        try:
            references = animation.get_reference_mobjects()
        except AttributeError:
            # Not begun, as the later parts of a succession are not
            references = []
        for mob in references:
            if mob is not None and any(sm.has_updaters() for sm in mob.get_family()):
                self.references.append((mob, mob.copy()))
        self.parts = [AnimationState(a) for a in getattr(animation, "animations", [])]

    def restore(self) -> None:
        animation = self.animation
        animation.__dict__.clear()
        animation.__dict__.update({
            # Lists the animation changes in place, last_sub_alphas say, are its own again
            key: list(value) if isinstance(value, list) else value
            for key, value in self.attributes.items()
        })
        for mob, copy in self.references:
            mob.become(copy, match_updaters=True)
        for part in self.parts:
            part.restore()
        # What the mobject's arrays were told of the blend may since have been told of
        # another animation's, see Mobject.prepare_interpolation
        _prepare_interpolation(animation)


def _prepare_interpolation(animation: Animation) -> None:
    if getattr(animation, "families", None) is not None and hasattr(animation, "starting_mobject"):
        try:
            animation.prepare_interpolation()
        except AttributeError:
            pass


def capture_animations(animations: list[Animation]) -> list[AnimationState]:
    return [AnimationState(animation) for animation in animations]


def _source_range(source: tuple[str, int] | tuple[str, int, int]) -> tuple[int, int]:
    start = source[1]
    end = source[2] if len(source) > 2 and source[2] else start
    return start, max(start, end)


def line_name(source: tuple[str, int] | tuple[str, int, int]) -> str:
    name = source[0]
    start, end = _source_range(source)
    span = f"{start}-{end}" if end > start else f"{start}"
    if name.startswith("<"):
        return f"line {span}"
    return f"{os.path.basename(name)}:{span}"


def _task_state(task: SceneTask) -> dict:
    return _task_state_copy(task.__dict__)


def _task_state_copy(state: dict) -> dict:
    # What a task changes in place, which finished animations a background one has, say
    return {
        key: (set(value) if isinstance(value, set) else list(value) if isinstance(value, list) else value)
        for key, value in state.items()
    }


def _release(animation: Animation) -> None:
    """What a play cut short leaves as finishing it would have: updaters running again"""
    for part in getattr(animation, "animations", []):
        _release(part)
    mobject = getattr(animation, "mobject", None)
    if mobject is None:
        return
    if getattr(animation, "suspend_mobject_updating", False) and getattr(animation, "mobject_was_updating", False):
        mobject.resume_updating(call_updater=False)
    mobject.set_animating_status(False)


# A frame as it was played: (the scene's clock after it, how far the clock moved, how far into
# the play under way it was, if one was, whether updaters were run in steps of a frame at most).
# Played again from these exactly, rather than worked out again, so that it lands where it did
# to the last bit, whatever the frame rate was, steady or the browser's.
FrameRecord = tuple


@dataclass
class PlayRecord:
    """The animations of one play, and when it began"""
    animations: list[Animation]
    start: float
    label: str = ""


@dataclass
class Snapshot:
    kind: str
    # Which play or wait of the scene it belongs to, counting from 0 as Scene.num_plays does
    index: int
    time: float
    label: str
    state: SceneState
    # The play under way from here, if any, and the background animations begun and not over,
    # with which of their animations are still playing
    play: PlayRecord | None = None
    background: list[tuple[SceneTask, list[Animation]]] = field(default_factory=list)
    # Taken in the middle of a frame, the clock having moved but the animations and updaters
    # not yet: what is left of that frame, as a FrameRecord, is done on going there
    pending: tuple | None = None
    animation_states: list[AnimationState] = field(default_factory=list)
    # Every frame played after it, until the next, as FrameRecords
    frames: list[tuple] = field(default_factory=list)
    # For a play, the scene just before its animations began, what erasing the future from
    # the play's start comes back to, with what they animate which was not yet in the scene
    before: tuple[SceneState, list[tuple[Mobject, Mobject]]] | None = None
    # The scene's tasks as they were, and how many sounds it had been given
    tasks: list[tuple[SceneTask, dict]] = field(default_factory=list)
    n_sounds: int = 0
    # The file, start line, and optional end line the play or wait was called from
    source: tuple[str, int] | tuple[str, int, int] | None = None
    # Tasks put where they are to be at any moment, a recording played back say, see
    # RecordingTrack.pose
    replayable: list = field(default_factory=list)

    @property
    def description(self) -> str:
        """Its name, and the line it was played from"""
        if self.source is None:
            return short_label(self.label)
        return f"{short_label(self.label)}  ·  {line_name(self.source)}"

    def frame_time(self, k: int) -> float:
        """When the k-th frame after it was, the 0th being the snapshot itself"""
        return self.frames[k - 1][0] if k > 0 else self.time

    @property
    def animations(self) -> list[Animation]:
        animations = list(self.play.animations) if self.play is not None else []
        for _, running in self.background:
            animations.extend(running)
        return animations

    @property
    def is_checkpoint(self) -> bool:
        return self.kind in CHECKPOINT_KINDS


class TimelineBar(object):
    """
    The bar along the bottom of the window while in the past, see the module's docstring, after
    a video player's: a shade rising from the bottom edge, the track cut into one chapter for
    each play or wait, the part played in red up to a round thumb, and under it a button to play
    or pause and the time, shown and in all. The track thickens with the mouse over it or a
    drag along it, as a player's does.
    """

    red = "#FF0033"
    track_color = "#FFFFFF"
    track_opacity = 0.3
    track_width = 4.0
    track_width_active = 7.0
    thumb_radius = 0.07
    thumb_radius_active = 0.11
    # Space left between chapters, and the shortest a chapter may be for there to be any
    chapter_gap = 0.045
    min_chapter = 0.15
    shade_height = 1.4
    shade_opacity = 0.75

    def __init__(self, scene: Scene):
        from datacut.constants import FRAME_HEIGHT, FRAME_WIDTH
        self.scene = scene
        self.frame_width = FRAME_WIDTH
        self.bottom = -FRAME_HEIGHT / 2
        self.width = FRAME_WIDTH - 0.7
        self.left = -self.width / 2
        self.y = self.bottom + 0.62
        self.controls_y = self.bottom + 0.28
        self.group = None
        self.now_label = None
        self.total_label = None
        # Called once the labels are made, which in the browser is some time after the rest
        self.on_labels = None
        # Under the mouse, or being dragged along, which thickens it
        self.active = False
        self._chapters_for: tuple | None = None
        self._chapters: list[tuple[float, float, float, float]] = []
        self._texts: dict[str, object] = {}
        self._hover_backing = None

    # Where things are

    def contains(self, fixed_point) -> bool:
        x, y = fixed_point[0], fixed_point[1]
        return abs(y - self.y) <= 0.2 and self.left - 0.15 <= x <= self.left + self.width + 0.15

    def button_contains(self, fixed_point) -> bool:
        x, y = fixed_point[0], fixed_point[1]
        return abs(y - self.controls_y) <= 0.2 and abs(x - (self.left + 0.12)) <= 0.22

    def time_at(self, fixed_point, duration: float) -> float:
        fraction = (fixed_point[0] - self.left) / self.width
        return float(np.clip(fraction, 0.0, 1.0)) * duration

    def x_at(self, t: float, duration: float) -> float:
        return self.left + float(np.clip(t / max(duration, EPSILON), 0.0, 1.0)) * self.width

    # Making it

    def _build(self):
        from datacut.mobject.geometry import Dot, Polygon, Rectangle
        from datacut.mobject.numbers import DecimalNumber
        from datacut.mobject.types.vectorized_mobject import VGroup

        # Darkest at the bottom, falling away as it rises: one gradient, as bands of their own
        # would show where they meet
        self.shade = Rectangle(self.frame_width + 0.2, self.shade_height).set_stroke(width=0)
        self.shade.move_to([0, self.bottom + self.shade_height / 2, 0])
        self.shade.set_fill(
            "#000000", [self.shade_opacity, 0.0], gradient_direction=np.array([0.0, 1.0, 0.0]),
        )
        self.track = VGroup()
        self.progress = VGroup()
        self.thumb = Dot([self.left, self.y, 0], radius=self.thumb_radius, fill_color=self.red)
        self.thumb.set_stroke(width=0)

        x0, y0 = self.left + 0.12, self.controls_y
        self.play_icon = Polygon(
            [x0 - 0.08, y0 + 0.11, 0], [x0 - 0.08, y0 - 0.11, 0], [x0 + 0.12, y0, 0],
        ).set_fill("#FFFFFF", 1).set_stroke(width=0)
        self.pause_icon = VGroup(*(
            Rectangle(0.055, 0.2).set_fill("#FFFFFF", 1).set_stroke(width=0).move_to([x0 + dx, y0, 0])
            for dx in (-0.045, 0.045)
        ))
        # A slash drawn rather than typed, the browser's glyphs being digits only
        self.slash = Polygon(
            [0.03, 0.09, 0], [0.06, 0.09, 0], [-0.03, -0.09, 0], [-0.06, -0.09, 0],
        ).set_fill("#FFFFFF", 0.7).set_stroke(width=0)

        self.bullet = Dot(radius=0.025, fill_color="#BBBBBB").set_stroke(width=0)
        self.texts = VGroup()
        self.marks_group = VGroup()
        self.group = VGroup(
            self.shade, self.track, self.marks_group, self.progress, self.thumb,
            self.play_icon, self.pause_icon, self.slash, self.texts,
        )
        label_config = [dict(fill_color="#FFFFFF"), dict(fill_color="#BBBBBB")]
        if sys.platform == "emscripten":
            # Text is only made by awaiting in the browser, see DecimalNumber.create. Once
            # made, its glyphs are kept, and setting the number again needs no awaiting.
            import asyncio

            async def make_labels():
                labels = [
                    await DecimalNumber.create(0, num_decimal_places=2, font_size=22, **config)
                    for config in label_config
                ]
                self._add_labels(*labels)

            self._labels_task = asyncio.ensure_future(make_labels())
        else:
            self._add_labels(*(
                DecimalNumber(0, num_decimal_places=2, font_size=22, **config)
                for config in label_config
            ))

    def _text(self, text: str):
        """
        The text made for a name, kept, or None while it is being made, which in the browser
        is done by awaiting, the bar being drawn again once it is
        """
        cache = self._texts
        if text in cache:
            return cache[text]
        from datacut.mobject.svg.text_mobject import Text

        def keep(mob):
            mob.set_fill("#FFFFFF", 1).set_stroke(width=0)
            cache[text] = mob
            return mob

        if sys.platform == "emscripten":
            import asyncio
            cache[text] = None

            async def make():
                try:
                    keep(await Text.create(text, font_size=14.08, _linear_font_size=True))
                except Exception:
                    cache.pop(text, None)
                    return
                if self.on_labels is not None:
                    self.on_labels()

            asyncio.ensure_future(make())
            return None
        return keep(Text(text, font_size=14.08, _linear_font_size=True))

    def _set_marks(self, marks, duration: float) -> None:
        """The stretch marked to be written, as a light band over the track with its ends"""
        from datacut.mobject.geometry import Rectangle
        start, end = marks
        if start is None and end is None:
            self.marks_group.set_submobjects([])
            return
        x0 = self.x_at(start or 0.0, duration)
        x1 = self.x_at(end if end is not None else duration, duration)
        band = Rectangle(max(x1 - x0, 1e-3), 0.16).set_fill("#FFFFFF", 0.18).set_stroke(width=0)
        band.move_to([(x0 + x1) / 2, self.y, 0])
        ends = [
            Rectangle(0.035, 0.3).set_fill("#FFD400", 1).set_stroke(width=0).move_to([x, self.y, 0])
            for x, mark in ((x0, start), (x1, end)) if mark is not None
        ]
        self.marks_group.set_submobjects([band, *ends])

    def _add_labels(self, now_label, total_label) -> None:
        # Set after, the browser's glyphs not taking a color on being made
        self.now_label = now_label.set_fill("#FFFFFF", 1).set_stroke(width=0)
        self.total_label = total_label.set_fill("#BBBBBB", 1).set_stroke(width=0)
        self.group.add(now_label, total_label)
        if self.on_labels is not None:
            self.on_labels()

    def mobject(self):
        if self.group is None:
            self._build()
        return self.group

    def _line(self, x0: float, x1: float, color, opacity: float, width: float):
        from datacut.mobject.geometry import Line
        return Line([x0, self.y, 0], [x1, self.y, 0]).set_stroke(color, width=width, opacity=opacity)

    def _set_chapters(self, duration: float, checkpoint_times: list[float]) -> None:
        """The track as chapters, cut at the start of every play or wait, made again only when
        those or how long the scene is have changed"""
        key = (tuple(round(t, 6) for t in checkpoint_times), round(duration, 6), self.active)
        if key == self._chapters_for:
            return
        self._chapters_for = key
        cuts = sorted({
            self.x_at(t, duration) for t in checkpoint_times
            if EPSILON < t < duration - EPSILON
        })
        edges = [self.left, *cuts, self.left + self.width]
        gap = self.chapter_gap
        chapters = []
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a < self.min_chapter or len(edges) > self.width / self.min_chapter:
                # Too short, or too many, to show apart: one with the next
                if chapters:
                    x0, _, t0, _ = chapters[-1]
                    chapters[-1] = (x0, b, t0, b)
                    continue
            chapters.append((a, b, a, b))
        # Each drawn short of its ends by half a gap, the first and last flush with the track's
        self._chapters = [
            (x0 + (gap / 2 if i > 0 else 0), x1 - (gap / 2 if i < len(chapters) - 1 else 0))
            for i, (x0, x1, _, _) in enumerate(chapters)
        ]
        width = self.track_width_active if self.active else self.track_width
        self.track.set_submobjects([
            self._line(x0, x1, self.track_color, self.track_opacity, width)
            for x0, x1 in self._chapters
        ])
        self.progress.set_submobjects([
            self._line(x0, x1, self.red, 1.0, width)
            for x0, x1 in self._chapters
        ])

    def refresh(
        self,
        now: float,
        duration: float,
        checkpoint_times: list[float],
        playing: bool,
        chapter: str | None = None,
        hover: tuple[str, float] | None = None,
        marks: tuple[float | None, float | None] = (None, None),
    ):
        if self.group is None:
            self._build()
        duration = max(duration, EPSILON)
        self._set_chapters(duration, checkpoint_times)
        x = self.x_at(now, duration)
        for (x0, x1), line in zip(self._chapters, self.progress.submobjects):
            if x <= x0 + 1e-4:
                line.set_stroke(opacity=0)
            else:
                line.put_start_and_end_on([x0, self.y, 0], [min(x, x1), self.y, 0])
                line.set_stroke(opacity=1)
        radius = self.thumb_radius_active if self.active else self.thumb_radius
        self.thumb.set_width(2 * radius)
        self.thumb.move_to([x, self.y, 0])
        self.play_icon.set_fill(opacity=0 if playing else 1)
        self.pause_icon.set_fill(opacity=1 if playing else 0)
        if self.now_label is not None:
            self.now_label.set_value(now)
            self.now_label.move_to(
                [self.left + 0.42, self.controls_y, 0], aligned_edge=np.array([-1.0, 0.0, 0.0]),
            )
            self.slash.next_to(self.now_label, np.array([1.0, 0.0, 0.0]), buff=0.12)
            self.total_label.set_value(duration)
            self.total_label.next_to(self.slash, np.array([1.0, 0.0, 0.0]), buff=0.12)
            self.slash.set_fill(opacity=0.7)
        else:
            self.slash.set_fill(opacity=0)
        texts = []
        right = RIGHT_VECT
        if chapter is not None and self.total_label is not None:
            mob = self._text(chapter)
            if mob is not None:
                self.bullet.next_to(self.total_label, right, buff=0.22)
                mob.set_height(min(mob.get_height(), 0.24))
                mob.next_to(self.bullet, right, buff=0.18)
                texts += [self.bullet, mob]
        if hover is not None:
            mob = self._text(hover[0])
            if mob is not None:
                from datacut.mobject.geometry import RoundedRectangle
                mob.set_height(min(mob.get_height(), 0.24))
                width = mob.get_width() + 0.3
                x = float(np.clip(hover[1], self.left + width / 2, self.left + self.width - width / 2))
                mob.move_to([x, self.y + 0.42, 0])
                backing = self._hover_backing
                if backing is None or abs(backing.get_width() - width) > 1e-3:
                    backing = self._hover_backing = RoundedRectangle(
                        width, 0.36, corner_radius=0.08,
                    ).set_fill("#000000", 0.8).set_stroke(width=0)
                backing.move_to(mob)
                texts += [backing, mob]
        self.texts.set_submobjects(texts)
        self._set_marks(marks, duration)
        self.group.fix_in_frame()
        for sm in self.group.get_family():
            sm._always_on_top = True


class SceneTimeline(object):
    def __init__(self, scene: Scene, max_snapshots: int | None = None):
        self.scene = scene
        self.max_snapshots = max_snapshots
        self.snapshots: list[Snapshot] = []
        # Kept from outside, for a scene without a window, tests say
        self.force_enabled: bool = False
        self.force_overlay: bool = False
        # The play under way, set by the scene while it plays
        self.current_play: PlayRecord | None = None
        self.clock: Callable[[], float] = time.time

        self.live_state: SceneState | None = None
        self.live_time: float = 0.0
        self.live_animations: list[AnimationState] = []
        # Where in the past the scene stands: a snapshot and how many frames after it
        self._snapshot_i: int | None = None
        self._frame: int = 0
        # Something was done in the window since the scene was put there, so that it is put
        # there afresh rather than moved on from what it now is
        self._touched: bool = False
        self._cache: OrderedDict[tuple[int, int], tuple[SceneState, list[AnimationState]]] = OrderedDict()
        # A snapshot taken in the middle of the frame under way, which note_frame finishes
        self._awaiting: Snapshot | None = None
        # Mobjects not in the scene at a snapshot, see _restore_outside, and those not in it
        # now, kept as they are now, see _enter
        self._outside_cache: dict[int, list[tuple[Mobject, Mobject]]] = {}
        self.live_outside: list[tuple[Mobject, Mobject]] = []

        self.playing: bool = False
        self._play_origin: tuple[float, float] = (0.0, 0.0)
        self._dragging_bar: bool = False
        # Where a stretch to be written begins and ends, see set_mark
        self.marks: tuple[float | None, float | None] = (None, None)
        self.export_process = None
        # The name of the chapter under the mouse, and where, see handle_input
        self._hover: tuple[str, float] | None = None
        self.bar = TimelineBar(scene)
        self.bar.on_labels = lambda: self._draw() if self.browsing else None
        # Track interactive camera edits during live execution so they never pollute snapshots
        self._in_input: int = 0
        self._scripted_frame_state: list[float] | None = None
        self._interactive_frame_state: list[float] | None = None
        self._pre_input_frame_state: list[float] | None = None
        # Called with what on_change_data says whenever the moment shown changes, and told to
        # the browser's editor, see _notify
        self.on_change: list[Callable[[dict], object]] = []
        self._notified: tuple | None = None
        global _active
        if scene.window is not None:
            _active = self
        self._advancing: int = 0

    # What the timeline is

    @property
    def enabled(self) -> bool:
        if self.force_enabled:
            return True
        return bool(getattr(self.scene, "keep_timeline", False)) and self.scene.window is not None

    @property
    def browsing(self) -> bool:
        return self._snapshot_i is not None

    @property
    def advancing(self) -> bool:
        """Whether a play or wait is moving the scene's clock at this moment"""
        return self._advancing > 0

    @contextmanager
    def advancing_time(self):
        self._advancing += 1
        try:
            yield
        finally:
            self._advancing -= 1

    @property
    def checkpoints(self) -> list[Snapshot]:
        return [s for s in self.snapshots if s.is_checkpoint]

    def __len__(self) -> int:
        return len(self.checkpoints)

    @property
    def duration(self) -> float:
        """How far the scene has got, now"""
        return self.live_time if self.browsing else self.scene.time

    @property
    def time(self) -> float:
        """The moment shown"""
        return self.scene.time

    @property
    def position(self) -> int | None:
        """Which checkpoint is shown, if one is exactly, None being now"""
        if not self.browsing:
            return None
        if self._frame == 0:
            snapshot = self.snapshots[self._snapshot_i]
            checkpoints = self.checkpoints
            if snapshot in checkpoints:
                return checkpoints.index(snapshot)
        return -1

    def _fps(self) -> float:
        return float(self.scene.camera.fps)

    # Keeping the past

    def _last_state(self) -> SceneState | None:
        return self.snapshots[-1].state if self.snapshots else None

    def _running_background(self) -> list[tuple[SceneTask, list[Animation]]]:
        from datacut.scene.scene_task import BackgroundAnimation
        running = []
        for task in self.scene.tasks:
            if isinstance(task, BackgroundAnimation) and task.begun and not task.done:
                running.append((task, [
                    anim for i, anim in enumerate(task.animations) if i not in task.finished
                ]))
        return running

    def _frame_changed(self, a: list[float] | None, b: list[float] | None) -> bool:
        if a is None or b is None:
            return a != b
        return not np.allclose(a, b, atol=1e-7)

    def before_input(self) -> None:
        """Note the camera frame before a live input event so interactive moves stay out of snapshots."""
        self._in_input += 1
        if self._in_input > 1 or not self.enabled or self.browsing:
            return
        frame = getattr(self.scene, "frame", None)
        if frame is None:
            return
        from datacut.scene.recording import frame_state
        cur = frame_state(frame)
        if self._scripted_frame_state is not None and self._frame_changed(cur, self._interactive_frame_state):
            # Scripted scene code moved the camera since the previous interaction
            self._scripted_frame_state = None
            self._interactive_frame_state = None
        self._pre_input_frame_state = cur

    def after_input(self) -> None:
        """Record any camera change performed by an input event as a live-only override."""
        self._in_input = max(0, self._in_input - 1)
        if self._in_input > 0 or not self.enabled or self.browsing:
            return
        pre = self._pre_input_frame_state
        self._pre_input_frame_state = None
        frame = getattr(self.scene, "frame", None)
        if frame is None or pre is None:
            return
        from datacut.scene.recording import frame_state
        cur = frame_state(frame)
        if self._frame_changed(cur, pre):
            if self._scripted_frame_state is None:
                self._scripted_frame_state = pre
            self._interactive_frame_state = cur

    def _snapshot_state(self, previous: SceneState | None = None) -> SceneState:
        """Capture SceneState using the clean scripted camera frame rather than live user input."""
        scene = self.scene
        prev = self._last_state() if previous is None else previous
        if self._scripted_frame_state is not None:
            frame = getattr(scene, "frame", None)
            if frame is not None:
                from datacut.scene.recording import frame_state, set_frame_state
                cur = frame_state(frame)
                if not self._frame_changed(cur, self._interactive_frame_state):
                    set_frame_state(frame, self._scripted_frame_state)
                    try:
                        return scene.get_state(previous=prev)
                    finally:
                        set_frame_state(frame, cur)
                else:
                    self._scripted_frame_state = None
                    self._interactive_frame_state = None
        return scene.get_state(previous=prev)

    def record(
        self,
        kind: str,
        label: str = "",
        play: PlayRecord | None = None,
        pending_dt: float = 0.0,
        before: tuple[SceneState, list[tuple[Mobject, Mobject]]] | None = None,
        source: tuple[str, int] | tuple[str, int, int] | None = None,
    ) -> Snapshot | None:
        """Keep the scene as it stands now, see the module's docstring"""
        if not self.enabled:
            return None
        self.go_live()
        scene = self.scene
        snapshot = Snapshot(
            kind=kind,
            index=scene.num_plays,
            time=scene.time,
            label=label,
            state=self._snapshot_state(),
            play=play,
            background=self._running_background(),
            pending=(scene.time, pending_dt, None, False) if pending_dt > 0 else None,
        )
        snapshot.animation_states = capture_animations(snapshot.animations)
        snapshot.before = before
        snapshot.source = source
        snapshot.replayable = [
            task for task in scene.tasks
            if getattr(task, "replayable", False) and not task.done
        ]
        snapshot.tasks = [(task, _task_state(task)) for task in scene.tasks]
        snapshot.n_sounds = len(getattr(scene, "_interactive_sound_events", []))
        self._awaiting = snapshot if pending_dt > 0 else None
        self.snapshots.append(snapshot)
        if self.max_snapshots is not None and len(self.snapshots) > self.max_snapshots:
            del self.snapshots[:len(self.snapshots) - self.max_snapshots]
        return snapshot

    def state_before_play(self, animations: list[Animation]):
        """
        The scene as it stands, kept as what comes before the play about to begin, with what
        its animations move which is not in the scene yet, which they are about to change
        """
        if not self.enabled:
            return None
        self.go_live()
        state = self._snapshot_state()
        present = self._present()
        outside = []
        seen = set()

        def visit(animation):
            for part in getattr(animation, "animations", []):
                visit(part)
            mob = getattr(animation, "mobject", None)
            if mob is None or id(mob) in seen:
                return
            seen.add(id(mob))
            if not any(id(sm) in present for sm in mob.get_family()):
                outside.append((mob, mob.copy()))

        for animation in animations:
            visit(animation)
        return state, outside

    def forget_replayed(self) -> None:
        """Moments worked out before, which a recording's being played back or not changes"""
        self._cache.clear()
        if self.browsing:
            self._touched = True
            self._show(self._snapshot_i, self._frame)

    def add_replayable(self, task) -> None:
        """A task to be posed in the past from now on, as recorded just now say"""
        for snapshot in self.snapshots:
            if task not in snapshot.replayable and snapshot.time <= task.end + EPSILON:
                snapshot.replayable.append(task)
        self._cache.clear()

    def note_frame(self, dt: float, elapsed: float | None = None, stepped: bool = False) -> None:
        """
        A frame has just been played, the clock having moved by dt, `elapsed` into the play
        under way, if one is, and the updaters run in steps if `stepped`; see FrameRecord
        """
        if not self.enabled or self.browsing or not self.snapshots or dt <= 0 or self._in_input > 0:
            return
        now = self.scene.time
        awaiting, self._awaiting = self._awaiting, None
        if awaiting is self.snapshots[-1] and abs(awaiting.time - now) < 1e-12:
            awaiting.pending = (now, dt, elapsed, stepped)
            return
        frames = self.snapshots[-1].frames
        step = 1.0 / self._fps()
        if self.scene.skip_animations and dt > step + EPSILON:
            # Skipped over in one go, with no frames in between to go back to: the frames it
            # would have had are made up, to be worked out on going there. The end of it, kept
            # as a snapshot of its own, is still exactly what it was.
            start = now - dt
            n = int(np.ceil(dt / step - EPSILON))
            for j in range(1, n):
                offset = j * step
                frames.append((
                    start + offset, step,
                    None if elapsed is None else elapsed - dt + offset,
                    stepped,
                ))
            last_dt = dt - (n - 1) * step
            frames.append((now, last_dt, elapsed, stepped))
            return
        frames.append((now, dt, elapsed, stepped))
        snapshot = self.snapshots[-1]
        frame = len(frames)
        # In Pyodide/WASM, deep scene state snapshots are more expensive than native CPython;
        # cache once per second instead of 4x/sec to avoid periodic playback stutters.
        stride_seconds = 1.0 if sys.platform == "emscripten" else 0.25
        stride = max(1, int(round(self._fps() * stride_seconds)))
        if frame % stride == 0 and (id(snapshot), frame) not in self._cache:
            self._cache[(id(snapshot), frame)] = (
                self._snapshot_state(previous=snapshot.state),
                capture_animations(snapshot.animations),
            )
            while len(self._cache) > REPLAY_CACHE_SIZE:
                self._cache.popitem(last=False)

    @staticmethod
    def task_signature(tasks: list[SceneTask]) -> tuple:
        """What a change of says something happened on the scene's own clock"""
        return tuple(
            (id(task), task.done, getattr(task, "begun", None), len(getattr(task, "finished", ())))
            for task in tasks
        )

    def clear(self) -> None:
        self.go_live()
        self.snapshots.clear()
        self._cache.clear()

    # Going to the past

    def _enter(self) -> None:
        scene = self.scene
        self.live_state = scene.get_state(previous=self._last_state())
        self.live_time = scene.time
        self.live_animations = capture_animations([
            animation for _, running in self._running_background() for animation in running
        ])
        # What was in the scene once and is not now may still be put back in it by the
        # scene's code, so it comes back to now as it is now too
        present = self._present()
        seen = set()
        self.live_outside = []
        for snapshot in self.snapshots:
            for mob in snapshot.state.mobjects_to_copies:
                if id(mob) in seen:
                    continue
                seen.add(id(mob))
                if not any(id(sm) in present for sm in mob.get_family()):
                    self.live_outside.append((mob, mob.copy()))
        self._outside_cache.clear()
        if not self.playing:
            self._audio_stop()
        if hasattr(scene, "clear_selection"):
            scene.clear_selection()

    def _locate(self, t: float) -> tuple[int, int]:
        """The last frame played at or before `t`: a snapshot, and how many frames after it"""
        i = max(0, bisect.bisect_right(self.snapshots, t + EPSILON, key=lambda s: s.time) - 1)
        k = bisect.bisect_right(self.snapshots[i].frames, t + EPSILON, key=lambda f: f[0])
        return i, k

    def _position(self) -> tuple[int, int]:
        """Where the scene stands, now being just past the last frame played"""
        if self.browsing:
            return self._snapshot_i, self._frame
        i = len(self.snapshots) - 1
        return i, len(self.snapshots[i].frames) + 1

    def _neighbour(self, i: int, k: int, direction: int) -> tuple[int, int] | None:
        """The next frame either way which is at another moment, None past now"""
        n_frames = len(self.snapshots[i].frames)
        here = self.duration if k > n_frames else self.snapshots[i].frame_time(k)
        while True:
            if direction > 0:
                if k < len(self.snapshots[i].frames):
                    k += 1
                elif i + 1 < len(self.snapshots):
                    i, k = i + 1, 0
                else:
                    return None
            else:
                if k > len(self.snapshots[i].frames):
                    k = len(self.snapshots[i].frames)
                elif k > 0:
                    k -= 1
                elif i > 0:
                    i, k = i - 1, len(self.snapshots[i - 1].frames)
                else:
                    return (0, 0)
            t = self.snapshots[i].frame_time(k)
            if abs(t - here) > EPSILON or (i, k) == (0, 0):
                return i, k

    def seek(self, t: float) -> bool:
        """
        Show the scene as it was at `t` on its clock, the frame then, or now for `t` at or past
        now. False if it could not, there being no past or a play moving the clock.
        """
        if not self.snapshots or self.advancing:
            return False
        if t >= self.duration - EPSILON:
            self.go_live()
            return True
        self._show(*self._locate(max(t, self.snapshots[0].time)))
        return True

    def chapter_at(self, t: float) -> Snapshot | None:
        """The play or wait under way at `t`"""
        chapter = None
        for checkpoint in self.checkpoints:
            if checkpoint.time <= t + EPSILON:
                chapter = checkpoint
            else:
                break
        return chapter

    def go_to_line(self, line: int, file: str | None = None) -> Snapshot | None:
        """
        The start of the play or wait called from that line of the scene's file, or, with
        none there, the first called from a line after it. One called from that line many
        times, in a loop, is gone through time after time, one each call. None if there is
        none such.
        """
        checkpoints = [
            cp for cp in self.checkpoints
            if cp.source is not None and (file is None or cp.source[0] == file)
        ]
        if not checkpoints or self.advancing:
            return None
        exact = [
            cp for cp in checkpoints
            if _source_range(cp.source)[0] <= line <= _source_range(cp.source)[1]
        ]
        if exact:
            now = self.time if self.browsing else None
            later = [cp for cp in exact if now is not None and cp.time > now + EPSILON]
            target = (later or exact)[0]
        else:
            after = [cp for cp in checkpoints if cp.source[1] > line]
            if not after:
                return None
            nearest = min(cp.source[1] for cp in after)
            target = next(cp for cp in after if cp.source[1] == nearest)
        self._show(self.snapshots.index(target), 0)
        return target

    def on_change_data(self) -> dict:
        chapter = self.chapter_at(self.time) if self.browsing else None
        start_line, end_line = (
            _source_range(chapter.source)
            if chapter is not None and chapter.source
            else (None, None)
        )
        return {
            "browsing": self.browsing,
            "playing": self.playing,
            "time": float(self.time),
            "duration": float(self.duration),
            "label": chapter.label if chapter is not None else None,
            "file": chapter.source[0] if chapter is not None and chapter.source else None,
            "line": start_line,
            "end_line": end_line,
        }

    def _notify(self) -> None:
        if not self.on_change and sys.platform != "emscripten":
            return
        data = self.on_change_data()
        key = (data["browsing"], data["line"], data["end_line"], data["file"], data["playing"], round(data["time"], 3))
        if key == self._notified:
            return
        self._notified = key
        for callback in self.on_change:
            callback(data)
        if sys.platform == "emscripten":
            try:
                from js import window
                from pyodide.ffi import to_js
                callback = getattr(window, "manimTimelineChanged", None)
                if callback is not None:
                    from js import Object
                    callback(to_js(data, dict_converter=Object.fromEntries))
            except Exception:
                pass

    def go_to(self, n: int) -> Snapshot | None:
        """Show the start of the n-th play or wait, counted as in a list, -1 being the latest"""
        checkpoints = self.checkpoints
        if not checkpoints or self.advancing:
            return None
        if not -len(checkpoints) <= n < len(checkpoints):
            raise IndexError(f"There are {len(checkpoints)} checkpoints, none at {n}")
        snapshot = checkpoints[n]
        self._show(self.snapshots.index(snapshot), 0)
        return snapshot

    def go_to_first(self) -> None:
        if self.checkpoints:
            self.go_to(0)

    def step(self, n: int) -> None:
        """n plays or waits forward, or back if negative, forward from the last coming to now"""
        if not self.snapshots or self.advancing or n == 0:
            return
        now = self.time if self.browsing else self.duration
        checkpoints = self.checkpoints
        if n < 0:
            before = [s for s in checkpoints if s.time < now - EPSILON]
            if not before:
                before = checkpoints[:1]
            target = before[max(0, len(before) + n)]
            self._show(self.snapshots.index(target), 0)
        else:
            after = [s for s in checkpoints if s.time > now + EPSILON]
            if len(after) >= n:
                self._show(self.snapshots.index(after[n - 1]), 0)
            else:
                self.go_live()

    def step_frames(self, n: int) -> None:
        """n frames forward, or back if negative"""
        if not self.snapshots or self.advancing or n == 0:
            return
        if self.playing:
            self.pause()
        position = self._position()
        for _ in range(abs(n)):
            position = self._neighbour(*position, 1 if n > 0 else -1)
            if position is None:
                self.go_live()
                return
        self._show(*position)

    def toggle(self) -> None:
        """
        Into the past, at the frame now is, the bar shown and ready to play back from or
        drag along; or, from the past, back to now
        """
        if self.browsing:
            self.go_live()
        elif self.snapshots and not self.advancing:
            self._show(*self._locate(self.duration))

    def erase_future(self, t: float | None = None) -> bool:
        """
        Makes the moment shown, or `t`, now: everything after it is forgotten, and the scene
        goes on from there, its code too, whatever is run next, in the embed shell say.

        At the very start of a play it is the scene before that play, so that the play can be
        made again. In the middle of one, the play is cut there, what it moves left where it
        had got to, as an interrupted play leaves it. Background animations under way go on
        from where they were, and calls scheduled for later are made again when their time
        comes. False if there was nothing to erase.
        """
        if t is not None and not self.seek(t):
            return False
        if not self.browsing or self.advancing:
            return False
        scene = self.scene
        if getattr(scene.file_writer, "write_to_movie", False):
            log.warning("Timeline: the movie being written already has the future in it, so it stays")
            return False
        i, k = self._snapshot_i, self._frame
        snapshot = self.snapshots[i]
        mixer = getattr(scene, "_window_audio_mixer", None)
        events = getattr(scene, "_interactive_sound_events", None)
        if sys.platform == "emscripten":
            from datacut.utils.browser_audio import browser_audio
            audio_active = browser_audio.is_playing
        else:
            audio_active = mixer is not None and mixer.is_playing
        keep_playing = (
            audio_active
            and (events is None or len(events) <= snapshot.n_sounds)
        )
        self.playing = False
        self._dragging_bar = False
        if not keep_playing:
            self._audio_stop()
        self._hide_overlay()

        if k == 0 and snapshot.before is not None and snapshot.pending is None:
            # The scene before the play began, as if it had never been played
            state, outside = snapshot.before
            scene.restore_state(state)
            for mob, copy in outside:
                type(state).restore_mobject(mob, copy)
        if snapshot.play is not None:
            for animation in snapshot.play.animations:
                _release(animation)
        # The tasks as they were then, which only an event changes, and each of those keeps
        # a snapshot of its own
        scene.tasks = []
        for task, state in snapshot.tasks:
            task.__dict__.update(_task_state_copy(state))
            if getattr(task, "begun", False) and hasattr(task, "last_time"):
                task.last_time = scene.time
            scene.tasks.append(task)
        events = getattr(scene, "_interactive_sound_events", None)
        if events is not None:
            del events[snapshot.n_sounds:]
        browser_clips = getattr(scene, "_browser_sound_clips", None)
        if browser_clips is not None:
            del browser_clips[snapshot.n_sounds:]
        mixer = getattr(scene, "_window_audio_mixer", None)
        if mixer is not None:
            mixer.truncate(snapshot.n_sounds)

        snapshot.frames = snapshot.frames[:k]
        del self.snapshots[i + 1:]
        undone_play = k == 0 and snapshot.before is not None and snapshot.pending is None
        if undone_play:
            # The play's start, gone with the rest of the play
            del self.snapshots[i]
        # The movie's chapters too, see Scene.chapters
        now = scene.time
        scene.chapters = [
            (t, name) for t, name in getattr(scene, "chapters", [])
            if t < now - EPSILON or (not undone_play and t <= now + EPSILON)
        ]
        kept = {id(s) for s in self.snapshots}
        for key in list(self._cache):
            if key[0] not in kept or (key[0] == id(snapshot) and key[1] > k):
                del self._cache[key]
        self._outside_cache.clear()

        self.live_state = None
        self.live_animations = []
        self.live_outside = []
        self._snapshot_i = None
        self._frame = 0
        self._touched = False
        scene.max_time = scene.time
        if hasattr(scene, "clear_selection"):
            scene.clear_selection()
        self._draw()
        if not keep_playing:
            self._audio_resume_live()
        log.info(f"Timeline: the future is erased, now is t = {scene.time:.2f}s")
        return True

    def set_mark(self, which: int) -> None:
        """Where a stretch to be written to a movie begins, 0, or ends, 1, at the moment shown"""
        t = float(self.time if self.browsing else self.duration)
        marks = list(self.marks)
        marks[which] = None if marks[which] is not None and abs(marks[which] - t) < EPSILON else t
        if marks[0] is not None and marks[1] is not None and marks[0] > marks[1]:
            marks = [marks[1], marks[0]]
        self.marks = tuple(marks)
        names = ("in", "out")
        shown = ", ".join(f"{n} {m:.2f}s" for n, m in zip(names, self.marks) if m is not None) or "none"
        log.info(f"Timeline marks: {shown}")
        self._draw() if self.browsing else self._draw_live()

    def export(self) -> bool:
        """
        Writes the stretch between the marks, or the whole scene without them, to a movie, in
        a datacut of its own, so that the window goes on meanwhile: the whole scene is played,
        for its sound to be as it was, and cut to the stretch, see SceneFileWriter.time_range
        """
        if sys.platform == "emscripten":
            log.warning("Timeline: movies are written from the desktop, with datacut -w")
            return False
        from datacut.config import manim_config
        import subprocess
        file_name = getattr(manim_config.run, "file_name", None)
        if not file_name:
            log.warning("Timeline: the scene's file is not known, so it cannot be written")
            return False
        start, end = self.marks
        command = [
            sys.executable, "-m", "datacut", file_name, type(self.scene).__name__, "-w",
        ]
        if start is not None or end is not None:
            command += ["--time_range", f"{start or 0.0:.4f},{end if end is not None else -1:.4f}"]
        log.info("Timeline: writing " + (
            f"{start or 0.0:.2f}s to {end:.2f}s" if end is not None else
            f"from {start:.2f}s" if start is not None else "the whole scene"
        ) + " to a movie, in the background")
        self.export_process = subprocess.Popen(command)
        return True

    def _draw_live(self) -> None:
        if self.scene.window is not None or self.force_enabled:
            self.scene.draw_frame(force_draw=True)

    def go_live(self) -> None:
        """Back to now, the scene exactly as it was when the past was first gone to"""
        if not self.browsing:
            return
        scene = self.scene
        self.playing = False
        self._dragging_bar = False
        self._audio_stop()
        self._hide_overlay()
        scene.restore_state(self.live_state)
        for state in self.live_animations:
            state.restore()
        self.live_animations = []
        for mob, copy in self.live_outside:
            type(self.live_state).restore_mobject(mob, copy)
        self.live_outside = []
        self._snapshot_i = None
        self._frame = 0
        self.live_state = None
        self._touched = False
        if hasattr(scene, "clear_selection"):
            scene.clear_selection()
        self._draw()
        self._audio_resume_live()
        log.info(f"Timeline: now · t = {scene.time:.2f}s")

    def _show(self, i: int, k: int) -> None:
        if not self.browsing:
            self._enter()
        self._hide_overlay()
        if self._snapshot_i == i and k >= self._frame and not self._touched:
            start = self._frame
        else:
            start = self._restore(i, k)
        self._run_frames(i, start, k)
        self._snapshot_i, self._frame = i, k
        self._touched = False
        self._draw()
        if not self.playing:
            chapter = self.chapter_at(self.time) or self.snapshots[i]
            where = ""
            if chapter.source is not None:
                # file:line, which a terminal makes a link of
                where = f" ({chapter.source[0]}:{chapter.source[1]})"
            log.info(
                f"Timeline t = {self.scene.time:.2f}s / {self.duration:.2f}s · "
                f"#{chapter.index} {chapter.label}{where}"
            )

    def _restore(self, i: int, k: int) -> int:
        """Put the scene at the snapshot, or the latest moment kept after it up to frame k"""
        snapshot = self.snapshots[i]
        best = 0
        for (sid, frame) in self._cache:
            if sid == id(snapshot) and best < frame <= k:
                best = frame
        scene = self.scene
        if best > 0:
            self._cache.move_to_end((id(snapshot), best))
            state, animation_states = self._cache[(id(snapshot), best)]
            scene.restore_state(state)
            self._restore_outside(i)
            for animation_state in animation_states:
                animation_state.restore()
            return best
        scene.restore_state(snapshot.state)
        self._restore_outside(i)
        for animation_state in snapshot.animation_states:
            animation_state.restore()
        if snapshot.pending is not None:
            # The rest of the frame the snapshot was taken in the middle of, the clock having
            # moved and what is on it been done already
            self._advance_frame(snapshot, snapshot.pending, background=False)
        return 0

    def _present(self) -> set[int]:
        return {id(sm) for mob in self.scene.mobjects for sm in mob.get_family()}

    def _restore_outside(self, i: int) -> None:
        """
        What is not in the scene at the i-th snapshot, but is later, is put back as it was
        when it first came into it: a value tracker read by an always_redraw, say, only added
        to the scene once something animates it, which would otherwise be read at its
        latest value.
        """
        pairs = self._outside_cache.get(i)
        if pairs is None:
            seen = {id(mob) for mob in self.snapshots[i].state.mobjects_to_copies}
            pairs = []
            later = [s.state for s in self.snapshots[i + 1:]]
            if self.live_state is not None:
                later.append(self.live_state)
            for state in later:
                for mob, copy in state.mobjects_to_copies.items():
                    if id(mob) not in seen:
                        seen.add(id(mob))
                        pairs.append((mob, copy))
            self._outside_cache[i] = pairs
        present = self._present()
        restore = type(self.snapshots[i].state).restore_mobject
        for mob, copy in pairs:
            # Not if any of it is in the scene, which would move that
            if not any(id(sm) in present for sm in mob.get_family()):
                restore(mob, copy)

    def _run_frames(self, i: int, start: int, k: int) -> None:
        snapshot = self.snapshots[i]
        stride = max(1, int(round(self._fps())))
        for frame in range(start + 1, k + 1):
            self._advance_frame(snapshot, snapshot.frames[frame - 1])
            if frame % stride == 0 and (id(snapshot), frame) not in self._cache:
                self._cache[(id(snapshot), frame)] = (
                    self._snapshot_state(previous=snapshot.state),
                    capture_animations(snapshot.animations),
                )
                while len(self._cache) > REPLAY_CACHE_SIZE:
                    self._cache.popitem(last=False)

    def _advance_frame(self, snapshot: Snapshot, frame: FrameRecord, background: bool = True) -> None:
        """One frame of the scene as it was played, from `snapshot`, nothing drawn"""
        t, dt, elapsed, stepped = frame
        scene = self.scene
        fps = self._fps()
        scene.time = t
        if background:
            for task in snapshot.replayable:
                task.pose(t)
            # As BackgroundAnimation.advance has it
            for task, animations in snapshot.background:
                for animation in animations:
                    run_time = animation.get_run_time()
                    task_elapsed = t - task.start
                    if run_time > 0 and task_elapsed < run_time:
                        animation.update_reference_mobjects(dt, frame_rate=fps)
                        animation.interpolate(task_elapsed / run_time)
        if snapshot.play is not None and elapsed is not None:
            # As Scene.play has it
            for animation in snapshot.play.animations:
                animation.update_reference_mobjects(dt, frame_rate=fps)
                animation.interpolate(elapsed / animation.run_time)
        if stepped:
            scene.update_mobjects_in_steps(dt)
        else:
            scene.update_mobjects(dt)

    # Playing the past

    def play(self) -> None:
        """Play on from the moment shown, in time, with sound"""
        if not self.browsing or self.playing:
            return
        self.playing = True
        self._play_origin = (self.clock(), self.time)
        self._audio_start(self.time)
        self._draw()
        log.info(f"Timeline: playing from t = {self.time:.2f}s")

    def pause(self) -> None:
        if not self.playing:
            return
        self.playing = False
        self._audio_stop()
        self._draw()

    def toggle_playback(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def tick(self) -> None:
        """Move playing on to where the clock on the wall says it is by now"""
        if not (self.browsing and self.playing):
            return
        wall0, t0 = self._play_origin
        target = t0 + (self.clock() - wall0)
        previous = self.time
        if target >= self.duration - EPSILON:
            # Played up to now, which goes on from here as now does
            self.go_live()
            return
        i, k = self._locate(target)
        if (i, k) != (self._snapshot_i, self._frame):
            self._show(i, k)
        self._audio_advance(previous, self.time)

    # Sound

    def _events(self) -> list:
        return list(getattr(self.scene, "_interactive_sound_events", []))

    def _audio_stop(self) -> None:
        if sys.platform == "emscripten":
            from datacut.utils.browser_audio import browser_audio
            browser_audio.stop_all()
        else:
            self.scene.stop_sound_processes()

    def _browser_clips(self):
        return getattr(self.scene, "_browser_sound_clips", None)

    def _audio_start(self, t: float) -> None:
        """Every sound which is playing at `t`, from where it is then"""
        if sys.platform == "emscripten":
            from datacut.utils.browser_audio import browser_audio
            browser_audio.seek(t, self._events(), self._browser_clips())
            return
        mixer = getattr(self.scene, "_window_audio_mixer", None)
        if mixer is not None and mixer.has_clips():
            mixer.play_from(t)
            return
        for event_time, sound_file, duration in self._events():
            if event_time <= t + EPSILON and t - event_time < duration:
                self._play(sound_file, max(0.0, t - event_time))

    def _audio_advance(self, t0: float, t1: float) -> None:
        """Every sound beginning after `t0` and by `t1`"""
        if t1 <= t0:
            return
        if sys.platform == "emscripten":
            from datacut.utils.browser_audio import browser_audio
            browser_audio.sync(t1, self._events(), self._browser_clips())
            return
        mixer = getattr(self.scene, "_window_audio_mixer", None)
        if mixer is not None and mixer.has_clips():
            mixer.sync_clock(t1)
            return
        for event_time, sound_file, duration in self._events():
            if t0 < event_time <= t1 + EPSILON:
                self._play(sound_file, max(0.0, t1 - event_time))

    def _audio_resume_live(self) -> None:
        if sys.platform == "emscripten":
            from datacut.utils.browser_audio import browser_audio
            browser_audio.seek(self.scene.time, self._events(), self._browser_clips())
        else:
            self.scene.replay_interactive_sounds(self.scene.time)

    def _play(self, sound_file: str, offset: float) -> None:
        if self.scene.window is None and not self.force_enabled:
            return
        self.scene._active_sound_processes.append(play_sound(sound_file, offset))

    # Drawing

    @property
    def shows_overlay(self) -> bool:
        # Never while a video is exported frame by frame from the past, see
        # datacut.utils.visual_editor.timeline_render_frame
        if getattr(self, "suppress_overlay", False):
            return False
        return self.force_overlay or self.scene.window is not None

    def _hide_overlay(self) -> None:
        group = self.bar.group
        if group is not None and group in self.scene.mobjects:
            self.scene.mobjects.remove(group)

    def _show_overlay(self) -> None:
        if not self.browsing or not self.shows_overlay:
            return
        chapter = self.chapter_at(self.time)
        self.bar.refresh(
            self.time, self.duration,
            [s.time for s in self.checkpoints], self.playing,
            chapter=chapter.description if chapter is not None else None,
            hover=self._hover,
            marks=self.marks,
        )
        group = self.bar.mobject()
        if group not in self.scene.mobjects:
            self.scene.mobjects.append(group)

    def _draw(self) -> None:
        scene = self.scene
        # The clock the window paces itself by is set to the scene's, so that going forward
        # in time is not taken for frames to wait on, nor going back for frames to rush through
        scene.virtual_animation_start_time = scene.time
        scene.real_animation_start_time = time.time()
        self._show_overlay()
        self._notify()
        if scene.window is None and not self.force_enabled:
            return
        scene.draw_frame(force_draw=True)

    # Input, seen to by the window before the scene, see Window._dispatch_scene_event

    def handle_input(self, method_name: str, *args) -> bool:
        """True if the event was the timeline's, and is not to reach the scene"""
        if not self.enabled:
            return False
        if method_name == "on_key_press":
            return self._handle_key(*args)
        if method_name in ("on_mouse_press", "on_mouse_drag", "on_mouse_release"):
            if self._handle_mouse(method_name, *args):
                return True
        if method_name == "on_mouse_motion" and self.browsing and self.shows_overlay:
            fixed = self.scene.frame.to_fixed_frame_point(args[0])
            hovering = self.bar.contains(fixed)
            hover = None
            if hovering:
                # The name of the chapter under the mouse, above it, as a player shows
                chapter = self.chapter_at(self.bar.time_at(fixed, self.duration))
                if chapter is not None:
                    hover = (chapter.description, float(fixed[0]))
            changed = hover != self._hover or (hovering != self.bar.active and not self._dragging_bar)
            self._hover = hover
            if not self._dragging_bar:
                self.bar.active = hovering
            if changed:
                self._draw()
        if self.browsing and method_name in (
            "on_mouse_press", "on_mouse_drag", "on_mouse_release", "on_mouse_scroll", "on_key_press",
        ):
            self._touched = True
        return False

    def _handle_key(self, symbol: int, modifiers: int) -> bool:
        from datacut.config import manim_config
        bindings = manim_config.key_bindings or {}

        def binding(name: str, default: str) -> str:
            # The configuration answers anything it lacks with an empty dict
            value = bindings.get(name) if hasattr(bindings, "get") else None
            return value if isinstance(value, str) and value else default

        back = binding("timeline_back", ",")
        forward = binding("timeline_forward", ".")
        toggle = binding("timeline_toggle", "p")
        # Ctrl with Alt is AltGr, which is how many keyboards type [ and ]
        ctrl = bool(modifiers & Mods.CTRL_OR_CMD) and not (modifiers & Mods.ALT)
        shift = bool(modifiers & Mods.SHIFT)
        mark_in = binding("timeline_in", "[")
        mark_out = binding("timeline_out", "]")
        if symbol in (Keys.LEFT, Keys.RIGHT) and ctrl:
            if shift:
                self.go_to_first() if symbol == Keys.LEFT else self.go_live()
            else:
                self.step(-1 if symbol == Keys.LEFT else 1)
            return True
        if symbol == Keys.HOME and not ctrl:
            self.go_to_first()
            return True
        if symbol == Keys.END and not ctrl and self.browsing:
            self.go_live()
            return True
        if not ctrl and symbol < 0x110000:
            char = chr(symbol)
            if char == back:
                self.step_frames(-1)
                return True
            if char == forward:
                if self.browsing:
                    self.step_frames(1)
                return True
            if char == toggle and not shift:
                self.toggle()
                return True
            if char == "p" and shift:
                performance = getattr(self.scene, "performance", None)
                if performance is not None:
                    performance.toggle()
                return True
            if char == "o" and shift:
                recorder = getattr(self.scene, "recorder", None)
                if recorder is not None:
                    recorder.export_code()
                return True
            if char == "m" and shift:
                recorder = getattr(self.scene, "recorder", None)
                if recorder is not None:
                    recorder.toggle_playback()
                return True
            if char == "r" and shift:
                recorder = getattr(self.scene, "recorder", None)
                if recorder is not None:
                    recorder.toggle()
                    self._draw_live()
                return True
            if char == mark_in:
                self.set_mark(0)
                return True
            if char == mark_out:
                self.set_mark(1)
                return True
            if char == "e" and shift:
                self.export()
                return True
        if symbol in (Keys.DELETE, Keys.BACKSPACE) and shift and not ctrl and self.browsing:
            self.erase_future()
            return True
        if symbol == Keys.SPACE and self.browsing and not ctrl:
            self.toggle_playback()
            return True
        if self.browsing:
            self._touched = True
        return False

    def _handle_mouse(self, method_name: str, point, *rest) -> bool:
        if not self.browsing or not self.shows_overlay:
            self._dragging_bar = False
            return False
        fixed = self.scene.frame.to_fixed_frame_point(point)
        if method_name == "on_mouse_press":
            if self.bar.button_contains(fixed):
                self.toggle_playback()
                return True
            if self.bar.contains(fixed):
                self._dragging_bar = True
                self.bar.active = True
                self.pause()
                self.seek(self.bar.time_at(fixed, self.duration))
                return True
            return False
        if not self._dragging_bar:
            return False
        if method_name == "on_mouse_drag":
            self.seek(self.bar.time_at(fixed, self.duration))
        else:
            self._dragging_bar = False
            self.bar.active = self.bar.contains(fixed)
            self._draw()
        return True

    def describe(self) -> str:
        lines = []
        shown = self.position
        for n, cp in enumerate(self.checkpoints):
            mark = ">" if n == shown else " "
            lines.append(f"{mark} {n:3d}  t = {cp.time:7.2f}s  #{cp.index} {cp.label}")
        if self.browsing and shown == -1:
            lines.append(f">   at  t = {self.time:7.2f}s")
        lines.append(f"{'>' if not self.browsing else ' '}  now  t = {self.duration:7.2f}s")
        return "\n".join(lines)
