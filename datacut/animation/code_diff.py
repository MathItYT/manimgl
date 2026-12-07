"""
TransformCode: one version of a program turning into the next, as a code walkthrough shows
an edit. The two `Code` mobjects are compared line by line (difflib), and only three things
happen: what is kept moves to where it now sits, what is gone fades out, and what is new fades
in. An edited line is compared token by token: in "x = 1" -> "x = 2", x and = move (if they
need to) while only 1 fades out and 2 fades in. Nothing morphs.

    before = Code(OLD)
    after = Code(NEW)
    self.add(before)
    self.play(TransformCode(before, after))   # `after` is on screen once it is done

`after` is placed over `before` first (align_to_source), so a line that does not change does
not move unless lines above it were added or removed. Pass align_to_source=False to keep where
`after` was put.

On top of that, all opt-in:

- highlight=True flashes a band behind what changes: red behind the tokens about to go,
  before they fade out, green behind the new ones as they come in. The bands only fade.
- Line numbers (Code(..., line_numbers=True)) follow their lines while those keep their
  number; otherwise a number still in its place stays, and the rest fade out or in where
  they are, so the column never slides.
- focus=True dims every line that did not change, so the eye goes to the edit; the target
  stays dimmed, and `self.play(after.animate.unfocus())` brings it back.
- CodeSteps(v1, v2, v3, ...) (or TransformCode.chain) plays a whole tutorial's versions,
  one TransformCode after another, in a single animation.
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Transform'

import re
from difflib import SequenceMatcher

import numpy as np

from datacut.animation.animation import Animation
from datacut.animation.composition import AnimationGroup
from datacut.animation.fading import FadeIn, FadeOut
from datacut.animation.transform import Transform
from datacut.animation.update import UpdateFromAlphaFunc
from datacut.constants import GREEN, RED, RIGHT, UL
from datacut.mobject.geometry import RoundedRectangle
from datacut.mobject.types.vectorized_mobject import VGroup
from datacut.utils.rate_functions import linear, smooth, squish_rate_func
from datacut.utils.simple_functions import clip

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable
    from datacut.typing import (
        Annotated, Duration, Example, ManimColor, Opacity, Range, RateFunction,
    )
    from datacut.mobject.svg.text_mobject import Code
    from datacut.mobject.types.vectorized_mobject import VMobject
    from datacut.scene.scene import Scene

# Fractions of the run time each kind of change takes when staged: what goes leaves first,
# what stays moves, then what is new arrives
_REMOVE_WINDOW = (0.0, 0.4)
_MOVE_WINDOW = (0.2, 0.8)
_ADD_WINDOW = (0.6, 1.0)
# With highlights, the bands need a moment of their own: the band behind what goes shows
# up before it starts fading, the band behind what comes stays a moment after
_HIGHLIGHT_IN = 0.15
_HIGHLIGHT_REMOVE_WINDOW = (_HIGHLIGHT_IN, 0.4)
_HIGHLIGHT_ADD_WINDOW = (0.6, 0.85)
# Not staged: everything at once, between the band coming up and going down
_HIGHLIGHT_UNSTAGED_WINDOW = (_HIGHLIGHT_IN, 0.85)


def diff_code_lines(
    source_lines: list[str], target_lines: list[str], similarity: float = 0.5
) -> list[tuple[str, int | None, int | None]]:
    """
    How the lines of one program became those of another, as (kind, source index, target
    index) with kind "equal", "modified", "removed" or "added". Lines are compared without
    their indentation, so a re-indented line counts as kept (and moves). Within a replaced
    block, lines whose similarity reaches `similarity` are paired as modified, in order.
    """
    a = [line.strip() for line in source_lines]
    b = [line.strip() for line in target_lines]
    out: list[tuple[str, int | None, int | None]] = []
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            out += [("equal", i, j) for i, j in zip(range(i1, i2), range(j1, j2))]
        elif tag == "delete":
            out += [("removed", i, None) for i in range(i1, i2)]
        elif tag == "insert":
            out += [("added", None, j) for j in range(j1, j2)]
        else:
            next_j = j1
            for i in range(i1, i2):
                best, best_ratio = None, similarity
                for j in range(next_j, j2):
                    ratio = SequenceMatcher(None, a[i], b[j], autojunk=False).ratio()
                    if ratio >= best_ratio:
                        best, best_ratio = j, ratio
                if best is None:
                    out.append(("removed", i, None))
                    continue
                out += [("added", None, j) for j in range(next_j, best)]
                out.append(("modified", i, best))
                next_j = best + 1
            out += [("added", None, j) for j in range(next_j, j2)]
    return out


# A token: a name, a number, a string literal, or any other single character
_TOKEN = re.compile(r"""[A-Za-z_]\w*|\d+(?:\.\d+)?|"[^"\n]*"?|'[^'\n]*'?|\S""")


def _token_glyphs(line: str, row: list) -> list[tuple[str, list]] | None:
    """
    A line's tokens with their glyphs, (token, glyphs), from the line's text and its row of
    (char, glyph) for its visible characters; None when the two do not agree.
    """
    tokens = [m.group() for m in _TOKEN.finditer(line)]
    chars = [c for t in tokens for c in t if not c.isspace()]
    if chars != [c for c, _ in row]:
        return None
    out, k = [], 0
    for token in tokens:
        n = sum(1 for c in token if not c.isspace())
        out.append((token, [g for _, g in row[k:k + n]]))
        k += n
    return out


def _runs(tokens: list, kept: set[int]) -> list[list]:
    # The glyphs of the tokens not kept, in runs of tokens next to each other
    runs, current = [], []
    for k, (_, glyphs) in enumerate(tokens):
        if k in kept:
            if current:
                runs.append(current)
            current = []
        else:
            current = current + list(glyphs)
    if current:
        runs.append(current)
    return [run for run in runs if run]


def _match_tokens(s_tokens: list, t_tokens: list):
    """
    The glyph pairs of the tokens two versions of a line share, in order, and the glyphs
    of the source's and the target's other tokens, in runs of neighbouring tokens.
    """
    matcher = SequenceMatcher(None, [t for t, _ in s_tokens], [t for t, _ in t_tokens], autojunk=False)
    pairs, kept_s, kept_t = [], set(), set()
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            pairs += list(zip(s_tokens[block.a + k][1], t_tokens[block.b + k][1]))
            kept_s.add(block.a + k)
            kept_t.add(block.b + k)
    return pairs, _runs(s_tokens, kept_s), _runs(t_tokens, kept_t)


def _line_band(code: Code) -> Callable[[int], tuple[float, float]]:
    """
    Where a line of `code` sits, as k -> (y of its middle, height of its band). Lines are
    evenly spaced, so a straight line fitted through the middles of those that draw
    something gives every line the same band, whatever characters it has.
    """
    ks, ys, hs = [], [], []
    for k, (number, row) in enumerate(code._glyph_rows()):
        glyphs = [g for _, g in (*number, *row)]
        if glyphs:
            top = max(g.get_top()[1] for g in glyphs)
            bottom = min(g.get_bottom()[1] for g in glyphs)
            ks.append(k)
            ys.append((top + bottom) / 2)
            hs.append(top - bottom)
    if len(ks) >= 2:
        slope, intercept = np.polyfit(ks, ys, 1)
        height = 0.92 * abs(slope)
    elif ks:
        slope, intercept = 0.0, ys[0] - 0.0 * ks[0]
        height = 1.15 * hs[0]
    else:
        slope, intercept, height = 0.0, 0.0, 0.3
    return lambda k: (intercept + slope * k, height)


def _highlight_band(glyphs: list, band: tuple[float, float], color: ManimColor) -> RoundedRectangle:
    # A band behind some glyphs of one line, as tall as the line, invisible until flashed
    y, height = band
    left = min(g.get_left()[0] for g in glyphs)
    right = max(g.get_right()[0] for g in glyphs)
    pad = 0.12 * height
    rect = RoundedRectangle(
        width=right - left + 2 * pad, height=height, corner_radius=0.18 * height,
        fill_color=color, fill_opacity=0.0, stroke_width=0,
    )
    rect.move_to(np.array([(left + right) / 2, y, 0.0]))
    return rect


class TransformCode(AnimationGroup):
    """
    Animate one `Code` into another: lines kept as they were move to their new place, removed
    lines fade out and added lines fade in. In an edited line the tokens it keeps move too,
    and only the tokens that changed fade out or in; nothing morphs. Optionally flashes what
    changes (highlight), dims what did not (focus), and carries line numbers along.
    """

    def __init__(
        self,
        source: Code,
        target: Code,
        align_to_source: bool = True,
        staged: bool = True,
        shift: Annotated[float, Range(0.0, 1.0, 0.05)] = 0.0,
        # A band flashed behind what changes: removed tokens before they go, new ones as
        # they come. One color for both, or None for red behind removals, green behind
        # additions
        highlight: bool = False,
        highlight_color: ManimColor | None = None,
        highlight_opacity: Opacity = 0.35,
        # Dim the lines that did not change; the target stays so, until unfocus()
        focus: bool = False,
        dim_opacity: Opacity = 0.3,
        run_time: Duration = 2,
        rate_func: RateFunction = smooth,
        **kwargs,
    ):
        self.source = source
        self.target = target
        self._source_starting_copy = source.copy() if source is not target else None
        self.base_rate_func = rate_func
        self.staged = staged
        self.highlight = highlight

        source_rows = source.get_line_glyphs()
        target_rows = target.get_line_glyphs()
        source_text = source.get_source_lines()
        target_text = target.get_source_lines()
        self.line_diff = diff_code_lines(source_text, target_text)

        # Glyphs of what is kept move onto their counterparts; everything else fades. Kept
        # lines move whole; an edited line keeps the tokens it still has (x and = of
        # "x = 1" -> "x = 2") and only the rest fades out or in
        moved: list[tuple[VMobject, VMobject]] = []
        removed_lines: list[list[VMobject]] = []
        added_lines: list[list[VMobject]] = []
        # (line index, glyphs) of each run of neighbouring tokens that goes or comes
        removed_runs: list[tuple[int, list[VMobject]]] = []
        added_runs: list[tuple[int, list[VMobject]]] = []
        changed_lines: list[int] = []
        for kind, i, j in self.line_diff:
            if j is not None and not (kind == "equal" and source_text[i] == target_text[j]):
                changed_lines.append(j)
            s_row = source_rows[i] if i is not None else []
            t_row = target_rows[j] if j is not None else []
            if kind == "equal" and len(s_row) == len(t_row):
                moved += [(s, t) for (_, s), (_, t) in zip(s_row, t_row)]
                continue
            gone, new = [g for _, g in s_row], [g for _, g in t_row]
            gone_runs, new_runs = [gone], [new]
            if kind in ("equal", "modified"):
                s_tokens = _token_glyphs(source_text[i], s_row)
                t_tokens = _token_glyphs(target_text[j], t_row)
                if s_tokens is not None and t_tokens is not None:
                    pairs, gone_runs, new_runs = _match_tokens(s_tokens, t_tokens)
                    moved += pairs
                    gone = [g for run in gone_runs for g in run]
                    new = [g for run in new_runs for g in run]
            if gone:
                removed_lines.append(gone)
                removed_runs += [(i, run) for run in gone_runs if run]
            if new:
                added_lines.append(new)
                added_runs += [(j, run) for run in new_runs if run]

        # Line numbers: a kept line that keeps its number takes it along; then a number
        # still where it was stays there, whatever line is next to it now (lines added in
        # the middle push the code down, not the column); the rest fade, in place
        number_matcher = self._NumberMatcher(source, target, self.line_diff)

        if align_to_source:
            self._align(source, target, moved or number_matcher.pairs)
        number_pairs, removed_numbers, added_numbers = number_matcher.finish()

        if focus and changed_lines:
            target.focus_lines(changed_lines, dim_opacity)

        self.moved_pairs = moved
        self.removed_lines = removed_lines
        self.added_lines = added_lines
        self.removed_glyphs = [g for line in removed_lines for g in line]
        self.number_pairs = number_pairs
        self.removed_numbers = removed_numbers
        self.added_numbers = added_numbers
        self.changed_lines = changed_lines

        if highlight:
            remove_window = _HIGHLIGHT_REMOVE_WINDOW if staged else _HIGHLIGHT_UNSTAGED_WINDOW
            add_window = _HIGHLIGHT_ADD_WINDOW if staged else _HIGHLIGHT_UNSTAGED_WINDOW
        else:
            remove_window, add_window = _REMOVE_WINDOW, _ADD_WINDOW
        remove_rate = self._window(remove_window)
        add_rate = self._window(add_window)
        move_rate = self._window(_MOVE_WINDOW) if staged else rate_func

        anims = []
        self.highlight_bands = VGroup()
        if highlight:
            # First, so the bands are drawn behind the glyphs
            removed_color = highlight_color or RED
            added_color = highlight_color or GREEN
            source_band, target_band = _line_band(source), _line_band(target)
            for i, run in removed_runs:
                band = _highlight_band(run, source_band(i), removed_color)
                anims.append(self._flash_out(band, remove_rate, highlight_opacity))
            for j, run in added_runs:
                band = _highlight_band(run, target_band(j), added_color)
                anims.append(self._flash_in(band, add_rate, add_window[1], highlight_opacity))
            self.highlight_bands.add(*(anim.mobject for anim in anims))

        shift_vect = shift * RIGHT
        for line in removed_lines:
            anims.append(FadeOut(VGroup(*line), shift=shift_vect, rate_func=remove_rate))
        for line in removed_numbers:
            anims.append(FadeOut(VGroup(*line), rate_func=remove_rate))
        for s, t in [*moved, *number_pairs]:
            # The same glyph in a new place: a plain move
            anims.append(Transform(s, t, rate_func=move_rate))
        for line in added_lines:
            anims.append(FadeIn(VGroup(*line), shift=shift_vect, rate_func=add_rate))
        for line in added_numbers:
            anims.append(FadeIn(VGroup(*line), rate_func=add_rate))
        if not anims:
            # Two empty programs: still an animation, of nothing
            anims.append(Transform(VGroup(), VGroup()))
        for anim in anims:
            anim.run_time = run_time

        super().__init__(*anims, run_time=run_time, lag_ratio=0, **kwargs)

    @classmethod
    def chain(cls, *codes: Code, **kwargs) -> CodeSteps:
        """
        One version of a program after another, codes[0] into codes[1] into codes[2]...,
        as a single animation: CodeSteps(*codes, **kwargs), see there.
        """
        return CodeSteps(*codes, **kwargs)

    class _NumberMatcher:
        """
        Which line numbers of two programs are the same glyphs. In two rounds, as the
        second needs the target where it will be: first, at once, the number of each kept
        or edited line whose number did not change; then, by `finish`, the same number
        still in the same place.
        """

        def __init__(self, source: Code, target: Code, line_diff: list):
            self.s_rows = [[g for _, g in row] for row in source.get_line_number_glyphs()]
            self.t_rows = [[g for _, g in row] for row in target.get_line_number_glyphs()]
            self.s_labels = source._number_labels()
            self.t_labels = target._number_labels()
            self.pairs: list[tuple[VMobject, VMobject]] = []
            self.s_used: set[int] = set()
            self.t_used: set[int] = set()
            for kind, i, j in line_diff:
                if i is not None and j is not None:
                    self._pair_if(i, j, lambda s, t: True)

        def _pair_if(self, i: int, j: int, condition) -> bool:
            s, t = self.s_rows[i], self.t_rows[j]
            if not s or not t or i in self.s_used or j in self.t_used:
                return False
            if self.s_labels[i] != self.t_labels[j] or not condition(s, t):
                return False
            self.pairs += list(zip(s, t))
            self.s_used.add(i)
            self.t_used.add(j)
            return True

        def finish(self):
            def in_place(s, t):
                tolerance = 0.5 * max(g.get_height() for g in s)
                return np.linalg.norm(VGroup(*s).get_center() - VGroup(*t).get_center()) < tolerance
            s_by_label = {label: i for i, label in enumerate(self.s_labels) if label}
            for j, label in enumerate(self.t_labels):
                i = s_by_label.get(label)
                if i is not None:
                    self._pair_if(i, j, in_place)
            removed = [row for i, row in enumerate(self.s_rows) if row and i not in self.s_used]
            added = [row for j, row in enumerate(self.t_rows) if row and j not in self.t_used]
            return self.pairs, removed, added

    def _window(self, window: tuple[float, float]) -> Callable[[float], float]:
        if not self.staged and not self.highlight:
            return self.base_rate_func
        return squish_rate_func(self.base_rate_func, *window)

    @staticmethod
    def _flash_out(band: VMobject, fade: Callable[[float], float], peak: float) -> Animation:
        # Comes up quickly, then goes with what it is behind
        def update(mob, alpha):
            rise = smooth(clip(alpha / _HIGHLIGHT_IN, 0, 1))
            mob.set_fill(opacity=peak * rise * (1 - fade(alpha)))
        return UpdateFromAlphaFunc(band, update, rate_func=linear)

    @staticmethod
    def _flash_in(band: VMobject, appear: Callable[[float], float], hold_until: float, peak: float) -> Animation:
        # Comes with what it is behind, then fades once that is in
        def update(mob, alpha):
            fall = smooth(clip((alpha - hold_until) / max(1 - hold_until, 1e-6), 0, 1))
            mob.set_fill(opacity=peak * appear(alpha) * (1 - fall))
        return UpdateFromAlphaFunc(band, update, rate_func=linear)

    @staticmethod
    def _align(source: Code, target: Code, moved: list[tuple[VMobject, VMobject]]) -> None:
        # Over the first glyph kept as it was, so what does not change stays still; failing
        # that, top left corner over top left corner
        if moved:
            s, t = moved[0]
            target.shift(s.get_center() - t.get_center())
        elif len(source.submobjects) and len(target.submobjects):
            target.move_to(source.get_corner(UL), UL)

    def clean_up_from_scene(self, scene: Scene) -> None:
        super().clean_up_from_scene(scene)
        scene.remove(self.mobject, self.source)
        if self._source_starting_copy is not None:
            self.source.become(self._source_starting_copy)
        scene.add(self.target)

    # Drawn by hand: a frame of two programs' glyphs reads as specks at 24 pixels. A line
    # kept and moving, one fading out and one fading in, as diffs show it
    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<text x="2.5" y="7.5" fill="#DDDDDD" font-size="6" font-weight="700" font-family="monospace">f(x)</text>'
        '<path d="M15.5 3.5l3 2.2-3 2.2" stroke="#58C4DD" stroke-width="1.1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<text x="2.5" y="14.5" fill="#FF4689" font-size="6" font-weight="700" font-family="monospace">x+1</text>'
        '<path d="M15 12.5h5" stroke="#58C4DD" stroke-width="1.1" fill="none" stroke-linecap="round"/>'
        '<rect x="1" y="16.6" width="1.4" height="5.4" rx="0.5" fill="#34D399"/>'
        '<text x="3.5" y="21.5" fill="#FFFF00" font-size="6" font-weight="700" font-family="monospace">x*y</text>'
        '</svg>'
    )


class CodeSteps(Animation):
    """
    A program written step by step: each version of it turns into the next with
    TransformCode, one after another, in one animation. The first must be on screen; the
    last is once it is done.

        v1, v2, v3 = Code(A), Code(B), Code(C)
        self.add(v1)
        self.play(CodeSteps(v1, v2, v3, highlight=True))

    Each step takes `step_time`, with `pause` between steps; the options of TransformCode
    (highlight, focus, shift...) apply to every step.
    """

    def __init__(
        self,
        # The version on screen, then the ones it becomes, in order
        first: Code | list[Code],
        *versions: Annotated[Code, Example('Code("x = 2"), Code("x = 2\\ny = x * 3")')],
        step_time: Annotated[float, Range(0.2, 5.0, 0.1)] = 2.0,
        pause: Annotated[float, Range(0.0, 3.0, 0.1)] = 0.5,
        align_to_source: bool = True,
        staged: bool = True,
        shift: Annotated[float, Range(0.0, 1.0, 0.05)] = 0.0,
        highlight: bool = False,
        highlight_color: ManimColor | None = None,
        highlight_opacity: Opacity = 0.35,
        focus: bool = False,
        dim_opacity: Opacity = 0.3,
        rate_func: RateFunction = smooth,
        run_time: Duration | None = None,
        **kwargs,
    ):
        # A list of versions works as well as the versions one by one
        codes = (*first, *versions) if isinstance(first, (list, tuple)) else (first, *versions)
        if len(codes) < 2:
            raise ValueError("CodeSteps needs at least two versions of the program")
        self.codes = list(codes)
        # Built in order: each version is placed over the one before, which already is over
        # the one before it
        self.steps = [
            TransformCode(
                a, b, align_to_source=align_to_source, staged=staged, shift=shift,
                highlight=highlight, highlight_color=highlight_color,
                highlight_opacity=highlight_opacity, focus=focus, dim_opacity=dim_opacity,
                run_time=step_time, rate_func=rate_func,
            )
            for a, b in zip(self.codes, self.codes[1:])
        ]
        self.step_time = step_time
        self.pause = pause
        self.starts = [k * (step_time + pause) for k in range(len(self.steps))]
        self.natural_time = self.starts[-1] + step_time
        # What is drawn: the active step's glyphs and bands, swapped as steps go by
        self.stage = VGroup()
        super().__init__(
            self.stage,
            run_time=self.natural_time if run_time is None else run_time,
            rate_func=linear,
            **kwargs,
        )

    def begin(self) -> None:
        if self.time_span is not None:
            self.run_time = max(self.time_span[1], self.run_time)
        # Every step at its start, from the last to the first: a step's start puts the
        # glyphs it moves at rest and the ones it brings in faded, and a version is moved
        # by the step after it but brought in by its own, which has to win
        for step in reversed(self.steps):
            step.begin()
        self.active_index = None
        self._first_opacities = [
            (g, g.get_fill_opacity(), g.get_stroke_opacities().copy())
            for g in self.codes[0].family_members_with_points()
        ]
        self._first_hidden = False
        # Left empty for the scene to add it, see Scene.begin_animations: a stage holding
        # nothing but what is on screen would not be
        self.stage.set_submobjects([])

    def interpolate(self, alpha: float) -> None:
        time = self.time_spanned_alpha(alpha) * self.natural_time
        index = max(k for k, start in enumerate(self.starts) if start <= time or k == 0)
        if index != self.active_index:
            # Steps before at their end and steps after at their start, the active one last
            for step in self.steps[:index]:
                step.interpolate(1.0)
            for step in reversed(self.steps[index + 1:]):
                step.interpolate(0.0)
            self.active_index = index
            self.stage.set_submobjects([self.steps[index].mobject])
            # The first version is in the scene on its own: once its step is over, what it
            # became is drawn by the next step's glyphs, so it hides, and shows again should
            # time go back to its step
            self._show_first(index == 0)
        sub_alpha = clip((time - self.starts[index]) / self.step_time, 0, 1)
        self.steps[index].interpolate(sub_alpha)

    def _show_first(self, shown: bool) -> None:
        if not shown:
            # Every time: putting its step at its end above has shown it again
            self.codes[0].set_opacity(0.0)
        elif self._first_hidden:
            for glyph, fill, stroke in self._first_opacities:
                glyph.set_fill(opacity=fill, recurse=False)
                glyph.set_stroke(opacity=stroke, recurse=False)
        self._first_hidden = not shown

    def finish(self) -> None:
        for step in self.steps:
            step.finish()
        self.active_index = None

    def update_reference_mobjects(self, dt: float, frame_rate: float | None = None) -> None:
        pass

    def clean_up_from_scene(self, scene: Scene) -> None:
        scene.remove(self.stage, self.codes[0])
        for step in self.steps:
            if step._source_starting_copy is not None:
                step.source.become(step._source_starting_copy)
        scene.add(self.codes[-1])

    # Drawn by hand, as TransformCode's: played on code, its frames are specks at 24 pixels.
    # Three versions of a program, each a line longer than the one before, the new line in
    # green, as a tutorial writes it
    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="1" y="5" width="5.5" height="1.6" rx="0.6" fill="#DDDDDD"/>'
        '<path d="M7.2 11l1 1-1 1" stroke="#58C4DD" stroke-width="0.9" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect x="9" y="5" width="5.5" height="1.6" rx="0.6" fill="#DDDDDD"/>'
        '<rect x="10.2" y="8.6" width="4.3" height="1.6" rx="0.6" fill="#34D399"/>'
        '<path d="M15.2 11l1 1-1 1" stroke="#58C4DD" stroke-width="0.9" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect x="17" y="5" width="5.5" height="1.6" rx="0.6" fill="#DDDDDD"/>'
        '<rect x="18.2" y="8.6" width="4.3" height="1.6" rx="0.6" fill="#DDDDDD"/>'
        '<rect x="18.2" y="12.2" width="3.6" height="1.6" rx="0.6" fill="#34D399"/>'
        '<rect x="1" y="18" width="22" height="1.2" rx="0.6" fill="#58C4DD" fill-opacity="0.35"/>'
        '<circle cx="3.7" cy="18.6" r="1.3" fill="#58C4DD"/>'
        '<circle cx="11.7" cy="18.6" r="1.3" fill="#58C4DD"/>'
        '<circle cx="19.7" cy="18.6" r="1.3" fill="#58C4DD"/>'
        '</svg>'
    )


__all__ = ["TransformCode", "CodeSteps", "diff_code_lines"]
