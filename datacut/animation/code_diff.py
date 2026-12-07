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
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Transform'

import re
from difflib import SequenceMatcher

from datacut.animation.composition import AnimationGroup
from datacut.animation.fading import FadeIn, FadeOut
from datacut.animation.transform import Transform
from datacut.constants import RIGHT, UL
from datacut.mobject.types.vectorized_mobject import VGroup
from datacut.utils.rate_functions import smooth, squish_rate_func

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable
    from datacut.typing import Annotated, Duration, Range, RateFunction
    from datacut.mobject.svg.text_mobject import Code
    from datacut.mobject.types.vectorized_mobject import VMobject
    from datacut.scene.scene import Scene

# Fractions of the run time each kind of change takes when staged: what goes leaves first,
# what stays moves, then what is new arrives
_REMOVE_WINDOW = (0.0, 0.4)
_MOVE_WINDOW = (0.2, 0.8)
_ADD_WINDOW = (0.6, 1.0)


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


def _match_tokens(s_tokens: list, t_tokens: list):
    """
    The glyph pairs of the tokens two versions of a line share, in order, and the glyphs
    of the source's and the target's other tokens.
    """
    matcher = SequenceMatcher(None, [t for t, _ in s_tokens], [t for t, _ in t_tokens], autojunk=False)
    pairs, kept_s, kept_t = [], set(), set()
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            pairs += list(zip(s_tokens[block.a + k][1], t_tokens[block.b + k][1]))
            kept_s.add(block.a + k)
            kept_t.add(block.b + k)
    gone = [g for k, (_, gs) in enumerate(s_tokens) if k not in kept_s for g in gs]
    new = [g for k, (_, gs) in enumerate(t_tokens) if k not in kept_t for g in gs]
    return pairs, gone, new


class TransformCode(AnimationGroup):
    """
    Animate one `Code` into another: lines kept as they were move to their new place, removed
    lines fade out and added lines fade in. In an edited line the tokens it keeps move too,
    and only the tokens that changed fade out or in; nothing morphs.
    """

    def __init__(
        self,
        source: Code,
        target: Code,
        align_to_source: bool = True,
        staged: bool = True,
        shift: Annotated[float, Range(0.0, 1.0, 0.05)] = 0.0,
        run_time: Duration = 2,
        rate_func: RateFunction = smooth,
        **kwargs,
    ):
        self.source = source
        self.target = target
        self._source_starting_copy = source.copy() if source is not target else None
        self.base_rate_func = rate_func
        self.staged = staged

        source_rows = source.get_line_glyphs()
        target_rows = target.get_line_glyphs()
        self.line_diff = diff_code_lines(source.get_source_lines(), target.get_source_lines())

        # Glyphs of what is kept move onto their counterparts; everything else fades. Kept
        # lines move whole; an edited line keeps the tokens it still has (x and = of
        # "x = 1" -> "x = 2") and only the rest fades out or in
        source_text = source.get_source_lines()
        target_text = target.get_source_lines()
        moved: list[tuple[VMobject, VMobject]] = []
        removed_lines: list[list[VMobject]] = []
        added_lines: list[list[VMobject]] = []
        for kind, i, j in self.line_diff:
            s_row = source_rows[i] if i is not None else []
            t_row = target_rows[j] if j is not None else []
            if kind == "equal" and len(s_row) == len(t_row):
                moved += [(s, t) for (_, s), (_, t) in zip(s_row, t_row)]
                continue
            gone, new = [g for _, g in s_row], [g for _, g in t_row]
            if kind in ("equal", "modified"):
                s_tokens = _token_glyphs(source_text[i], s_row)
                t_tokens = _token_glyphs(target_text[j], t_row)
                if s_tokens is not None and t_tokens is not None:
                    pairs, gone, new = _match_tokens(s_tokens, t_tokens)
                    moved += pairs
            if gone:
                removed_lines.append(gone)
            if new:
                added_lines.append(new)

        if align_to_source:
            self._align(source, target, moved)

        self.moved_pairs = moved
        self.removed_lines = removed_lines
        self.added_lines = added_lines
        self.removed_glyphs = [g for line in removed_lines for g in line]

        anims = []
        shift_vect = shift * RIGHT
        for line in removed_lines:
            anims.append(FadeOut(VGroup(*line), shift=shift_vect, rate_func=self._window(_REMOVE_WINDOW)))
        for s, t in moved:
            # The same glyph in a new place: a plain move
            anims.append(Transform(s, t, rate_func=self._window(_MOVE_WINDOW)))
        for line in added_lines:
            anims.append(FadeIn(VGroup(*line), shift=shift_vect, rate_func=self._window(_ADD_WINDOW)))
        if not anims:
            # Two empty programs: still an animation, of nothing
            anims.append(Transform(VGroup(), VGroup()))
        for anim in anims:
            anim.run_time = run_time

        super().__init__(*anims, run_time=run_time, lag_ratio=0, **kwargs)

    def _window(self, window: tuple[float, float]) -> Callable[[float], float]:
        if not self.staged:
            return self.base_rate_func
        return squish_rate_func(self.base_rate_func, *window)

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


__all__ = ["TransformCode", "diff_code_lines"]
