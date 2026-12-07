"""
TransformCode, see datacut/animation/code_diff.py: which lines of a program are kept, removed,
added or edited, which glyph is which character, and that a played transform leaves the new
program on screen where the old one was.
"""
from __future__ import annotations

import numpy as np
import pytest

from datacut.animation.code_diff import TransformCode, diff_code_lines
from datacut.mobject.svg.text_mobject import Code
from datacut.scene.scene import Scene

OLD = "def f(x):\n    return x + 1\n\nprint(f(2))\n"
NEW = "def f(x, y):\n    z = x * y\n    return z + 1\n\nprint(f(2, 3))\n"


def make_scene(skip: bool = False) -> Scene:
    return Scene(
        window=None,
        camera_config={"resolution": (160, 90), "fps": 10},
        file_writer_config={"write_to_movie": False, "quiet": True},
        show_animation_progress=False,
        skip_animations=skip,
    )


def test_line_diff_kinds():
    diff = diff_code_lines(OLD.rstrip("\n").split("\n"), NEW.rstrip("\n").split("\n"))
    assert diff == [
        ("modified", 0, 0),
        ("added", None, 1),
        ("modified", 1, 2),
        ("equal", 2, 3),
        ("modified", 3, 4),
    ]


def test_reindented_line_is_kept_and_a_rewritten_one_is_not():
    diff = diff_code_lines(["x = 1", "y = 2"], ["if True:", "    x = 1", "total = sum(values)"])
    assert ("equal", 0, 1) in diff
    assert ("removed", 1, None) in diff
    assert ("added", None, 0) in diff and ("added", None, 2) in diff


def test_glyphs_per_line_follow_the_source():
    code = Code(OLD)
    rows = code.get_line_glyphs()
    assert [len(r) for r in rows] == [8, 9, 0, 11]
    assert "".join(c for c, _ in rows[0]) == "deff(x):"
    # Glyphs of a line sit on one row, each line below the one before
    ys = [np.mean([g.get_center()[1] for _, g in r]) for r in rows if r]
    assert ys == sorted(ys, reverse=True)
    assert len(code.get_lines()) == 4 and len(code.get_line(1)) == 9


def test_glyphs_by_position_when_counts_disagree():
    code = Code(OLD)
    chars = [[c for c in line if not c.isspace()] for line in code.get_source_lines()]
    rows = Code._line_glyphs_by_position(chars, list(code.submobjects))
    assert [len(r) for r in rows] == [8, 9, 0, 11]
    assert rows[3][0][0] == "p"


KEEP_OLD = "a = 1\nb = 2\nprint(a)\n"
KEEP_NEW = "a = 1\nc = 3\nb = 2\nprint(a + c)\n"


def test_kept_lines_move_and_the_rest_fades():
    anim = TransformCode(Code(KEEP_OLD), Code(KEEP_NEW))
    # "a = 1" and "b = 2" are kept (b moves down a line), "c = 3" is new, and the edited
    # print keeps print ( a ) while only "+ c" fades in: nothing morphs
    assert len(anim.moved_pairs) == 6 + 8
    assert anim.removed_lines == []
    assert [len(l) for l in anim.added_lines] == [3, 2]
    for s, t in anim.moved_pairs:
        assert s.has_same_shape_as(t)
    kinds = {type(x).__name__ for x in anim.animations}
    assert kinds == {"FadeIn", "Transform"}


def test_edited_lines_keep_their_unchanged_tokens():
    # The case of every line edited: x and = stay, 1 -> 2 fades, and print(x) -> print(y)
    # keeps print ( ) while only x -> y fades
    anim = TransformCode(Code("x = 1\nprint(x)"), Code("x = 2\ny = x * 3\nprint(y)"))
    assert len(anim.moved_pairs) == 2 + 7
    assert [len(l) for l in anim.removed_lines] == [1, 1]
    assert [len(l) for l in anim.added_lines] == [1, 5, 1]


def test_tokens_not_characters_are_matched():
    # "result" and "return" share letters, but no glyph of one becomes a glyph of the other
    anim = TransformCode(Code("return x"), Code("result = x"))
    assert len(anim.moved_pairs) == 1               # only the x
    assert [len(l) for l in anim.removed_lines] == [6]
    assert [len(l) for l in anim.added_lines] == [7]


def test_rewritten_lines_fade_whole():
    anim = TransformCode(Code("a = 1"), Code("print('hello world')"))
    assert anim.moved_pairs == []
    assert [len(l) for l in anim.removed_lines] == [3]


def test_kept_glyph_does_not_move():
    before, after = Code(KEEP_OLD), Code(KEEP_NEW).shift(3 * np.array([1.0, -1.0, 0.0]))
    anim = TransformCode(before, after)
    s, t = anim.moved_pairs[0]          # "a" of the first line, which stays in place
    assert np.allclose(s.get_center(), t.get_center(), atol=1e-6)


@pytest.mark.parametrize("skip", [False, True], ids=["frames", "skipping"])
def test_played_transform_leaves_the_target(skip):
    scene = make_scene(skip)
    before, after = Code(OLD), Code(NEW)
    scene.add(before)
    scene.play(TransformCode(before, after), run_time=1)
    assert after in scene.mobjects and before not in scene.mobjects
    # The source is put back as it was, so it can be used again
    assert len(before.submobjects) == 28


def test_identical_programs():
    anim = TransformCode(Code(OLD), Code(OLD))
    assert anim.removed_glyphs == [] and anim.added_lines == []
    assert len(anim.moved_pairs) == 28
