"""
TransformCode, see datacut/animation/code_diff.py: which lines of a program are kept, removed,
added or edited, which glyph is which character, and that a played transform leaves the new
program on screen where the old one was.
"""
from __future__ import annotations

import numpy as np
import pytest

from datacut.animation.code_diff import CodeSteps, TransformCode, diff_code_lines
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


def test_line_numbers_are_glyphs_of_their_own():
    code = Code(KEEP_OLD, line_numbers=True)
    numbers = code.get_line_number_glyphs()
    assert ["".join(c for c, _ in row) for row in numbers] == ["1", "2", "3"]
    # The code's glyphs are what they were without numbers
    assert [len(r) for r in code.get_line_glyphs()] == [len(r) for r in Code(KEEP_OLD).get_line_glyphs()]
    # Each number sits on its line's row, left of it
    for row_number, row in zip(numbers, code.get_line_glyphs()):
        digit = row_number[-1][1]
        assert digit.get_right()[0] < row[0][1].get_left()[0]
        assert abs(digit.get_center()[1] - row[0][1].get_center()[1]) < 0.15
    assert len(code.get_line_numbers()) == 3
    wide = Code("\n".join(f"x{i} = {i}" for i in range(12)), line_numbers=True, first_line_number=0)
    assert "".join(c for c, _ in wide.get_line_number_glyphs()[-1]) == "11"


def test_line_numbers_stay_in_their_column():
    anim = TransformCode(Code(KEEP_OLD, line_numbers=True), Code(KEEP_NEW, line_numbers=True))
    # A line added in the middle pushes the code down, not the column: 1, 2 and 3 stay
    # where they are and 4 comes in. The code is diffed as without numbers
    assert len(anim.number_pairs) == 3 and [len(n) for n in anim.added_numbers] == [1]
    assert anim.removed_numbers == []
    assert len(anim.moved_pairs) == 6 + 8
    for s, t in anim.number_pairs:
        assert np.allclose(s.get_center(), t.get_center(), atol=1e-6)
    shrink = TransformCode(Code(KEEP_NEW, line_numbers=True), Code(KEEP_OLD, line_numbers=True))
    assert [len(n) for n in shrink.removed_numbers] == [1] and shrink.added_numbers == []


def test_renumbered_lines_fade_their_numbers_in_place():
    # Lines added on top: the code stays still, so 1 and 2 next to it fade out where they
    # are and 3 and 4 fade in there; nothing in the column slides
    anim = TransformCode(Code("a = 1\nb = 2", line_numbers=True), Code("import x\n\na = 1\nb = 2", line_numbers=True))
    assert anim.number_pairs == []
    assert len(anim.removed_numbers) == 2 and len(anim.added_numbers) == 4
    for s, t in anim.moved_pairs:
        assert np.allclose(s.get_center(), t.get_center(), atol=1e-6)


def test_kept_numbers_move_with_their_lines():
    before = Code("a = 1\nb = 2", line_numbers=True)
    after = Code("a = 1\nb = 3", line_numbers=True).shift(2 * np.array([1.0, -1.0, 0.0]))
    anim = TransformCode(before, after, align_to_source=False)
    assert len(anim.number_pairs) == 2
    for s, t in anim.number_pairs:
        # (give or take how the glyphs of 2 and 3 move the box of the program)
        assert np.allclose(t.get_center() - s.get_center(), [2, -2, 0], atol=0.02)


def test_highlight_flashes_bands_and_morphs_nothing():
    anim = TransformCode(Code("x = 1\nprint(x)"), Code("x = 2\nprint(x)"), highlight=True)
    # One band behind the 1 that goes, one behind the 2 that comes
    assert len(anim.highlight_bands) == 2
    kinds = {type(x).__name__ for x in anim.animations}
    assert kinds == {"UpdateFromAlphaFunc", "FadeOut", "FadeIn", "Transform"}
    for s, t in anim.moved_pairs:
        assert s.has_same_shape_as(t)
    anim.begin()
    opacities = []
    for alpha in np.linspace(0, 1, 21):
        anim.interpolate(alpha)
        opacities.append([b.get_fill_opacity() for b in anim.highlight_bands])
    removed, added = np.array(opacities).T
    # Each band comes up and goes again: the removal's first, the addition's last
    assert removed[0] == 0 and removed.max() > 0.2 and removed[-1] == 0
    assert added[0] == 0 and added.max() > 0.2 and added[-1] < 1e-6
    assert removed.argmax() < added.argmax()


def test_focus_dims_what_did_not_change():
    before, after = Code(KEEP_OLD), Code(KEEP_NEW)
    anim = TransformCode(before, after, focus=True)
    assert anim.changed_lines == [1, 3]
    rows = after.get_line_glyphs()
    assert all(g.get_fill_opacity() == pytest.approx(0.3) for _, g in rows[0] + rows[2])
    assert all(g.get_fill_opacity() == pytest.approx(1.0) for _, g in rows[1] + rows[3])
    after.unfocus()
    assert all(g.get_fill_opacity() == pytest.approx(1.0) for g in after.submobjects)


@pytest.mark.parametrize("skip", [False, True], ids=["frames", "skipping"])
def test_code_steps_leave_the_last_version(skip):
    scene = make_scene(skip)
    versions = [Code(KEEP_OLD, line_numbers=True), Code(KEEP_NEW, line_numbers=True), Code(OLD, line_numbers=True)]
    counts = [len(v.submobjects) for v in versions]
    scene.add(versions[0])
    steps = TransformCode.chain(*versions, highlight=True, focus=True, step_time=1, pause=0.5)
    assert isinstance(steps, CodeSteps)
    assert steps.get_run_time() == pytest.approx(2.5)
    scene.play(steps)
    assert versions[-1] in scene.mobjects
    assert versions[0] not in scene.mobjects and steps.stage not in scene.mobjects
    # The versions before are put back as they were, and the first shows again
    assert [len(v.submobjects) for v in versions] == counts
    assert all(g.get_fill_opacity() == pytest.approx(1.0) for g in versions[0].submobjects)


def test_code_steps_go_back_in_time():
    versions = [Code("a = 1"), Code("a = 1\nb = 2"), Code("a = 1\nb = 2\nc = 3"), Code("a = 1\nc = 3")]
    steps = CodeSteps(versions, step_time=1, pause=0)
    steps.begin()
    first = versions[0].submobjects[0].get_center().copy()
    # Once its step is over the first version, which the scene draws, is hidden: what it
    # became is drawn by the steps after
    for alpha in (0.5, 0.9, 1.0):
        steps.interpolate(alpha)
        assert all(g.get_fill_opacity() == 0 for g in versions[0].submobjects)
    steps.interpolate(0.0)
    # Back at the start: the first version whole and where it was, the second's new line
    # not in yet
    assert versions[0].submobjects[0].get_fill_opacity() == pytest.approx(1.0)
    assert np.allclose(versions[0].submobjects[0].get_center(), first)
    assert all(g.get_fill_opacity() == 0 for _, g in versions[1].get_line_glyphs()[1])
