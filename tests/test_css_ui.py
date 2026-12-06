"""CSS engine for UI animations: easings, values, transforms, transitions, keyframes,
text animators, components and the Visual Editor's CSS operations."""
import sys

if not any(a in sys.argv for a in ("-w", "--write_file")):
    sys.argv = [sys.argv[0], "-w"]

import numpy as np
import pytest

import manimlib  # noqa: F401  (configures manimlib before the imports below)
from manimlib import Circle, HStack, Scene, Square, Tex, Text, VStack, VGroup
from manimlib.css import (
    add_class, apply_css, get_computed_style, remove_class, set_classes, set_state,
    text_animate, text_glyphs, text_units, transition_class, ui_animate,
)
from manimlib.css.easing import parse_easing
from manimlib.css.gradients import parse_css_color_strict
from manimlib.css.values import interpolate_css_value
from manimlib.layout import Avatar, Badge, Button, ProgressBar, Toast, Toggle


def test_easings():
    assert parse_easing("linear")(0.3) == pytest.approx(0.3)
    ease = parse_easing("cubic-bezier(.34, 1.56, .64, 1)")
    assert max(ease(t / 50) for t in range(51)) > 1.0  # overshoots
    assert parse_easing("steps(4)")(0.3) == pytest.approx(0.25)
    spring = parse_easing("spring(1, 180, 12)")
    assert spring(1.0) == pytest.approx(1.0, abs=1e-3)


def test_named_colors_are_css_colors():
    assert parse_css_color_strict("red") is not None
    assert parse_css_color_strict("not-a-color") is None


def test_value_interpolation():
    assert interpolate_css_value("width", "10px", "30px", 0.5, None) == "20px"
    mid = interpolate_css_value("transform", "translateX(0px)", "translateX(100px) scale(2)", 0.5, None)
    assert mid is not None
    assert interpolate_css_value("display", "flex", "none", 0.5, None) is None


def test_transforms_are_idempotent_and_reversible():
    sq = Square()
    add_class(sq, "a")
    css = ".a { transform: translate(100px, 0) scale(2) }"
    apply_css(sq, css)
    w1, x1 = sq.get_width(), sq.get_center()[0]
    apply_css(sq, css)
    assert sq.get_width() == pytest.approx(w1) and sq.get_center()[0] == pytest.approx(x1)
    remove_class(sq, "a")
    assert sq.get_width() == pytest.approx(2.0, abs=1e-3)


def test_nested_box_transform_scales_and_lifts():
    cards = [VStack(Square(0.5), css_class="card") for _ in range(3)]
    row = HStack(*cards)
    app = VStack(row, Square(0.3))
    apply_css(app, ".card { padding: 20px } .card.active { transform: translateY(-14px) scale(1.06) }")
    h0, y0 = cards[1].get_height(), cards[1].get_center()[1]
    add_class(cards[1], "active")
    assert cards[1].get_height() == pytest.approx(h0 * 1.06, rel=1e-2)
    assert cards[1].get_center()[1] == pytest.approx(y0 + 0.14, abs=1e-2)
    # Siblings stay where they were
    assert cards[0].get_height() == pytest.approx(h0)


def test_hover_state_rule():
    a = VStack(Square(), css_class="card")
    row = HStack(a, Square())
    apply_css(row, ".card:hover { gap: 1px }")
    set_state(a, "hover")
    assert get_computed_style(a)["row-gap"] == "1px"


def _run(anim):
    anim.begin()
    for a in np.linspace(0, 1, 6):
        anim.interpolate(a)
    anim.finish()


def test_fill_forwards_follows_later_class_changes():
    cards = [VStack(Square(0.5), css_class="card") for _ in range(2)]
    row = HStack(*cards)
    apply_css(row, ".card.active { transform: scale(1.5) }")
    h0 = cards[0].get_height()
    _run(ui_animate(row, "fade-up", stagger=0.1))
    _run(transition_class(cards[0], add="active"))
    assert cards[0].get_height() == pytest.approx(h0 * 1.5, rel=1e-2)


@pytest.mark.parametrize("make", [
    lambda: Text("Hello brave world"),
    lambda: Tex(r"e^{i\pi} + 1 = 0"),
    lambda: VGroup(Text("two words"), VGroup(Text("nested here"))).arrange(np.array([0, -1, 0])),
])
def test_text_animator_covers_any_string_mobject(make):
    m = make()
    glyphs = text_glyphs(m)
    assert glyphs and len(text_units(m, "char")) == len(glyphs)
    assert 1 <= len(text_units(m, "word")) <= len(glyphs)
    anim = text_animate(m, "fade-up", by="word", lag_ratio=0.3, order="center")
    anim.begin()
    anim.interpolate(0.3)
    ops = [float(g.get_fill_opacity()) for g in glyphs]
    assert min(ops) < 0.5  # some not in yet
    anim.finish()
    assert min(float(g.get_fill_opacity()) for g in glyphs) == pytest.approx(1.0)


def test_text_units_lines_and_words():
    t = Text("one two\nthree")
    assert len(text_units(t, "line")) == 2
    assert len(text_units(t, "word")) == 3


def test_lag_ratio_timing():
    t = Text("abcd")
    anim = ui_animate(t, "fade-in", by="char", lag_ratio=0.5, duration=1.0)
    assert anim.run_time == pytest.approx(1.0 + 3 * 0.5)


def test_components_build():
    for comp in (Button("Save"), Button("x", variant="danger", size="sm"), Badge("3"), Toggle(on=True),
                 ProgressBar(0.3), Toast("Saved", title="Done", kind="success"), Avatar("Ada Lovelace", status="#22c55e")):
        assert comp.get_width() > 0 and comp.get_height() > 0
    bar = ProgressBar(0.25, width=4.0)
    bar.set_value(0.75)
    assert bar.fill.get_width() == pytest.approx(3.0, abs=0.05)
    tog = Toggle()
    x_off = tog.knob.get_center()[0]
    tog.set_on(True)
    assert tog.knob.get_center()[0] > x_off


def test_set_classes_replaces():
    sq = Square()
    add_class(sq, "a b")
    set_classes(sq, "c")
    from manimlib.css import get_css_classes
    assert get_css_classes(sq) == ["c"]


# ---------------------------------------------------------------- the editor's side

SRC = '''from manimlib import *

CSS = """
.card { padding: 10px; }
"""

class S(Scene):
    def construct(self):
        a = Card(Square(), css_class="card")
        sq = Square()
        row = HStack(a, sq, Circle())
        apply_css(row, UI_CSS + CSS)
        self.add(row)
'''


def _op(op, src=SRC):
    from manimlib.utils.visual_editor import apply_visual_operation
    res = apply_visual_operation(src, op)
    assert res["ok"], res
    return res["source"]


def test_css_text_editing():
    from manimlib.utils.visual_css import css_set_declaration, css_set_keyframes
    css = ".card { padding: 10px;\n  gap: 4px; }\n.x{color:red}"
    assert "gap: 8px" in css_set_declaration(css, ".card", "gap", "8px")
    assert "color" not in css_set_declaration(css, ".x", "color", None)
    assert ".new { color: blue; }" in css_set_declaration(css, ".new", "color", "blue")
    out = css_set_keyframes(css, "f", [{"offset": 0, "declarations": {"opacity": "0"}}])
    assert "@keyframes f" in out and "0% { opacity: 0 }" in out


def test_css_operations_write_code():
    src = _op({"op": "css_set_rule", "selector": ".card", "prop": "gap", "value": "20px"})
    assert "gap: 20px" in src and "apply_css(row, UI_CSS + CSS)" in src
    assert "css_class='card active'" in _op({"op": "css_set_classes", "target": "a", "classes": ["card", "active"]})
    assert "set_classes(sq, 'dot')" in _op({"op": "css_set_classes", "target": "sq", "classes": ["dot"]})
    assert "css_id='hero'" in _op({"op": "css_set_id", "target": "a", "id": "hero"})
    assert "HStack(sq, Circle(), a)" in _op({"op": "css_reorder_child", "target": "row", "from_index": 0, "to_index": 2})
    inline = _op({"op": "css_set_inline", "target": "sq", "prop": "opacity", "value": ".5"})
    assert "set_css_style(sq, {'opacity': '.5'})" in inline
    kf = _op({"op": "css_set_keyframes", "name": "pop", "frames": [{"offset": 0, "declarations": {"opacity": "0"}}]})
    assert "@keyframes pop" in kf
    # No stylesheet yet: one is made, applied to the root given
    bare = SRC.replace("        apply_css(row, UI_CSS + CSS)\n", "").replace('CSS = """\n.card { padding: 10px; }\n"""\n', "")
    made = _op({"op": "css_set_rule", "selector": ".card", "prop": "gap", "value": "20px", "root": "row"}, bare)
    assert "apply_css(row, CSS)" in made and "gap: 20px" in made


def test_live_inspect_and_preview():
    from manimlib.utils.visual_css import inspect_css, preview_css
    scene = Scene()
    a = VStack(Square(), css_class="card")
    row = HStack(a, Square())
    apply_css(row, ".card { padding: 20px } .card:hover { opacity: .5 }")
    scene.add(row)
    ref = {"mob_ref": [scene.mobjects.index(row)], "css_path": [0]}
    info = inspect_css(scene, ref)
    assert info["ok"] and info["selector"] == ".card" and info["css_path"] == [0]
    assert [r["selector"] for r in info["rules"]] == [".card"]
    res = preview_css(scene, {"ref": ref, "action": "state", "state": "hover"})
    assert res["states"] == ["hover"] and res["computed"]["opacity"] == ".5"
    res = preview_css(scene, {"ref": ref, "action": "rule", "selector": ".card", "prop": "padding", "value": "40px"})
    assert res["computed"]["padding-top"] == "40px"
    t = Text("Hello world")
    scene.add(t)
    tref = [scene.mobjects.index(t)]
    preview_css(scene, {"ref": tref, "action": "scrub", "keyframes": "fade-up",
                        "opts": {"by": "char", "lag_ratio": 0.2}, "p": 0.3})
    assert min(float(g.get_fill_opacity()) for g in t.submobjects) < 0.5
    preview_css(scene, {"ref": tref, "action": "scrub_stop"})
    assert min(float(g.get_fill_opacity()) for g in t.submobjects) == pytest.approx(1.0)


def test_text_units_read_the_source():
    from manimlib import MarkupText, TexText
    m = MarkupText("<b>Bold</b> and <i>italic</i> words")
    assert [len(u) for u in text_units(m, "word")] == [4, 3, 6, 5]
    t = TexText(r"Hello brave \\ new world")
    assert [len(u) for u in text_units(t, "word")] == [5, 5, 3, 5]
    assert [len(u) for u in text_units(t, "line")] == [10, 8]
    side = VGroup(Text("a b"), Text("c d")).arrange(np.array([1, 0, 0]))
    assert len(text_units(side, "line")) == 1
    stacked = VGroup(Text("a b"), Text("c d e")).arrange(np.array([0, -1, 0]))
    assert [len(u) for u in text_units(stacked, "line")] == [2, 3]


def _word_boxes(m):
    g = text_glyphs(m)
    out = []
    for u in text_units(m, "word"):
        pts = np.vstack([g[i].get_all_points() for i in u])
        out.append(((pts.min(0) + pts.max(0)) / 2, np.ptp(pts[:, 0])))
    return out


@pytest.mark.parametrize("make", [lambda: Text("hello wide world"), lambda: Tex(r"\frac{a}{b} + xyz = 1")])
def test_words_transform_around_their_center(make):
    m = make()
    before = _word_boxes(m)
    anim = text_animate(m, {"0%": {"transform": "scale(0.5)"}, "100%": {"transform": "none"}}, by="word", lag_ratio=0)
    anim.begin()
    anim.interpolate(0.0)
    for (c0, w0), (c1, w1) in zip(before, _word_boxes(m)):
        assert np.allclose(c0, c1, atol=1e-3)
        assert w1 == pytest.approx(w0 / 2, rel=0.02)
    anim.finish()
    m = make()
    anim = text_animate(m, {"0%": {"transform": "translateX(100%)"}, "100%": {"transform": "none"}}, by="word", lag_ratio=0)
    anim.begin()
    anim.interpolate(0.0)
    for (c0, w0), (c1, _) in zip(before, _word_boxes(m)):
        assert c1[0] - c0[0] == pytest.approx(w0, rel=0.02)
    anim.finish()
    for (c0, _), (c1, _) in zip(before, _word_boxes(m)):
        assert np.allclose(c0, c1, atol=1e-4)


def test_browser_font_rebuild_is_async(monkeypatch):
    import asyncio
    from manimlib.css import engine
    built = []

    class Slow(Text):
        @classmethod
        def create(cls, text, **kw):
            async def make():
                await asyncio.sleep(0)
                built.append(kw)
                return Text(text, **kw)
            return make()

    async def go():
        t = Slow("Bold me")
        apply_css(t, "* { font-weight: bold; }")
        assert getattr(t, "_css_font_key", ()) == ()  # not yet
        assert engine.fonts_pending()
        await engine.css_fonts_ready()
        return t

    class Browser:
        platform = "emscripten"

    monkeypatch.setattr(engine, "sys", Browser)

    t = asyncio.run(go())
    assert built and built[0]["weight"] == "BOLD"
    assert dict(t._css_font_key)["weight"] == "BOLD"
    assert not engine.fonts_pending()
