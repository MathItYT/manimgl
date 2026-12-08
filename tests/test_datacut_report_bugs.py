"""Regression tests for bugs B2-B9 and B12 from REPORTE_DATACUT.md."""
import wave
import pytest
from datacut.utils.visual_editor import (
    UPDATER_PRESETS,
    apply_visual_operation,
    parse_scene_visual_model,
)
from datacut.utils.visual_css import apply_css_operation
import ast


def _wav(path, seconds: float) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(bytes(int(8000 * seconds) * 2))


def test_b2_music_does_not_add_wait(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _wav(tmp_path / "bg.wav", 62.0)
    src = (
        "from datacut import *\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        self.wait(2)\n"
    )
    res = apply_visual_operation(src, {
        "op": "add_audio",
        "method": "self.add_sound",
        "args": ['"bg.wav"'],
        "kwargs": {"gain": "-12", "fade_in": "1.0"},
        "assign_var": "music",
        "insert_at_time": 0.5,
        "wait_for_audio": False,
    })
    assert res["ok"], res
    assert "self.wait(62" not in res["source"]
    assert "self.wait(60" not in res["source"]
    assert "voice=True" not in res["source"]


def test_b3_keyframe_uses_delta_not_absolute_time():
    src = (
        "from datacut import *\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        c = Circle()\n"
        "        self.add(c)\n"
        "        self.wait(40.0)\n"
    )
    # Adding a keyframe at 40.5s (dur 1.0) with Insert @ End (no insert_at_time)
    res = apply_visual_operation(src, {
        "op": "add_keyframe",
        "target": "c",
        "start_time": 40.5,
        "duration": 1.0,
        "props": {"position": [1.0, 0.0, 0.0]},
        "continuous": True,
    })
    assert res["ok"], res
    # Extra wait should be ~1.5s (41.5 - 40.0), NOT 41.5s!
    assert "self.wait(41" not in res["source"]
    assert "self.wait(40" in res["source"]
    assert "self.wait(1.5)" in res["source"]


def test_b4_play_intro_and_outro_durations():
    src = (
        "from datacut import *\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        self.play_intro()\n"
        "        self.wait(2.0)\n"
        "        self.play_outro()\n"
    )
    model = parse_scene_visual_model(src)
    assert model["ok"]
    intro = next(s for s in model["steps"] if s.get("brand_card") == "intro")
    outro = next(s for s in model["steps"] if s.get("brand_card") == "outro")
    assert intro["duration"] >= 2.5
    assert outro["duration"] >= 3.0
    assert model["total_duration"] >= 7.5


_MORPH_SRC = (
    "from datacut import *\n\n"
    "class S(Scene):\n"
    "    def construct(self):\n"
    "        a = Text('x^2')\n"
    "        b = Text('2x')\n"
    "        self.play(Write(a))\n"
    "        self.play(TransformMatchingStrings(a, b))\n"
    "        self.play(FadeIn(b), DrawBorderThenFill(a, run_time=0.5))\n"
    "        self.wait(1)\n"
)


def test_b4_animation_class_default_run_time():
    # TransformMatchingStrings runs 2s unless told otherwise, as the engine plays it
    model = parse_scene_visual_model(_MORPH_SRC)
    plays = [s for s in model["steps"] if s["kind"] == "play"]
    assert [p["duration"] for p in plays] == [1.0, 2.0, 1.0]
    assert model["total_duration"] == pytest.approx(5.0)


def test_b21_replacement_target_enters_the_scene():
    model = parse_scene_visual_model(_MORPH_SRC)
    tms = next(s for s in model["steps"] if any(a["animation"] == "TransformMatchingStrings" for a in s.get("animations") or []))
    anim = tms["animations"][0]
    assert anim["target"] == "a"
    assert anim["enters"] == "b"
    create_b = next(s for s in model["steps"] if s["kind"] == "create" and s.get("assign_var", s.get("target")) == "b")
    assert create_b["start_time"] == pytest.approx(tms["start_time"])


def test_b5_entrance_animation_removes_earlier_self_add():
    src = (
        "from datacut import *\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        t = Text('Hi')\n"
        "        self.add(t)\n"
    )
    res = apply_visual_operation(src, {
        "op": "add_animation",
        "animation": "Write",
        "target": "t",
        "continuous": False,
    })
    assert res["ok"], res
    assert "self.add(t)" not in res["source"]
    assert "Write(t)" in res["source"]


def test_b6_add_object_at_end_never_emits_play_background():
    src = (
        "from datacut import *\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        self.wait(1.0)\n"
    )
    res = apply_visual_operation(src, {
        "op": "add_object",
        "class_name": "LineChart",
        "via": "from_data",
        "args": ['"data.csv"'],
        "add_mode": "show_creation",
        "background": True,
        "continuous": True,
    })
    assert res["ok"], res
    assert "self.play(ShowCreation(" in res["source"]
    assert "play_background" not in res["source"]


def test_b7_modifier_rejected_on_text():
    src = (
        "from datacut import *\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        t = Text('Hello')\n"
        "        self.add(t)\n"
    )
    res = apply_visual_operation(src, {
        "op": "add_modifier",
        "target": "t",
        "modifier": "Extrude",
    })
    assert not res["ok"]
    assert "Mesh3D" in res["error"]


def test_b8_pulse_breathing_preset_is_relative():
    preset = next(u for u in UPDATER_PRESETS if u["id"] == "pulse_scale")
    assert "get_height()" in preset["template"]
    assert "2.0" not in preset["template"]


def test_b9_updater_and_bind_insert_after_object_creation():
    src = (
        "from datacut import *\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        t = Text('Hi')\n"
        "        self.play(Write(t))\n"
        "        self.play(FadeOut(t))\n"
    )
    res = apply_visual_operation(src, {
        "op": "add_updater",
        "target": "t",
        "code": "always_rotate(t, rate=10 * DEG)",
    })
    assert res["ok"], res
    lines = res["source"].splitlines()
    idx_def = next(i for i, l in enumerate(lines) if "t = Text" in l)
    idx_upd = next(i for i, l in enumerate(lines) if "always_rotate" in l)
    idx_out = next(i for i, l in enumerate(lines) if "FadeOut" in l)
    assert idx_def < idx_upd < idx_out


def test_b12_css_scene_wide_target():
    src = (
        "from datacut import *\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        t = Text('Hi')\n"
        "        self.add(t)\n"
    )
    tree = ast.parse(src)
    construct_fn = next(
        n for n in tree.body[1].body if isinstance(n, ast.FunctionDef) and n.name == "construct"
    )
    out = apply_css_operation(
        tree, src.splitlines(), construct_fn,
        {"op": "css_set_stylesheet", "css": "Text { color: red; }", "root": "__scene__"},
    )
    joined = "\n".join(out)
    assert "CSS =" in joined
    # The scene-wide sheet goes first in construct(), so it styles everything shown after it
    body = joined.split("def construct(self):", 1)[1].strip().splitlines()
    assert body[0].strip() == "self.set_stylesheet(CSS)"
    assert "for _m in" not in joined


def test_b12_scene_stylesheet_styles_objects_added_later():
    from datacut import Scene, Circle
    from datacut.css.engine import find_css_root

    scene = Scene()
    early = Circle()
    scene.add(early)
    scene.set_stylesheet("Circle { stroke: #FF0000; }")
    assert find_css_root(early) is early
    late = Circle()
    scene.add(late)
    assert find_css_root(late) is late
    assert late._css_binding.sheet is scene.get_stylesheet()
    # Swapping the sheet restyles everything it was applied to
    scene.set_stylesheet("Circle { stroke: #00FF00; }")
    assert early._css_binding.sheet is scene.get_stylesheet()
    assert late._css_binding.sheet is scene.get_stylesheet()
    # A mobject with a stylesheet of its own keeps it
    from datacut.css import apply_css
    own = Circle()
    apply_css(own, "Circle { stroke: #0000FF; }")
    scene.add(own)
    assert own._css_binding.sheet is not scene.get_stylesheet()


def test_b12_scene_stylesheet_styles_what_an_animation_brings_in():
    from datacut import Scene, Circle, FadeIn
    from datacut.css.engine import find_css_root

    scene = Scene()
    scene.set_stylesheet("Circle { stroke: #FF0000; }")
    c = Circle()
    anim = FadeIn(c)
    scene.begin_animations([anim])
    # Styled before the animation began, so it fades in to the styled look
    assert find_css_root(c) is not None
    assert c in scene.get_mobject_family_members()


def test_b1_fixed_fps_and_overlay_helpers():
    from datacut.scene.scene import Scene
    from datacut.utils.visual_editor import set_browser_fixed_fps
    try:
        set_browser_fixed_fps(60)
        assert Scene.browser_fixed_dt == pytest.approx(1 / 60)
        assert Scene()._fixed_dt() == pytest.approx(1 / 60)
    finally:
        set_browser_fixed_fps(None)
    assert Scene.browser_fixed_dt is None
    scene = Scene()
    assert scene._fixed_dt() is None
    assert scene.construct_end_time is None
    scene.timeline.force_overlay = True
    assert scene.timeline.shows_overlay
    scene.timeline.suppress_overlay = True
    assert not scene.timeline.shows_overlay


def test_b12_stylesheet_site_found_in_set_stylesheet():
    from datacut.utils.visual_css import stylesheet_from_source
    src = (
        "from datacut import *\n\n"
        "CSS = 'Text { color: red; }'\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        self.set_stylesheet(CSS)\n"
    )
    assert "color: red" in stylesheet_from_source(src)
