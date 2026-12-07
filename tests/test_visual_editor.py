"""Tests for the lossless AST-backed Visual Editor bridge (datacut/utils/visual_editor.py)."""
from __future__ import annotations

import ast
import pytest

from datacut.utils.visual_editor import (
    apply_visual_operation,
    discover_custom_classes,
    get_visual_catalog,
    inspect_live_scene_layout,
    parse_scene_visual_model,
)


PANDAS_SCENE = '''import pandas as pd
from datacut import *

# Custom helper outside Scene
def load_sales_table():
    return pd.DataFrame({"Month": ["Jan", "Feb"], "Revenue": [120, 240]})


class PandasReport(InteractiveScene):
    def construct(self):
        # External dependency code that MUST remain untouched
        df = load_sales_table()
        totals = [int(v) for v in df["Revenue"]]

        title = Text("Sales Report", font_size=48, color=WHITE)
        self.add(title)
        self.play(
            FadeIn(title),
            run_time=1.0,
        )
        self.wait(0.5)
'''


def test_catalog_covers_all_core_systems():
    cat = get_visual_catalog()
    mob_names = {m["name"] for m in cat["mobjects"]}
    vfx_names = {v["name"] for v in cat["vfx"]}
    anim_names = {a["name"] for a in cat["animations"]}
    rf_names = {r["name"] for r in cat["rate_funcs"]}

    assert {"Circle", "Square", "Text", "Tex", "Typst", "Mesh3D", "PointLight", "HStack", "VStack", "Card"}.issubset(mob_names)
    assert {"Glow", "Halation", "GaussianBlur", "LiquidGlass", "ColorGrading", "DropShadow", "Mask", "DepthOfField", "Haze", "CustomVFX"}.issubset(vfx_names)
    assert {"FadeIn", "FadeOut", "ShowCreation", "Write", "Transform", "SpringAnimation", "CameraShake", "CameraPath"}.issubset(anim_names)
    assert {"smooth", "linear", "spring", "bouncy_spring", "snappy_spring"}.issubset(rf_names)


def test_parse_preserves_pandas_and_external_code_verbatim():
    model = parse_scene_visual_model(PANDAS_SCENE)
    assert model["ok"] is True
    assert model["active_scene"] == "PandasReport"
    vars_found = {o["var"]: o for o in model["objects"]}
    assert "df" in vars_found and vars_found["df"]["is_external"] is True
    assert "totals" in vars_found and vars_found["totals"]["is_external"] is True
    assert "title" in vars_found and vars_found["title"]["class_name"] == "Text"

    # Multi-line self.play is parsed with accurate line range
    play_steps = [s for s in model["steps"] if s["kind"] == "play"]
    assert len(play_steps) == 1
    assert play_steps[0]["end_lineno"] > play_steps[0]["lineno"]


def test_visual_edits_preserve_pandas_comments_and_imports():
    src = PANDAS_SCENE

    # 1. Add a 3D mesh object
    r1 = apply_visual_operation(src, {
        "op": "add_object",
        "class_name": "Circle",
        "var": "badge",
        "kwargs": {"radius": "0.8", "color": "BLUE"},
        "add_mode": "fade_in",
    })
    assert r1["ok"] is True
    src = r1["source"]
    assert "import pandas as pd" in src
    assert 'df = load_sales_table()' in src
    assert "# External dependency code that MUST remain untouched" in src
    assert "badge = Circle(radius=0.8, color=BLUE)" in src
    assert "self.play(FadeIn(badge))" in src

    # 2. Hide and show mobject via mob.hidden = True / False
    r2 = apply_visual_operation(src, {"op": "set_visibility", "target": "badge", "hidden": True})
    assert r2["ok"] is True
    assert "badge.hidden = True" in r2["source"]
    r3 = apply_visual_operation(r2["source"], {"op": "set_visibility", "target": "badge", "hidden": False})
    assert r3["ok"] is True
    assert "badge.hidden = False" in r3["source"]
    src = r3["source"]

    # 3. Add VFX, edit VFX params, remove VFX at step, then destroy applied VFX
    r4 = apply_visual_operation(src, {
        "op": "add_vfx",
        "target": "badge",
        "preset": "Glow",
        "kwargs": {"radius": "25.0", "intensity": "1.8"},
    })
    assert r4["ok"] is True
    src = r4["source"]
    glow_vfx = [v for v in r4["model"]["vfx"] if v["preset"] == "Glow"][0]

    r5 = apply_visual_operation(src, {
        "op": "update_vfx",
        "lineno": glow_vfx["lineno"],
        "end_lineno": glow_vfx["end_lineno"],
        "target": "badge",
        "preset": "Glow",
        "kwargs": {"radius": "40.0", "intensity": "2.5"},
    })
    assert r5["ok"] is True
    assert "badge.add_vfx(Glow(radius=40.0, intensity=2.5))" in r5["source"]
    src = r5["source"]

    r6 = apply_visual_operation(src, {"op": "remove_vfx_at_step", "target": "badge", "preset": "Glow"})
    assert r6["ok"] is True
    assert 'badge.remove_vfx("Glow")' in r6["source"]
    src = r6["source"]

    glow_vfx2 = [v for v in r6["model"]["vfx"] if v["preset"] == "Glow"][0]
    r7 = apply_visual_operation(src, {"op": "destroy_vfx", "lineno": glow_vfx2["lineno"], "end_lineno": glow_vfx2["end_lineno"]})
    assert r7["ok"] is True
    assert "badge.add_vfx(Glow" not in r7["source"]
    src = r7["source"]

    # 4. Add updater expression, material, reactive state + bind, camera, remove_from_scene
    r8 = apply_visual_operation(src, {"op": "add_updater", "code": "badge.add_updater(lambda m, dt: m.rotate(dt * 2.0))"})
    assert r8["ok"] is True
    r9 = apply_visual_operation(r8["source"], {"op": "set_material", "target": "badge", "kwargs": {"roughness": "0.2", "metallic": "0.8"}})
    assert r9["ok"] is True
    r10 = apply_visual_operation(r9["source"], {"op": "add_reactive_state", "var": "scale_sig", "initial": "1.0"})
    assert r10["ok"] is True
    r11 = apply_visual_operation(r10["source"], {"op": "add_reactive_bind", "target": "badge", "prop": "scale", "expr": "scale_sig"})
    assert r11["ok"] is True
    r12 = apply_visual_operation(r11["source"], {"op": "camera_action", "code": "self.frame.reorient(30, 60, 0, (0, 0, 0), 8.0)"})
    assert r12["ok"] is True
    r13 = apply_visual_operation(r12["source"], {"op": "remove_from_scene", "target": "badge"})
    assert r13["ok"] is True
    src = r13["source"]

    # Verify external pandas code & comments are STILL completely intact and AST-valid
    ast.parse(src)
    assert "import pandas as pd" in src
    assert 'return pd.DataFrame({"Month": ["Jan", "Feb"], "Revenue": [120, 240]})' in src
    assert 'totals = [int(v) for v in df["Revenue"]]' in src
    assert "self.remove(badge)" in src

    # 5. Destroy object removes badge cleanly without touching pandas or title
    r14 = apply_visual_operation(src, {"op": "destroy_object", "target": "badge", "remove_references": True})
    assert r14["ok"] is True
    ast.parse(r14["source"])
    assert "badge =" not in r14["source"]
    assert 'title = Text("Sales Report"' in r14["source"]
    assert "df = load_sales_table()" in r14["source"]


def test_syntax_safety_gate_rejects_invalid_edit():
    res = apply_visual_operation(PANDAS_SCENE, {
        "op": "insert_custom_code",
        "code": "if broken syntax (:::",
    })
    assert res["ok"] is False
    assert "SyntaxError" in res["error"]


def test_drag_drop_position_and_timeline_clip_resize():
    # 1. Drop Circle at exact canvas world coordinates (2.5, -1.25)
    r1 = apply_visual_operation(PANDAS_SCENE, {
        "op": "add_object",
        "class_name": "Circle",
        "var": "orb",
        "kwargs": {"radius": "1.0", "color": "BLUE"},
        "position": [2.5, -1.25, 0.0],
        "add_mode": "add",
    })
    assert r1["ok"] is True
    assert "Circle(radius=1.0, color=BLUE).move_to([2.5, -1.25, 0.0])" in r1["source"]
    assert "import pandas as pd" in r1["source"]

    # 2. Drag gizmo twice — updates the chained .move_to(...) in-place without adding duplicate lines!
    r2a = apply_visual_operation(r1["source"], {
        "op": "set_object_position",
        "target": "orb",
        "position": [-1.0, 0.5, 0.0],
    })
    assert r2a["ok"] is True
    assert r2a["source"].count(".move_to(") == 1
    assert ".move_to([-1.0, 0.5, 0.0])" in r2a["source"]

    r2 = apply_visual_operation(r2a["source"], {
        "op": "set_object_position",
        "target": "orb",
        "position": [-3.0, 1.5, 0.0],
    })
    assert r2["ok"] is True
    assert r2["source"].count(".move_to(") == 1
    assert ".move_to([-3.0, 1.5, 0.0])" in r2["source"]

    # 3. Timeline timing & clip duration resize for play and wait
    model = r2["model"]
    assert model["total_duration"] >= 1.5
    play_step = [s for s in model["steps"] if s["kind"] == "play"][0]
    wait_step = [s for s in model["steps"] if s["kind"] == "wait"][0]
    assert play_step["duration"] == pytest.approx(1.0)
    assert wait_step["duration"] == pytest.approx(0.5)
    assert wait_step["start_time"] == pytest.approx(play_step["end_time"])

    r3 = apply_visual_operation(r2["source"], {
        "op": "set_play_duration",
        "lineno": play_step["lineno"],
        "end_lineno": play_step["end_lineno"],
        "duration": 2.4,
    })
    assert r3["ok"] is True
    assert "run_time=2.4" in r3["source"]
    play_after = [s for s in r3["model"]["steps"] if s["kind"] == "play"][0]
    assert play_after["duration"] == pytest.approx(2.4)

    wait_after = [s for s in r3["model"]["steps"] if s["kind"] == "wait"][0]
    r4 = apply_visual_operation(r3["source"], {
        "op": "set_play_duration",
        "lineno": wait_after["lineno"],
        "end_lineno": wait_after["end_lineno"],
        "duration": 1.25,
    })
    assert r4["ok"] is True
    assert "self.wait(1.25)" in r4["source"]
    ast.parse(r4["source"])


def test_continuous_play_background_and_schedule_timeline():
    scene = '''from datacut import *

class TimedScene(InteractiveScene):
    def construct(self):
        a = Square()
        self.play(FadeIn(a), run_time=1.0)
        self.wait(4.0)
'''
    # 1. Insert at t=0.0 -> goes at the very beginning of construct() before `a = Square()`
    r0 = apply_visual_operation(scene, {
        "op": "add_object",
        "class_name": "Circle",
        "var": "intro",
        "add_mode": "add",
        "insert_at_time": 0.0,
    })
    assert r0["ok"] is True
    assert r0["source"].index("intro = Circle()") < r0["source"].index("a = Square()")

    # 2. Insert at t=2.5 (inside self.wait(4.0) 1.0..5.0) -> continuous schedule, wait stays intact!
    r1 = apply_visual_operation(r0["source"], {
        "op": "add_object",
        "class_name": "Dot",
        "var": "mid_dot",
        "add_mode": "add",
        "insert_at_time": 2.5,
    })
    assert r1["ok"] is True
    assert "self.wait(4.0)" in r1["source"]
    assert "self.add(mid_dot, at=2.5)" in r1["source"]

    # 3. Add a continuous background animation at t=1.8 -> self.play_background(..., at=1.8)
    r2 = apply_visual_operation(r1["source"], {
        "op": "add_animation",
        "target": "a",
        "animation": "Rotate",
        "args": ["PI"],
        "insert_at_time": 1.8,
    })
    assert r2["ok"] is True
    assert "self.play_background(Rotate(a, PI), at=1.8)" in r2["source"]

    bg_step = [s for s in r2["model"]["steps"] if s["kind"] == "play_bg"][0]
    assert bg_step["start_time"] == pytest.approx(1.8)
    assert bg_step["duration"] == pytest.approx(1.0)

    # 4. Drag background clip horizontally to t=3.2 and resize its duration to 2.5s
    r3 = apply_visual_operation(r2["source"], {
        "op": "set_clip_start_time",
        "lineno": bg_step["lineno"],
        "end_lineno": bg_step["end_lineno"],
        "start_time": 3.2,
    })
    assert r3["ok"] is True
    assert "at=3.2" in r3["source"]

    bg_step2 = [s for s in r3["model"]["steps"] if s["kind"] == "play_bg"][0]
    r4 = apply_visual_operation(r3["source"], {
        "op": "set_play_duration",
        "lineno": bg_step2["lineno"],
        "end_lineno": bg_step2["end_lineno"],
        "duration": 2.5,
    })
    assert r4["ok"] is True
    assert "run_time=2.5" in r4["source"]
    ast.parse(r4["source"])


def test_destroy_object_cascades_to_animations_vfx_tasks_and_prunes_multi_play():
    scene = '''from datacut import *

class CascadeScene(InteractiveScene):
    def construct(self):
        gear = RegularPolygon(8)
        star = RegularPolygon(5)
        self.add(gear, star)
        gear.add_vfx(Glow(radius=20))
        spin = self.play_background(Rotate(gear, TAU, run_time=5.0))
        self.schedule(1.2, lambda: self.remove(gear))
        self.play(FadeIn(gear), FadeIn(star), run_time=1.0)
        self.play(gear.animate.scale(1.5))
        bind(gear, scale=State(1.0))
        spin.wait()
        self.wait(0.5)
'''
    res = apply_visual_operation(scene, {
        "op": "destroy_object",
        "target": "gear",
        "remove_references": True,
    })
    assert res["ok"] is True
    out = res["source"]
    ast.parse(out)
    assert "gear" not in out
    assert "spin" not in out
    assert "Glow" not in out
    assert "self.schedule" not in out
    assert "bind(" not in out
    # Multi-arg self.add and self.play were pruned to keep `star`!
    assert "self.add(star)" in out
    assert "self.play(FadeIn(star), run_time=1.0)" in out
    assert "self.wait(0.5)" in out


def test_background_tasks_timing_with_at_vars_and_task_wait():
    scene = '''from datacut import *

class BackgroundTasks(Scene):
    def construct(self):
        gear = RegularPolygon(8, radius=1.3)
        star = RegularPolygon(5, radius=0.55)
        title = Text("Hello")
        self.add(gear)
        spin = self.play_background(Rotate(gear, TAU * 2, run_time=5.0))
        t_event = self.get_time() + 1.2
        self.schedule(t_event, lambda: self.add(star))
        self.play_background(Flash(star, color=YELLOW), at=t_event)
        self.play(Write(title), run_time=1.8)
        self.play(star.animate.scale(1.35), run_time=1.0)
        spin.wait()
        self.wait(0.5)
'''
    model = parse_scene_visual_model(scene)
    assert model["ok"] is True
    # `spin` should be parsed as a play_bg task, NOT as an external mobject
    assert "spin" not in {o["var"] for o in model["objects"]}

    bg_steps = [s for s in model["steps"] if s["kind"] == "play_bg"]
    assert len(bg_steps) == 2
    spin_step, flash_step = bg_steps
    assert spin_step["start_time"] == pytest.approx(0.0)
    assert spin_step["duration"] == pytest.approx(5.0)
    assert flash_step["start_time"] == pytest.approx(1.2)
    assert flash_step["end_time"] == pytest.approx(2.2)

    sched_steps = [s for s in model["steps"] if s["kind"] == "schedule"]
    assert len(sched_steps) == 1
    assert sched_steps[0]["start_time"] == pytest.approx(1.2)

    # `spin.wait()` spans from 2.8s to 5.0s, followed by `self.wait(0.5)` to 5.5s
    assert model["total_duration"] == pytest.approx(5.5)

    # Dragging `spin = self.play_background(...)` horizontally preserves `spin = `
    r_move = apply_visual_operation(scene, {
        "op": "set_clip_start_time",
        "lineno": spin_step["lineno"],
        "end_lineno": spin_step["end_lineno"],
        "start_time": 0.8,
    })
    assert r_move["ok"] is True
    assert "spin = self.play_background(" in r_move["source"]
    assert "at=0.8" in r_move["source"]


def test_live_layout_projection_handles_rotated_and_zoomed_frame():
    from types import SimpleNamespace
    from datacut.camera.camera_frame import CameraFrame
    from datacut.mobject.geometry import RegularPolygon
    from datacut.constants import LEFT

    frame = CameraFrame()
    gear = RegularPolygon(8, radius=1.3).to_edge(LEFT, buff=1.3)
    scene = SimpleNamespace(frame=frame, mobjects=[gear])

    # Default 2D frame: left edge is at -7.111 + 1.3 = -5.811 -> u0 = 1.3 / 14.222 ≈ 0.0914
    layout = inspect_live_scene_layout(scene)
    assert len(layout["objects"]) == 1
    u0, v0, u1, v1 = layout["objects"][0]["uv"]
    assert u0 == pytest.approx(1.3 / 14.222222, abs=0.005)
    assert v0 == pytest.approx((4.0 - 1.3) / 8.0, abs=0.005)
    assert v1 == pytest.approx((4.0 + 1.3) / 8.0, abs=0.005)

    # Rotate & zoom camera frame in 3D: projection must update accordingly
    frame.reorient(35, 55, 0, (-2.0, 0.0, 0.0), 6.0)
    layout_3d = inspect_live_scene_layout(scene)
    u0_3d, v0_3d, u1_3d, v1_3d = layout_3d["objects"][0]["uv"]
    assert (u0_3d, v0_3d, u1_3d, v1_3d) != (u0, v0, u1, v1)
    assert u1_3d > u0_3d and v1_3d > v0_3d


def test_discover_custom_classes_across_modules_and_auto_import():
    sources = {
        "components/cards.py": '''from datacut import *

class BaseCard(VGroup):
    def __init__(self, label="Card", radius=0.2):
        super().__init__()

class FancyCard(BaseCard):
    pass

class SpiralIn(Animation):
    def __init__(self, mobject, turns=2):
        super().__init__(mobject)

class NeonAura(CustomVFX):
    def __init__(self, glow=1.5):
        super().__init__()

class PulseTask(SceneTask):
    pass
''',
        "main.py": '''from datacut import *

class MyScene(InteractiveScene):
    def construct(self):
        self.wait(1.0)
''',
    }
    found = discover_custom_classes(sources, active_path="main.py")
    mob_map = {m["name"]: m for m in found["mobjects"]}
    assert "BaseCard" in mob_map and mob_map["BaseCard"]["import_from"] == "components.cards"
    assert "FancyCard" in mob_map and mob_map["FancyCard"]["import_from"] == "components.cards"
    assert mob_map["BaseCard"]["defaults"]["radius"] == "0.2"
    assert any(a["name"] == "SpiralIn" for a in found["animations"])
    assert any(v["name"] == "NeonAura" for v in found["vfx"])
    assert any(t["name"] == "PulseTask" for t in found["tasks"])

    # Dropping FancyCard into main.py automatically adds `from components.cards import FancyCard`
    res = apply_visual_operation(sources["main.py"], {
        "op": "add_object",
        "class_name": "FancyCard",
        "add_mode": "add",
        "import_from": "components.cards",
        "import_name": "FancyCard",
    })
    assert res["ok"] is True
    assert "from components.cards import FancyCard" in res["source"]
    assert "fancycard = FancyCard()" in res["source"]
    ast.parse(res["source"])


def test_set_object_scale_updates_in_place():
    r1 = apply_visual_operation(PANDAS_SCENE, {
        "op": "set_object_scale",
        "target": "title",
        "factor": 1.25,
    })
    assert r1["ok"] is True
    assert "title.scale(1.25)" in r1["source"]

    r2 = apply_visual_operation(r1["source"], {
        "op": "set_object_scale",
        "target": "title",
        "factor": 1.2,
    })
    assert r2["ok"] is True
    assert r2["source"].count("title.scale(") == 1
    assert "title.scale(1.5)" in r2["source"]
    ast.parse(r2["source"])

    # Scaling or moving at t=0.0 must NEVER insert before the object's definition line
    r3 = apply_visual_operation(PANDAS_SCENE, {
        "op": "set_object_scale",
        "target": "title",
        "factor": 1.3,
        "insert_at_time": 0.0,
    })
    assert r3["ok"] is True
    assert r3["source"].index("title = Text(") < r3["source"].index("title.scale(1.3)")

    r4 = apply_visual_operation(r3["source"], {
        "op": "set_object_position",
        "target": "title",
        "position": [1.0, 2.0, 0.0],
        "insert_at_time": 0.0,
    })
    assert r4["ok"] is True
    assert r4["source"].index("title = Text(") < r4["source"].index("title.move_to([1.0, 2.0, 0.0])")

    # Moving again at t=0.0 updates the existing title.move_to(...) in place (no duplicate!)
    r5 = apply_visual_operation(r4["source"], {
        "op": "set_object_position",
        "target": "title",
        "position": [3.0, -1.0, 0.0],
        "insert_at_time": 0.0,
    })
    assert r5["ok"] is True
    assert r5["source"].count("title.move_to(") == 1
    assert "title.move_to([3.0, -1.0, 0.0])" in r5["source"]


def test_set_object_position_replaces_to_edge_and_next_to():
    scene = '''from datacut import *

class LayoutScene(InteractiveScene):
    def construct(self):
        gear = RegularPolygon(8)
        gear.to_edge(LEFT, buff=1.3)
        gear.shift(UP * 0.5)
        title = Text("Hi").to_edge(UP)
        self.add(gear, title)
        self.wait(1.0)
'''
    r1 = apply_visual_operation(scene, {
        "op": "set_object_position",
        "target": "gear",
        "position": [2.0, -1.0, 0.0],
        "insert_at_time": 0.0,
    })
    assert r1["ok"] is True
    assert "gear.to_edge" not in r1["source"]
    assert "gear.shift" not in r1["source"]
    assert "gear.move_to([2.0, -1.0, 0.0])" in r1["source"]

    r2 = apply_visual_operation(r1["source"], {
        "op": "set_object_position",
        "target": "title",
        "position": [0.0, 2.5, 0.0],
        "insert_at_time": 0.0,
    })
    assert r2["ok"] is True
    assert ".to_edge(UP)" not in r2["source"]
    assert "title = Text('Hi').move_to([0.0, 2.5, 0.0])" in r2["source"]
    ast.parse(r2["source"])


def test_rotation_and_scale_identity_cleanup():
    # 1. Rotate by 45° -> PI / 4; rotate another 45° -> PI / 2; rotate -90° -> removes .rotate() completely!
    r1 = apply_visual_operation(PANDAS_SCENE, {
        "op": "set_object_rotation",
        "target": "title",
        "delta_deg": 45.0,
        "insert_at_time": 0.0,
    })
    assert r1["ok"] is True
    assert "title.rotate(PI / 4)" in r1["source"]

    r2 = apply_visual_operation(r1["source"], {
        "op": "set_object_rotation",
        "target": "title",
        "delta_deg": 45.0,
        "insert_at_time": 0.0,
    })
    assert r2["ok"] is True
    assert r2["source"].count("title.rotate(") == 1
    assert "title.rotate(PI / 2)" in r2["source"]

    r3 = apply_visual_operation(r2["source"], {
        "op": "set_object_rotation",
        "target": "title",
        "delta_deg": -90.0,
        "insert_at_time": 0.0,
    })
    assert r3["ok"] is True
    assert "title.rotate(" not in r3["source"]

    # 2. Scale by 2.0 then by 0.5 -> total 1.0 -> removes .scale() completely!
    s1 = apply_visual_operation(PANDAS_SCENE, {
        "op": "set_object_scale",
        "target": "title",
        "factor": 2.0,
        "insert_at_time": 0.0,
    })
    assert s1["ok"] is True
    assert "title.scale(2.0)" in s1["source"]

    s2 = apply_visual_operation(s1["source"], {
        "op": "set_object_scale",
        "target": "title",
        "factor": 0.5,
        "insert_at_time": 0.0,
    })
    assert s2["ok"] is True
    assert "title.scale(" not in s2["source"]
    ast.parse(s2["source"])

    # 3. Independent 3D X (RIGHT), Y (UP), and Z rotations coexist and clean up independently
    rx = apply_visual_operation(PANDAS_SCENE, {
        "op": "set_object_rotation",
        "target": "title",
        "delta_deg": 90.0,
        "axis": "X",
        "insert_at_time": 0.0,
    })
    assert rx["ok"] is True
    assert "title.rotate(PI / 2, axis=RIGHT)" in rx["source"]

    ry = apply_visual_operation(rx["source"], {
        "op": "set_object_rotation",
        "target": "title",
        "delta_deg": 45.0,
        "axis": "Y",
        "insert_at_time": 0.0,
    })
    assert ry["ok"] is True
    assert "title.rotate(PI / 2, axis=RIGHT)" in ry["source"]
    assert "title.rotate(PI / 4, axis=UP)" in ry["source"]

    # Resetting X back to 0° removes ONLY X rotation, keeping Y intact!
    rx0 = apply_visual_operation(ry["source"], {
        "op": "set_object_rotation",
        "target": "title",
        "delta_deg": -90.0,
        "axis": "X",
        "insert_at_time": 0.0,
    })
    assert rx0["ok"] is True
    assert "axis=RIGHT" not in rx0["source"]
    assert "title.rotate(PI / 4, axis=UP)" in rx0["source"]
    ast.parse(rx0["source"])


def test_animation_mobject_compatibility_fallbacks_and_guards():
    # Dropping a 3D Sphere with Write/ShowCreation safely falls back to FadeIn
    r1 = apply_visual_operation(PANDAS_SCENE, {
        "op": "add_object",
        "class_name": "Sphere",
        "var": "ball",
        "add_mode": "write",
    })
    assert r1["ok"] is True
    assert "Write(ball)" not in r1["source"]
    assert "FadeIn(ball)" in r1["source"]

    # Dropping a PointLight with FadeIn/Write safely falls back to self.add(light)
    r2 = apply_visual_operation(r1["source"], {
        "op": "add_object",
        "class_name": "PointLight",
        "var": "key_light",
        "add_mode": "fade_in",
    })
    assert r2["ok"] is True
    assert "FadeIn(key_light)" not in r2["source"]
    assert "self.add(key_light)" in r2["source"]

    # Explicitly applying Write, whose signature asks for a VMobject, to a Sphere returns a clear
    # compatibility error (ShowCreation's asks for any Mobject, and does draw a Sphere)
    r3 = apply_visual_operation(r2["source"], {
        "op": "add_animation",
        "target": "ball",
        "animation": "Write",
    })
    assert r3["ok"] is False
    assert "VMobject" in r3["error"]

    # Custom animation inheriting from Write or annotating mobject: Mesh3D
    custom_src = '''from datacut import *

class Planet(Sphere):
    pass

class MyDraw(Write):
    pass

class MeshTwist(Animation):
    def __init__(self, mobject: Mesh3D):
        super().__init__(mobject)

class CustomCompatScene(InteractiveScene):
    def construct(self):
        p = Planet()
        c = Circle()
        self.add(p, c)
'''
    discovered = discover_custom_classes({"main.py": custom_src}, active_path="main.py")
    p_info = next(m for m in discovered["mobjects"] if m["name"] == "Planet")
    assert p_info["is_vmobject"] is False
    mydraw_info = next(a for a in discovered["animations"] if a["name"] == "MyDraw")
    assert mydraw_info["requires_type"] == "VMobject"
    twist_info = next(a for a in discovered["animations"] if a["name"] == "MeshTwist")
    assert twist_info["requires_type"] == "Mesh3D"

    # MyDraw (custom Write subclass) rejected on Planet (custom Sphere subclass)
    r4 = apply_visual_operation(custom_src, {
        "op": "add_animation",
        "target": "p",
        "animation": "MyDraw",
    })
    assert r4["ok"] is False
    assert "VMobject" in r4["error"]

    # MeshTwist (requires Mesh3D) rejected on Circle
    r5 = apply_visual_operation(custom_src, {
        "op": "add_animation",
        "target": "c",
        "animation": "MeshTwist",
    })
    assert r5["ok"] is False
    assert "Mesh3D" in r5["error"]

    # Dropping Planet with Write safely falls back to FadeIn
    r6 = apply_visual_operation(custom_src, {
        "op": "add_object",
        "class_name": "Planet",
        "var": "mars",
        "add_mode": "write",
        "is_vmobject": False,
    })
    assert r6["ok"] is True
    assert "FadeIn(mars)" in r6["source"]


def test_validate_text_mobject_async_detects_markup_errors():
    from datacut.utils.visual_editor import validate_text_mobject_async

    def _run_sync(coro):
        try:
            coro.send(None)
        except StopIteration as stop:
            return stop.value
        raise AssertionError("Coroutine unexpectedly yielded")

    ok_res = _run_sync(validate_text_mobject_async("Text", "Hello Visual Studio", {}))
    assert ok_res["ok"] is True

    bad_markup = _run_sync(validate_text_mobject_async("MarkupText", "<b>unclosed tag", {}))
    assert bad_markup["ok"] is False
    assert bad_markup["error"]

    unsupported = _run_sync(validate_text_mobject_async("Circle", "not text", {}))
    assert unsupported["ok"] is False


def test_submobjects_transform_typst_morph_keyframes_and_spline_rate_func():
    from types import SimpleNamespace
    from datacut.camera.camera_frame import CameraFrame
    from datacut.mobject.geometry import Circle, Square
    from datacut.mobject.types.vectorized_mobject import VGroup

    # 1. inspect_live_scene_layout includes nested submobjects with sub_path
    grp = VGroup(Circle(), Square())
    scene_live = SimpleNamespace(frame=CameraFrame(), mobjects=[grp])
    layout = inspect_live_scene_layout(scene_live)
    assert len(layout["objects"]) == 1
    subs = layout["objects"][0]["submobjects"]
    assert len(subs) >= 2
    assert subs[0]["sub_path"] == [0]
    assert subs[1]["sub_path"] == [1]

    # 2. Submobject target (`eq1[2]`) position + scale works without breaking def_end clamp
    eq_scene = '''from datacut import *

class EqScene(InteractiveScene):
    def construct(self):
        eq1 = Typst("x + 2 = 5")
        eq2 = Typst("x = 5 - 2")
        self.add(eq1)
        self.wait(1.0)
'''
    r_sub = apply_visual_operation(eq_scene, {
        "op": "set_object_position",
        "target": "eq1[2]",
        "position": [1.5, 0.5, 0.0],
        "insert_at_time": 0.0,
    })
    assert r_sub["ok"] is True
    assert r_sub["source"].index("eq1 = Typst") < r_sub["source"].index("eq1[2].move_to([1.5, 0.5, 0.0])")

    # 3. Custom cubic-bezier spline rate_func (executable and maps 0->0, 1->1)
    r_sp = apply_visual_operation(r_sub["source"], {
        "op": "add_custom_rate_func",
        "name": "snappy_curve",
        "x1": 0.34,
        "y1": 1.56,
        "x2": 0.64,
        "y2": 1.0,
    })
    assert r_sp["ok"] is True
    assert "def snappy_curve(t):" in r_sp["source"]
    assert "snappy_curve" in r_sp["model"]["custom_rate_funcs"]

    # 4. Two-mobject Transform with path_arc + custom rate_func
    r_tr = apply_visual_operation(r_sp["source"], {
        "op": "add_transform",
        "animation": "ReplacementTransform",
        "source": "eq1[2]",
        "target_mob": "eq2[4]",
        "path_arc": "PI / 2",
        "run_time": "1.2",
        "rate_func": "snappy_curve",
        "insert_at_time": 0.5,
    })
    assert r_tr["ok"] is True
    assert "ReplacementTransform(eq1[2], eq2[4], path_arc=PI / 2)" in r_tr["source"]
    assert "rate_func=snappy_curve" in r_tr["source"]

    # 5. Typst -> Typst manual equation morph with part pairs + fade_unmatched
    r_mp = apply_visual_operation(eq_scene, {
        "op": "add_typst_morph",
        "source_var": "eq1",
        "target_var": "eq2",
        "mode": "manual",
        "pairs": [
            {"src_idx": 2, "dst_idx": 4, "transform": "ReplacementTransform", "path_arc": "PI / 2"},
            {"src_idx": 1, "dst_idx": 3, "transform": "Transform", "path_arc": "-PI / 2"},
        ],
        "src_count": 4,
        "dst_count": 5,
        "fade_unmatched": True,
        "run_time": "1.2",
    })
    assert r_mp["ok"] is True
    assert "ReplacementTransform(eq1[2], eq2[4], path_arc=PI / 2)" in r_mp["source"]
    assert "Transform(eq1[1], eq2[3], path_arc=-PI / 2)" in r_mp["source"]
    assert "FadeOut(eq1[0])" in r_mp["source"]
    assert "FadeIn(eq2[0])" in r_mp["source"]

    # 6. Keyframe property interpolation
    r_kf = apply_visual_operation(r_sp["source"], {
        "op": "add_keyframe",
        "target": "eq1",
        "start_time": 1.0,
        "duration": 1.5,
        "rate_func": "snappy_curve",
        "props": {"position": [2.0, 1.0, 0.0], "scale": 1.4, "color": "YELLOW"},
    })
    assert r_kf["ok"] is True
    assert "eq1.animate.move_to([2.0, 1.0, 0.0]).scale(1.4).set_color(YELLOW)" in r_kf["source"]
    assert "at=1.0" in r_kf["source"]
    ast.parse(r_kf["source"])


def test_retime_declarations_and_add_play_clips():
    scene = '''from datacut import *

class RetimeDeclScene(InteractiveScene):
    def construct(self):
        c = Circle()
        s = Square()
        self.add(c, s)
        t = Triangle()
        self.play(FadeIn(t), run_time=1.0)
'''
    m0 = parse_scene_visual_model(scene)
    c_step = next(st for st in m0["steps"] if st["kind"] == "create" and st["target"] == "c")
    assert c_step["start_time"] == pytest.approx(0.0)

    # 1. Drag declaration `c = Circle()` to t=2.0s (splits from multi-arg self.add(c, s))
    r1 = apply_visual_operation(scene, {
        "op": "set_clip_start_time",
        "lineno": c_step["lineno"],
        "end_lineno": c_step["end_lineno"],
        "start_time": 2.0,
    })
    assert r1["ok"] is True
    assert "self.add(s)" in r1["source"]
    assert "self.add(c, at=2.0)" in r1["source"]
    assert "self.wait(" in r1["source"]
    ast.parse(r1["source"])

    # Re-parsing shows `c = Circle()` synced at 2.0s
    m1 = parse_scene_visual_model(r1["source"])
    c_step_after = next(st for st in m1["steps"] if st["kind"] == "create" and st["target"] == "c")
    assert c_step_after["start_time"] == pytest.approx(2.0)

    # 2. Drag `c = Circle()` again from 2.0s to 3.5s (updates existing self.schedule)
    r2 = apply_visual_operation(r1["source"], {
        "op": "set_clip_start_time",
        "lineno": c_step_after["lineno"],
        "end_lineno": c_step_after["end_lineno"],
        "start_time": 3.5,
    })
    assert r2["ok"] is True
    assert "self.add(c, at=3.5)" in r2["source"]
    ast.parse(r2["source"])

    # 3. Drag `t = Triangle()` (introduced via blocking self.play(FadeIn(t))) to t=1.5s
    m2 = parse_scene_visual_model(r2["source"])
    t_step = next(st for st in m2["steps"] if st["kind"] == "create" and st["target"] == "t")
    r3 = apply_visual_operation(r2["source"], {
        "op": "set_clip_start_time",
        "lineno": t_step["lineno"],
        "end_lineno": t_step["end_lineno"],
        "start_time": 1.5,
    })
    assert r3["ok"] is True
    assert "self.play_background(FadeIn(t), run_time=1.0, at=1.5)" in r3["source"]
    ast.parse(r3["source"])
    m3 = parse_scene_visual_model(r3["source"])
    t_step_after = next(st for st in m3["steps"] if st["kind"] == "create" and st["target"] == "t")
    assert t_step_after["start_time"] == pytest.approx(1.5)

    # 4. Drag a declaration EARLIER across a blocking self.play (from t=1.0s to t=0.3s)
    scene_hoist = '''from datacut import *

class HoistScene(InteractiveScene):
    def construct(self):
        title = Text("Hi")
        self.play(Write(title), run_time=1.0)
        dot = Dot()
        dot.move_to([1, 0, 0])
        self.add(dot)
'''
    mh0 = parse_scene_visual_model(scene_hoist)
    dot_step = next(st for st in mh0["steps"] if st["kind"] == "create" and st["target"] == "dot")
    assert dot_step["start_time"] == pytest.approx(1.0)
    rh = apply_visual_operation(scene_hoist, {
        "op": "set_clip_start_time",
        "lineno": dot_step["lineno"],
        "end_lineno": dot_step["end_lineno"],
        "start_time": 0.3,
    })
    assert rh["ok"] is True
    ast.parse(rh["source"])
    mh1 = parse_scene_visual_model(rh["source"])
    dot_after = next(st for st in mh1["steps"] if st["kind"] == "create" and st["target"] == "dot")
    assert dot_after["start_time"] == pytest.approx(0.3)

    # 5. Typst -> Typst morph at t=0.0 MUST insert AFTER both `eq1` and `eq2` declarations & setup!
    scene_morph0 = '''from datacut import *

class MorphAtZero(InteractiveScene):
    def construct(self):
        eq1 = Typst("x + 1 = 0")
        eq1.move_to([-2, 0, 0])
        eq2 = Typst("x = -1")
        eq2.move_to([2, 0, 0])
        self.add(eq1)
'''
    r_m0 = apply_visual_operation(scene_morph0, {
        "op": "add_typst_morph",
        "source_var": "eq1",
        "target_var": "eq2",
        "mode": "matching_shapes",
        "insert_at_time": 0.0,
        "continuous": True,
    })
    assert r_m0["ok"] is True
    ast.parse(r_m0["source"])
    assert r_m0["source"].index("eq2.move_to([2, 0, 0])") < r_m0["source"].index("TransformMatchingShapes(eq1, eq2)")

    # 6. Typst -> Typst morph from_copy + path_arc + path_func (matching & manual)
    r_mc = apply_visual_operation(scene_morph0, {
        "op": "add_typst_morph",
        "source_var": "eq1",
        "target_var": "eq2",
        "mode": "matching_shapes",
        "from_copy": True,
        "path_arc": "PI / 2",
        "path_func": "clockwise_path",
        "insert_at_time": 0.0,
        "continuous": True,
    })
    assert r_mc["ok"] is True
    assert "TransformMatchingShapes(eq1.copy(), eq2, path_arc=PI / 2, path_func=clockwise_path)" in r_mc["source"]
    ast.parse(r_mc["source"])

    r_mm = apply_visual_operation(scene_morph0, {
        "op": "add_typst_morph",
        "source_var": "eq1",
        "target_var": "eq2",
        "mode": "manual",
        "from_copy": True,
        "pairs": [{"src_idx": 0, "dst_idx": 1, "path_arc": "-PI / 2", "path_func": "counterclockwise_path"}],
        "src_count": 3,
        "dst_count": 2,
        "fade_unmatched": True,
        "insert_at_time": 0.0,
        "continuous": True,
    })
    assert r_mm["ok"] is True
    assert "TransformFromCopy(eq1[0], eq2[1], path_arc=-PI / 2, path_func=counterclockwise_path)" in r_mm["source"]
    assert "FadeOut(eq1[" not in r_mm["source"]
    assert "FadeIn(eq2[0])" in r_mm["source"]
    ast.parse(r_mm["source"])


def test_axis_numbers_custom_labels_and_axis_bound_graphs():
    scene = '''from datacut import *

class PlotScene(InteractiveScene):
    def construct(self):
        ax = Axes(x_range=(-4, 4, 1), y_range=(-2, 2, 1))
        nl = NumberLine(x_range=(-3, 3, 1))
        self.add(ax, nl)
'''
    # 1. Configure coordinate numbers on Axes & NumberLine
    r_ax = apply_visual_operation(scene, {
        "op": "configure_axis_numbers",
        "target": "ax",
        "class_name": "Axes",
        "x_values": "range(-4, 5, 2)",
        "y_values": "[-2, -1, 1, 2]",
        "font_size": "22",
    })
    assert r_ax["ok"] is True
    assert "ax.add_coordinate_labels(x_values=range(-4, 5, 2), y_values=[-2, -1, 1, 2], font_size=22)" in r_ax["source"]
    ast.parse(r_ax["source"])

    r_nl = apply_visual_operation(r_ax["source"], {
        "op": "configure_axis_numbers",
        "target": "nl",
        "class_name": "NumberLine",
        "x_values": "[-3, 0, 3]",
        "num_decimal_places": "1",
    })
    assert r_nl["ok"] is True
    assert "nl.add_numbers(x_values=[-3, 0, 3], num_decimal_places=1)" in r_nl["source"]
    ast.parse(r_nl["source"])

    # 2. Custom positioned numbers on NumberLine & Axes
    r_cust = apply_visual_operation(r_nl["source"], {
        "op": "add_axis_custom_numbers",
        "target": "nl",
        "axis_kind": "number_line",
        "label_cls": "Typst",
        "direction": "DOWN",
        "font_size": "26",
        "entries": [{"pos": "PI", "label": "pi"}, {"pos": "-1.5", "label": "-3/2"}],
    })
    assert r_cust["ok"] is True
    assert 'Typst("pi", font_size=26).next_to(nl.n2p(PI), DOWN, buff=0.2)' in r_cust["source"]
    assert 'Typst("-3/2", font_size=26).next_to(nl.n2p(-1.5), DOWN, buff=0.2)' in r_cust["source"]
    ast.parse(r_cust["source"])

    # 3. Axis-bound FunctionGraph -> ax.get_graph(...) & ParametricCurve -> ax.get_parametric_curve(...)
    r_fg = apply_visual_operation(r_cust["source"], {
        "op": "add_object",
        "class_name": "FunctionGraph",
        "var": "wave",
        "parent_axis": "ax",
        "parent_axis_class": "Axes",
        "graph_expr": "np.sin(x)",
        "add_mode": "add",
        "insert_at_time": 0.0,
    })
    assert r_fg["ok"] is True
    assert "wave = ax.get_graph(lambda x: np.sin(x), color=BLUE)" in r_fg["source"]
    assert r_fg["source"].index("ax = Axes") < r_fg["source"].index("wave = ax.get_graph")
    ast.parse(r_fg["source"])

    r_pc = apply_visual_operation(r_fg["source"], {
        "op": "add_object",
        "class_name": "ParametricCurve",
        "var": "spiral",
        "parent_axis": "ax",
        "parent_axis_class": "Axes",
        "graph_expr": "[np.cos(t), np.sin(t), 0]",
        "add_mode": "add",
        "insert_at_time": 1.0,
    })
    assert r_pc["ok"] is True
    assert "spiral = ax.get_parametric_curve(lambda t: [np.cos(t), np.sin(t), 0], t_range=[0, TAU, 0.05], color=YELLOW)" in r_pc["source"]
    assert "self.add(spiral, at=1.0)" in r_pc["source"]
    ast.parse(r_pc["source"])

    # 4. Re-parsing recognizes `wave` as FunctionGraph with parent_axis='ax', and `set_graph_axis` switches to Standalone
    m_pc = parse_scene_visual_model(r_pc["source"])
    wave_obj = next(o for o in m_pc["objects"] if o["var"] == "wave")
    assert wave_obj["class_name"] == "FunctionGraph"
    assert wave_obj["parent_axis"] == "ax"

    r_sa = apply_visual_operation(r_pc["source"], {
        "op": "set_graph_axis",
        "lineno": wave_obj["lineno"],
        "end_lineno": wave_obj["end_lineno"],
        "var": "wave",
        "class_name": "FunctionGraph",
        "parent_axis": "",
        "graph_expr": "lambda x: np.cos(x)",
        "kwargs": {"color": "BLUE"},
    })
    assert r_sa["ok"] is True
    assert "wave = FunctionGraph(lambda x: np.cos(x), color=BLUE)" in r_sa["source"]
    ast.parse(r_sa["source"])

    # 5. Multiple axes: switching a graph declared BEFORE `ax2` to `ax2` relocates it safely after `ax2`
    multi_ax_scene = '''from datacut import *

class MultiAxesScene(InteractiveScene):
    def construct(self):
        ax1 = Axes().shift(LEFT * 3)
        g = ax1.get_graph(lambda x: np.sin(x), color=BLUE)
        self.add(ax1, g)
        ax2 = Axes().shift(RIGHT * 3)
        self.add(ax2)
'''
    mm = parse_scene_visual_model(multi_ax_scene)
    g_obj = next(o for o in mm["objects"] if o["var"] == "g")
    r_sw = apply_visual_operation(multi_ax_scene, {
        "op": "set_graph_axis",
        "lineno": g_obj["lineno"],
        "end_lineno": g_obj["end_lineno"],
        "var": "g",
        "class_name": "FunctionGraph",
        "parent_axis": "ax2",
        "parent_axis_class": "Axes",
        "graph_expr": "lambda x: np.sin(x)",
        "kwargs": {"color": "BLUE"},
    })
    assert r_sw["ok"] is True
    ast.parse(r_sw["source"])
    assert r_sw["source"].index("ax2 = Axes()") < r_sw["source"].index("g = ax2.get_graph(")
    assert r_sw["source"].index("g = ax2.get_graph(") < r_sw["source"].index("self.add(g)")




















def test_add_object_built_by_a_classmethod():
    # A data file dropped on the canvas: the chart is built with from_data, named `chart`
    src = "from datacut import *\n\nclass S(Scene):\n    def construct(self):\n        pass\n"
    r = apply_visual_operation(src, {
        "op": "add_object",
        "class_name": "LineChart",
        "via": "from_data",
        "var_hint": "chart",
        "args": ['"ventas.csv"'],
        "kwargs": {"x": '"mes"', "y": '["total", "costo"]'},
        "add_mode": "add",
    })
    assert r["ok"] is True
    assert 'chart = LineChart.from_data("ventas.csv", x="mes", y=["total", "costo"])' in r["source"]
    assert "self.add(chart)" in r["source"]
    # A second one gets a name of its own
    r2 = apply_visual_operation(r["source"], {
        "op": "add_object", "class_name": "BarChart", "via": "from_data", "var_hint": "chart",
        "args": ['"ventas.csv"'], "kwargs": {"x": '"mes"', "y": '"total"'}, "add_mode": "add",
    })
    assert 'chart_2 = BarChart.from_data("ventas.csv", x="mes", y="total")' in r2["source"]
    ast.parse(r2["source"])


def test_add_object_refuses_a_constructor_that_is_not_a_name():
    src = "from datacut import *\n\nclass S(Scene):\n    def construct(self):\n        pass\n"
    r = apply_visual_operation(src, {
        "op": "add_object", "class_name": "LineChart", "via": "from_data(); import os",
        "args": [], "kwargs": {}, "add_mode": "add",
    })
    assert r["ok"] is False


def test_timeline_helpers_for_the_render_queue():
    import json
    from datacut.animation.creation import ShowCreation
    from datacut.mobject.geometry import Circle, Square
    from datacut.scene.scene import Scene
    from datacut.utils import visual_editor as ve

    scene = Scene(
        window=None,
        camera_config={"resolution": (160, 90), "fps": 10},
        file_writer_config={"write_to_movie": False, "quiet": True},
        show_animation_progress=False,
    )
    scene.timeline.force_enabled = True
    scene.play(ShowCreation(Circle()), run_time=1, name="Intro")
    scene.wait(0.5)
    scene.play(ShowCreation(Square()), run_time=1)
    import datacut.scene.timeline as tl_mod
    original = tl_mod.active_timeline
    tl_mod.active_timeline = lambda: scene.timeline
    try:
        info = json.loads(ve.timeline_chapters())
        assert info["duration"] == pytest.approx(2.5, abs=0.11)
        chapters = info["chapters"]
        assert len(chapters) == 3 and chapters[0]["label"].startswith("Intro")
        assert chapters[0]["start"] == pytest.approx(0.0) and chapters[0]["end"] == pytest.approx(chapters[1]["start"])
        assert chapters[-1]["end"] == pytest.approx(info["duration"])
        assert ve.timeline_seek(1.2) is True
        pos = json.loads(ve.timeline_position())
        assert pos["browsing"] and not pos["playing"] and pos["time"] == pytest.approx(1.2, abs=0.11)
        assert ve.timeline_play_from(0.5) is True
        assert json.loads(ve.timeline_position())["playing"] is True
        ve.timeline_stop_playing(True)
        pos = json.loads(ve.timeline_position())
        assert not pos["browsing"] and not pos["playing"]
        assert ve.timeline_play_from(10.0) is False
    finally:
        tl_mod.active_timeline = original
