"""Unit tests for vertical presets/safe zones, spring physics, cinematic VFXs,
reactive state, Manim CSS, GPU ShaderFill interpolation, declarative layouts,
and examples/docs consistency.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from manimlib.animation.physics import (
    SpringAnimation,
    SpringChain,
    SpringTracker,
    SpringValue,
    attach_spring,
    bouncy_spring,
    critically_damped_spring,
    detach_spring,
    spring,
    spring_displacement,
    spring_rate_func,
    spring_settling_time,
)
from manimlib.camera.cinematography import CameraShake
from manimlib.css import (
    BackgroundImage,
    ColorStop,
    ConicGradient,
    LinearGradient,
    RadialGradient,
    ShaderFill,
    StyleSheet,
    add_class,
    apply_css,
    get_shader_fill,
    parse_background_image,
    parse_css_color,
    parse_gradient,
    parse_length,
    set_id,
)
from manimlib.layout import Box, Card, FlexBox, Grid, HStack, Spacer, VStack, ZStack
from manimlib.mobject.geometry import Circle, Rectangle, Square
from manimlib.reactive import (
    Computed,
    Effect,
    ReactiveGroup,
    ReactiveStore,
    State,
    batch,
    bind,
    untrack,
)
from manimlib.scene.safe_zones import (
    ASPECT_PRESETS,
    SAFE_ZONE_PRESETS,
    apply_aspect_preset,
    get_safe_zone_bounds,
)
from manimlib.utils.cinematic_vfx import (
    AnamorphicLensFlare,
    ColorGrading,
    Halation,
    Letterbox,
)


# ---------------------------------------------------------------------
# 1. Vertical presets & safe zones
# ---------------------------------------------------------------------

def test_aspect_presets_and_scaling():
    assert apply_aspect_preset("9:16") == (1080, 1920)
    assert apply_aspect_preset("shorts") == (1080, 1920)
    assert apply_aspect_preset("1:1") == (1080, 1080)
    assert apply_aspect_preset("9:16", base_resolution=(1280, 720)) == (720, 1280)
    assert apply_aspect_preset("1:1", base_resolution=(854, 480)) == (480, 480)
    # Even dimensions guaranteed
    w, h = apply_aspect_preset("4:5", base_resolution=(1280, 720))
    assert w % 2 == 0 and h % 2 == 0 and h > w


def test_safe_zone_bounds():
    b = get_safe_zone_bounds("youtube_shorts", frame_width=4.5, frame_height=8.0)
    assert b["left"] < b["right"]
    assert b["bottom"] < b["top"]
    assert b["width"] == pytest.approx(b["right"] - b["left"])
    assert b["height"] == pytest.approx(b["top"] - b["bottom"])
    assert "tiktok" in SAFE_ZONE_PRESETS and "reels" in SAFE_ZONE_PRESETS
    assert "9:16" in ASPECT_PRESETS


def test_camera_frame_aspect_matches_vertical_resolution():
    from manimlib.camera.camera import Camera

    cam = Camera(resolution=(1080, 1920))
    assert cam.get_aspect_ratio() == pytest.approx(9.0 / 16.0)
    assert cam.frame.get_aspect_ratio() == pytest.approx(9.0 / 16.0)
    assert cam.frame.get_height() == pytest.approx(8.0)
    assert cam.frame.get_width() == pytest.approx(4.5)
    cam.refresh_uniforms()
    fx, fy, _ = cam.gpu.frame_uniforms["frame_rescale_factors"]
    # 2.0 / 4.5 vs 2.0 / 8.0 -> square pixels!
    assert fx == pytest.approx(2.0 / 4.5)
    assert fy == pytest.approx(2.0 / 8.0)

    # Verify pixel_coords_to_space_coords has isotropic X/Y drag sensitivity in 9:16
    from types import SimpleNamespace
    from manimlib.window import Window

    fake_win = object.__new__(Window)
    fake_win.scene = SimpleNamespace(frame=cam.frame)
    fake_win.canvas = SimpleNamespace(get_logical_size=lambda: (450, 800))
    dx = fake_win.pixel_coords_to_space_coords(100, 0, relative=True)[0]
    dy = fake_win.pixel_coords_to_space_coords(0, 100, relative=True)[1]
    assert dx == pytest.approx(1.0)
    assert dy == pytest.approx(1.0)


# ---------------------------------------------------------------------
# 2. Spring physics & cinematic VFXs
# ---------------------------------------------------------------------

def test_spring_rate_functions_and_physics():
    assert spring(0.0) == 0.0
    assert spring(1.0) == 1.0
    assert bouncy_spring(0.0) == 0.0
    assert bouncy_spring(1.0) == 1.0
    # Underdamped bouncy spring should overshoot 1.0 mid-flight
    samples = [bouncy_spring(t) for t in np.linspace(0.0, 1.0, 60)]
    assert max(samples) > 1.05
    # Critically damped spring stays bounded near [0, 1]
    cd_samples = [critically_damped_spring(t) for t in np.linspace(0.0, 1.0, 40)]
    assert max(cd_samples) <= 1.01
    assert spring_settling_time(200, 16) > 0.2
    assert spring_displacement(0.0) == 0.0

    sv = SpringValue(0.0, target=10.0, stiffness=200.0, damping=18.0)
    for _ in range(180):
        sv.step(1.0 / 60.0)
    assert sv.value == pytest.approx(10.0, abs=0.05)

    tracker = SpringTracker(0.0, stiffness=250.0, damping=20.0)
    tracker.set_target(4.0)
    for _ in range(120):
        tracker._step_spring(tracker, 1.0 / 60.0)
    assert tracker.get_value() == pytest.approx(4.0, abs=0.05)


def test_spring_chain_and_cinematic_vfx_constructors():
    c1, c2 = Circle(), Circle()
    states = SpringChain([c1, c2], stiffness=200.0, damping=18.0)
    assert len(states) == 1
    detach_spring(c2)

    cg = ColorGrading.cinematic()
    assert cg.tone_mapping == "aces"
    assert cg.copy().contrast == cg.contrast
    assert AnamorphicLensFlare().is_active(None)
    assert Halation().is_active(None)
    assert Letterbox(aspect=2.39, amount=1.0).is_active(None)

    # Full lifecycle test for CameraShake & StateAnimation
    from manimlib.camera.camera_frame import CameraFrame
    frame = CameraFrame()
    shake = CameraShake(frame, intensity=0.25, roll_degrees=2.0, run_time=0.5)
    shake.begin()
    shake.interpolate(0.3)
    shake.finish()
    assert np.allclose(frame.get_center(), [0.0, 0.0, 0.0])

    st = State(0.0)
    sa = st.animate_to(10.0, run_time=1.0)
    sa.begin()
    sa.interpolate(0.5)
    assert st.peek() == pytest.approx(5.0)
    sa.finish()
    assert st.peek() == pytest.approx(10.0)


# ---------------------------------------------------------------------
# 3. Reactive state system
# ---------------------------------------------------------------------

def test_reactive_signals_computed_effect_batch():
    a = State(2)
    b = State(3)
    total = Computed(lambda: a.value + b.value)
    doubled = Computed(lambda: total.value * 2)
    assert doubled.value == 10

    runs = []
    eff = Effect(lambda: runs.append(doubled.value))
    assert runs == [10]

    with batch():
        a.set(5)
        b.set(7)
    # Batched: effect ran only once with final value (5+7)*2 = 24
    assert runs == [10, 24]

    with untrack():
        assert a.value == 5

    eff.dispose()
    a.set(10)
    assert runs == [10, 24]


def test_reactive_store_bind_and_group():
    store = ReactiveStore(x=0.0, color="#FF0000")
    sq = Square()
    bind(sq, x=store.signal("x"))
    store.x = 2.5
    assert sq.get_center()[0] == pytest.approx(2.5)

    n = State(2)
    rg = ReactiveGroup(lambda: [Square(side_length=0.5) for _ in range(n.value)])
    assert len(rg.submobjects) == 2
    n.set(4)
    assert len(rg.submobjects) == 4
    rg.dispose()


# ---------------------------------------------------------------------
# 4. Manim CSS, GPU ShaderFill & interpolation
# ---------------------------------------------------------------------

def test_css_parser_vars_calc_media_and_gradients():
    css = """
    :root { --gap: 20px; --c1: #ff0000; --c2: #0000ff; }
    .card {
      padding: 10px 20px;
      gap: var(--gap);
      width: calc(50% - 10px);
      background: linear-gradient(90deg, var(--c1), var(--c2));
    }
    @media (orientation: portrait) {
      .card { flex-direction: column; }
    }
    """
    sheet = StyleSheet(css)
    b = Box(Square(), css_class="card")
    apply_css(b, sheet, viewport=(4.5, 8.0))
    assert b._computed_css["flex-direction"] == "column"
    assert parse_length("calc(50% - 10px)", parent_size=4.0) == pytest.approx(1.9)

    g_lin = parse_gradient("linear-gradient(to right, #ff0000 0%, #0000ff 100%)")
    assert isinstance(g_lin, LinearGradient)
    assert g_lin.angle == pytest.approx(90.0)
    g_rad = parse_gradient("radial-gradient(circle at 25% 75%, red, blue)")
    assert isinstance(g_rad, RadialGradient)
    assert g_rad.center == pytest.approx((0.25, 0.75))
    g_con = parse_gradient("conic-gradient(from 90deg, red, yellow, green)")
    assert isinstance(g_con, ConicGradient)
    assert g_con.from_angle == pytest.approx(90.0)

    bg = parse_background_image("url('assets/bg.png')")
    assert isinstance(bg, BackgroundImage) and bg.source == "assets/bg.png"
    assert parse_css_color("rgba(255, 0, 128, 0.5)")[3] == pytest.approx(0.5)


def test_vmobject_shader_fill_and_interpolation():
    c1 = Circle().set_fill("#FFFFFF", 1.0)
    c1.set_gradient_fill("linear-gradient(0deg, #ff0000, #00ff00)")
    c2 = Circle().set_fill("#FFFFFF", 1.0)
    c2.set_gradient_fill("linear-gradient(90deg, #0000ff, #ffff00)")

    # Same-type gradient interpolation -> single morphed LinearGradient
    mid = Circle().set_fill("#FFFFFF", 1.0)
    mid.interpolate(c1, c2, 0.5)
    sf = get_shader_fill(mid)
    assert isinstance(sf, ShaderFill)
    assert isinstance(sf.fill, LinearGradient)
    assert sf.fill.angle == pytest.approx(45.0)
    assert sf.mix_alpha == pytest.approx(0.0)

    # Cross-type interpolation (LinearGradient -> RadialGradient) -> GPU dual-slot mix
    c3 = Circle().set_fill("#FFFFFF", 1.0)
    c3.set_gradient_fill("radial-gradient(circle, white, black)")
    mid2 = Circle().set_fill("#FFFFFF", 1.0)
    mid2.interpolate(c1, c3, 0.4)
    sf2 = get_shader_fill(mid2)
    assert sf2 is not None
    assert sf2.fill_b is not None
    assert sf2.mix_alpha == pytest.approx(0.4)


# ---------------------------------------------------------------------
# 5. Declarative reactive layouts
# ---------------------------------------------------------------------

def test_declarative_reactive_layouts():
    gap = State(0.2)
    s1, s2, s3 = Square(side_length=1.0), Square(side_length=1.0), Square(side_length=1.0)
    row = HStack(s1, s2, s3, gap=gap)
    d1 = s2.get_center()[0] - s1.get_center()[0]
    assert d1 == pytest.approx(1.2, abs=1e-4)

    # Mutating reactive State automatically updates layout!
    gap.set(0.8)
    d2 = s2.get_center()[0] - s1.get_center()[0]
    assert d2 == pytest.approx(1.8, abs=1e-4)

    grid = Grid(Square(side_length=1.0), Square(side_length=1.0), Square(side_length=1.0), Square(side_length=1.0), columns=2, gap=0.5)
    assert len(grid.layout_children) == 4

    zs = ZStack(Square(side_length=2.0), Circle(radius=0.5))
    assert np.allclose(zs.layout_children[0].get_center(), zs.layout_children[1].get_center())

    card = Card(Square(side_length=1.0))
    assert card._bg_mobject is not None
    assert get_shader_fill(card._bg_mobject) is not None


# ---------------------------------------------------------------------
# 6. examples/docs consistency
# ---------------------------------------------------------------------

def test_examples_docs_ids_consistent():
    root = Path(__file__).resolve().parent.parent
    content = (root / "examples" / "docs" / "docs_content.js").read_text(encoding="utf-8")
    examples = (root / "examples" / "docs" / "docs_examples.js").read_text(encoding="utf-8")
    referenced = set(re.findall(r'data-example-id="(example:[^"]+)"', content))
    defined = set(re.findall(r'"(example:[^"]+)"\s*:', examples))
    missing = referenced - defined
    assert not missing, f"Missing examples in docs_examples.js: {missing}"
    # Every example entry must declare its own matching `id: "example:..."` property
    for ex_id in defined:
        assert f'id: "{ex_id}"' in examples, f"Example {ex_id} is missing id property"
