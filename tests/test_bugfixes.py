from __future__ import annotations

import os
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image
from pydub import AudioSegment

from manimlib.animation.movement import MoveAlongPath
from manimlib.animation.numbers import ChangeDecimalToValue, ChangingDecimal
from manimlib.constants import LEFT, ORIGIN, RIGHT
from manimlib.event_keys import Mods
from manimlib.mobject.geometry import Dot, Line
from manimlib.mobject.numbers import DecimalNumber
from manimlib.mobject.types.image_mobject import ImageMobject
from manimlib.mobject.types.shader_mobject import ShaderMobject
from manimlib.renderer.shader_source import read_shader_file
from manimlib.scene.interactive_scene import InteractiveScene
from manimlib.scene.scene import Scene
from manimlib.scene.scene_file_writer import SceneFileWriter
from manimlib.utils.color import get_colormap_list
from manimlib.utils.directories import get_shader_dir
from manimlib.utils.vfx_presets import VFXAnimation


class _DummyWindow:
    def __init__(self):
        self.pressed_keys = set()
        self.gpu = MagicMock()
        self.gpu.samples = 1
        self.gpu.device = MagicMock()

    def get_size(self):
        return (1920, 1080)

    def is_key_pressed(self, key):
        return key in self.pressed_keys

    def init_for_scene(self, scene):
        pass


def test_scene_undo_and_redo_keybindings():
    scene = Scene(window=_DummyWindow(), skip_animations=True)
    scene.undo = MagicMock()
    scene.redo = MagicMock()

    # Ctrl+Z -> undo
    scene.on_key_press(ord("z"), Mods.CTRL)
    scene.undo.assert_called_once()
    scene.redo.assert_not_called()

    # Ctrl+Shift+Z -> redo (previously shadowed by Ctrl+Z)
    scene.undo.reset_mock()
    scene.on_key_press(ord("z"), Mods.CTRL | Mods.SHIFT)
    scene.redo.assert_called_once()
    scene.undo.assert_not_called()

    # Shift+Z alone -> neither undo nor redo
    scene.undo.reset_mock()
    scene.redo.reset_mock()
    scene.on_key_press(ord("z"), Mods.SHIFT)
    scene.undo.assert_not_called()
    scene.redo.assert_not_called()


def test_interactive_scene_group_ungroup_and_resize_keybindings():
    scene = InteractiveScene(window=_DummyWindow(), skip_animations=True)
    scene.crosshair = Dot()
    scene.group_selection = MagicMock()
    scene.ungroup_selection = MagicMock()
    scene.prepare_resizing = MagicMock()
    scene.toggle_selection_mode = MagicMock()
    scene.save_state = MagicMock()

    # Ctrl+G -> group
    scene.handle_key_press(ord("g"), "g", Mods.CTRL)
    scene.group_selection.assert_called_once()
    scene.ungroup_selection.assert_not_called()

    # Ctrl+Shift+G -> ungroup (previously shadowed by Ctrl+G)
    scene.group_selection.reset_mock()
    scene.handle_key_press(ord("g"), "g", Mods.CTRL | Mods.SHIFT)
    scene.ungroup_selection.assert_called_once()
    scene.group_selection.assert_not_called()

    # Plain 't' -> resize about center; Shift+t -> resize about corner; Ctrl+t -> toggle selection mode
    scene.handle_key_press(ord("t"), "t", 0)
    scene.prepare_resizing.assert_called_with(about_corner=False)

    scene.prepare_resizing.reset_mock()
    scene.handle_key_press(ord("t"), "t", Mods.SHIFT)
    scene.prepare_resizing.assert_called_with(about_corner=True)

    scene.prepare_resizing.reset_mock()
    scene.handle_key_press(ord("t"), "t", Mods.CTRL)
    scene.prepare_resizing.assert_not_called()
    scene.toggle_selection_mode.assert_called_once()


def test_audio_time_offset_subtracted_once():
    scene = MagicMock()
    writer = SceneFileWriter(scene, write_to_movie=False)
    writer.set_audio_time_offset(2.0)

    captured = []
    writer.add_audio_segment = lambda seg, time=None, gain_to_background=None: captured.append(time)

    seg = AudioSegment.silent(duration=500)
    writer.add_sound(seg, time=5.0)

    # audio_events stores true scene_time (5.0), while add_audio_segment receives 5.0 - 2.0 = 3.0
    assert len(writer.audio_events) == 1
    assert writer.audio_events[0][0] == pytest.approx(5.0)
    assert captured == [pytest.approx(3.0)]


def test_vfx_animation_respects_time_span():
    seen = []
    effect = MagicMock()
    effect._target_effect = None
    effect._attached_effects = []
    effect.mobject = None

    anim = VFXAnimation(
        Dot(),
        effect,
        lambda a: (seen.append(a), {})[1],
        run_time=4.0,
        time_span=(1.0, 3.0),
        rate_func=lambda t: t,
    )
    anim.interpolate_mobject(0.25)  # t = 1.0 -> spanned 0.0
    anim.interpolate_mobject(0.50)  # t = 2.0 -> spanned 0.5
    anim.interpolate_mobject(0.75)  # t = 3.0 -> spanned 1.0

    assert seen == [pytest.approx(0.0), pytest.approx(0.5), pytest.approx(1.0)]


def test_move_along_path_respects_time_span():
    dot = Dot()
    line = Line(LEFT * 2, RIGHT * 2)
    anim = MoveAlongPath(
        dot,
        line,
        run_time=4.0,
        time_span=(1.0, 3.0),
        rate_func=lambda t: t,
    )
    anim.interpolate_mobject(0.25)  # t = 1.0 -> start
    np.testing.assert_allclose(dot.get_center(), LEFT * 2, atol=1e-5)

    anim.interpolate_mobject(0.50)  # t = 2.0 -> midpoint
    np.testing.assert_allclose(dot.get_center(), ORIGIN, atol=1e-5)

    anim.interpolate_mobject(0.75)  # t = 3.0 -> end
    np.testing.assert_allclose(dot.get_center(), RIGHT * 2, atol=1e-5)


def test_changing_decimal_respects_rate_func():
    class _FakeDecimal(DecimalNumber):
        def __init__(self, number: float = 0.0):
            self.number = number
            self.updaters = []

        def set_value(self, number: float):
            self.number = number
            return self

        def get_value(self) -> float:
            return self.number

    num = _FakeDecimal(0.0)
    anim = ChangeDecimalToValue(num, 10.0, rate_func=lambda t: t * t)
    anim.interpolate_mobject(0.5)
    assert num.get_value() == pytest.approx(2.5)


def test_shader_mobject_uses_memory_registry_without_disk_files():
    shader_dir = get_shader_dir()
    before = set(os.listdir(shader_dir))

    mob = ShaderMobject(shader_code="return vec4f(uv.x, uv.y, 0.0, 1.0);")

    after = set(os.listdir(shader_dir))
    assert before == after
    assert not os.path.exists(os.path.join(shader_dir, mob.shader_file))

    resolved = read_shader_file(mob.shader_file)
    assert resolved is not None
    assert "return vec4f(uv.x, uv.y, 0.0, 1.0);" in resolved
    # Inserts from SHADER_MOBJECT_TEMPLATE should be expanded
    assert "#INSERT" not in resolved


def test_image_mobject_point_to_rgb_bounds_check(tmp_path):
    img_path = tmp_path / "pixel.png"
    Image.new("RGB", (4, 4), color=(100, 150, 200)).save(img_path)
    mob = ImageMobject(str(img_path))

    # Inside image succeeds
    rgb = mob.point_to_rgb(mob.get_center())
    np.testing.assert_allclose(rgb, np.array([100, 150, 200]) / 255.0, atol=1e-6)

    # Outside on X only -> must raise
    with pytest.raises(ValueError):
        mob.point_to_rgb(mob.get_center() + np.array([100.0, 0.0, 0.0]))

    # Outside on Y only (previously did NOT raise due to operator precedence bug) -> must raise
    with pytest.raises(ValueError):
        mob.point_to_rgb(mob.get_center() + np.array([0.0, 100.0, 0.0]))

    # Outside on both X and Y (previously did NOT raise either!) -> must raise
    with pytest.raises(ValueError):
        mob.point_to_rgb(mob.get_center() + np.array([100.0, 100.0, 0.0]))


def test_get_colormap_list_works_on_modern_matplotlib():
    viridis = get_colormap_list("viridis", n_colors=5)
    assert viridis.shape == (5, 3)
    assert np.all((viridis >= 0.0) & (viridis <= 1.0))

    custom = get_colormap_list("3b1b_colormap", n_colors=7)
    assert custom.shape == (7, 3)


def test_interactive_scene_selection_survives_key_repeat():
    from manimlib.mobject.mobject import Group

    scene = InteractiveScene(window=_DummyWindow(), skip_animations=True)
    scene.get_information_label = lambda: Group()
    scene.setup()
    target = Dot(np.array([0.0, 0.0, 0.0]))
    scene.add(target)

    # Start holding 's' at (-2, 1)
    scene.on_mouse_motion(np.array([-2.0, 1.0, 0.0]), np.zeros(3))
    scene.on_key_press(ord("s"), 0)
    fixed_corner = scene.selection_rectangle.fixed_corner.copy()

    # Move mouse across target while OS/browser repeats 's' keydown
    scene.on_mouse_motion(np.array([2.0, -1.0, 0.0]), np.array([4.0, -2.0, 0.0]))
    scene.on_key_press(ord("s"), 0)
    scene.on_key_press(ord("s"), 0)
    scene.update_mobjects(1 / 60)

    # fixed_corner must NOT have been reset by key repeat
    np.testing.assert_allclose(scene.selection_rectangle.fixed_corner, fixed_corner)

    # Releasing 's' must select the target inside the rectangle
    scene.on_key_release(ord("s"), 0)
    assert target in scene.selection
