"""
Saving a scene's file makes the scene again from it, carrying on from where it had got to, see
Scene.check_hot_reload and manimlib.__main__.run_scenes. Scenes here have no window, so the file
is watched, and the timeline kept, by hand.
"""
from __future__ import annotations

import os

import pytest

from manimlib.animation.creation import ShowCreation
from manimlib.animation.transform import ApplyMethod
from manimlib.constants import RIGHT
from manimlib.mobject.geometry import Square
from manimlib.scene.scene import ReloadScene, Scene
from manimlib.utils.rate_functions import linear

FPS = 10


def make_scene(**kwargs) -> Scene:
    scene = Scene(
        window=None,
        camera_config={"resolution": (160, 90), "fps": FPS},
        file_writer_config={"write_to_movie": False, "quiet": True},
        **kwargs,
    )
    scene.timeline.force_enabled = True
    return scene


def watch(scene: Scene, path) -> None:
    scene._watched = [str(path), os.path.getmtime(path), 0.0]


def save(path, text: str, scene: Scene | None = None) -> None:
    if scene is not None:
        scene._watched[2] = 0.0  # Past the pause between looks at the file
    path.write_text(text, encoding="utf-8")
    # Later than whatever it was, however coarse the file system's clock
    stamp = os.path.getmtime(path) + 5
    os.utime(path, (stamp, stamp))


def build(scene: Scene) -> Square:
    square = Square()
    scene.play(ShowCreation(square))
    scene.play(ApplyMethod(square.shift, 2 * RIGHT), rate_func=linear)
    scene.wait(1)
    return square


def test_saving_the_file_reloads_from_where_the_scene_had_got_to(tmp_path):
    path = tmp_path / "scene.py"
    path.write_text("x = 1\n", encoding="utf-8")
    scene = make_scene()
    watch(scene, path)
    build(scene)
    scene.update_frame(0)  # Nothing saved, nothing happens
    save(path, "x = 2\n", scene)
    with pytest.raises(ReloadScene) as reload:
        scene.update_frame(0)
    assert reload.value.scene is scene
    assert reload.value.resume_time == pytest.approx(3.0)
    assert reload.value.resume_view is None


def test_the_moment_in_the_past_being_looked_at_is_kept(tmp_path):
    path = tmp_path / "scene.py"
    path.write_text("x = 1\n", encoding="utf-8")
    scene = make_scene()
    watch(scene, path)
    build(scene)
    scene.timeline.seek(1.5)
    save(path, "x = 2\n", scene)
    with pytest.raises(ReloadScene) as reload:
        scene.update_frame(0)
    assert reload.value.resume_time == pytest.approx(3.0)
    assert reload.value.resume_view == pytest.approx(1.5)


def test_a_file_which_does_not_compile_waits_for_the_next_save(tmp_path):
    path = tmp_path / "scene.py"
    path.write_text("x = 1\n", encoding="utf-8")
    scene = make_scene()
    watch(scene, path)
    save(path, "def broken(:\n")
    scene.update_frame(0)
    scene._watched[2] = 0.0  # Past the pause between looks
    save(path, "x = 3\n")
    with pytest.raises(ReloadScene):
        scene.update_frame(0)


def test_a_reload_found_mid_play_is_raised_from_the_play(tmp_path):
    path = tmp_path / "scene.py"
    path.write_text("x = 1\n", encoding="utf-8")
    scene = make_scene()
    watch(scene, path)
    save(path, "x = 2\n")
    with pytest.raises(ReloadScene):
        scene.play(ShowCreation(Square()))


def test_the_scene_made_again_skips_to_where_the_last_had_got():
    scene = make_scene(resume_time=2.0, resume_view=1.5)
    skipping = []
    original = scene.update_skipping_status

    def note():
        original()
        skipping.append((round(scene.time, 6), scene.skip_animations))

    scene.update_skipping_status = note
    square = build(scene)
    # Skipped up to 2s, its own pace from there
    assert skipping == [(0.0, True), (1.0, True), (2.0, False)]
    assert scene.resume_time is None
    assert square.get_x() == pytest.approx(2.0, abs=1e-6)
    # Resting, it goes to where the past was being looked at
    scene.arrive_at_resume()
    assert scene.timeline.browsing
    assert scene.time == pytest.approx(1.5)
    assert square.get_x() == pytest.approx(1.0, abs=1e-6)


def test_a_scene_ending_short_of_where_the_last_had_got_stops_skipping():
    scene = make_scene(resume_time=50.0)
    build(scene)
    assert scene.skip_animations
    scene.arrive_at_resume()
    assert not scene.skip_animations and scene.resume_time is None


def test_run_scenes_makes_the_scene_again(monkeypatch):
    import manimlib.__main__ as main
    import manimlib.extract_scene

    made = []

    class Fake:
        released = False

        def __init__(self, config):
            self.config = dict(config)

        def release_for_reload(self):
            self.released = True

        def run(self):
            if len(made) == 1:
                raise ReloadScene(self, resume_time=3.0, resume_view=1.0)

    def fake_main(scene_config, run_config):
        scene = Fake(scene_config)
        made.append(scene)
        return [scene]

    monkeypatch.setattr(manimlib.extract_scene, "main", fake_main)
    monkeypatch.setattr(main.manim_config.run, "show_in_window", False)
    main.run_scenes()
    assert len(made) == 2 and made[0].released
    assert made[1].config["resume_time"] == 3.0 and made[1].config["resume_view"] == 1.0
