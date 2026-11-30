"""
What is done in a scene's window, recorded and played back, see manimlib/scene/recording.py. With
no window, input is made by hand, between the recorder's before_input and after_input, as the
window does for every event, see Window._dispatch_scene_event.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from manimlib.config import manim_config
from manimlib.constants import RIGHT, UP
from manimlib.event_keys import Keys, Mods
from manimlib.mobject.geometry import Circle, Dot, Square
from manimlib.scene.recording import FRAME, Recording, RecordingTrack, frame_state
from manimlib.scene.scene import Scene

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


@pytest.fixture
def scene_file(tmp_path, monkeypatch):
    path = tmp_path / "my_scene.py"
    path.write_text("# a scene\n", encoding="utf-8")
    monkeypatch.setattr(manim_config.run, "file_name", str(path))
    return path


def by_hand(scene: Scene, change) -> None:
    """An input event, as the window handles one"""
    scene.recorder.before_input()
    change()
    scene.recorder.after_input()


def record_session(scene: Scene, dot: Dot):
    """Over a second: the camera panned up, and the dot dragged right, a little each frame"""
    scene.recorder.start()
    for _ in range(10):
        scene.update_frame(1 / FPS)
        by_hand(scene, lambda: scene.frame.shift(0.1 * UP))
        by_hand(scene, lambda: dot.shift(0.2 * RIGHT))
    scene.recorder.stop()


def test_input_is_recorded_and_what_the_scene_does_is_not(scene_file):
    scene = make_scene()
    dot = Dot()
    # Moved by an updater, which is no input
    circle = Circle().add_updater(lambda m, dt: m.shift(dt * UP))
    scene.add(dot, circle)
    scene.wait(1)
    record_session(scene, dot)
    recording = scene.recorder.load()
    keys = set(recording.tracks)
    assert FRAME in keys
    assert any(key.startswith("m:") and key.endswith(":Dot") for key in keys)
    assert not any(key.endswith(":Circle") for key in keys)
    frame_keys = recording.tracks[FRAME]
    assert frame_keys[0][0] == pytest.approx(1.1) and frame_keys[-1][0] == pytest.approx(2.0)
    # Kept beside the scene's file
    path = scene_file.with_name("my_scene.Scene.recording.json")
    assert json.loads(path.read_text())["version"] == 1


def test_the_recording_is_played_back_the_next_time(scene_file):
    scene = make_scene()
    dot = Dot()
    scene.add(dot)
    scene.wait(1)
    record_session(scene, dot)

    again = make_scene()
    dot2 = Dot()
    again.add(dot2)
    again._begin_build()
    again.wait(1)
    assert again.frame.get_center() == pytest.approx(np.zeros(3), abs=1e-6)
    again.wait(0.5)
    assert again.frame.get_center()[1] == pytest.approx(0.5, abs=1e-6)
    assert dot2.get_x() == pytest.approx(1.0, abs=1e-6)
    again.wait(1)
    assert again.frame.get_center()[1] == pytest.approx(1.0, abs=1e-6)
    assert dot2.get_x() == pytest.approx(2.0, abs=1e-6)


def test_the_scene_runs_on_to_the_end_of_the_recording(scene_file):
    scene = make_scene()
    scene.add(Dot())
    scene.wait(1)
    record_session(scene, scene.mobjects[1])
    again = make_scene()
    again.add(Dot())
    again.construct = lambda: again.wait(0.5)
    again.build()
    # To the end of it, a wait's last frame perhaps a little past
    assert 2.0 - 1e-6 <= again.time <= 2.0 + 1 / FPS + 1e-6
    assert again.chapters[-1][1] == "Recorded"


def test_what_was_recorded_is_seen_in_the_past(scene_file):
    scene = make_scene()
    dot = Dot()
    scene.add(dot)
    scene.wait(1)
    record_session(scene, dot)
    scene.wait(1)
    scene.timeline.seek(1.5)
    assert scene.frame.get_center()[1] == pytest.approx(0.5, abs=1e-6)
    assert dot.get_x() == pytest.approx(1.0, abs=1e-6)
    scene.timeline.go_live()
    assert dot.get_x() == pytest.approx(2.0, abs=1e-6)


def test_a_new_recording_takes_the_place_of_the_old_for_its_stretch(scene_file):
    scene = make_scene()
    dot = Dot()
    scene.add(dot)
    scene.wait(1)
    record_session(scene, dot)
    old = scene.recorder.load()
    newer = Recording()
    newer.add(FRAME, 1.4, frame_state(scene.frame))
    newer.add(FRAME, 1.6, frame_state(scene.frame))
    merged = newer.merged_over(old)
    times = [t for t, _ in merged.tracks[FRAME]]
    assert not any(1.4 < t < 1.6 for t in times)
    assert 1.4 in times and 1.6 in times and min(times) < 1.4 and max(times) > 1.6


def test_the_camera_turns_the_shortest_way():
    from scipy.spatial.transform import Rotation
    scene = make_scene()
    frame = scene.frame
    recording = Recording()
    frame.set_orientation(Rotation.from_euler("z", 170, degrees=True))
    recording.add(FRAME, 0, frame_state(frame))
    frame.set_orientation(Rotation.from_euler("z", -170, degrees=True))
    recording.add(FRAME, 1, frame_state(frame))
    RecordingTrack(scene, recording).pose(0.5)
    # Halfway between 170 and -170 degrees the short way is 180, not 0
    rotvec = frame.get_orientation().as_rotvec()
    assert abs(np.linalg.norm(rotvec) - np.pi) < 1e-3 and abs(abs(rotvec[2]) - np.pi) < 1e-3


def test_shift_r_starts_and_stops(scene_file):
    scene = make_scene()
    scene.wait(1)
    assert scene.timeline.handle_input("on_key_press", ord("r"), Mods.SHIFT)
    assert scene.recorder.recording
    scene.update_frame(0.5)
    by_hand(scene, lambda: scene.frame.shift(RIGHT))
    assert scene.timeline.handle_input("on_key_press", ord("r"), Mods.SHIFT)
    assert not scene.recorder.recording
    assert scene.recorder.load()
    # Plain r is left to the scene, which resets the camera with it
    assert not scene.timeline.handle_input("on_key_press", ord("r"), 0)


def test_nothing_done_keeps_nothing(scene_file):
    scene = make_scene()
    scene.recorder.start()
    scene.update_frame(1)
    scene.recorder.stop()
    assert not scene.recorder.load()
    assert not scene_file.with_name("my_scene.Scene.recording.json").exists()


def test_marks(scene_file):
    scene = make_scene()
    scene.wait(3)
    tl = scene.timeline
    tl.seek(1.0)
    assert tl.handle_input("on_key_press", ord("["), 0)
    tl.seek(2.0)
    # AltGr, which is Ctrl with Alt, is how many keyboards type ]
    assert tl.handle_input("on_key_press", ord("]"), Mods.CTRL | Mods.ALT)
    assert tl.marks == (pytest.approx(1.0), pytest.approx(2.0))
    tl.force_overlay = True
    tl.seek(1.5)
    assert len(tl.bar.marks_group.submobjects) == 3
    # Set again where it is, a mark is taken away
    tl.seek(2.0)
    tl.set_mark(1)
    assert tl.marks == (pytest.approx(1.0), None)


# Played back in a window, or not

def recorded_then(scene_file, **kwargs) -> Scene:
    first = make_scene()
    first.add(Dot())
    first.wait(1)
    record_session(first, first.mobjects[1])
    scene = make_scene(**kwargs)
    scene.add(Dot())
    return scene


def install_as_in_a_window(scene: Scene, writing: bool = False) -> None:
    window, scene.window = scene.window, object()
    writer = scene.file_writer.write_to_movie
    scene.file_writer.write_to_movie = writing
    try:
        scene.recorder.install()
    finally:
        scene.window = window
        scene.file_writer.write_to_movie = writer


def test_a_window_may_leave_recordings_unplayed(scene_file):
    scene = recorded_then(scene_file, play_recordings_in_window=False)
    install_as_in_a_window(scene)
    scene.wait(2.5)
    assert scene.frame.get_center() == pytest.approx(np.zeros(3), abs=1e-6)
    assert scene.mobjects[1].get_x() == pytest.approx(0.0, abs=1e-6)
    # Nor does the scene run on for them
    assert scene.recorder.extend_scene() == 0


def test_shift_m_plays_them_or_not_in_the_past_too(scene_file):
    scene = recorded_then(scene_file)
    install_as_in_a_window(scene)
    scene.wait(2.5)
    tl = scene.timeline
    tl.seek(1.5)
    assert scene.frame.get_center()[1] == pytest.approx(0.5, abs=1e-6)
    assert tl.handle_input("on_key_press", ord("m"), Mods.SHIFT)
    assert not scene.recorder.playback
    # The moment shown is worked out again, as the code alone has it
    assert scene.frame.get_center()[1] == pytest.approx(0.0, abs=1e-6)
    assert tl.handle_input("on_key_press", ord("m"), Mods.SHIFT)
    assert scene.frame.get_center()[1] == pytest.approx(0.5, abs=1e-6)


def test_a_movie_always_plays_them(scene_file):
    scene = recorded_then(scene_file, play_recordings_in_window=False)
    install_as_in_a_window(scene, writing=True)
    assert scene.recorder.playback and not scene.recorder.track.muted
    scene.wait(2.5)
    assert scene.frame.get_center()[1] == pytest.approx(1.0, abs=1e-6)


# Recordings as code

def test_a_recording_becomes_code_which_moves_as_it_did(scene_file):
    from manimlib.camera.cinematography import CameraPath, KeyframePath
    scene = make_scene()
    dot = Dot()
    scene.add(dot)
    scene.wait(1)
    record_session(scene, dot)
    recorded = {}
    replay = make_scene()
    replay.add(Dot())
    replay._begin_build()
    for t in (1.3, 1.6, 2.0):
        replay.wait(t - replay.time)
        recorded[t] = (replay.frame.get_center().copy(), replay.mobjects[1].get_center().copy())

    code = scene.recorder.export_code()
    assert "CameraPath(self.frame" in code and "KeyframePath(self.mobjects[1]" in code
    # Fewer keyframes than were recorded: a steady drag is a straight line
    assert code.count("),\n") < 2 * 11
    # Kept beside the scene's file, the recording itself set aside
    assert scene_file.with_name("my_scene.Scene.recording.py").read_text() == code
    assert not scene_file.with_name("my_scene.Scene.recording.json").exists()
    assert scene_file.with_name("my_scene.Scene.recording.converted.json").exists()

    pasted = make_scene()
    pasted.add(Dot())
    pasted._begin_build()
    assert not pasted.recorder.load()
    exec(code, {"self": pasted, "CameraPath": CameraPath, "KeyframePath": KeyframePath})
    for t, (center, dot_center) in recorded.items():
        pasted.wait(t - pasted.time)
        assert pasted.frame.get_center() == pytest.approx(center, abs=0.02), t
        assert pasted.mobjects[1].get_center() == pytest.approx(dot_center, abs=0.02), t


def test_shift_o_turns_it_into_code(scene_file):
    scene = make_scene()
    scene.wait(1)
    scene.recorder.start()
    scene.update_frame(0.5)
    by_hand(scene, lambda: scene.frame.shift(RIGHT))
    scene.update_frame(0.5)
    by_hand(scene, lambda: scene.frame.shift(RIGHT))
    scene.recorder.stop()
    assert scene.timeline.handle_input("on_key_press", ord("o"), Mods.SHIFT)
    assert scene_file.with_name("my_scene.Scene.recording.py").exists()
