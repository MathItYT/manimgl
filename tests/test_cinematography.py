"""
The camera moved as a film camera is, see manimlib/camera/cinematography.py
"""
from __future__ import annotations

import numpy as np
import pytest

from manimlib.camera.cinematography import (
    CameraPath, KeyframePath, euler_to_quat, quat_to_euler,
)
from manimlib.constants import RIGHT, UP
from manimlib.mobject.geometry import Dot
from manimlib.scene.scene import Scene, ThreeDScene

FPS = 10


def make_scene(cls=Scene) -> Scene:
    return cls(
        window=None,
        camera_config={"resolution": (160, 90), "fps": FPS},
        file_writer_config={"write_to_movie": False, "quiet": True},
    )


def line_of_sight(frame) -> np.ndarray:
    return -np.asarray(frame.get_inverse_camera_rotation_matrix()[2])


def test_look_at_keeps_the_camera_where_it_is_and_aims_it():
    frame = make_scene(ThreeDScene).frame
    camera = frame.get_implied_camera_location().copy()
    target = np.array([3.0, 2.0, 1.0])
    frame.look_at(target)
    assert frame.get_implied_camera_location() == pytest.approx(camera, abs=1e-5)
    to_target = (target - camera) / np.linalg.norm(target - camera)
    assert line_of_sight(frame) == pytest.approx(to_target, abs=1e-5)
    # Up stays up on screen: the frame's x axis is level
    assert abs(frame.get_orientation().as_matrix()[2, 0]) < 1e-6


def test_look_at_a_mobject():
    frame = make_scene(ThreeDScene).frame
    dot = Dot().move_to([-2, 1, 0])
    frame.look_at(dot)
    camera = frame.get_implied_camera_location()
    to_dot = (dot.get_center() - camera) / np.linalg.norm(dot.get_center() - camera)
    assert line_of_sight(frame) == pytest.approx(to_dot, abs=1e-5)


def test_following_catches_up():
    scene = make_scene()
    dot = Dot().move_to(4 * RIGHT)
    scene.add(dot)
    scene.frame.follow(dot, lag=0.2)
    scene.wait(0.2)
    x = scene.frame.get_center()[0]
    assert 0 < x < 4
    scene.wait(2)
    assert scene.frame.get_center()[0] == pytest.approx(4, abs=1e-3)
    scene.frame.stop_following()
    dot.shift(UP)
    scene.wait(1)
    assert scene.frame.get_center()[1] == pytest.approx(0, abs=1e-9)


def test_a_camera_path_goes_through_its_keyframes():
    scene = make_scene(ThreeDScene)
    frame = scene.frame
    keys = [
        (0.0, (0, 0, 0), (0, 60, 0), 8.0),
        (1.0, (2, 1, 0), (-30, 70, 0), 6.0),
        (2.0, (4, 0, 1), (-60, 75, 0), 7.0),
    ]
    centers = {}
    original = scene.emit_frame

    def emit():
        centers[round(scene.time, 6)] = (frame.get_center().copy(), frame.get_height(), quat_to_euler(frame, frame.uniforms["orientation"]))
        original()

    scene.emit_frame = emit
    scene.play(CameraPath(frame, keys))
    assert scene.time == pytest.approx(2.0)
    for t, center, euler, height in keys[1:]:
        at, h, angles = centers[round(t, 6)]
        assert at == pytest.approx(np.array(center, dtype=float), abs=1e-5)
        assert h == pytest.approx(height, abs=1e-4)
        assert angles == pytest.approx(np.array(euler, dtype=float), abs=1e-3)
    # Between keyframes, nowhere beyond them
    xs = [c[0][0] for c in centers.values()]
    assert min(xs) >= -1e-6 and max(xs) <= 4 + 1e-6


def test_a_path_may_keep_orientation_and_height():
    scene = make_scene()
    frame = scene.frame
    height = frame.get_height()
    quat = np.array(frame.uniforms["orientation"])
    scene.play(CameraPath(frame, [(0, (0, 0, 0), None, None), (1, (1, 0, 0), None, None)]))
    assert frame.get_height() == pytest.approx(height)
    assert np.array(frame.uniforms["orientation"]) == pytest.approx(quat)
    assert frame.get_center() == pytest.approx(RIGHT, abs=1e-6)


def test_euler_and_quaternions_agree_with_reorient():
    frame = make_scene(ThreeDScene).frame
    frame.reorient(-35, 65, 10)
    quat = np.array(frame.uniforms["orientation"])
    assert np.abs(np.dot(euler_to_quat(frame, (-35, 65, 10)), quat)) == pytest.approx(1, abs=1e-6)
    assert quat_to_euler(frame, quat) == pytest.approx([-35, 65, 10], abs=1e-4)


def test_keyframe_path_for_any_mobject():
    scene = make_scene()
    dot = Dot()
    scene.play(KeyframePath(dot, [(0, (0, 0, 0)), (0.5, (1, 1, 0)), (1.0, (2, 0, 0))]))
    assert dot.get_center() == pytest.approx([2, 0, 0], abs=1e-6)


def test_depth_of_field_draws():
    from manimlib.camera.cinematography import DepthOfField
    from manimlib.mobject.geometry import Square
    scene = make_scene(ThreeDScene)
    near = Square().set_fill("#FF0000", 1).shift(3 * UP)
    scene.add(near)
    scene.update_frame(force_draw=True)
    sharp = np.array(scene.get_image())
    scene.camera.add_vfx(DepthOfField(focus=50.0, aperture=3.0, max_radius=20))
    scene.update_frame(force_draw=True)
    blurred = np.array(scene.get_image())
    # Its edges softened, in a small frame not many pixels
    assert np.abs(sharp.astype(int) - blurred.astype(int)).mean() > 0.05


def test_depth_of_field_smooths_focused_silhouette_without_background_bleed():
    from manimlib.camera.cinematography import DepthOfField
    from manimlib.mobject.three_dimensions import Sphere
    scene = ThreeDScene(
        window=None,
        camera_config={"resolution": (320, 180), "fps": FPS},
        file_writer_config={"write_to_movie": False, "quiet": True},
    )
    scene.camera.background_rgba = [0, 0, 0, 1]
    ball = Sphere(radius=1.4, shading=(0, 0, 0)).set_color("#FF0000")
    scene.add(ball)
    scene.update_frame(force_draw=True)
    ref = np.array(scene.get_image())[:, :, :3].astype(float)

    far_bg = Sphere(radius=4.0, shading=(0, 0, 0)).set_color("#0000FF").move_to([0, 0, -8])
    scene.add(far_bg)
    scene.camera.add_vfx(DepthOfField(focus=ball, aperture=2.5, max_radius=18))
    scene.update_frame(force_draw=True)
    dof = np.array(scene.get_image())[:, :, :3].astype(float)

    # Interior of the focused red sphere stays untouched with zero blue background bleed,
    # and its MSAA silhouette samples remain smooth without collapsing into a binary edge
    deep_interior = (
        (ref[2:-2, 2:-2, 0] > 250)
        & (ref[:-4, 2:-2, 0] > 250) & (ref[4:, 2:-2, 0] > 250)
        & (ref[2:-2, :-4, 0] > 250) & (ref[2:-2, 4:, 0] > 250)
    )
    dof_inner = dof[2:-2, 2:-2]
    ref_inner = ref[2:-2, 2:-2]
    assert deep_interior.sum() > 500
    assert np.abs(dof_inner[deep_interior, 0] - ref_inner[deep_interior, 0]).max() <= 2.0
    assert dof_inner[deep_interior, 2].max() <= 2.0
    edge_mask = (ref[:, :, 0] > 20) & (ref[:, :, 0] < 235)
    assert edge_mask.sum() > 20
    assert np.abs(dof[edge_mask, 0] - ref[edge_mask, 0]).mean() < 24.0
