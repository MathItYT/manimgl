"""
Telling what the mouse is over, and dragging it, with the camera turned in 3D, see
manimlib/event_handler/picking.py.
"""
from __future__ import annotations

import numpy as np
import pytest

from manimlib.camera.camera_frame import CameraFrame
from manimlib.constants import DEGREES, RIGHT
from manimlib.event_handler.picking import is_touching, mouse_event_data, point_on
from manimlib.mobject.geometry import Square
from manimlib.mobject.interactive import MotionMobject


def event(frame, fixed_xy):
    """A mouse event at `fixed_xy` on the screen, as Scene makes them"""
    point = frame.from_fixed_frame_point(np.array([*fixed_xy, 0.0]))
    return {"point": point, **mouse_event_data(frame, point)}


@pytest.fixture
def turned():
    frame = CameraFrame()
    frame.set_euler_angles(theta=35 * DEGREES, phi=60 * DEGREES)
    return frame


def test_dragged_along_its_own_plane_onto_the_mouse_ray(turned):
    square = Square()
    data = event(turned, (1.3, -0.7))
    MotionMobject(square).mob_on_mouse_drag(square, data)
    center = square.get_center()
    assert center[2] == pytest.approx(0.0, abs=1e-9)
    origin, direction = data["ray"]
    to_center = center - origin
    # On the line from the camera through the mouse
    assert np.linalg.norm(np.cross(to_center, direction)) == pytest.approx(0.0, abs=1e-9)


def test_touched_where_the_ray_meets_it(turned):
    data = event(turned, (1.3, -0.7))
    under = point_on(Square(), data)
    assert is_touching(Square().move_to(under), data)
    assert not is_touching(Square().move_to(under + 3 * RIGHT), data)


def test_a_tilted_square_is_dragged_in_its_tilted_plane(turned):
    square = Square().rotate(40 * DEGREES, axis=RIGHT)
    normal = np.cross(*(square.get_points()[[3, 6]] - square.get_points()[0]))
    normal /= np.linalg.norm(normal)
    MotionMobject(square).mob_on_mouse_drag(square, event(turned, (0.8, 0.4)))
    assert float(np.dot(square.get_center(), normal)) == pytest.approx(0.0, abs=1e-9)


def test_straight_on_it_is_as_before():
    frame = CameraFrame()
    data = event(frame, (1.3, -0.7))
    assert np.allclose(point_on(Square(), data), data["point"])


def test_fixed_in_frame_uses_the_screen(turned):
    data = event(turned, (1.3, -0.7))
    square = Square().fix_in_frame()
    assert np.allclose(point_on(square, data), [1.3, -0.7, 0.0])
    assert is_touching(square.move_to([1.3, -0.7, 0.0]), data)
