"""
Where the mouse is in a scene whose camera may be turned in 3D or seen in perspective: not one
point but a ray, from the camera through the pixel under the mouse. What it touches, and where
something dragged with it goes, is where that ray meets the plane the thing lies in.

Scene adds to every mouse event, besides "point", where the ray meets the plane facing the
camera through the frame's middle, as it always has:

    "ray": (origin, direction), from the camera through the mouse
    "fixed_point": the mouse in the frame's own coordinates, for mobjects fixed in frame

With the camera looking straight down and no perspective to speak of all three agree, and
everything works out as it did before.
"""
from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.camera.camera_frame import CameraFrame
    from manimlib.mobject.mobject import Mobject
    from manimlib.typing import Vect3

# How far off a plane a point may be and still count as on it, in scene units
ON_PLANE = 1e-4
# How nearly edge on a plane may be seen before dragging along it gives way to dragging
# parallel to the screen, as |cos| between its normal and the line of sight
EDGE_ON = 0.15


def mouse_event_data(frame: CameraFrame, point: Vect3) -> dict:
    """What Scene adds to a mouse event at `point`, see the module's docstring"""
    point = np.asarray(point, dtype=np.float64)
    origin = np.asarray(frame.get_implied_camera_location(), dtype=np.float64)
    direction = point - origin
    norm = np.linalg.norm(direction)
    if norm < 1e-12:
        direction = -np.asarray(frame.get_inverse_camera_rotation_matrix()[2], dtype=np.float64)
    else:
        direction = direction / norm
    return {
        "ray": (origin, direction),
        "fixed_point": np.asarray(frame.to_fixed_frame_point(point), dtype=np.float64),
    }


def plane_normal(mobject: Mobject, line_of_sight: np.ndarray) -> np.ndarray:
    """
    The normal of the plane `mobject` lies in, for a flat one, otherwise or when it is seen
    nearly edge on, the line of sight, so that it is dragged parallel to the screen.
    """
    points = mobject.get_all_points() if hasattr(mobject, "get_all_points") else mobject.get_points()
    points = np.asarray(points, dtype=np.float64)
    normal = None
    if len(points) >= 3:
        centered = points - points.mean(axis=0)
        values, vectors = np.linalg.eigh(centered.T @ centered)
        # Flat where the thinnest direction is next to nothing beside the widest
        if values[0] <= 1e-9 * max(values[-1], 1e-12):
            normal = vectors[:, 0]
    if normal is None or abs(float(np.dot(normal, line_of_sight))) < EDGE_ON:
        normal = line_of_sight
    return normal / np.linalg.norm(normal)


def ray_onto_plane(
    ray: tuple[np.ndarray, np.ndarray],
    center: np.ndarray,
    normal: np.ndarray,
) -> np.ndarray | None:
    """Where `ray` meets the plane through `center` with `normal`, None if it never does"""
    origin, direction = ray
    facing = float(np.dot(direction, normal))
    if abs(facing) < 1e-9:
        return None
    t = float(np.dot(np.asarray(center) - origin, normal)) / facing
    if t < 0:
        return None
    return origin + t * direction


def is_fixed_in_frame(mobject: Mobject) -> bool:
    try:
        return bool(mobject.uniforms["is_fixed_in_frame"])
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def point_on(mobject: Mobject, event_data: dict) -> np.ndarray | None:
    """
    Where the mouse of `event_data` is on `mobject`'s plane: what it is touched at, and where it
    is dragged to. The frame's own coordinates for one fixed in frame; the event's point for an
    event made without a ray, as one dispatched by hand.
    """
    if is_fixed_in_frame(mobject) and "fixed_point" in event_data:
        return event_data["fixed_point"]
    ray = event_data.get("ray")
    if ray is None:
        return event_data.get("point")
    normal = plane_normal(mobject, ray[1])
    return ray_onto_plane(ray, mobject.get_center(), normal)


def is_touching(mobject: Mobject, event_data: dict) -> bool:
    """Whether the mouse of `event_data` is over `mobject`, see point_on"""
    point = point_on(mobject, event_data)
    if point is None:
        return False
    return bool(mobject.is_point_touching(point, buff=ON_PLANE))
