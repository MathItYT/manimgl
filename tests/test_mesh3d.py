"""
Mobjects made solid and reshaped in 3D, see manimlib/mobject/mesh3d.py: the geometry each
modifier makes, how maps are read, and that moving, copying and fading a mesh keep it whole.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from manimlib.animation.fading import FadeIn
from manimlib.constants import DEGREES, OUT, PI, RIGHT, UP
from manimlib.mobject.geometry import Circle, Rectangle, Square
from manimlib.mobject.mesh3d import (
    AnimateModifier, Bend, Displace, Extrude, Mesh3D, Noise, Taper, Twist, _shared_normals,
)
from manimlib.mobject.three_dimensions import Cube, Sphere
from manimlib.scene.scene import Scene


def flat(side=2.0):
    return Square(side).set_fill("#ff0000", 1).set_stroke(width=0)


def points(mesh):
    """The mesh's points, its anchors left out"""
    return mesh.data["point"][:-6].astype(float)


def test_extrude_makes_a_closed_solid_as_deep_as_asked():
    mesh = Mesh3D(flat(), Extrude(0.5))
    p = points(mesh)
    assert p[:, 2].min() == pytest.approx(-0.25, abs=1e-6)
    assert p[:, 2].max() == pytest.approx(0.25, abs=1e-6)
    assert len(p) % 3 == 0
    # Offset puts the source at its front
    front = points(Mesh3D(flat(), Extrude(0.5, offset=-1)))
    assert front[:, 2].max() == pytest.approx(0.0, abs=1e-6)
    assert front[:, 2].min() == pytest.approx(-0.5, abs=1e-6)


@pytest.mark.parametrize("side,low,high", [
    ("front", 0.3, 0.3), ("back", -0.3, -0.3), ("both", -0.3, 0.3),
])
def test_displacement_on_one_side_or_both(side, low, high):
    mesh = Mesh3D(flat(), Displace(lambda u, v: np.ones_like(u), strength=0.3, side=side))
    z = points(mesh)[:, 2]
    assert z.min() == pytest.approx(low, abs=1e-6)
    assert z.max() == pytest.approx(high, abs=1e-6)


def test_extruded_sides_are_displaced_apart():
    up = lambda u, v: np.ones_like(u)
    front = points(Mesh3D(flat(), Extrude(0.4), Displace(up, strength=0.1, side="front")))[:, 2]
    assert (front.min(), front.max()) == pytest.approx((-0.2, 0.3), abs=1e-6)
    both = points(Mesh3D(flat(), Extrude(0.4), Displace(up, strength=0.1, side="both")))[:, 2]
    assert (both.min(), both.max()) == pytest.approx((-0.3, 0.3), abs=1e-6)


def test_an_image_raises_white_and_lowers_black_about_middle_grey():
    white = Image.fromarray(np.full((8, 8), 255, dtype=np.uint8))
    black = np.zeros((8, 8))
    z_white = points(Mesh3D(flat(), Displace(white, strength=1.0)))[:, 2]
    z_black = points(Mesh3D(flat(), Displace(black, strength=1.0)))[:, 2]
    assert z_white.max() == pytest.approx(0.5, abs=1e-6)
    assert z_black.min() == pytest.approx(-0.5, abs=1e-6)


def test_an_image_spans_the_whole_mobject():
    # Left half black, right half white
    half = np.zeros((4, 8))
    half[:, 4:] = 1.0
    mesh = Mesh3D(Rectangle(4, 1).set_fill("#ffffff", 1), Displace(half, strength=1.0, midlevel=0))
    p = points(mesh)
    assert p[p[:, 0] < -1.5, 2].max() == pytest.approx(0.0, abs=1e-6)
    assert p[p[:, 0] > 1.5, 2].min() == pytest.approx(1.0, abs=1e-6)


def test_noise():
    noise = Noise(scale=3, seed=4)
    u = np.random.default_rng(0).uniform(0, 1, 500)
    v = np.random.default_rng(1).uniform(0, 1, 500)
    values = noise(u, v)
    assert values.min() >= -1 and values.max() <= 1
    np.testing.assert_array_equal(values, Noise(scale=3, seed=4)(u, v))
    assert not noise.animated and Noise(speed=1).animated


def test_a_sphere_is_displaced_outwards():
    mesh = Mesh3D(Sphere(radius=1.0), Displace(lambda u, v: np.ones_like(u), strength=0.25))
    radii = np.linalg.norm(points(mesh) - Sphere(radius=1.0).get_center(), axis=1)
    assert radii.min() == pytest.approx(1.25, abs=0.01)
    assert radii.max() == pytest.approx(1.25, abs=0.01)


def test_coinciding_points_move_alike():
    p = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=float)
    n = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    shared = _shared_normals(p, n)
    np.testing.assert_allclose(shared[0], shared[1])
    np.testing.assert_allclose(shared[0], [np.sqrt(0.5), np.sqrt(0.5), 0])
    np.testing.assert_allclose(shared[2], [0, 0, 1])


def test_a_displaced_cube_opens_no_cracks():
    mesh = Mesh3D(Cube(side_length=2), Displace(Noise(scale=3), strength=0.3))
    # Each corner of the cube is shared by three faces, which must still meet at one point
    p = points(mesh)
    corner = np.argmin(np.linalg.norm(p - np.array([1, 1, 1]), axis=1))
    near = np.linalg.norm(p - p[corner], axis=1) < 1e-4
    assert near.sum() >= 3


def test_deformers():
    strip = Rectangle(4, 0.5).set_fill("#ffffff", 1)
    assert Mesh3D(strip, Twist(PI / 2, axis=RIGHT)).get_depth() > 0.2
    assert Mesh3D(strip, Bend(PI / 2, axis=RIGHT, toward=OUT)).get_depth() > 0.5
    tapered = points(Mesh3D(Square(2).set_fill("#ffffff", 1), Taper(1.0, axis=UP)))
    top = tapered[tapered[:, 1] > 0.9]
    bottom = tapered[tapered[:, 1] < -0.9]
    assert np.ptp(top[:, 0]) > 2.5 and np.ptp(bottom[:, 0]) < 1.5


def test_moving_it_survives_being_worked_out_again():
    displace = Displace(lambda u, v: np.ones_like(u), strength=0.1)
    mesh = Mesh3D(flat(), Extrude(0.2), displace)
    mesh.shift(2 * RIGHT).rotate(90 * DEGREES, axis=UP)
    center = mesh.get_center().copy()
    displace.strength = 0.3
    mesh.refresh()
    np.testing.assert_allclose(mesh.get_center(), center + np.array([0.1, 0, 0]), atol=1e-4)


def test_animate_modifier():
    displace = Displace(lambda u, v: np.ones_like(u), strength=0.0)
    mesh = Mesh3D(flat(), displace)
    anim = AnimateModifier(mesh, displace, strength=0.4, run_time=2)
    assert anim.get_run_time() == 2
    anim.begin()
    anim.interpolate(1.0)
    assert displace.strength == pytest.approx(0.4)
    assert points(mesh)[:, 2].max() == pytest.approx(0.4, abs=1e-6)


@pytest.mark.parametrize("modifiers", [[Extrude(0.3)], [Displace(Noise(speed=1), strength=0.2)]])
def test_fading_in(modifiers):
    scene = Scene(
        window=None, camera_config={"resolution": (160, 90), "fps": 10},
        file_writer_config={"write_to_movie": False, "quiet": True}, show_animation_progress=False,
    )
    mesh = Mesh3D(Circle().set_fill("#00ff00", 1), *modifiers)
    seen = []
    mesh.add_updater(lambda m: seen.append(float(m.data["rgba"][0, 3])) if m is mesh else None)
    scene.play(FadeIn(mesh), run_time=1)
    assert seen[1] < 0.1 and 0.3 < seen[5] < 0.7 and seen[-1] == pytest.approx(1.0)


# Animating the source

def test_a_stroke_only_shape_becomes_a_strip():
    ring = Mesh3D(Circle(radius=1).set_stroke(width=10).set_fill(opacity=0), Extrude(0.2))
    radii = np.linalg.norm(points(ring)[:, :2], axis=1)
    # As wide as the stroke is drawn, 10 * 0.01, about the circle
    assert radii.min() == pytest.approx(0.95, abs=0.01)
    assert radii.max() == pytest.approx(1.05, abs=0.01)


def test_write_on_the_source_shows_on_the_mesh():
    from manimlib.animation.creation import Write
    scene = Scene(
        window=None, camera_config={"resolution": (160, 90), "fps": 10},
        file_writer_config={"write_to_movie": False, "quiet": True}, show_animation_progress=False,
    )
    mesh = Mesh3D(Square(2).set_fill("#ff0000", 1).set_stroke(width=0), Extrude(0.2))
    full = len(mesh.data)
    sizes = []
    mesh.add_updater(lambda m: sizes.append(len(m.data)) if m is mesh else None)
    scene.play(mesh.animate_source(Write), run_time=1)
    # Its outline grows, then it is filled, and the source never enters the scene
    assert sizes[1] < sizes[3] and sizes[-1] == full
    assert mesh.source not in scene.get_mobject_family_members()
    assert mesh in scene.mobjects


def test_animate_source_takes_play_s_run_time():
    from manimlib.animation.transform import Transform
    mesh = Mesh3D(Square(2).set_fill("#ff0000", 1), Extrude(0.2))
    anim = mesh.animate_source(Transform, Circle().set_fill("#00ff00", 1))
    anim.update_rate_info(run_time=3)
    assert anim.get_run_time() == 3
    anim.begin()
    anim.interpolate(1.0)
    anim.finish()
    p = points(mesh)
    assert np.linalg.norm(p[:, :2], axis=1).max() == pytest.approx(1.0, abs=0.02)


def test_flat_meshes_without_deformers_stay_low_poly_until_deformed():
    rect = Mesh3D(Rectangle(18, 9).set_fill("#ffffff", 1).set_stroke(width=0))
    cube = Mesh3D(Cube(side_length=1))
    assert len(points(rect)) == 6
    assert len(points(cube)) == 36
    rect.add_modifier(Displace(lambda u, v: u * 0.1, strength=0.2))
    assert len(points(rect)) > 500
