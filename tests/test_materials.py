"""
Materials, lights and models for Mesh3D, see manimlib/mobject/materials.py, lights.py and
model.py: what reaches the shader, normal maps, and models coming in whole.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from manimlib.constants import DEGREES, ORIGIN, OUT, WHITE
from manimlib.mobject.geometry import Square
from manimlib.mobject.lights import (
    MAX_LIGHTS, AmbientLight, DirectionalLight, PointLight, SpotLight, light_uniforms,
)
from manimlib.mobject.materials import PBRMaterial, normal_map_from_height
from manimlib.mobject.mesh3d import Extrude, Mesh3D, TriangleMesh
from manimlib.mobject.model import Y_UP_TO_Z_UP, _gltf_lights, load_model


def test_lights_reach_the_frame_uniforms():
    spot = SpotLight([0, 0, 3], target=ORIGIN, color=WHITE, intensity=2, angle=30 * DEGREES, softness=0.5)
    u = light_uniforms([AmbientLight(intensity=0.1), spot, PointLight([1, 2, 3])])
    assert u["ambient_light"][3] == 1.0
    np.testing.assert_allclose(u["ambient_light"][:3], [0.1, 0.1, 0.1])
    assert u["light_count"][0] == 2
    np.testing.assert_allclose(u["lights_position"][0], [0, 0, 3, 1])
    np.testing.assert_allclose(u["lights_direction"][0][:3], [0, 0, -1])
    assert u["lights_direction"][0][3] == pytest.approx(np.cos(30 * DEGREES))
    assert u["lights_cone"][0][0] == pytest.approx(np.cos(15 * DEGREES))
    np.testing.assert_allclose(u["lights_color"][0][:3], [2, 2, 2])
    assert u["lights_position"].shape == (MAX_LIGHTS, 4)
    # None at all: meshes are lit as before
    assert light_uniforms([])["ambient_light"][3] == 0.0


def test_lights_move_as_mobjects():
    spot = SpotLight([0, 0, 3], target=ORIGIN)
    spot.shift(2 * OUT)
    np.testing.assert_allclose(spot.get_position(), [0, 0, 5])
    np.testing.assert_allclose(spot.get_target(), [0, 0, 2])
    sun = DirectionalLight(direction=[1, 0, 0]).rotate(90 * DEGREES, axis=OUT)
    np.testing.assert_allclose(sun.record()[2][:3], [0, 1, 0], atol=1e-9)


def test_more_lights_than_fit_are_left_out():
    u = light_uniforms([PointLight([i, 0, 0]) for i in range(MAX_LIGHTS + 3)])
    assert u["light_count"][0] == MAX_LIGHTS


def test_material_uniforms_and_flat_stand_ins():
    material = PBRMaterial(color="#ff0000", roughness=0.3, metallic=0.7, emissive=WHITE,
                           emissive_strength=2, uv_scale=(4, 2), uv_offset=(0.5, 0))
    u = material.uniforms()
    np.testing.assert_allclose(u["base_color"], [1, 0, 0, 1])
    np.testing.assert_allclose(u["emissive"][:3], [2, 2, 2])
    np.testing.assert_allclose(u["pbr"][:2], [0.3, 0.7])
    np.testing.assert_allclose(u["uv_transform"], [4, 2, 0.5, 0])
    files = material.texture_files()
    assert set(files) == {"BaseColorMap", "NormalMap", "MetalRoughMap", "EmissiveMap"}
    assert np.asarray(Image.open(files["NormalMap"]))[0, 0, :3].tolist() == [128, 128, 255]


def test_normal_map_from_height_leans_away_from_rises():
    height = np.zeros((16, 16), dtype=np.uint8)
    height[:, 8:] = 255
    normals = np.asarray(normal_map_from_height(height, strength=2.0), dtype=float) / 255 * 2 - 1
    # Flat away from the step, tilted towards -x on the step up
    np.testing.assert_allclose(normals[4, 3], [0, 0, 1], atol=0.01)
    assert normals[4, 7, 0] < -0.5


def test_mesh_carries_uv_and_material():
    mesh = Mesh3D(Square(2).set_fill(WHITE, 1), material=PBRMaterial(roughness=0.2, uv_scale=(3, 3)))
    uv = mesh.data["uv"][:-6]
    assert uv.min() == pytest.approx(0.0, abs=1e-6) and uv.max() == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(mesh.uniforms["uv_transform"], [3, 3, 0, 0])
    mesh.set_material(roughness=0.9, emissive=WHITE)
    assert mesh.uniforms["pbr"][0] == pytest.approx(0.9)
    assert mesh.uniforms["emissive"][0] == pytest.approx(1.0)
    assert mesh.texture_repeat


def test_a_triangle_mesh_keeps_its_own_uv():
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    mesh = Mesh3D(TriangleMesh(vertices, [[0, 1, 2]], uv=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]))
    uv = mesh.data["uv"][:-6]
    assert {tuple(round(float(x), 3) for x in row) for row in uv} == {(0.1, 0.2), (0.3, 0.4), (0.5, 0.6)}


def test_a_glb_comes_in_with_its_materials(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    checker = Image.fromarray(np.indices((8, 8)).sum(axis=0).astype(np.uint8) % 2 * 255)
    box = trimesh.creation.box(extents=(1, 2, 3))
    box.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(box.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=checker, roughnessFactor=0.4, metallicFactor=0.1),
    )
    path = tmp_path / "box.glb"
    trimesh.Scene({"Box": box}).export(str(path))
    model = load_model(str(path))
    mesh = model.meshes["Box"]
    assert mesh.material.texture is not None
    assert mesh.material.roughness == pytest.approx(0.4)
    # glTF's y up stands on manim's z: 2 tall in y becomes 2 tall in z
    assert model.get_depth() == pytest.approx(2.0, abs=1e-3)
    assert model.get_height() == pytest.approx(3.0, abs=1e-3)
    assert load_model(str(path), height=4).get_depth() == pytest.approx(4.0, abs=1e-3)


def test_gltf_lights_where_their_nodes_put_them():
    doc = {
        "extensions": {"KHR_lights_punctual": {"lights": [
            {"type": "spot", "color": [1, 0.5, 0], "intensity": 40,
             "spot": {"outerConeAngle": 0.6, "innerConeAngle": 0.3}},
            {"type": "point", "intensity": 20, "range": 3},
        ]}},
        "nodes": [
            {"translation": [0, 3, 0], "rotation": [-0.7071068, 0, 0, 0.7071068],
             "extensions": {"KHR_lights_punctual": {"light": 0}}},
            {"translation": [1, 0, 0], "children": [2]},
            {"translation": [0, 0, 2], "extensions": {"KHR_lights_punctual": {"light": 1}}},
        ],
        "scenes": [{"nodes": [0, 1]}],
    }
    spot, point = _gltf_lights(doc, Y_UP_TO_Z_UP, light_scale=0.05)
    np.testing.assert_allclose(spot.get_position(), [0, 0, 3], atol=1e-6)
    np.testing.assert_allclose(spot.get_target() - spot.get_position(), [0, 0, -1], atol=1e-6)
    assert spot.angle == pytest.approx(0.6) and spot.softness == pytest.approx(0.5)
    assert spot.intensity == pytest.approx(2.0)
    # A child node's light, placed through its parent; glTF's z is manim's -y
    np.testing.assert_allclose(point.get_points()[0], [1, -2, 0], atol=1e-6)
    assert point.radius == 3


# glTF animations, skins and cameras, on a file written here

def _write_gltf(path):
    import base64, json
    blobs, views, accessors = [], [], []

    def add(array, component, kind, target=None):
        data = np.ascontiguousarray(array).tobytes()
        offset = sum(len(b) for b in blobs)
        blobs.append(data + b"\0" * (-len(data) % 4))
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), **({"target": target} if target else {})})
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(array), "type": kind})
        return len(accessors) - 1

    # A strip up y, two units tall, bending at its middle
    strip = np.array([[-0.1, y, 0] for y in (0, 1, 2)] + [[0.1, y, 0] for y in (0, 1, 2)], dtype=np.float32)
    faces = np.array([0, 3, 1, 1, 3, 4, 1, 4, 2, 2, 4, 5], dtype=np.uint16)
    joints = np.zeros((6, 4), dtype=np.uint16)
    joints[:, 1] = 1
    weights = np.array([[1, 0, 0, 0], [0.5, 0.5, 0, 0], [0, 1, 0, 0]] * 2, dtype=np.float32)
    ibm = np.array([np.eye(4), np.eye(4)], dtype=np.float32)
    ibm[1][:3, 3] = [0, -1, 0]
    triangle = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    s45 = np.sqrt(0.5)
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0, 1, 3, 4]}],
        "nodes": [
            {"name": "Strip", "mesh": 0, "skin": 0},
            {"name": "Root", "children": [2]},
            {"name": "Tip", "translation": [0, 1, 0]},
            {"name": "Tri", "mesh": 1, "translation": [3, 0, 0]},
            {"name": "Cam", "camera": 0, "translation": [0, 1, 6]},
        ],
        "meshes": [
            {"primitives": [{"attributes": {
                "POSITION": add(strip, 5126, "VEC3"),
                "JOINTS_0": add(joints, 5123, "VEC4"),
                "WEIGHTS_0": add(weights, 5126, "VEC4"),
            }, "indices": add(faces, 5123, "SCALAR")}]},
            {"primitives": [{"attributes": {"POSITION": add(triangle, 5126, "VEC3")}}]},
        ],
        "skins": [{"joints": [1, 2], "inverseBindMatrices": add(ibm.transpose(0, 2, 1).reshape(2, 16), 5126, "MAT4")}],
        "cameras": [{"type": "perspective", "perspective": {"yfov": 0.6, "znear": 0.1}}],
        "animations": [
            {"name": "Bend", "samplers": [{"input": add(np.array([0, 1], dtype=np.float32), 5126, "SCALAR"),
                                           "output": add(np.array([[0, 0, 0, 1], [0, 0, s45, s45]], dtype=np.float32), 5126, "VEC4")}],
             "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}]},
            {"name": "Slide", "samplers": [{"input": add(np.array([0, 2], dtype=np.float32), 5126, "SCALAR"),
                                            "output": add(np.array([[3, 0, 0], [3, 2, 0]], dtype=np.float32), 5126, "VEC3")}],
             "channels": [{"sampler": 0, "target": {"node": 3, "path": "translation"}}]},
        ],
    }
    blob = b"".join(blobs)
    doc["buffers"] = [{"byteLength": len(blob), "uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode()}]
    doc["bufferViews"], doc["accessors"] = views, accessors
    path.write_text(json.dumps(doc))
    return path


def test_a_skinned_mesh_bends_with_its_skeleton(tmp_path):
    model = load_model(str(_write_gltf(tmp_path / "rig.gltf")))
    assert set(model.clips) == {"Bend", "Slide"}
    assert model.clip_duration("Bend") == pytest.approx(1.0)
    strip = model.meshes["Strip"].source.family_members_with_points()[0]
    # As made, standing up z, glTF's y
    assert strip.get_points()[:, 2].max() == pytest.approx(2.0, abs=1e-6)
    model.pose(1.0, "Bend")
    top = strip.get_points()[[2, 5]]
    # The upper half turned a quarter about the joint, glTF's (0, 1, 0), manim's (0, 0, 1)
    np.testing.assert_allclose(sorted(top[:, 0]), [-1.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(sorted(top[:, 2]), [0.9, 1.1], atol=1e-6)
    # Halfway, the middle row follows both joints half each
    model.pose(0.5, "Bend")
    assert strip.get_points()[2, 0] < -0.5


def test_node_animation_and_clip_animation(tmp_path):
    model = load_model(str(_write_gltf(tmp_path / "rig.gltf")))
    tri = model.meshes["Tri"]
    start = tri.get_center().copy()
    anim = model.animate_clip("Slide")
    assert anim.get_run_time() == pytest.approx(2.0)
    anim.begin()
    anim.interpolate(1.0)
    # glTF's y up is manim's z
    np.testing.assert_allclose(tri.get_center() - start, [0, 0, 2], atol=1e-5)


def test_looking_through_a_camera(tmp_path):
    from manimlib.camera.camera_frame import CameraFrame
    model = load_model(str(_write_gltf(tmp_path / "rig.gltf")))
    frame = CameraFrame()
    model.apply_camera(frame)
    assert frame.get_field_of_view() == pytest.approx(0.6)
    # At glTF (0, 1, 6) looking down its -z: manim (0, -6, 1) looking along +y
    np.testing.assert_allclose(frame.get_implied_camera_location(), [0, -6, 1], atol=1e-4)
    np.testing.assert_allclose(frame.get_inverse_camera_rotation_matrix()[2], [0, -1, 0], atol=1e-6)


# Shadows, surroundings and walls

def test_shadow_matrices_see_the_whole_scene():
    from manimlib.mobject.lights import shadow_setup
    box = np.array([[-2, -2, -1], [2, 2, 1]], dtype=float)
    corners = np.array([[x, y, z, 1] for x in (-2, 2) for y in (-2, 2) for z in (-1, 1)], dtype=float)
    spot = SpotLight([0, -6, 6], target=ORIGIN, angle=40 * DEGREES)
    sun = DirectionalLight(direction=[1, 1, -1])
    matrices, layers = shadow_setup([spot, sun, PointLight([0, 0, 5])], box)
    assert layers == {id(spot): 0, id(sun): 1}
    for layer in (0, 1):
        clip = corners @ matrices[layer].T
        ndc = clip[:, :3] / clip[:, 3:4]
        assert (clip[:, 3] > 0).all()
        assert (ndc[:, 2] >= 0).all() and (ndc[:, 2] <= 1).all()
        assert (np.abs(ndc[:, :2]) <= 1.0001).all()


def test_shadow_layers_reach_the_shader_and_stop_at_four():
    lights = [SpotLight([i, 0, 5], target=[i, 0, 0]) for i in range(6)]
    u = light_uniforms(lights, np.array([[-1, -1, -1], [1, 1, 1]], dtype=float))
    assert u["shadow_info"][1] == 4
    assert [row[2] for row in u["lights_cone"][:6]] == [0, 1, 2, 3, -1, -1]
    assert light_uniforms([SpotLight(cast_shadows=False)], np.zeros((2, 3)))["shadow_info"][1] == 0


def test_gradient_environment():
    from manimlib.mobject.materials import gradient_environment
    image = np.asarray(gradient_environment(zenith="#0000ff", horizon="#ffffff", ground="#ff0000", size=(64, 32)))
    assert image.shape == (32, 64, 3)
    assert image[0, 0, 2] > 200 and image[0, 0, 0] < 60          # the sky up top
    assert image[-1, 0, 0] > 200 and image[-1, 0, 2] < 60        # the ground below


def test_walls_have_images_of_their_own():
    from manimlib.mobject.mesh3d import _extruded_strips
    for stroke_only in (False, True):
        square = Square(2)
        square.set_fill(opacity=0).set_stroke(width=10) if stroke_only else square.set_fill(WHITE, 1)
        mesh = Mesh3D(square, Extrude(0.5))
        uv = mesh.data["uv"][:-6]
        # Round the walls u runs past the faces' 0 to 1, a whole perimeter of 8 over a span of 2
        assert uv[:, 0].max() > 3.0


def test_set_environment_reaches_the_camera():
    from manimlib.scene.scene import Scene
    from manimlib.mobject.materials import gradient_environment
    scene = Scene(window=None, camera_config={"resolution": (160, 90)},
                  file_writer_config={"write_to_movie": False, "quiet": True}, show_animation_progress=False)
    scene.set_environment(gradient_environment(), intensity=0.7, rotation=0.5)
    u = scene.camera.environment_uniforms()
    assert u[0] == 1.0 and u[1] == pytest.approx(0.7) and u[3] == pytest.approx(0.5) and u[2] > 1
    scene.set_environment(None)
    assert scene.camera.environment_uniforms()[0] == 0.0


def test_interior_spotlight_keeps_depth_precision_for_close_shadows():
    from manimlib.mobject.lights import shadow_setup
    box = np.array([[-9.0, -8.0, -1.0], [9.0, 4.0, 8.0]], dtype=float)
    spot = SpotLight([0.0, 1.5, 5.3], target=[0.0, 4.0, 2.9], angle=50 * DEGREES, radius=9.0)
    matrices, layers = shadow_setup([spot], box)
    assert layers == {id(spot): 0}
    pts = np.array([[0.0, 3.8, 2.9, 1.0], [0.0, 4.0, 2.9, 1.0]])
    clip = pts @ matrices[0].T
    ndc_z = clip[:, 2] / clip[:, 3]
    # A caster 0.2 units in front of a wall has plenty of NDC separation from the wall
    assert ndc_z[1] - ndc_z[0] > 5e-4


def test_explicit_material_color_ignores_primitive_default_tint():
    from manimlib.mobject.three_dimensions import Cube
    colored = Mesh3D(Cube(side_length=1), material=PBRMaterial(color="#ff0000"))
    uncolored = Mesh3D(Cube(side_length=1), material=PBRMaterial())
    assert colored.uniforms["pbr"][3] == 0.0
    assert uncolored.uniforms["pbr"][3] == 1.0


def test_close_text_shadow_and_metallic_pole_reflection_render():
    from manimlib.constants import PI, RIGHT
    from manimlib.mobject.geometry import Rectangle
    from manimlib.mobject.three_dimensions import Cylinder
    from manimlib.scene.scene import ThreeDScene

    scene = ThreeDScene(
        window=None, camera_config={"resolution": (320, 180)},
        file_writer_config={"write_to_movie": False, "quiet": True}, show_animation_progress=False,
    )
    scene.camera.background_rgba = [0, 0, 0, 1]
    scene.frame.reorient(0, 84, 0).move_to([0, 0, 1.2])
    wall = Mesh3D(Rectangle(16, 8).set_fill(WHITE, 1).set_stroke(width=0), material=PBRMaterial(color="#aa4422", roughness=0.9))
    wall.rotate(PI / 2, axis=RIGHT).move_to([0, 4, 3])
    bar = Mesh3D(Rectangle(3, 0.5).set_fill(WHITE, 1).set_stroke(width=0), Extrude(0.18), material=PBRMaterial(color=WHITE))
    bar.rotate(PI / 2, axis=RIGHT).move_to([0, 3.78, 3.0])
    pole = Mesh3D(Cylinder(radius=0.2, height=6, resolution=(24, 2)), smooth_angle=PI,
                  material=PBRMaterial(color="#8890a0", roughness=0.15, metallic=0.95)).move_to([-5.5, 2.2, 2.0])
    spot = SpotLight([0, 1.0, 5.5], target=[0, 4.0, 2.5], intensity=8.0, angle=55 * DEGREES, radius=10.0)
    scene.add(wall, pole, spot, AmbientLight(intensity=0.02))
    scene.update_frame(dt=0, force_draw=True)
    before = np.asarray(scene.camera.get_image())[..., :3].astype(float)

    scene.add(bar)
    scene.update_frame(dt=0, force_draw=True)
    after = np.asarray(scene.camera.get_image())[..., :3].astype(float)
    # Adding the bar casts a dark shadow strip onto the lit wall below it
    diff = after[:, 120:200] - before[:, 120:200]
    assert (diff.mean(axis=2) < -40).sum() > 50
    # Metallic pole reflects the scene lights rather than staying black
    assert after[40:140, 10:70].max() > 40
