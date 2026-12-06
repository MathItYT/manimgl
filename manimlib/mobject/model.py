"""
Models made elsewhere, in Blender say, brought into a scene as Mesh3D, materials, textures and
lights and all:

    room = load_model("room.glb")                  # .glb, .gltf, .obj, .ply, .stl...
    self.add(room)                                 # its lights light the scene too
    room.meshes["Wall"].set_material(roughness=0.3)
    self.play(room.animate.rotate(PI / 4, axis=OUT))

Each part with a material of its own becomes a Mesh3D with that material, see
manimlib.mobject.materials: its color, its images for color, normals, roughness and metalness,
and what it gives off. A glTF's lights, as Blender exports them with "Punctual Lights" ticked,
become PointLight, SpotLight and DirectionalLight, see manimlib.mobject.lights.

glTF has y up, and Blender and manim's 3D scenes z, so a model is turned to stand on manim's
floor as it stood on Blender's, unless y_up=False. Its units are kept, a meter being a unit,
unless height says how tall it is to be. Each Mesh3D is a mesh like any other: modifiers apply
to it, Displace on a model's surface say.

Light intensities are in candela and lux in glTF, as bright as photographs need; light_scale
brings them to manim's, where 1 is about a lamp lighting an object a few units away.

A glTF's animations play as manim animations, its skinned meshes bending with their
skeletons, and its cameras can be looked through:

    robot = load_model("robot.glb")
    self.play(robot.animate_clip("Walk"))          # once, as long as it lasts
    robot.loop("Idle")                             # over and over while the scene goes on
    robot.apply_camera(self.frame)                 # the scene seen through its first camera
    self.play(robot.animate_clip("Fly", camera=self.frame))   # its camera moving with it

.gltf and .glb are read by manimlib.mobject.gltf; other formats by trimesh, without animations.
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = '3D & Meshes'

import json
import os
import struct
from pathlib import Path

import numpy as np

from manimlib.animation.animation import Animation
from manimlib.mobject.lights import DirectionalLight, PointLight, SpotLight
from manimlib.utils.rate_functions import linear
from manimlib.mobject.materials import PBRMaterial
from manimlib.mobject.mesh3d import Mesh3D, TriangleMesh
from manimlib.mobject.mobject import Group
from manimlib.typing import UnsignedFloat

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.mobject.lights import Light
    from manimlib.typing import Annotated, Example, ModelPath

__all__ = ["load_model", "Model3D", "ClipAnimation"]

# glTF's y up made manim's z up, as Blender's is: (x, y, z) to (x, -z, y)
Y_UP_TO_Z_UP = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])


class Model3D(Group):
    """
    What load_model brings in: a group of its meshes and lights, the meshes also by name in
    `meshes`, the lights in `lights`, and for a glTF its animations by name in `clips` and its
    cameras in `cameras`, see the module's docstring
    """

    def __init__(self, meshes: dict[str, Mesh3D], lights: list[Light], **kwargs):
        super().__init__(*meshes.values(), *lights, **kwargs)
        self.meshes = meshes
        self.lights = lights
        self.gltf = None
        self.to_scene = np.eye(4)
        # For each mesh, what posing it needs: (mesh, node, local points, skin)
        self._posable: list = []
        self.cameras: list[tuple[int, dict]] = []
        self.clip_time = 0.0

    @property
    def clips(self) -> dict[str, int]:
        if self.gltf is None:
            return {}
        return {name: i for i, name in enumerate(self.gltf.animation_names())}

    def _clip_index(self, clip: str | int) -> int:
        if isinstance(clip, int):
            return clip
        clips = self.clips
        if clip not in clips:
            raise KeyError(f"No animation called {clip!r}; there are {list(clips)}")
        return clips[clip]

    def clip_duration(self, clip: str | int = 0) -> float:
        return self.gltf.animation_duration(self._clip_index(clip)) if self.gltf else 0.0

    def _pose_matrices(self, t: float | None, clip: str | int | None) -> dict[int, np.ndarray]:
        from manimlib.mobject.gltf import sample_track
        pose = {}
        if t is not None and clip is not None and self.gltf is not None and self.gltf.doc.get("animations"):
            for node, path, times, values, interpolation in self.gltf.animation_tracks(self._clip_index(clip)):
                if node not in pose:
                    trs = self.gltf.node_trs(node)
                    if trs is None:
                        continue
                    pose[node] = [v.copy() for v in trs]
                slot = {"translation": 0, "rotation": 1, "scale": 2}[path]
                pose[node][slot] = sample_track(times, values, interpolation, path, t)
        return self.gltf.world_matrices(pose)

    def pose(self, t: float, clip: str | int = 0) -> Model3D:
        """Puts the model as its animation `clip` has it `t` seconds in"""
        if self.gltf is None:
            return self
        self.clip_time = t
        worlds = self._pose_matrices(t, clip)
        for mesh, node, local, skin in self._posable:
            if skin is None:
                m = self.to_scene @ worlds[node]
                points = local @ m[:3, :3].T + m[:3, 3]
            else:
                joints, inverse_binds, joint_ids, weights = skin
                matrices = np.array([worlds[j] @ ib for j, ib in zip(joints, inverse_binds)])
                # Each vertex moved by its joints, weighted
                homogeneous = np.concatenate([local, np.ones((len(local), 1))], axis=1)
                points = np.zeros((len(local), 3))
                for k in range(joint_ids.shape[1]):
                    m = matrices[joint_ids[:, k]]
                    moved = np.einsum("nij,nj->ni", m[:, :3, :], homogeneous)
                    points += moved * weights[:, k:k + 1]
                points = points @ self.to_scene[:3, :3].T + self.to_scene[:3, 3]
            source = mesh.source.family_members_with_points()[0]
            current = source.get_points()
            if current.shape != points.shape or not np.allclose(current, points, atol=1e-7):
                source.set_points(points)
                mesh.refresh()
        return self

    def animate_clip(self, clip: str | int = 0, camera=None, **kwargs) -> ClipAnimation:
        """An animation of the model's, as a manim animation, see ClipAnimation"""
        return ClipAnimation(self, clip, camera=camera, **kwargs)

    def loop(self, clip: str | int = 0, speed: float = 1.0) -> Model3D:
        """Plays animation `clip` over and over while the scene goes on, until stop_loop"""
        duration = max(self.clip_duration(clip), 1e-6)
        self.stop_loop()

        def advance(model, dt):
            model.clip_time = (model.clip_time + dt * speed) % duration
            model.pose(model.clip_time, clip)
        self._loop_updater = advance
        self.add_updater(advance)
        return self

    def stop_loop(self) -> Model3D:
        updater = getattr(self, "_loop_updater", None)
        if updater is not None:
            self.remove_updater(updater)
            self._loop_updater = None
        return self

    def _placement(self):
        """Where the model has been moved since it was loaded, read off one of its meshes"""
        for mesh in self.meshes.values():
            placement = mesh._placement()
            if placement is not None:
                return placement
        return None

    def apply_camera(self, frame, index: int = 0, t: float | None = None, clip: str | int = 0) -> Model3D:
        """
        Puts the scene's camera `frame` where camera `index` of the model is, at time `t` of
        animation `clip` or as it was made, wherever the model has since been moved
        """
        if not self.cameras:
            raise ValueError("This model has no cameras")
        from scipy.spatial.transform import Rotation
        node, definition = self.cameras[index]
        world = self.to_scene @ self._pose_matrices(t, clip if t is not None else None)[node]
        position = world[:3, 3]
        axes = world[:3, :3]
        placement = self._placement()
        if placement is not None:
            then, now, linear = placement
            position = now + linear @ (position - then)
            axes = linear @ axes
        u, _, vt = np.linalg.svd(axes)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            rotation[:, -1] *= -1
        frame.set_orientation(Rotation.from_matrix(rotation))
        perspective = definition.get("perspective")
        if perspective is not None:
            frame.set_field_of_view(float(perspective.get("yfov", 0.8)))
        # The frame is centered where the camera looks, as far as it focuses
        frame.move_to(position - rotation[:, 2] * frame.get_focal_distance())
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z M12 12l8-4.5 M12 12v9 M12 12L4 7.5" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


def _material(trimesh_material) -> PBRMaterial:
    """A trimesh material, glTF's metallic-roughness one or an older kind, as PBRMaterial"""
    from trimesh.visual.material import PBRMaterial as TrimeshPBR
    if trimesh_material is None:
        return PBRMaterial()
    if not isinstance(trimesh_material, TrimeshPBR):
        try:
            trimesh_material = trimesh_material.to_pbr()
        except Exception:
            return PBRMaterial()
    m = trimesh_material
    factor = np.asarray(m.baseColorFactor if m.baseColorFactor is not None else [255, 255, 255, 255], dtype=np.float64)
    if factor.max() > 1.0:
        factor = factor / 255.0
    from manimlib.utils.color import rgb_to_hex
    emissive = np.asarray(m.emissiveFactor if m.emissiveFactor is not None else [0, 0, 0], dtype=np.float64)
    strength = float(emissive.max()) if emissive.max() > 0 else 1.0
    return PBRMaterial(
        color=rgb_to_hex(factor[:3]),
        opacity=float(factor[3]) if len(factor) > 3 else 1.0,
        texture=m.baseColorTexture,
        normal_map=m.normalTexture,
        metallic_roughness_map=m.metallicRoughnessTexture,
        roughness=1.0 if m.roughnessFactor is None else float(m.roughnessFactor),
        metallic=1.0 if m.metallicFactor is None else float(m.metallicFactor),
        emissive=rgb_to_hex(np.clip(emissive / strength, 0, 1)),
        emissive_strength=strength if emissive.max() > 0 else 0.0,
        emissive_map=m.emissiveTexture,
    )


def _gltf_json(path: Path) -> dict | None:
    """A .gltf's or .glb's JSON, for what trimesh leaves out of it, its lights"""
    suffix = path.suffix.lower()
    try:
        if suffix == ".gltf":
            return json.loads(path.read_text(encoding="utf-8"))
        if suffix == ".glb":
            data = path.read_bytes()
            magic, _, _ = struct.unpack_from("<4sII", data, 0)
            if magic != b"glTF":
                return None
            length, kind = struct.unpack_from("<I4s", data, 12)
            if kind != b"JSON":
                return None
            return json.loads(data[20:20 + length].decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return None
    return None


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.eye(4)
    t[:3, 3] = node.get("translation", [0, 0, 0])
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    r = np.eye(4)
    r[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    s = np.diag([*node.get("scale", [1, 1, 1]), 1.0])
    return t @ r @ s


def _gltf_lights(doc: dict, to_scene: np.ndarray, light_scale: float) -> list[Light]:
    """The lights a glTF places, KHR_lights_punctual, where its nodes put them"""
    defs = doc.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])
    if not defs:
        return []
    nodes = doc.get("nodes", [])
    scene = doc.get("scenes", [{}])[doc.get("scene", 0)] if doc.get("scenes") else {"nodes": list(range(len(nodes)))}
    lights: list[Light] = []

    def visit(index: int, parent: np.ndarray) -> None:
        node = nodes[index]
        world = parent @ _node_matrix(node)
        ref = node.get("extensions", {}).get("KHR_lights_punctual", {}).get("light")
        if ref is not None and ref < len(defs):
            d = defs[ref]
            m = to_scene @ world
            position = m[:3, 3]
            # A glTF light shines down its node's -z
            aim = -m[:3, 2]
            aim = aim / max(np.linalg.norm(aim), 1e-9)
            color = d.get("color", [1, 1, 1])
            from manimlib.utils.color import rgb_to_hex
            hex_color = rgb_to_hex(np.clip(color, 0, 1))
            intensity = float(d.get("intensity", 1.0))
            radius = float(d.get("range", 0)) or 6.0
            kind = d.get("type", "point")
            if kind == "directional":
                lights.append(DirectionalLight(direction=aim, color=hex_color, intensity=intensity * light_scale * 20))
            elif kind == "spot":
                spot = d.get("spot", {})
                outer = float(spot.get("outerConeAngle", np.pi / 4))
                inner = float(spot.get("innerConeAngle", 0.0))
                lights.append(SpotLight(
                    position, target=position + aim, angle=outer,
                    softness=1 - inner / outer if outer > 0 else 0.5,
                    radius=radius, color=hex_color, intensity=intensity * light_scale,
                ))
            else:
                lights.append(PointLight(position, radius=radius, color=hex_color, intensity=intensity * light_scale))
        for child in node.get("children", []):
            visit(child, world)

    for root in scene.get("nodes", []):
        visit(root, np.eye(4))
    return lights


class ClipAnimation(Animation):
    """
    A glTF animation of a Model3D played as a manim animation, as long as the clip unless
    run_time says otherwise; with `camera` the scene's frame follows the model's first camera
    """

    def __init__(self, model: Model3D, clip: str | int = 0, camera=None, camera_index: int = 0, **kwargs):
        self.clip = clip
        self.camera = camera
        self.camera_index = camera_index
        self.duration = model.clip_duration(clip)
        kwargs.setdefault("run_time", max(self.duration, 1e-3))
        kwargs.setdefault("rate_func", linear)
        super().__init__(model, **kwargs)

    def interpolate_mobject(self, alpha: float) -> None:
        t = self.rate_func(alpha) * self.duration
        self.mobject.pose(t, self.clip)
        if self.camera is not None:
            self.mobject.apply_camera(self.camera, self.camera_index, t, self.clip)

    def create_starting_mobject(self):
        return self.mobject

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="3.5" y="10" width="17" height="10.5" rx="1" fill="#94A3B8"/>'
        '<path d="M3.2 8.4L19.5 4.2L20.2 6.9L3.9 11.1Z" fill="#DDDDDD"/>'
        '<path d="M6.5 7.6L8.7 9.9M10.6 6.5L12.8 8.8M14.7 5.5L16.9 7.8" stroke="#1E293B" stroke-width="1.3"/>'
        '<path d="M10 12.8L14.5 15.2L10 17.6Z" fill="#1E293B"/>'
        '</svg>'
    )


def _gltf_material(gltf, index: int | None) -> PBRMaterial:
    from manimlib.utils.color import rgb_to_hex
    if index is None:
        return PBRMaterial()
    m = gltf.doc["materials"][index]
    pbr = m.get("pbrMetallicRoughness", {})
    factor = np.asarray(pbr.get("baseColorFactor", [1, 1, 1, 1]), dtype=float)
    emissive = np.asarray(m.get("emissiveFactor", [0, 0, 0]), dtype=float)
    strength = float(m.get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0))
    peak = float(emissive.max())
    normal = m.get("normalTexture")
    return PBRMaterial(
        color=rgb_to_hex(np.clip(factor[:3], 0, 1)),
        opacity=float(factor[3]) if m.get("alphaMode") == "BLEND" else 1.0,
        texture=gltf.texture_image(pbr.get("baseColorTexture")),
        metallic_roughness_map=gltf.texture_image(pbr.get("metallicRoughnessTexture")),
        roughness=float(pbr.get("roughnessFactor", 1.0)),
        metallic=float(pbr.get("metallicFactor", 1.0)),
        normal_map=gltf.texture_image(normal),
        normal_strength=float(normal.get("scale", 1.0)) if normal else 1.0,
        emissive=rgb_to_hex(np.clip(emissive / peak, 0, 1)) if peak > 0 else "#000000",
        emissive_strength=peak * strength if peak > 0 else 0.0,
        emissive_map=gltf.texture_image(m.get("emissiveTexture")),
    )


def _load_gltf(path: Path, to_scene: np.ndarray, lights: bool, light_scale: float, mesh_kwargs: dict) -> Model3D:
    from manimlib.mobject.gltf import GLTF
    gltf = GLTF(str(path))
    doc = gltf.doc
    worlds = gltf.world_matrices()
    meshes: dict[str, Mesh3D] = {}
    posable = []
    materials: dict = {}
    for node_index, world in worlds.items():
        node = doc["nodes"][node_index]
        if "mesh" not in node:
            continue
        skin = None
        if "skin" in node:
            s = doc["skins"][node["skin"]]
            joints = s["joints"]
            if "inverseBindMatrices" in s:
                ibm = gltf.accessor(s["inverseBindMatrices"]).astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)
            else:
                ibm = np.repeat(np.eye(4)[None], len(joints), axis=0)
            skin = (joints, ibm)
        mesh_def = doc["meshes"][node["mesh"]]
        for p_index, primitive in enumerate(mesh_def.get("primitives", [])):
            if primitive.get("mode", 4) != 4 or "POSITION" not in primitive["attributes"]:
                continue
            attributes = primitive["attributes"]
            local = gltf.accessor(attributes["POSITION"]).astype(float)
            faces = (
                gltf.accessor(primitive["indices"]).astype(np.int64).reshape(-1, 3)
                if "indices" in primitive else np.arange(len(local)).reshape(-1, 3)
            )
            uv = None
            if "TEXCOORD_0" in attributes:
                uv = gltf.accessor(attributes["TEXCOORD_0"]).astype(float)
                # glTF's v runs down the image, the sampler's up it
                uv = np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1)
            colors = gltf.accessor(attributes["COLOR_0"]).astype(float) if "COLOR_0" in attributes else None
            material_def = doc["materials"][primitive["material"]] if "material" in primitive else {}
            if colors is not None and colors.shape[1] == 4 and material_def.get("alphaMode", "OPAQUE") == "OPAQUE":
                # An opaque material's alpha is ignored, glTF says, its vertices' too: models
                # are exported with it at 0, which would leave them unseen
                colors[:, 3] = 1.0
            skin_data = None
            if skin is not None and "JOINTS_0" in attributes and "WEIGHTS_0" in attributes:
                joint_ids = gltf.accessor(attributes["JOINTS_0"]).astype(np.int64)
                weights = gltf.accessor(attributes["WEIGHTS_0"]).astype(float)
                weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
                skin_data = (skin[0], skin[1], joint_ids, weights)
            if skin_data is None:
                m = to_scene @ world
                points = local @ m[:3, :3].T + m[:3, 3]
            else:
                points = None
            material_index = primitive.get("material")
            if material_index not in materials:
                materials[material_index] = _gltf_material(gltf, material_index)
            source = TriangleMesh(points if points is not None else local, faces, uv=uv, colors=colors)
            name = node.get("name") or mesh_def.get("name") or f"node_{node_index}"
            if len(mesh_def.get("primitives", [])) > 1:
                name = f"{name}_{p_index}"
            while name in meshes:
                name += "_"
            mesh = Mesh3D(source, material=materials[material_index], **mesh_kwargs)
            meshes[name] = mesh
            posable.append((mesh, node_index, local, skin_data))

    found_lights = _gltf_lights(doc, to_scene, light_scale) if lights else []
    model = Model3D(meshes, found_lights)
    model.gltf = gltf
    model.to_scene = to_scene
    model._posable = posable
    model.cameras = [
        (i, doc["cameras"][n["camera"]]) for i, n in enumerate(doc.get("nodes", []))
        if "camera" in n and n["camera"] < len(doc.get("cameras", []))
    ]
    # Skinned meshes are posed as made, which their vertices alone do not say
    if any(skin is not None for _, _, _, skin in posable):
        model.pose(0.0, None)
    return model


def load_model(
    path: Annotated[ModelPath, Example('"model.glb"')],
    height: UnsignedFloat | None = None,
    y_up: bool = True,
    lights: bool = True,
    light_scale: float = 0.05,
    smooth_angle: float | None = None,
    **mesh_kwargs,
) -> Model3D:
    """
    A model file as a Model3D, see the module's docstring.

    height: how tall it is to be, in scene units; as it was made otherwise
    y_up: whether it was made with y up, as glTF always is, and so is to be turned z up
    lights: whether to bring in its lights too
    light_scale: what its lights' intensities are multiplied by
    mesh_kwargs: for each Mesh3D, shading or smooth_angle say
    """
    from manimlib.utils.file_ops import find_file
    dirs = [""]
    if os.path.isdir("/assets"):
        dirs.append("/assets")
    path = Path(find_file(str(path), directories=dirs))
    to_scene = Y_UP_TO_Z_UP if y_up else np.eye(4)
    if smooth_angle is not None:
        mesh_kwargs["smooth_angle"] = smooth_angle
    if path.suffix.lower() in (".gltf", ".glb"):
        model = _load_gltf(path, to_scene, lights, light_scale, mesh_kwargs)
        return _scaled(model, height, y_up)

    import trimesh
    scene = trimesh.load(str(path), force="scene")

    meshes: dict[str, Mesh3D] = {}
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node_name]
        geometry = scene.geometry.get(geometry_name)
        if not isinstance(geometry, trimesh.Trimesh) or len(geometry.faces) == 0:
            continue
        mesh = geometry.copy()
        mesh.apply_transform(to_scene @ transform)
        visual = mesh.visual
        uv = getattr(visual, "uv", None)
        if uv is not None and len(uv) == len(mesh.vertices):
            uv = np.asarray(uv, dtype=np.float64).copy()
            # glTF's v runs down the image, the sampler's up it
            uv[:, 1] = 1.0 - uv[:, 1]
        else:
            uv = None
        colors = None
        if getattr(visual, "kind", None) == "vertex":
            colors = np.asarray(visual.vertex_colors, dtype=np.float64)
        material = _material(getattr(visual, "material", None))
        source = TriangleMesh(mesh.vertices, mesh.faces, uv=uv, colors=colors)
        name = str(node_name)
        while name in meshes:
            name += "_"
        meshes[name] = Mesh3D(source, material=material, **mesh_kwargs)

    found_lights: list[Light] = []
    if lights:
        doc = _gltf_json(path)
        if doc is not None:
            found_lights = _gltf_lights(doc, to_scene, light_scale)

    return _scaled(Model3D(meshes, found_lights), height, y_up)


def _scaled(model: Model3D, height: UnsignedFloat | None, y_up: bool) -> Model3D:
    if height is not None and model.meshes:
        box = Group(*model.meshes.values())
        scale = height / max(box.get_depth() if y_up else box.get_height(), 1e-9)
        model.scale(scale, about_point=np.zeros(3))
    return model
