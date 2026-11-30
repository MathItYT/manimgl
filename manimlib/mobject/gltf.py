"""
A glTF 2.0 reader, .gltf with its files or embedded data and .glb, for load_model, see
manimlib.mobject.model: meshes with their metallic-roughness materials and images, the node
tree, skins, animations, cameras and KHR_lights_punctual lights.

Only what a model needs to be drawn and moved is read: triangles (mode 4), the first set of
image coordinates, vertex colors, four joints and weights a vertex for skinning, and node
animations of translation, rotation and scale, linear, step or cubic spline. Morph targets,
sparse accessors and texture transforms are left out.
"""
from __future__ import annotations

import base64
import io
import json
import struct
from pathlib import Path

import numpy as np

COMPONENT_TYPES = {
    5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32,
}
TYPE_SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def quaternion_matrix(q) -> np.ndarray:
    """A rotation as glTF writes it, x y z w, as a 3x3 matrix"""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def trs_matrix(t, r, s) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quaternion_matrix(r) * np.asarray(s)[None, :]
    m[:3, 3] = t
    return m


def _slerp(a: np.ndarray, b: np.ndarray, f: float) -> np.ndarray:
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        q = a + (b - a) * f
    else:
        theta = np.arccos(dot)
        q = (np.sin((1 - f) * theta) * a + np.sin(f * theta) * b) / np.sin(theta)
    return q / np.linalg.norm(q)


class GLTF(object):
    """A glTF file read: its JSON as `doc`, and what its accessors and images hold"""

    def __init__(self, path: str):
        self.path = Path(path)
        data = self.path.read_bytes()
        self.binary: bytes | None = None
        if data[:4] == b"glTF":
            offset = 12
            self.doc = None
            while offset < len(data):
                length, kind = struct.unpack_from("<I4s", data, offset)
                chunk = data[offset + 8:offset + 8 + length]
                if kind == b"JSON":
                    self.doc = json.loads(chunk.decode("utf-8"))
                elif kind == b"BIN\x00":
                    self.binary = chunk
                offset += 8 + length
        else:
            self.doc = json.loads(data.decode("utf-8"))
        self._buffers: dict[int, bytes] = {}
        self._images: dict[int, object] = {}

    def buffer(self, index: int) -> bytes:
        if index not in self._buffers:
            entry = self.doc["buffers"][index]
            uri = entry.get("uri")
            if uri is None:
                self._buffers[index] = self.binary or b""
            elif uri.startswith("data:"):
                self._buffers[index] = base64.b64decode(uri.split(",", 1)[1])
            else:
                self._buffers[index] = (self.path.parent / uri).read_bytes()
        return self._buffers[index]

    def view_bytes(self, index: int) -> tuple[bytes, int, int | None]:
        view = self.doc["bufferViews"][index]
        data = self.buffer(view["buffer"])
        return data, view.get("byteOffset", 0), view.get("byteStride")

    def accessor(self, index: int) -> np.ndarray:
        """What an accessor holds, as floats or integers, one row per element"""
        acc = self.doc["accessors"][index]
        dtype = np.dtype(COMPONENT_TYPES[acc["componentType"]])
        size = TYPE_SIZES[acc["type"]]
        count = acc["count"]
        if "bufferView" not in acc:
            out = np.zeros((count, size), dtype=dtype)
        else:
            data, base, stride = self.view_bytes(acc["bufferView"])
            start = base + acc.get("byteOffset", 0)
            item = dtype.itemsize * size
            if stride is None or stride == item:
                out = np.frombuffer(data, dtype=dtype, count=count * size, offset=start).reshape(count, size)
            else:
                rows = np.frombuffer(data, dtype=np.uint8, count=stride * (count - 1) + item, offset=start)
                out = np.lib.stride_tricks.as_strided(
                    rows, shape=(count, item), strides=(stride, 1),
                ).copy().view(dtype).reshape(count, size)
        if acc.get("normalized") and dtype.kind in "iu":
            out = out.astype(np.float64) / float(np.iinfo(dtype).max)
        return np.array(out)

    def image(self, index: int):
        """An image of the file, as a PIL image"""
        if index not in self._images:
            from PIL import Image
            entry = self.doc["images"][index]
            if "bufferView" in entry:
                view = self.doc["bufferViews"][entry["bufferView"]]
                data = self.buffer(view["buffer"])
                start = view.get("byteOffset", 0)
                raw = data[start:start + view["byteLength"]]
            else:
                uri = entry["uri"]
                raw = base64.b64decode(uri.split(",", 1)[1]) if uri.startswith("data:") else (self.path.parent / uri).read_bytes()
            self._images[index] = Image.open(io.BytesIO(raw)).convert("RGBA")
        return self._images[index]

    def texture_image(self, info: dict | None):
        if not info or "textures" not in self.doc:
            return None
        texture = self.doc["textures"][info["index"]]
        source = texture.get("source")
        if source is None:
            # Images in other formats, KTX2 or WebP, name their source in an extension
            for ext in texture.get("extensions", {}).values():
                source = ext.get("source", source)
        return None if source is None else self.image(source)

    # The node tree

    def node_trs(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        node = self.doc["nodes"][index]
        if "matrix" in node:
            return None
        return (
            np.array(node.get("translation", [0, 0, 0]), dtype=float),
            np.array(node.get("rotation", [0, 0, 0, 1]), dtype=float),
            np.array(node.get("scale", [1, 1, 1]), dtype=float),
        )

    def local_matrix(self, index: int, pose: dict | None = None) -> np.ndarray:
        node = self.doc["nodes"][index]
        if pose and index in pose:
            t, r, s = pose[index]
            return trs_matrix(t, r, s)
        if "matrix" in node:
            return np.asarray(node["matrix"], dtype=float).reshape(4, 4).T
        return trs_matrix(*self.node_trs(index))

    def roots(self) -> list[int]:
        scenes = self.doc.get("scenes")
        if scenes:
            return scenes[self.doc.get("scene", 0)].get("nodes", [])
        children = {c for n in self.doc.get("nodes", []) for c in n.get("children", [])}
        return [i for i in range(len(self.doc.get("nodes", []))) if i not in children]

    def world_matrices(self, pose: dict | None = None) -> dict[int, np.ndarray]:
        """Every node's matrix in the file's space, its animated nodes posed as `pose` says"""
        out: dict[int, np.ndarray] = {}
        nodes = self.doc.get("nodes", [])

        def visit(index: int, parent: np.ndarray) -> None:
            world = parent @ self.local_matrix(index, pose)
            out[index] = world
            for child in nodes[index].get("children", []):
                visit(child, world)

        for root in self.roots():
            visit(root, np.eye(4))
        return out

    # Animations

    def animation_names(self) -> list[str]:
        return [a.get("name", f"animation_{i}") for i, a in enumerate(self.doc.get("animations", []))]

    def animation_duration(self, index: int) -> float:
        anim = self.doc["animations"][index]
        return max(
            (float(self.accessor(s["input"]).max()) for s in anim["samplers"]),
            default=0.0,
        )

    def animation_tracks(self, index: int) -> list[tuple[int, str, np.ndarray, np.ndarray, str]]:
        """Each channel of an animation: its node, path, times, values and interpolation"""
        anim = self.doc["animations"][index]
        tracks = []
        for channel in anim["channels"]:
            target = channel["target"]
            if "node" not in target or target["path"] not in ("translation", "rotation", "scale"):
                continue
            sampler = anim["samplers"][channel["sampler"]]
            times = self.accessor(sampler["input"]).reshape(-1).astype(float)
            values = self.accessor(sampler["output"]).astype(float)
            tracks.append((target["node"], target["path"], times, values, sampler.get("interpolation", "LINEAR")))
        return tracks


def sample_track(times: np.ndarray, values: np.ndarray, interpolation: str, path: str, t: float) -> np.ndarray:
    """A track's value at time `t`, held before its first key and after its last"""
    cubic = interpolation == "CUBICSPLINE"
    if cubic:
        # In-tangent, value, out-tangent for each key
        keys = values.reshape(len(times), 3, -1)
        points = keys[:, 1]
    else:
        points = values.reshape(len(times), -1)
    if t <= times[0]:
        return points[0]
    if t >= times[-1]:
        return points[-1]
    k = int(np.searchsorted(times, t, side="right") - 1)
    t0, t1 = times[k], times[k + 1]
    dt = t1 - t0
    f = (t - t0) / dt if dt > 0 else 0.0
    if interpolation == "STEP":
        return points[k]
    if cubic:
        p0, m0 = keys[k, 1], keys[k, 2] * dt
        p1, m1 = keys[k + 1, 1], keys[k + 1, 0] * dt
        f2, f3 = f * f, f * f * f
        value = (2 * f3 - 3 * f2 + 1) * p0 + (f3 - 2 * f2 + f) * m0 + (-2 * f3 + 3 * f2) * p1 + (f3 - f2) * m1
        return value / np.linalg.norm(value) if path == "rotation" else value
    if path == "rotation":
        return _slerp(points[k], points[k + 1], f)
    return points[k] + (points[k + 1] - points[k]) * f
