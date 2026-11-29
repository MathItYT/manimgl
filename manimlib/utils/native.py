"""
Optional native versions of the geometry manimlib works out for every mobject on every frame
of an animation, from the manimlib_native extension, see native/src/lib.rs.

Each computes exactly what the numpy code it stands in for computes, to the last bit, so a
frame comes out the same with or without it; what it saves is the overhead of many small
numpy calls per mobject. Callers fall back on their numpy code wherever what is here is None,
or returns None for an input it does not mirror.

Whether the extension really agrees with numpy is checked once, here, on random inputs
before any of it is used: numpy's sums and its BLAS's products are carried out in an order
the extension copies, and should a different numpy or BLAS kernel on some machine carry
them out otherwise, the part that disagrees is simply left unused.
"""
from __future__ import annotations

import numpy as np

try:
    import manimlib_native as _ext
except ImportError:
    _ext = None


area_vector = None
subpath_ranges = None
unit_normal = None
scale_points = None
rotate_points = None
shift_points = None
shift_box = None
leaders_order = None
leaders_order_from_bounds = None
scissor_extent = None
# Matches members by identity alone, with no arithmetic to disagree on, see Mobject.become
family_refs = None
# Checked as it is used instead, against the Python tracing of the first paths traced, see
# VMobjectFromSVGPath.handle_commands
trace_path = None


def _random_paths(rng: np.random.Generator, n_paths: int) -> np.ndarray:
    """Points as a VMobject holds them: closed and open subpaths of quadratic curves"""
    pieces = []
    for _ in range(n_paths):
        n_anchors = int(rng.choice([1, 2, 3, 5, 8, 9, 17, 64, 129, 300]))
        anchors = rng.normal(size=(n_anchors, 3)) * rng.uniform(1e-3, 1e3)
        if rng.random() < 0.5:
            anchors[:, 2] = 0
        path = np.empty((2 * n_anchors - 1, 3))
        path[::2] = anchors
        path[1::2] = (anchors[:-1] + anchors[1:]) / 2
        if pieces:
            # A null curve between subpaths, its handle on the previous end
            pieces.append(pieces[-1][-1:])
        pieces.append(path)
    return np.vstack(pieces).astype(np.float32)


def _agrees(ext) -> dict[str, bool]:
    from manimlib.utils.space_ops import get_norm
    from manimlib.utils.space_ops import rotation_matrix_transpose

    rng = np.random.default_rng(0)
    ok = dict(area=True, ranges=True, normal=True, scale=True, rotate=True, shift=True, box=True)

    # Each check mirrors the numpy code in the methods using these, see VMobject
    def numpy_area(points):
        ends = _numpy_ends(points)
        starts = [0, *(ends[:-1] + 2)]
        area = np.zeros(3)
        for i1, i2 in zip(starts, ends):
            p0 = points[i1:i2 + 1][::2]
            p1 = np.vstack([p0[1:], p0[0]])
            sums = p0 + p1
            diffs = p1 - p0
            area += 0.5 * np.array([
                (sums[:, 1] * diffs[:, 2]).sum(),
                (sums[:, 2] * diffs[:, 0]).sum(),
                (sums[:, 0] * diffs[:, 1]).sum(),
            ])
        return area

    def numpy_ranges(points):
        ends = _numpy_ends(points)
        starts = [0, *(ends[:-1] + 2)]
        ranges = np.zeros((len(points), 2), dtype=np.float32)
        for start, end in zip(starts, ends):
            ranges[start:end + 2] = (-start, end)
        idx = np.arange(len(points))
        ranges[:, 0] += idx
        ranges[:, 1] -= idx
        return ranges

    # As Mobject.shift moves points and a bounding box, in place, by a float64 vector
    for trial in range(40):
        dtype = [("point", np.float32, (3,)), ("other", np.float32, (5,))]
        records = np.zeros(int(rng.integers(1, 300)), dtype=dtype)
        records["point"] = rng.normal(size=(len(records), 3)) * rng.uniform(1e-3, 1e3)
        vector = rng.normal(size=3) * rng.uniform(1e-6, 1e3)
        expected = records.copy()
        expected["point"] += vector
        got = records.copy()
        ok["shift"] &= bool(ext.shift_points(got["point"], tuple(vector.tolist())))
        ok["shift"] &= got.tobytes() == expected.tobytes()
        box = rng.normal(size=(3, 3)) * rng.uniform(1e-3, 1e3)
        expected = box + vector
        ok["box"] &= bool(ext.shift_box(box, tuple(vector.tolist())))
        ok["box"] &= box.tobytes() == expected.tobytes()

    for trial in range(60):
        records = np.zeros(1, dtype=[("point", np.float32, (3,)), ("other", np.float32, (5,))])
        points = _random_paths(rng, int(rng.integers(1, 5)))
        if trial % 4 == 0:
            # Shrunk far below a unit, where where subpaths end is judged against how far the
            # points spread, see VMobject.get_subpath_end_indices_from_points, and an
            # extension judging it against a fixed tolerance would run them together
            points = (points / max(float(np.abs(points).max()), 1e-30) * 1e-6).astype(np.float32)
        records = np.zeros(len(points), dtype=records.dtype)
        records["point"] = points
        # Read as a VMobject's are, a strided field of its records
        view = records["point"]

        if len(view) < 3:
            # Too few to be what is mirrored, which should be said rather than guessed at
            ok["area"] &= ext.area_vector(view) is None
            ok["ranges"] &= ext.subpath_ranges(view) is None
            ok["normal"] &= ext.unit_normal(view) is None
            continue
        area = numpy_area(view)
        got = ext.area_vector(view)
        ok["area"] &= got is not None and np.array(got).tobytes() == area.tobytes()

        got = ext.subpath_ranges(view)
        ok["ranges"] &= got is not None and got.tobytes() == numpy_ranges(view).tobytes()

        norm = get_norm(area)
        got = ext.unit_normal(view)
        if norm > 0:
            normal = area / norm
            rounded = np.round(normal, 6) + 0.0
            ok["normal"] &= (
                got is not None
                and np.array(got[0]).tobytes() == normal.tobytes()
                and np.array(got[1]).tobytes() == rounded.tobytes()
            )

        about = rng.normal(size=3) * rng.uniform(0, 10)
        factor = float(rng.uniform(-3, 3))
        expected = np.empty_like(records["point"])
        expected[:] = factor * (view - about) + about
        got = ext.scale_points(view, factor, tuple(about))
        ok["scale"] &= got is not None and got.tobytes() == expected.tobytes()

        axis = rng.normal(size=3) if trial % 2 else np.array([0.0, 0.0, 1.0])
        matrix = rotation_matrix_transpose(float(rng.uniform(-7, 7)), axis)
        ok["rotate"] &= ext.rotate_points(view[:1], matrix, tuple(about)) is None
        for n in (2, 3, 5, 8, 17, len(view)):
            part = view[:n]
            expected = np.empty((len(part), 3), dtype=np.float32)
            expected[:] = np.dot(part - about, matrix) + about
            got = ext.rotate_points(part, matrix, tuple(about))
            ok["rotate"] &= got is not None and got.tobytes() == expected.tobytes()
    return ok


def _agrees_render(ext) -> dict[str, bool]:
    """The renderer's two, against what they stand in for, see manimlib.utils.render_geometry"""
    from manimlib.utils import render_geometry as geo

    rng = np.random.default_rng(1)
    ok = dict(order=True, bounds=True, scissor=True)

    for trial in range(80):
        n = int(rng.integers(0, 40))
        # Few distinct values, so that ties and overlaps come up often
        z = [int(v) if trial % 2 else float(v) for v in rng.integers(-2, 3, n)]
        bboxes = []
        boxes = np.zeros((n, 4))
        for i in range(n):
            if rng.random() < 0.15:
                bboxes.append(None)
                continue
            lo = rng.integers(-5, 5, 2) * 0.5
            hi = lo + rng.integers(0, 4, 2) * 0.5
            bboxes.append((lo.astype(np.float64), hi.astype(np.float64)))
            boxes[i] = (lo[0], lo[1], hi[0], hi[1])
        pool = [object() for _ in range(3)]
        groups = [None if v == 3 else pool[v] for v in rng.integers(0, 4, n)]
        numbers = {}
        group_numbers = [
            -1 if g is None else numbers.setdefault(id(g), len(numbers)) for g in groups
        ]
        got = ext.leaders_order([float(v) for v in z], boxes, [b is not None for b in bboxes], group_numbers)
        ok["order"] &= got == geo.order_leaders(z, bboxes, groups)

        # The same, from the boxes of the members of each leader, some fixed in the frame
        bbs, fixed, owner = [], [], []
        for i in range(n):
            for _ in range(int(rng.choice([0, 0, 1, 1, 2, 5]))):
                lo = rng.normal(size=3) * rng.uniform(0.1, 10)
                hi = lo + np.abs(rng.normal(size=3))
                bbs.append(np.array([lo, (lo + hi) / 2, hi]))
                fixed.append(bool(rng.random() < 0.2))
                owner.append(i)
        r_extra = [float(v) for v in rng.uniform(0, 0.5, n) * (rng.random(n) < 0.5)]
        camera = None if trial % 4 == 0 else (
            float(rng.normal()), float(rng.normal()), 1.0 / float(rng.uniform(0.3, 3)),
        )
        expected = geo.order_leaders(z, geo.leader_bounds(bbs, fixed, owner, r_extra, camera), groups)
        got = ext.leaders_order_from_bounds(
            [float(v) for v in z], bbs, fixed, owner, r_extra, camera, group_numbers,
        )
        ok["bounds"] &= got == expected

    for trial in range(120):
        pts_list = []
        for _ in range(int(rng.integers(1, 5))):
            pts = rng.normal(size=(int(rng.integers(1, 60)), 3)) * rng.uniform(0.01, 8)
            records = np.zeros(len(pts), dtype=[("point", np.float32, (3,)), ("o", np.float32, (2,))])
            records["point"] = pts
            # A strided field of records, as a mobject's points are
            pts_list.append(records["point"][:, :3])
        fixed = trial % 3 == 0
        if fixed:
            view = None
            kz = float(rng.uniform(1, 100)) * (1 if trial % 4 else 0.05)
        else:
            view = np.eye(4) + rng.normal(size=(4, 4)) * 0.3
            view[3] = (0, 0, 0, 1)
            # Mostly in front of the camera, now and then crossing it
            kz = float(rng.uniform(0.001, 0.05)) * (1 if trial % 5 else 40)
        kx, ky = 2.0 / 14.222222222222221, 2.0 / 8.0
        width, height = int(rng.choice([854, 1920, 3840])), int(rng.choice([480, 1080, 2160]))
        padding = int(rng.integers(0, 100))
        expected = geo.scissor_extent(pts_list, view, kx, ky, kz, width, height, padding)
        got = ext.scissor_extent(pts_list, view, kx, ky, kz, float(width), float(height), padding)
        ok["scissor"] &= got is not None and tuple(got) == expected
    return ok


def _numpy_ends(points: np.ndarray) -> np.ndarray:
    span = float((points.max(0) - points.min(0)).max())
    atol = max(1e-4 * min(span, 1.0), 1e-12)
    a0, h, a1 = points[0:-1:2], points[1::2], points[2::2]
    is_end = (a0 == h).all(1) & (abs(h - a1) > atol).any(1)
    return np.append(np.where(is_end)[0] * 2, len(points) - 1)


if _ext is not None:
    try:
        _ok = _agrees(_ext)
    except Exception:
        _ok = {}
    if _ok.get("area"):
        area_vector = _ext.area_vector
    if _ok.get("ranges"):
        subpath_ranges = _ext.subpath_ranges
    if _ok.get("normal"):
        unit_normal = _ext.unit_normal
    if _ok.get("scale"):
        scale_points = _ext.scale_points
    if _ok.get("rotate"):
        rotate_points = _ext.rotate_points
    if _ok.get("shift"):
        shift_points = _ext.shift_points
    if _ok.get("box"):
        shift_box = _ext.shift_box
    try:
        _ok_render = _agrees_render(_ext)
    except Exception:
        _ok_render = {}
    if _ok_render.get("order"):
        leaders_order = _ext.leaders_order
    if _ok_render.get("bounds"):
        leaders_order_from_bounds = _ext.leaders_order_from_bounds
    if _ok_render.get("scissor"):
        scissor_extent = _ext.scissor_extent
    trace_path = getattr(_ext, "trace_path", None)
    family_refs = getattr(_ext, "family_refs", None)
