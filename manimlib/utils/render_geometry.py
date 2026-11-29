"""
The arithmetic of two things the renderer works out every frame, kept apart from the
renderer so that it can be held against the native versions of it on import, see
manimlib.utils.native, without bringing in the gpu.

    leader_bounds: the 2D boxes Renderer.optimize_leaders_dag judges overlaps by
    order_leaders: the order Renderer.optimize_leaders_dag draws leaders in
    scissor_extent: the pixels PostProcessor.get_scissor_rect clips an effect to

Each is what those methods did inline before, unchanged, and what they still do wherever
the native version is missing or turned down.
"""
from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Sequence


def leader_bounds(
    bbs: Sequence[np.ndarray],
    fixed: Sequence[bool],
    owner: Sequence[int],
    r_extra: Sequence[float],
    camera: tuple[float, float, float] | None,
) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """
    Each leader's 2D box, None for one with no points: the boxes of its members, `bbs`, each
    belonging to the leader `owner` names, those of a leader together and in order. A member's
    box is taken relative to the camera's center (cx, cy) and over its scale, inv being one
    over it, unless it is fixed in the frame or there is no camera. The whole is then widened by
    the leader's `r_extra`, for its effects reaching beyond it.
    """
    n = len(r_extra)
    bmins: list[np.ndarray | None] = [None] * n
    bmaxs: list[np.ndarray | None] = [None] * n
    for bb, is_fixed, idx in zip(bbs, fixed, owner):
        mmin = bb[0][:2]
        mmax = bb[2][:2]
        if camera is not None and not is_fixed:
            cam_cx, cam_cy, inv_scale = camera
            mmin = np.array([(mmin[0] - cam_cx) * inv_scale, (mmin[1] - cam_cy) * inv_scale])
            mmax = np.array([(mmax[0] - cam_cx) * inv_scale, (mmax[1] - cam_cy) * inv_scale])
        if bmins[idx] is None:
            bmins[idx] = mmin.copy()
            bmaxs[idx] = mmax.copy()
        else:
            np.minimum(bmins[idx], mmin, out=bmins[idx])
            np.maximum(bmaxs[idx], mmax, out=bmaxs[idx])
    return [
        None if bmins[i] is None else (bmins[i] - r_extra[i], bmaxs[i] + r_extra[i])
        for i in range(n)
    ]


def order_leaders(
    z: Sequence[Any],
    bboxes: Sequence[tuple[np.ndarray, np.ndarray] | None],
    groups: Sequence[Any],
) -> list[int]:
    """
    Leaders put in an order which draws each after whatever it must be drawn over: a later
    one sitting higher, or as high and overlapping it. Among those free to go next, one from
    the group drawn last is taken while there is one, so that a group's effect pass is shared,
    and otherwise whichever came first.

    `z` holds each leader's z_index, `bboxes` its 2D (min, max) box or None, and `groups`
    its vfx group or None, told apart by identity.
    """
    n = len(z)
    in_degree = [0] * n
    adj: list[list[int]] = [[] for _ in range(n)]

    for i in range(n):
        bi = bboxes[i]
        zi = z[i]
        for j in range(i + 1, n):
            zj = z[j]
            bj = bboxes[j]
            overlaps = (
                bi is not None and bj is not None
                and not (bi[1][0] < bj[0][0] or bi[0][0] > bj[1][0]
                         or bi[1][1] < bj[0][1] or bi[0][1] > bj[1][1])
            )
            if (zj > zi) or (zj == zi and overlaps):
                adj[i].append(j)
                in_degree[j] += 1

    ready = [i for i in range(n) if in_degree[i] == 0]
    ordered: list[int] = []
    current_group = None

    while ready:
        candidate_idx: int | None = None
        if current_group is not None:
            for idx in ready:
                if groups[idx] is current_group:
                    candidate_idx = idx
                    break

        if candidate_idx is None:
            candidate_idx = min(ready)
            current_group = groups[candidate_idx]

        ready.remove(candidate_idx)
        ordered.append(candidate_idx)

        for succ in adj[candidate_idx]:
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                ready.append(succ)

    return ordered


def scissor_extent(
    pts_list: list[np.ndarray],
    view: np.ndarray | None,
    kx: float,
    ky: float,
    kz: float,
    width: int,
    height: int,
    padding: int,
) -> tuple[bool, int, int, int, int]:
    """
    The pixels a set of points lands on, with the corners of their 3D box, padded and not yet
    clamped: (whole screen, min x, min y, max x, max y), the first true, and the rest
    meaningless, where some point is behind or crosses the camera, or projects off to infinity.

    Projected as project_point.wgsl projects, by `view` and then scaled by kx, ky and, along z,
    kz. A mobject fixed in the frame has no view, and its z is divided by kz instead.
    """
    points = np.vstack(pts_list)

    # The 8 corners of the 3D box, to cover thickness and curvature
    min_xyz = np.min(points, axis=0)
    max_xyz = np.max(points, axis=0)
    bbox_corners = np.array([
        [min_xyz[0], min_xyz[1], min_xyz[2]],
        [min_xyz[0], min_xyz[1], max_xyz[2]],
        [min_xyz[0], max_xyz[1], min_xyz[2]],
        [min_xyz[0], max_xyz[1], max_xyz[2]],
        [max_xyz[0], min_xyz[1], min_xyz[2]],
        [max_xyz[0], min_xyz[1], max_xyz[2]],
        [max_xyz[0], max_xyz[1], min_xyz[2]],
        [max_xyz[0], max_xyz[1], max_xyz[2]],
    ], dtype=np.float64)
    all_points = np.vstack([points, bbox_corners])

    if view is None:
        cam_points = all_points
        scaled_x = cam_points[:, 0] * kx
        scaled_y = cam_points[:, 1] * ky
        scaled_z = cam_points[:, 2] / kz
    else:
        p4 = np.hstack([all_points, np.ones((len(all_points), 1), dtype=np.float64)])
        cam_points = (p4 @ view.T)[:, :3]
        scaled_x = cam_points[:, 0] * kx
        scaled_y = cam_points[:, 1] * ky
        scaled_z = cam_points[:, 2] * kz

    # The perspective divide of project_point.wgsl: w = 1.0 - scaled.z
    w_clip = 1.0 - scaled_z

    # Crossing the camera's plane or behind it, it may land anywhere
    if np.any(w_clip <= 0.05) or not np.all(np.isfinite(w_clip)):
        return True, 0, 0, 0, 0

    x_ndc = scaled_x / w_clip
    y_ndc = scaled_y / w_clip

    if not np.all(np.isfinite(x_ndc)) or not np.all(np.isfinite(y_ndc)):
        return True, 0, 0, 0, 0

    px = (0.5 + 0.5 * x_ndc) * width
    py = (0.5 - 0.5 * y_ndc) * height

    min_px = int(np.floor(np.min(px))) - padding
    max_px = int(np.ceil(np.max(px))) + padding
    min_py = int(np.floor(np.min(py))) - padding
    max_py = int(np.ceil(np.max(py))) + padding
    return False, min_px, min_py, max_px, max_py
