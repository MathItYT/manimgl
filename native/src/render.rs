//! Native versions of two things the renderer works out for every frame, see
//! manimlib/renderer/renderer.py (Renderer.optimize_leaders_dag) and
//! manimlib/renderer/post_process.py (PostProcessor.get_scissor_rect).
//!
//! As everywhere in this crate, each gives exactly what the Python it stands in for gives:
//! the first is comparisons alone, the second the same float64 operations in the same order,
//! the projection being the chain of fused multiply-adds numpy's BLAS makes of it. Both are
//! held against their Python on import before being used.

use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyList;

/// The order Renderer.optimize_leaders_dag puts leaders in: an edge from i to each later j
/// above it, or level with it and overlapping it, then a topological sort which keeps to the
/// group it last drew from while it can and otherwise takes the lowest index ready.
///
/// `boxes` holds each leader's 2D box as (min x, min y, max x, max y), read only where
/// `has_box` says there is one; `groups` each leader's vfx group as a number, -1 for none.
#[pyfunction]
pub fn leaders_order(
    z: Vec<f64>,
    boxes: PyReadonlyArray2<f64>,
    has_box: Vec<bool>,
    groups: Vec<i64>,
) -> Option<Vec<usize>> {
    let n = z.len();
    let b = boxes.as_array();
    if has_box.len() != n || groups.len() != n || b.nrows() != n || b.ncols() != 4 {
        return None;
    }
    let boxes: Vec<[f64; 4]> = (0..n).map(|i| [b[[i, 0]], b[[i, 1]], b[[i, 2]], b[[i, 3]]]).collect();
    Some(order(&z, &boxes, &has_box, &groups))
}

/// np.minimum or np.maximum of two float64s, a NaN in either winning as it does there
fn pick(a: f64, b: f64, take_max: bool) -> f64 {
    if a.is_nan() {
        a
    } else if b.is_nan() {
        b
    } else if take_max {
        if b > a { b } else { a }
    } else if b < a {
        b
    } else {
        a
    }
}

/// leaders_order, from the bounding boxes of the members of each leader rather than from the
/// leaders' boxes, worked out as render_geometry.leader_bounds works them out: each
/// member's 2D box, taken relative to the camera's center and scale unless it is fixed in
/// the frame or there is no camera, gathered into its leader's, then widened by the leader's
/// `r_extra`. `owner` says which leader each member of `bbs` belongs to, those of a leader
/// coming together and in order.
#[pyfunction]
#[pyo3(signature = (z, bbs, fixed, owner, r_extra, camera, groups))]
pub fn leaders_order_from_bounds(
    z: Vec<f64>,
    bbs: &Bound<'_, PyList>,
    fixed: Vec<bool>,
    owner: Vec<usize>,
    r_extra: Vec<f64>,
    camera: Option<(f64, f64, f64)>,
    groups: Vec<i64>,
) -> Option<Vec<usize>> {
    let n = z.len();
    let m = bbs.len();
    if fixed.len() != m || owner.len() != m || r_extra.len() != n || groups.len() != n {
        return None;
    }
    let mut lo: Vec<Option<[f64; 2]>> = vec![None; n];
    let mut hi: Vec<[f64; 2]> = vec![[0.0; 2]; n];
    for (k, item) in bbs.iter().enumerate() {
        let bb: PyReadonlyArray2<f64> = item.extract().ok()?;
        let bb = bb.as_array();
        if bb.nrows() < 3 || bb.ncols() < 2 || owner[k] >= n {
            return None;
        }
        let mut mmin = [bb[[0, 0]], bb[[0, 1]]];
        let mut mmax = [bb[[2, 0]], bb[[2, 1]]];
        if let (Some((cx, cy, inv)), false) = (camera, fixed[k]) {
            mmin = [(mmin[0] - cx) * inv, (mmin[1] - cy) * inv];
            mmax = [(mmax[0] - cx) * inv, (mmax[1] - cy) * inv];
        }
        let i = owner[k];
        match lo[i] {
            None => {
                lo[i] = Some(mmin);
                hi[i] = mmax;
            }
            Some(l) => {
                lo[i] = Some([pick(l[0], mmin[0], false), pick(l[1], mmin[1], false)]);
                hi[i] = [pick(hi[i][0], mmax[0], true), pick(hi[i][1], mmax[1], true)];
            }
        }
    }
    let mut boxes = vec![[0.0; 4]; n];
    let mut has_box = vec![false; n];
    for i in 0..n {
        if let Some(l) = lo[i] {
            let r = r_extra[i];
            boxes[i] = [l[0] - r, l[1] - r, hi[i][0] + r, hi[i][1] + r];
            has_box[i] = true;
        }
    }
    Some(order(&z, &boxes, &has_box, &groups))
}

/// The edges and the sort of leaders_order
fn order(z: &[f64], b: &[[f64; 4]], has_box: &[bool], groups: &[i64]) -> Vec<usize> {
    let n = z.len();
    let mut in_degree = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let zi = z[i];
        for j in (i + 1)..n {
            let zj = z[j];
            let overlaps = has_box[i]
                && has_box[j]
                && !(b[i][2] < b[j][0]
                    || b[i][0] > b[j][2]
                    || b[i][3] < b[j][1]
                    || b[i][1] > b[j][3]);
            if zj > zi || (zj == zi && overlaps) {
                adj[i].push(j);
                in_degree[j] += 1;
            }
        }
    }
    let mut ready: Vec<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
    let mut ordered = Vec::with_capacity(n);
    let mut current: i64 = -1;
    while !ready.is_empty() {
        let mut pick: Option<usize> = None;
        if current != -1 {
            pick = ready.iter().position(|&idx| groups[idx] == current);
        }
        let pos = match pick {
            Some(pos) => pos,
            None => {
                let (pos, _) = ready.iter().enumerate().min_by_key(|&(_, &idx)| idx).unwrap();
                current = groups[ready[pos]];
                pos
            }
        };
        let idx = ready.remove(pos);
        ordered.push(idx);
        for &succ in &adj[idx] {
            in_degree[succ] -= 1;
            if in_degree[succ] == 0 {
                ready.push(succ);
            }
        }
    }
    ordered
}

/// numpy's min or max of float32 values, a NaN anywhere winning as it does there
fn reduce(values: impl Iterator<Item = f32>, take_max: bool) -> f32 {
    let mut out: Option<f32> = None;
    for v in values {
        out = Some(match out {
            None => v,
            Some(o) if o.is_nan() => o,
            Some(_) if v.is_nan() => v,
            Some(o) => {
                if take_max {
                    if v > o { v } else { o }
                } else if v < o {
                    v
                } else {
                    o
                }
            }
        });
    }
    out.unwrap_or(f32::NAN)
}

/// The pixel extent PostProcessor.get_scissor_rect works out for a set of float32 point
/// arrays, padding included and before clamping: (min x, min y, max x, max y). `full` comes
/// back true where it covers the whole screen instead, for points behind or crossing the
/// camera. `view` is None for a mobject fixed in the frame, whose z is divided by `kz`,
/// otherwise multiplied by it. None for anything not mirrored, which the caller then works
/// out itself.
#[pyfunction]
#[pyo3(signature = (arrays, view, kx, ky, kz, width, height, padding))]
#[allow(clippy::too_many_arguments)]
pub fn scissor_extent(
    arrays: &Bound<'_, PyList>,
    view: Option<PyReadonlyArray2<f64>>,
    kx: f64,
    ky: f64,
    kz: f64,
    width: f64,
    height: f64,
    padding: i64,
) -> Option<(bool, i64, i64, i64, i64)> {
    let mut held = Vec::with_capacity(arrays.len());
    for item in arrays.iter() {
        let a: PyReadonlyArray2<f32> = item.extract().ok()?;
        if a.shape()[1] != 3 {
            return None;
        }
        held.push(a);
    }
    let views: Vec<_> = held.iter().map(|a| a.as_array()).collect();
    if views.iter().all(|v| v.nrows() == 0) {
        return None;
    }
    let mut lo = [0f32; 3];
    let mut hi = [0f32; 3];
    for c in 0..3 {
        lo[c] = reduce(views.iter().flat_map(|v| v.column(c).into_iter().copied()), false);
        hi[c] = reduce(views.iter().flat_map(|v| v.column(c).into_iter().copied()), true);
    }
    let (lo, hi) = (lo.map(|v| v as f64), hi.map(|v| v as f64));
    let mut corners = Vec::with_capacity(8);
    for &x in &[lo[0], hi[0]] {
        for &y in &[lo[1], hi[1]] {
            for &zz in &[lo[2], hi[2]] {
                corners.push([x, y, zz]);
            }
        }
    }
    let m = match &view {
        Some(v) => {
            let m = v.as_array();
            if m.nrows() != 4 || m.ncols() != 4 {
                return None;
            }
            Some(m)
        }
        None => None,
    };

    let points = views
        .iter()
        .flat_map(|v| v.rows().into_iter().map(|r| [r[0] as f64, r[1] as f64, r[2] as f64]))
        .chain(corners);
    // Gathered first, since none of it counts unless every w is in front of the camera
    let mut projected: Vec<(f64, f64, f64)> = Vec::new();
    for p in points {
        let (sx, sy, sz) = match &m {
            None => (p[0] * kx, p[1] * ky, p[2] / kz),
            Some(m) => {
                // Entry j of the point's row of `p4 @ view.T`, p4 being the point with a 1
                // on the end
                let row = |j: usize| {
                    let mut c = p[0] * m[[j, 0]];
                    c = p[1].mul_add(m[[j, 1]], c);
                    c = p[2].mul_add(m[[j, 2]], c);
                    1.0f64.mul_add(m[[j, 3]], c)
                };
                (row(0) * kx, row(1) * ky, row(2) * kz)
            }
        };
        projected.push((sx, sy, 1.0 - sz));
    }
    if projected.iter().any(|&(_, _, w)| w <= 0.05 || !w.is_finite()) {
        return Some((true, 0, 0, 0, 0));
    }
    let ndc: Vec<(f64, f64)> = projected.iter().map(|&(sx, sy, w)| (sx / w, sy / w)).collect();
    if ndc.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Some((true, 0, 0, 0, 0));
    }
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y) in &ndc {
        let px = (0.5 + 0.5 * x) * width;
        let py = (0.5 - 0.5 * y) * height;
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
    }
    // Within where a float64 and an i64 agree on every integer, beyond which the caller
    // works it out with Python's unbounded ints
    let to_int = |v: f64| -> Option<i64> {
        if v.abs() < 9.0e15 { Some(v as i64) } else { None }
    };
    Some((
        false,
        to_int(min_x.floor())? - padding,
        to_int(min_y.floor())? - padding,
        to_int(max_x.ceil())? + padding,
        to_int(max_y.ceil())? + padding,
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(leaders_order, m)?)?;
    m.add_function(wrap_pyfunction!(leaders_order_from_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(scissor_extent, m)?)?;
    Ok(())
}
