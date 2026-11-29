//! Native versions of the per-mobject geometry manimlib works out on every frame of an
//! animation, for VMobjects, see manimlib/mobject/types/vectorized_mobject.py.
//!
//! Each function here computes exactly what the numpy code it stands in for computes, to the
//! last bit: the same float32 operations on the same values in the same order, and sums
//! carried out the way numpy carries out `ndarray.sum` (its pairwise summation). None of it
//! is faster arithmetic; what it saves is the Python and numpy overhead of a few dozen small
//! calls per mobject. Where an input falls outside what is mirrored here, a function returns
//! None and the caller does what it did before.

use numpy::ndarray::{Array2, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;

mod render;
mod svg;
mod svg_py;
mod trace;

/// What `abs(h - a1) > atol` compares against in VMobject.get_subpath_end_indices_from_points:
/// a ten thousandth of how far the points spread, for anything smaller than a unit, so that a
/// shape scaled down keeps the subpaths it had. Worked out as there, the spread in float32
/// (numpy's max and min of the points, then their difference), the rest as Python floats, and
/// the comparison in float32, which is what numpy makes of a Python float meeting a float32 array.
fn atol(p: &ArrayView2<f32>) -> f32 {
    let mut span = f32::NEG_INFINITY;
    for c in 0..3 {
        let column = p.column(c);
        let hi = column.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lo = column.iter().copied().fold(f32::INFINITY, f32::min);
        span = span.max(hi - lo);
    }
    (1e-4 * (span as f64).min(1.0)).max(1e-12) as f32
}

/// numpy's `pairwise_sum` for float32, see numpy/_core/src/umath/loops_utils.h.src, over
/// `n` values read through `get`.
fn pairwise_sum(get: &dyn Fn(usize) -> f32, start: usize, n: usize) -> f32 {
    if n < 8 {
        let mut res = -0.0f32;
        for i in 0..n {
            res += get(start + i);
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f32; 8];
        for j in 0..8 {
            r[j] = get(start + j);
        }
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += get(start + i + j);
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += get(start + i);
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(get, start, n2) + pairwise_sum(get, start + n2, n - n2)
    }
}

/// What `values.sum()` gives for a contiguous float32 array: the pairwise sum of all of them
/// added to add's identity, zero
fn numpy_sum(values: &[f32]) -> f32 {
    let get = |i: usize| values[i];
    0.0f32 + pairwise_sum(&get, 0, values.len())
}

/// VMobject.get_subpath_end_indices_from_points, for an odd number of at least three points
fn subpath_ends(p: &ArrayView2<f32>) -> Vec<usize> {
    let n = p.nrows();
    let tolerance = atol(p);
    let mut ends = Vec::new();
    for k in 0..(n - 1) / 2 {
        let (a0, h, a1) = (2 * k, 2 * k + 1, 2 * k + 2);
        let same = (0..3).all(|c| p[[a0, c]] == p[[h, c]]);
        if same && (0..3).any(|c| (p[[h, c]] - p[[a1, c]]).abs() > tolerance) {
            ends.push(a0);
        }
    }
    ends.push(n - 1);
    ends
}

fn usable(p: &ArrayView2<f32>) -> bool {
    p.ncols() == 3 && p.nrows() >= 3 && p.nrows() % 2 == 1
}

/// VMobject.get_area_vector from its points, or None where they are not what is mirrored here
#[pyfunction]
fn area_vector(points: PyReadonlyArray2<f32>) -> Option<(f64, f64, f64)> {
    let p = points.as_array();
    if !usable(&p) {
        return None;
    }
    let a = area_of(&p);
    Some((a[0], a[1], a[2]))
}

/// What VMobject.get_unit_normal works out from its points where the area they bound is not
/// zero: the normal itself, and the rounded one it keeps in its uniforms. None otherwise,
/// and where the points are not what is mirrored here.
#[pyfunction]
fn unit_normal(points: PyReadonlyArray2<f32>) -> Option<((f64, f64, f64), (f64, f64, f64))> {
    let p = points.as_array();
    if !usable(&p) {
        return None;
    }
    let a = area_of(&p);
    // get_norm, one multiplication and addition at a time, left to right
    let norm = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if !(norm > 0.0) {
        return None;
    }
    let n = [a[0] / norm, a[1] / norm, a[2] / norm];
    // np.round(normal, 6) + 0.0: scaled, rounded half to even, scaled back, and -0 made 0
    let r = n.map(|x| (x * 1e6).round_ties_even() / 1e6 + 0.0);
    Some(((n[0], n[1], n[2]), (r[0], r[1], r[2])))
}

/// `factor * (points - about) + about`, back in float32, as Mobject.scale moves a mobject's
/// points: float32 points meeting a float64 point, so all in float64 until stored
#[pyfunction]
fn scale_points<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f32>,
    factor: f64,
    about: (f64, f64, f64),
) -> Option<Bound<'py, PyArray2<f32>>> {
    let p = points.as_array();
    if p.ncols() != 3 {
        return None;
    }
    let c = [about.0, about.1, about.2];
    let mut out = Array2::<f32>::zeros((p.nrows(), 3));
    for i in 0..p.nrows() {
        for j in 0..3 {
            out[[i, j]] = (factor * (p[[i, j]] as f64 - c[j]) + c[j]) as f32;
        }
    }
    Some(out.into_pyarray(py))
}

/// `np.dot(points - about, matrix) + about`, back in float32, as VMobject.rotate moves a
/// mobject's points. Each entry of the product is what OpenBLAS's gemm gives for an inner
/// dimension of three, a chain of fused multiply-adds; manimlib.utils.native holds this
/// against np.dot before ever using it, since which kernel numpy's BLAS runs depends on
/// the machine.
#[pyfunction]
fn rotate_points<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f32>,
    matrix: PyReadonlyArray2<'py, f64>,
    about: (f64, f64, f64),
) -> Option<Bound<'py, PyArray2<f32>>> {
    let p = points.as_array();
    let m = matrix.as_array();
    if p.ncols() != 3 || p.nrows() < 2 || m.nrows() != 3 || m.ncols() != 3 {
        return None;
    }
    let c = [about.0, about.1, about.2];
    let mut out = Array2::<f32>::zeros((p.nrows(), 3));
    for i in 0..p.nrows() {
        let q = [p[[i, 0]] as f64 - c[0], p[[i, 1]] as f64 - c[1], p[[i, 2]] as f64 - c[2]];
        for j in 0..3 {
            let d = q[2].mul_add(m[[2, j]], q[1].mul_add(m[[1, j]], q[0] * m[[0, j]]));
            out[[i, j]] = (d + c[j]) as f32;
        }
    }
    Some(out.into_pyarray(py))
}

/// The area vector of a usable set of points, see area_vector
fn area_of(p: &ArrayView2<f32>) -> [f64; 3] {
    let ends = subpath_ends(&p);
    let mut area = [0.0f64; 3];
    let mut start = 0usize;
    let mut terms: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for &end in &ends {
        // This subpath's anchors, the even points from its start to its end
        let first = start / 2;
        let count = end / 2 - first + 1;
        for t in terms.iter_mut() {
            t.clear();
        }
        for i in 0..count {
            let a = 2 * (first + i);
            let b = 2 * (first + (i + 1) % count);
            let (x0, y0, z0) = (p[[a, 0]], p[[a, 1]], p[[a, 2]]);
            let (x1, y1, z1) = (p[[b, 0]], p[[b, 1]], p[[b, 2]]);
            // sums = p0 + p1, diffs = p1 - p0, then the three products
            terms[0].push((y0 + y1) * (z1 - z0));
            terms[1].push((z0 + z1) * (x1 - x0));
            terms[2].push((x0 + x1) * (y1 - y0));
        }
        for c in 0..3 {
            // 0.5 * float32 array stays float32, then added into the float64 total
            area[c] += (0.5f32 * numpy_sum(&terms[c])) as f64;
        }
        start = end + 2;
    }
    area
}

/// What VMobject.set_subpath_range writes, as a new (n, 2) array, or None where the points
/// are not what is mirrored here. Handed back rather than written in place since the ranges
/// and the points are fields of the same records, which cannot be borrowed both ways at once.
#[pyfunction]
fn subpath_ranges<'py>(py: Python<'py>, points: PyReadonlyArray2<'py, f32>) -> Option<Bound<'py, PyArray2<f32>>> {
    let p = points.as_array();
    let n = p.nrows();
    if !usable(&p) {
        return None;
    }
    let mut r = Array2::<f32>::zeros((n, 2));
    let mut start = 0usize;
    for end in subpath_ends(&p) {
        // Reaching one past the end takes in the null curve's handle sitting there
        for i in start..(end + 2).min(n) {
            // The handle past the end lies beyond it, at -1
            r[[i, 0]] = (i as i64 - start as i64) as f32;
            r[[i, 1]] = (end as i64 - i as i64) as f32;
        }
        start = end + 2;
    }
    Some(r.into_pyarray(py))
}

/// `values.sum()` for a float32 array, exposed so tests can hold numpy_sum against numpy
#[pyfunction]
fn sum_f32(values: PyReadonlyArray1<f32>) -> f32 {
    let v: ArrayView1<f32> = values.as_array();
    let owned: Vec<f32> = v.iter().copied().collect();
    numpy_sum(&owned)
}

/// VMobjectFromSVGPath.handle_commands for a path given as segment codes (see trace.rs) and
/// the x and y of their points, into a mobject with no points yet: the points it leaves, the
/// subpath ranges, how many times it set and appended points (each a fixed number of writes
/// to the data), and whether it trimmed off a trailing "Z M". None for anything it does not
/// mirror, which the caller then traces itself.
#[pyfunction]
fn trace_path<'py>(
    py: Python<'py>,
    codes: Vec<u8>,
    coords: Vec<f64>,
) -> Option<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>, u32, u32, bool)> {
    let t = trace::trace(&codes, &coords).ok()?;
    let n = t.points.len();
    let points = Array2::from_shape_fn((n, 3), |(i, j)| t.points[i][j]);
    let ranges = Array2::from_shape_fn((n, 2), |(i, j)| t.ranges[i][j]);
    Some((points.into_pyarray(py), ranges.into_pyarray(py), t.n_set, t.n_append, t.trimmed))
}

/// `points += vector` in place, as Mobject.shift moves a mobject's points: float32 points
/// meeting a float64 vector, so the sum in float64 and stored back as float32
#[pyfunction]
fn shift_points(mut points: PyReadwriteArray2<f32>, vector: (f64, f64, f64)) -> bool {
    let mut p = points.as_array_mut();
    if p.ncols() != 3 {
        return false;
    }
    let v = [vector.0, vector.1, vector.2];
    for mut row in p.rows_mut() {
        for j in 0..3 {
            row[j] = (row[j] as f64 + v[j]) as f32;
        }
    }
    true
}

/// `box += vector` in place for a float64 bounding box, as Mobject.shift moves one still
/// up to date
#[pyfunction]
fn shift_box(mut bbox: PyReadwriteArray2<f64>, vector: (f64, f64, f64)) -> bool {
    let mut b = bbox.as_array_mut();
    if b.ncols() != 3 {
        return false;
    }
    let v = [vector.0, vector.1, vector.2];
    for mut row in b.rows_mut() {
        for j in 0..3 {
            row[j] += v[j];
        }
    }
    true
}

/// The attributes of `attrs` (a mobject's `__dict__`) holding a member of `family2`, each
/// paired with the member of `family1` at the same place, in the order the dict holds
/// them, as Mobject.become carries named family members over. Members are told apart by
/// identity, and should one appear twice in `family2` the later place wins, as it does in
/// the dict become builds of them.
#[pyfunction]
fn family_refs<'py>(
    attrs: &Bound<'py, PyDict>,
    family1: &Bound<'py, PyList>,
    family2: &Bound<'py, PyList>,
) -> Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let n = family1.len().min(family2.len());
    let mut place: HashMap<usize, usize> = HashMap::with_capacity(n);
    for i in 0..n {
        if let Ok(member) = family2.get_item(i) {
            place.insert(member.as_ptr() as usize, i);
        }
    }
    let mut found = Vec::new();
    for (key, value) in attrs.iter() {
        if let Some(&i) = place.get(&(value.as_ptr() as usize)) {
            if let Ok(target) = family1.get_item(i) {
                found.push((key, target));
            }
        }
    }
    found
}

#[pymodule]
fn manimlib_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(area_vector, m)?)?;
    m.add_function(wrap_pyfunction!(subpath_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(sum_f32, m)?)?;
    m.add_function(wrap_pyfunction!(unit_normal, m)?)?;
    m.add_function(wrap_pyfunction!(scale_points, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_points, m)?)?;
    m.add_function(wrap_pyfunction!(trace_path, m)?)?;
    m.add_function(wrap_pyfunction!(shift_points, m)?)?;
    m.add_function(wrap_pyfunction!(shift_box, m)?)?;
    m.add_function(wrap_pyfunction!(family_refs, m)?)?;
    render::register(m)?;
    svg_py::register(m)?;
    Ok(())
}
