//! Tracing an svg path into a VMobject's points, as VMobjectFromSVGPath.handle_commands does
//! through VMobject's start_new_path, add_line_to, add_quadratic_bezier_curve_to,
//! add_cubic_bezier_curve_to and close_path, see manimlib/mobject/types/vectorized_mobject.py
//! and get_quadratic_approximation_of_cubic in manimlib/utils/bezier.py.
//!
//! Points are kept as the mobject keeps them, in float32, and every value read back from them
//! is that float32 value. Where numpy works in float64 (a float32 point meeting a float64 one)
//! so does this, and where it works in float32 (two float32 points compared against a Python
//! float, which numpy takes as float32) so does this. Each expression is evaluated in the
//! order Python evaluates it; Rust neither fuses nor reorders floating point operations.

/// VMobject.tolerance_for_point_equality
const TOL: f64 = 1e-8;
/// The atol of get_subpath_end_indices_from_points, met by float32 values
const ATOL: f32 = 1e-4;

type P = [f64; 3];

pub struct Traced {
    pub points: Vec<[f32; 3]>,
    pub ranges: Vec<[f32; 2]>,
    pub n_set: u32,
    pub n_append: u32,
    pub trimmed: bool,
}

/// Why tracing stopped short: something the Python code would do differently, or fail at
pub struct Unsupported;

struct Tracer {
    pts: Vec<[f32; 3]>,
    n_set: u32,
    n_append: u32,
}

fn up(p: [f32; 3]) -> P {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

/// consider_points_equal with at least one float64 point
fn eq64(p0: P, p1: P) -> bool {
    (p1[0] - p0[0]).abs() < TOL && (p1[1] - p0[1]).abs() < TOL && (p1[2] - p0[2]).abs() < TOL
}

/// consider_points_equal between two float32 points
fn eq32(p0: [f32; 3], p1: [f32; 3]) -> bool {
    let tol = TOL as f32;
    (p1[0] - p0[0]).abs() < tol && (p1[1] - p0[1]).abs() < tol && (p1[2] - p0[2]).abs() < tol
}

/// midpoint, which is center_of_mass: np.array([p, q]).sum(0) / 2, the sum starting from zero
fn midpoint(p: P, q: P) -> P {
    [0, 1, 2].map(|i| ((0.0 + p[i]) + q[i]) / 2.0)
}

fn cross2d(a: P, b: P) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn f32s(p: P) -> [f32; 3] {
    [p[0] as f32, p[1] as f32, p[2] as f32]
}

/// find_intersection for points with no z, as all of a traced svg's are
fn find_intersection(p0: P, v0: P, p1: P, v1: P) -> P {
    let numer = cross2d(v1, sub(p1, p0));
    let mut denom = cross2d(v1, v0);
    if denom.abs() < 1e-5 {
        denom = f64::INFINITY;
    }
    let ratio = numer / denom;
    [0, 1, 2].map(|i| p0[i] + ratio * v0[i])
}

/// get_quadratic_approximation_of_cubic for one curve
fn quadratic_approximation(a0: P, h0: P, h1: P, a1: P) -> Result<[P; 5], Unsupported> {
    let t0 = sub(h0, a0);
    let t1 = sub(a1, h1);

    let p = sub(h0, a0);
    // h1 - 2 * h0 + a0
    let q = [0, 1, 2].map(|i| (h1[i] - 2.0 * h0[i]) + a0[i]);
    // a1 - 3 * h1 + 3 * h0 - a0
    let r = [0, 1, 2].map(|i| ((a1[i] - 3.0 * h1[i]) + 3.0 * h0[i]) - a0[i]);

    let a = cross2d(q, r);
    let b = cross2d(p, r);
    let c = cross2d(p, q);

    let disc = b * b - 4.0 * a * c;
    let has_infl = disc > 0.0;
    let sqrt_disc = disc.abs().sqrt();
    let mut bounds = [0.0f64; 2];
    for (k, sgn) in [-1.0f64, 1.0].into_iter().enumerate() {
        let mut ti = (-b + sgn * sqrt_disc) / (2.0 * a);
        if a == 0.0 {
            ti = -c / b;
        }
        if a == 0.0 && b == 0.0 {
            ti = 0.0;
        }
        bounds[k] = ti;
    }
    let [ti_min, ti_max] = bounds;
    let mut t = 0.5f64;
    if has_infl && 0.0 < ti_min && ti_min < 1.0 {
        t = ti_min;
    }
    if has_infl && 0.0 < ti_max && ti_max < 1.0 {
        t = ti_max;
    }

    // bezier([a0, h0, h1, a1])(t)
    let omt = 1.0 - t;
    let omt2 = omt * omt;
    let t2 = t * t;
    let (w0, w1, w2, w3) = (omt2 * omt, 3.0 * omt2 * t, 3.0 * omt * t2, t2 * t);
    let mid = [0, 1, 2].map(|i| w0 * a0[i] + w1 * h0[i] + w2 * h1[i] + w3 * a1[i]);
    // bezier([h0 - a0, h1 - h0, a1 - h1])(t)
    let (d0, d1, d2) = (sub(h0, a0), sub(h1, h0), sub(a1, h1));
    let (u0, u1, u2) = (omt * omt, 2.0 * omt * t, t * t);
    let tm = [0, 1, 2].map(|i| u0 * d0[i] + u1 * d1[i] + u2 * d2[i]);

    // find_intersection goes 3d if any z is not zero, which tracing an svg never gives it
    if [a0, t0, mid, tm, a1, t1].iter().any(|v| v[2] != 0.0 || v[2].is_nan()) {
        return Err(Unsupported);
    }
    let i0 = find_intersection(a0, t0, mid, tm);
    let i1 = find_intersection(a1, t1, mid, tm);
    Ok([a0, i0, mid, i1, a1])
}

impl Tracer {
    fn last(&self) -> Result<[f32; 3], Unsupported> {
        // throw_error_if_no_points
        self.pts.last().copied().ok_or(Unsupported)
    }

    fn append(&mut self, new: &[P]) {
        for p in new {
            self.pts.push(f32s(*p));
        }
        self.n_append += 1;
    }

    fn start_new_path(&mut self, point: P) {
        if let Some(last) = self.pts.last().copied() {
            self.append(&[up(last), point]);
        } else {
            self.pts.push(f32s(point));
            self.n_set += 1;
        }
    }

    fn add_line_to(&mut self, point: P, allow_null_line: bool) -> Result<(), Unsupported> {
        let last = up(self.last()?);
        if !allow_null_line && eq64(last, point) {
            return Ok(());
        }
        // outer_interpolate(last, point, [0.5, 1.0]): (1 - alpha) * last + alpha * point
        let rows: Vec<P> = [0.5f64, 1.0]
            .iter()
            .map(|&alpha| {
                let beta = 1.0 - alpha;
                [0, 1, 2].map(|i| beta * last[i] + alpha * point[i])
            })
            .collect();
        self.append(&rows);
        Ok(())
    }

    fn add_quadratic_bezier_curve_to(&mut self, handle: P, anchor: P) -> Result<(), Unsupported> {
        let last = up(self.last()?);
        // allow_null_curve=False
        if eq64(last, anchor) {
            return Ok(());
        }
        let handle = if eq64(handle, last) { midpoint(handle, anchor) } else { handle };
        self.append(&[handle, anchor]);
        Ok(())
    }

    fn add_cubic_bezier_curve_to(&mut self, h1: P, h2: P, anchor: P) -> Result<(), Unsupported> {
        let last = up(self.last()?);
        let mut q = quadratic_approximation(last, h1, h2, anchor)?;
        if eq64(q[3], q[4]) {
            q[3] = midpoint(q[2], q[3]);
        }
        if eq64(q[1], last) {
            q[1] = midpoint(q[1], q[2]);
        }
        self.append(&q[1..]);
        Ok(())
    }

    fn close_path(&mut self) -> Result<(), Unsupported> {
        let n = self.pts.len();
        if n == 0 {
            return Err(Unsupported);
        }
        // The subpath holding the last point, as get_subpath_range reads it
        let start = ends_of(&self.pts).iter().rev().nth(1).map(|e| e + 2).unwrap_or(0);
        let (first, last) = (self.pts[start], self.pts[n - 1]);
        if eq32(first, last) {
            return Ok(());
        }
        self.add_line_to(up(first), true)
    }
}

/// get_subpath_end_indices_from_points
pub fn ends_of(p: &[[f32; 3]]) -> Vec<usize> {
    let n = p.len();
    if n < 3 {
        return vec![n.wrapping_sub(1)];
    }
    let mut ends = Vec::new();
    for k in 0..(n - 1) / 2 {
        let (a0, h, a1) = (p[2 * k], p[2 * k + 1], p[2 * k + 2]);
        let same = (0..3).all(|c| a0[c] == h[c]);
        if same && (0..3).any(|c| (h[c] - a1[c]).abs() > ATOL) {
            ends.push(2 * k);
        }
    }
    ends.push(n - 1);
    ends
}

/// set_subpath_range's ranges for these points
fn ranges_of(p: &[[f32; 3]]) -> Vec<[f32; 2]> {
    let n = p.len();
    let mut r = vec![[0.0f32; 2]; n];
    let mut start = 0usize;
    for end in ends_of(p) {
        for i in start..(end + 2).min(n) {
            r[i] = [(i as i64 - start as i64) as f32, (end as i64 - i as i64) as f32];
        }
        start = end + 2;
    }
    r
}

/// Segment codes, as handed over from Python
pub const MOVE: u8 = 0;
pub const CLOSE: u8 = 1;
pub const LINE: u8 = 2;
pub const QUAD: u8 = 3;
pub const CUBIC: u8 = 4;

/// handle_commands over the segments, each a code followed, in coords, by its points' x and y
pub fn trace(codes: &[u8], coords: &[f64]) -> Result<Traced, Unsupported> {
    let mut tr = Tracer { pts: Vec::new(), n_set: 0, n_append: 0 };
    let mut at = 0usize;
    let mut take = |k: usize| -> Result<Vec<P>, Unsupported> {
        if at + 2 * k > coords.len() {
            return Err(Unsupported);
        }
        let out = (0..k).map(|j| [coords[at + 2 * j], coords[at + 2 * j + 1], 0.0]).collect();
        at += 2 * k;
        Ok(out)
    };
    for &code in codes {
        match code {
            MOVE => {
                let p = take(1)?;
                tr.start_new_path(p[0]);
            }
            CLOSE => tr.close_path()?,
            LINE => {
                let p = take(1)?;
                tr.add_line_to(p[0], false)?;
            }
            QUAD => {
                let p = take(2)?;
                tr.add_quadratic_bezier_curve_to(p[0], p[1])?;
            }
            CUBIC => {
                let p = take(3)?;
                tr.add_cubic_bezier_curve_to(p[0], p[1], p[2])?;
            }
            _ => return Err(Unsupported),
        }
    }
    // The ranges as last refreshed, before trailing "Z M" is trimmed off without refreshing
    let mut ranges = if tr.pts.is_empty() { Vec::new() } else { ranges_of(&tr.pts) };
    let n = tr.pts.len();
    // has_new_path_started
    let started = match n {
        0 => false,
        1 => return Err(Unsupported),
        _ => eq32(tr.pts[n - 3], tr.pts[n - 2]),
    };
    if started {
        tr.pts.truncate(n - 2);
        ranges.truncate(n - 2);
    }
    Ok(Traced { points: tr.pts, ranges, n_set: tr.n_set, n_append: tr.n_append, trimmed: started })
}
