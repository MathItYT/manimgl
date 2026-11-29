//! SVG.bbox(): the union of the bounding boxes of what the document draws, as svgelements
//! works each out from its segments. Arcs, circles, ellipses, rounded rectangles, text and
//! images are left out of what is mirrored, svgelements evaluating those through numpy's
//! vectorized trigonometry or font metrics; a document holding one is refused rather than
//! measured differently.

use super::length::Q;
use super::matrix::Matrix;
use super::parse::{Doc, Obj};
use super::path::{Kind, Seg, P};

/// Python's min() and max() over a list: the first, replaced by anything strictly beyond it
fn pmin(v: &[f64]) -> Result<f64, String> {
    let mut it = v.iter();
    let mut m = *it.next().ok_or("ValueError: min() arg is an empty sequence")?;
    for &x in it {
        if x < m {
            m = x;
        }
    }
    Ok(m)
}

fn pmax(v: &[f64]) -> Result<f64, String> {
    let mut it = v.iter();
    let mut m = *it.next().ok_or("ValueError: max() arg is an empty sequence")?;
    for &x in it {
        if x > m {
            m = x;
        }
    }
    Ok(m)
}

/// The points a segment iterates over, its first None skipped as svgelements' __next__ does
fn iter_points(points: &[Option<P>]) -> Vec<Option<P>> {
    let mut out = Vec::new();
    let mut n = 0;
    while n < points.len() {
        let mut v = points[n];
        if v.is_none() {
            n += 1;
            if n >= points.len() {
                break;
            }
            v = points[n];
        }
        out.push(v);
        n += 1;
    }
    out
}

fn quad_point(s: &P, c: &P, e: &P, t: f64) -> P {
    let n_pos = 1.0 - t;
    let pos_2 = t * t;
    let n_pos_2 = n_pos * n_pos;
    let n_pos_pos = n_pos * t;
    P::new(
        n_pos_2 * s.x + 2.0 * n_pos_pos * c.x + pos_2 * e.x,
        n_pos_2 * s.y + 2.0 * n_pos_pos * c.y + pos_2 * e.y,
    )
}

fn cubic_point(p: &[P; 4], t: f64) -> P {
    let pos_3 = t * t * t;
    let n_pos = 1.0 - t;
    let n_pos_3 = n_pos * n_pos * n_pos;
    let pos_2_n_pos = t * t * n_pos;
    let n_pos_2_pos = n_pos * n_pos * t;
    P::new(
        n_pos_3 * p[0].x + 3.0 * (n_pos_2_pos * p[1].x + pos_2_n_pos * p[2].x) + pos_3 * p[3].x,
        n_pos_3 * p[0].y + 3.0 * (n_pos_2_pos * p[1].y + pos_2_n_pos * p[2].y) + pos_3 * p[3].y,
    )
}

fn div(a: f64, b: f64) -> Result<f64, String> {
    if b == 0.0 {
        return Err("ZeroDivisionError: float division by zero".into());
    }
    Ok(a / b)
}

fn cubic_minmax(p: &[P; 4], v: usize) -> Result<(f64, f64), String> {
    let c = |q: &P| if v == 0 { q.x } else { q.y };
    let a = [c(&p[0]), c(&p[1]), c(&p[2]), c(&p[3])];
    let mut ts = vec![0.0f64, 1.0];
    let denom = a[0] - 3.0 * a[1] + 3.0 * a[2] - a[3];
    if denom.abs() >= 1e-8 {
        let delta = a[1] * a[1] - (a[0] + a[1]) * a[2] + a[2] * a[2] + (a[0] - a[1]) * a[3];
        if delta >= 0.0 {
            let sqdelta = delta.sqrt();
            let tau = a[0] - 2.0 * a[1] + a[2];
            let r1 = div(tau + sqdelta, denom)?;
            let r2 = div(tau - sqdelta, denom)?;
            if 0.0 < r1 && r1 < 1.0 {
                ts.push(r1);
            }
            if 0.0 < r2 && r2 < 1.0 {
                ts.push(r2);
            }
        }
    } else {
        let cc = a[1] - a[0];
        let b = 2.0 * (a[0] - 2.0 * a[1] + a[2]);
        if b != 0.0 {
            let r0 = -cc / b;
            if 0.0 < r0 && r0 < 1.0 {
                ts.push(r0);
            }
        }
    }
    let ext: Vec<f64> = ts.iter().map(|&t| c(&cubic_point(p, t))).collect();
    Ok((pmin(&ext)?, pmax(&ext)?))
}

fn seg_bbox(s: &Seg) -> Result<[f64; 4], String> {
    let need = |p: Option<P>| p.ok_or_else(|| "TypeError: point of None".to_string());
    match s.kind {
        Kind::Move => {
            let e = need(s.end)?;
            Ok([e.x, e.y, e.x, e.y])
        }
        Kind::Line | Kind::Close => {
            let pts: Vec<P> = iter_points(&[s.start, s.end]).into_iter().flatten().collect();
            let xs: Vec<f64> = pts.iter().map(|p| p.x).collect();
            let ys: Vec<f64> = pts.iter().map(|p| p.y).collect();
            Ok([pmin(&xs)?, pmin(&ys)?, pmax(&xs)?, pmax(&ys)?])
        }
        Kind::Quad => {
            let (st, c, e) = (need(s.start)?, need(s.c1)?, need(s.end)?);
            let extreme = |a0: f64, a1: f64, a2: f64, x: bool| -> Result<Vec<f64>, String> {
                let n = a0 - a1;
                let d = a0 - 2.0 * a1 + a2;
                let t = if d != 0.0 { n / d } else { 0.5 };
                let mut v = vec![a0, a2];
                if 0.0 < t && t < 1.0 {
                    let p = quad_point(&st, &c, &e, t);
                    v.push(if x { p.x } else { p.y });
                }
                Ok(v)
            };
            let xs = extreme(st.x, c.x, e.x, true)?;
            let ys = extreme(st.y, c.y, e.y, false)?;
            Ok([pmin(&xs)?, pmin(&ys)?, pmax(&xs)?, pmax(&ys)?])
        }
        Kind::Cubic => {
            let p = [need(s.start)?, need(s.c1)?, need(s.c2)?, need(s.end)?];
            let (xmin, xmax) = cubic_minmax(&p, 0)?;
            let (ymin, ymax) = cubic_minmax(&p, 1)?;
            Ok([xmin, ymin, xmax, ymax])
        }
        Kind::Arc => Err("unsupported: bounding box of an arc".into()),
    }
}

fn shape_bbox(segs: &[Seg]) -> Result<Option<[f64; 4]>, String> {
    if segs.is_empty() {
        return Ok(None);
    }
    let bbs: Vec<[f64; 4]> = segs.iter().map(seg_bbox).collect::<Result<_, _>>()?;
    let col = |i: usize| bbs.iter().map(|b| b[i]).collect::<Vec<f64>>();
    Ok(Some([pmin(&col(0))?, pmin(&col(1))?, pmax(&col(2))?, pmax(&col(3))?]))
}

fn seg(kind: Kind, start: Option<P>, end: P) -> Seg {
    Seg { kind, start, end: Some(end), c1: None, c2: None, relative: false, smooth: true, arc: None }
}

fn transformed(segs: Vec<Seg>, m: &Matrix) -> Vec<Seg> {
    if m.is_identity() {
        return segs;
    }
    segs.into_iter()
        .map(|mut s| {
            s.transform(m);
            s
        })
        .collect()
}

fn f(q: &Option<Q>) -> Result<f64, String> {
    match q {
        Some(Q::F(v)) => Ok(*v),
        Some(Q::I(v)) => Ok(*v as f64),
        _ => Err("unsupported: unresolved length".into()),
    }
}

fn obj_bbox(o: &Obj) -> Result<Option<[f64; 4]>, String> {
    match o {
        Obj::Path(_, segs, _) => shape_bbox(segs),
        Obj::Rect(st, fields) => {
            let [x, y, w, h, rx, ry] = [f(&fields[0])?, f(&fields[1])?, f(&fields[2])?, f(&fields[3])?, f(&fields[4])?, f(&fields[5])?];
            let (mut rx, mut ry) = (rx, ry);
            if (rx < 0.0 && 0.0 < w) || (ry < 0.0 && 0.0 < h) {
                rx = 0.0;
                ry = 0.0;
            }
            if !(rx == ry && ry == 0.0) {
                return Err("unsupported: bounding box of a rounded rectangle".into());
            }
            let segs = vec![
                Seg { kind: Kind::Move, start: None, end: Some(P::new(x, y)), c1: None, c2: None, relative: false, smooth: true, arc: None },
                seg(Kind::Line, Some(P::new(x, y)), P::new(x + w, y)),
                seg(Kind::Line, Some(P::new(x + w, y)), P::new(x + w, y + h)),
                seg(Kind::Line, Some(P::new(x + w, y + h)), P::new(x, y + h)),
                seg(Kind::Close, Some(P::new(x, y + h)), P::new(x, y)),
            ];
            shape_bbox(&transformed(segs, &st.transform))
        }
        Obj::Line(st, fields) => {
            let s = P::new(f(&fields[0])?, f(&fields[1])?).mul(&st.transform);
            let e = P::new(f(&fields[2])?, f(&fields[3])?).mul(&st.transform);
            shape_bbox(&[seg(Kind::Move, None, s), seg(Kind::Line, Some(s), e)])
        }
        Obj::Polyline(st, pts) | Obj::Polygon(st, pts) => {
            let pts: Vec<P> = if st.transform.is_identity() { pts.clone() } else { pts.iter().map(|p| p.mul(&st.transform)).collect() };
            if pts.is_empty() {
                return Ok(None);
            }
            let mut segs = vec![seg(Kind::Move, None, pts[0])];
            for w in pts.windows(2) {
                segs.push(seg(Kind::Line, Some(w[0]), w[1]));
            }
            if matches!(o, Obj::Polygon(..)) {
                segs.push(seg(Kind::Close, Some(*pts.last().unwrap()), pts[0]));
            }
            shape_bbox(&segs)
        }
        Obj::Circle(..) | Obj::Ellipse(..) => Err("unsupported: bounding box of a circle or ellipse".into()),
        Obj::Text => Err("unsupported: bounding box of text".into()),
        Obj::Image => Err("unsupported: bounding box of an image".into()),
        _ => Ok(None),
    }
}

/// SVG.bbox() of a parsed document: None where nothing in it has a box
pub fn bbox(doc: &Doc) -> Result<Option<[f64; 4]>, String> {
    let order = doc.elements();
    let mut boxes = Vec::new();
    for &i in order.iter().skip(1) {
        if matches!(doc.objs[i], Obj::Svg(_) | Obj::Group(_) | Obj::Use(_)) {
            continue;
        }
        if let Some(b) = obj_bbox(&doc.objs[i])? {
            boxes.push(b);
        }
    }
    if boxes.is_empty() {
        return Ok(None);
    }
    let col = |i: usize| boxes.iter().map(|b| b[i]).collect::<Vec<f64>>();
    Ok(Some([pmin(&col(0))?, pmin(&col(1))?, pmax(&col(2))?, pmax(&col(3))?]))
}
