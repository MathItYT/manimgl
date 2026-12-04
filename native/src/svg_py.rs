//! The SVG parser's face to Python, see svg/ and manimlib/mobject/svg/svg_parse.py.

use crate::svg;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use svg::length::Q;
use svg::parse::{Obj, Style};
use svg::path::{Kind, Seg, P};

fn none(py: Python<'_>) -> Bound<'_, PyAny> {
    py.None().into_bound(py)
}

fn pt(py: Python<'_>, p: Option<P>) -> PyResult<Bound<'_, PyAny>> {
    Ok(match p {
        Some(p) => (p.x, p.y).into_pyobject(py)?.into_any(),
        None => none(py),
    })
}

fn qf<'py>(py: Python<'py>, q: &Option<Q>) -> PyResult<Bound<'py, PyAny>> {
    match q {
        Some(Q::F(v)) => Ok(v.into_pyobject(py)?.into_any()),
        Some(Q::I(v)) => Ok(v.into_pyobject(py)?.into_any()),
        None => Ok(none(py)),
        Some(Q::L(l)) => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unsupported svg: unresolved length {}",
            l.to_str()
        ))),
    }
}

fn color_tuple<'py>(py: Python<'py>, c: &Option<svg::color::Color>) -> PyResult<Bound<'py, PyAny>> {
    Ok(match c {
        None => none(py),
        Some(c) => (c.hexrgb(), c.opacity()).into_pyobject(py)?.into_any(),
    })
}

fn style_tuple<'py>(py: Python<'py>, st: &Style) -> PyResult<Bound<'py, PyAny>> {
    let t = st.transform;
    let sw = match &st.stroke_width {
        Some(Q::F(v)) => Some(*v),
        Some(Q::I(v)) => Some(*v as f64),
        Some(Q::L(_)) => Some(f64::NAN),
        None => None,
    };
    let items: Vec<Bound<'py, PyAny>> = vec![
        st.id.clone().into_pyobject(py)?.into_any(),
        (t.a, t.b, t.c, t.d, t.e, t.f).into_pyobject(py)?.into_any(),
        st.apply.into_pyobject(py)?.to_owned().into_any(),
        color_tuple(py, &st.fill)?,
        color_tuple(py, &st.stroke)?,
        sw.into_pyobject(py)?.into_any(),
        st.values_transform.clone().into_pyobject(py)?.into_any(),
        st.fill_url.clone().into_pyobject(py)?.into_any(),
    ];
    Ok(PyTuple::new(py, items)?.into_any())
}

fn seg_tuple<'py>(py: Python<'py>, s: &Seg) -> PyResult<Bound<'py, PyAny>> {
    let code: i64 = match s.kind {
        Kind::Move => 0,
        Kind::Close => 1,
        Kind::Line => 2,
        Kind::Quad => 3,
        Kind::Cubic => 4,
        Kind::Arc => 5,
    };
    let arc = match &s.arc {
        None => none(py),
        Some(a) => {
            let sweep = if a.sweep_is_int {
                0i64.into_pyobject(py)?.into_any()
            } else {
                a.sweep.into_pyobject(py)?.into_any()
            };
            let items = vec![pt(py, Some(a.center))?, pt(py, Some(a.prx))?, pt(py, Some(a.pry))?, sweep];
            PyTuple::new(py, items)?.into_any()
        }
    };
    let items: Vec<Bound<'py, PyAny>> = vec![
        code.into_pyobject(py)?.into_any(),
        s.relative.into_pyobject(py)?.to_owned().into_any(),
        s.smooth.into_pyobject(py)?.to_owned().into_any(),
        pt(py, s.start)?,
        pt(py, s.end)?,
        pt(py, s.c1)?,
        pt(py, s.c2)?,
        arc,
    ];
    Ok(PyTuple::new(py, items)?.into_any())
}

/// The codes and coordinates trace_path takes for these segments, or None where it cannot
fn trace_input(segs: &[Seg]) -> Option<(Vec<u8>, Vec<f64>)> {
    let mut codes = Vec::with_capacity(segs.len());
    let mut coords = Vec::new();
    for s in segs {
        let (code, pts): (u8, Vec<Option<P>>) = match s.kind {
            Kind::Move => (0, vec![s.end]),
            Kind::Close => (1, vec![]),
            Kind::Line => (2, vec![s.end]),
            Kind::Quad => (3, vec![s.c1, s.end]),
            Kind::Cubic => (4, vec![s.c1, s.c2, s.end]),
            Kind::Arc => return None,
        };
        codes.push(code);
        for p in pts {
            let p = p?;
            coords.push(p.x);
            coords.push(p.y);
        }
    }
    Some((codes, coords))
}

fn tagged<'py>(py: Python<'py>, kind: &str, st: &Style, rest: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let items: Vec<Bound<'py, PyAny>> = vec![kind.into_pyobject(py)?.into_any(), style_tuple(py, st)?, rest];
    Ok(PyTuple::new(py, items)?.into_any())
}

/// SVG.parse of an svg document, as tuples for manimlib/mobject/svg/svg_parse.py: every
/// object made, the order elements() yields them in, and root.objects
#[pyfunction]
pub fn parse_svg<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyAny>> {
    let doc = svg::parse::parse(text).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let objs = PyList::empty(py);
    for (o, id) in doc.objs.iter().zip(doc.ids.iter()) {
        let bare = |k: &str| -> PyResult<Bound<'py, PyAny>> { Ok((k, id.clone()).into_pyobject(py)?.into_any()) };
        let item: Bound<'py, PyAny> = match o {
            Obj::Svg(_) => bare("svg")?,
            Obj::Group(_) => bare("group")?,
            Obj::Use(_) => bare("use")?,
            Obj::Hidden(_) => bare("hidden")?,
            Obj::Element => bare("element")?,
            Obj::Text => bare("text")?,
            Obj::Image => bare("image")?,
            Obj::Desc => bare("desc")?,
            Obj::Title => bare("title")?,
            Obj::Path(st, segs, d) => {
                let list = PyList::empty(py);
                for s in segs {
                    list.append(seg_tuple(py, s)?)?;
                }
                let trace = match trace_input(segs) {
                    Some((codes, coords)) => (codes, coords).into_pyobject(py)?.into_any(),
                    None => none(py),
                };
                let items: Vec<Bound<'py, PyAny>> = vec![
                    "path".into_pyobject(py)?.into_any(),
                    style_tuple(py, st)?,
                    list.into_any(),
                    d.into_pyobject(py)?.into_any(),
                    trace,
                ];
                PyTuple::new(py, items)?.into_any()
            }
            Obj::Rect(st, f) => {
                let v: Vec<Bound<'py, PyAny>> = f.iter().map(|q| qf(py, q)).collect::<PyResult<_>>()?;
                let v = PyTuple::new(py, v)?;
                tagged(py, "rect", st, v.into_pyobject(py)?.into_any())?
            }
            Obj::Circle(st, f) => {
                let v: Vec<Bound<'py, PyAny>> = f.iter().map(|q| qf(py, q)).collect::<PyResult<_>>()?;
                let v = PyTuple::new(py, v)?;
                tagged(py, "circle", st, v.into_pyobject(py)?.into_any())?
            }
            Obj::Ellipse(st, f) => {
                let v: Vec<Bound<'py, PyAny>> = f.iter().map(|q| qf(py, q)).collect::<PyResult<_>>()?;
                let v = PyTuple::new(py, v)?;
                tagged(py, "ellipse", st, v.into_pyobject(py)?.into_any())?
            }
            Obj::Line(st, f) => {
                let v: Vec<Bound<'py, PyAny>> = f.iter().map(|q| qf(py, q)).collect::<PyResult<_>>()?;
                let v = PyTuple::new(py, v)?;
                tagged(py, "line", st, v.into_pyobject(py)?.into_any())?
            }
            Obj::Polyline(st, pts) => {
                let v: Vec<(f64, f64)> = pts.iter().map(|p| (p.x, p.y)).collect();
                tagged(py, "polyline", st, v.into_pyobject(py)?.into_any())?
            }
            Obj::Polygon(st, pts) => {
                let v: Vec<(f64, f64)> = pts.iter().map(|p| (p.x, p.y)).collect();
                tagged(py, "polygon", st, v.into_pyobject(py)?.into_any())?
            }
        };
        objs.append(item)?;
    }
    let order = doc.elements();
    let objects = doc.objects.clone();
    let gradients = PyList::empty(py);
    for g in &doc.gradients {
        let stops = PyList::empty(py);
        for s in &g.stops {
            stops.append((s.offset, s.hexrgb.as_str(), s.opacity))?;
        }
        let gtuple = (
            g.id.as_str(),
            g.kind.as_str(),
            g.angle_deg,
            g.cx,
            g.cy,
            g.r,
            g.repeating,
            stops,
            g.image_href.as_deref(),
        );
        gradients.append(gtuple)?;
    }
    Ok((objs, order, objects, gradients).into_pyobject(py)?.into_any())
}

/// Matrix(transform_str) as svgelements parses it
#[pyfunction]
pub fn parse_transform(text: &str) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    let m = svg::matrix::Matrix::parse(text).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((m.a, m.b, m.c, m.d, m.e, m.f))
}

/// Matrix.inverse()
#[pyfunction]
pub fn matrix_inverse(m: (f64, f64, f64, f64, f64, f64)) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    let mut mx = svg::matrix::Matrix::new(m.0, m.1, m.2, m.3, m.4, m.5);
    if mx.determinant() == 0.0 {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err("float division by zero"));
    }
    mx.inverse();
    Ok((mx.a, mx.b, mx.c, mx.d, mx.e, mx.f))
}

/// Arc.get_start_t(), Arc.rx, Arc.ry and Arc.get_rotation() of an arc's center, radius
/// points and start
#[pyfunction]
pub fn arc_measures(center: (f64, f64), prx: (f64, f64), pry: (f64, f64), start: (f64, f64)) -> (f64, f64, f64, f64) {
    let a = svg::path::ArcG {
        center: P::new(center.0, center.1),
        prx: P::new(prx.0, prx.1),
        pry: P::new(pry.0, pry.1),
        sweep: 0.0,
        sweep_is_int: false,
    };
    (a.start_t(&P::new(start.0, start.1)), a.rx(), a.ry(), a.rotation())
}

/// A point times a matrix, as Point *= Matrix
#[pyfunction]
pub fn point_times(p: (f64, f64), m: (f64, f64, f64, f64, f64, f64)) -> (f64, f64) {
    svg::matrix::Matrix::new(m.0, m.1, m.2, m.3, m.4, m.5).apply(p.0, p.1)
}

/// Python's math.hypot, as ported, for tests to hold against Python's own
#[pyfunction]
pub fn py_hypot(x: f64, y: f64) -> f64 {
    svg::py::hypot(x, y)
}

/// repr(x) as ported, for tests
#[pyfunction]
pub fn py_repr_of(x: f64) -> String {
    svg::py::py_repr(x)
}

/// "%.12G" % x as ported, for tests
#[pyfunction]
pub fn py_format_g12(x: f64) -> String {
    svg::py::fmt_g_upper(x, 12)
}

/// str() of a Point coordinate as ported, for tests
#[pyfunction]
pub fn py_point_str(x: f64) -> String {
    svg::py::point_str(x)
}

/// Length.str(x) as ported, for tests
#[pyfunction]
pub fn py_length_str(x: f64) -> String {
    svg::py::length_str(x)
}

/// float(s) as ported, for tests
#[pyfunction]
pub fn py_float_of(s: &str) -> PyResult<f64> {
    svg::py::py_float(s).map_err(pyo3::exceptions::PyValueError::new_err)
}

/// d() of segments given as parse_svg hands them over, for a path whose arcs were moved
#[pyfunction]
pub fn svg_d_of(segs: Vec<Bound<'_, PyAny>>) -> PyResult<String> {
    let mut out = Vec::with_capacity(segs.len());
    for t in segs {
        let (code, relative, smooth, start, end, c1, c2, arc): (
            i64,
            bool,
            bool,
            Option<(f64, f64)>,
            Option<(f64, f64)>,
            Option<(f64, f64)>,
            Option<(f64, f64)>,
            Option<Bound<'_, PyAny>>,
        ) = t.extract()?;
        let kind = match code {
            0 => Kind::Move,
            1 => Kind::Close,
            2 => Kind::Line,
            3 => Kind::Quad,
            4 => Kind::Cubic,
            _ => Kind::Arc,
        };
        let p = |q: Option<(f64, f64)>| q.map(|(x, y)| P::new(x, y));
        let arc = match arc {
            None => None,
            Some(a) => {
                let (center, prx, pry, sweep): ((f64, f64), (f64, f64), (f64, f64), Bound<'_, PyAny>) = a.extract()?;
                let sweep_is_int = sweep.is_instance_of::<pyo3::types::PyInt>();
                Some(svg::path::ArcG {
                    center: P::new(center.0, center.1),
                    prx: P::new(prx.0, prx.1),
                    pry: P::new(pry.0, pry.1),
                    sweep: sweep.extract::<f64>()?,
                    sweep_is_int,
                })
            }
        };
        out.push(Seg { kind, start: p(start), end: p(end), c1: p(c1), c2: p(c2), relative, smooth, arc });
    }
    svg::path::svg_d(&out).map_err(pyo3::exceptions::PyValueError::new_err)
}

/// SVG.parse(text).bbox()
#[pyfunction]
pub fn svg_bbox(text: &str) -> PyResult<Option<(f64, f64, f64, f64)>> {
    let doc = svg::parse::parse(text).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let b = svg::bbox::bbox(&doc).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(b.map(|b| (b[0], b[1], b[2], b[3])))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_svg, m)?)?;
    m.add_function(wrap_pyfunction!(svg_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(svg_d_of, m)?)?;
    m.add_function(wrap_pyfunction!(parse_transform, m)?)?;
    m.add_function(wrap_pyfunction!(matrix_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(arc_measures, m)?)?;
    m.add_function(wrap_pyfunction!(point_times, m)?)?;
    m.add_function(wrap_pyfunction!(py_hypot, m)?)?;
    m.add_function(wrap_pyfunction!(py_repr_of, m)?)?;
    m.add_function(wrap_pyfunction!(py_point_str, m)?)?;
    m.add_function(wrap_pyfunction!(py_format_g12, m)?)?;
    m.add_function(wrap_pyfunction!(py_length_str, m)?)?;
    m.add_function(wrap_pyfunction!(py_float_of, m)?)?;
    Ok(())
}
