//! SVG.parse: the document read into a tree, its <use> references inlined into a stream of
//! start and end events as svgelements' _use_structure_parse makes them, and that stream
//! compiled into elements, each with the values it inherits.

use super::color::Color;
use super::length::{py_min, resolve, Ctx, Length, Viewbox, Q};
use super::matrix::Matrix;
use super::path::{parse_d, svg_d, P, Seg};
use super::py::{hypot, py_float, py_repr, py_strip};
use super::re;
use super::E;
use std::collections::HashMap;

const SVG_NS: &str = "{http://www.w3.org/2000/svg";
const XLINK_HREF: &str = "{http://www.w3.org/1999/xlink}href";
const PPI: f64 = 96.0;

// The tree ---------------------------------------------------------------------------------

struct XNode {
    tag: String,
    attrs: Vec<(String, String)>,
    text: Option<String>,
    children: Vec<usize>,
    /// The namespaces it declares, which iterparse reports just before it starts
    ns_decls: Vec<(String, String)>,
}

fn et_name(ns: Option<&str>, local: &str) -> String {
    match ns {
        Some(ns) if !ns.is_empty() => format!("{{{ns}}}{local}"),
        _ => local.to_string(),
    }
}

fn build_tree(xml: &str) -> Result<(Vec<XNode>, usize), E> {
    let opts = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = roxmltree::Document::parse_with_options(xml, opts).map_err(|e| E::Fatal(format!("ParseError: {e}")))?;
    let mut nodes = Vec::new();
    fn walk(n: roxmltree::Node, nodes: &mut Vec<XNode>) -> usize {
        let parent_ns: Vec<(Option<String>, String)> = n
            .parent()
            .map(|p| p.namespaces().map(|ns| (ns.name().map(String::from), ns.uri().to_string())).collect())
            .unwrap_or_default();
        let mut ns_decls = Vec::new();
        for ns in n.namespaces() {
            let key = (ns.name().map(String::from), ns.uri().to_string());
            if ns.name() == Some("xml") || parent_ns.contains(&key) {
                continue;
            }
            ns_decls.push((ns.name().unwrap_or("").to_string(), ns.uri().to_string()));
        }
        let tag = et_name(n.tag_name().namespace(), n.tag_name().name());
        let attrs = n.attributes().map(|a| (et_name(a.namespace(), a.name()), a.value().to_string())).collect();
        // ElementTree's text: what comes before the first child element
        let mut text: Option<String> = None;
        for c in n.children() {
            if c.is_element() {
                break;
            }
            if let Some(t) = c.text().filter(|_| c.is_text()) {
                text.get_or_insert_with(String::new).push_str(t);
            }
        }
        let idx = nodes.len();
        nodes.push(XNode { tag, attrs, text, children: Vec::new(), ns_decls });
        let kids: Vec<usize> = n.children().filter(|c| c.is_element()).map(|c| walk(c, nodes)).collect();
        nodes[idx].children = kids;
        idx
    }
    let root = walk(doc.root_element(), &mut nodes);
    Ok((nodes, root))
}

enum Ev {
    /// Where generating the stream failed, which only matters if the parse gets this far,
    /// svgelements generating it as it goes
    Fail(String),
    StartNs(String, String),
    Start(usize, String),
    End(usize, String),
}

fn strip_ns(tag: &str) -> String {
    if tag.starts_with(SVG_NS) {
        tag.chars().skip(28).collect()
    } else {
        tag.to_string()
    }
}

/// _use_structure_parse's semiparse
fn semiparse(nodes: &[XNode], defs: &HashMap<String, usize>, list: &[usize], with_ns: bool, depth: usize, out: &mut Vec<Ev>) -> Result<(), E> {
    if depth > 900 {
        out.push(Ev::Fail("RecursionError: maximum recursion depth exceeded".into()));
        return Err(E::Fatal(String::new()));
    }
    for &i in list {
        let node = &nodes[i];
        if with_ns {
            for (p, u) in &node.ns_decls {
                out.push(Ev::StartNs(p.clone(), u.clone()));
            }
        }
        let tag = strip_ns(&node.tag);
        out.push(Ev::Start(i, tag.clone()));
        semiparse(nodes, defs, &node.children, true, depth + 1, out)?;
        if tag == "use" {
            let mut url = None;
            for (k, v) in &node.attrs {
                if k == XLINK_HREF {
                    url = Some(v.clone());
                }
            }
            for (k, v) in &node.attrs {
                if k == "href" {
                    url = Some(v.clone());
                }
            }
            if let Some(url) = url {
                let key: String = url.chars().skip(1).collect();
                if let Some(&target) = defs.get(&key) {
                    semiparse(nodes, defs, &[target], false, depth + 1, out)?;
                }
            }
        }
        out.push(Ev::End(i, tag));
    }
    Ok(())
}

// What comes out ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Style {
    pub id: Option<String>,
    pub transform: Matrix,
    pub apply: bool,
    pub fill: Option<Color>,
    pub stroke: Option<Color>,
    pub stroke_width: Option<Q>,
    /// values["transform"], the string the transform was parsed from
    pub values_transform: Option<String>,
    /// Gradient/paint server id when fill="url(#id)"
    pub fill_url: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SvgGradientStop {
    pub offset: f64,
    pub hexrgb: String,
    pub opacity: f64,
}

#[derive(Clone, Debug)]
pub struct SvgGradient {
    pub id: String,
    /// "linear", "radial", or "pattern_image"
    pub kind: String,
    pub angle_deg: f64,
    pub cx: f64,
    pub cy: f64,
    pub r: f64,
    pub repeating: bool,
    pub stops: Vec<SvgGradientStop>,
    /// Image href when kind == "pattern_image"
    pub image_href: Option<String>,
}

#[derive(Clone, Debug)]
pub enum Obj {
    Svg(Vec<usize>),
    Group(Vec<usize>),
    Use(Vec<usize>),
    /// ClipPath and Pattern: containers never drawn
    Hidden(Vec<usize>),
    Element,
    Path(Style, Vec<Seg>, String),
    Rect(Style, [Option<Q>; 6]),
    Circle(Style, [Option<Q>; 4]),
    Ellipse(Style, [Option<Q>; 4]),
    Line(Style, [Option<Q>; 4]),
    Polyline(Style, Vec<P>),
    Polygon(Style, Vec<P>),
    Text,
    Image,
    Desc,
    Title,
}

pub struct Doc {
    pub objs: Vec<Obj>,
    /// Each object's id, values["id"] when it was made
    pub ids: Vec<Option<String>>,
    pub root: Option<usize>,
    /// root.objects, in the order its entries were last assigned; None for the ids svgelements
    /// stores None under
    pub objects: Vec<(String, Option<usize>)>,
    /// Parsed <linearGradient> and <radialGradient> definitions from the SVG tree
    pub gradients: Vec<SvgGradient>,
}

impl Doc {
    /// SVG.elements(): the root, then every descendant, depth first
    pub fn elements(&self) -> Vec<usize> {
        let mut out = Vec::new();
        let Some(root) = self.root else { return out };
        out.push(root);
        fn select(doc: &Doc, i: usize, out: &mut Vec<usize>) {
            let kids = match &doc.objs[i] {
                Obj::Svg(k) | Obj::Group(k) | Obj::Use(k) => k,
                _ => return,
            };
            for &k in kids {
                out.push(k);
                if matches!(doc.objs[k], Obj::Svg(_) | Obj::Group(_) | Obj::Use(_)) {
                    select(doc, k, out);
                }
            }
        }
        select(self, root, &mut out);
        out
    }
}

// Building elements -------------------------------------------------------------------------

type Values = HashMap<String, String>;

fn get<'a>(v: &'a Values, k: &str) -> Option<&'a str> {
    v.get(k).map(|s| s.as_str())
}

fn matrix(s: &str) -> Result<Matrix, E> {
    Matrix::parse(s).map_err(|m| {
        if m.starts_with("TypeError") || m.starts_with("IndexError") || m.starts_with("unsupported") {
            E::Fatal(m)
        } else {
            E::Value(m)
        }
    })
}

/// Length(x) of something already a number or a length, which goes through its string
fn relength(q: &Q) -> Length {
    match q {
        Q::I(v) => Length::parse(&v.to_string()),
        Q::F(v) => {
            if v.is_finite() {
                Length::parse(&py_repr(*v))
            } else {
                Length { amount: Some(0.0), units: String::new() }
            }
        }
        Q::L(l) => Length::parse(&l.to_str()),
    }
}

fn set_opacity(c: &mut Option<Color>, opacity: Option<&str>) -> Result<(), E> {
    let (Some(o), Some(color)) = (opacity, c.as_mut()) else { return Ok(()) };
    if color.value.is_none() {
        return Ok(());
    }
    let Ok(f) = py_float(o) else { return Ok(()) };
    if f.is_nan() {
        return Ok(());
    }
    if f.is_infinite() {
        return Err(E::Fatal("OverflowError: cannot convert float infinity to integer".into()));
    }
    color.set_opacity(f).map_err(E::Fatal)
}

fn extract_url_id(raw: &str) -> Option<String> {
    let s = raw.trim();
    let lower = s.to_ascii_lowercase();
    if !lower.starts_with("url(") {
        return None;
    }
    let end = s.find(')')?;
    let inner = s[4..end].trim().trim_matches(|c| c == '\'' || c == '"').trim();
    inner.strip_prefix('#').map(|id| id.to_string())
}

/// Shape.property_by_values, as far as SVGElement, Transformable and GraphicObject go
fn style_of(values: &Values) -> Result<Style, E> {
    let id = get(values, "id").map(String::from);
    let transform = matrix(get(values, "transform").unwrap_or(""))?;
    let apply = get(values, "apply").map(|s| !s.is_empty()).unwrap_or(true);
    let mut stroke = match get(values, "stroke") {
        Some(s) => Some(Color::parse(s)?),
        None => None,
    };
    let so = get(values, "stroke-opacity").or(get(values, "stroke_opacity"));
    set_opacity(&mut stroke, so)?;
    let mut fill_url: Option<String> = None;
    let mut fill = match get(values, "fill") {
        Some(s) => {
            if let Some(gid) = extract_url_id(s) {
                fill_url = Some(gid);
                Some(Color::parse("#ffffff")?)
            } else {
                Some(Color::parse(s)?)
            }
        }
        None => None,
    };
    let fo = get(values, "fill-opacity").or(get(values, "fill_opacity"));
    set_opacity(&mut fill, fo)?;
    if let Some(op_str) = get(values, "opacity") {
        if let Ok(op) = py_float(op_str) {
            if op.is_finite() && (0.0..1.0).contains(&op) {
                if let Some(ref mut c) = fill {
                    if let Some(cur) = c.opacity() {
                        let _ = c.set_opacity(cur * op);
                    }
                }
                if let Some(ref mut c) = stroke {
                    if let Some(cur) = c.opacity() {
                        let _ = c.set_opacity(cur * op);
                    }
                }
            }
        }
    }
    let sw = Length::parse(get(values, "stroke_width").unwrap_or("1.0")).value(Ctx::default());
    let sw = match get(values, "stroke-width") {
        Some(s) => Length::parse(s).value(Ctx::default()),
        None => match &sw {
            Some(q) => relength(q).value(Ctx::default()),
            None => None,
        },
    };
    Ok(Style {
        id,
        transform,
        apply,
        fill,
        stroke,
        stroke_width: sw,
        values_transform: get(values, "transform").map(String::from),
        fill_url,
    })
}

/// GraphicObject.render and reify's stroke width, and Transformable.render
fn render_stroke(st: &mut Style, width: f64, height: f64) {
    if let Some(Q::L(l)) = &st.stroke_width {
        let rel = (width * width + height * height).sqrt();
        st.stroke_width = l.value(Ctx { ppi: Some(PPI), relative: Some(rel), viewbox: None });
    }
}

fn implicit_stroke_width(st: &Style, values: &Values) -> Result<Option<Q>, E> {
    if !st.apply {
        return Ok(st.stroke_width.clone());
    }
    let Some(w) = &st.stroke_width else { return Ok(None) };
    let mut transform = st.transform;
    if let Some(ve) = get(values, "vector-effect") {
        if ve.contains("non-scaling-stroke") {
            transform = matrix(get(values, "viewport_transform").unwrap_or(""))?;
        }
    }
    let factor = transform.determinant().abs().sqrt();
    Ok(Some(match w {
        Q::F(v) => Q::F(v * factor),
        Q::I(v) => Q::F(*v as f64 * factor),
        Q::L(l) => Q::L(Length { amount: l.amount.map(|a| a * factor), units: l.units.clone() }),
    }))
}

fn reify_stroke(st: &mut Style, values: &Values) -> Result<(), E> {
    st.stroke_width = implicit_stroke_width(st, values)?;
    Ok(())
}

fn fq(q: &Option<Q>) -> Result<f64, E> {
    match q {
        Some(Q::F(v)) => Ok(*v),
        Some(Q::I(v)) => Ok(*v as f64),
        Some(Q::L(l)) => Err(E::Fatal(format!("unsupported: unresolved length {}", l.to_str()))),
        None => Err(E::Fatal("TypeError: length of None".into())),
    }
}

fn ctx(rel: f64) -> Ctx {
    Ctx { ppi: Some(PPI), relative: Some(rel), viewbox: None }
}

fn coord_pairs(s: &str) -> Vec<P> {
    re::findall(re::coord_pair(), s)
        .into_iter()
        .map(|m| P::new(py_float(&m[0]).unwrap(), py_float(&m[1]).unwrap()))
        .collect()
}

/// A Rect, built, rendered and reified; None where it is degenerate
fn make_rect(values: &Values, width: f64, height: f64) -> Result<Option<Obj>, E> {
    let mut st = style_of(values)?;
    let v = |k: &str, d: Option<&str>| match get(values, k).or(d) {
        None => None,
        Some(s) => Length::parse(s).value(Ctx::default()),
    };
    let mut x = v("x", Some("0"));
    let mut y = v("y", Some("0"));
    let mut w = v("width", Some("1"));
    let mut h = v("height", Some("1"));
    let rx0 = v("rx", None);
    let ry0 = v("ry", None);
    // _validate_rect
    // Length(r).value(relative_length=side), which only a percentage reads
    let against = |r: &Q, side: &Option<Q>| -> Result<Option<Q>, E> {
        let l = relength(r);
        let relative = match side {
            Some(Q::F(f)) => Some(*f),
            Some(Q::L(_)) if l.units == "%" => {
                return Err(E::Fatal("unsupported: percentage of an unresolved length".into()))
            }
            _ => None,
        };
        Ok(l.value(Ctx { relative, ..Default::default() }))
    };
    let (mut rx, mut ry) = match (&rx0, &ry0) {
        (None, None) => (Some(Q::I(0)), Some(Q::I(0))),
        (Some(r), None) => {
            let r = against(r, &w)?;
            (r.clone(), r)
        }
        (None, Some(r)) => {
            let r = against(r, &h)?;
            (r.clone(), r)
        }
        (Some(a), Some(b)) => (against(a, &w)?, against(b, &h)?),
    };
    let is_zero = |q: &Option<Q>| match q {
        Some(Q::F(v)) => *v == 0.0,
        Some(Q::I(v)) => *v == 0,
        Some(Q::L(l)) => l.amount == Some(0.0),
        None => false,
    };
    if is_zero(&rx) || is_zero(&ry) {
        rx = Some(Q::I(0));
        ry = Some(Q::I(0));
    } else if let (Some(Q::F(a)), Some(Q::F(wv))) = (&rx, &w) {
        // min() against a length that cannot be compared raises, which svgelements lets pass
        rx = Some(Q::F(py_min(*a, wv / 2.0)));
        if let (Some(Q::F(b)), Some(Q::F(hv))) = (&ry, &h) {
            ry = Some(Q::F(py_min(*b, hv / 2.0)));
        }
    }
    // render
    render_stroke(&mut st, width, height);
    x = resolve(x, ctx(width));
    y = resolve(y, ctx(height));
    w = resolve(w, ctx(width));
    h = resolve(h, ctx(height));
    rx = resolve(rx, ctx(width));
    ry = resolve(ry, ctx(height));
    // reify
    let t = st.transform;
    let (sx, sy) = (t.a, t.d);
    if !(sx * sy < 0.0) && t.b == 0.0 && t.c == 0.0 && sx != 0.0 && sy != 0.0 {
        reify_stroke(&mut st, values)?;
        let (tx, ty) = (t.e, t.f);
        x = Some(Q::F(fq(&x)? * sx + tx));
        y = Some(Q::F(fq(&y)? * sy + ty));
        st.transform.post_cat(&Matrix::translate(-tx, -ty));
        rx = Some(Q::F(sx * fq(&rx)?));
        ry = Some(Q::F(sy * fq(&ry)?));
        w = Some(Q::F(sx * fq(&w)?));
        h = Some(Q::F(sy * fq(&h)?));
        st.transform.post_cat(&Matrix::scale(1.0 / sx, 1.0 / sy));
    }
    let zero = |q: &Option<Q>| matches!(q, Some(Q::F(v)) if *v == 0.0) || matches!(q, Some(Q::I(0)));
    let degenerate = zero(&w) || zero(&h) || w.is_none() || h.is_none();
    if degenerate {
        return Ok(None);
    }
    Ok(Some(Obj::Rect(st, [x, y, w, h, rx, ry])))
}

fn make_round(values: &Values, width: f64, height: f64, circle: bool) -> Result<Option<Obj>, E> {
    let mut st = style_of(values)?;
    let v = |k: &str| match get(values, k) {
        None => None,
        Some(s) => Length::parse(s).value(Ctx::default()),
    };
    let mut cx = v("cx");
    let mut cy = v("cy");
    let mut rx = v("rx");
    let mut ry = v("ry");
    match v("r") {
        Some(r) => {
            rx = Some(r.clone());
            ry = Some(r);
        }
        None => {
            if rx.is_none() {
                rx = Some(Q::I(1));
            }
            if ry.is_none() {
                ry = Some(Q::I(1));
            }
        }
    }
    if let Some(center) = get(values, "center") {
        let p = coord_pairs(center);
        let p = p.first().ok_or(E::Fatal("IndexError: center without a point".into()))?;
        cx = Some(Q::F(p.x));
        cy = Some(Q::F(p.y));
    }
    if cx.is_none() {
        cx = Some(Q::I(0));
    }
    if cy.is_none() {
        cy = Some(Q::I(0));
    }
    render_stroke(&mut st, width, height);
    cx = resolve(cx, ctx(width));
    cy = resolve(cy, ctx(height));
    rx = resolve(rx, ctx(width));
    ry = resolve(ry, ctx(height));
    let t = st.transform;
    let (sx, sy) = (t.a, t.d);
    if !(sx * sy < 0.0) && t.b == 0.0 && t.c == 0.0 && sx != 0.0 && sy != 0.0 {
        reify_stroke(&mut st, values)?;
        let (tx, ty) = (t.e, t.f);
        cx = Some(Q::F(fq(&cx)? * sx + tx));
        cy = Some(Q::F(fq(&cy)? * sy + ty));
        st.transform.post_cat(&Matrix::translate(-tx, -ty));
        rx = Some(Q::F(sx * fq(&rx)?));
        ry = Some(Q::F(sy * fq(&ry)?));
        st.transform.post_cat(&Matrix::scale(1.0 / sx, 1.0 / sy));
    }
    // is_degenerate, on the implicit radii
    let implicit = |r: f64, along_x: bool| -> f64 {
        if !st.apply {
            return r;
        }
        let p = if along_x { P::new(r, 0.0) } else { P::new(0.0, r) }.mul(&st.transform);
        let o = P::new(0.0, 0.0).mul(&st.transform);
        let d = o.sub(&p);
        hypot(d.x, d.y)
    };
    if implicit(fq(&rx)?, true) == 0.0 || implicit(fq(&ry)?, false) == 0.0 {
        return Ok(None);
    }
    let fields = [cx, cy, rx, ry];
    Ok(Some(if circle { Obj::Circle(st, fields) } else { Obj::Ellipse(st, fields) }))
}

fn make_line(values: &Values, width: f64, height: f64) -> Result<Obj, E> {
    let mut st = style_of(values)?;
    let v = |k: &str| Length::parse(get(values, k).unwrap_or("0")).value(Ctx::default());
    let (mut x1, mut y1, mut x2, mut y2) = (v("x1"), v("y1"), v("x2"), v("y2"));
    render_stroke(&mut st, width, height);
    x1 = resolve(x1, ctx(width));
    y1 = resolve(y1, ctx(height));
    x2 = resolve(x2, ctx(width));
    y2 = resolve(y2, ctx(height));
    reify_stroke(&mut st, values)?;
    let p1 = P::new(fq(&x1)?, fq(&y1)?).mul(&st.transform);
    let p2 = P::new(fq(&x2)?, fq(&y2)?).mul(&st.transform);
    st.transform = Matrix::default();
    Ok(Obj::Line(st, [Some(Q::F(p1.x)), Some(Q::F(p1.y)), Some(Q::F(p2.x)), Some(Q::F(p2.y))]))
}

fn make_poly(values: &Values, width: f64, height: f64, polygon: bool) -> Result<Option<Obj>, E> {
    let mut st = style_of(values)?;
    let mut pts = get(values, "points").map(coord_pairs).unwrap_or_default();
    render_stroke(&mut st, width, height);
    reify_stroke(&mut st, values)?;
    for p in pts.iter_mut() {
        *p = p.mul(&st.transform);
    }
    st.transform = Matrix::default();
    if pts.is_empty() {
        return Ok(None);
    }
    Ok(Some(if polygon { Obj::Polygon(st, pts) } else { Obj::Polyline(st, pts) }))
}

/// A path, its own parse error kept beside it, which leaves it in place, but stops what
/// would follow its creation
fn make_path(values: &Values, width: f64, height: f64) -> Result<(Obj, bool), E> {
    let mut st = style_of(values)?;
    let d = get(values, "d").ok_or(E::Fatal("TypeError: path without d".into()))?;
    let (path, parse_error) = parse_d(d).map_err(E::Fatal)?;
    let mut segs = path.segs;
    render_stroke(&mut st, width, height);
    reify_stroke(&mut st, values)?;
    for s in segs.iter_mut() {
        s.transform(&st.transform);
    }
    st.transform = Matrix::default();
    let dstr = svg_d(&segs).map_err(E::Fatal)?;
    Ok((Obj::Path(st, segs, dstr), parse_error.is_some()))
}

/// Text and Image are kept only as what they are, manimlib drawing neither; their colors
/// are still parsed, as svgelements parses them
fn check_colors(values: &Values) -> Result<(), E> {
    style_of(values).map(|_| ())
}

// The parse ----------------------------------------------------------------------------------

pub fn parse(xml: &str) -> Result<Doc, String> {
    parse_inner(xml).map_err(|e| match e {
        E::Value(m) | E::Fatal(m) => m,
    })
}

fn parse_inner(xml: &str) -> Result<Doc, E> {
    let (nodes, root_node) = build_tree(xml)?;
    // ids of the tree, the last of each winning
    let mut defs: HashMap<String, usize> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        for (k, v) in &n.attrs {
            if k == "id" {
                defs.insert(v.clone(), i);
            }
        }
    }
    let mut events = Vec::new();
    // A failure is left in the stream as the event it happened at
    let _ = semiparse(&nodes, &defs, &[root_node], true, 0, &mut events);

    let gradients = extract_gradients(&nodes, &defs);
    let mut doc = Doc { objs: Vec::new(), ids: Vec::new(), root: None, objects: Vec::new(), gradients };
    let mut use_depth = 0i32;
    let mut styles: HashMap<String, String> = HashMap::new();
    let mut stack: Vec<(Option<usize>, Values)> = Vec::new();
    let mut context: Option<usize> = None;
    let mut values: Values = HashMap::new();
    values.insert("color".into(), "black".into());
    values.insert("fill".into(), "black".into());
    values.insert("stroke".into(), "none".into());
    let mut width: Option<f64> = None;
    let mut height: Option<f64> = None;

    let display_none = |v: &Values| v.get("display").map(|d| d.to_lowercase() == "none").unwrap_or(false);

    for ev in events {
        match ev {
            Ev::Fail(msg) => return Err(E::Fatal(msg)),
            Ev::StartNs(prefix, uri) => {
                if prefix != "d" {
                    values.insert(prefix, uri);
                }
            }
            Ev::Start(i, tag) => {
                let node = &nodes[i];
                stack.push((context, values.clone()));
                if display_none(&values) {
                    continue;
                }
                let mut v = values.clone();
                for k in ["preserveAspectRatio", "viewBox", "id", "class", "clip-path"] {
                    v.remove(k);
                }
                let mut attributes: Vec<(String, String)> = node.attrs.clone();
                attributes.push(("tag".into(), tag.clone()));
                let attr = |k: &str| node.attrs.iter().rev().find(|(a, _)| a == k).map(|(_, b)| b.clone());
                // Style rules, lowest to highest
                let mut style = String::new();
                if let Some(s) = styles.get("*") {
                    style.push_str(s);
                }
                if let Some(s) = styles.get(&tag) {
                    style.push_str(s);
                }
                if let Some(id) = attr("id") {
                    if let Some(s) = styles.get(&format!("#{id}")) {
                        if !style.is_empty() {
                            style.push(';');
                        }
                        style.push_str(s);
                    }
                }
                if let Some(classes) = attr("class") {
                    for c in classes.split(' ') {
                        for key in [format!(".{c}"), format!("{tag}.{c}")] {
                            if let Some(s) = styles.get(&key) {
                                if !style.is_empty() {
                                    style.push(';');
                                }
                                style.push_str(s);
                            }
                        }
                    }
                }
                if let Some(s) = attr("style") {
                    if !style.is_empty() {
                        style.push(';');
                    }
                    style.push_str(&s);
                }
                let mut amap: HashMap<String, String> = attributes.iter().cloned().collect();
                for equate in style.split(';') {
                    let parts: Vec<&str> = equate.split(':').collect();
                    if parts.len() == 2 {
                        amap.insert(py_strip(parts[0]).to_string(), py_strip(parts[1]).to_string());
                    }
                }
                for key in ["fill", "stroke"] {
                    if amap.get(key).map(|s| s == "currentColor").unwrap_or(false) {
                        let c = amap.get("color").cloned().or_else(|| values.get("color").cloned()).unwrap_or_default();
                        amap.insert(key.into(), c);
                    }
                }
                if let Some(t) = amap.get("transform").cloned() {
                    if let Some(parent) = values.get("transform") {
                        amap.insert("transform".into(), format!("{parent} {t}"));
                    }
                }
                for (k, val) in amap.iter() {
                    v.insert(k.clone(), val.clone());
                }
                values = v;
                if display_none(&values) {
                    continue;
                }
                let attributes_id = amap.get("id").cloned();

                let created: Option<usize>;
                let mut stop_after_append = false;
                match tag.as_str() {
                    "svg" => {
                        matrix(get(&values, "transform").unwrap_or("")).map_err(fatal)?;
                        let q = |k: &str, d: &str| Length::parse(get(&values, k).unwrap_or(d)).value(Ctx::default());
                        let (sx, sy, sw, sh) = (q("x", "0"), q("y", "0"), q("width", "100%"), q("height", "100%"));
                        let vb = get(&values, "viewBox").map(|vb| Viewbox::parse(vb, get(&values, "preserveAspectRatio")));
                        let w_in = width.unwrap_or_else(|| vb.as_ref().and_then(|v| v.width).unwrap_or(1000.0));
                        let h_in = height.unwrap_or_else(|| vb.as_ref().and_then(|v| v.height).unwrap_or(1000.0));
                        let vbd = vb.as_ref().map(|v| (v.width.unwrap_or(f64::NAN), v.height.unwrap_or(f64::NAN)));
                        let rctx = |rel: f64| Ctx { ppi: Some(PPI), relative: Some(rel), viewbox: vbd };
                        let res = |q: Option<Q>, rel: f64| -> Result<f64, E> {
                            let l = match &q {
                                Some(q) => relength(q),
                                None => return Err(E::Fatal("TypeError: svg dimension of None".into())),
                            };
                            fq(&l.value(rctx(rel)))
                        };
                        let s_width = res(sw, w_in)?;
                        let s_height = res(sh, h_in)?;
                        let s_x = res(sx, w_in)?;
                        let s_y = res(sy, h_in)?;
                        // svgelements swaps them here
                        height = Some(s_width);
                        width = Some(s_height);
                        let idx = new_obj(&mut doc, Obj::Svg(Vec::new()), &values);
                        if let Some(vb) = &vb {
                            if s_height == 0.0 || s_width == 0.0 {
                                return Ok(single_root(doc, idx));
                            }
                            let vt = match vb.transform(s_x, s_y, s_width, s_height) {
                                Ok(t) => t,
                                Err(_) => return Ok(single_root(doc, idx)),
                            };
                            let t = match values.get("transform") {
                                Some(t) => format!("{t} {vt}"),
                                None => vt,
                            };
                            values.insert("transform".into(), t.clone());
                            values.insert("viewport_transform".into(), t);
                            width = vb.width;
                            height = vb.height;
                        }
                        if context.is_none() {
                            stack.last_mut().unwrap().1 = values.clone();
                        }
                        if let Some(c) = context {
                            push_child(&mut doc, c, idx);
                        }
                        context = Some(idx);
                        created = Some(idx);
                    }
                    "g" => {
                        matrix(get(&values, "transform").unwrap_or("")).map_err(fatal)?;
                        let idx = new_obj(&mut doc, Obj::Group(Vec::new()), &values);
                        if let Some(c) = context {
                            push_child(&mut doc, c, idx);
                        }
                        context = Some(idx);
                        created = Some(idx);
                    }
                    "defs" => {
                        matrix(get(&values, "transform").unwrap_or("")).map_err(fatal)?;
                        let idx = new_obj(&mut doc, Obj::Group(Vec::new()), &values);
                        context = Some(idx);
                        created = Some(idx);
                    }
                    "clipPath" | "pattern" => {
                        let idx = new_obj(&mut doc, Obj::Hidden(Vec::new()), &values);
                        context = Some(idx);
                        created = Some(idx);
                    }
                    "use" => {
                        let q = |k: &str, d: &str| Length::parse(get(&values, k).unwrap_or(d)).value(Ctx::default());
                        let (ux, uy) = (q("x", "0"), q("y", "0"));
                        let nonzero = |q: &Option<Q>| match q {
                            Some(Q::F(v)) => *v != 0.0,
                            Some(Q::I(v)) => *v != 0,
                            // Length.__eq__(0) for a length with no pixel value: its amount is 0
                            Some(Q::L(l)) => l.amount != Some(0.0),
                            None => true,
                        };
                        let show = |q: &Option<Q>| match q {
                            Some(Q::F(v)) => py_repr(*v),
                            Some(Q::I(v)) => v.to_string(),
                            Some(Q::L(l)) => l.to_str(),
                            None => "None".into(),
                        };
                        if nonzero(&ux) || nonzero(&uy) {
                            let tr = match values.get("transform") {
                                Some(t) => format!("{} translate({}, {})", t, show(&ux), show(&uy)),
                                None => format!("translate({}, {})", show(&ux), show(&uy)),
                            };
                            values.insert("transform".into(), tr);
                        }
                        matrix(get(&values, "transform").unwrap_or("")).map_err(fatal)?;
                        for k in ["x", "y", "width", "height"] {
                            values.remove(k);
                        }
                        let idx = new_obj(&mut doc, Obj::Use(Vec::new()), &values);
                        if let Some(c) = context {
                            push_child(&mut doc, c, idx);
                        }
                        context = Some(idx);
                        use_depth += 1;
                        if let (Some(id), Some(_)) = (&attributes_id, doc.root) {
                            if use_depth == 1 {
                                doc.objects.push((id.clone(), Some(idx)));
                            }
                        }
                        created = Some(idx);
                    }
                    "path" | "circle" | "ellipse" | "line" | "polyline" | "polygon" | "rect" | "image" => {
                        let (w, h) = (width.unwrap_or(f64::NAN), height.unwrap_or(f64::NAN));
                        let built: Result<Option<Obj>, E> = match tag.as_str() {
                            "path" => match make_path(&values, w, h) {
                                Ok((o, err)) => {
                                    stop_after_append = err;
                                    Ok(Some(o))
                                }
                                Err(e) => Err(e),
                            },
                            "circle" => make_round(&values, w, h, true),
                            "ellipse" => make_round(&values, w, h, false),
                            "line" => make_line(&values, w, h).map(Some),
                            "polyline" => make_poly(&values, w, h, false),
                            "polygon" => make_poly(&values, w, h, true),
                            "rect" => make_rect(&values, w, h),
                            _ => check_colors(&values).map(|_| Some(Obj::Image)),
                        };
                        let obj = match built {
                            Ok(Some(o)) => o,
                            Ok(None) => continue,
                            Err(E::Value(_)) => continue,
                            Err(e) => return Err(e),
                        };
                        let idx = new_obj(&mut doc, obj, &values);
                        if let Some(c) = context {
                            push_child(&mut doc, c, idx);
                        }
                        if stop_after_append {
                            continue;
                        }
                        created = Some(idx);
                    }
                    "style" | "text" | "desc" | "title" | "tspan" => continue,
                    _ => {
                        let idx = new_obj(&mut doc, Obj::Element, &values);
                        if let Some(c) = context {
                            push_child(&mut doc, c, idx);
                        }
                        created = Some(idx);
                    }
                }
                let Some(s) = created else { continue };
                if doc.root.is_none() {
                    doc.root = Some(s);
                }
                let root_is_svg = matches!(doc.objs[doc.root.unwrap()], Obj::Svg(_));
                if root_is_svg {
                    if let Some(id) = &attributes_id {
                        if use_depth == 0 {
                            doc.objects.push((id.clone(), Some(s)));
                        }
                    }
                }
            }
            Ev::End(i, tag) => {
                let node = &nodes[i];
                if display_none(&values) {
                    let (c, v) = stack.pop().unwrap();
                    context = c;
                    values = v;
                    continue;
                }
                let mut s: Option<usize> = None;
                if matches!(tag.as_str(), "text" | "tspan" | "desc" | "title" | "style") {
                    let id = node.attrs.iter().rev().find(|(a, _)| a == "id").map(|(_, b)| b.clone());
                    if let (Some(id), Some(_)) = (id, doc.root) {
                        if use_depth == 0 {
                            doc.objects.push((id, None));
                        }
                    }
                }
                match tag.as_str() {
                    "text" | "tspan" => {
                        check_colors(&values).map_err(fatal)?;
                        let idx = new_obj(&mut doc, Obj::Text, &values);
                        if let Some(c) = context {
                            push_child(&mut doc, c, idx);
                        }
                        s = Some(idx);
                    }
                    "desc" | "title" => {
                        let idx = new_obj(&mut doc, if tag == "desc" { Obj::Desc } else { Obj::Title }, &values);
                        if let Some(c) = context {
                            push_child(&mut doc, c, idx);
                        }
                        s = Some(idx);
                    }
                    "style" => {
                        let text = node.text.clone().unwrap_or_default();
                        let text = re::css_comment().replace_all(&text, "").to_string();
                        for m in re::findall(re::css_style(), py_strip(&text)) {
                            let key = py_strip(&m[0]).to_string();
                            let value = py_strip(&m[1]).to_string();
                            for selector in key.split(',') {
                                let sel = py_strip(selector).to_string();
                                match styles.get_mut(&sel) {
                                    None => {
                                        styles.insert(sel, value.clone());
                                    }
                                    Some(existing) => {
                                        if !existing.ends_with(';') {
                                            existing.push(';');
                                        }
                                        existing.push_str(&value);
                                    }
                                }
                            }
                        }
                    }
                    "use" => use_depth -= 1,
                    _ => {}
                }
                if let Some(s) = s {
                    if doc.root.is_none() {
                        doc.root = Some(s);
                    }
                }
                let (c, v) = stack.pop().unwrap();
                context = c;
                values = v;
            }
        }
    }
    Ok(doc)
}

fn fatal(e: E) -> E {
    match e {
        E::Value(m) | E::Fatal(m) => E::Fatal(m),
    }
}

fn new_obj(doc: &mut Doc, o: Obj, values: &Values) -> usize {
    doc.objs.push(o);
    doc.ids.push(get(values, "id").map(String::from));
    doc.objs.len() - 1
}

fn push_child(doc: &mut Doc, parent: usize, child: usize) {
    match &mut doc.objs[parent] {
        Obj::Svg(k) | Obj::Group(k) | Obj::Use(k) | Obj::Hidden(k) => k.push(child),
        _ => {}
    }
}

/// What SVG.parse returns where it stops at an svg it cannot draw: that svg itself
fn single_root(mut doc: Doc, idx: usize) -> Doc {
    doc.root = Some(idx);
    doc
}

fn parse_pct_or_num(raw: Option<&str>, default: f64) -> f64 {
    let Some(s) = raw.map(str::trim) else { return default };
    if let Some(stripped) = s.strip_suffix('%') {
        stripped.trim().parse::<f64>().map(|v| v / 100.0).unwrap_or(default)
    } else {
        s.parse::<f64>().unwrap_or(default)
    }
}

fn node_attr<'a>(node: &'a XNode, key: &str) -> Option<&'a str> {
    node.attrs.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn extract_stops_for(nodes: &[XNode], defs: &HashMap<String, usize>, idx: usize, depth: usize) -> Vec<SvgGradientStop> {
    if depth > 6 {
        return Vec::new();
    }
    let node = &nodes[idx];
    let mut stops = Vec::new();
    for &cidx in &node.children {
        let child = &nodes[cidx];
        let ctag = child.tag.rsplit('}').next().unwrap_or(&child.tag);
        if ctag != "stop" {
            continue;
        }
        let offset = parse_pct_or_num(node_attr(child, "offset"), 0.0);
        let mut stop_color = node_attr(child, "stop-color").map(String::from);
        let mut stop_opacity = node_attr(child, "stop-opacity").and_then(|s| s.trim().parse::<f64>().ok());
        if let Some(style_str) = node_attr(child, "style") {
            for part in style_str.split(';') {
                if let Some((k, v)) = part.split_once(':') {
                    let kl = k.trim().to_ascii_lowercase();
                    let vv = v.trim();
                    if kl == "stop-color" && stop_color.is_none() {
                        stop_color = Some(vv.to_string());
                    } else if kl == "stop-opacity" && stop_opacity.is_none() {
                        stop_opacity = vv.parse::<f64>().ok();
                    }
                }
            }
        }
        let col_str = stop_color.as_deref().unwrap_or("#000000");
        if let Ok(c) = Color::parse(col_str) {
            let hexrgb = c.hexrgb().unwrap_or_else(|| "#000000".to_string());
            let base_op = c.opacity().unwrap_or(1.0);
            let op = (base_op * stop_opacity.unwrap_or(1.0)).clamp(0.0, 1.0);
            stops.push(SvgGradientStop { offset, hexrgb, opacity: op });
        }
    }
    if stops.is_empty() {
        let href = node_attr(node, "href")
            .or_else(|| node_attr(node, "xlink:href"))
            .or_else(|| node_attr(node, "{http://www.w3.org/1999/xlink}href"));
        if let Some(h) = href.and_then(|s| s.trim().strip_prefix('#')) {
            if let Some(&target) = defs.get(h) {
                return extract_stops_for(nodes, defs, target, depth + 1);
            }
        }
    }
    stops
}

fn extract_gradients(nodes: &[XNode], defs: &HashMap<String, usize>) -> Vec<SvgGradient> {
    let mut out = Vec::new();
    for (idx, node) in nodes.iter().enumerate() {
        let tag = node.tag.rsplit('}').next().unwrap_or(&node.tag);
        if tag == "pattern" {
            let Some(id) = node_attr(node, "id").map(String::from) else { continue };
            let mut img_href: Option<String> = None;
            for &cidx in &node.children {
                let child = &nodes[cidx];
                let ctag = child.tag.rsplit('}').next().unwrap_or(&child.tag);
                if ctag == "image" {
                    img_href = node_attr(child, "href")
                        .or_else(|| node_attr(child, "xlink:href"))
                        .or_else(|| node_attr(child, "{http://www.w3.org/1999/xlink}href"))
                        .map(String::from);
                    if img_href.is_some() {
                        break;
                    }
                }
            }
            if let Some(href) = img_href {
                out.push(SvgGradient {
                    id,
                    kind: "pattern_image".into(),
                    angle_deg: 0.0,
                    cx: 0.5,
                    cy: 0.5,
                    r: 0.5,
                    repeating: true,
                    stops: Vec::new(),
                    image_href: Some(href),
                });
            }
            continue;
        }
        if tag != "linearGradient" && tag != "radialGradient" {
            continue;
        }
        let Some(id) = node_attr(node, "id").map(String::from) else { continue };
        let stops = extract_stops_for(nodes, defs, idx, 0);
        if stops.is_empty() {
            continue;
        }
        let repeating = node_attr(node, "spreadMethod")
            .map(|s| s.eq_ignore_ascii_case("repeat"))
            .unwrap_or(false);
        if tag == "linearGradient" {
            let x1 = parse_pct_or_num(node_attr(node, "x1"), 0.0);
            let y1 = parse_pct_or_num(node_attr(node, "y1"), 0.0);
            let x2 = parse_pct_or_num(node_attr(node, "x2"), 1.0);
            let y2 = parse_pct_or_num(node_attr(node, "y2"), 0.0);
            let angle_deg = (x2 - x1).atan2(-(y2 - y1)).to_degrees().rem_euclid(360.0);
            out.push(SvgGradient {
                id,
                kind: "linear".into(),
                angle_deg,
                cx: 0.5,
                cy: 0.5,
                r: 0.5,
                repeating,
                stops,
                image_href: None,
            });
        } else {
            let cx = parse_pct_or_num(node_attr(node, "cx"), 0.5);
            let cy = parse_pct_or_num(node_attr(node, "cy"), 0.5);
            let r = parse_pct_or_num(node_attr(node, "r"), 0.5).max(1e-4);
            out.push(SvgGradient {
                id,
                kind: "radial".into(),
                angle_deg: 0.0,
                cx,
                cy,
                r,
                repeating,
                stops,
                image_href: None,
            });
        }
    }
    out
}

