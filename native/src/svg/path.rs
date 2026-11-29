//! svgelements' Path: its lexical parser over a path's d, the segments it builds and how
//! they connect, Arc's parameterization, reification under a matrix, and d() written back out.

use super::matrix::Matrix;
use super::py::{degrees, py_float, py_mod, radians};
use super::E;
use std::f64::consts::TAU;

/// The tolerance Point compares within
const ERROR: f64 = 1e-12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct P {
    pub x: f64,
    pub y: f64,
}

impl P {
    pub fn new(x: f64, y: f64) -> P {
        P { x, y }
    }
    /// Point.__eq__
    pub fn eq(&self, o: &P) -> bool {
        (self.x - o.x).abs() <= ERROR && (self.y - o.y).abs() <= ERROR
    }
    pub fn sub(&self, o: &P) -> P {
        P::new(self.x - o.x, self.y - o.y)
    }
    pub fn add(&self, o: &P) -> P {
        P::new(self.x + o.x, self.y + o.y)
    }
    /// p.reflected_across(q) = q + (q - p)
    pub fn reflected_across(&self, q: &P) -> P {
        q.add(&q.sub(self))
    }
    pub fn mul(&self, m: &Matrix) -> P {
        let (x, y) = m.apply(self.x, self.y);
        P::new(x, y)
    }
}

/// Point.distance(p1, p2)
pub fn distance(p1: &P, p2: &P) -> f64 {
    let mut dx = p1.x - p2.x;
    let mut dy = p1.y - p2.y;
    dx *= dx;
    dy *= dy;
    (dx + dy).sqrt()
}

/// Point.angle(p1, p2), and p1.angle_to(p2), which come to the same
pub fn angle(p1: &P, p2: &P) -> f64 {
    (p2.y - p1.y).atan2(p2.x - p1.x)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Move,
    Close,
    Line,
    Quad,
    Cubic,
    Arc,
}

#[derive(Clone, Copy, Debug)]
pub struct ArcG {
    pub center: P,
    pub prx: P,
    pub pry: P,
    pub sweep: f64,
    /// Whether the sweep is Python's integer zero, which a degenerate arc is given and which,
    /// unlike 0.0, negates to itself
    pub sweep_is_int: bool,
}

#[derive(Clone, Debug)]
pub struct Seg {
    pub kind: Kind,
    pub start: Option<P>,
    pub end: Option<P>,
    /// The control of a quadratic, the first of a cubic
    pub c1: Option<P>,
    pub c2: Option<P>,
    pub relative: bool,
    pub smooth: bool,
    pub arc: Option<ArcG>,
}

impl Seg {
    fn new(kind: Kind, start: Option<P>, end: Option<P>, relative: bool) -> Seg {
        Seg { kind, start, end, c1: None, c2: None, relative, smooth: true, arc: None }
    }

    /// segment *= matrix
    pub fn transform(&mut self, m: &Matrix) {
        for p in [&mut self.start, &mut self.c1, &mut self.c2, &mut self.end].into_iter().flatten() {
            *p = p.mul(m);
        }
        if let Some(a) = &mut self.arc {
            a.center = a.center.mul(m);
            a.prx = a.prx.mul(m);
            a.pry = a.pry.mul(m);
            if m.determinant() < 0.0 && !a.sweep_is_int {
                a.sweep = -a.sweep;
            }
        }
    }
}

/// A coordinate as the lexer hands it over: a pair, or the "z" of an inline close
#[derive(Clone, Copy)]
enum Coord {
    XY(f64, f64),
    Z,
}

pub struct Path {
    pub segs: Vec<Seg>,
}

impl Path {
    fn current_point(&self) -> Option<P> {
        self.segs.last().and_then(|s| s.end)
    }

    fn z_point(&self) -> Option<P> {
        let mut end_pos = None;
        for s in self.segs.iter().rev() {
            if s.kind == Kind::Move {
                end_pos = s.end;
                break;
            }
        }
        if end_pos.is_none() {
            end_pos = self.segs.first().and_then(|s| s.end);
        }
        end_pos
    }

    fn smooth_point(&self) -> Option<P> {
        let last = self.segs.last()?;
        let start_pos = self.current_point();
        match last.kind {
            Kind::Quad => Some(last.c1?.reflected_across(&start_pos?)),
            Kind::Cubic => Some(last.c2?.reflected_across(&start_pos?)),
            _ => start_pos,
        }
    }

    fn resolve(&self, c: Coord) -> Option<P> {
        match c {
            Coord::XY(x, y) => Some(P::new(x, y)),
            Coord::Z => self.z_point(),
        }
    }

    fn validate_connection(&mut self, index: isize) {
        if index < 0 || (index + 1) as usize >= self.segs.len() {
            return;
        }
        let i = index as usize;
        let first_end = self.segs[i].end;
        let second_start = self.segs[i + 1].start;
        match (first_end, second_start) {
            (Some(fe), None) => self.segs[i + 1].start = Some(fe),
            (None, Some(ss)) => self.segs[i].end = Some(ss),
            (Some(fe), Some(ss)) => {
                if !fe.eq(&ss) {
                    self.segs[i + 1].start = Some(fe);
                }
            }
            (None, None) => {}
        }
    }

    fn validate_close(&mut self, index: usize) {
        for i in (0..=index).rev() {
            if self.segs[i].kind == Kind::Move {
                self.segs[index].end = self.segs[i].end;
                return;
            }
        }
        self.segs[index].end = self.segs[0].end;
    }

    fn append(&mut self, seg: Seg) {
        let index = self.segs.len() as isize - 1;
        let is_close = seg.kind == Kind::Close;
        self.segs.push(seg);
        self.validate_connection(index);
        if is_close {
            self.validate_close((index + 1) as usize);
        }
    }

    fn move_to(&mut self, c: Coord, relative: bool) {
        let start = self.current_point();
        let end = self.resolve(c);
        self.append(Seg::new(Kind::Move, start, end, relative));
    }

    fn line(&mut self, c: Coord, relative: bool) {
        let start = self.current_point();
        let end = self.resolve(c);
        self.append(Seg::new(Kind::Line, start, end, relative));
    }

    fn vertical(&mut self, y: Option<f64>, relative: bool) -> Result<(), E> {
        let start = self.current_point().ok_or(E::Fatal("AttributeError: no current point".into()))?;
        let y = y.ok_or(E::Fatal("TypeError: vertical of None".into()))?;
        let end = if relative { P::new(start.x, start.y + y) } else { P::new(start.x, y) };
        self.append(Seg::new(Kind::Line, Some(start), Some(end), relative));
        Ok(())
    }

    fn horizontal(&mut self, x: Option<f64>, relative: bool) -> Result<(), E> {
        let start = self.current_point().ok_or(E::Fatal("AttributeError: no current point".into()))?;
        let x = x.ok_or(E::Fatal("TypeError: horizontal of None".into()))?;
        let end = if relative { P::new(start.x + x, start.y) } else { P::new(x, start.y) };
        self.append(Seg::new(Kind::Line, Some(start), Some(end), relative));
        Ok(())
    }

    fn smooth_quad(&mut self, c: Coord, relative: bool) {
        let start = self.current_point();
        let control = self.smooth_point();
        let end = self.resolve(c);
        let mut s = Seg::new(Kind::Quad, start, end, relative);
        s.c1 = control;
        s.smooth = true;
        self.append(s);
    }

    fn quad(&mut self, control: Coord, end: Coord, relative: bool) {
        let start = self.current_point();
        if let Coord::Z = control {
            let c = self.z_point();
            let mut s = Seg::new(Kind::Quad, start, c, relative);
            s.c1 = c;
            s.smooth = false;
            self.append(s);
            return;
        }
        let c = self.resolve(control);
        let e = self.resolve(end);
        let mut s = Seg::new(Kind::Quad, start, e, relative);
        s.c1 = c;
        s.smooth = false;
        self.append(s);
    }

    fn cubic_seg(start: Option<P>, c1: Option<P>, c2: Option<P>, end: Option<P>, relative: bool, smooth: bool) -> Seg {
        let mut s = Seg::new(Kind::Cubic, start, end, relative);
        s.c1 = c1;
        // svgelements keeps the second control only where there is a first
        s.c2 = if c1.is_some() { c2 } else { None };
        s.smooth = smooth;
        s
    }

    fn smooth_cubic(&mut self, c2: Coord, end: Coord, relative: bool) {
        let start = self.current_point();
        let c1 = self.smooth_point();
        if let Coord::Z = c2 {
            let z = self.z_point();
            self.append(Path::cubic_seg(start, c1, z, z, relative, true));
            return;
        }
        let c2 = self.resolve(c2);
        let e = self.resolve(end);
        self.append(Path::cubic_seg(start, c1, c2, e, relative, true));
    }

    fn cubic(&mut self, c1: Coord, c2: Coord, end: Coord, relative: bool) {
        let start = self.current_point();
        if let Coord::Z = c1 {
            let z = self.z_point();
            self.append(Path::cubic_seg(start, z, z, z, relative, true));
            return;
        }
        let c1 = self.resolve(c1);
        if let Coord::Z = c2 {
            let z = self.z_point();
            self.append(Path::cubic_seg(start, c1, z, z, relative, true));
            return;
        }
        let c2 = self.resolve(c2);
        let e = self.resolve(end);
        self.append(Path::cubic_seg(start, c1, c2, e, relative, false));
    }

    fn closed(&mut self, relative: bool) {
        let start = self.current_point();
        let end = self.z_point();
        self.append(Seg::new(Kind::Close, start, end, relative));
    }

    #[allow(clippy::too_many_arguments)]
    fn arc(&mut self, rx: Option<f64>, ry: Option<f64>, rotation: Option<f64>, large: Option<bool>, sweep: Option<bool>, end: Coord, relative: bool) -> Result<(), E> {
        let start = self.current_point();
        let none = || E::Fatal("TypeError: arc parameter of None".into());
        let mut rx = rx.ok_or_else(none)?;
        let mut ry = ry.ok_or_else(none)?;
        if rx < 0.0 {
            rx = rx.abs();
        }
        if ry < 0.0 {
            ry = ry.abs();
        }
        let end = self.resolve(end);
        let start = start.ok_or(E::Fatal("TypeError: arc from no point".into()))?;
        let end = end.ok_or(E::Fatal("TypeError: arc to no point".into()))?;
        let mut seg = Seg::new(Kind::Arc, Some(start), Some(end), relative);
        seg.arc = Some(svg_parameterize(start, rx, ry, rotation, large.unwrap_or(false), sweep.unwrap_or(false), end)?);
        self.append(seg);
        Ok(())
    }
}

fn div(a: f64, b: f64) -> Result<f64, E> {
    if b == 0.0 {
        return Err(E::Fatal("ZeroDivisionError: float division by zero".into()));
    }
    Ok(a / b)
}

fn checked(f: fn(f64) -> f64, x: f64) -> Result<f64, E> {
    if x.is_infinite() {
        return Err(E::Value("ValueError: math domain error".into()));
    }
    Ok(f(x))
}

/// Arc._svg_parameterize
fn svg_parameterize(start: P, rx: f64, ry: f64, rotation: Option<f64>, large_arc_flag: bool, sweep_flag: bool, end: P) -> Result<ArcG, E> {
    if start.eq(&end) || rx == 0.0 || ry == 0.0 {
        return Ok(ArcG { center: start, prx: start, pry: start, sweep: 0.0, sweep_is_int: true });
    }
    let rotation = rotation.ok_or(E::Fatal("TypeError: rotation of None".into()))?;
    let cosr = checked(f64::cos, radians(rotation))?;
    let sinr = checked(f64::sin, radians(rotation))?;
    let dx = (start.x - end.x) / 2.0;
    let dy = (start.y - end.y) / 2.0;
    let x1prim = cosr * dx + sinr * dy;
    let x1prim_sq = x1prim * x1prim;
    let y1prim = -sinr * dx + cosr * dy;
    let y1prim_sq = y1prim * y1prim;
    let (mut rx, mut ry) = (rx, ry);
    let mut rx_sq = rx * rx;
    let mut ry_sq = ry * ry;
    let radius_check = div(x1prim_sq, rx_sq)? + div(y1prim_sq, ry_sq)?;
    if radius_check > 1.0 {
        rx *= radius_check.sqrt();
        ry *= radius_check.sqrt();
        rx_sq = rx * rx;
        ry_sq = ry * ry;
    }
    let t1 = rx_sq * y1prim_sq;
    let t2 = ry_sq * x1prim_sq;
    let mut c = div(rx_sq * ry_sq - t1 - t2, t1 + t2)?.abs().sqrt();
    if large_arc_flag == sweep_flag {
        c = -c;
    }
    let cxprim = div(c * rx * y1prim, ry)?;
    let cyprim = div(-c * ry * x1prim, rx)?;
    let center = P::new(
        (cosr * cxprim - sinr * cyprim) + ((start.x + end.x) / 2.0),
        (sinr * cxprim + cosr * cyprim) + ((start.y + end.y) / 2.0),
    );
    let ux = div(x1prim - cxprim, rx)?;
    let uy = div(y1prim - cyprim, ry)?;
    let vx = div(-x1prim - cxprim, rx)?;
    let vy = div(-y1prim - cyprim, ry)?;
    let n = ((ux * ux + uy * uy) * (vx * vx + vy * vy)).sqrt();
    let p = ux * vx + uy * vy;
    let mut d = div(p, n)?;
    if d > 1.0 {
        d = 1.0;
    } else if d < -1.0 {
        d = -1.0;
    }
    let mut delta = degrees(d.acos());
    if (ux * vy - uy * vx) < 0.0 {
        delta = -delta;
    }
    delta = py_mod(delta, 360.0);
    if !sweep_flag {
        delta -= 360.0;
    }
    let mut rotate_matrix = Matrix::default();
    rotate_matrix.post_rotate(TAU * rotation / 360.0, center.x, center.y);
    let prx = P::new(center.x + rx, center.y).mul(&rotate_matrix);
    let pry = P::new(center.x, center.y + ry).mul(&rotate_matrix);
    Ok(ArcG { center, prx, pry, sweep: TAU * delta / 360.0, sweep_is_int: false })
}

impl ArcG {
    pub fn rx(&self) -> f64 {
        distance(&self.center, &self.prx)
    }
    pub fn ry(&self) -> f64 {
        distance(&self.center, &self.pry)
    }
    pub fn rotation(&self) -> f64 {
        angle(&self.center, &self.prx)
    }

    fn point_at_t(&self, t: f64) -> P {
        let rotation = self.rotation();
        let (a, b) = (self.rx(), self.ry());
        let (cx, cy) = (self.center.x, self.center.y);
        let (cos_rot, sin_rot) = (rotation.cos(), rotation.sin());
        let (cos_t, sin_t) = (t.cos(), t.sin());
        P::new(
            cx + a * cos_t * cos_rot - b * sin_t * sin_rot,
            cy + a * cos_t * sin_rot + b * sin_t * cos_rot,
        )
    }

    fn quadrant_t(&self, angle: f64) -> f64 {
        let (a, b) = (self.rx(), self.ry());
        let mut t = (a * angle.tan()).atan2(b);
        let tau_1_4 = TAU / 4.0;
        let tau_3_4 = 3.0 * tau_1_4;
        let m = py_mod(angle.abs(), TAU);
        if tau_3_4 >= m && m > tau_1_4 {
            t += TAU / 2.0;
        }
        t
    }

    fn point_at_angle(&self, angle: f64) -> P {
        let angle = angle - self.rotation();
        if self.rx() == self.ry() {
            return self.point_at_t(angle);
        }
        self.point_at_t(self.quadrant_t(angle))
    }

    fn t_at_point(&self, p: &P) -> f64 {
        let angle = angle(&self.center, p) - self.rotation();
        self.quadrant_t(angle)
    }

    /// get_start_t
    pub fn start_t(&self, start: &P) -> f64 {
        let start_angle = angle(&self.center, start);
        self.t_at_point(&self.point_at_angle(start_angle))
    }
}

// The lexical parser ---------------------------------------------------------------------

fn is_commawsp(b: u8) -> bool {
    matches!(b, b' ' | b',' | b'\t' | b'\n' | 0x0c | b'\r')
}

/// The end of PATTERN_FLOAT matched at pos, as Python's re takes it there
pub fn float_end(s: &[u8], pos: usize) -> Option<usize> {
    let mut p = pos;
    if p < s.len() && (s[p] == b'+' || s[p] == b'-') {
        p += 1;
    }
    let digits_from = |mut i: usize| {
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
        }
        i
    };
    let d1 = digits_from(p);
    let mantissa_end = if d1 < s.len() && s[d1] == b'.' && d1 + 1 < s.len() && s[d1 + 1].is_ascii_digit() {
        digits_from(d1 + 1)
    } else if d1 > p {
        d1
    } else {
        return None;
    };
    let mut end = mantissa_end;
    if end < s.len() && (s[end] == b'e' || s[end] == b'E') {
        let mut q = end + 1;
        if q < s.len() && (s[q] == b'+' || s[q] == b'-') {
            q += 1;
        }
        let qe = digits_from(q);
        if qe > q {
            end = qe;
        }
    }
    Some(end)
}

enum Num {
    Float(usize),
    Close,
    Skip(usize),
}

struct Lexer<'a> {
    s: &'a [u8],
    pos: usize,
    inline_close: bool,
}

impl<'a> Lexer<'a> {
    fn num_at(&self) -> Option<Num> {
        if let Some(e) = float_end(self.s, self.pos) {
            return Some(Num::Float(e));
        }
        let b = *self.s.get(self.pos)?;
        if b == b'z' || b == b'Z' {
            return Some(Num::Close);
        }
        let mut e = self.pos;
        while e < self.s.len() && is_commawsp(self.s[e]) {
            e += 1;
        }
        if e > self.pos {
            return Some(Num::Skip(e));
        }
        None
    }

    fn command(&mut self) -> Option<u8> {
        while self.pos < self.s.len() {
            let b = self.s[self.pos];
            if b"MmZzLlHhVvCcSsQqTtAa".contains(&b) {
                self.pos += 1;
                return Some(b);
            }
            if is_commawsp(b) {
                while self.pos < self.s.len() && is_commawsp(self.s[self.pos]) {
                    self.pos += 1;
                }
                continue;
            }
            return None;
        }
        None
    }

    fn more(&mut self) -> bool {
        while self.pos < self.s.len() {
            match self.num_at() {
                None => return false,
                Some(Num::Close) => {
                    self.inline_close = true;
                    return false;
                }
                Some(Num::Skip(e)) => self.pos = e,
                Some(Num::Float(_)) => return true,
            }
        }
        false
    }

    fn number(&mut self) -> Option<f64> {
        while self.pos < self.s.len() {
            match self.num_at() {
                None => return None,
                Some(Num::Close) => {
                    self.inline_close = true;
                    return None;
                }
                Some(Num::Skip(e)) => self.pos = e,
                Some(Num::Float(e)) => {
                    // What PATTERN_FLOAT matched is a plain decimal, which float() reads
                    // as Rust does
                    let text = std::str::from_utf8(&self.s[self.pos..e]).unwrap();
                    self.pos = e;
                    return Some(text.parse::<f64>().unwrap_or_else(|_| py_float(text).unwrap()));
                }
            }
        }
        None
    }

    fn flag(&mut self) -> Option<bool> {
        while self.pos < self.s.len() {
            let b = self.s[self.pos];
            if b == b'0' || b == b'1' {
                self.pos += 1;
                return Some(b == b'1');
            }
            if is_commawsp(b) {
                while self.pos < self.s.len() && is_commawsp(self.s[self.pos]) {
                    self.pos += 1;
                }
                continue;
            }
            return None;
        }
        None
    }

    fn coord(&mut self) -> Result<Option<(f64, f64)>, E> {
        let Some(x) = self.number() else { return Ok(None) };
        let Some(y) = self.number() else { return Err(E::Value("ValueError: coordinate without y".into())) };
        Ok(Some((x, y)))
    }

    fn rcoord(&mut self, path: &Path) -> Result<Option<(f64, f64)>, E> {
        let Some((x, y)) = self.coord()? else { return Ok(None) };
        Ok(Some(match path.current_point() {
            None => (x, y),
            Some(c) => (x + c.x, y + c.y),
        }))
    }

    /// A coordinate, or failing one the inline close seen in its place
    fn or_close(&self, c: Option<(f64, f64)>) -> Result<Coord, E> {
        match c {
            Some((x, y)) => Ok(Coord::XY(x, y)),
            None if self.inline_close => Ok(Coord::Z),
            None => Err(E::Value("ValueError: missing coordinate".into())),
        }
    }
}

/// Path.parse(d): the segments, and the ValueError that cut it short if one did, which
/// svgelements notes and keeps the segments parsed before it
pub fn parse_d(d: &str) -> Result<(Path, Option<String>), String> {
    let mut path = Path { segs: Vec::new() };
    match run_lexer(&mut path, d) {
        Ok(()) => Ok((path, None)),
        Err(E::Value(msg)) => Ok((path, Some(msg))),
        Err(E::Fatal(msg)) => Err(msg),
    }
}

fn run_lexer(path: &mut Path, d: &str) -> Result<(), E> {
    let mut lx = Lexer { s: d.as_bytes(), pos: 0, inline_close: false };
    loop {
        let Some(cmd) = lx.command() else { return Ok(()) };
        let rel = cmd.is_ascii_lowercase();
        match cmd {
            b'z' | b'Z' => {
                if lx.more() {
                    return Err(E::Value("ValueError: numbers after close".into()));
                }
                path.closed(rel);
                lx.inline_close = false;
                continue;
            }
            b'm' | b'M' => {
                if !lx.more() {
                    return Err(E::Value("ValueError: move without coordinates".into()));
                }
                let c = if rel { lx.rcoord(path)? } else { lx.coord()? };
                let c = c.map(|(x, y)| Coord::XY(x, y)).unwrap_or(Coord::XY(f64::NAN, f64::NAN));
                path.move_to(c, rel);
                while lx.more() {
                    let c = if rel { lx.rcoord(path)? } else { lx.coord()? };
                    let c = c.map(|(x, y)| Coord::XY(x, y)).unwrap_or(Coord::XY(f64::NAN, f64::NAN));
                    path.line(c, rel);
                }
            }
            b'l' | b'L' => loop {
                let c = if rel { lx.rcoord(path)? } else { lx.coord()? };
                let c = lx.or_close(c)?;
                path.line(c, rel);
                if !lx.more() {
                    break;
                }
            },
            b't' | b'T' => loop {
                let c = if rel { lx.rcoord(path)? } else { lx.coord()? };
                let c = lx.or_close(c)?;
                path.smooth_quad(c, rel);
                if !lx.more() {
                    break;
                }
            },
            b'h' | b'H' => loop {
                let v = lx.number();
                path.horizontal(v, rel)?;
                if !lx.more() {
                    break;
                }
            },
            b'v' => loop {
                let v = lx.number();
                path.vertical(v, true)?;
                if !lx.more() {
                    break;
                }
            },
            b'V' => {
                while lx.more() {
                    let v = lx.number();
                    path.vertical(v, false)?;
                }
            }
            b'c' | b'C' => loop {
                let a = if rel { lx.rcoord(path)? } else { lx.coord()? };
                let b = if rel { lx.rcoord(path)? } else { lx.coord()? };
                let c = if rel { lx.rcoord(path)? } else { lx.coord()? };
                let (a, b, c) = (lx.or_close(a)?, lx.or_close(b)?, lx.or_close(c)?);
                path.cubic(a, b, c, rel);
                if !lx.more() {
                    break;
                }
            },
            b'q' | b'Q' => loop {
                let a = if rel { lx.rcoord(path)? } else { lx.coord()? };
                let b = if rel { lx.rcoord(path)? } else { lx.coord()? };
                let (a, b) = (lx.or_close(a)?, lx.or_close(b)?);
                path.quad(a, b, rel);
                if !lx.more() {
                    break;
                }
            },
            b's' | b'S' => loop {
                let a = if rel { lx.rcoord(path)? } else { lx.coord()? };
                let b = if rel { lx.rcoord(path)? } else { lx.coord()? };
                let (a, b) = (lx.or_close(a)?, lx.or_close(b)?);
                path.smooth_cubic(a, b, rel);
                if !lx.more() {
                    break;
                }
            },
            b'a' | b'A' => {
                while lx.more() {
                    let rx = lx.number();
                    let ry = lx.number();
                    let rotation = lx.number();
                    let large = lx.flag();
                    let sweep = lx.flag();
                    let c = if rel { lx.rcoord(path)? } else { lx.coord()? };
                    if rel && sweep.is_none() {
                        return Err(E::Value("ValueError: arc without sweep flag".into()));
                    }
                    let c = lx.or_close(c)?;
                    path.arc(rx, ry, rotation, large, sweep, c, rel)?;
                }
            }
            _ => unreachable!(),
        }
    }
}

// Writing d back out ----------------------------------------------------------------------

fn is_smooth_from(seg: &Seg, previous: Option<&Seg>) -> bool {
    let eqo = |a: Option<P>, b: Option<P>| match (a, b) {
        (Some(a), Some(b)) => a.eq(&b),
        _ => false,
    };
    let subo = |a: Option<P>, b: Option<P>| match (a, b) {
        (Some(a), Some(b)) => Some(a.sub(&b)),
        _ => None,
    };
    match seg.kind {
        Kind::Quad => match previous {
            Some(prev) if prev.kind == Kind::Quad => {
                eqo(seg.start, prev.end) && eqo(subo(seg.c1, seg.start), subo(prev.end, prev.c1))
            }
            _ => eqo(seg.c1, seg.start),
        },
        Kind::Cubic => match previous {
            Some(prev) if prev.kind == Kind::Cubic => {
                eqo(seg.start, prev.end) && eqo(subo(seg.c1, seg.start), subo(prev.end, prev.c2))
            }
            _ => eqo(seg.c1, seg.start),
        },
        _ => false,
    }
}

struct Out {
    s: String,
    scratch: String,
}

impl Out {
    fn point(&mut self, p: Option<P>) -> Result<(), String> {
        let p = p.ok_or_else(|| "TypeError: point of None".to_string())?;
        super::py::push_point_str(&mut self.s, p.x, &mut self.scratch);
        self.s.push(',');
        super::py::push_point_str(&mut self.s, p.y, &mut self.scratch);
        Ok(())
    }

    fn rel(&mut self, p: Option<P>, cp: Option<P>) -> Result<(), String> {
        match (p, cp) {
            (Some(p), Some(c)) => self.point(Some(p.sub(&c))),
            _ => Err("TypeError: point of None".into()),
        }
    }

    /// The point, absolute or relative to cp
    fn at(&mut self, absolute: bool, p: Option<P>, cp: Option<P>) -> Result<(), String> {
        if absolute { self.point(p) } else { self.rel(p, cp) }
    }
}

/// Path.d(): svg_d of a copy of the segments reified under the path's transform, which
/// after the parse is the identity, and still turns an infinity beside a zero into NaN
pub fn svg_d(segs: &[Seg]) -> Result<String, String> {
    let identity = Matrix::default();
    let copy: Vec<Seg> = segs
        .iter()
        .map(|s| {
            let mut s = s.clone();
            s.transform(&identity);
            s
        })
        .collect();
    svg_d_raw(&copy)
}

/// Path.svg_d(segments), with each segment's own relative and smooth
fn svg_d_raw(segs: &[Seg]) -> Result<String, String> {
    let mut o = Out { s: String::with_capacity(segs.len() * 32), scratch: String::with_capacity(32) };
    let mut previous: Option<&Seg> = None;
    let mut cp: Option<P> = Some(P::new(0.0, 0.0));
    for (i, seg) in segs.iter().enumerate() {
        if i > 0 {
            o.s.push(' ');
        }
        let abs = !seg.relative;
        match seg.kind {
            Kind::Move => {
                o.s.push_str(if abs { "M " } else { "m " });
                o.at(abs, seg.end, cp)?;
            }
            Kind::Line => {
                o.s.push_str(if abs { "L " } else { "l " });
                o.at(abs, seg.end, cp)?;
            }
            Kind::Close => o.s.push(if abs { 'Z' } else { 'z' }),
            Kind::Arc => {
                let a = seg.arc.unwrap();
                let rot = a.rotation() * 360.0 / TAU;
                let large = (a.sweep.abs() > TAU / 2.0) as i32;
                let sweep = (a.sweep >= 0.0) as i32;
                o.s.push_str(if abs { "A " } else { "a " });
                o.s.push_str(&format!(
                    "{},{} {} {},{} ",
                    super::py::fmt_g_upper(a.rx(), 6),
                    super::py::fmt_g_upper(a.ry(), 6),
                    super::py::fmt_g_upper(rot, 6),
                    large,
                    sweep
                ));
                o.at(abs, seg.end, cp)?;
            }
            Kind::Quad | Kind::Cubic => {
                let smooth = seg.smooth && is_smooth_from(seg, previous);
                let quad = seg.kind == Kind::Quad;
                let letter = match (quad, smooth) {
                    (true, true) => 'T',
                    (true, false) => 'Q',
                    (false, true) => 'S',
                    (false, false) => 'C',
                };
                o.s.push(if abs { letter } else { letter.to_ascii_lowercase() });
                o.s.push(' ');
                match (quad, smooth) {
                    (true, true) => o.at(abs, seg.end, cp)?,
                    (true, false) | (false, true) => {
                        o.at(abs, if quad { seg.c1 } else { seg.c2 }, cp)?;
                        o.s.push(' ');
                        o.at(abs, seg.end, cp)?;
                    }
                    (false, false) => {
                        o.at(abs, seg.c1, cp)?;
                        o.s.push(' ');
                        o.at(abs, seg.c2, cp)?;
                        o.s.push(' ');
                        o.at(abs, seg.end, cp)?;
                    }
                }
            }
        }
        previous = Some(seg);
        cp = seg.end;
    }
    Ok(o.s)
}
