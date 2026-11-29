//! svgelements' Matrix and its transform parsing, operation for operation.

use super::length::{Ctx, Length, Q};
use super::py::{py_float, radians};
use super::re;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Default for Matrix {
    fn default() -> Self {
        Matrix { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: 0.0, f: 0.0 }
    }
}

impl Matrix {
    pub fn new(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) -> Self {
        Matrix { a, b, c, d, e, f }
    }

    /// Matrix.matrix_multiply(m, s), the zero and one terms included, which decide the sign
    /// of a zero
    pub fn multiply(m: &Matrix, s: &Matrix) -> Matrix {
        let r00 = s.a * m.a + s.c * m.b + s.e * 0.0;
        let r01 = s.a * m.c + s.c * m.d + s.e * 0.0;
        let r02 = s.a * m.e + s.c * m.f + s.e * 1.0;
        let r10 = s.b * m.a + s.d * m.b + s.f * 0.0;
        let r11 = s.b * m.c + s.d * m.d + s.f * 0.0;
        let r12 = s.b * m.e + s.d * m.f + s.f * 1.0;
        Matrix { a: r00, b: r10, c: r01, d: r11, e: r02, f: r12 }
    }

    /// self *= other
    pub fn post_cat(&mut self, other: &Matrix) {
        *self = Matrix::multiply(self, other);
    }

    pub fn pre_cat(&mut self, other: &Matrix) {
        *self = Matrix::multiply(other, self);
    }

    pub fn translate(tx: f64, ty: f64) -> Matrix {
        Matrix::new(1.0, 0.0, 0.0, 1.0, tx, ty)
    }

    pub fn scale(sx: f64, sy: f64) -> Matrix {
        Matrix::new(sx, 0.0, 0.0, sy, 0.0, 0.0)
    }

    pub fn rotate(angle: f64) -> Matrix {
        let ct = angle.cos();
        let st = angle.sin();
        Matrix::new(ct, st, -st, ct, 0.0, 0.0)
    }

    pub fn skew(angle_a: f64, angle_b: f64) -> Matrix {
        let aa = angle_a.tan();
        let bb = angle_b.tan();
        Matrix::new(1.0, bb, aa, 1.0, 0.0, 0.0)
    }

    pub fn pre_translate(&mut self, tx: f64, ty: f64) {
        self.pre_cat(&Matrix::translate(tx, ty));
    }

    pub fn pre_scale(&mut self, sx: f64, sy: f64, x: f64, y: f64) {
        if x == 0.0 && y == 0.0 {
            self.pre_cat(&Matrix::scale(sx, sy));
        } else {
            self.pre_translate(x, y);
            self.pre_scale(sx, sy, 0.0, 0.0);
            self.pre_translate(-x, -y);
        }
    }

    pub fn pre_rotate(&mut self, angle: f64, x: f64, y: f64) {
        if x == 0.0 && y == 0.0 {
            self.pre_cat(&Matrix::rotate(angle));
        } else {
            self.pre_translate(x, y);
            self.pre_rotate(angle, 0.0, 0.0);
            self.pre_translate(-x, -y);
        }
    }

    pub fn pre_skew(&mut self, a: f64, b: f64, x: f64, y: f64) {
        if x == 0.0 && y == 0.0 {
            self.pre_cat(&Matrix::skew(a, b));
        } else {
            self.pre_translate(x, y);
            self.pre_skew(a, b, 0.0, 0.0);
            self.pre_translate(-x, -y);
        }
    }

    pub fn post_translate(&mut self, tx: f64, ty: f64) {
        self.post_cat(&Matrix::translate(tx, ty));
    }

    /// post_rotate(angle, x, y)
    pub fn post_rotate(&mut self, angle: f64, x: f64, y: f64) {
        if x == 0.0 && y == 0.0 {
            self.post_cat(&Matrix::rotate(angle));
        } else {
            let mut m = Matrix::default();
            m.post_translate(-x, -y);
            m.post_cat(&Matrix::rotate(angle));
            m.post_translate(x, y);
            self.post_cat(&m);
        }
    }

    pub fn determinant(&self) -> f64 {
        self.a * self.d - self.c * self.b
    }

    pub fn is_identity(&self) -> bool {
        self.a == 1.0 && self.b == 0.0 && self.c == 0.0 && self.d == 1.0 && self.e == 0.0 && self.f == 0.0
    }

    pub fn inverse(&mut self) {
        let (m00, m01, m02, m10, m11, m12) = (self.a, self.c, self.e, self.b, self.d, self.f);
        let determinant = m00 * m11 - m01 * m10;
        let inv = 1.0 / determinant;
        self.a = m11 * inv;
        self.c = -m01 * inv;
        self.b = -m10 * inv;
        self.d = m00 * inv;
        self.e = (m01 * m12 - m02 * m11) * inv;
        self.f = (m10 * m02 - m00 * m12) * inv;
    }

    /// point_in_matrix_space
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (x * self.a + y * self.c + 1.0 * self.e, x * self.b + y * self.d + 1.0 * self.f)
    }

    /// Matrix(transform_str): parsed, then rendered with nothing known yet
    pub fn parse(transform: &str) -> Result<Matrix, String> {
        let mut m = Matrix::default();
        if transform.is_empty() {
            return Ok(m);
        }
        let lower = transform.to_lowercase();
        for sub in re::findall(re::transform_template(), &lower) {
            let name = sub[0].as_str();
            let params: Vec<String> = re::findall(re::transform_parameter(), &sub[1])
                .into_iter()
                .map(|p| format!("{}{}", p[0], p[1]))
                .collect();
            let length = |i: usize| -> Result<Option<f64>, String> {
                match params.get(i) {
                    None => Ok(None),
                    Some(p) => match Length::parse(p).value(Ctx::default()) {
                        Some(Q::F(v)) => Ok(Some(v)),
                        Some(Q::I(v)) => Ok(Some(v as f64)),
                        Some(Q::L(l)) => Err(format!("unsupported: length {} in a transform", l.to_str())),
                        None => Err("length of None".into()),
                    },
                }
            };
            let floats = || -> Result<Vec<f64>, String> { params.iter().map(|p| py_float(p)).collect() };
            match name {
                "matrix" => {
                    let v = floats()?;
                    match v.len() {
                        0 => m.pre_cat(&Matrix::default()),
                        n if n >= 6 => m.pre_cat(&Matrix::new(v[0], v[1], v[2], v[3], v[4], v[5])),
                        _ => return Err("TypeError/IndexError: matrix() needs six values".into()),
                    }
                }
                "translate" => {
                    let Some(x) = length(0)? else { continue };
                    match length(1)? {
                        Some(y) => m.pre_translate(x, y),
                        None => m.pre_translate(x, 0.0),
                    }
                }
                "translatex" => {
                    let x = length(0)?.ok_or("IndexError")?;
                    m.pre_translate(x, 0.0);
                }
                "translatey" => {
                    let y = length(0)?.ok_or("IndexError")?;
                    m.pre_translate(0.0, y);
                }
                "scale" => {
                    let v = floats()?;
                    match v.len() {
                        0 => m.pre_scale(1.0, 1.0, 0.0, 0.0),
                        1 => m.pre_scale(v[0], v[0], 0.0, 0.0),
                        2 => m.pre_scale(v[0], v[1], 0.0, 0.0),
                        3 => m.pre_scale(v[0], v[1], v[2], 0.0),
                        4 => m.pre_scale(v[0], v[1], v[2], v[3]),
                        _ => return Err("TypeError: scale() takes at most four values".into()),
                    }
                }
                "scalex" => {
                    let p = params.first().ok_or("IndexError")?;
                    m.pre_scale(py_float(p)?, 1.0, 0.0, 0.0);
                }
                "scaley" => {
                    let p = params.first().ok_or("IndexError")?;
                    m.pre_scale(1.0, py_float(p)?, 0.0, 0.0);
                }
                "rotate" => {
                    let angle = angle_parse(params.first().ok_or("IndexError")?)?;
                    let Some(x) = length(1)? else {
                        m.pre_rotate(angle, 0.0, 0.0);
                        continue;
                    };
                    match length(2)? {
                        Some(y) => m.pre_rotate(angle, x, y),
                        None => m.pre_rotate(angle, x, 0.0),
                    }
                }
                "skew" => {
                    let a = angle_parse(params.first().ok_or("IndexError")?)?;
                    let Some(b) = params.get(1) else { continue };
                    let b = angle_parse(b)?;
                    let Some(x) = length(2)? else {
                        m.pre_skew(a, b, 0.0, 0.0);
                        continue;
                    };
                    match length(3)? {
                        Some(y) => m.pre_skew(a, b, x, y),
                        None => m.pre_skew(a, b, x, 0.0),
                    }
                }
                "skewx" => {
                    let a = angle_parse(params.first().ok_or("IndexError")?)?;
                    let Some(x) = length(1)? else {
                        m.pre_skew(a, 0.0, 0.0, 0.0);
                        continue;
                    };
                    match length(2)? {
                        Some(y) => m.pre_skew(a, 0.0, x, y),
                        None => m.pre_skew(a, 0.0, x, 0.0),
                    }
                }
                "skewy" => {
                    let b = angle_parse(params.first().ok_or("IndexError")?)?;
                    let Some(x) = length(1)? else {
                        m.pre_skew(0.0, b, 0.0, 0.0);
                        continue;
                    };
                    match length(2)? {
                        Some(y) => m.pre_skew(0.0, b, x, y),
                        None => m.pre_skew(0.0, b, x, 0.0),
                    }
                }
                _ => {}
            }
        }
        Ok(m)
    }
}

/// Angle.parse, in radians
pub fn angle_parse(s: &str) -> Result<f64, String> {
    let s = s.to_lowercase();
    let deg = |d: f64| TAU * d / 360.0;
    if let Some(v) = s.strip_suffix("deg") {
        return Ok(deg(py_float(v)?));
    }
    if let Some(v) = s.strip_suffix("grad") {
        return Ok(TAU * py_float(v)? / 400.0);
    }
    if let Some(v) = s.strip_suffix("rad") {
        return Ok(py_float(v)?);
    }
    if let Some(v) = s.strip_suffix("turn") {
        return Ok(TAU * py_float(v)?);
    }
    if let Some(v) = s.strip_suffix('%') {
        return Ok(TAU * (py_float(v)? / 100.0));
    }
    Ok(deg(py_float(&s)?))
}

#[allow(dead_code)]
pub fn unused_radians(x: f64) -> f64 {
    radians(x)
}
