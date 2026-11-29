//! svgelements' Length, lazily resolved lengths with units, and Viewbox.

use super::py::{length_str, py_float};
use super::re;

#[derive(Clone, Debug, PartialEq)]
pub struct Length {
    pub amount: Option<f64>,
    pub units: String,
}

/// A number, or a length not yet resolvable into one
#[derive(Clone, Debug, PartialEq)]
pub enum Q {
    F(f64),
    L(Length),
    /// A Python integer, which some defaults are and stay where nothing multiplies them
    I(i64),
}


/// What resolving a length against what is known comes to
#[derive(Clone, Copy, Default)]
pub struct Ctx {
    pub ppi: Option<f64>,
    pub relative: Option<f64>,
    pub viewbox: Option<(f64, f64)>,
}

impl Length {
    /// Length(s), from an attribute's string
    pub fn parse(s: &str) -> Self {
        for m in re::findall(re::length(), s) {
            if let Ok(a) = py_float(&m[0]) {
                return Length { amount: Some(a), units: m[1].clone() };
            }
        }
        Length { amount: Some(0.0), units: String::new() }
    }

    pub fn to_str(&self) -> String {
        match self.amount {
            None => "none".into(),
            Some(a) => format!("{}{}", length_str(a), self.units),
        }
    }

    /// float(self)
    fn as_float(&self) -> f64 {
        let a = self.amount.unwrap_or(f64::NAN);
        match self.units.as_str() {
            "pt" => a * 4.0 / 3.0,
            "pc" => a * 16.0,
            _ => a,
        }
    }

    /// .value(...): None for no amount, a number where it resolves, itself where not
    pub fn value(&self, ctx: Ctx) -> Option<Q> {
        let a = self.amount?;
        let unresolved = || Some(Q::L(self.clone()));
        Some(match self.units.as_str() {
            "%" => match ctx.relative {
                None => return unresolved(),
                Some(r) => Q::F(a / 100.0 * r),
            },
            "mm" => match ctx.ppi {
                None => return unresolved(),
                Some(p) => Q::F(a * p * 0.0393701),
            },
            "cm" => match ctx.ppi {
                None => return unresolved(),
                Some(p) => Q::F(a * p * 0.393701),
            },
            "in" => match ctx.ppi {
                None => return unresolved(),
                Some(p) => Q::F(a * p),
            },
            "px" | "" => Q::F(a),
            "pt" => Q::F(a * 4.0 / 3.0),
            "pc" => Q::F(a * 16.0),
            "em" | "ex" => return unresolved(),
            "vw" => match ctx.viewbox {
                None => return unresolved(),
                Some((w, _)) => Q::F(a * w / 100.0),
            },
            "vh" | "vmin" | "vmax" => match ctx.viewbox {
                // svgelements takes the height for all three, min and max of it alike
                None => return unresolved(),
                Some((_, h)) => Q::F(a * h / 100.0),
            },
            _ => Q::F(self.as_float()),
        })
    }
}

/// A Q kept unresolved until render resolves it against what is then known
pub fn resolve(q: Option<Q>, ctx: Ctx) -> Option<Q> {
    match q {
        Some(Q::L(l)) => l.value(ctx),
        other => other,
    }
}

#[derive(Clone, Debug, Default)]
pub struct Viewbox {
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub preserve_aspect_ratio: Option<String>,
}

impl Viewbox {
    pub fn parse(viewbox: &str, par: Option<&str>) -> Self {
        let dims: Vec<String> = re::findall(re::float(), viewbox).into_iter().map(|m| m[0].clone()).collect();
        let mut v = Viewbox { preserve_aspect_ratio: par.map(String::from), ..Default::default() };
        if dims.len() >= 4 {
            v.x = py_float(&dims[0]).ok();
            v.y = py_float(&dims[1]).ok();
            v.width = py_float(&dims[2]).ok();
            v.height = py_float(&dims[3]).ok();
        } else {
            // svgelements sets as many as there are before the IndexError stops it
            let set = [&mut v.x, &mut v.y, &mut v.width, &mut v.height];
            for (slot, d) in set.into_iter().zip(dims.iter()) {
                *slot = py_float(d).ok();
            }
        }
        v
    }

    /// Viewbox.viewbox_transform, as the transform string svgelements writes it
    pub fn transform(&self, e_x: f64, e_y: f64, e_width: f64, e_height: f64) -> Result<String, String> {
        let (vb_x, vb_y, vb_width, vb_height) = match (self.x, self.y, self.width, self.height) {
            (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
            _ => return Ok(String::new()),
        };
        let (align, meet_or_slice) = match &self.preserve_aspect_ratio {
            Some(aspect) => {
                let parts: Vec<&str> = aspect.split(' ').collect();
                (parts[0].to_string(), parts.get(1).map(|s| s.to_string()).unwrap_or("meet".into()))
            }
            None => ("xMidyMid".to_string(), "meet".to_string()),
        };
        if vb_width == 0.0 || vb_height == 0.0 {
            return Err("ZeroDivisionError".into());
        }
        let mut scale_x = e_width / vb_width;
        let mut scale_y = e_height / vb_height;
        if align != "none" && meet_or_slice == "meet" {
            let m = py_min(scale_x, scale_y);
            scale_x = m;
            scale_y = m;
        } else if align != "none" && meet_or_slice == "slice" {
            let m = py_max(scale_x, scale_y);
            scale_x = m;
            scale_y = m;
        }
        let mut translate_x = e_x - (vb_x * scale_x);
        let mut translate_y = e_y - (vb_y * scale_y);
        let align = align.to_lowercase();
        if align.contains("xmid") {
            translate_x += (e_width - vb_width * scale_x) / 2.0;
        }
        if align.contains("xmax") {
            translate_x += e_width - vb_width * scale_x;
        }
        if align.contains("ymid") {
            translate_y += (e_height - vb_height * scale_y) / 2.0;
        }
        if align.contains("ymax") {
            translate_y += e_height - vb_height * scale_y;
        }
        Ok(if translate_x == 0.0 && translate_y == 0.0 {
            if scale_x == 1.0 && scale_y == 1.0 {
                String::new()
            } else {
                format!("scale({}, {})", length_str(scale_x), length_str(scale_y))
            }
        } else if scale_x == 1.0 && scale_y == 1.0 {
            format!("translate({}, {})", length_str(translate_x), length_str(translate_y))
        } else {
            format!(
                "translate({}, {}) scale({}, {})",
                length_str(translate_x),
                length_str(translate_y),
                length_str(scale_x),
                length_str(scale_y)
            )
        })
    }
}

/// Python's min(a, b) and max(a, b): the first unless the second is strictly beyond it
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}
