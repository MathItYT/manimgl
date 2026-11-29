//! svgelements' Color: a 32 bit RGBA value (held as Python's integer would, low bits), or
//! None for "none".

use super::color_names::NAMED;
use super::matrix::angle_parse;
use super::py::{py_float, py_int, py_int_hex, py_round};
use super::re;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color {
    pub value: Option<i64>,
}

fn crimp(v: f64) -> i64 {
    if v > 255.0 {
        255
    } else if v < 0.0 {
        0
    } else {
        v.trunc() as i64
    }
}

pub fn rgb_to_int(r: f64, g: f64, b: f64, opacity: f64) -> Result<i64, String> {
    let mut opacity = opacity;
    if opacity > 1.0 {
        opacity = 1.0;
    }
    if opacity < 0.0 {
        opacity = 0.0;
    }
    let r = crimp(r);
    let g = crimp(g);
    let b = crimp(b);
    let a = crimp(py_round(opacity * 255.0)?);
    Ok((r << 24) | (g << 16) | (b << 8) | a)
}

impl Color {
    /// Color(string)
    pub fn parse(s: &str) -> Result<Color, String> {
        if s == "none" {
            return Ok(Color { value: None });
        }
        if re::match_start(re::color_hex(), s).is_some() {
            return Ok(Color { value: Some(parse_hex(s)?) });
        }
        if let Some(g) = re::match_start(re::color_rgb(), s) {
            let r = py_int(g[0].as_deref().unwrap())?;
            let gg = py_int(g[1].as_deref().unwrap())?;
            let b = py_int(g[2].as_deref().unwrap())?;
            let opacity = match &g[3] {
                Some(o) => py_float(o)?,
                None => 1.0,
            };
            return Ok(Color { value: Some(rgb_to_int(r as f64, gg as f64, b as f64, opacity)?) });
        }
        if let Some(g) = re::match_start(re::color_rgb_percent(), s) {
            let ratio = 255.0 / 100.0;
            let r = py_round(py_float(g[0].as_deref().unwrap())? * ratio)?;
            let gg = py_round(py_float(g[1].as_deref().unwrap())? * ratio)?;
            let b = py_round(py_float(g[2].as_deref().unwrap())? * ratio)?;
            let opacity = match &g[3] {
                Some(o) => py_float(o)?,
                None => 1.0,
            };
            return Ok(Color { value: Some(rgb_to_int(r, gg, b, opacity)?) });
        }
        if let Some(g) = re::match_start(re::color_hsl(), s) {
            let h = angle_parse(g[0].as_deref().unwrap())? / TAU;
            let mut sat = py_float(g[1].as_deref().unwrap())? / 100.0;
            if sat > 1.0 {
                sat = 1.0;
            }
            if sat < 0.0 {
                sat = 0.0;
            }
            let mut l = py_float(g[2].as_deref().unwrap())? / 100.0;
            if l > 1.0 {
                l = 1.0;
            }
            if l < 0.0 {
                l = 0.0;
            }
            let opacity = match &g[3] {
                Some(o) => py_float(o)?,
                None => 1.0,
            };
            return Ok(Color { value: Some(hsl_to_int(h, sat, l, opacity)?) });
        }
        Ok(Color { value: Some(parse_lookup(s)?) })
    }

    pub fn alpha(&self) -> Option<i64> {
        self.value.map(|v| v & 0xFF)
    }

    /// The opacity setter: alpha from round(opacity * 255)
    pub fn set_opacity(&mut self, opacity: f64) -> Result<(), String> {
        let Some(v) = self.value else { return Err("ValueError".into()) };
        let a = crimp(py_round(opacity * 255.0)?);
        self.value = Some((v & !0xFF) | a);
        Ok(())
    }

    pub fn opacity(&self) -> Option<f64> {
        self.alpha().map(|a| a as f64 / 255.0)
    }

    pub fn hexrgb(&self) -> Option<String> {
        self.value.map(|v| format!("#{:02x}{:02x}{:02x}", (v >> 24) & 0xFF, (v >> 16) & 0xFF, (v >> 8) & 0xFF))
    }
}

fn parse_hex(s: &str) -> Result<i64, String> {
    let h = s.trim_start_matches('#');
    let chars: Vec<char> = h.chars().collect();
    Ok(match chars.len() {
        8 => py_int_hex(h),
        6 => py_int_hex(&format!("{h}FF")),
        4 => py_int_hex(&chars.iter().flat_map(|c| [*c, *c]).collect::<String>()),
        3 => py_int_hex(&format!("{0}{0}{1}{1}{2}{2}FF", chars[0], chars[1], chars[2])),
        _ => rgb_to_int(0.0, 0.0, 0.0, 1.0)?,
    })
}

fn parse_lookup(s: &str) -> Result<i64, String> {
    let v: String = s.replace(' ', "").to_lowercase();
    for (name, value) in NAMED {
        if *name == v {
            return Ok(*value);
        }
    }
    match py_int(&v) {
        Ok(i) => Ok(i),
        Err(_) => rgb_to_int(0.0, 0.0, 0.0, 1.0),
    }
}

fn hsl_to_int(h: f64, s: f64, l: f64, opacity: f64) -> Result<i64, String> {
    fn hue_2_rgb(v1: f64, v2: f64, vh: f64) -> f64 {
        let mut vh = vh;
        if vh < 0.0 {
            vh += 1.0;
        }
        if vh > 1.0 {
            vh -= 1.0;
        }
        if 6.0 * vh < 1.0 {
            return v1 + (v2 - v1) * 6.0 * vh;
        }
        if 2.0 * vh < 1.0 {
            return v2;
        }
        if 3.0 * vh < 2.0 {
            return v1 + (v2 - v1) * ((2.0 / 3.0) - vh) * 6.0;
        }
        v1
    }
    let (r, g, b);
    if s == 0.0 {
        r = 255.0 * l;
        g = 255.0 * l;
        b = 255.0 * l;
    } else {
        let v2 = if l < 0.5 { l * (1.0 + s) } else { (l + s) - (s * l) };
        let v1 = 2.0 * l - v2;
        r = 255.0 * hue_2_rgb(v1, v2, h + (1.0 / 3.0));
        g = 255.0 * hue_2_rgb(v1, v2, h);
        b = 255.0 * hue_2_rgb(v1, v2, h - (1.0 / 3.0));
    }
    rgb_to_int(r, g, b, opacity)
}
