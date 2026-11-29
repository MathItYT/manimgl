//! An SVG parser computing exactly what svgelements' SVG.parse does (with its defaults: reify,
//! 96 ppi, ignoring errors as it ignores them), for what manimlib reads of it, see
//! manimlib/mobject/svg/svg_parse.py. Laid out as usvg is, a tree read first and resolved
//! after, but every number is worked out in svgelements' order of operations, in f64.

pub mod bbox;
pub mod color;
mod color_names;
pub mod length;
pub mod matrix;
pub mod parse;
pub mod path;
pub mod py;
pub mod re;

/// What went wrong, as svgelements would have it: a ValueError, which it catches where it
/// builds a shape and carries on without it (or with what was parsed of a path before it),
/// or anything else, which ends the parse
#[derive(Debug)]
pub enum E {
    Value(String),
    Fatal(String),
}

impl From<String> for E {
    fn from(s: String) -> E {
        E::Value(s)
    }
}
