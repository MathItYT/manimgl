//! svgelements' regular expressions, as written there, and Python's findall over them.
//! fancy_regex backtracks in the order Python's re does, lookahead included.

use fancy_regex::Regex;
use std::sync::OnceLock;

pub const PATTERN_WS: &str = r"[\s\t\n]*";
pub const PATTERN_COMMA: &str = r"(?:\s*,\s*|\s+|(?=-))";
pub const PATTERN_FLOAT: &str = r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?";
const PATTERN_LENGTH_UNITS: &str = "cm|mm|Q|in|pt|pc|px|em|cx|ch|rem|vw|vh|vmin|vmax";
const PATTERN_ANGLE_UNITS: &str = "deg|grad|rad|turn";
const PATTERN_PERCENT: &str = "%";
const PATTERN_TRANSFORM: &str =
    "matrix|translate|translatex|translatey|scale|scalex|scaley|rotate|skew|skewx|skewy";

macro_rules! lazy_re {
    ($name:ident, $pat:expr) => {
        pub fn $name() -> &'static Regex {
            static R: OnceLock<Regex> = OnceLock::new();
            R.get_or_init(|| Regex::new(&$pat).unwrap())
        }
    };
}

lazy_re!(float, PATTERN_FLOAT.to_string());
lazy_re!(coord_pair, format!("({PATTERN_FLOAT}){PATTERN_COMMA}({PATTERN_FLOAT})"));
lazy_re!(
    transform_template,
    format!(r"(?u)({PATTERN_TRANSFORM}){PATTERN_WS}\(([^)]+)\)")
);
lazy_re!(
    transform_parameter,
    format!(
        "({PATTERN_FLOAT}){PATTERN_WS}({PATTERN_LENGTH_UNITS}|{PATTERN_ANGLE_UNITS}|{PATTERN_PERCENT})?"
    )
);
lazy_re!(color_hex, r"^#?([0-9A-Fa-f]{3,8})$".to_string());
lazy_re!(
    color_rgb,
    format!(
        r"^rgba?\(\s*({f})\s*,\s*({f})\s*,\s*({f})\s*(?:,\s*({f})\s*)?\)",
        f = PATTERN_FLOAT
    )
);
lazy_re!(
    color_rgb_percent,
    format!(
        r"^rgba?\(\s*({f})%\s*,\s*({f})%\s*,\s*({f})%\s*(?:,\s*({f})\s*)?\)",
        f = PATTERN_FLOAT
    )
);
lazy_re!(
    color_hsl,
    format!(
        r"^hsla?\(\s*({f})\s*,\s*({f})%\s*,\s*({f})%\s*(?:,\s*({f})\s*)?\)",
        f = PATTERN_FLOAT
    )
);
lazy_re!(length, format!("({PATTERN_FLOAT})([A-Za-z%]*)"));
lazy_re!(css_comment, r"(?m)\/\*[\s\S]*?\*\/|\/\/.*$".to_string());
lazy_re!(css_style, r"([^{]+)\s*\{\s*([^}]+)\s*\}".to_string());

/// re.findall: every non-overlapping match, left to right, as its groups (or the whole
/// match where there are none), unmatched groups as empty strings
pub fn findall(re: &Regex, s: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos <= s.len() {
        let caps = match re.captures_from_pos(s, pos) {
            Ok(Some(c)) => c,
            _ => break,
        };
        let whole = caps.get(0).unwrap();
        let groups: Vec<String> = if caps.len() == 1 {
            vec![whole.as_str().to_string()]
        } else {
            (1..caps.len())
                .map(|i| caps.get(i).map(|m| m.as_str().to_string()).unwrap_or_default())
                .collect()
        };
        out.push(groups);
        pos = if whole.end() == whole.start() {
            // An empty match: step past it
            match s[whole.end()..].chars().next() {
                Some(c) => whole.end() + c.len_utf8(),
                None => break,
            }
        } else {
            whole.end()
        };
    }
    out
}

/// re.match at the start: the groups, None for those that took no part
pub fn match_start(re: &Regex, s: &str) -> Option<Vec<Option<String>>> {
    let caps = re.captures(s).ok()??;
    if caps.get(0)?.start() != 0 {
        return None;
    }
    Some((1..caps.len()).map(|i| caps.get(i).map(|m| m.as_str().to_string())).collect())
}
