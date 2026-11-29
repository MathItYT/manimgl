//! What Python does with numbers, where svgelements leans on it: float() and int() of a string,
//! round(), the % of two floats, math.hypot, and the printf-style formats it writes numbers
//! back out with. Each is CPython's behaviour, held against CPython itself by the tests.

/// Python's str.strip(), on the whitespace Python counts
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// Removes the underscores Python allows between digits, or None where one is misplaced
fn without_underscores(s: &str, is_digit: impl Fn(char) -> bool) -> Option<String> {
    if !s.contains('_') {
        return Some(s.to_string());
    }
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == '_' {
            let before = i > 0 && is_digit(chars[i - 1]);
            let after = i + 1 < chars.len() && is_digit(chars[i + 1]);
            if !(before && after) {
                return None;
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

/// float(s)
pub fn py_float(s: &str) -> Result<f64, String> {
    let t = py_strip(s);
    let err = || format!("could not convert string to float: {s:?}");
    let t = without_underscores(t, |c| c.is_ascii_digit()).ok_or_else(err)?;
    let lower = t.to_ascii_lowercase();
    let (sign, body) = match lower.strip_prefix('-') {
        Some(rest) => (-1.0, rest),
        None => (1.0, lower.strip_prefix('+').unwrap_or(&lower)),
    };
    match body {
        "inf" | "infinity" => return Ok(sign * f64::INFINITY),
        "nan" => return Ok(f64::NAN.copysign(sign)),
        _ => {}
    }
    // A decimal literal: digits, at most one point, and an exponent, nothing else
    let bytes = body.as_bytes();
    let mut i = 0;
    let mut digits = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return Err(err());
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return Err(err());
        }
    }
    if i != bytes.len() {
        return Err(err());
    }
    let v: f64 = body.parse().map_err(|_| err())?;
    Ok(sign * v)
}

/// int(s), as the low 64 bits of Python's unbounded integer, which is all a color keeps
pub fn py_int(s: &str) -> Result<i64, String> {
    let t = py_strip(s);
    let err = || format!("invalid literal for int() with base 10: {s:?}");
    let t = without_underscores(t, |c| c.is_ascii_digit()).ok_or_else(err)?;
    let (neg, body) = match t.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, t.strip_prefix('+').unwrap_or(&t)),
    };
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
        return Err(err());
    }
    let mut v: u64 = 0;
    for b in body.bytes() {
        v = v.wrapping_mul(10).wrapping_add((b - b'0') as u64);
    }
    let v = v as i64;
    Ok(if neg { v.wrapping_neg() } else { v })
}

/// int(s, 16) for a string of hex digits, low 64 bits
pub fn py_int_hex(s: &str) -> i64 {
    let mut v: u64 = 0;
    for c in s.chars() {
        v = v.wrapping_mul(16).wrapping_add(c.to_digit(16).unwrap_or(0) as u64);
    }
    v as i64
}

/// round(x) for a float, an integer, half to even; None where Python raises
pub fn py_round(x: f64) -> Result<f64, String> {
    if x.is_nan() {
        return Err("cannot convert float NaN to integer".into());
    }
    if x.is_infinite() {
        return Err("cannot convert float infinity to integer".into());
    }
    Ok(x.round_ties_even())
}

/// a % b for floats
pub fn py_mod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m + b
        } else {
            m
        }
    } else {
        0.0f64.copysign(b)
    }
}

/// math.radians and math.degrees
pub fn radians(x: f64) -> f64 {
    x * (std::f64::consts::PI / 180.0)
}
pub fn degrees(x: f64) -> f64 {
    x * (180.0 / std::f64::consts::PI)
}

/// math.hypot of two values, CPython's vector_norm: scaled, squared and summed exactly in
/// two-part arithmetic, then corrected
pub fn hypot(x: f64, y: f64) -> f64 {
    let v = [x.abs(), y.abs()];
    let found_nan = v[0].is_nan() || v[1].is_nan();
    let mut max = 0.0f64;
    for &c in &v {
        if c > max {
            max = c;
        }
    }
    vector_norm(&v, max, found_nan)
}

fn dl_mul(x: f64, y: f64) -> (f64, f64) {
    let z = x * y;
    (z, x.mul_add(y, -z))
}

fn dl_fast_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let z = x - a;
    (x, b - z)
}

fn vector_norm(vec: &[f64], max: f64, found_nan: bool) -> f64 {
    if max.is_infinite() {
        return max;
    }
    if found_nan {
        return f64::NAN;
    }
    if max == 0.0 || vec.len() <= 1 {
        return max;
    }
    let max_e = frexp_exp(max);
    if max_e < -1023 {
        let scaled: Vec<f64> = vec.iter().map(|v| v / f64::MIN_POSITIVE).collect();
        return f64::MIN_POSITIVE * vector_norm(&scaled, max / f64::MIN_POSITIVE, found_nan);
    }
    let scale = ldexp1(-max_e);
    let (mut csum, mut frac1, mut frac2) = (1.0f64, 0.0f64, 0.0f64);
    for &v in vec {
        let x = v * scale;
        let pr = dl_mul(x, x);
        let sm = dl_fast_sum(csum, pr.0);
        csum = sm.0;
        frac1 += pr.1;
        frac2 += sm.1;
    }
    let mut h = (csum - 1.0 + (frac1 + frac2)).sqrt();
    let pr = dl_mul(-h, h);
    let sm = dl_fast_sum(csum, pr.0);
    csum = sm.0;
    frac1 += pr.1;
    frac2 += sm.1;
    let x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    h / scale
}

/// The exponent frexp gives: x = m * 2**e with 0.5 <= |m| < 1
fn frexp_exp(x: f64) -> i32 {
    if x == 0.0 || !x.is_finite() {
        return 0;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        // Subnormal: normalize first
        let (m, e) = (x * 2f64.powi(64), -64);
        let bits = m.to_bits();
        return ((bits >> 52) & 0x7ff) as i32 - 1022 + e;
    }
    exp - 1022
}

/// ldexp(1.0, e)
fn ldexp1(e: i32) -> f64 {
    if e > 1023 {
        2f64.powi(1023) * 2f64.powi(e - 1023)
    } else if e < -1022 {
        2f64.powi(-1022) * 2f64.powi(e + 1022)
    } else {
        f64::from_bits(((e + 1023) as u64) << 52)
    }
}

/// "%.{prec}f" % x
pub fn fmt_f(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    format!("{:.*}", prec, x)
}

/// Length.str for a number: "%.12f", then trailing zeros and point dropped
pub fn length_str(x: f64) -> String {
    let mut s = fmt_f(x, 12);
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

/// "%.{prec}G" % x (and "%G", prec 6): printf's general format, upper case
pub fn fmt_g_upper(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "NAN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "INF".into() } else { "-INF".into() };
    }
    let p = if prec == 0 { 1 } else { prec };
    // The value rounded to p significant digits, and its exponent after rounding
    let e_form = format!("{:.*e}", p - 1, x);
    let (mantissa, exp) = e_form.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let sign = if negative { "-" } else { "" };
    if exp < -4 || exp >= p as i32 {
        // Exponential, with trailing zeros of the mantissa dropped
        let mut m = String::new();
        m.push_str(&digits[..1]);
        let rest = digits[1..].trim_end_matches('0');
        if !rest.is_empty() {
            m.push('.');
            m.push_str(rest);
        }
        let esign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{m}E{esign}{:02}", exp.abs())
    } else {
        // Fixed, with p - 1 - exp decimals, trailing zeros dropped
        let decimals = (p as i32 - 1 - exp) as usize;
        let mut s = format!("{:.*}", decimals, x.abs());
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        format!("{sign}{s}")
    }
}

/// The significant digits and decimal exponent of x rounded to p significant digits, half to
/// even on its exact value. Taken from the shortest digits that read back as x, which round
/// the same way unless they end exactly halfway, when the exact value decides.
fn round_digits(x: f64, p: usize) -> (String, i32) {
    let shortest = format!("{:e}", x.abs());
    let (m, e) = shortest.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    let digits: Vec<u8> = m.bytes().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() <= p {
        let mut d = String::from_utf8(digits).unwrap();
        while d.len() < p {
            d.push('0');
        }
        return (d, e);
    }
    let tail = &digits[p..];
    if tail[0] == b'5' && tail[1..].iter().all(|&c| c == b'0') {
        let exact = format!("{:.*e}", p - 1, x.abs());
        let (m, e) = exact.split_once('e').unwrap();
        return (m.chars().filter(|c| c.is_ascii_digit()).collect(), e.parse().unwrap());
    }
    let mut head: Vec<u8> = digits[..p].to_vec();
    let mut exp = e;
    if tail[0] >= b'5' {
        let mut i = p;
        loop {
            if i == 0 {
                head.insert(0, b'1');
                head.pop();
                exp += 1;
                break;
            }
            i -= 1;
            if head[i] == b'9' {
                head[i] = b'0';
            } else {
                head[i] += 1;
                break;
            }
        }
    }
    (String::from_utf8(head).unwrap(), exp)
}

/// "%.{prec}G" % x by way of round_digits
fn fmt_g_fast(x: f64, prec: usize) -> String {
    if !x.is_finite() || x == 0.0 {
        return fmt_g_upper(x, prec);
    }
    let p = if prec == 0 { 1 } else { prec };
    let (digits, exp) = round_digits(x, p);
    let sign = if x < 0.0 { "-" } else { "" };
    let trimmed = digits.trim_end_matches('0');
    let trimmed = if trimmed.is_empty() { "0" } else { trimmed };
    if exp < -4 || exp >= p as i32 {
        let mut m = trimmed[..1].to_string();
        if trimmed.len() > 1 {
            m.push('.');
            m.push_str(&trimmed[1..]);
        }
        let esign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{m}E{esign}{:02}", exp.abs())
    } else if exp < 0 {
        format!("{sign}0.{}{}", "0".repeat((-exp - 1) as usize), trimmed)
    } else {
        let int_len = exp as usize + 1;
        if trimmed.len() <= int_len {
            format!("{sign}{}{}", trimmed, "0".repeat(int_len - trimmed.len()))
        } else {
            format!("{sign}{}.{}", &trimmed[..int_len], &trimmed[int_len..])
        }
    }
}

/// str() of a Point coordinate: "%.12G", then, where there is a point anywhere in it,
/// trailing zeros and point dropped (which svgelements does even after an exponent)
pub fn point_str(x: f64) -> String {
    let mut s = fmt_g_fast(x, 12);
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

/// point_str(x), appended to out, with scratch for the shortest digits: what d() writes for
/// every coordinate, without a string made for each
pub fn push_point_str(out: &mut String, x: f64, scratch: &mut String) {
    use std::fmt::Write;
    if !x.is_finite() || x == 0.0 {
        out.push_str(&point_str(x));
        return;
    }
    const P: usize = 12;
    scratch.clear();
    let _ = write!(scratch, "{:e}", x.abs());
    let (m, e) = scratch.split_once('e').unwrap();
    let mut exp: i32 = e.parse().unwrap();
    let mut digits = [0u8; 24];
    let mut n = 0;
    for c in m.bytes() {
        if c.is_ascii_digit() && n < 24 {
            digits[n] = c;
            n += 1;
        }
    }
    if n > P {
        let tail = &digits[P..n];
        if tail[0] == b'5' && tail[1..].iter().all(|&c| c == b'0') {
            out.push_str(&point_str(x));
            return;
        }
        if tail[0] >= b'5' {
            let mut i = P;
            loop {
                if i == 0 {
                    digits.copy_within(0..P - 1, 1);
                    digits[0] = b'1';
                    exp += 1;
                    break;
                }
                i -= 1;
                if digits[i] == b'9' {
                    digits[i] = b'0';
                } else {
                    digits[i] += 1;
                    break;
                }
            }
        }
        n = P;
    }
    // Significant digits without trailing zeros
    while n > 1 && digits[n - 1] == b'0' {
        n -= 1;
    }
    let d = std::str::from_utf8(&digits[..n]).unwrap();
    if x < 0.0 {
        out.push('-');
    }
    if exp < -4 || exp >= P as i32 {
        out.push_str(&d[..1]);
        if n > 1 {
            out.push('.');
            out.push_str(&d[1..]);
        }
        out.push('E');
        out.push(if exp < 0 { '-' } else { '+' });
        let a = exp.unsigned_abs();
        if a < 10 {
            out.push('0');
        }
        let _ = write!(out, "{a}");
        // svgelements strips zeros off the end even after an exponent, where there is a point
        if n > 1 {
            while out.ends_with('0') {
                out.pop();
            }
            if out.ends_with('.') {
                out.pop();
            }
        }
    } else if exp < 0 {
        out.push_str("0.");
        for _ in 0..(-exp - 1) {
            out.push('0');
        }
        out.push_str(d);
    } else {
        let int_len = exp as usize + 1;
        if n <= int_len {
            out.push_str(d);
            for _ in 0..(int_len - n) {
                out.push('0');
            }
        } else {
            out.push_str(&d[..int_len]);
            out.push('.');
            out.push_str(&d[int_len..]);
        }
    }
}

/// repr() of a float: the shortest digits that read back the same, written fixed where the
/// exponent is from -4 to 15 and in scientific notation otherwise
pub fn py_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // The fewest significant digits that read back the same, then the value correctly
    // rounded to that many, half to even, which is the one of them Python writes
    let shortest = format!("{:e}", x.abs());
    let n = shortest.split_once('e').unwrap().0.chars().filter(|c| c.is_ascii_digit()).count();
    let e_form = format!("{:.*e}", n - 1, x.abs());
    let (mantissa, exp) = e_form.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let digits = digits.trim_end_matches('0').to_string();
    let digits = if digits.is_empty() { "0".to_string() } else { digits };
    let sign = if x < 0.0 { "-" } else { "" };
    if exp < -4 || exp >= 16 {
        let mut m = digits[..1].to_string();
        if digits.len() > 1 {
            m.push('.');
            m.push_str(&digits[1..]);
        }
        let esign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{m}e{esign}{:02}", exp.abs())
    } else if exp < 0 {
        format!("{sign}0.{}{}", "0".repeat((-exp - 1) as usize), digits)
    } else {
        let int_len = exp as usize + 1;
        if digits.len() <= int_len {
            format!("{sign}{}{}.0", digits, "0".repeat(int_len - digits.len()))
        } else {
            format!("{sign}{}.{}", &digits[..int_len], &digits[int_len..])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn g_formats() {
        assert_eq!(fmt_g_upper(0.0001, 12), "0.0001");
        assert_eq!(fmt_g_upper(0.00001, 12), "1E-05");
        assert_eq!(fmt_g_upper(1e12, 12), "1E+12");
        assert_eq!(fmt_g_upper(123456789012.0, 12), "123456789012");
        assert_eq!(fmt_g_upper(-0.0, 12), "-0");
        assert_eq!(point_str(1.00000000001e20), "1.00000000001E+2");
    }
}
