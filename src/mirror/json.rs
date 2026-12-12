//! The JSON the mirror's commands are written in: a value tree and its writer, without a
//! serialisation framework (the engine has none). Non-finite numbers are written as `1e999` and
//! `-1e999`, which `JSON.parse` reads as ±Infinity; NaN as `null`.

use glam::{Vec2, Vec3, Vec4};
use std::fmt::Write as _;

/// A JSON value.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum J {
    Null,
    Bool(bool),
    F32(f32),
    Int(i64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(&'static str, J)>),
}

impl J {
    /// The value as JSON text.
    pub(crate) fn write(&self, out: &mut String) {
        match self {
            J::Null => out.push_str("null"),
            J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            J::F32(v) if v.is_nan() => out.push_str("null"),
            J::F32(v) if v.is_infinite() => out.push_str(if *v > 0.0 { "1e999" } else { "-1e999" }),
            // Rust prints the shortest decimal that reads back as this f32.
            J::F32(v) => {
                let _ = write!(out, "{v}");
            }
            J::Int(v) => {
                let _ = write!(out, "{v}");
            }
            J::Str(s) => string(s, out),
            J::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
            J::Obj(fields) => {
                out.push('{');
                for (i, (key, value)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    string(key, out);
                    out.push(':');
                    value.write(out);
                }
                out.push('}');
            }
        }
    }
}

fn string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

impl From<bool> for J {
    fn from(v: bool) -> Self {
        J::Bool(v)
    }
}
impl From<f32> for J {
    fn from(v: f32) -> Self {
        J::F32(v)
    }
}
impl From<u32> for J {
    fn from(v: u32) -> Self {
        J::Int(i64::from(v))
    }
}
impl From<u16> for J {
    fn from(v: u16) -> Self {
        J::Int(i64::from(v))
    }
}
impl From<u8> for J {
    fn from(v: u8) -> Self {
        J::Int(i64::from(v))
    }
}
impl From<usize> for J {
    fn from(v: usize) -> Self {
        J::Int(v as i64)
    }
}
impl From<&str> for J {
    fn from(v: &str) -> Self {
        J::Str(v.to_owned())
    }
}
impl From<String> for J {
    fn from(v: String) -> Self {
        J::Str(v)
    }
}
impl From<Vec2> for J {
    fn from(v: Vec2) -> Self {
        J::Arr(v.to_array().map(J::F32).to_vec())
    }
}
impl From<Vec3> for J {
    fn from(v: Vec3) -> Self {
        J::Arr(v.to_array().map(J::F32).to_vec())
    }
}
impl From<Vec4> for J {
    fn from(v: Vec4) -> Self {
        J::Arr(v.to_array().map(J::F32).to_vec())
    }
}
impl<T: Into<J>> From<Option<T>> for J {
    fn from(v: Option<T>) -> Self {
        v.map_or(J::Null, Into::into)
    }
}
impl<T: Into<J>> From<Vec<T>> for J {
    fn from(v: Vec<T>) -> Self {
        J::Arr(v.into_iter().map(Into::into).collect())
    }
}

/// `obj! { "key" => value, … }`: a [`J::Obj`] in the order written.
macro_rules! obj {
    ($($key:literal => $value:expr),* $(,)?) => {
        $crate::mirror::json::J::Obj(vec![$(($key, $crate::mirror::json::J::from($value))),*])
    };
}
pub(crate) use obj;

#[cfg(test)]
mod tests {
    use super::*;

    fn text(j: &J) -> String {
        let mut s = String::new();
        j.write(&mut s);
        s
    }

    #[test]
    fn writes_values_as_json_parse_reads_them() {
        let j = obj! {
            "a" => 0.1f32,
            "b" => f32::INFINITY,
            "c" => -f32::INFINITY,
            "d" => f32::NAN,
            "e" => "q\"\\\n\u{1}",
            "f" => vec![1u32, 2],
            "g" => None::<f32>,
            "h" => true,
        };
        assert_eq!(
            text(&j),
            r#"{"a":0.1,"b":1e999,"c":-1e999,"d":null,"e":"q\"\\\n\u0001","f":[1,2],"g":null,"h":true}"#
        );
    }

    #[test]
    fn floats_round_trip_through_f64_text() {
        for v in [1.0f32 / 3.0, 1e-30, 3.4e38, 16_777_217.0, -0.0] {
            let parsed: f64 = text(&J::F32(v)).parse().unwrap();
            assert_eq!(parsed as f32, v);
        }
    }
}
