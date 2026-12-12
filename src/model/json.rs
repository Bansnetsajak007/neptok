// Both model versions use objects, arrays, strings and unsigned integers only.
use super::invalid;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::io;

#[derive(Debug)]
pub(super) enum Value {
    Object(BTreeMap<String, Value>),
    Array(Vec<Value>),
    String(String),
    Number(u64),
}

impl Value {
    pub fn object(self) -> io::Result<BTreeMap<String, Value>> {
        match self {
            Self::Object(x) => Ok(x),
            _ => Err(invalid("expected JSON object")),
        }
    }
    pub fn array(self) -> io::Result<Vec<Value>> {
        match self {
            Self::Array(x) => Ok(x),
            _ => Err(invalid("expected JSON array")),
        }
    }
    pub fn string(self) -> io::Result<String> {
        match self {
            Self::String(x) => Ok(x),
            _ => Err(invalid("expected JSON string")),
        }
    }
    pub fn number(self) -> io::Result<u64> {
        match self {
            Self::Number(x) => Ok(x),
            _ => Err(invalid("expected unsigned integer")),
        }
    }
}

pub(super) fn quote(value: &str) -> String {
    let mut out = String::from("\"");
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\u{1f}' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(super) fn parse(input: &str) -> io::Result<Value> {
    let mut p = Parser(input);
    let value = p.value(0)?;
    p.space();
    if !p.0.is_empty() {
        return Err(invalid("trailing data after JSON model"));
    }
    Ok(value)
}

struct Parser<'a>(&'a str);
impl Parser<'_> {
    fn space(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\t', '\r', '\n']);
    }
    fn take(&mut self, c: char) -> bool {
        if let Some(rest) = self.0.strip_prefix(c) {
            self.0 = rest;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, c: char) -> io::Result<()> {
        self.space();
        if self.take(c) {
            Ok(())
        } else {
            Err(invalid(format!("expected '{c}' in JSON")))
        }
    }
    fn next(&mut self) -> io::Result<char> {
        let c = self
            .0
            .chars()
            .next()
            .ok_or_else(|| invalid("unexpected end of JSON"))?;
        self.0 = &self.0[c.len_utf8()..];
        Ok(c)
    }
    fn hex(&mut self) -> io::Result<u16> {
        let mut n = 0;
        for _ in 0..4 {
            n = n * 16
                + self
                    .next()?
                    .to_digit(16)
                    .ok_or_else(|| invalid("invalid Unicode escape"))? as u16;
        }
        Ok(n)
    }
    fn string(&mut self) -> io::Result<String> {
        self.expect('"')?;
        let mut out = String::new();
        loop {
            let c = match self.next()? {
                '"' => return Ok(out),
                '\\' => match self.next()? {
                    c @ ('"' | '\\' | '/') => c,
                    'b' => '\x08',
                    'f' => '\x0c',
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'u' => {
                        let first = self.hex()?;
                        let mut units = vec![first];
                        if (0xd800..=0xdbff).contains(&first) {
                            if !self.take('\\') || !self.take('u') {
                                return Err(invalid("missing low surrogate"));
                            }
                            units.push(self.hex()?);
                        }
                        let decoded = String::from_utf16(&units)
                            .map_err(|_| invalid("invalid Unicode surrogate"))?;
                        out.push_str(&decoded);
                        continue;
                    }
                    _ => return Err(invalid("invalid JSON string escape")),
                },
                '\0'..='\u{1f}' => return Err(invalid("unescaped control character")),
                c => c,
            };
            out.push(c);
        }
    }
    fn value(&mut self, depth: usize) -> io::Result<Value> {
        if depth > 16 {
            return Err(invalid("excessive nesting in model JSON"));
        }
        self.space();
        match self.0.as_bytes().first() {
            Some(b'"') => Ok(Value::String(self.string()?)),
            Some(b'0'..=b'9') => {
                let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
                let (digits, rest) = self.0.split_at(n);
                self.0 = rest;
                if digits.len() > 1 && digits.starts_with('0') {
                    return Err(invalid("leading zero in number"));
                }
                Ok(Value::Number(
                    digits.parse().map_err(|_| invalid("integer exceeds u64"))?,
                ))
            }
            Some(b'{') => {
                self.take('{');
                self.space();
                let mut fields = BTreeMap::new();
                if !self.take('}') {
                    loop {
                        let name = self.string()?;
                        self.expect(':')?;
                        if fields.insert(name, self.value(depth + 1)?).is_some() {
                            return Err(invalid("duplicate JSON field"));
                        }
                        self.space();
                        if self.take('}') {
                            break;
                        }
                        self.expect(',')?;
                    }
                }
                Ok(Value::Object(fields))
            }
            Some(b'[') => {
                self.take('[');
                self.space();
                let mut values = Vec::new();
                if !self.take(']') {
                    loop {
                        values.push(self.value(depth + 1)?);
                        self.space();
                        if self.take(']') {
                            break;
                        }
                        self.expect(',')?;
                    }
                }
                Ok(Value::Array(values))
            }
            _ => Err(invalid("unexpected JSON value in tokenizer model")),
        }
    }
}
