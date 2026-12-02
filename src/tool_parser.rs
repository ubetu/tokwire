use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// Extract all `<tool_call>...</tool_call>` blocks from model text.
/// Supports both:
/// 1. Qwen3.8 XML format:
///    `<tool_call><function=NAME><parameter=KEY>VAL</parameter></function></tool_call>`
/// 2. JSON format:
///    `<tool_call>{"name": "NAME", "arguments": {...}}</tool_call>`
///
/// Returns `(remaining_text, parsed_tool_calls)`.
pub fn extract_tool_calls(text: &str, id_prefix: &str) -> (String, Vec<ParsedToolCall>) {
    let mut clean = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut rest = text;

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after_open = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after_open.find("</tool_call>") {
            let inner = after_open[..end].trim();
            if let Some(tc) = parse_single_tool_call(inner, id_prefix) {
                calls.push(tc);
            } else {
                // Keep unparseable block intact as text so nothing is silently lost
                clean.push_str(&rest[start..start + "<tool_call>".len() + end + "</tool_call>".len()]);
            }
            rest = &after_open[end + "</tool_call>".len()..];
        } else {
            // Unclosed `<tool_call>` — leave as text
            clean.push_str(&rest[start..]);
            rest = "";
            break;
        }
    }
    clean.push_str(rest);
    if calls.is_empty() {
        // Fallback: Mistral `[TOOL_CALLS][{"name": ..., "arguments": ...}]` format
        if let Some(pos) = clean.find("[TOOL_CALLS]") {
            let before = clean[..pos].trim().to_string();
            let after = clean[pos + "[TOOL_CALLS]".len()..].trim();
            if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(after) {
                for item in arr {
                    if let Some(tc) = parse_json_value_tool_call(&item, id_prefix) {
                        calls.push(tc);
                    }
                }
                if !calls.is_empty() {
                    return (before, calls);
                }
            }
        }
    }
    (clean.trim().to_string(), calls)
}

fn parse_single_tool_call(inner: &str, id_prefix: &str) -> Option<ParsedToolCall> {
    if inner.starts_with('{') {
        return parse_json_tool_call(inner, id_prefix);
    }
    if inner.contains("<function=") {
        return parse_qwen_xml_tool_call(inner, id_prefix);
    }
    None
}

fn parse_json_tool_call(inner: &str, id_prefix: &str) -> Option<ParsedToolCall> {
    let v: Value = serde_json::from_str(inner).ok()?;
    parse_json_value_tool_call(&v, id_prefix)
}

fn parse_json_value_tool_call(v: &Value, id_prefix: &str) -> Option<ParsedToolCall> {
    let name = v.get("name")?.as_str()?.trim().to_string();
    let raw_args = v.get("arguments").or_else(|| v.get("parameters"));
    let arguments = match raw_args {
        Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| Value::Object(Map::new())),
        Some(val) if val.is_object() => val.clone(),
        _ => Value::Object(Map::new()),
    };
    Some(ParsedToolCall {
        id: format!("{id_prefix}{}", &Uuid::new_v4().simple().to_string()[..12]),
        name,
        arguments,
    })
}

fn parse_qwen_xml_tool_call(inner: &str, id_prefix: &str) -> Option<ParsedToolCall> {
    let fn_start = inner.find("<function=")?;
    let after_fn = &inner[fn_start + "<function=".len()..];
    let fn_name_end = after_fn.find('>')?;
    let name = after_fn[..fn_name_end].trim().to_string();
    if name.is_empty() {
        return None;
    }

    let body_full = &after_fn[fn_name_end + 1..];
    let body = match body_full.find("</function>") {
        Some(end) => &body_full[..end],
        None => body_full,
    };

    let mut args = Map::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p = &cursor[p_start + "<parameter=".len()..];
        let Some(p_name_end) = after_p.find('>') else {
            break;
        };
        let key = after_p[..p_name_end].trim().to_string();
        let after_gt = &after_p[p_name_end + 1..];
        let Some(p_close) = after_gt.find("</parameter>") else {
            break;
        };
        let raw_val = &after_gt[..p_close];
        // Strip single leading/trailing newline that Qwen template inserts around parameter values
        let val_str = raw_val
            .strip_prefix('\n')
            .unwrap_or(raw_val)
            .strip_suffix('\n')
            .unwrap_or(raw_val);

        let parsed_val = parse_typed_value(val_str);
        if !key.is_empty() {
            args.insert(key, parsed_val);
        }
        cursor = &after_gt[p_close + "</parameter>".len()..];
    }

    Some(ParsedToolCall {
        id: format!("{id_prefix}{}", &Uuid::new_v4().simple().to_string()[..12]),
        name,
        arguments: Value::Object(args),
    })
}

fn parse_typed_value(s: &str) -> Value {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Value::String(String::new());
    }
    // Parse booleans, null, integers, floats, JSON arrays/objects cleanly; keep plain text as string
    if trimmed == "true"
        || trimmed == "false"
        || trimmed == "null"
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed
            .chars()
            .all(|c| c.is_ascii_digit() || c == '-' || c == '.')
    {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
        }
    }
    Value::String(s.to_string())
}

/// Streaming splitter that emits normal text immediately, but buffers any `<tool_call>...</tool_call>`
/// block until complete so it can be emitted as structured tool_calls / tool_use events.
#[derive(Debug, Clone)]
pub struct ToolStreamParser {
    in_tool: bool,
    pending: String,
    tool_buf: String,
    id_prefix: String,
}

#[derive(Debug, Clone, Default)]
pub struct ToolStreamOutput {
    pub text: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

impl ToolStreamParser {
    pub fn new(id_prefix: impl Into<String>) -> Self {
        Self {
            in_tool: false,
            pending: String::new(),
            tool_buf: String::new(),
            id_prefix: id_prefix.into(),
        }
    }

    pub fn push(&mut self, chunk: &str) -> ToolStreamOutput {
        let mut out = ToolStreamOutput::default();
        if chunk.is_empty() {
            return out;
        }
        self.pending.push_str(chunk);

        loop {
            if self.in_tool {
                if let Some(pos) = self.pending.find(TOOL_CLOSE) {
                    self.tool_buf.push_str(&self.pending[..pos]);
                    self.pending.drain(..pos + TOOL_CLOSE.len());
                    self.in_tool = false;
                    let inner = self.tool_buf.trim();
                    if let Some(tc) = parse_single_tool_call(inner, &self.id_prefix) {
                        out.tool_calls.push(tc);
                    } else {
                        out.text.push_str(TOOL_OPEN);
                        out.text.push_str(&self.tool_buf);
                        out.text.push_str(TOOL_CLOSE);
                    }
                    self.tool_buf.clear();
                    continue;
                }
                let keep = longest_suffix_matching_prefix(&self.pending, TOOL_CLOSE);
                let move_len = self.pending.len() - keep;
                if move_len > 0 {
                    self.tool_buf.push_str(&self.pending[..move_len]);
                    self.pending.drain(..move_len);
                }
                break;
            } else {
                if let Some(pos) = self.pending.find(TOOL_OPEN) {
                    if pos > 0 {
                        out.text.push_str(&self.pending[..pos]);
                    }
                    self.pending.drain(..pos + TOOL_OPEN.len());
                    self.in_tool = true;
                    continue;
                }
                let keep = longest_suffix_matching_prefix(&self.pending, TOOL_OPEN);
                let emit_len = self.pending.len() - keep;
                if emit_len > 0 {
                    out.text.push_str(&self.pending[..emit_len]);
                    self.pending.drain(..emit_len);
                }
                break;
            }
        }

        out
    }

    pub fn finish(&mut self) -> ToolStreamOutput {
        let mut out = ToolStreamOutput::default();
        if self.in_tool {
            out.text.push_str(TOOL_OPEN);
            out.text.push_str(&self.tool_buf);
            out.text.push_str(&self.pending);
            self.tool_buf.clear();
            self.pending.clear();
            self.in_tool = false;
        } else if !self.pending.is_empty() {
            out.text.push_str(&self.pending);
            self.pending.clear();
        }
        out
    }
}

fn longest_suffix_matching_prefix(buf: &str, tag: &str) -> usize {
    let max_k = buf.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if buf.is_char_boundary(buf.len() - k) && buf.ends_with(&tag[..k]) {
            return k;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_qwen38_xml_tool_call() {
        let raw = r#"Let me check the file.
<tool_call>
<function=read_file>
<parameter=path>
C:\llms\bench.py
</parameter>
<parameter=max_lines>
50
</parameter>
<parameter=flag>
true
</parameter>
</function>
</tool_call>"#;

        let (text, calls) = extract_tool_calls(raw, "call_");
        assert_eq!(text, "Let me check the file.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(
            calls[0].arguments,
            json!({"path": r"C:\llms\bench.py", "max_lines": 50, "flag": true})
        );
    }

    #[test]
    fn parses_json_tool_call() {
        let raw = r#"<tool_call>{"name": "run_sat", "arguments": {"n": 70, "seed": 42}}</tool_call>"#;
        let (text, calls) = extract_tool_calls(raw, "toolu_");
        assert_eq!(text, "");
        assert_eq!(calls.len(), 1);
        assert!(calls[0].id.starts_with("toolu_"));
        assert_eq!(calls[0].name, "run_sat");
        assert_eq!(calls[0].arguments, json!({"n": 70, "seed": 42}));
    }

    #[test]
    fn streaming_tool_parser_handles_split_tags() {
        let mut p = ToolStreamParser::new("call_");
        let chunks = [
            "Checking ",
            "now.<tool_",
            "call>\n<function=ping>\n<parameter=host>\n127.0.0.1\n</parameter>\n</function>\n</tool_",
            "call> done",
        ];
        let mut txt = String::new();
        let mut calls = Vec::new();
        for ch in chunks {
            let o = p.push(ch);
            txt.push_str(&o.text);
            calls.extend(o.tool_calls);
        }
        let tail = p.finish();
        txt.push_str(&tail.text);
        calls.extend(tail.tool_calls);

        assert_eq!(txt, "Checking now. done");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].arguments, json!({"host": "127.0.0.1"}));
    }

    #[test]
    fn parses_mistral_tool_calls_array() {
        let raw = r#"Calling tool.[TOOL_CALLS][{"name": "search", "arguments": {"q": "exl3"}}]"#;
        let (text, calls) = extract_tool_calls(raw, "call_");
        assert_eq!(text, "Calling tool.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(calls[0].arguments, json!({"q": "exl3"}));
    }
}
