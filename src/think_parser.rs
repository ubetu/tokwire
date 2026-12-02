/// Streaming state-machine splitter for configurable reasoning tags
/// (e.g. `<think>...</think>`, `<thought>...</thought>`, or pass-through when `None`).
/// Handles arbitrary chunk boundaries (including tags split byte-by-byte across tokens).
#[derive(Debug, Clone)]
pub struct ThinkParser {
    tags: Option<(String, String)>,
    in_think: bool,
    seen_close: bool,
    strip_leading_ws_after_close: bool,
    pending: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ParsedDelta {
    pub reasoning: String,
    pub content: String,
}

impl ParsedDelta {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty()
    }
}

impl ThinkParser {
    /// Default `<think>...</think>` parser (Qwen3/3.5/3.8, DeepSeek-R1, GLM).
    pub fn new(starts_in_think: bool) -> Self {
        Self::with_tags(
            starts_in_think,
            Some(("<think>".to_string(), "</think>".to_string())),
        )
    }

    /// Configurable tag parser (`tags = None` disables reasoning splitting cleanly).
    pub fn with_tags(starts_in_think: bool, tags: Option<(String, String)>) -> Self {
        let in_think = tags.is_some() && starts_in_think;
        Self {
            tags,
            in_think,
            seen_close: false,
            strip_leading_ws_after_close: false,
            pending: String::new(),
        }
    }

    pub fn is_in_think(&self) -> bool {
        self.in_think
    }

    /// Feed a new chunk of text and get separated `(reasoning, content)` deltas.
    pub fn push(&mut self, chunk: &str) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        if chunk.is_empty() {
            return out;
        }
        let Some((open_tag, close_tag)) = self.tags.as_ref() else {
            out.content.push_str(chunk);
            return out;
        };

        self.pending.push_str(chunk);

        loop {
            if self.in_think {
                if let Some(pos) = self.pending.find(close_tag.as_str()) {
                    if pos > 0 {
                        out.reasoning.push_str(&self.pending[..pos]);
                    }
                    self.pending.drain(..pos + close_tag.len());
                    self.in_think = false;
                    self.seen_close = true;
                    self.strip_leading_ws_after_close = true;
                    continue;
                }
                let keep = longest_suffix_matching_prefix(&self.pending, close_tag);
                let emit_len = self.pending.len() - keep;
                if emit_len > 0 {
                    out.reasoning.push_str(&self.pending[..emit_len]);
                    self.pending.drain(..emit_len);
                }
                break;
            } else {
                if self.strip_leading_ws_after_close {
                    let trimmed = self.pending.trim_start_matches(['\n', '\r']);
                    let diff = self.pending.len() - trimmed.len();
                    if diff > 0 {
                        self.pending.drain(..diff);
                    }
                    if !self.pending.is_empty() {
                        self.strip_leading_ws_after_close = false;
                    } else {
                        break;
                    }
                }

                if !self.seen_close {
                    if let Some(pos) = self.pending.find(open_tag.as_str()) {
                        if pos > 0 {
                            out.content.push_str(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + open_tag.len());
                        self.in_think = true;
                        continue;
                    }
                    let keep = longest_suffix_matching_prefix(&self.pending, open_tag);
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        out.content.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                } else {
                    if !self.pending.is_empty() {
                        out.content.push_str(&self.pending);
                        self.pending.clear();
                    }
                    break;
                }
            }
        }

        out
    }

    /// Flush any buffered trailing bytes at end-of-stream.
    pub fn finish(&mut self) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        if self.pending.is_empty() {
            return out;
        }
        if self.in_think {
            out.reasoning.push_str(&self.pending);
        } else {
            out.content.push_str(&self.pending);
        }
        self.pending.clear();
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

    #[test]
    fn splits_when_prompt_starts_in_think() {
        let mut p = ThinkParser::new(true);
        let mut r = String::new();
        let mut c = String::new();
        for ch in "step 1\nstep 2</think>\n\nFinal answer!".chars() {
            let mut s = [0u8; 4];
            let d = p.push(ch.encode_utf8(&mut s));
            r.push_str(&d.reasoning);
            c.push_str(&d.content);
        }
        let d = p.finish();
        r.push_str(&d.reasoning);
        c.push_str(&d.content);
        assert_eq!(r, "step 1\nstep 2");
        assert_eq!(c, "Final answer!");
    }

    #[test]
    fn splits_explicit_open_and_close_tags_across_boundaries() {
        let mut p = ThinkParser::new(false);
        let chunks = ["<thi", "nk>hello ", "world</th", "ink>\n\n42"];
        let mut r = String::new();
        let mut c = String::new();
        for ch in chunks {
            let d = p.push(ch);
            r.push_str(&d.reasoning);
            c.push_str(&d.content);
        }
        let d = p.finish();
        r.push_str(&d.reasoning);
        c.push_str(&d.content);
        assert_eq!(r, "hello world");
        assert_eq!(c, "42");
    }

    #[test]
    fn preserves_false_alarm_angle_brackets() {
        let mut p = ThinkParser::new(true);
        let d1 = p.push("a < b and x </t");
        let d2 = p.push("est> ok</think>\nresult < 5");
        let d3 = p.finish();
        assert_eq!(
            format!("{}{}{}", d1.reasoning, d2.reasoning, d3.reasoning),
            "a < b and x </test> ok"
        );
        assert_eq!(
            format!("{}{}{}", d1.content, d2.content, d3.content),
            "result < 5"
        );
    }

    #[test]
    fn supports_custom_thought_tags_and_disabled_mode() {
        let mut p = ThinkParser::with_tags(false, Some(("<thought>".into(), "</thought>".into())));
        let d = p.push("<thought>plan</thought>\nAnswer");
        let t = p.finish();
        assert_eq!(format!("{}{}", d.reasoning, t.reasoning), "plan");
        assert_eq!(format!("{}{}", d.content, t.content), "Answer");

        let mut plain = ThinkParser::with_tags(false, None);
        let dp = plain.push("<think>literal</think>");
        assert!(dp.reasoning.is_empty());
        assert_eq!(dp.content, "<think>literal</think>");
    }
}
