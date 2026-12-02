use anyhow::{Context, Result, anyhow};
use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;

/// Pure-Rust tokenizer + O(1) streaming ByteLevel detokenizer + stop-string matcher.
/// Eliminates all Python tokenization, UTF-8 decoding, and `partial_strings_match` overhead.
pub struct NativeTokenizer {
    inner: Tokenizer,
    /// O(1) token_id -> raw UTF-8 bytes (empty for special tokens that shouldn't be emitted).
    id_to_bytes: Vec<Vec<u8>>,
    /// Default EOS / turn-end stop token IDs (e.g. `<|endoftext|>`, `<|im_end|>`).
    eos_ids: Vec<u32>,
    /// Token ID of `</think>` if present as a single token (e.g. 248069 in Qwen3.8).
    think_end_id: Option<u32>,
    /// Pre-encoded token IDs for `\n</think>\n\n` used by `job.constrain_output_now(...)`.
    close_think_ids: Vec<u32>,
}

impl NativeTokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_file_with_think_close(path, Some("</think>"))
    }

    pub fn from_file_with_think_close(path: &Path, close_think_tag: Option<&str>) -> Result<Self> {
        let inner = Tokenizer::from_file(path)
            .map_err(|e| anyhow!("Failed to load tokenizer.json {}: {e}", path.display()))?;

        let vocab_size = inner.get_vocab_size(true);
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];

        let byte_dec = build_gpt2_byte_decoder();
        let added = inner.get_added_tokens_decoder();

        // Populate regular vocab entries (ByteLevel-encoded strings -> raw UTF-8 bytes)
        for (piece, id) in inner.get_vocab(false) {
            let idx = id as usize;
            if idx < id_to_bytes.len() {
                id_to_bytes[idx] = decode_byte_level_piece(&piece, &byte_dec);
            }
        }

        // Populate added tokens (special tokens stay empty; non-special like `<think>` emit verbatim)
        let mut eos_ids = Vec::new();
        let mut think_end_id = None;
        for (id, tok) in &added {
            let idx = *id as usize;
            if idx >= id_to_bytes.len() {
                id_to_bytes.resize(idx + 1, Vec::new());
            }
            if tok.special {
                id_to_bytes[idx].clear();
            } else {
                id_to_bytes[idx] = tok.content.as_bytes().to_vec();
            }
            if matches!(
                tok.content.as_str(),
                "<|endoftext|>" | "<|im_end|>" | "</s>" | "<|eot_id|>" | "<end_of_turn>"
            ) {
                eos_ids.push(*id);
            }
            if close_think_tag == Some(tok.content.as_str()) {
                think_end_id = Some(*id);
            }
        }
        eos_ids.sort_unstable();
        eos_ids.dedup();

        let close_think_ids = match close_think_tag {
            Some(tag) => inner
                .encode(format!("\n{tag}\n\n"), false)
                .map(|enc| enc.get_ids().to_vec())
                .unwrap_or_default(),
            None => Vec::new(),
        };

        Ok(Self {
            inner,
            id_to_bytes,
            eos_ids,
            think_end_id,
            close_think_ids,
        })
    }

    /// Encode prompt text into token IDs (special tokens recognized, no extra BOS/EOS added).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow!("Tokenizer encode error: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.inner.token_to_id(piece)
    }

    pub fn eos_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    pub fn think_end_id(&self) -> Option<u32> {
        self.think_end_id
    }

    pub fn close_think_ids(&self) -> &[u32] {
        &self.close_think_ids
    }

    /// Resolve stop strings into `(stop_token_ids, remaining_string_stops)`:
    /// - Any stop string that matches a single exact token (e.g. `<|im_end|>`) is promoted to an integer stop ID.
    /// - Multi-token string stops stay in `remaining_string_stops` and are matched natively in Rust!
    pub fn split_stops(&self, stops: &[String]) -> (Vec<u32>, Vec<String>) {
        let mut stop_ids = self.eos_ids.clone();
        let mut str_stops = Vec::new();
        for s in stops {
            if s.is_empty() {
                continue;
            }
            if let Some(id) = self.token_id(s) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            } else {
                str_stops.push(s.clone());
            }
        }
        (stop_ids, str_stops)
    }

    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn decoder(&self) -> StreamingDecoder<'_> {
        StreamingDecoder {
            tok: self,
            pending: Vec::with_capacity(16),
        }
    }

    pub fn decode_batch_buffered(&self, pending: &mut Vec<u8>, token_ids: &[u32]) -> String {
        for &id in token_ids {
            pending.extend_from_slice(self.token_bytes(id));
        }
        drain_valid_utf8_buf(pending)
    }

    pub fn finish_buffered(pending: &mut Vec<u8>) -> String {
        if pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(pending).into_owned();
        pending.clear();
        s
    }

    /// Build a minimal synthetic tokenizer in memory (for unit/integration tests without a model file).
    pub fn from_vocab_for_test(vocab: &[(&str, bool)]) -> Result<Self> {
        let mut id_to_bytes = Vec::with_capacity(vocab.len());
        let mut eos_ids = Vec::new();
        let mut think_end_id = None;
        let mut model_vocab = serde_json::Map::new();
        let mut added_tokens = Vec::new();

        for (i, (text, is_special)) in vocab.iter().enumerate() {
            let id = i as u32;
            if *is_special {
                id_to_bytes.push(Vec::new());
                added_tokens.push(serde_json::json!({
                    "id": id,
                    "content": text,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }));
                if matches!(*text, "<|endoftext|>" | "<|im_end|>") {
                    eos_ids.push(id);
                }
            } else {
                id_to_bytes.push(text.as_bytes().to_vec());
                model_vocab.insert((*text).to_string(), serde_json::json!(id));
                if *text == "</think>" {
                    think_end_id = Some(id);
                }
            }
        }

        let json_str = serde_json::json!({
            "version": "1.0",
            "added_tokens": added_tokens,
            "model": {
                "type": "BPE",
                "vocab": model_vocab,
                "merges": []
            }
        })
        .to_string();

        let inner = Tokenizer::from_bytes(json_str.as_bytes())
            .map_err(|e| anyhow!("Test tokenizer build error: {e}"))?;

        let close_think_ids = think_end_id.map(|id| vec![id]).unwrap_or_default();

        Ok(Self {
            inner,
            id_to_bytes,
            eos_ids,
            think_end_id,
            close_think_ids,
        })
    }
}

/// Zero-overhead streaming UTF-8 detokenizer over `NativeTokenizer::token_bytes`.
/// Buffers incomplete trailing multi-byte UTF-8 sequences (e.g. Cyrillic/emoji split across tokens)
/// and emits only valid UTF-8 strings.
pub struct StreamingDecoder<'a> {
    tok: &'a NativeTokenizer,
    pending: Vec<u8>,
}

impl<'a> StreamingDecoder<'a> {
    pub fn push_batch(&mut self, token_ids: &[u32]) -> String {
        for &id in token_ids {
            self.pending.extend_from_slice(self.tok.token_bytes(id));
        }
        self.drain_valid_utf8()
    }

    pub fn push(&mut self, id: u32) -> String {
        self.pending.extend_from_slice(self.tok.token_bytes(id));
        self.drain_valid_utf8()
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    fn drain_valid_utf8(&mut self) -> String {
        drain_valid_utf8_buf(&mut self.pending)
    }
}

fn drain_valid_utf8_buf(pending: &mut Vec<u8>) -> String {
    if pending.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(valid) => {
                out.push_str(valid);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0 {
                    // Safe: `from_utf8` guarantees `[..valid_up_to]` is valid UTF-8
                    let valid = unsafe { std::str::from_utf8_unchecked(&pending[..valid_up_to]) };
                    out.push_str(valid);
                }
                match e.error_len() {
                    Some(bad_len) => {
                        out.push('\u{FFFD}');
                        pending.drain(..valid_up_to + bad_len);
                    }
                    None => {
                        if valid_up_to > 0 {
                            pending.drain(..valid_up_to);
                        }
                        break;
                    }
                }
            }
        }
    }
    out
}

/// Native Rust sliding-window stop-string matcher.
/// Holds back only the shortest suffix that could be a prefix of a stop string.
pub struct StopSequenceMatcher {
    stops: Vec<String>,
    pending: String,
    stopped: bool,
}

impl StopSequenceMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops,
            pending: String::new(),
            stopped: false,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Feed decoded text chunk. Returns `(safe_text_to_emit, matched_stop)`.
    pub fn push(&mut self, chunk: &str) -> (String, bool) {
        if self.stopped || chunk.is_empty() {
            return (String::new(), self.stopped);
        }
        if self.stops.is_empty() {
            return (chunk.to_string(), false);
        }

        self.pending.push_str(chunk);

        // Find earliest stop match
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }

        if let Some(pos) = earliest {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            self.stopped = true;
            return (emit, true);
        }

        // Hold back only the longest suffix matching a prefix of any stop string
        let mut keep = 0usize;
        for s in &self.stops {
            let max_k = self.pending.len().min(s.len().saturating_sub(1));
            for k in (1..=max_k).rev() {
                if k <= keep {
                    break;
                }
                if self.pending.is_char_boundary(self.pending.len() - k)
                    && s.is_char_boundary(k)
                    && self.pending.ends_with(&s[..k])
                {
                    keep = k;
                    break;
                }
            }
        }

        let emit_len = self.pending.len() - keep;
        if emit_len == 0 {
            return (String::new(), false);
        }
        let emit = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        (emit, false)
    }

    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// Build the exact inverse of GPT-2 / Qwen ByteLevel character mapping.
fn build_gpt2_byte_decoder() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

fn decode_byte_level_piece(piece: &str, dec: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        if let Some(&b) = dec.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

pub fn load_model_tokenizer(
    model_dir: &Path,
    close_think_tag: Option<&str>,
) -> Result<Option<NativeTokenizer>> {
    let tok_path = model_dir.join("tokenizer.json");
    if !tok_path.exists() {
        return Ok(None);
    }
    let tok = NativeTokenizer::from_file_with_think_close(&tok_path, close_think_tag)
        .with_context(|| format!("Loading native Rust tokenizer from {}", tok_path.display()))?;
    Ok(Some(tok))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn stop_matcher_handles_split_stops() {
        let mut m = StopSequenceMatcher::new(vec!["END_HERE".into(), "###".into()]);
        let (a, s1) = m.push("Hello world END");
        assert!(!s1);
        assert_eq!(a, "Hello world ");
        let (b, s2) = m.push("_HERE trailing");
        assert!(s2);
        assert_eq!(b, "");
        assert_eq!(m.finish(), "");
    }

    #[test]
    fn streaming_decoder_handles_real_qwen38_tokenizer_and_cyrillic() {
        let path = PathBuf::from(r"C:\llms\exllamav3\Qwen3.8-27B-EXL3-3.5bpw\tokenizer.json");
        if !path.exists() {
            return;
        }
        let tok = NativeTokenizer::from_file(&path).unwrap();
        assert_eq!(tok.token_id("<|im_end|>"), Some(248046));
        assert_eq!(tok.think_end_id(), Some(248069));
        assert!(tok.eos_ids().contains(&248044));
        assert!(tok.eos_ids().contains(&248046));

        // Round-trip English + Russian (multi-byte UTF-8) + Qwen tags
        let sample = "<think>\nПривет, мир! Let's verify C++20 `std::vector<int>` 🚀\n</think>\nОтвет: 42";
        let ids = tok.encode(sample).unwrap();
        assert!(ids.contains(&248068)); // <think>
        assert!(ids.contains(&248069)); // </think>

        let mut dec = tok.decoder();
        let mut rebuilt = String::new();
        for &id in &ids {
            rebuilt.push_str(&dec.push(id));
        }
        rebuilt.push_str(&dec.finish());
        assert_eq!(rebuilt, sample);
    }
}
