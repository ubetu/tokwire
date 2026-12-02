use serde::Serialize;
use serde_json::Value;
use std::path::Path;

/// Auto-detected model capabilities from `config.json`, `tokenizer_config.json`, and `chat_template.jinja`.
#[derive(Debug, Clone, Serialize)]
pub struct ModelProfile {
    pub family: String,
    /// Reasoning open/close tags (e.g. `("<think>", "</think>")` or `("<thought>", "</thought>")`).
    /// `None` for non-reasoning models.
    pub think_tags: Option<(String, String)>,
    /// True if template expects `xhigh` instead of `high` for `reasoning_effort` (Qwen3.8).
    pub uses_xhigh: bool,
    /// True if template references `enable_thinking` or `reasoning_effort`.
    pub supports_effort_vars: bool,
}

impl Default for ModelProfile {
    fn default() -> Self {
        Self {
            family: "qwen3".to_string(),
            think_tags: Some(("<think>".to_string(), "</think>".to_string())),
            uses_xhigh: true,
            supports_effort_vars: true,
        }
    }
}

impl ModelProfile {
    pub fn close_think_injection(&self) -> Option<String> {
        self.think_tags
            .as_ref()
            .map(|(_, close)| format!("\n{close}\n\n"))
    }

    pub fn open_think_tag(&self) -> Option<&str> {
        self.think_tags.as_ref().map(|(open, _)| open.as_str())
    }

    pub fn close_think_tag(&self) -> Option<&str> {
        self.think_tags.as_ref().map(|(_, close)| close.as_str())
    }

    /// Detect profile from an optional model directory and the loaded chat template source.
    pub fn detect(model_dir: Option<&Path>, template_src: &str) -> Self {
        let mut family = "generic".to_string();
        let mut tok_cfg_str = String::new();

        if let Some(dir) = model_dir {
            if let Ok(cfg_raw) = std::fs::read_to_string(dir.join("config.json")) {
                if let Ok(v) = serde_json::from_str::<Value>(&cfg_raw) {
                    if let Some(mt) = v.get("model_type").and_then(|x| x.as_str()) {
                        family = mt.to_string();
                    } else if let Some(arch) = v
                        .pointer("/architectures/0")
                        .and_then(|x| x.as_str())
                    {
                        family = arch.to_lowercase();
                    }
                }
            }
            if let Ok(raw) = std::fs::read_to_string(dir.join("tokenizer_config.json")) {
                tok_cfg_str = raw;
            }
        }

        let combined = format!("{template_src}\n{tok_cfg_str}");

        let think_tags = if combined.contains("<think>") && combined.contains("</think>") {
            Some(("<think>".to_string(), "</think>".to_string()))
        } else if combined.contains("<thought>") && combined.contains("</thought>") {
            Some(("<thought>".to_string(), "</thought>".to_string()))
        } else if combined.contains("<|thought|>") && combined.contains("<|/thought|>") {
            Some(("<|thought|>".to_string(), "<|/thought|>".to_string()))
        } else {
            None
        };

        let uses_xhigh = template_src.contains("'xhigh'") || template_src.contains("\"xhigh\"");
        let supports_effort_vars = template_src.contains("reasoning_effort")
            || template_src.contains("enable_thinking");

        Self {
            family,
            think_tags,
            uses_xhigh,
            supports_effort_vars,
        }
    }
}

/// Extract `chat_template` string from `tokenizer_config.json` (used by many HF & MLX repos
/// that don't ship a separate `chat_template.jinja` file).
pub fn read_embedded_chat_template(model_dir: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(model_dir.join("tokenizer_config.json")).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    match v.get("chat_template") {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
        Some(Value::Array(arr)) => arr.iter().find_map(|entry| {
            let name = entry.get("name").and_then(|x| x.as_str()).unwrap_or("");
            if name == "default" || arr.len() == 1 {
                entry
                    .get("template")
                    .and_then(|x| x.as_str())
                    .map(str::to_string)
            } else {
                None
            }
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_think_thought_and_plain_profiles() {
        let qwen = ModelProfile::detect(None, "... 'xhigh' ... <think> ... </think> ...");
        assert_eq!(
            qwen.think_tags,
            Some(("<think>".into(), "</think>".into()))
        );
        assert!(qwen.uses_xhigh);

        let gemma = ModelProfile::detect(None, "... <thought> ... </thought> ...");
        assert_eq!(
            gemma.think_tags,
            Some(("<thought>".into(), "</thought>".into()))
        );
        assert!(!gemma.uses_xhigh);

        let llama = ModelProfile::detect(None, "<|begin_of_text|>{{ messages[0].content }}");
        assert_eq!(llama.think_tags, None);
        assert!(!llama.supports_effort_vars);
    }
}
