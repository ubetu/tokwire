use anyhow::{Context, Result};
use minijinja::{Environment, Error, ErrorKind, Value, context};
use std::path::Path;

use crate::profile::{ModelProfile, read_embedded_chat_template};
use crate::protocol::{ChatCompletionRequest, ChatMessage};

/// Built-in Qwen3.8-compatible fallback template used when no external `chat_template.jinja`
/// file is supplied (e.g. in `--mock` smoke mode).
pub const DEFAULT_QWEN38_TEMPLATE: &str = r#"{%- set reasoning_instructions = '' -%}
{%- if enable_thinking is undefined or enable_thinking is true -%}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}
    {%- if resolved_reasoning_effort == 'xhigh' -%}
        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.' -%}
    {%- elif resolved_reasoning_effort == 'low' -%}
        {%- set reasoning_instructions = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' -%}
    {%- endif -%}
{%- endif -%}
{%- if messages[0].role == 'system' -%}
    {{- '<|im_start|>system\n' + (reasoning_instructions + '\n\n' if reasoning_instructions else '') + messages[0].content + '<|im_end|>\n' -}}
{%- elif reasoning_instructions -%}
    {{- '<|im_start|>system\n' + reasoning_instructions + '<|im_end|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
    {%- if message.role == 'system' -%}
    {%- elif message.role == 'user' -%}
        {{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' -}}
    {%- elif message.role == 'assistant' -%}
        {{- '<|im_start|>assistant\n' -}}
        {%- if message.reasoning_content -%}
            {{- '<think>\n' + message.reasoning_content + '\n</think>\n\n' -}}
        {%- endif -%}
        {{- message.content + '<|im_end|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if enable_thinking is defined and enable_thinking is false -%}
        {{- '<think>\n\n</think>\n\n' -}}
    {%- else -%}
        {{- '<think>\n' -}}
    {%- endif -%}
{%- endif -%}"#;

#[derive(Debug, Clone)]
pub struct RenderedPrompt {
    pub prompt: String,
    pub enable_thinking: bool,
    pub resolved_effort: Option<String>,
    /// True if the rendered prompt already ends with `<think>\n` so the model starts inside thinking.
    pub starts_in_think: bool,
}

pub struct TemplateEngine {
    env: Environment<'static>,
    default_effort: String,
    profile: ModelProfile,
}

impl TemplateEngine {
    pub fn from_source(template_source: String, default_effort: String) -> Result<Self> {
        Self::from_source_with_dir(template_source, default_effort, None)
    }

    pub fn from_source_with_dir(
        template_source: String,
        default_effort: String,
        model_dir: Option<&Path>,
    ) -> Result<Self> {
        let profile = ModelProfile::detect(model_dir, &template_source);
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_template_owned("chat", template_source)
            .context("Failed to compile chat_template.jinja")?;

        Ok(Self {
            env,
            default_effort,
            profile,
        })
    }

    pub fn from_file(path: &Path, default_effort: String) -> Result<Self> {
        let src = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read chat template {}", path.display()))?;
        Self::from_source_with_dir(src, default_effort, path.parent())
    }

    /// Auto-load `chat_template.jinja` or embedded `tokenizer_config.json -> chat_template`,
    /// falling back to built-in Qwen3.8 template if neither exists.
    pub fn from_model_dir(model_dir: &Path, default_effort: String) -> Result<Self> {
        let jinja_path = model_dir.join("chat_template.jinja");
        if jinja_path.exists() {
            return Self::from_file(&jinja_path, default_effort);
        }
        if let Some(embedded) = read_embedded_chat_template(model_dir) {
            return Self::from_source_with_dir(embedded, default_effort, Some(model_dir));
        }
        Self::default_qwen38(default_effort)
    }

    pub fn default_qwen38(default_effort: String) -> Result<Self> {
        Self::from_source(DEFAULT_QWEN38_TEMPLATE.to_string(), default_effort)
    }

    pub fn profile(&self) -> &ModelProfile {
        &self.profile
    }

    pub fn render(&self, req: &ChatCompletionRequest) -> Result<RenderedPrompt> {
        // Resolve enable_thinking and reasoning_effort with clean precedence:
        // 1. chat_template_kwargs.enable_thinking / reasoning_effort
        // 2. top-level req.reasoning_effort
        // 3. server default_effort
        let kwargs = req.chat_template_kwargs.as_ref();
        let kw_enable = kwargs
            .and_then(|m| m.get("enable_thinking"))
            .and_then(|v| v.as_bool());
        let kw_effort = kwargs
            .and_then(|m| m.get("reasoning_effort"))
            .and_then(|v| v.as_str())
            .map(str::to_owned);

        let raw_effort = kw_effort
            .or_else(|| req.reasoning_effort.clone())
            .unwrap_or_else(|| self.default_effort.clone())
            .to_lowercase();

        let (enable_thinking, normalized_effort) = match kw_enable {
            Some(false) => (false, None),
            Some(true) => {
                let eff = normalize_effort(&raw_effort, self.profile.uses_xhigh);
                (true, Some(eff))
            }
            None => {
                if raw_effort == "none" || raw_effort == "off" || raw_effort == "false" {
                    (false, None)
                } else {
                    (true, Some(normalize_effort(&raw_effort, self.profile.uses_xhigh)))
                }
            }
        };

        let messages_val = serde_json::to_value(&req.messages)?;
        let tools_val = req.tools.clone().unwrap_or(serde_json::Value::Null);
        let preserve_thinking = kwargs
            .and_then(|m| m.get("preserve_thinking"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let tmpl = self.env.get_template("chat")?;
        let prompt = if let Some(ref eff) = normalized_effort {
            tmpl.render(context! {
                messages => Value::from_serialize(&messages_val),
                tools => Value::from_serialize(&tools_val),
                add_generation_prompt => true,
                enable_thinking => enable_thinking,
                reasoning_effort => eff.as_str(),
                preserve_thinking => preserve_thinking,
            })?
        } else {
            tmpl.render(context! {
                messages => Value::from_serialize(&messages_val),
                tools => Value::from_serialize(&tools_val),
                add_generation_prompt => true,
                enable_thinking => enable_thinking,
                preserve_thinking => preserve_thinking,
            })?
        };

        let starts_in_think = self
            .profile
            .open_think_tag()
            .map(|open| prompt.trim_end().ends_with(open))
            .unwrap_or(false);
        Ok(RenderedPrompt {
            prompt,
            enable_thinking,
            resolved_effort: normalized_effort,
            starts_in_think,
        })
    }
}

fn normalize_effort(raw: &str, uses_xhigh: bool) -> String {
    match raw {
        "low" => "low".to_string(),
        "medium" | "med" => "medium".to_string(),
        "high" | "xhigh" | "max" => {
            if uses_xhigh {
                "xhigh".to_string()
            } else {
                "high".to_string()
            }
        }
        _ => "medium".to_string(),
    }
}

pub fn make_simple_messages(user_prompt: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".to_string(),
        content: serde_json::Value::String(user_prompt.to_string()),
        reasoning_content: None,
        tool_calls: None,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn dummy_req(effort: Option<&str>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "test".into(),
            messages: make_simple_messages("2+2?"),
            temperature: 0.6,
            top_p: 0.95,
            top_k: None,
            min_p: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: None,
            max_tokens: Some(128),
            max_completion_tokens: None,
            stream: false,
            stream_options: None,
            stop: None,
            seed: None,
            tools: None,
            reasoning_effort: effort.map(str::to_string),
            chat_template_kwargs: None,
            reasoning_budget_tokens: None,
        }
    }

    #[test]
    fn renders_all_effort_levels_on_fallback_template() {
        let eng = TemplateEngine::default_qwen38("medium".into()).unwrap();

        let r_low = eng.render(&dummy_req(Some("low"))).unwrap();
        assert!(r_low.prompt.contains("Reasoning effort is set to low."));
        assert!(r_low.starts_in_think);

        let r_med = eng.render(&dummy_req(Some("medium"))).unwrap();
        assert!(!r_med.prompt.contains("Reasoning effort is set to"));
        assert!(r_med.starts_in_think);

        let r_xhigh = eng.render(&dummy_req(Some("xhigh"))).unwrap();
        assert!(r_xhigh.prompt.contains("Reasoning effort is set to xhigh."));
        assert!(r_xhigh.starts_in_think);

        let r_none = eng.render(&dummy_req(Some("none"))).unwrap();
        assert!(!r_none.enable_thinking);
        assert!(!r_none.starts_in_think);
        assert!(r_none.prompt.contains("<think>\n\n</think>"));
    }

    #[test]
    fn renders_real_qwen38_chat_template_if_present() {
        let real_path = PathBuf::from(r"C:\llms\exllamav3\Qwen3.8-27B-EXL3-3.5bpw\chat_template.jinja");
        if !real_path.exists() {
            return;
        }
        let eng = TemplateEngine::from_file(&real_path, "medium".into()).unwrap();
        for eff in ["low", "medium", "high", "xhigh", "none"] {
            let r = eng.render(&dummy_req(Some(eff))).unwrap();
            assert!(r.prompt.contains("<|im_start|>user\n2+2?<|im_end|>"));
            if eff == "none" {
                assert!(!r.starts_in_think);
            } else {
                assert!(r.starts_in_think);
            }
        }
    }
}
