use anyhow::{Context, Result, bail};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const MSG_REQUEST: u8 = 0x01;
pub const MSG_SHUTDOWN: u8 = 0x02;
pub const MSG_CANCEL: u8 = 0x03;

pub const EV_READY: u8 = 0x10;
pub const EV_PROMPT: u8 = 0x11;
pub const EV_TOKENS: u8 = 0x12;
pub const EV_DONE: u8 = 0x13;
pub const EV_ERROR: u8 = 0x14;

pub const FLAG_HAS_SEED: u8 = 1 << 0;
pub const FLAG_STARTS_IN_THINK: u8 = 1 << 1;
pub const FLAG_HAS_THINK_BUDGET: u8 = 1 << 2;

#[derive(Debug, Clone)]
pub struct BinGenRequest {
    pub req_id: u32,
    pub input_ids: Vec<u32>,
    pub stop_ids: Vec<u32>,
    pub close_think_ids: Vec<u32>,
    pub think_end_id: Option<u32>,
    pub max_tokens: u32,
    pub thinking_budget: Option<u32>,
    pub seed: Option<u64>,
    pub starts_in_think: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BinWorkerEvent {
    Ready {
        model_id: String,
    },
    Prompt {
        req_id: u32,
        prompt_tokens: usize,
        prompt_ms: f64,
    },
    Tokens {
        req_id: u32,
        token_ids: Vec<u32>,
    },
    Done {
        req_id: u32,
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        prompt_ms: f64,
        gen_ms: f64,
    },
    Error {
        req_id: u32,
        message: String,
    },
}

/// Serialize a generation request (tagged with `req_id` for concurrent continuous batching)
/// into a single contiguous binary buffer and write it in one shot.
pub async fn write_bin_request<W: AsyncWrite + Unpin>(
    writer: &mut W,
    req: &BinGenRequest,
) -> Result<()> {
    let mut flags = 0u8;
    if req.seed.is_some() {
        flags |= FLAG_HAS_SEED;
    }
    if req.starts_in_think {
        flags |= FLAG_STARTS_IN_THINK;
    }
    if req.thinking_budget.is_some() {
        flags |= FLAG_HAS_THINK_BUDGET;
    }

    let cap = 72 + (req.input_ids.len() + req.stop_ids.len() + req.close_think_ids.len()) * 4;
    let mut buf = Vec::with_capacity(cap);

    buf.push(MSG_REQUEST);
    buf.extend_from_slice(&req.req_id.to_le_bytes());
    buf.push(flags);
    buf.extend_from_slice(&req.max_tokens.to_le_bytes());
    buf.extend_from_slice(&req.thinking_budget.unwrap_or(0).to_le_bytes());
    buf.extend_from_slice(&req.think_end_id.unwrap_or(u32::MAX).to_le_bytes());
    buf.extend_from_slice(&req.seed.unwrap_or(0).to_le_bytes());
    buf.extend_from_slice(&req.temperature.to_le_bytes());
    buf.extend_from_slice(&req.top_p.to_le_bytes());
    buf.extend_from_slice(&req.top_k.to_le_bytes());
    buf.extend_from_slice(&req.min_p.to_le_bytes());
    buf.extend_from_slice(&req.presence_penalty.to_le_bytes());
    buf.extend_from_slice(&req.frequency_penalty.to_le_bytes());
    buf.extend_from_slice(&req.repetition_penalty.to_le_bytes());
    buf.extend_from_slice(&(req.input_ids.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(req.stop_ids.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(req.close_think_ids.len() as u32).to_le_bytes());

    for &id in &req.input_ids {
        buf.extend_from_slice(&id.to_le_bytes());
    }
    for &id in &req.stop_ids {
        buf.extend_from_slice(&id.to_le_bytes());
    }
    for &id in &req.close_think_ids {
        buf.extend_from_slice(&id.to_le_bytes());
    }

    writer
        .write_all(&buf)
        .await
        .context("Binary worker request write failed")?;
    writer
        .flush()
        .await
        .context("Binary worker request flush failed")?;
    Ok(())
}

pub async fn write_bin_cancel<W: AsyncWrite + Unpin>(writer: &mut W, req_id: u32) -> Result<()> {
    let mut buf = [0u8; 5];
    buf[0] = MSG_CANCEL;
    buf[1..5].copy_from_slice(&req_id.to_le_bytes());
    writer.write_all(&buf).await?;
    writer.flush().await?;
    Ok(())
}

pub async fn write_bin_shutdown<W: AsyncWrite + Unpin>(writer: &mut W) -> Result<()> {
    writer.write_all(&[MSG_SHUTDOWN]).await?;
    writer.flush().await?;
    Ok(())
}

pub async fn read_bin_event<R: AsyncRead + Unpin>(reader: &mut R) -> Result<Option<BinWorkerEvent>> {
    let mut tag = [0u8; 1];
    match reader.read_exact(&mut tag).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }

    match tag[0] {
        EV_READY => {
            let len = reader.read_u32_le().await? as usize;
            let mut bytes = vec![0u8; len];
            reader.read_exact(&mut bytes).await?;
            Ok(Some(BinWorkerEvent::Ready {
                model_id: String::from_utf8_lossy(&bytes).to_string(),
            }))
        }
        EV_PROMPT => {
            let req_id = reader.read_u32_le().await?;
            let prompt_tokens = reader.read_u32_le().await? as usize;
            let prompt_ms = reader.read_f64_le().await?;
            Ok(Some(BinWorkerEvent::Prompt {
                req_id,
                prompt_tokens,
                prompt_ms,
            }))
        }
        EV_TOKENS => {
            let req_id = reader.read_u32_le().await?;
            let count = reader.read_u16_le().await? as usize;
            let mut raw = vec![0u8; count * 4];
            reader.read_exact(&mut raw).await?;
            let mut token_ids = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(4) {
                token_ids.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(Some(BinWorkerEvent::Tokens { req_id, token_ids }))
        }
        EV_DONE => {
            let req_id = reader.read_u32_le().await?;
            let finish_code = reader.read_u8().await?;
            let prompt_tokens = reader.read_u32_le().await? as usize;
            let completion_tokens = reader.read_u32_le().await? as usize;
            let prompt_ms = reader.read_f64_le().await?;
            let gen_ms = reader.read_f64_le().await?;
            let finish_reason = match finish_code {
                1 => "length".to_string(),
                _ => "stop".to_string(),
            };
            Ok(Some(BinWorkerEvent::Done {
                req_id,
                finish_reason,
                prompt_tokens,
                completion_tokens,
                prompt_ms,
                gen_ms,
            }))
        }
        EV_ERROR => {
            let req_id = reader.read_u32_le().await?;
            let len = reader.read_u32_le().await? as usize;
            let mut bytes = vec![0u8; len];
            reader.read_exact(&mut bytes).await?;
            Ok(Some(BinWorkerEvent::Error {
                req_id,
                message: String::from_utf8_lossy(&bytes).to_string(),
            }))
        }
        other => bail!("Unknown binary IPC event tag: 0x{other:02x}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn roundtrips_multiplexed_binary_events() {
        let mut wire = Vec::new();
        // READY
        wire.push(EV_READY);
        wire.extend_from_slice(&4u32.to_le_bytes());
        wire.extend_from_slice(b"qwen");
        // PROMPT (req_id=7)
        wire.push(EV_PROMPT);
        wire.extend_from_slice(&7u32.to_le_bytes());
        wire.extend_from_slice(&128u32.to_le_bytes());
        wire.extend_from_slice(&12.5f64.to_le_bytes());
        // TOKENS (req_id=7, MTP batch of 4)
        wire.push(EV_TOKENS);
        wire.extend_from_slice(&7u32.to_le_bytes());
        wire.extend_from_slice(&4u16.to_le_bytes());
        for id in [10u32, 20, 30, 40] {
            wire.extend_from_slice(&id.to_le_bytes());
        }
        // DONE (req_id=7)
        wire.push(EV_DONE);
        wire.extend_from_slice(&7u32.to_le_bytes());
        wire.push(0u8);
        wire.extend_from_slice(&128u32.to_le_bytes());
        wire.extend_from_slice(&4u32.to_le_bytes());
        wire.extend_from_slice(&12.5f64.to_le_bytes());
        wire.extend_from_slice(&50.0f64.to_le_bytes());

        let mut cursor = &wire[..];
        assert_eq!(
            read_bin_event(&mut cursor).await.unwrap(),
            Some(BinWorkerEvent::Ready {
                model_id: "qwen".into()
            })
        );
        assert_eq!(
            read_bin_event(&mut cursor).await.unwrap(),
            Some(BinWorkerEvent::Prompt {
                req_id: 7,
                prompt_tokens: 128,
                prompt_ms: 12.5
            })
        );
        assert_eq!(
            read_bin_event(&mut cursor).await.unwrap(),
            Some(BinWorkerEvent::Tokens {
                req_id: 7,
                token_ids: vec![10, 20, 30, 40]
            })
        );
        assert_eq!(
            read_bin_event(&mut cursor).await.unwrap(),
            Some(BinWorkerEvent::Done {
                req_id: 7,
                finish_reason: "stop".into(),
                prompt_tokens: 128,
                completion_tokens: 4,
                prompt_ms: 12.5,
                gen_ms: 50.0
            })
        );
        assert_eq!(read_bin_event(&mut cursor).await.unwrap(), None);
    }
}
