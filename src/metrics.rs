use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub struct ServerMetrics {
    started_at: Instant,
    requests_total: AtomicU64,
    requests_openai: AtomicU64,
    requests_anthropic: AtomicU64,
    requests_errors: AtomicU64,
    active_requests: AtomicU64,
    peak_active_requests: AtomicU64,
    prompt_tokens_total: AtomicU64,
    completion_tokens_total: AtomicU64,
    prompt_us_total: AtomicU64,
    decode_us_total: AtomicU64,
}

#[derive(Debug, Clone, Serialize)]
pub struct MetricsSnapshot {
    pub uptime_s: f64,
    pub requests_total: u64,
    pub requests_openai: u64,
    pub requests_anthropic: u64,
    pub requests_errors: u64,
    pub active_requests: u64,
    pub peak_active_requests: u64,
    pub prompt_tokens_total: u64,
    pub completion_tokens_total: u64,
    pub avg_prefill_tok_s: f64,
    pub avg_decode_tok_s: f64,
}

/// RAII guard that increments `active_requests` on creation and decrements on drop
/// (handles normal completion, errors, and client SSE disconnects cleanly).
pub struct ActiveRequestGuard {
    metrics: std::sync::Arc<ServerMetrics>,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

impl ServerMetrics {
    pub fn new() -> Self {
        Self {
            started_at: Instant::now(),
            requests_total: AtomicU64::new(0),
            requests_openai: AtomicU64::new(0),
            requests_anthropic: AtomicU64::new(0),
            requests_errors: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            peak_active_requests: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            completion_tokens_total: AtomicU64::new(0),
            prompt_us_total: AtomicU64::new(0),
            decode_us_total: AtomicU64::new(0),
        }
    }

    pub fn track_active(self: &std::sync::Arc<Self>) -> ActiveRequestGuard {
        let cur = self.active_requests.fetch_add(1, Ordering::Relaxed) + 1;
        let mut peak = self.peak_active_requests.load(Ordering::Relaxed);
        while cur > peak {
            match self.peak_active_requests.compare_exchange_weak(
                peak,
                cur,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(p) => peak = p,
            }
        }
        ActiveRequestGuard {
            metrics: std::sync::Arc::clone(self),
        }
    }

    pub fn record_request(&self, is_anthropic: bool) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        if is_anthropic {
            self.requests_anthropic.fetch_add(1, Ordering::Relaxed);
        } else {
            self.requests_openai.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_error(&self) {
        self.requests_errors.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_completion(
        &self,
        prompt_tokens: usize,
        completion_tokens: usize,
        prompt_ms: f64,
        gen_ms: f64,
    ) {
        self.prompt_tokens_total
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        self.completion_tokens_total
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        self.prompt_us_total
            .fetch_add((prompt_ms * 1000.0).max(0.0) as u64, Ordering::Relaxed);
        self.decode_us_total
            .fetch_add((gen_ms * 1000.0).max(0.0) as u64, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        let p_tok = self.prompt_tokens_total.load(Ordering::Relaxed);
        let c_tok = self.completion_tokens_total.load(Ordering::Relaxed);
        let p_us = self.prompt_us_total.load(Ordering::Relaxed);
        let d_us = self.decode_us_total.load(Ordering::Relaxed);
        MetricsSnapshot {
            uptime_s: self.started_at.elapsed().as_secs_f64(),
            requests_total: self.requests_total.load(Ordering::Relaxed),
            requests_openai: self.requests_openai.load(Ordering::Relaxed),
            requests_anthropic: self.requests_anthropic.load(Ordering::Relaxed),
            requests_errors: self.requests_errors.load(Ordering::Relaxed),
            active_requests: self.active_requests.load(Ordering::Relaxed),
            peak_active_requests: self.peak_active_requests.load(Ordering::Relaxed),
            prompt_tokens_total: p_tok,
            completion_tokens_total: c_tok,
            avg_prefill_tok_s: if p_us > 0 {
                (p_tok as f64) / (p_us as f64 / 1_000_000.0)
            } else {
                0.0
            },
            avg_decode_tok_s: if d_us > 0 {
                (c_tok as f64) / (d_us as f64 / 1_000_000.0)
            } else {
                0.0
            },
        }
    }
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self::new()
    }
}
