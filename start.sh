#!/usr/bin/env bash
set -euo pipefail

# Cross-platform launcher for macOS (Apple Silicon MLX) and Linux (NVIDIA CUDA / AMD ROCm ExLlamaV3)
# Usage:
#   ./start.sh /path/to/model-folder [port]
# Example (macOS MLX):
#   ./start.sh ~/models/Qwen3-30B-A3B-4bit 5000

MODEL_DIR="${1:-}"
PORT="${2:-5000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${SCRIPT_DIR}/target/release/tokwire"

if [[ -z "${MODEL_DIR}" ]]; then
  echo "Usage: $0 <model-dir> [port]"
  echo "Example (macOS MLX):   $0 ~/models/Inkling-2-Mini-4bit 5000"
  echo "Example (Linux EXL3):  $0 ~/models/Qwen3.8-27B-EXL3-3.5bpw 5000"
  exit 1
fi

if [[ ! -x "${BIN}" ]]; then
  echo "Building tokwire release binary..."
  cargo build --release --manifest-path "${SCRIPT_DIR}/Cargo.toml"
fi

echo "=== Starting tokwire ==="
echo "Model     : ${MODEL_DIR}"
echo "Listen    : http://127.0.0.1:${PORT}"
echo "OpenAI    : http://127.0.0.1:${PORT}/v1/chat/completions"
echo "Anthropic : http://127.0.0.1:${PORT}/v1/messages"
echo "Metrics   : http://127.0.0.1:${PORT}/metrics"
echo ""
echo "Claude Code:"
echo "  export ANTHROPIC_BASE_URL=http://127.0.0.1:${PORT}"
echo "  export ANTHROPIC_API_KEY=local"
echo ""

exec "${BIN}" serve \
  --backend auto \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --model-dir "${MODEL_DIR}" \
  --default-effort medium \
  --default-thinking-budget 8000 \
  --max-batch-size 2
