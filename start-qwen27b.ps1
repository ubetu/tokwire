param(
    [string]$ModelDir = "C:\llms\exllamav3\Qwen3.8-27B-EXL3-3.5bpw",
    [int]$Port = 5000,
    [int]$CtxSize = 32768,
    [string]$CacheMode = "Q4",
    [int]$MaxBatchSize = 2,
    [int]$CpuCacheMb = 4096,
    [string]$DefaultEffort = "medium",
    [int]$ThinkingBudget = 8000,
    [int]$DraftTokens = 4,
    [string]$DraftConfidence = "0.40",
    [int]$SparseDraftHead = 8192,
    [int]$HybridDraftTokens = 0,
    [switch]$NoMtp,
    [switch]$NoWarmup
)

$ErrorActionPreference = "Stop"
$Exe = Join-Path $PSScriptRoot "target\release\tokwire.exe"

if (-not (Test-Path $Exe)) {
    Write-Host "Release binary not found at $Exe - building..." -ForegroundColor Yellow
    cargo build --release --offline --manifest-path (Join-Path $PSScriptRoot "Cargo.toml")
}

$mtpVal = if ($NoMtp) { "false" } else { "true" }
$warmupVal = if ($NoWarmup) { "false" } else { "true" }

Write-Host ""
Write-Host "=== Starting tokwire (Native Rust Tokenizer + Binary IPC + SparseDraftHead MTP) ===" -ForegroundColor Cyan
Write-Host "Model           : $ModelDir"
Write-Host "Listen          : http://127.0.0.1:$Port"
Write-Host "Context / KV    : $CtxSize / $CacheMode (RAM cache: ${CpuCacheMb}MB, batch=$MaxBatchSize)"
Write-Host "MTP / Sparse    : $mtpVal (draft=$DraftTokens, conf=$DraftConfidence, sparse_head=$SparseDraftHead, hybrid=$HybridDraftTokens)"
Write-Host "Default effort  : $DefaultEffort (thinking_budget=$ThinkingBudget)"
Write-Host ""
Write-Host "Endpoints:" -ForegroundColor Green
Write-Host "  OpenAI    : http://127.0.0.1:$Port/v1/chat/completions"
Write-Host "  Anthropic : http://127.0.0.1:$Port/v1/messages"
Write-Host "  Metrics   : http://127.0.0.1:$Port/metrics"
Write-Host ""
Write-Host "Claude Code example:" -ForegroundColor DarkGray
Write-Host "  `$env:ANTHROPIC_BASE_URL='http://127.0.0.1:$Port'; `$env:ANTHROPIC_API_KEY='local'"
Write-Host ""

& $Exe serve `
    --host 127.0.0.1 `
    --port $Port `
    --model-dir $ModelDir `
    --ctx-size $CtxSize `
    --cache-mode $CacheMode `
    --max-batch-size $MaxBatchSize `
    --cpu-cache-mb $CpuCacheMb `
    --default-effort $DefaultEffort `
    --default-thinking-budget $ThinkingBudget `
    --mtp $mtpVal `
    --draft-tokens $DraftTokens `
    --draft-confidence $DraftConfidence `
    --sparse-draft-head $SparseDraftHead `
    --hybrid-draft-tokens $HybridDraftTokens `
    --warmup $warmupVal `
    --stop-on-loop true `
    --binary-ipc true
