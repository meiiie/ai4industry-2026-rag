# Start local offline LiquidAI d1-2B-GGUF Decision-Model Reranker (`/v1/systemone`)
param(
    [int]$Port = 8089,
    [int]$CtxSize = 4096,
    [string]$ModelPath = ".\.models_cache\d1-2B-GGUF\d1-2B-Q4_K_M.gguf"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Test-Path $ModelPath)) {
    throw "Missing model file: $ModelPath"
}
Write-Host "Starting LiquidAI d1-2B /v1/systemone server on http://127.0.0.1:$Port (ctx=$CtxSize)..."
.\bin\llama-vulkan\llama-server.exe -m $ModelPath --host 127.0.0.1 --port $Port -b $CtxSize -ub $CtxSize -np 1 --ctx-size $CtxSize
