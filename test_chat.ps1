param(
    [switch]$ChatOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv-cu126\Scripts\python.exe"
$Script = Join-Path $Root "discrete_diffusion.py"
$Checkpoint = Join-Path $Root "checkpoints\chat_mem_test.pt"

function Test-ChatMem {
    if (Test-Path -LiteralPath $Checkpoint) {
        Write-Host "Checkpoint already exists: $Checkpoint"
        Write-Host "It will not be overwritten."
        return
    }

    & $Python $Script `
        --mode train `
        --data (Join-Path $Root "chat.txt") `
        --device cuda `
        --sequence-length 64 `
        --stride 16 `
        --steps 2500 `
        --batch-size 32 `
        --dimension 128 `
        --layers 4 `
        --heads 4 `
        --learning-rate 3e-4 `
        --log-every 50 `
        --eval-every 250 `
        --eval-batches 4 `
        --checkpoint-every 500 `
        --checkpoint $Checkpoint

    if ($LASTEXITCODE -ne 0) {
        throw "Chat memorization training failed with exit code $LASTEXITCODE"
    }
}

function Start-ChatTest {
    if (-not (Test-Path -LiteralPath $Checkpoint)) {
        throw "Checkpoint not found: $Checkpoint. Run Test-ChatMem first."
    }

    & $Python $Script `
        --mode chat `
        --checkpoint $Checkpoint `
        --device cuda `
        --reply-masks 32 `
        --temperature 0.35 `
        --top-k 10

    if ($LASTEXITCODE -ne 0) {
        throw "Chat mode failed with exit code $LASTEXITCODE"
    }
}

Set-Location $Root

if ($ChatOnly) {
    Start-ChatTest
}
else {
    Test-ChatMem
    Start-ChatTest
}
