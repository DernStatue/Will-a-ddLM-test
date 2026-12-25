param(
    [double]$Dropout = 0.10,
    [double]$WeightDecay = 0.01,
    [int]$BatchSize = 32,
    [int]$Steps = 5000,
    [string]$MergeDataset = "blended_skill_talk",
    [int]$MergeLimit = 10000,
    [string]$CheckpointName = "chat_word_merge_experiment.pt",
    [string]$InitCheckpoint = "checkpoints\chat_word_v6k_clean_15k.pt",
    [switch]$AllowOverwrite
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = Join-Path $Root ".venv-cu126\Scripts\python.exe"
$Prepare = Join-Path $Root "prepare_dialogue_data.py"
$Script = Join-Path $Root "discrete_diffusion.py"
$TrainData = Join-Path $Root "data\chat_real_train.txt"
$ValData = Join-Path $Root "data\chat_real_val.txt"
$CleanCheckpoint = Join-Path $Root "checkpoints\chat_word_v6k_clean_15k.pt"
$Backups = Join-Path $Root "backups"

New-Item -ItemType Directory -Force -Path $Backups | Out-Null

$backupFiles = @(
    @{ Source = $TrainData; Backup = Join-Path $Backups "chat_real_train.txt" },
    @{ Source = $ValData; Backup = Join-Path $Backups "chat_real_val.txt" },
    @{ Source = $CleanCheckpoint; Backup = Join-Path $Backups "chat_word_v6k_clean_15k.pt" }
)

foreach ($file in $backupFiles) {
    if (-not (Test-Path -LiteralPath $file.Source)) {
        Write-Warning "Backup skipped; source missing: $($file.Source)"
        continue
    }
    if (Test-Path -LiteralPath $file.Backup) {
        Write-Host "Backup already exists; skipping: $($file.Backup)"
    }
    else {
        Copy-Item -LiteralPath $file.Source -Destination $file.Backup
        Write-Host "Backed up: $($file.Source)"
    }
}

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Target Python environment not found: $Python"
}

$Checkpoint = Join-Path $Root ("checkpoints\" + $CheckpointName)
$Checkpoint = [IO.Path]::GetFullPath($Checkpoint)
if ((Test-Path -LiteralPath $Checkpoint) -and -not $AllowOverwrite) {
    throw "Checkpoint exists: $Checkpoint. Use -AllowOverwrite only if replacement is intentional."
}

& $Python $Prepare `
    --merge-dataset $MergeDataset `
    --merge-limit $MergeLimit `
    --keep-val-data $ValData `
    --output-dir data
if ($LASTEXITCODE -ne 0) {
    throw "prepare_dialogue_data.py failed with exit code $LASTEXITCODE"
}

$trainLines = (Get-Content -LiteralPath $TrainData -ErrorAction Stop).Count
$valLines = (Get-Content -LiteralPath $ValData -ErrorAction Stop).Count
Write-Host "chat_real_train.txt line count: $trainLines"
Write-Host "chat_real_val.txt line count: $valLines"

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Log = Join-Path $Root ("experiment_" + $timestamp + ".log")

$Init = $InitCheckpoint
if (-not [IO.Path]::IsPathRooted($Init)) {
    $Init = Join-Path $Root $Init
}
if (-not (Test-Path -LiteralPath $Init)) {
    throw "Initialization checkpoint not found: $Init"
}

$trainArgs = @(
    $Script,
    "--mode", "train",
    "--data", $TrainData,
    "--val-data", $ValData,
    "--tokenizer", "word",
    "--min-freq", "5",
    "--vocab-cap", "6000",
    "--mask-mode", "reply",
    "--init-checkpoint", $Init,
    "--device", "cuda",
    "--sequence-length", "64",
    "--stride", "16",
    "--batch-size", "$BatchSize",
    "--steps", "$Steps",
    "--dimension", "256",
    "--layers", "6",
    "--heads", "8",
    "--learning-rate", "1e-4",
    "--warmup-steps", "250",
    "--min-lr-ratio", "0.1",
    "--dropout", "$Dropout",
    "--weight-decay", "$WeightDecay",
    "--checkpoint-every", "1000",
    "--eval-every", "1000",
    "--eval-batches", "4",
    "--checkpoint", $Checkpoint
)

Write-Host "Training log: $Log"
& $Python @trainArgs 2>&1 | Tee-Object -FilePath $Log
if ($LASTEXITCODE -ne 0) {
    throw "Training failed with exit code $LASTEXITCODE"
}

$bestValidation = $null
$bestLine = $null
foreach ($line in Get-Content -LiteralPath $Log -ErrorAction Stop) {
    if ($line -match "validation CE/token\s+([0-9]+(?:\.[0-9]+)?(?:[Ee][+-]?[0-9]+)?)") {
        $value = [double]$Matches[1]
        if ($null -eq $bestValidation -or $value -lt $bestValidation) {
            $bestValidation = $value
            $bestLine = $line
        }
    }
}

if ($null -ne $bestLine) {
    Write-Host "Best $bestLine"
}
else {
    Write-Warning "No validation CE/token line was found in $Log"
}

$bestCheckpoint = [IO.Path]::ChangeExtension(
    [IO.Path]::Combine(
        [IO.Path]::GetDirectoryName($Checkpoint),
        [IO.Path]::GetFileNameWithoutExtension($Checkpoint) + "_best"
    ),
    ".pt"
)

if (-not (Test-Path -LiteralPath $bestCheckpoint)) {
    Write-Warning "Best checkpoint not found: $bestCheckpoint"
}
else {
    $prompts = @(
        "Hello",
        "What is your name?",
        "Goodbye"
    )
    $chatArgs = @(
        $Script,
        "--mode", "chat",
        "--checkpoint", $bestCheckpoint,
        "--device", "cuda",
        "--repetition-penalty", "1.3",
        "--remask-mode", "low-confidence",
        "--remask-rate", "0.15",
        "--reply-masks", "10",
        "--temperature", "0.7",
        "--top-k", "30"
    )
    $chatInput = ($prompts + "/quit") -join [Environment]::NewLine
    Write-Host "Chat smoke test: $bestCheckpoint"
    $chatInput | & $Python @chatArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Chat smoke test failed with exit code $LASTEXITCODE"
    }
}
