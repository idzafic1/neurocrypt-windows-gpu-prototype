param(
    [string]$VenvDir = ".venv",
    [string]$Dataset = "synthetic",
    [string]$DatasetRoot = "",
    [int]$AutoTuneTrials = 8,
    [int]$AutoTuneEpochs = 8,
    [int]$FinalEpochs = 40,
    [string]$Backbone = "custom_cnn",
    [switch]$UsePretrainedBackbone,
    [switch]$Grayscale = $true,
    [int]$BatchSize = 64
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) {
    Write-Host "`n=== $msg ===" -ForegroundColor Cyan
}

$pythonExe = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    throw "Python venv not found at $pythonExe. Run .\setup_windows11_gpu.ps1 first."
}

Write-Step "Running auto-tuning and long training"

$args = @(
    "train.py",
    "--dataset", $Dataset,
    "--backbone", $Backbone,
    "--batch-size", "$BatchSize",
    "--auto-tune-trials", "$AutoTuneTrials",
    "--auto-tune-epochs", "$AutoTuneEpochs",
    "--final-epochs", "$FinalEpochs",
    "--early-stopping",
    "--early-patience", "8",
    "--output-dir", "outputs"
)

if ($Dataset -eq "folder") {
    if (-not $DatasetRoot) {
        throw "For folder dataset you must provide -DatasetRoot"
    }
    $args += @("--dataset-root", $DatasetRoot)
}

if ($Grayscale) {
    $args += "--grayscale"
}

if ($UsePretrainedBackbone) {
    $args += "--pretrained-backbone"
}

& $pythonExe @args

Write-Step "Running crypto regeneration demo on best default checkpoint"

$demoArgs = @(
    "crypto_demo.py",
    "--checkpoint", "outputs/neurocrypt_checkpoint.pt",
    "--dataset", $Dataset,
    "--ecc", "auto"
)

if ($Dataset -eq "folder") {
    $demoArgs += @("--dataset-root", $DatasetRoot)
    if ($Grayscale) {
        $demoArgs += "--grayscale"
    }
}
else {
    $demoArgs += @("--num-users", "48", "--samples-per-user", "14")
}

& $pythonExe @demoArgs

Write-Step "Done"
Write-Host "Review outputs/training_summary.json and outputs/neurocrypt_best_tuned_curves.png" -ForegroundColor Green
