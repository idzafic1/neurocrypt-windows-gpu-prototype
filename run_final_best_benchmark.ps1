param(
    [string]$VenvDir = ".venv",
    [string]$Dataset = "synthetic",
    [string]$DatasetRoot = "",
    [string]$Backbone = "custom_cnn",
    [switch]$UsePretrainedBackbone,
    [switch]$Grayscale = $true,
    [string]$Seeds = "13,23,33",
    [int]$EpochsOverride = 0
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) {
    Write-Host "`n=== $msg ===" -ForegroundColor Cyan
}

$pythonExe = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    throw "Python venv not found at $pythonExe. Run .\install_modules_windows11.ps1 first."
}

Write-Step "Running final benchmark from best sweep preset"

$args = @(
    "final_best_multiseed_benchmark.py",
    "--python-exe", $pythonExe,
    "--output-dir", "outputs",
    "--sweep-summary", "outputs/sweep_summary.json",
    "--dataset", $Dataset,
    "--backbone", $Backbone,
    "--seeds", $Seeds,
    "--epochs-override", "$EpochsOverride"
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

Write-Step "Final benchmark complete"
Write-Host "Review outputs/final_best_multiseed_summary.md" -ForegroundColor Green
