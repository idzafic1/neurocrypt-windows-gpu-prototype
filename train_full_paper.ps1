<#
.SYNOPSIS
    Full paper-aligned NeuroCrypt training pipeline.

.DESCRIPTION
    Runs the complete pipeline matching the NeuroCrypt paper (Sharma et al., IEEE Access 2025):
      1. Downloads LFW dataset (if not already present)
      2. Trains with paper-exact settings (Adam 1e-4, cosine, tanh quantization, all losses)
      3. Runs full evaluation and generates thesis-ready plots/tables
      4. Runs crypto demo (AES-256 encrypt/decrypt)

    Estimated time on RTX 3050 4GB: ~2-4 hours for 200 epochs on LFW.
    Estimated time on CPU: ~8-12 hours.

.PARAMETER Dataset
    "lfw" for real face data, "synthetic" for synthetic fingerprints,
    "att" for AT&T face database (quick, 40 people).

.PARAMETER Epochs
    Training epochs. Paper uses 200.

.EXAMPLE
    .\train_full_paper.ps1
    .\train_full_paper.ps1 -Dataset lfw -Epochs 200
    .\train_full_paper.ps1 -Dataset synthetic -Epochs 100
    .\train_full_paper.ps1 -Dataset att -Epochs 100 -BatchSize 32
#>
param(
    [string]$VenvDir = ".venv",
    [string]$Dataset = "synthetic",
    [int]$Epochs = 200,
    [int]$BatchSize = 64,
    [string]$Backbone = "custom_cnn",
    [switch]$UsePretrainedBackbone,
    [switch]$Grayscale = $true,
    [int]$MinImagesPerIdentity = 5,
    [string]$CheckpointToResume = ""
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) {
    Write-Host "`n$('=' * 80)" -ForegroundColor Cyan
    Write-Host "  $msg" -ForegroundColor Cyan
    Write-Host "$('=' * 80)" -ForegroundColor Cyan
}

$pythonExe = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    throw "Python venv not found at $pythonExe. Run .\setup_windows11_gpu.ps1 first."
}

# ──────────────────────────────────────────────────────────────────────────────
# Step 1: Download dataset (if using real data)
# ──────────────────────────────────────────────────────────────────────────────
$datasetRoot = ""
$datasetType = "synthetic"

if ($Dataset -eq "lfw") {
    $datasetRoot = "datasets\lfw"
    $datasetType = "folder"

    Write-Step "Step 1: Downloading LFW dataset"
    & $pythonExe download_dataset.py `
        --dataset lfw `
        --output-dir $datasetRoot `
        --min-images $MinImagesPerIdentity
}
elseif ($Dataset -eq "att") {
    $datasetRoot = "datasets\att"
    $datasetType = "folder"

    Write-Step "Step 1: Downloading AT&T face dataset"
    & $pythonExe download_dataset.py `
        --dataset att `
        --output-dir $datasetRoot
}
else {
    Write-Step "Step 1: Using synthetic fingerprint dataset (no download needed)"
}

# ──────────────────────────────────────────────────────────────────────────────
# Step 2: Train with paper-exact settings
# ──────────────────────────────────────────────────────────────────────────────
Write-Step "Step 2: Training with paper-aligned settings ($Epochs epochs)"

$trainArgs = @(
    "train.py",
    "--dataset", $datasetType,
    "--epochs", "$Epochs",
    "--batch-size", "$BatchSize",
    "--backbone", $Backbone,
    "--quantization-mode", "tanh_paper",
    "--alpha-start", "1.0",
    "--alpha-end", "10.0",
    "--alpha-anneal-epochs", "50",
    "--lr", "1e-4",
    "--scheduler", "cosine_restart",
    "--cosine-t0", "10",
    "--cosine-tmult", "2",
    "--min-lr", "1e-6",
    "--weight-decay", "1e-4",
    "--lambda-supcon", "1.0",
    "--lambda-triplet", "0.5",
    "--lambda-entropy", "1.0",
    "--lambda-stability", "0.5",
    "--lambda-cls", "0.5",
    "--lambda-ortho", "0.01",
    "--supcon-temp", "0.1",
    "--triplet-margin", "0.5",
    "--noise-std", "0.08",
    "--embedding-dim", "256",
    "--key-bits", "256",
    "--augmentation", "paper",
    "--early-stopping",
    "--early-patience", "15",
    "--run-name", "neurocrypt_paper_aligned",
    "--output-dir", "outputs"
)

if ($datasetType -eq "folder") {
    $trainArgs += @("--dataset-root", $datasetRoot)
}
else {
    $trainArgs += @("--num-users", "48", "--samples-per-user", "14")
}

if ($Grayscale) {
    $trainArgs += "--grayscale"
}

if ($UsePretrainedBackbone) {
    $trainArgs += "--pretrained-backbone"
}

& $pythonExe @trainArgs

# ──────────────────────────────────────────────────────────────────────────────
# Step 3: Full evaluation
# ──────────────────────────────────────────────────────────────────────────────
Write-Step "Step 3: Running full evaluation pipeline"

$evalArgs = @(
    "evaluate.py",
    "--checkpoint", "outputs/neurocrypt_checkpoint.pt",
    "--dataset", $datasetType,
    "--output-dir", "outputs"
)

if ($datasetType -eq "folder") {
    $evalArgs += @("--dataset-root", $datasetRoot)
    if ($Grayscale) {
        $evalArgs += "--grayscale"
    }
}
else {
    $evalArgs += @("--num-users", "48", "--samples-per-user", "14")
}

& $pythonExe @evalArgs

# ──────────────────────────────────────────────────────────────────────────────
# Step 4: Crypto demo
# ──────────────────────────────────────────────────────────────────────────────
Write-Step "Step 4: AES-256 encryption/decryption demo"

$demoArgs = @(
    "crypto_demo.py",
    "--checkpoint", "outputs/neurocrypt_checkpoint.pt",
    "--dataset", $datasetType,
    "--ecc", "auto"
)

if ($datasetType -eq "folder") {
    $demoArgs += @("--dataset-root", $datasetRoot)
    if ($Grayscale) {
        $demoArgs += "--grayscale"
    }
}
else {
    $demoArgs += @("--num-users", "48", "--samples-per-user", "14")
}

& $pythonExe @demoArgs

# ──────────────────────────────────────────────────────────────────────────────
# Done
# ──────────────────────────────────────────────────────────────────────────────
Write-Step "Pipeline Complete!"
Write-Host ""
Write-Host "Results saved in outputs/:" -ForegroundColor Green
Write-Host "  - neurocrypt_checkpoint.pt          (best model — reusable!)" -ForegroundColor White
Write-Host "  - neurocrypt_paper_aligned_curves.png (training curves)" -ForegroundColor White
Write-Host "  - eval_results_*.md                  (thesis-ready metrics table)" -ForegroundColor White
Write-Host "  - roc_curve_*.png                    (ROC curve — paper Fig. 6)" -ForegroundColor White
Write-Host "  - distance_dist_*.png                (distance distributions)" -ForegroundColor White
Write-Host "  - entropy_growth.png                 (entropy plot — paper Fig. 3)" -ForegroundColor White
Write-Host ""
Write-Host "To reuse the trained model without retraining, see MODEL_REUSE_GUIDE.md" -ForegroundColor Yellow
