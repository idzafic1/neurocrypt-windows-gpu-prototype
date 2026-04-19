<#
.SYNOPSIS
    Quick GPU validation test — runs 20 epochs on synthetic data to verify everything works.

.DESCRIPTION
    Use this FIRST before launching the full paper training.
    Takes ~2-5 minutes on any GPU, ~10 minutes on CPU.
    Validates: model architecture, all losses, quantization, evaluation, crypto demo.

.EXAMPLE
    .\train_quick_test.ps1
    .\train_quick_test.ps1 -VenvDir ".venv" -Backbone resnet18
#>
param(
    [string]$VenvDir = ".venv",
    [string]$Backbone = "custom_cnn",
    [int]$Epochs = 20,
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

Write-Step "Quick Test: Synthetic data, $Epochs epochs, $Backbone backbone"

& $pythonExe train.py `
    --dataset synthetic `
    --grayscale `
    --num-users 40 `
    --samples-per-user 12 `
    --epochs $Epochs `
    --batch-size $BatchSize `
    --backbone $Backbone `
    --quantization-mode tanh_paper `
    --alpha-start 1.0 `
    --alpha-end 10.0 `
    --alpha-anneal-epochs 10 `
    --lambda-supcon 1.0 `
    --lambda-triplet 0.5 `
    --lambda-entropy 1.0 `
    --lambda-stability 0.5 `
    --lambda-cls 0.5 `
    --lambda-ortho 0.01 `
    --lr 1e-4 `
    --scheduler cosine_restart `
    --min-lr 1e-6 `
    --early-stopping `
    --early-patience 8 `
    --run-name "quick_test" `
    --output-dir outputs

Write-Step "Running evaluation on quick test checkpoint"

& $pythonExe evaluate.py `
    --checkpoint "outputs/neurocrypt_checkpoint.pt" `
    --dataset synthetic `
    --num-users 40 `
    --samples-per-user 12 `
    --output-dir outputs

Write-Step "Running crypto demo"

& $pythonExe crypto_demo.py `
    --checkpoint "outputs/neurocrypt_checkpoint.pt" `
    --dataset synthetic `
    --ecc auto

Write-Step "Quick test complete!"
Write-Host "Check outputs/ for results. If everything looks good, run:" -ForegroundColor Green
Write-Host "  .\train_full_paper.ps1" -ForegroundColor Yellow
Write-Host "on your laptop with the RTX 3050 GPU for full paper-aligned training." -ForegroundColor Green
