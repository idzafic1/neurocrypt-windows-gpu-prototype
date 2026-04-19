param(
    [string]$VenvDir = ".venv",
    [switch]$ForceCpuTorch
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) {
    Write-Host "`n=== $msg ===" -ForegroundColor Cyan
}

function Ensure-Command($name, $installHint) {
    if (-not (Get-Command $name -ErrorAction SilentlyContinue)) {
        throw "$name is required. $installHint"
    }
}

Write-Step "Checking core tools"
Ensure-Command -name "python" -installHint "Install Python 3.11+ from https://www.python.org/downloads/"
Ensure-Command -name "git" -installHint "Install Git from https://git-scm.com/download/win"

Write-Step "Detecting NVIDIA GPU and CUDA support"
$hasNvidiaSmi = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$useGpuTorch = $false
if ($hasNvidiaSmi -and -not $ForceCpuTorch) {
    try {
        $gpuOut = & nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | Select-Object -First 1
        if ($gpuOut) {
            Write-Host "Detected GPU: $gpuOut" -ForegroundColor Green
            $useGpuTorch = $true
        }
    }
    catch {
        Write-Host "nvidia-smi exists but failed to query. Falling back to CPU torch." -ForegroundColor Yellow
    }
}
else {
    Write-Host "No NVIDIA GPU runtime detected or CPU mode forced." -ForegroundColor Yellow
}

Write-Step "Creating virtual environment"
if (-not (Test-Path $VenvDir)) {
    python -m venv $VenvDir
}

$pythonExe = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    throw "Virtual environment python not found at $pythonExe"
}

Write-Step "Upgrading pip tooling"
& $pythonExe -m pip install --upgrade pip setuptools wheel

Write-Step "Installing PyTorch"
if ($useGpuTorch) {
    # CUDA 12.1 wheels are broadly compatible with RTX 3050 laptop setups.
    & $pythonExe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
}
else {
    & $pythonExe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
}

Write-Step "Installing project dependencies"
& $pythonExe -m pip install numpy matplotlib pillow cryptography bchlib scipy scikit-learn tqdm

Write-Step "Verifying torch runtime"
& $pythonExe -c "import torch; print('torch=', torch.__version__); print('cuda_available=', torch.cuda.is_available()); print('device_count=', torch.cuda.device_count())"

Write-Step "Verifying all imports"
& $pythonExe -c "from model import NeuroCryptNet, ModelConfig; from keygen import FuzzyExtractorConfig; from train import SyntheticFingerprintDataset; print('All imports OK')"

Write-Step "Setup complete"
Write-Host "Use this Python interpreter:" -ForegroundColor Green
Write-Host $pythonExe -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Green
Write-Host "  1. Quick test: .\train_quick_test.ps1" -ForegroundColor White
Write-Host "  2. Full training: .\train_full_paper.ps1" -ForegroundColor White
Write-Host "  3. Model reuse info: MODEL_REUSE_GUIDE.md" -ForegroundColor White
