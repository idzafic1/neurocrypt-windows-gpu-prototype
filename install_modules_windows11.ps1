param(
    [string]$VenvDir = ".venv",
    [switch]$ForceCpuTorch,
    [switch]$RecreateVenv
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) {
    Write-Host "`n=== $msg ===" -ForegroundColor Cyan
}

function Ensure-Command($name, $hint) {
    if (-not (Get-Command $name -ErrorAction SilentlyContinue)) {
        throw "$name is required. $hint"
    }
}

Write-Step "Checking prerequisites"
Ensure-Command -name "py" -hint "Run .\install_python_windows11.ps1 first"

if ($RecreateVenv -and (Test-Path $VenvDir)) {
    Write-Step "Removing existing virtual environment"
    Remove-Item -Recurse -Force $VenvDir
}

Write-Step "Creating virtual environment with Python 3.11"
if (-not (Test-Path $VenvDir)) {
    py -3.11 -m venv $VenvDir
}

$pythonExe = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    throw "Virtual environment python not found at $pythonExe"
}

Write-Step "Upgrading pip tooling"
& $pythonExe -m pip install --upgrade pip setuptools wheel

Write-Step "Detecting NVIDIA runtime"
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
        Write-Host "nvidia-smi query failed; using CPU torch" -ForegroundColor Yellow
    }
}

Write-Step "Installing PyTorch"
if ($useGpuTorch) {
    & $pythonExe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
}
else {
    & $pythonExe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
}

Write-Step "Installing project modules"
& $pythonExe -m pip install -r requirements.txt

Write-Step "Verifying environment"
& $pythonExe -c "import sys, torch; print('python=', sys.version); print('torch=', torch.__version__); print('cuda_available=', torch.cuda.is_available())"

Write-Host "Environment ready. Next: .\run_paper_sweep.ps1 or .\run_experiments.ps1" -ForegroundColor Green
