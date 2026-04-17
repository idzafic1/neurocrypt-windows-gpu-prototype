param(
	[string]$VenvDir = ".venv",
	[string]$Dataset = "synthetic",
	[string]$DatasetRoot = "",
	[string]$Backbone = "custom_cnn",
	[switch]$UsePretrainedBackbone,
	[switch]$Grayscale = $true,
	[string]$Seeds = "13,23,33",
	[double]$EpochScale = 1.0,
	[int]$MaxEpochs = 0
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) {
	Write-Host "`n=== $msg ===" -ForegroundColor Cyan
}

$pythonExe = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
	throw "Python venv not found at $pythonExe. Run .\setup_windows11_gpu.ps1 first."
}

Write-Step "Running paper-guided parameter sweep"

$args = @(
	"benchmark_sweep.py",
	"--python-exe", $pythonExe,
	"--output-dir", "outputs",
	"--dataset", $Dataset,
	"--backbone", $Backbone,
	"--seeds", $Seeds,
	"--epoch-scale", "$EpochScale",
	"--max-epochs", "$MaxEpochs"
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

Write-Step "Sweep complete"
Write-Host "Check outputs/sweep_summary.md and outputs/sweep_summary.csv for best params." -ForegroundColor Green

