param(
    [string]$RequiredVersion = "3.11",
    [switch]$ForceReinstall
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) {
    Write-Host "`n=== $msg ===" -ForegroundColor Cyan
}

function Get-PythonVersion {
    $py = Get-Command py -ErrorAction SilentlyContinue
    if (-not $py) {
        return ""
    }
    try {
        $out = & py -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
        return $out.Trim()
    }
    catch {
        return ""
    }
}

$current = Get-PythonVersion
if ($current -and $current.StartsWith($RequiredVersion) -and -not $ForceReinstall) {
    Write-Host "Python $current already installed and compatible." -ForegroundColor Green
    exit 0
}

Write-Step "Installing Python $RequiredVersion via winget"
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    throw "winget not found. Install App Installer from Microsoft Store, then rerun."
}

$packageId = "Python.Python.3.11"
$wingetArgs = @(
    "install",
    "--id", $packageId,
    "--source", "winget",
    "--accept-source-agreements",
    "--accept-package-agreements"
)
if ($ForceReinstall) {
    $wingetArgs += "--force"
}

winget @wingetArgs
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install Python via winget"
}

Write-Step "Verifying installed Python"
$newVersion = Get-PythonVersion
if (-not $newVersion.StartsWith($RequiredVersion)) {
    throw "Expected Python $RequiredVersion.x, but got '$newVersion'"
}

Write-Host "Installed Python version: $newVersion" -ForegroundColor Green
Write-Host "Next: run .\install_modules_windows11.ps1" -ForegroundColor Green
