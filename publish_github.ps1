param(
    [Parameter(Mandatory = $true)]
    [string]$RepoName,
    [string]$Visibility = "public",
    [string]$RemoteName = "origin",
    [string]$CommitMessage = "Initial NeuroCrypt prototype with auto-setup and tuning",
    [switch]$SkipOutputs
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) {
    Write-Host "`n=== $msg ===" -ForegroundColor Cyan
}

function Invoke-CheckedNative([string]$Command, [string[]]$Arguments) {
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: $Command $($Arguments -join ' ')"
    }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "git not found. Install Git first."
}

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    Write-Step "Installing GitHub CLI via winget"
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "gh not found and winget unavailable. Install GitHub CLI manually: https://cli.github.com/"
    }
    winget install --id GitHub.cli --source winget --accept-source-agreements --accept-package-agreements
}

Write-Step "Checking GitHub authentication"
$authOk = $true
try {
    gh auth status | Out-Null
    if ($LASTEXITCODE -ne 0) {
        $authOk = $false
    }
}
catch {
    $authOk = $false
}

if (-not $authOk) {
    throw "GitHub CLI is not authenticated. Run 'gh auth login' first, then rerun this script."
}

Write-Step "Preparing git repository"
if (-not (Test-Path ".git")) {
    Invoke-CheckedNative -Command "git" -Arguments @("init")
}

if (-not (Test-Path ".gitignore")) {
    @"
.venv/
__pycache__/
*.pyc
outputs/*.pt
outputs/*.png
outputs/*.json
outputs/*.csv
"@ | Set-Content -Path ".gitignore" -Encoding UTF8
}

if ($SkipOutputs) {
    Invoke-CheckedNative -Command "git" -Arguments @("add", ".")
}
else {
    Invoke-CheckedNative -Command "git" -Arguments @("add", ".")
}

try {
    & git commit -m $CommitMessage
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Commit may already exist or nothing changed; continuing." -ForegroundColor Yellow
    }
}
catch {
    Write-Host "Commit may already exist or nothing changed; continuing." -ForegroundColor Yellow
}

Write-Step "Creating GitHub repository and pushing"
$currentRemotes = git remote
if ($currentRemotes -notcontains $RemoteName) {
    Invoke-CheckedNative -Command "gh" -Arguments @("repo", "create", $RepoName, "--$Visibility", "--source", ".", "--remote", $RemoteName, "--push")
}
else {
    Invoke-CheckedNative -Command "git" -Arguments @("branch", "-M", "main")
    Invoke-CheckedNative -Command "git" -Arguments @("push", "-u", $RemoteName, "main")
}

Write-Step "Publish complete"
Invoke-CheckedNative -Command "gh" -Arguments @("repo", "view", "--web")
