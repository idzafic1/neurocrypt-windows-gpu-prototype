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
}
catch {
    $authOk = $false
}

if (-not $authOk) {
    Write-Host "You are not logged into GitHub CLI yet." -ForegroundColor Yellow
    Write-Host "Running: gh auth login" -ForegroundColor Yellow
    gh auth login
}

Write-Step "Preparing git repository"
if (-not (Test-Path ".git")) {
    git init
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
    git add .
}
else {
    git add .
}

try {
    git commit -m $CommitMessage
}
catch {
    Write-Host "Commit may already exist or nothing changed; continuing." -ForegroundColor Yellow
}

Write-Step "Creating GitHub repository and pushing"
$currentRemotes = git remote
if ($currentRemotes -notcontains $RemoteName) {
    gh repo create $RepoName --$Visibility --source . --remote $RemoteName --push
}
else {
    git branch -M main
    git push -u $RemoteName main
}

Write-Step "Publish complete"
gh repo view --web
