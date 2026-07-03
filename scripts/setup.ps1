# =============================================================================
# setup.ps1
#
# One-shot bootstrap for a fresh folder on any PC, for any person with
# access to the GitHub repo OR a complete zip snapshot of it.
#
#   1. Unblocks every script (Windows blocks zip-extracted files)
#   2. Sets execution policy for this session
#   3. Checks required tooling: git, az, docker
#   4. Attaches git to the repo (best effort: if git or repo access is
#      missing but all files are present, setup continues in zip mode)
#   5. Restores build-critical files from the repo if the folder is
#      missing any (only possible when git access exists)
#   6. Copies .env.azure.example to .env.azure if absent
#   7. Logs in to Azure CLI if not already logged in
#
# Run via setup.bat so execution policy can never block this script itself:
#   .\scripts\setup.bat
#
# For a different GitHub account or Azure subscription:
#   .\scripts\setup.bat -RepoUrl "https://github.com/OTHER/Thesis.git"
#   .\scripts\setup.bat -Subscription "Azure for Students"
# =============================================================================

param(
    [string]$RepoUrl      = "",
    [string]$Subscription = ""
)

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

# Read the GitHub URL from deployment.yaml unless one was passed explicitly.
# This keeps the repo location in config, not hardcoded in the script.
if ($RepoUrl -eq "") {
    $deploymentPath = Join-Path $repoRoot "configs\deployment.yaml"
    if (Test-Path $deploymentPath) {
        foreach ($line in Get-Content $deploymentPath) {
            if ($line -match '^\s*repo_url:\s*"?([^"]+)"?\s*$') {
                $RepoUrl = $Matches[1].Trim()
                break
            }
        }
    }
    if ($RepoUrl -eq "") {
        $RepoUrl = "https://github.com/Sjakiesurfer1984/Thesis.git"
    }
}

Write-Host ""
Write-Host "=== Bootstrap: $repoRoot ===" -ForegroundColor Cyan
Write-Host "    Repo: $RepoUrl" -ForegroundColor Gray
Write-Host ""

# ---------------------------------------------------------------------------
# 1. Unblock all scripts (fixes 'not digitally signed' after zip extraction)
# ---------------------------------------------------------------------------
Write-Host "1. Unblocking scripts... " -NoNewline -ForegroundColor Yellow
Get-ChildItem -Path (Join-Path $repoRoot "scripts") -Recurse -Include *.ps1, *.bat |
    Unblock-File -ErrorAction SilentlyContinue
Write-Host "done" -ForegroundColor Green

# ---------------------------------------------------------------------------
# 2. Execution policy for the current session
# ---------------------------------------------------------------------------
Write-Host "2. Execution policy... " -NoNewline -ForegroundColor Yellow
try {
    Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process -Force
    Write-Host "Bypass (this session)" -ForegroundColor Green
} catch {
    Write-Host "failed: $_" -ForegroundColor Red
}

# ---------------------------------------------------------------------------
# 3. Required tooling
# ---------------------------------------------------------------------------
Write-Host "3. Tooling..." -ForegroundColor Yellow

$hasGit    = [bool](Get-Command git    -ErrorAction SilentlyContinue)
$hasAz     = [bool](Get-Command az     -ErrorAction SilentlyContinue)
$hasDocker = [bool](Get-Command docker -ErrorAction SilentlyContinue)

if ($hasGit)    { Write-Host "   git    : found" -ForegroundColor Green }
else            { Write-Host "   git    : MISSING - install: winget install --id Git.Git" -ForegroundColor Red }
if ($hasAz)     { Write-Host "   az     : found" -ForegroundColor Green }
else            { Write-Host "   az     : MISSING - install: winget install --id Microsoft.AzureCLI" -ForegroundColor Red }
if ($hasDocker) { Write-Host "   docker : found" -ForegroundColor Green }
else            { Write-Host "   docker : MISSING - install Docker Desktop: https://docker.com/products/docker-desktop" -ForegroundColor Red }

# ---------------------------------------------------------------------------
# 4. Git attach (best effort - zip mode is fine if all files are present)
# ---------------------------------------------------------------------------
Write-Host "4. Git... " -NoNewline -ForegroundColor Yellow

$gitUsable = $false
if ($hasGit) {
    if (-not (Test-Path ".git")) {
        git init 2>$null | Out-Null
        git remote add origin $RepoUrl 2>$null | Out-Null
        git fetch origin main 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) {
            git reset --mixed origin/main 2>$null | Out-Null
            $gitUsable = $true
            Write-Host "initialised and attached to $RepoUrl" -ForegroundColor Green
        } else {
            Write-Host "no access to $RepoUrl - continuing in zip mode" -ForegroundColor Yellow
            Write-Host "   (fine if this folder came from GitHub's Download ZIP or a complete zip)" -ForegroundColor Gray
        }
    } else {
        git fetch origin main 2>$null | Out-Null
        $gitUsable = ($LASTEXITCODE -eq 0)
        Write-Host "already initialised" -ForegroundColor Green
        $currentRemote = (& git remote get-url origin 2>$null)
        if ($currentRemote -and $currentRemote -ne $RepoUrl) {
            Write-Host "   Note: origin is $currentRemote (differs from -RepoUrl parameter)" -ForegroundColor Gray
        }
    }

    $gitHash = (& git rev-parse HEAD 2>$null)
    if ($gitHash) {
        Write-Host "   HEAD: $gitHash" -ForegroundColor Gray
        $dirty = (& git status --porcelain 2>$null)
        if (-not [string]::IsNullOrWhiteSpace(($dirty -join ""))) {
            Write-Host "   Warning: uncommitted changes. The git hash baked into Docker builds" -ForegroundColor Yellow
            Write-Host "   will carry a -dirty suffix. Commit and push before a real run." -ForegroundColor Yellow
        }
    } else {
        Write-Host "   No HEAD. Docker builds will stamp git=unknown." -ForegroundColor Yellow
    }
} else {
    Write-Host "git not installed - zip mode only" -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# 5. Build-critical files (restore from repo if git works, verify otherwise)
# ---------------------------------------------------------------------------
Write-Host "5. Build-critical files... " -NoNewline -ForegroundColor Yellow

$required = @(
    "docker/Dockerfile",
    "pyproject.toml",
    "uv.lock",
    ".gitignore",
    ".env.azure.example",
    "configs/data_sources"
)

$missing = @($required | Where-Object { -not (Test-Path (Join-Path $repoRoot $_)) })

if ($missing.Count -eq 0) {
    Write-Host "all present" -ForegroundColor Green
} elseif ($gitUsable) {
    Write-Host "restoring $($missing.Count) from the repo..." -ForegroundColor Yellow
    foreach ($item in $missing) {
        git checkout origin/main -- $item 2>$null
        if (Test-Path (Join-Path $repoRoot $item)) {
            Write-Host "   restored $item" -ForegroundColor Green
        } else {
            Write-Host "   FAILED to restore $item" -ForegroundColor Red
        }
    }
} else {
    Write-Host "MISSING and no git access to restore from:" -ForegroundColor Red
    foreach ($item in $missing) { Write-Host "   $item" -ForegroundColor Red }
    Write-Host "   Get a complete snapshot: GitHub -> Code -> Download ZIP" -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# 6. .env.azure
# ---------------------------------------------------------------------------
Write-Host "6. .env.azure... " -NoNewline -ForegroundColor Yellow

if (Test-Path ".env.azure") {
    Write-Host "already exists" -ForegroundColor Green
} elseif (Test-Path ".env.azure.example") {
    Copy-Item ".env.azure.example" ".env.azure"
    Write-Host "created from template" -ForegroundColor Green
    Write-Host "   EDIT .env.azure NOW: set a real AZURE_DB_ADMIN_PASSWORD." -ForegroundColor Yellow
    Write-Host "   Running in a second Azure account? Also set AZURE_RESOURCE_SUFFIX" -ForegroundColor Yellow
    Write-Host "   (e.g. your initials) so resource names cannot collide." -ForegroundColor Yellow
} else {
    Write-Host "template missing" -ForegroundColor Red
}

# ---------------------------------------------------------------------------
# 7. Azure CLI login (actually logs in, not just a check)
# ---------------------------------------------------------------------------
Write-Host "7. Azure CLI login... " -NoNewline -ForegroundColor Yellow

if ($hasAz) {
    $account = (az account show --query name -o tsv 2>$null)
    if (-not $account) {
        Write-Host "not logged in - opening browser login..." -ForegroundColor Yellow
        az login --only-show-errors | Out-Null
        $account = (az account show --query name -o tsv 2>$null)
    }
    if ($account) {
        if ($Subscription -and $account -ne $Subscription) {
            az account set --subscription $Subscription 2>$null
            $account = (az account show --query name -o tsv 2>$null)
        }
        Write-Host "active subscription: $account" -ForegroundColor Green
        if (-not $Subscription) {
            Write-Host "   Wrong subscription? Rerun with: .\scripts\setup.bat -Subscription 'Name'" -ForegroundColor Gray
        }
    } else {
        Write-Host "login failed or was cancelled" -ForegroundColor Red
    }
} else {
    Write-Host "az not installed, skipped" -ForegroundColor Red
}

# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "=== Setup complete ===" -ForegroundColor Green
Write-Host ""
Write-Host "Next:" -ForegroundColor Cyan
Write-Host "  1. Check .env.azure has a real password (and a suffix if needed)" -ForegroundColor White
Write-Host "  2. .\scripts\deploy.ps1 -Environment azure_smoke" -ForegroundColor White
Write-Host ""
