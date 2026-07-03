# =============================================================================
# scripts/provision/common.ps1
#
# Shared plumbing for all provisioning: secrets, validation, preflight.
# Loaded by scripts/azure_provision.ps1. Never run this file directly.
# All functions reference $ProvisionRepoRoot, which the loader computes
# from its own location, so nothing here depends on the caller's CWD.
# =============================================================================


function Read-EnvFile {
    param([string]$Path)

    if (-not (Test-Path $Path)) {
        throw "Missing $Path -- copy .env.azure.example to $Path and fill in real values."
    }

    $secrets = @{}
    foreach ($line in Get-Content $Path) {
        $trimmed = $line.Trim()
        if ($trimmed -eq "" -or $trimmed.StartsWith("#")) { continue }
        $idx = $trimmed.IndexOf("=")
        if ($idx -lt 1) { continue }
        $key   = $trimmed.Substring(0, $idx).Trim()
        $value = $trimmed.Substring($idx + 1).Trim()
        $secrets[$key] = $value
    }
    return $secrets
}


function Assert-SecretsValid {
    param($Secrets)

    $password = $Secrets["AZURE_DB_ADMIN_PASSWORD"]
    if ([string]::IsNullOrWhiteSpace($password) -or $password -eq "ChangeThisToAStrongPassword123!") {
        throw "AZURE_DB_ADMIN_PASSWORD in .env.azure is missing or still the template value. Set a real password."
    }
}


function Get-ResourceSuffix {
    <#
    Registry names, storage account names, and database server names are
    globally unique across ALL of Azure, not just within a subscription.
    While one person's resources exist, a second person running the same
    script in their own account hits name-taken failures. The optional
    AZURE_RESOURCE_SUFFIX in .env.azure (e.g. someone's initials) is
    appended to those names so two accounts can never collide.

    Constraints come from the strictest consumer, the storage account:
    lowercase letters and digits only, and short enough to stay under the
    24-character account name cap.
    #>
    param($Secrets)

    $suffix = ""
    if ($Secrets.ContainsKey("AZURE_RESOURCE_SUFFIX")) {
        $suffix = "$($Secrets['AZURE_RESOURCE_SUFFIX'])".Trim().ToLower()
    }
    if ($suffix -eq "") { return "" }
    if ($suffix -notmatch '^[a-z0-9]{1,6}$') {
        throw "AZURE_RESOURCE_SUFFIX must be 1-6 lowercase letters or digits (got '$suffix')."
    }
    return $suffix
}


function Assert-RepoLayout {
    <#
    Preflight: verifies every file the provisioning process depends on
    actually exists before any Azure resource is touched or any money is
    spent. If files are missing (the classic cause: extracting a zip that
    was built from codebase.txt, which never contained non-code files),
    it first tries to restore them from the git remote automatically,
    then re-checks, and only then fails with the exact manual command.
    #>
    param()

    $required = @(
        "docker/Dockerfile",
        "pyproject.toml",
        "uv.lock",
        "scripts/run_experiment.py",
        "configs/infrastructure",
        "configs/models",
        "configs/experiments"
    )

    $missing = @($required | Where-Object { -not (Test-Path (Join-Path $ProvisionRepoRoot $_)) })

    if ($missing.Count -gt 0 -and (Test-Path (Join-Path $ProvisionRepoRoot ".git"))) {
        Write-Host "Preflight: missing $($missing.Count) required file(s). Attempting restore from git..." -ForegroundColor Yellow
        foreach ($item in $missing) {
            git -C $ProvisionRepoRoot checkout origin/main -- $item 2>$null
        }
        $missing = @($required | Where-Object { -not (Test-Path (Join-Path $ProvisionRepoRoot $_)) })
    }

    if ($missing.Count -gt 0) {
        Write-Host ""
        Write-Host "PREFLIGHT FAILED. Missing required files:" -ForegroundColor Red
        foreach ($item in $missing) { Write-Host "  $item" -ForegroundColor Red }
        Write-Host ""
        Write-Host "Restore them from GitHub with:" -ForegroundColor Yellow
        Write-Host "  git checkout origin/main -- $($missing -join ' ')" -ForegroundColor Gray
        throw "Repo layout incomplete. Nothing was provisioned."
    }

    # A present-but-empty Dockerfile produces the misleading buildx error
    # 'transferring dockerfile: 2B ... no such file or directory'. Catch it
    # here with a clear message instead.
    $dockerfile = Join-Path $ProvisionRepoRoot "docker/Dockerfile"
    if ((Get-Item $dockerfile).Length -lt 200) {
        throw "docker/Dockerfile exists but is empty or truncated. Restore it: git checkout origin/main -- docker/Dockerfile"
    }

    Write-Host "Preflight OK: repo layout complete at $ProvisionRepoRoot" -ForegroundColor Green
}
