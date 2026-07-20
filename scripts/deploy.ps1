# =============================================================================
# deploy.ps1
#
# The single entry point for every deployment. One flag picks the target:
#
#   .\scripts\deploy.ps1 -Environment local
#   .\scripts\deploy.ps1 -Environment azure_smoke
#   .\scripts\deploy.ps1 -Environment azure_production
#
# Everything it needs comes from configs/deployment.yaml and .env.azure.
# No tier numbers, resource names, usernames, or config paths are hardcoded
# here. Adding a Tier 5 or a new environment is a config edit, not a code
# edit.
#
# What it does, in order:
#   1. Reads deployment.yaml for the selected environment
#   2. Reads secrets from .env.azure
#   3. Verifies repo layout (auto-restores from git if files are missing)
#   4. LOCAL: runs docker compose. Done.
#      AZURE: checks az + docker, logs in, provisions everything, runs.
#
# Prerequisites are checked with actionable errors, never a bare failure.
# =============================================================================

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("local", "azure_smoke", "azure_production")]
    [string]$Environment,

    [string]$Subscription = ""
)

$ProvisionRepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

. "$PSScriptRoot\provision\common.ps1"
. "$PSScriptRoot\provision\deployment.ps1"
. "$PSScriptRoot\provision\registry.ps1"
. "$PSScriptRoot\provision\database.ps1"
. "$PSScriptRoot\provision\storage.ps1"
. "$PSScriptRoot\provision\vm.ps1"

Write-Host ""
Write-Host "=== Deploy: $Environment ===" -ForegroundColor Cyan
Write-Host ""


function Assert-Command {
    <#
    Verifies a required CLI tool is on PATH. On failure, prints an
    actionable install suggestion instead of a bare "not found".
    #>
    param([string]$Name, [string]$InstallHint)

    if (Get-Command $Name -ErrorAction SilentlyContinue) {
        Write-Host "  $Name : found" -ForegroundColor Green
        return $true
    }
    Write-Host "  $Name : MISSING" -ForegroundColor Red
    Write-Host "    $InstallHint" -ForegroundColor Yellow
    return $false
}


function Assert-AzureLogin {
    <#
    Ensures the user is logged in to Azure and, if a subscription was
    named, that it is active. Performs the login (opens browser) rather
    than only reporting the problem. Actionable errors throughout.
    #>
    param([string]$Subscription)

    $account = (az account show --query name -o tsv 2>$null)
    if (-not $account) {
        Write-Host "  not logged in - opening browser login..." -ForegroundColor Yellow
        az login --only-show-errors | Out-Null
        $account = (az account show --query name -o tsv 2>$null)
    }
    if (-not $account) {
        throw "Azure login failed or was cancelled. Run 'az login' manually and retry."
    }
    if ($Subscription -and $account -ne $Subscription) {
        Write-Host "  switching to subscription '$Subscription'..." -ForegroundColor Yellow
        az account set --subscription $Subscription 2>$null
        # Verify by comparing against BOTH name and id, because the caller may
        # pass either. az account show --query name returns the name, so a
        # caller who passed a subscription ID would otherwise never match and
        # this check would throw even though the switch succeeded.
        $curName = (az account show --query name -o tsv 2>$null)
        $curId   = (az account show --query id   -o tsv 2>$null)
        if ($curName -ne $Subscription -and $curId -ne $Subscription) {
            throw "Could not switch to subscription '$Subscription'. Check the name with 'az account list -o table'."
        }
        $account = $curName
    }
    Write-Host "  Azure subscription: $account" -ForegroundColor Green
}


# ---------------------------------------------------------------------------
# Common preflight: secrets, repo layout
# ---------------------------------------------------------------------------
$Secrets = Read-EnvFile -Path (Join-Path $ProvisionRepoRoot ".env.azure")
Assert-SecretsValid -Secrets $Secrets
Assert-RepoLayout

$Config = Build-DeploymentConfig -Environment $Environment -Secrets $Secrets


# ---------------------------------------------------------------------------
# LOCAL: docker compose, no Azure
# ---------------------------------------------------------------------------
if ($Config.Target -eq "local") {

    Write-Host "=== Local smoke test (Docker Compose) ===" -ForegroundColor Cyan
    Write-Host "Tooling:" -ForegroundColor Yellow
    if (-not (Assert-Command -Name "docker" -InstallHint "Install Docker Desktop: https://docker.com/products/docker-desktop")) {
        throw "Docker is required for the local smoke test."
    }

    $composeFile = Join-Path $ProvisionRepoRoot $Config.Compose.File
    if (-not (Test-Path $composeFile)) {
        throw "Compose file not found: $composeFile"
    }

    Write-Host ""
    Write-Host "Running: docker compose -f $($Config.Compose.File) up --build" -ForegroundColor Gray
    Write-Host "Logs stream here. Ctrl+C stops. Results land in local MinIO (http://localhost:9001)." -ForegroundColor Gray
    Write-Host ""

    Push-Location $ProvisionRepoRoot
    try {
        docker compose -f $Config.Compose.File up --build
    }
    finally {
        Pop-Location
    }
    return
}


# ---------------------------------------------------------------------------
# AZURE: full provisioning
# ---------------------------------------------------------------------------
Write-Host "=== Azure deployment ($Environment) ===" -ForegroundColor Cyan
Write-Host "Tooling:" -ForegroundColor Yellow
$okAz     = Assert-Command -Name "az"     -InstallHint "Install: winget install --id Microsoft.AzureCLI"
$okDocker = Assert-Command -Name "docker" -InstallHint "Install Docker Desktop: https://docker.com/products/docker-desktop"
if (-not ($okAz -and $okDocker)) {
    throw "Missing required tooling. Install the tools above and retry."
}

Write-Host "Azure login:" -ForegroundColor Yellow
Assert-AzureLogin -Subscription $Subscription

Push-Location $ProvisionRepoRoot
try {
    New-ResourceGroup      -Config $Config
    New-ContainerRegistry  -Config $Config
    $imageRef = Publish-DockerImage -Config $Config

    $dbDsn      = New-DatabaseServer -Config $Config
    $storageKey = New-StorageAccount -Config $Config

    New-WorkerFleet -Config $Config -DbDsn $dbDsn -StorageKey $storageKey -ImageRef $imageRef

    Write-Host ""
    Write-Host "=== DEPLOYMENT COMPLETE ($Environment) ===" -ForegroundColor Green
    Write-Host "Experiment log flushes to Blob Storage every 30 seconds:" -ForegroundColor Yellow
    Write-Host "  container: $($Config.Storage.Containers[0])   prefix: _logs/" -ForegroundColor Gray
    Write-Host ""
    Write-Host "Download results when done:" -ForegroundColor Yellow
    Write-Host "  python scripts/helpers/download_azure_results.py --account-name $($Config.Storage.AccountName) --account-key '<key>' --output-dir ./azure_results" -ForegroundColor Gray
    Write-Host ""
    Write-Host "Stop compute billing (results preserved):" -ForegroundColor Yellow
    Write-Host "  .\scripts\azure_teardown.ps1 -ResourceGroup $($Config.ResourceGroup.Name) -DbServerName $($Config.Database.ServerName)" -ForegroundColor Gray
    Write-Host "Delete everything:" -ForegroundColor Red
    Write-Host "  az group delete --name $($Config.ResourceGroup.Name) --yes" -ForegroundColor Red
}
finally {
    Pop-Location
}
