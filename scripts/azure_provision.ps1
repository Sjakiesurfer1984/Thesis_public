# =============================================================================
# azure_provision.ps1
#
# Production provisioning entry point AND shared function library.
#
# Structure (each module owns exactly one resource type):
#   scripts/provision/common.ps1     secrets, validation, preflight
#   scripts/provision/registry.ps1   resource group, ACR, docker build/push
#   scripts/provision/database.ps1   PostgreSQL server + manifest database
#   scripts/provision/storage.ps1    blob storage account + containers
#   scripts/provision/vm.ps1         worker VMs, CSE, GPU startup script
#
# Every path is anchored to $ProvisionRepoRoot (computed below from this
# file's own location), so the scripts work from any current directory on
# any PC. Nothing assumes where PowerShell was launched.
#
# Usage (production GPU run):
#   .\scripts\azure_provision.ps1
#
# The smoke test (azure_provision_free_tier_test.ps1) dot-sources this file
# to reuse every function; the guard at the bottom prevents the production
# run from firing when dot-sourced.
# =============================================================================

# Repo root, derived from this script's location. Single source of truth
# for every filesystem path in the provisioning layer.
$ProvisionRepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

# Load the resource modules. Order matters only in that common.ps1 defines
# the preflight the others rely on being available.
. "$PSScriptRoot\provision\common.ps1"
. "$PSScriptRoot\provision\registry.ps1"
. "$PSScriptRoot\provision\database.ps1"
. "$PSScriptRoot\provision\storage.ps1"
. "$PSScriptRoot\provision\vm.ps1"


function Build-ProductionConfig {
    param($Secrets)

    # Optional per-person suffix so a second Azure account never collides
    # with existing globally-unique names. Empty by default.
    $sfx = Get-ResourceSuffix -Secrets $Secrets

    return @{
        ResourceGroup = @{
            Name     = "thesis-rg"
            Location = "australiaeast"
        }
        Registry = @{
            Name = "thesisregistry$sfx"
            Sku  = "Basic"
        }
        Image = @{
            Dockerfile = "docker/Dockerfile"
            Tag        = "thesis-pipeline:latest"
        }
        Database = @{
            ServerName    = "thesis-manifest-db$sfx"
            DatabaseName  = "manifest"
            AdminUser     = "pgadmin"
            AdminPassword = $Secrets["AZURE_DB_ADMIN_PASSWORD"]
            Sku           = "Standard_B1ms"
            Tier          = "Burstable"
            StorageGb     = 32
        }
        Storage = @{
            AccountName = "thesisartifacts$sfx"
            Sku         = "Standard_LRS"
            Containers  = @("thesis-tier1", "thesis-tier2",
                            "thesis-tier3", "thesis-tier4")
        }
        VMs = @{
            Count     = 2
            # NC6s_v3 is retired on Azure. NC8as_T4_v3 (1x T4) is the
            # current low-cost GPU SKU available in australiaeast.
            Size      = "Standard_NC8as_T4_v3"
            Image     = "Ubuntu2204"
            AdminUser = "azureuser"
        }
        Experiment = @{
            DataSource          = "configs/data_sources/sp500_full.yaml"
            ExpectedCheckpoints = 13
            WandbApiKey         = $Secrets["AZURE_WANDB_API_KEY"]
        }
    }
}


function Write-ProvisionSummary {
    param($Config)

    Write-Host ""
    Write-Host "=== PROVISIONING COMPLETE ===" -ForegroundColor Green
    Write-Host "The experiment log is written to Blob Storage every 30 seconds:" -ForegroundColor Yellow
    Write-Host "  container: $($Config.Storage.Containers[0])   prefix: _logs/" -ForegroundColor Gray
    Write-Host ""
    Write-Host "When done, delete everything:" -ForegroundColor Red
    Write-Host "  az group delete --name $($Config.ResourceGroup.Name) --yes" -ForegroundColor Red
}


function Invoke-Provision {
    $Secrets = Read-EnvFile -Path (Join-Path $ProvisionRepoRoot ".env.azure")
    Assert-SecretsValid -Secrets $Secrets

    # Verify the repo has everything the build needs BEFORE creating any
    # Azure resource or spending any credit. Fails loud with the restore
    # command if files are missing.
    Assert-RepoLayout

    $Config = Build-ProductionConfig -Secrets $Secrets

    # Anchor the session to the repo root for the duration of the run so
    # even tools that insist on relative paths behave. Restored afterwards.
    Push-Location $ProvisionRepoRoot
    try {
        New-ResourceGroup      -Config $Config
        New-ContainerRegistry  -Config $Config
        Publish-DockerImage    -Config $Config

        $dbDsn      = New-DatabaseServer -Config $Config
        $storageKey = New-StorageAccount -Config $Config

        New-WorkerFleet -Config $Config -DbDsn $dbDsn -StorageKey $storageKey

        Write-ProvisionSummary -Config $Config
    }
    finally {
        Pop-Location
    }
}


# Guard: only run production provisioning when executed directly, never
# when dot-sourced by the smoke test script.
if ($MyInvocation.InvocationName -ne '.') {
    Invoke-Provision
}
