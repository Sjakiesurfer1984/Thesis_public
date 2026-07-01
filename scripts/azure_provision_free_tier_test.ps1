# =============================================================================
# azure_provision_free_tier_test.ps1
#
# Tiny, free-tier-eligible smoke test of the Azure deployment mechanism.
# CPU only, no GPU, 9 jobs total, should finish in a few minutes.
#
# PREREQUISITE: copy .env.azure.example to .env.azure and set a real
# AZURE_DB_ADMIN_PASSWORD. This script reads it via Read-EnvFile, which is
# loaded by dot-sourcing azure_provision.ps1 below.
#
# Usage (one command from repo root):
#   .\scripts\azure_provision_free_tier_test.ps1
# =============================================================================

# Dot-source the production script. This loads shared functions ONLY --
# no secrets are read, no Azure calls are made, no config is built.
# Invoke-Provision is NOT called because of the guard at the bottom of
# azure_provision.ps1.
. "$PSScriptRoot\azure_provision.ps1"


function New-CpuTestStartupScript {
    param($Config, [string]$DbDsn, [string]$StorageKey)

    $registryName   = $Config.Registry.Name
    $imageTag       = "$registryName.azurecr.io/$($Config.Image.Tag)"
    $storageAccount = $Config.Storage.AccountName
    $dataSource     = $Config.Experiment.DataSource
    $expectedCkpts  = $Config.Experiment.ExpectedCheckpoints

    return @"
#!/bin/bash
set -e

# Docker only. No NVIDIA toolkit -- this VM has no GPU.
curl -fsSL https://get.docker.com | sh
usermod -aG docker azureuser

curl -sL https://aka.ms/InstallAzureCLIDeb | bash

az login --identity
az acr login --name $registryName
docker pull $imageTag

# No --gpus flag: plain CPU docker run.
docker run \
    -e MANIFEST_DB_DSN="$DbDsn" \
    -e STORAGE_ENDPOINT_URL="https://$storageAccount.blob.core.windows.net" \
    -e STORAGE_ACCESS_KEY="$storageAccount" \
    -e STORAGE_SECRET_KEY="$StorageKey" \
    -e WANDB_MODE="disabled" \
    $imageTag \
    python scripts/run_experiment.py \
        --infra configs/infrastructure/azure_free_tier_test.yaml \
        --models configs/models/tier1.yaml configs/models/tier2.yaml \
                 configs/models/tier3.yaml configs/models/tier4.yaml \
        --hyperparameter configs/experiments/hyperparameter_azure_test.yaml \
        --threshold      configs/experiments/threshold_azure_test.yaml \
        --walkforward    configs/experiments/walkforward_azure_test.yaml \
        --data-source    $dataSource \
        --expected-checkpoints $expectedCkpts
"@
}


function Build-FreeTierTestConfig {
    param($Secrets)

    return @{
        ResourceGroup = @{
            Name     = "thesis-free-tier-test-rg"
            Location = "australiaeast"
        }
        Registry = @{
            Name = "thesisfreetiertest"   # must be globally unique in Azure
            Sku  = "Basic"
        }
        Image = @{
            Dockerfile = "docker/Dockerfile"
            Tag        = "thesis-pipeline:latest"
        }
        Database = @{
            ServerName    = "thesis-test-db"
            DatabaseName  = "manifest"
            AdminUser     = "pgadmin"
            AdminPassword = $Secrets["AZURE_DB_ADMIN_PASSWORD"]
            Sku           = "Standard_B1ms"   # free-tier-eligible
            Tier          = "Burstable"
            StorageGb     = 32
        }
        Storage = @{
            AccountName = "thesisfreetiertest"   # must be globally unique in Azure
            Sku         = "Standard_LRS"
            Containers  = @("thesis-tier1-test", "thesis-tier2-test",
                            "thesis-tier3-test", "thesis-tier4-test")
        }
        VMs = @{
            Count     = 1
            Size      = "Standard_B1s"   # free-tier-eligible CPU VM
            Image     = "Ubuntu2204"
            AdminUser = "azureuser"
        }
        Experiment = @{
            DataSource          = "configs/data_sources/synthetic.yaml"
            ExpectedCheckpoints = 1
        }
    }
}


function Invoke-FreeTierTestProvision {
    # Read and validate secrets (same file, same rules as production).
    $Secrets = Read-EnvFile -Path "$PSScriptRoot\..\.env.azure"
    Assert-SecretsValid -Secrets $Secrets

    # Build the test-specific config (smaller VM, CPU-only, test buckets).
    $Config = Build-FreeTierTestConfig -Secrets $Secrets

    # Reuse all shared resource-creation functions from azure_provision.ps1.
    New-ResourceGroup      -Config $Config
    New-ContainerRegistry  -Config $Config
    Publish-DockerImage    -Config $Config

    $dbDsn      = New-DatabaseServer -Config $Config
    $storageKey = New-StorageAccount -Config $Config

    Write-Host "=== CPU smoke-test VM (no GPU) ===" -ForegroundColor Cyan
    $startupScript = New-CpuTestStartupScript -Config $Config -DbDsn $dbDsn -StorageKey $storageKey
    $scriptPath    = ".\scripts\vm_startup_test.sh"
    $startupScript | Out-File -FilePath $scriptPath -Encoding utf8
    New-WorkerVM -Config $Config -VmName "thesis-test-worker-1" -StartupScriptPath $scriptPath

    Write-Host ""
    Write-Host "=== FREE-TIER TEST PROVISIONING COMPLETE ===" -ForegroundColor Green
    Write-Host "9 jobs (4 Grid C + 1 Grid B + 4 Grid A) on a single B1s CPU VM." -ForegroundColor Green
    Write-Host "VM is booting and will start training automatically." -ForegroundColor Green
    Write-Host ""
    Write-Host "Check progress:" -ForegroundColor Yellow
    Write-Host "  az postgres flexible-server execute --name $($Config.Database.ServerName) --admin-user $($Config.Database.AdminUser) --admin-password '<password>' --database-name manifest --querytext ""SELECT status, count(*) FROM manifest GROUP BY status;""" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "When done, DELETE EVERYTHING:" -ForegroundColor Red
    Write-Host "  az group delete --name $($Config.ResourceGroup.Name) --yes" -ForegroundColor Red
}


Invoke-FreeTierTestProvision
