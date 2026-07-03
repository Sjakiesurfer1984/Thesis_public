# =============================================================================
# azure_provision_free_tier_test.ps1
#
# Small, cheap smoke test of the full Azure deployment mechanism.
# CPU only, no GPU, 9 jobs total, each capped at 3 epochs, finishes in
# a few minutes once the container starts.
#
# Reuses every resource function from azure_provision.ps1 (dot-sourced
# below); only the config, the CPU startup script, and the orchestration
# differ. All paths are anchored to the repo root via $ProvisionRepoRoot,
# so this runs from any current directory on any PC.
#
# PREREQUISITE: run .\scripts\setup.ps1 once in a fresh folder.
#
# Usage:
#   .\scripts\azure_provision_free_tier_test.ps1
# =============================================================================

. "$PSScriptRoot\azure_provision.ps1"


function New-CpuTestStartupScript {
    <#
    CPU smoke-test startup script. Built as an array of single lines joined
    with LF. NOT a here-string: here-string markers and backslash line
    continuations kept getting corrupted by editors and zip round-trips,
    producing unparseable scripts. Single lines cannot be corrupted that way.

    Container output is redirected to /var/log/experiment.log on the VM as
    a local fallback; the primary log is the BlobStorageLogHandler inside
    the container, which flushes to Blob Storage every 30 seconds.
    #>
    param($Config, [string]$DbDsn, [string]$StorageKey)

    $registryName   = $Config.Registry.Name
    $imageTag       = "$registryName.azurecr.io/$($Config.Image.Tag)"
    $storageAccount = $Config.Storage.AccountName
    $dataSource     = $Config.Experiment.DataSource
    $expectedCkpts  = $Config.Experiment.ExpectedCheckpoints
    $endpointUrl    = "https://$storageAccount.blob.core.windows.net"

    $dockerRun = (
        'docker run --rm' +
        " -e MANIFEST_DB_DSN=`"$DbDsn`"" +
        " -e STORAGE_ENDPOINT_URL=`"$endpointUrl`"" +
        " -e STORAGE_ACCESS_KEY=`"$storageAccount`"" +
        " -e STORAGE_SECRET_KEY=`"$StorageKey`"" +
        ' -e WANDB_MODE="disabled"' +
        " $imageTag" +
        ' python scripts/run_experiment.py' +
        ' --infra configs/infrastructure/azure_free_tier_test.yaml' +
        ' --models configs/models/tier1_azure_test.yaml configs/models/tier2_azure_test.yaml configs/models/tier3_azure_test.yaml configs/models/tier4_azure_test.yaml' +
        ' --hyperparameter configs/experiments/hyperparameter_azure_test.yaml' +
        ' --threshold configs/experiments/threshold_azure_test.yaml' +
        ' --walkforward configs/experiments/walkforward_azure_test.yaml' +
        " --data-source $dataSource" +
        " --expected-checkpoints $expectedCkpts" +
        ' > /var/log/experiment.log 2>&1'
    )

    $lines = @(
        '#!/bin/bash',
        'set -e',
        '# Docker from Ubuntu apt repo, not get.docker.com (GPG failures on Azure Ubuntu at boot).',
        'apt-get update',
        'DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io',
        'systemctl enable --now docker',
        'usermod -aG docker azureuser',
        'curl -sL https://aka.ms/InstallAzureCLIDeb | bash',
        'az login --identity',
        "az acr login --name $registryName",
        "docker pull $imageTag",
        $dockerRun
    )

    return ($lines -join "`n")
}


function Build-FreeTierTestConfig {
    param($Secrets)

    # Optional per-person suffix so a second Azure account never collides
    # with existing globally-unique names. Empty by default.
    $sfx = Get-ResourceSuffix -Secrets $Secrets

    return @{
        ResourceGroup = @{
            Name     = "thesis-free-tier-test-rg"
            Location = "australiaeast"
        }
        Registry = @{
            Name = "thesisfreetiertest$sfx"
            Sku  = "Basic"
        }
        Image = @{
            Dockerfile = "docker/Dockerfile"
            Tag        = "thesis-pipeline:latest"
        }
        Database = @{
            ServerName    = "thesis-test-db1$sfx"
            DatabaseName  = "manifest"
            AdminUser     = "pgadmin"
            AdminPassword = $Secrets["AZURE_DB_ADMIN_PASSWORD"]
            Sku           = "Standard_B1ms"
            Tier          = "Burstable"
            StorageGb     = 32
        }
        Storage = @{
            AccountName = "thesisfreetiertest$sfx"
            Sku         = "Standard_LRS"
            Containers  = @("thesis-tier1-test", "thesis-tier2-test",
                            "thesis-tier3-test", "thesis-tier4-test")
        }
        VMs = @{
            Count     = 1
            Size      = "Standard_B1s"
            Image     = "Ubuntu2204"
            AdminUser = "azureuser"
        }
        Experiment = @{
            DataSource          = "configs/data_sources/synthetic.yaml"
            ExpectedCheckpoints = 1
        }
    }
}


function Show-BlobLogInstructions {
    <#
    Logs are written to Blob Storage by the experiment itself via
    BlobStorageLogHandler, flushed every 30 seconds. There is no SSH log
    streaming: it was unreliable across Azure images and is unnecessary
    now that the log persists in Blob Storage even after the --rm
    container exits. This just prints how to fetch it.
    #>
    param($Config, [string]$VmName)

    $ip = az vm show `
        --resource-group $Config.ResourceGroup.Name `
        --name           $VmName `
        --show-details   `
        --query          publicIps `
        -o tsv

    Write-Host ""
    Write-Host "=== VM is running ($ip) ===" -ForegroundColor Green
    Write-Host "The experiment log is written to Blob Storage every 30 seconds." -ForegroundColor Yellow
    Write-Host "It persists after the container exits so you can read it any time." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "1. Get the storage key:" -ForegroundColor Cyan
    Write-Host "   az storage account keys list --resource-group $($Config.ResourceGroup.Name) --account-name $($Config.Storage.AccountName) --query `"[0].value`" -o tsv" -ForegroundColor Gray
    Write-Host ""
    Write-Host "2. List the log files:" -ForegroundColor Cyan
    Write-Host "   az storage blob list --account-name $($Config.Storage.AccountName) --container-name thesis-tier1-test --prefix '_logs/' --account-key '<key>' --query '[].name' -o tsv" -ForegroundColor Gray
    Write-Host ""
    Write-Host "3. Download the newest log:" -ForegroundColor Cyan
    Write-Host "   az storage blob download --account-name $($Config.Storage.AccountName) --container-name thesis-tier1-test --name '_logs/<filename>.log' --file ./run.log --account-key '<key>' --output none" -ForegroundColor Gray
    Write-Host ""
    Write-Host "4. When the run is done, download all results:" -ForegroundColor Cyan
    Write-Host "   python scripts/download_azure_results.py --account-name $($Config.Storage.AccountName) --account-key '<key>' --output-dir ./azure_results" -ForegroundColor Gray
    Write-Host ""
    Write-Host "When done, delete everything:" -ForegroundColor Red
    Write-Host "  az group delete --name $($Config.ResourceGroup.Name) --yes" -ForegroundColor Red
}


function Invoke-FreeTierTestProvision {
    $Secrets = Read-EnvFile -Path (Join-Path $ProvisionRepoRoot ".env.azure")
    Assert-SecretsValid -Secrets $Secrets

    # Verify the repo has everything the build needs BEFORE creating any
    # Azure resource or spending any credit.
    Assert-RepoLayout

    $Config = Build-FreeTierTestConfig -Secrets $Secrets

    Push-Location $ProvisionRepoRoot
    try {
        New-ResourceGroup      -Config $Config
        New-ContainerRegistry  -Config $Config
        Publish-DockerImage    -Config $Config

        $dbDsn      = New-DatabaseServer -Config $Config
        $storageKey = New-StorageAccount -Config $Config

        Write-Host "=== CPU smoke-test VM (no GPU) ===" -ForegroundColor Cyan
        $startupScript = New-CpuTestStartupScript -Config $Config -DbDsn $dbDsn -StorageKey $storageKey
        $scriptPath    = Join-Path $ProvisionRepoRoot "scripts\vm_startup_test.sh"
        $startupScript | Out-File -FilePath $scriptPath -Encoding utf8
        New-WorkerVM -Config $Config -VmName "thesis-test-worker-1" -StartupScriptPath $scriptPath

        Write-Host ""
        Write-Host "=== PROVISIONING COMPLETE ===" -ForegroundColor Green
        Write-Host "9 jobs (4 Grid C + 1 Grid B + 4 Grid A) on a single B1s CPU VM." -ForegroundColor Green

        Show-BlobLogInstructions -Config $Config -VmName "thesis-test-worker-1"
    }
    finally {
        Pop-Location
    }
}


# Guard: run only when executed directly, never when dot-sourced.
if ($MyInvocation.InvocationName -ne '.') {
    Invoke-FreeTierTestProvision
}
