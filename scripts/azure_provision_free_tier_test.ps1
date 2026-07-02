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
# Install Docker from Ubuntu's own apt repo, not get.docker.com.
# get.docker.com has intermittent GPG signature failures on Azure Ubuntu
# images during first boot; docker.io from Ubuntu's own repo has no such
# problem, no external key servers involved.
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io
systemctl enable --now docker
usermod -aG docker azureuser

curl -sL https://aka.ms/InstallAzureCLIDeb | bash

az login --identity
az acr login --name $registryName
docker pull $imageTag

# No --gpus flag: plain CPU docker run.
# --rm auto-removes the container when it exits so a failed run leaves
# a clean VM for the next retry rather than a stopped container.
docker run --rm \
    -e MANIFEST_DB_DSN="$DbDsn" \
    -e STORAGE_ENDPOINT_URL="https://$storageAccount.blob.core.windows.net" \
    -e STORAGE_ACCESS_KEY="$storageAccount" \
    -e STORAGE_SECRET_KEY="$StorageKey" \
    -e WANDB_MODE="disabled" \
    $imageTag \
    python scripts/run_experiment.py \
        --infra configs/infrastructure/azure_free_tier_test.yaml \
        --models configs/models/tier1_azure_test.yaml configs/models/tier2_azure_test.yaml \
                 configs/models/tier3_azure_test.yaml configs/models/tier4_azure_test.yaml \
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
            ServerName    = "thesis-test-db1"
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


function Wait-AndStreamLogs {
    <#
    Streams live logs from the Azure VM directly to this terminal.

    WHY ONE PERSISTENT SSH SESSION INSTEAD OF POLLING:
    The old approach opened a new SSH connection every 10 seconds to run
    docker ps -q. That gave you a silent counter and nothing else. This
    version opens one SSH connection as soon as the VM is reachable, then
    runs a bash script on the VM that:

    1. Tails the Custom Script Extension log live so you see every line of
       the startup script (apt-get install, docker pull progress, etc.).
    2. Waits for the Docker daemon using "docker events" which is genuinely
       event-driven: it blocks until the container-start event fires rather
       than polling every N seconds.
    3. Kills the log tail and switches straight to docker logs -f the
       moment the container starts.

    One connection. Full visibility. No polling after SSH is established.
    #>
    param($Config, [string]$VmName)

    $ip = az vm show `
        --resource-group $Config.ResourceGroup.Name `
        --name           $VmName `
        --show-details   `
        --query          publicIps `
        -o tsv

    Write-Host ""
    Write-Host "=== Waiting for VM to be reachable ($ip) ===" -ForegroundColor Cyan
    Write-Host "The VM is booting. SSH will be available in 1-2 minutes." -ForegroundColor Yellow
    Write-Host "Once connected, the startup log streams live. Press Ctrl+C to stop watching." -ForegroundColor Yellow

    # Poll for SSH - this is unavoidable since the VM is still booting.
    # Once connected we stay connected: no more polling after this point.
    $sshReady = $false
    for ($i = 0; $i -lt 60; $i++) {
        $test = ssh -o "ConnectTimeout=5" -o "StrictHostKeyChecking=no" `
            -o "BatchMode=yes" "azureuser@$ip" "echo ready" 2>$null
        if ($test -eq "ready") { $sshReady = $true; break }
        Start-Sleep -Seconds 10
        $elapsed = $i * 10
        Write-Host "  waiting for SSH... ($([math]::Floor($elapsed / 60))m $($elapsed % 60)s)" -ForegroundColor Gray
    }

    if (-not $sshReady) {
        Write-Host "SSH not available after 10 minutes. Check VM in the portal." -ForegroundColor Red
        Write-Host "Manual: ssh azureuser@$ip then: sudo tail -f /var/log/azure/custom-script/handler.log"
        return
    }

    Write-Host "  SSH ready. Opening persistent session..." -ForegroundColor Gray
    Write-Host ""
    Write-Host "=== Startup log (live) ===" -ForegroundColor Cyan
    Write-Host ""

    # The remote script runs entirely on the VM in one persistent SSH session:
    #
    # 1. Tails the CSE log so you see docker install + image pull in real time.
    # 2. Waits for the Docker daemon with "docker info" (2s poll, on the VM).
    # 3. Uses "docker events" (event-driven, blocks until container starts).
    #    Falls back to docker ps -q in case the container started before
    #    docker events began listening (race condition guard).
    # 4. Kills the log tail, streams docker logs -f for the experiment output.
    #
    # base64-encode the script to avoid shell quoting issues across SSH.
    $remoteScript = @'
#!/bin/bash
# Tail the startup log live so progress is visible immediately.
sudo tail -f /var/log/azure/custom-script/handler.log 2>/dev/null &
LOG_PID=$!

# Wait for Docker daemon to be ready (installs in the background).
until docker info >/dev/null 2>&1; do sleep 2; done

# Check if container already started (race condition guard).
CID=$(docker ps -q 2>/dev/null | head -1)

# If not yet running, wait for the start event. This is event-driven:
# docker events blocks until a container-start event fires.
if [ -z "$CID" ]; then
    CID=$(docker events         --filter type=container         --filter event=start         --format "{{.ID}}"         2>/dev/null | head -1)
fi

# Done with startup log.
kill $LOG_PID 2>/dev/null
wait $LOG_PID 2>/dev/null

echo ""
echo "=== Container $CID started - streaming experiment logs ==="
echo ""
exec docker logs -f "$CID" 2>&1
'@

    # Encode as base64 with LF line endings so the script survives SSH quoting.
    $lf     = $remoteScript -replace "`r`n", "`n"
    $bytes  = [System.Text.Encoding]::UTF8.GetBytes($lf)
    $b64    = [Convert]::ToBase64String($bytes)

    # -t allocates a pseudo-terminal so Ctrl+C propagates cleanly to the
    # remote process. echo ... | base64 -d | bash runs the script without
    # needing to transfer a file.
    ssh -t "azureuser@$ip" "echo '$b64' | base64 -d | bash"

    Write-Host ""
    Write-Host "=== Log stream ended ===" -ForegroundColor Cyan
    Write-Host "When done, delete everything:" -ForegroundColor Red
    Write-Host "  az group delete --name $($Config.ResourceGroup.Name) --yes" -ForegroundColor Red
}

    Write-Host ""
    Write-Host "=== Log stream ended ===" -ForegroundColor Cyan
    Write-Host "When done, delete everything:" -ForegroundColor Red
    Write-Host "  az group delete --name $($Config.ResourceGroup.Name) --yes" -ForegroundColor Red
}


function Invoke-FreeTierTestProvision {
    $Secrets = Read-EnvFile -Path "$PSScriptRoot\..\.env.azure"
    Assert-SecretsValid -Secrets $Secrets

    $Config = Build-FreeTierTestConfig -Secrets $Secrets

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
    Write-Host "=== PROVISIONING COMPLETE ===" -ForegroundColor Green
    Write-Host "9 jobs (4 Grid C + 1 Grid B + 4 Grid A) on a single B1s CPU VM." -ForegroundColor Green

    # Transition directly into log streaming. No second terminal needed.
    Wait-AndStreamLogs -Config $Config -VmName "thesis-test-worker-1"
}


Invoke-FreeTierTestProvision




