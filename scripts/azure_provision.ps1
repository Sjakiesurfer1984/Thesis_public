# =============================================================================
# azure_provision.ps1
#
# SOLID-compliant Azure infrastructure provisioner.
#
# Structure mirrors the Python training pipeline:
#   - Config hashtable = YAML config files (single source of truth)
#   - One function per Azure resource = one class per concern (SRP)
#   - Invoke-Provision = ExperimentRunner (orchestrator, knows sequence only)
#   - Each resource function takes only what it needs (ISP)
#   - New resource types = new functions, nothing else changes (OCP)
#
# PREREQUISITE: copy .env.azure.example to .env.azure (repo root) and set
# a real AZURE_DB_ADMIN_PASSWORD. .env.azure is gitignored and never
# committed.
#
# Usage:
#   .\scripts\azure_provision.ps1
#
# Adding a worker mid-run:
#   . .\scripts\azure_provision.ps1        # dot-source: loads functions only
#   $Secrets = Read-EnvFile -Path ".env.azure"
#   $Config  = Build-ProductionConfig -Secrets $Secrets
#   New-WorkerVM -Config $Config -VmName "thesis-worker-3" -StartupScriptPath ".\scripts\vm_startup.sh"
# =============================================================================


# =============================================================================
# FUNCTION: Read-EnvFile
# Loads a KEY=value secrets file into a hashtable. Module-level so it is
# available to any script that dot-sources this file.
# =============================================================================
function Read-EnvFile {
    param([string]$Path)

    if (-not (Test-Path $Path)) {
        throw "Missing $Path -- copy .env.azure.example to $Path and fill in real values."
    }

    $envVars = @{}
    Get-Content $Path | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $key, $value = $line -split "=", 2
            $envVars[$key.Trim()] = $value.Trim()
        }
    }
    return $envVars
}


# =============================================================================
# FUNCTION: Assert-SecretsValid
# Fails loudly if any required secret is missing or still a placeholder.
# =============================================================================
function Assert-SecretsValid {
    param($Secrets)

    if ([string]::IsNullOrWhiteSpace($Secrets["AZURE_DB_ADMIN_PASSWORD"]) -or
        $Secrets["AZURE_DB_ADMIN_PASSWORD"] -eq "ChangeThisToAStrongPassword123!") {
        throw "AZURE_DB_ADMIN_PASSWORD in .env.azure is still the example placeholder. Set a real password before provisioning."
    }
}


# =============================================================================
# FUNCTION: Build-ProductionConfig
# Constructs the production $Config hashtable from secrets. Separated so the
# config is never built until after secrets are validated.
# =============================================================================
function Build-ProductionConfig {
    param($Secrets)

    return @{
        ResourceGroup = @{
            Name     = "thesis-rg"
            Location = "australiaeast"
        }
        Registry = @{
            Name = "thesisregistrytv"   # must be globally unique in Azure
            Sku  = "Basic"
        }
        Image = @{
            Dockerfile = "docker/Dockerfile"
            Tag        = "thesis-pipeline:latest"
        }
        Database = @{
            ServerName    = "thesis-manifest-db"
            DatabaseName  = "manifest"
            AdminUser     = "pgadmin"
            AdminPassword = $Secrets["AZURE_DB_ADMIN_PASSWORD"]
            Sku           = "Standard_B2ms"
            Tier          = "Burstable"
            StorageGb     = 32
        }
        Storage = @{
            AccountName = "thesisstoragetv"   # must be globally unique in Azure
            Sku         = "Standard_LRS"
            Containers  = @("thesis-tier1", "thesis-tier2", "thesis-tier3", "thesis-tier4")
        }
        VMs = @{
            Count     = 2
            Size      = "Standard_NC6s_v3"
            Image     = "Ubuntu2204"
            AdminUser = "azureuser"
        }
        Experiment = @{
            WandbApiKey         = $Secrets["AZURE_WANDB_API_KEY"]
            DataSource          = "configs/data_sources/sp500_full.yaml"
            ExpectedCheckpoints = 13
        }
    }
}


function New-ResourceGroup {
    param($Config)

    Write-Host "=== Resource Group ===" -ForegroundColor Cyan

    $null = az group create `
        --name     $Config.ResourceGroup.Name `
        --location $Config.ResourceGroup.Location

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create Resource Group."
    }

    Write-Host "Resource Group created." -ForegroundColor Green
}


function New-ContainerRegistry {
    param($Config)

    Write-Host "=== Container Registry ===" -ForegroundColor Cyan

    $null = az acr create `
        --resource-group $Config.ResourceGroup.Name `
        --name           $Config.Registry.Name `
        --sku            $Config.Registry.Sku

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create Azure Container Registry."
    }

    $null = az acr login `
        --name           $Config.Registry.Name `
        --resource-group $Config.ResourceGroup.Name

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to login to Azure Container Registry."
    }

    Write-Host "Container Registry ready." -ForegroundColor Green
}


function Publish-DockerImage {
    param($Config)

    Write-Host "=== Build and Push Docker Image ===" -ForegroundColor Cyan

    $fullTag = "$($Config.Registry.Name).azurecr.io/$($Config.Image.Tag)"

    # Bake the current git hash into the image so artifact metadata.json
    # can record the exact code version even inside the container where
    # .git does not exist.
    # Bake the current git hash into the image so artifact metadata.json
    # can record the exact code version even inside the container where
    # .git does not exist. Use & to invoke git as an external command.
    try {
        $gitHash = (& git rev-parse HEAD 2>$null).Trim()
    } catch {
        $gitHash = ""
    }
    if ([string]::IsNullOrWhiteSpace($gitHash)) {
        $gitHash = "unknown"
        Write-Host "  git hash: not available (not a git repo or git not in PATH)" -ForegroundColor Gray
    } else {
        Write-Host "  git hash: $gitHash" -ForegroundColor Gray
    }

    docker build --progress=plain `
        -t $fullTag `
        -f $Config.Image.Dockerfile `
        --build-arg GIT_HASH=$gitHash .

    if ($LASTEXITCODE -ne 0) {
        throw "Docker build failed."
    }

    docker push $fullTag

    if ($LASTEXITCODE -ne 0) {
        throw "Docker push failed."
    }

    Write-Host "Docker image published (git=$gitHash)." -ForegroundColor Green
}


function New-DatabaseServer {
    param($Config)

    Write-Host "=== PostgreSQL ===" -ForegroundColor Cyan

    # Create the PostgreSQL server. Passing --database-name here tells
    # flexible-server create to name the default database it always creates.
    # This avoids a separate az postgres flexible-server db create call,
    # which has had inconsistent flag names across CLI versions and is
    # redundant since the server create already creates one database.
    $null = az postgres flexible-server create `
        --resource-group $Config.ResourceGroup.Name `
        --name           $Config.Database.ServerName `
        --location       $Config.ResourceGroup.Location `
        --admin-user     $Config.Database.AdminUser `
        --admin-password $Config.Database.AdminPassword `
        --sku-name       $Config.Database.Sku `
        --tier           $Config.Database.Tier `
        --storage-size   $Config.Database.StorageGb `
        --database-name  $Config.Database.DatabaseName `
        --public-access  0.0.0.0

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create PostgreSQL Flexible Server."
    }

    # Construct the DSN used by the Python application.
    $dsn = "postgresql://$($Config.Database.AdminUser):$($Config.Database.AdminPassword)@$($Config.Database.ServerName).postgres.database.azure.com:5432/$($Config.Database.DatabaseName)"

    Write-Host "Database ready. DSN:"
    Write-Host $dsn -ForegroundColor Green

    return $dsn
}


function New-StorageAccount {
    param($Config)

    Write-Host "=== Blob Storage ===" -ForegroundColor Cyan

    $null = az storage account create `
        --name               $Config.Storage.AccountName `
        --resource-group     $Config.ResourceGroup.Name `
        --location           $Config.ResourceGroup.Location `
        --sku                $Config.Storage.Sku

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create Storage Account."
    }

    foreach ($container in $Config.Storage.Containers) {

        $null = az storage container create `
            --name         $container `
            --account-name $Config.Storage.AccountName `
            --auth-mode login

        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create container '$container'."
        }
    }

    $key = az storage account keys list `
        --resource-group $Config.ResourceGroup.Name `
        --account-name   $Config.Storage.AccountName `
        --query "[0].value" `
        -o tsv

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to obtain Storage Account key."
    }

    Write-Host "Storage ready."
    Write-Host "Account : $($Config.Storage.AccountName)"
    Write-Host "Key     : $key"

    return $key
}


function New-StartupScript {
    param($Config, [string]$DbDsn, [string]$StorageKey)

    $registryName   = $Config.Registry.Name
    $imageTag       = "$registryName.azurecr.io/$($Config.Image.Tag)"
    $storageAccount = $Config.Storage.AccountName
    $wandbKey       = $Config.Experiment.WandbApiKey
    $dataSource     = $Config.Experiment.DataSource
    $expectedCkpts  = $Config.Experiment.ExpectedCheckpoints

    return @"
#!/bin/bash
set -e

# Install Docker from Ubuntu's own apt repo, not get.docker.com.
# get.docker.com has intermittent GPG signature failures on Azure Ubuntu
# images during first boot; docker.io from Ubuntu's own repo has no such
# problem, no external key servers involved.
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io
systemctl enable --now docker
usermod -aG docker azureuser

distribution=\$(. /etc/os-release;echo \$ID\$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/\$distribution/nvidia-docker.list \
    | tee /etc/apt/sources.list.d/nvidia-docker.list
apt-get update && apt-get install -y nvidia-container-toolkit
systemctl restart docker

curl -sL https://aka.ms/InstallAzureCLIDeb | bash

az login --identity
az acr login --name $registryName
docker pull $imageTag

docker run --rm --gpus all \
    -e MANIFEST_DB_DSN="$DbDsn" \
    -e STORAGE_ENDPOINT_URL="https://$storageAccount.blob.core.windows.net" \
    -e STORAGE_ACCESS_KEY="$storageAccount" \
    -e STORAGE_SECRET_KEY="$StorageKey" \
    -e WANDB_API_KEY="$wandbKey" \
    -e WANDB_MODE="online" \
    $imageTag \
    python scripts/run_experiment.py \
        --infra configs/infrastructure/production.yaml \
        --models configs/models/tier1.yaml configs/models/tier2.yaml \
                 configs/models/tier3.yaml configs/models/tier4.yaml \
        --hyperparameter configs/experiments/hyperparameter.yaml \
        --threshold      configs/experiments/threshold.yaml \
        --walkforward    configs/experiments/walkforward.yaml \
        --data-source    $dataSource \
        --expected-checkpoints $expectedCkpts
"@
}


function New-WorkerVM {
    <#
    Creates one VM, assigns managed identity, grants registry pull access,
    then executes the startup script via the Custom Script Extension (CSE).

    WHY CSE NOT --custom-data:
    --custom-data makes data available inside the VM but does NOT execute it.
    CSE is specifically designed for post-boot script execution on Azure VMs
    and is the correct, reliable mechanism for this purpose.

    WHY LINE-ENDING NORMALISATION:
    The startup script is generated by PowerShell on Windows, which writes
    CRLF line endings. Bash on Linux silently breaks on CRLF -- the shebang
    line becomes "#!/bin/bash\r" which the kernel does not recognise, so the
    script fails immediately and nothing runs. The normalisation step below
    converts CRLF to LF before base64-encoding, so the bytes that arrive on
    the Linux VM are always clean.
    #>

    param($Config, [string]$VmName, [string]$StartupScriptPath)

    Write-Host "Creating $VmName..." -ForegroundColor Yellow

    az vm create `
        --resource-group $Config.ResourceGroup.Name `
        --name           $VmName `
        --image          $Config.VMs.Image `
        --size           $Config.VMs.Size `
        --admin-username $Config.VMs.AdminUser `
        --generate-ssh-keys `
        --assign-identity

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create VM."
    }

    $principalId = az vm show `
        --resource-group $Config.ResourceGroup.Name `
        --name           $VmName `
        --query          "identity.principalId" `
        -o tsv

    $acrId = az acr show `
        --name           $Config.Registry.Name `
        --resource-group $Config.ResourceGroup.Name `
        --query          "id" `
        -o tsv

    az role assignment create `
        --assignee $principalId `
        --role AcrPull `
        --scope $acrId

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to assign AcrPull role."
    }

    Write-Host "Installing Custom Script Extension on $VmName..." -ForegroundColor Yellow
    Write-Host "  This uploads the startup script to Azure and waits for it to begin executing." -ForegroundColor Gray
    Write-Host "  The extension itself takes 1-3 minutes to install." -ForegroundColor Gray
    Write-Host "  After that, the startup script installs Docker, pulls the image, and starts" -ForegroundColor Gray
    Write-Host "  the experiment - another 5-10 minutes before logs appear." -ForegroundColor Gray
    Write-Host "  The wait below is normal. Log streaming begins automatically when the" -ForegroundColor Gray
    Write-Host "  container starts." -ForegroundColor Gray

    $raw          = [System.IO.File]::ReadAllText($StartupScriptPath, [System.Text.Encoding]::UTF8)
    $lf           = $raw -replace "`r`n", "`n"
    $bytes        = [System.Text.Encoding]::UTF8.GetBytes($lf)
    $base64Script = [Convert]::ToBase64String($bytes)

    $settingsJson = @{
        script = $base64Script
    } | ConvertTo-Json -Compress

    $settingsPath = Join-Path $env:TEMP "customscript-settings.json"
    $settingsJson | Set-Content -Path $settingsPath -Encoding UTF8

    az vm extension set `
        --resource-group $Config.ResourceGroup.Name `
        --vm-name        $VmName `
        --name           customScript `
        --publisher      Microsoft.Azure.Extensions `
        --version        2.1 `
        --settings       "@$settingsPath"

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install Custom Script Extension."
    }

    Write-Host "$VmName ready -- startup script is running on the VM." -ForegroundColor Green
}


function New-WorkerFleet {
    param($Config, [string]$DbDsn, [string]$StorageKey)

    Write-Host "=== GPU VMs ($($Config.VMs.Count) workers) ===" -ForegroundColor Cyan

    $startupScript = New-StartupScript -Config $Config -DbDsn $DbDsn -StorageKey $StorageKey
    $scriptPath    = ".\scripts\vm_startup.sh"
    $startupScript | Out-File -FilePath $scriptPath -Encoding utf8

    for ($i = 1; $i -le $Config.VMs.Count; $i++) {
        New-WorkerVM -Config $Config -VmName "thesis-worker-$i" -StartupScriptPath $scriptPath
    }
}


function Write-ProvisionSummary {
    param($Config)
    Write-Host ""
    Write-Host "=== PROVISIONING COMPLETE ===" -ForegroundColor Green
    Write-Host "All VMs are starting up and will begin training automatically." -ForegroundColor Green
    Write-Host "Monitor at: https://wandb.ai" -ForegroundColor Green
    Write-Host ""
    Write-Host "To add a worker:" -ForegroundColor Yellow
    Write-Host "  . .\scripts\azure_provision.ps1" -ForegroundColor Yellow
    Write-Host "  `$Secrets = Read-EnvFile -Path '.env.azure'" -ForegroundColor Yellow
    Write-Host "  `$Config  = Build-ProductionConfig -Secrets `$Secrets" -ForegroundColor Yellow
    Write-Host "  New-WorkerVM -Config `$Config -VmName thesis-worker-3 -StartupScriptPath .\scripts\vm_startup.sh" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "When done:" -ForegroundColor Yellow
    Write-Host "  .\scripts\azure_teardown.ps1" -ForegroundColor Yellow
}


function Invoke-Provision {
    <#
    Orchestrator. Knows ORDER of operations only. All validation,
    config building, and resource creation is delegated to individual
    functions. No module-level code runs on dot-source -- everything
    is inside this function, so dot-sourcing is safe and loads functions only.
    #>

    $Secrets = Read-EnvFile -Path "$PSScriptRoot\..\.env.azure"
    Assert-SecretsValid -Secrets $Secrets
    $Config = Build-ProductionConfig -Secrets $Secrets

    New-ResourceGroup      -Config $Config
    New-ContainerRegistry  -Config $Config
    Publish-DockerImage    -Config $Config

    $dbDsn      = New-DatabaseServer -Config $Config
    $storageKey = New-StorageAccount -Config $Config

    New-WorkerFleet -Config $Config -DbDsn $dbDsn -StorageKey $storageKey

    Write-ProvisionSummary -Config $Config
}


# =============================================================================
# Entry point. The dot-source guard ensures that when this file is loaded
# via `. .\scripts\azure_provision.ps1`, ONLY the functions above are
# defined -- Invoke-Provision is NOT called. This means dot-sourcing is
# always safe: no secrets are read, no Azure calls are made, no config is
# built. Everything happens inside Invoke-Provision, called only when
# this script is run directly.
# =============================================================================
if ($MyInvocation.InvocationName -ne '.') {
    Invoke-Provision
}




