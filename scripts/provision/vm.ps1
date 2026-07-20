# =============================================================================
# scripts/provision/vm.ps1
#
# Worker VM creation, ACR pull role, Custom Script Extension delivery, and
# the production GPU startup script generator.
# Loaded by scripts/deploy.ps1. Never run this file directly.
#
# The startup script is built as an array of single lines joined with LF.
# NOT a here-string. Here-strings have fragile open and close markers that
# editors and zip round-trips corrupt, and embedded backslash continuations
# in docker run break if a stray space or CRLF sneaks in. An array of plain
# lines has none of those failure modes.
# =============================================================================


function New-StartupScript {
    <#
    Unified startup script generator for BOTH GPU (production) and CPU
    (smoke test) VMs. The GPU toolkit block and the --gpus flag are included
    only when $Config.VMs.Gpu is true. Every config path (infra, models,
    experiments, data source) is read from $Config.Experiment, which the
    deployment loader derived from deployment.yaml. Nothing is hardcoded:
    a Tier 5 added to deployment.yaml flows straight through the --models
    line with no change here.

    Output goes to /var/log/experiment.log on the VM as a local fallback;
    the primary log is the BlobStorageLogHandler inside the container, which
    flushes to Blob Storage every 30 seconds.

    Built as an array of single lines joined with LF. No here-strings, no
    backslash continuations: those kept getting corrupted by editors and
    zip round-trips. Single lines cannot be corrupted that way.
    #>
    param($Config, [string]$DbDsn, [string]$StorageKey)

    $registryName   = $Config.Registry.Name
    $imageTag       = "$registryName.azurecr.io/$($Config.Image.Tag)"
    $storageAccount = $Config.Storage.AccountName
    $endpointUrl    = "https://$storageAccount.blob.core.windows.net"
    $exp            = $Config.Experiment
    $gpu            = $Config.VMs.Gpu

    # Build the --models argument from the derived per-tier config list.
    $modelsArg = ($exp.ModelConfigs -join " ")

    $gpuFlag = ""
    if ($gpu) { $gpuFlag = " --gpus all" }

    # W&B: online for production (needs the key), disabled for smoke.
    $wandbEnv = ' -e WANDB_MODE="disabled"'
    if ($exp.WandbMode -eq "online") {
        $wandbEnv = " -e WANDB_API_KEY=`"$($exp.WandbApiKey)`" -e WANDB_MODE=`"online`""
    }

    $dockerRun = (
        "docker run --rm$gpuFlag" +
        " -e MANIFEST_DB_DSN=`"$DbDsn`"" +
        " -e STORAGE_ENDPOINT_URL=`"$endpointUrl`"" +
        " -e STORAGE_ACCESS_KEY=`"$storageAccount`"" +
        " -e STORAGE_SECRET_KEY=`"$StorageKey`"" +
        $wandbEnv +
        " $imageTag" +
        ' python scripts/run_experiment.py' +
        " --infra $($exp.InfraConfig)" +
        " --models $modelsArg" +
        " --hyperparameter $($exp.ExperimentConfigs.Hyperparameter)" +
        " --threshold $($exp.ExperimentConfigs.Threshold)" +
        " --walkforward $($exp.ExperimentConfigs.Walkforward)" +
        " --data-source $($exp.DataSource)" +
        " --expected-checkpoints $($exp.ExpectedCheckpoints)" +
        ' > /var/log/experiment.log 2>&1'
    )

    $lines = [System.Collections.Generic.List[string]]::new()
    $lines.Add('#!/bin/bash')
    $lines.Add('set -e')
    $lines.Add('# Trace every command to a persistent log so a startup failure shows the')
    $lines.Add('# exact command that failed (the CSE only surfaces a truncated exit code).')
    $lines.Add('exec > >(tee -a /var/log/startup.log) 2>&1')
    $lines.Add('set -x')
    $lines.Add('# Docker from Ubuntu apt repo, not get.docker.com (GPG failures on Azure Ubuntu at boot).')
    $lines.Add('apt-get update')
    $lines.Add('DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io')
    $lines.Add('systemctl enable --now docker')
    $lines.Add("usermod -aG docker $($Config.VMs.AdminUser)")

    if ($gpu) {
        $lines.Add('# NVIDIA driver is installed by the NvidiaGpuDriverLinux Azure extension')
        $lines.Add('# which runs BEFORE this script. Here we only add the container toolkit')
        $lines.Add('# that lets Docker hand the already-present driver to containers.')
        $lines.Add('curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg')
        $lines.Add('curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed "s#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g" | tee /etc/apt/sources.list.d/nvidia-container-toolkit.list')
        $lines.Add('apt-get update')
        $lines.Add('DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-container-toolkit')
        $lines.Add('command -v nvidia-ctk >/dev/null 2>&1 || { echo "nvidia-ctk missing after install" >&2; exit 1; }')
    }

    # Azure CLI install happens BEFORE any docker restart, so its apt operations
    # run against a clean dpkg state.
    $lines.Add('curl -sL https://aka.ms/InstallAzureCLIDeb | bash')
    $lines.Add('command -v az >/dev/null 2>&1 || { echo "az missing after install" >&2; exit 1; }')

    if ($gpu) {
        $lines.Add('# Now configure the nvidia runtime and restart docker -- last, so the')
        $lines.Add('# restart cannot disturb the apt installs above.')
        $lines.Add('nvidia-ctk runtime configure --runtime=docker')
        $lines.Add('systemctl restart docker || true')
        $lines.Add('sleep 5')
        $lines.Add('systemctl is-active --quiet docker || systemctl start docker')
    }

    $lines.Add('az login --identity')
    $lines.Add("az acr login --name $registryName")
    $lines.Add("docker pull $imageTag")
    $lines.Add($dockerRun)

    return ($lines -join "`n")
}


function New-WorkerVM {
    <#
    Creates one VM, assigns managed identity, grants registry pull access,
    then executes the startup script via the Custom Script Extension (CSE).

    WHY CSE NOT --custom-data:
    --custom-data makes data available inside the VM but does NOT execute it.
    CSE is specifically designed for post-boot script execution on Azure VMs.

    WHY LINE-ENDING NORMALISATION:
    The startup script is generated by PowerShell on Windows, which writes
    CRLF line endings. Bash silently breaks on CRLF: the shebang becomes
    "#!/bin/bash\r" which the kernel does not recognise. The normalisation
    below converts CRLF to LF before base64-encoding, so the bytes that
    arrive on the Linux VM are always clean.
    #>
    param($Config, [string]$VmName, [string]$StartupScriptPath)

    # Idempotency guard. A VM from a previous failed run blocks recreation:
    # Azure refuses to change the SSH key on an existing VM
    # (PropertyChangeNotAllowed on linuxConfiguration.ssh.publicKeys). Rather
    # than making the user hand-delete it (or nuke the whole resource group,
    # which is far slower), detect a stale VM and delete just it plus its
    # disk here. The database and storage are already idempotent; this brings
    # the VM in line so a failed run never needs manual cleanup.
    $existing = az vm show `
        --resource-group $Config.ResourceGroup.Name `
        --name           $VmName `
        --query          "name" -o tsv 2>$null

    if ($existing) {
        Write-Host "$VmName already exists (stale from a prior run). Deleting it first..." -ForegroundColor Yellow
        az vm delete `
            --resource-group $Config.ResourceGroup.Name `
            --name           $VmName `
            --yes 2>$null
        Write-Host "Stale $VmName deleted." -ForegroundColor Gray
    }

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
    Write-Host "  The extension takes 1-3 minutes to install. After that the startup" -ForegroundColor Gray
    Write-Host "  script installs Docker, pulls the image, and starts the experiment," -ForegroundColor Gray
    Write-Host "  another 5-10 minutes before the first log flush reaches Blob Storage." -ForegroundColor Gray

    $raw          = [System.IO.File]::ReadAllText($StartupScriptPath, [System.Text.Encoding]::UTF8)
    $lf           = $raw -replace "`r`n", "`n"
    $bytes        = [System.Text.Encoding]::UTF8.GetBytes($lf)
    $base64Script = [Convert]::ToBase64String($bytes)

    $settingsJson = @{
        script = $base64Script
    } | ConvertTo-Json -Compress

    $settingsPath = Join-Path $env:TEMP "customscript-settings.json"
    $settingsJson | Set-Content -Path $settingsPath -Encoding UTF8

    if ($Config.VMs.Gpu) {
        Write-Host "  Installing NVIDIA GPU driver extension on $VmName (required before --gpus all works)..." -ForegroundColor Gray
        az vm extension set `
            --resource-group $Config.ResourceGroup.Name `
            --vm-name        $VmName `
            --name           NvidiaGpuDriverLinux `
            --publisher      Microsoft.HpcCompute `
            --version        1.9 `
            --settings       '{}'

        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install NVIDIA GPU driver extension."
        }
    }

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

    $startupScript = New-StartupScript -Config $Config -DbDsn $DbDsn -StorageKey $StorageKey
    $scriptPath    = Join-Path $ProvisionRepoRoot "scripts\vm_startup.sh"
    $startupScript | Out-File -FilePath $scriptPath -Encoding utf8

    for ($i = 1; $i -le $Config.VMs.Count; $i++) {
        New-WorkerVM -Config $Config -VmName "thesis-worker-$i" -StartupScriptPath $scriptPath
    }
}
