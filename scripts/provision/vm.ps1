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
    param($Config, [string]$DbDsn, [string]$StorageKey, [string]$AcrToken, [string]$ImageRef)

    $registryName   = $Config.Registry.Name
    $registryServer = "$registryName.azurecr.io"
    # Pull the immutable hash-pinned tag from the build step so the running
    # container is provably THIS deploy's code. Fall back to :latest only if
    # no ref was supplied (should not happen via deploy.ps1).
    $imageTag = $ImageRef
    if ([string]::IsNullOrWhiteSpace($imageTag)) {
        $imageTag = "$registryServer/$($Config.Image.Tag)"
    }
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

    # IMPORTANT: run detached (-d). The customScript extension waits for the
    # startup script to exit before it reports success, and the Azure guest
    # agent processes extensions sequentially. If the container ran in the
    # foreground, the extension would block for the ENTIRE multi-day run: the
    # deploy would hang on "Creating worker 1..." and any run-command would
    # queue behind the still-"running" extension and never execute. Detached,
    # the script exits in seconds, the extension reports Succeeded, the deploy
    # returns, and the container keeps running the experiment in the
    # background. Logs are retrievable with `docker logs thesis-worker`, and a
    # follower also tees them to /var/log/experiment.log for convenience.
    $dockerRun = (
        "docker run -d --rm --name thesis-worker$gpuFlag" +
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
        " --expected-checkpoints $($exp.ExpectedCheckpoints)"
    )

    # ACR pull auth: use the deploy-time token via `docker login`, NOT the az
    # CLI on the VM. This is the Microsoft-recommended pattern for the driver-
    # extension/HPC-image container-toolkit gap: the image provides the driver +
    # CUDA + container toolkit + docker + az-free auth. The startup script never
    # runs apt (no docker install on GPU, no az install ever), so it cannot race
    # the HPC image's own boot-time apt for the dpkg lock. The token is minted on
    # the deploy machine (where az already runs) with `az acr login --expose-token`
    # and uses the well-known null GUID username that ACR token auth expects.
    $acrTokenUser = "00000000-0000-0000-0000-000000000000"

    $lines = [System.Collections.Generic.List[string]]::new()
    $lines.Add('#!/bin/bash')
    $lines.Add('set -e')
    $lines.Add('exec > >(tee -a /var/log/startup.log) 2>&1')
    $lines.Add('set -x')
    if ($gpu) {
        $lines.Add('# ubuntu-hpc image ships Docker + NVIDIA driver + CUDA + container')
        $lines.Add('# toolkit pre-installed. No apt, no az, no driver install: just make')
        $lines.Add('# sure docker is up and wired to the nvidia runtime. Because nothing')
        $lines.Add('# here touches apt, it cannot race the image boot-time apt lock.')
        $lines.Add('systemctl start docker || true')
        $lines.Add('nvidia-ctk runtime configure --runtime=docker >/dev/null 2>&1 || true')
        $lines.Add('systemctl restart docker || true')
        $lines.Add('sleep 5')
        $lines.Add("usermod -aG docker $($Config.VMs.AdminUser) || true")
    } else {
        $lines.Add('# Plain Ubuntu CPU image (smoke test): install docker from the ubuntu')
        $lines.Add('# repo. This is the only apt call in the whole script and only runs on')
        $lines.Add('# the plain image, which has no competing boot-time apt jobs. Bounded')
        $lines.Add('# wait guards the dpkg lock just in case.')
        $lines.Add('wait_apt() { for i in $(seq 1 30); do if ! lsof /var/lib/dpkg/lock-frontend >/dev/null 2>&1; then return 0; fi; echo "apt lock held $i/30"; sleep 10; done; return 0; }')
        $lines.Add('wait_apt; apt-get update')
        $lines.Add('wait_apt; DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io')
        $lines.Add('systemctl enable --now docker')
        $lines.Add("usermod -aG docker $($Config.VMs.AdminUser)")
    }

    # ACR login with the deploy-time token, then pull and run. No az on the VM.
    $lines.Add("echo `"$AcrToken`" | docker login $registryServer --username $acrTokenUser --password-stdin")
    $lines.Add("docker pull $imageTag")
    $lines.Add($dockerRun)
    # Tee the detached container's logs to a file for convenient tailing.
    # Backgrounded so it never blocks the script exit.
    $lines.Add('sleep 3')
    $lines.Add('nohup docker logs -f thesis-worker > /var/log/experiment.log 2>&1 &')
    $lines.Add('echo "container launched detached; startup script complete"')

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
    Write-Host "  script logs into the registry, pulls the image, and starts the" -ForegroundColor Gray
    Write-Host "  experiment, another 5-10 minutes before the first log flush reaches" -ForegroundColor Gray
    Write-Host "  Blob Storage." -ForegroundColor Gray

    $raw          = [System.IO.File]::ReadAllText($StartupScriptPath, [System.Text.Encoding]::UTF8)
    $lf           = $raw -replace "`r`n", "`n"
    $bytes        = [System.Text.Encoding]::UTF8.GetBytes($lf)
    $base64Script = [Convert]::ToBase64String($bytes)

    $settingsJson = @{
        script = $base64Script
    } | ConvertTo-Json -Compress

    $settingsPath = Join-Path $env:TEMP "customscript-settings.json"
    $settingsJson | Set-Content -Path $settingsPath -Encoding UTF8

    # No NVIDIA driver extension: the microsoft-dsvm:ubuntu-hpc image already
    # ships with the driver + CUDA + container toolkit. Installing the driver
    # extension on top of that image caused a long hang, so it is removed.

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
    param($Config, [string]$DbDsn, [string]$StorageKey, [string]$ImageRef)

    # Mint a short-lived ACR pull token on the DEPLOY machine (where az runs),
    # so the VMs never need the az CLI to authenticate the image pull. This is
    # what lets the GPU startup script be completely apt-free and az-free.
    # --expose-token returns a refresh token that `docker login` accepts with
    # the well-known null-GUID username.
    Write-Host "Minting ACR pull token for the workers..." -ForegroundColor Yellow
    # az acr login resolves the registry using the CLI's configured default
    # resource group if one is set (e.g. a leftover from another project),
    # which breaks with ResourceGroupNotFound on this subscription. az does
    # not accept --resource-group on this command, but it honours the
    # AZURE_DEFAULTS_GROUP environment variable, which overrides the config
    # file. Pin it to our group for this call, then restore.
    $prevDefaultsGroup = $env:AZURE_DEFAULTS_GROUP
    $env:AZURE_DEFAULTS_GROUP = $Config.ResourceGroup.Name
    try {
        $acrToken = az acr login --name $Config.Registry.Name --expose-token --query accessToken -o tsv
    } finally {
        $env:AZURE_DEFAULTS_GROUP = $prevDefaultsGroup
    }
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($acrToken)) {
        throw "Failed to mint ACR access token for worker image pull."
    }

    $startupScript = New-StartupScript -Config $Config -DbDsn $DbDsn -StorageKey $StorageKey -AcrToken $acrToken -ImageRef $ImageRef
    $scriptPath    = Join-Path $ProvisionRepoRoot "scripts\vm_startup.sh"
    $startupScript | Out-File -FilePath $scriptPath -Encoding utf8

    for ($i = 1; $i -le $Config.VMs.Count; $i++) {
        New-WorkerVM -Config $Config -VmName "thesis-worker-$i" -StartupScriptPath $scriptPath
    }
}
