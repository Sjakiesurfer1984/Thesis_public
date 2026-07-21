# =============================================================================
# scripts/provision/registry.ps1
#
# Resource group, container registry, and the Docker build and push.
# Loaded by scripts/deploy.ps1. Never run this file directly.
# =============================================================================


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
    <#
    Builds and pushes the pipeline image.

    EVERY PATH IS ANCHORED TO THE REPO ROOT, NOT THE CWD. The old version
    used '-f docker/Dockerfile' with context '.', both relative to wherever
    PowerShell happened to be sitting, which produced 'open Dockerfile: no
    such file or directory' whenever the script was launched from any other
    directory. The Dockerfile path and the build context are now absolute,
    derived from $ProvisionRepoRoot, so this works from any CWD on any PC.
    #>
    param($Config)

    Write-Host "=== Build and Push Docker Image ===" -ForegroundColor Cyan

    $fullTag    = "$($Config.Registry.Name).azurecr.io/$($Config.Image.Tag)"
    $dockerfile = Join-Path $ProvisionRepoRoot $Config.Image.Dockerfile

    if (-not (Test-Path $dockerfile)) {
        throw "Dockerfile not found at $dockerfile. Run .\scripts\setup.ps1 or: git checkout origin/main -- docker/Dockerfile"
    }

    # Bake the current git hash into the image so artifact metadata.json can
    # record the exact code version even inside the container where .git
    # does not exist. git is invoked with -C so this too is CWD-independent.
    try {
        $gitHash = (& git -C $ProvisionRepoRoot rev-parse HEAD 2>$null).Trim()
    } catch {
        $gitHash = ""
    }
    $isDirty = $false
    if ([string]::IsNullOrWhiteSpace($gitHash)) {
        $gitHash = "unknown"
        Write-Host "  git hash: not available (not a git repo or git not in PATH)" -ForegroundColor Gray
    } else {
        # Uncommitted changes to TRACKED files make the hash misleading: the
        # artifacts would claim to come from a commit whose code differs from
        # what actually ran. Untracked scratch files are ignored.
        $dirty = (& git -C $ProvisionRepoRoot status --porcelain --untracked-files=no 2>$null)
        if (-not [string]::IsNullOrWhiteSpace(($dirty -join ""))) {
            $isDirty = $true
            $gitHash = "$gitHash-dirty"
            Write-Host "  git hash: $gitHash" -ForegroundColor Yellow
        } else {
            Write-Host "  git hash: $gitHash" -ForegroundColor Gray
        }
    }

    # PRODUCTION GATE: a GPU (production) run must be built from a clean,
    # known commit, or the 2-day run's provenance is worthless. Fail loudly
    # here, before any Azure resources are touched, not 40 hours in.
    if ($Config.VMs.Gpu -and ($isDirty -or $gitHash -eq "unknown")) {
        throw ("Production build refused: git state is '$gitHash'. " +
               "Commit and push your changes, then redeploy. Every artifact " +
               "records this hash and it must point at real, pushed code.")
    }

    # Immutable, hash-pinned tag alongside the moving :latest tag. The VMs
    # pull the hash tag, so the running container is provably this build:
    # one tag, one image, no :latest ambiguity, no stale-pull race.
    $repoName  = ($Config.Image.Tag -split ":")[0]
    $shortHash = if ($gitHash -eq "unknown") { "unknown" } else { $gitHash.Substring(0, 12) }
    $hashTag   = "$($Config.Registry.Name).azurecr.io/${repoName}:$shortHash"

    # Build on Azure with `az acr build`, NOT locally. The CUDA torch image is
    # ~7-8 GB; exporting and pushing it from a laptop saturates local disk and
    # crashes Docker Desktop. az acr build uploads only the source context
    # (tens of MB) and performs the build + push on ACR's own infrastructure,
    # right next to the registry, so nothing heavy touches this machine.
    # Both tags are produced in the single remote build, and --build-arg
    # threads the git hash in exactly as the local build did.
    #
    # .dockerignore keeps the uploaded context small (no .git, no venvs, no
    # __pycache__). The build streams its logs to this console via | Out-Host.
    Write-Host "Building image on Azure (az acr build); local Docker is not used." -ForegroundColor Yellow
    Write-Host "  This uploads the source context and builds on ACR, avoiding the" -ForegroundColor Gray
    Write-Host "  multi-GB local export. Expect ~10-20 min for the CUDA image." -ForegroundColor Gray

    az acr build `
        --registry $Config.Registry.Name `
        --image $($Config.Image.Tag) `
        --image "${repoName}:$shortHash" `
        --file $dockerfile `
        --build-arg GIT_HASH=$gitHash `
        $ProvisionRepoRoot | Out-Host

    if ($LASTEXITCODE -ne 0) {
        throw "az acr build failed."
    }

    Write-Host "Image built and pushed on Azure (git=$gitHash)." -ForegroundColor Green
    Write-Host "  workers will pull the hash-pinned tag: $hashTag" -ForegroundColor Gray
    return $hashTag
}
