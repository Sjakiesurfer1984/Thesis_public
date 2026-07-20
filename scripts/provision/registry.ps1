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

    docker build --progress=plain `
        -t $fullTag `
        -t $hashTag `
        -f $dockerfile `
        --build-arg GIT_HASH=$gitHash `
        $ProvisionRepoRoot | Out-Host

    if ($LASTEXITCODE -ne 0) {
        throw "Docker build failed."
    }

    docker push $hashTag | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "Docker push ($hashTag) failed."
    }
    docker push $fullTag | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "Docker push ($fullTag) failed."
    }

    Write-Host "Docker image published (git=$gitHash)." -ForegroundColor Green
    Write-Host "  workers will pull the hash-pinned tag: $hashTag" -ForegroundColor Gray
    return $hashTag
}
