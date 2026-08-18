# =============================================================================
# scripts/provision/deployment.ps1
#
# Reads configs/deployment.yaml and turns the selected environment into the
# single config hashtable that every provision module (registry, database,
# storage, vm) consumes. This is the ONE place that:
#   - parses the deployment YAML
#   - derives container names from the tier list + prefix/suffix
#   - derives model config paths from the tier list + config_suffix
#   - merges in the secret (DB password) and optional resource suffix
#
# Nothing downstream hardcodes a tier number, a container name, a model
# path, a username, or a resource name. Add a tier: edit the tiers list in
# deployment.yaml. Add an environment: add a block. No script changes.
#
# Loaded by scripts/deploy.ps1. Never run directly.
# =============================================================================


function ConvertFrom-DeploymentYaml {
    <#
    Minimal YAML reader for deployment.yaml. PowerShell has no built-in YAML
    parser and requiring the powershell-yaml module would add an install
    step that defeats "runs on any PC". deployment.yaml uses a deliberately
    flat, predictable structure (two-space indent, no anchors, no multi-line
    scalars) so this focused parser is sufficient and dependency-free.

    Returns nested hashtables mirroring the YAML structure.
    #>
    param([string]$Path)

    if (-not (Test-Path $Path)) {
        throw "deployment.yaml not found at $Path"
    }

    # Use the powershell-yaml module if present (more robust); otherwise fall
    # back to the built-in parser below. Either way, no install is forced.
    if (Get-Module -ListAvailable -Name powershell-yaml) {
        Import-Module powershell-yaml
        return (Get-Content $Path -Raw | ConvertFrom-Yaml)
    }

    return (Read-SimpleYaml -Path $Path)
}


function Read-SimpleYaml {
    <#
    Dependency-free parser for the flat subset of YAML used by
    deployment.yaml: nested maps by two-space indent, inline lists
    [1, 2, 3], scalars, quoted strings, booleans, integers. Comments and
    blank lines are skipped. This is not a general YAML parser; it handles
    exactly the structures deployment.yaml uses.
    #>
    param([string]$Path)

    $root  = @{}
    $stack = [System.Collections.Generic.List[object]]::new()
    $stack.Add(@{ indent = -1; map = $root })

    foreach ($rawLine in Get-Content $Path) {
        $line = $rawLine -replace "`t", "  "
        if ($line.Trim() -eq "" -or $line.Trim().StartsWith("#")) { continue }

        # strip trailing inline comments (only when not inside quotes)
        if ($line -notmatch '"') { $line = ($line -split '\s+#')[0] }

        $indent = ($line.Length - $line.TrimStart().Length)
        $content = $line.Trim()

        $colon = $content.IndexOf(":")
        if ($colon -lt 0) { continue }

        $key   = $content.Substring(0, $colon).Trim()
        $value = $content.Substring($colon + 1).Trim()

        # pop the stack to the correct parent for this indent
        while ($stack.Count -gt 1 -and $stack[$stack.Count - 1].indent -ge $indent) {
            $stack.RemoveAt($stack.Count - 1)
        }
        $parent = $stack[$stack.Count - 1].map

        if ($value -eq "") {
            # opens a nested map
            $child = @{}
            $parent[$key] = $child
            $stack.Add(@{ indent = $indent; map = $child })
        }
        else {
            $parent[$key] = ConvertTo-YamlScalar -Raw $value
        }
    }

    return $root
}


function ConvertTo-YamlScalar {
    param([string]$Raw)

    $v = $Raw.Trim()

    # inline list [a, b, c]
    if ($v.StartsWith("[") -and $v.EndsWith("]")) {
        $inner = $v.Substring(1, $v.Length - 2)
        if ($inner.Trim() -eq "") { return @() }
        return @($inner -split "," | ForEach-Object { ConvertTo-YamlScalar -Raw $_.Trim() })
    }

    # quoted string
    if (($v.StartsWith('"') -and $v.EndsWith('"')) -or
        ($v.StartsWith("'") -and $v.EndsWith("'"))) {
        return $v.Substring(1, $v.Length - 2)
    }

    # boolean
    if ($v -eq "true")  { return $true }
    if ($v -eq "false") { return $false }

    # integer
    $parsed = 0
    if ([int]::TryParse($v, [ref]$parsed)) { return $parsed }

    return $v
}


function Build-DeploymentConfig {
    <#
    Turns the selected environment in deployment.yaml into the config
    hashtable the provision modules consume. Everything is derived, nothing
    hardcoded: container names come from tiers x prefix x suffix, model
    paths come from tiers x config_suffix.
    #>
    param(
        [string]$Environment,
        $Secrets
    )

    $deploymentPath = Join-Path $ProvisionRepoRoot "configs\deployment.yaml"
    $deployment = ConvertFrom-DeploymentYaml -Path $deploymentPath

    if (-not $deployment.environments.ContainsKey($Environment)) {
        $valid = ($deployment.environments.Keys -join ", ")
        throw "Unknown environment '$Environment'. Valid: $valid"
    }

    $env    = $deployment.environments[$Environment]
    $tiers  = $deployment.tiers
    $suffix = Get-ResourceSuffix -Secrets $Secrets   # optional per-person suffix

    # Container names come from ONE place: the buckets map in the environment's
    # infrastructure config, which is the map the running job actually writes
    # with. Deriving them here as prefix+tier+suffix was a second source of
    # truth and the two drifted: tier 5 derives to 'thesis-tier5' while the job
    # writes to 'thesis-tier2b'. That provisioned an empty container, and the
    # download step would have silently missed a whole tier of a four-day run.
    # tests/test_container_naming_agreement.py asserts they cannot drift again.
    $containerScript = Join-Path $ProvisionRepoRoot "scripts\helpers\container_names.py"
    $containers = @(& python $containerScript --environment $Environment)
    if ($LASTEXITCODE -ne 0 -or $containers.Count -eq 0) {
        throw "Could not resolve container names for environment '$Environment'."
    }

    # Model config paths: one per tier, using the model_suffix.
    $modelSuffix = ""
    if ($env.ContainsKey("model_suffix")) { $modelSuffix = $env.model_suffix }
    $modelConfigs = @($tiers | ForEach-Object {
        "configs/models/tier$_$modelSuffix.yaml"
    })

    # Experiment config paths, built from experiment_suffix. Walkforward may
    # be overridden explicitly when its filename does not follow the simple
    # suffix pattern (e.g. local uses walkforward_local_synthetic.yaml).
    $expSuffix = ""
    if ($env.ContainsKey("experiment_suffix")) { $expSuffix = $env.experiment_suffix }
    $walkforward = "configs/experiments/walkforward$expSuffix.yaml"
    if ($env.ContainsKey("walkforward_config")) { $walkforward = $env.walkforward_config }
    $experimentConfigs = @{
        Hyperparameter = "configs/experiments/hyperparameter$expSuffix.yaml"
        Threshold      = "configs/experiments/threshold$expSuffix.yaml"
        Walkforward    = $walkforward
    }

    return @{
        Environment = $Environment
        Target      = $env.target

        ResourceGroup = @{
            Name     = "$($env.resource_group)$suffix"
            Location = $env.location
        }
        Registry = @{
            Name = "$($env.registry_name)$suffix"
            Sku  = "Basic"
        }
        Image = @{
            Dockerfile = $deployment.image.dockerfile
            Tag        = $deployment.image.tag
        }
        Database = @{
            ServerName    = "$($env.db_server)$suffix"
            DatabaseName  = "manifest"
            AdminUser     = $deployment.admin.db_user
            AdminPassword = $Secrets["AZURE_DB_ADMIN_PASSWORD"]
            Sku           = "Standard_B1ms"
            Tier          = "Burstable"
            StorageGb     = 32
        }
        Storage = @{
            AccountName = "$($env.storage_account)$suffix"
            Sku         = "Standard_LRS"
            Containers  = $containers
        }
        VMs = @{
            Count     = $env.vm.count
            Size      = $env.vm.size
            Image     = $env.vm.image
            Gpu       = $env.vm.gpu
            AdminUser = $deployment.admin.vm_user
        }
        Experiment = @{
            InfraConfig         = $env.infra_config
            ModelConfigs        = $modelConfigs
            ExperimentConfigs   = $experimentConfigs
            DataSource          = $env.data_source
            ExpectedCheckpoints = $env.expected_checkpoints
            WandbMode           = $env.wandb_mode
            WandbApiKey         = $Secrets["AZURE_WANDB_API_KEY"]
        }
        Compose = @{
            File = $env.compose_file
        }
        Github = @{
            RepoUrl = $deployment.github.repo_url
            Branch  = $deployment.github.branch
        }
    }
}
