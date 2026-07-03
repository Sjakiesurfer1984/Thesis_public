# =============================================================================
# scripts/provision/database.ps1
#
# PostgreSQL Flexible Server and the manifest database.
# Loaded by scripts/azure_provision.ps1. Never run this file directly.
#
# The db create subcommand has used both --database-name and --name across
# Azure CLI versions, and --database-name on server create was repurposed
# for elastic clusters only. This module probes the installed CLI's help
# output to pick the flag it actually supports, so CLI drift does not
# break provisioning again.
# =============================================================================


function New-DatabaseServer {
    param($Config)

    Write-Host "=== PostgreSQL ===" -ForegroundColor Cyan

    # Ensure PostgreSQL server exists (idempotent).
    $null = az postgres flexible-server show `
        --resource-group $Config.ResourceGroup.Name `
        --name           $Config.Database.ServerName `
        --only-show-errors 2>$null

    if ($LASTEXITCODE -eq 0) {

        Write-Host "PostgreSQL server already exists." -ForegroundColor Gray

    }
    else {

        Write-Host "Creating PostgreSQL server..." -ForegroundColor Gray

        $null = az postgres flexible-server create `
            --resource-group $Config.ResourceGroup.Name `
            --name           $Config.Database.ServerName `
            --location       $Config.ResourceGroup.Location `
            --admin-user     $Config.Database.AdminUser `
            --admin-password $Config.Database.AdminPassword `
            --sku-name       $Config.Database.Sku `
            --tier           $Config.Database.Tier `
            --storage-size   $Config.Database.StorageGb `
            --public-access  0.0.0.0

        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create PostgreSQL Flexible Server."
        }
    }

    Write-Host "Ensuring database '$($Config.Database.DatabaseName)' exists..." -ForegroundColor Gray

    # Probe the installed CLI to determine which flag it supports.
    $dbHelp = az postgres flexible-server db create -h 2>&1

    if ($dbHelp -match "(?m)^\s*--database-name\b") {
        $dbParameter = "--database-name"
    }
    elseif ($dbHelp -match "(?m)^\s*--name\b") {
        $dbParameter = "--name"
    }
    else {
        throw "Unsupported Azure CLI: unable to determine database parameter."
    }

    # Check whether the database exists.
    if ($dbParameter -eq "--database-name") {

        $null = az postgres flexible-server db show `
            --resource-group $Config.ResourceGroup.Name `
            --server-name    $Config.Database.ServerName `
            --database-name  $Config.Database.DatabaseName `
            --only-show-errors 2>$null

    }
    else {

        $null = az postgres flexible-server db show `
            --resource-group $Config.ResourceGroup.Name `
            --server-name    $Config.Database.ServerName `
            --name           $Config.Database.DatabaseName `
            --only-show-errors 2>$null

    }

    if ($LASTEXITCODE -ne 0) {

        Write-Host "Creating database..." -ForegroundColor Gray

        if ($dbParameter -eq "--database-name") {

            $null = az postgres flexible-server db create `
                --resource-group $Config.ResourceGroup.Name `
                --server-name    $Config.Database.ServerName `
                --database-name  $Config.Database.DatabaseName `
                --only-show-errors

        }
        else {

            $null = az postgres flexible-server db create `
                --resource-group $Config.ResourceGroup.Name `
                --server-name    $Config.Database.ServerName `
                --name           $Config.Database.DatabaseName `
                --only-show-errors

        }

        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create PostgreSQL database."
        }
    }
    else {
        Write-Host "Database already exists." -ForegroundColor Gray
    }

    $dsn = "postgresql://$($Config.Database.AdminUser):$($Config.Database.AdminPassword)@$($Config.Database.ServerName).postgres.database.azure.com:5432/$($Config.Database.DatabaseName)"

    Write-Host "Database ready."

    return $dsn
}
