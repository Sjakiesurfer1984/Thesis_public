# =============================================================================
# scripts/provision/storage.ps1
#
# Blob Storage account and per-tier containers.
# Loaded by scripts/azure_provision.ps1. Never run this file directly.
# =============================================================================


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
