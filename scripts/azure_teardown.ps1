# =============================================================================
# azure_teardown.ps1
#
# Stops all worker VMs and the database to halt compute billing. Blob
# Storage is preserved so results survive. Run when the experiment is done.
#
# Resource group, server name, and worker count are parameters with the
# production defaults, so this works whether you ran the production script
# or need to point it at a differently-named deployment (e.g. a colleague
# who used AZURE_RESOURCE_SUFFIX).
#
# Usage:
#   .\scripts\azure_teardown.ps1
#   .\scripts\azure_teardown.ps1 -ResourceGroup "thesis-rgep" -DbServerName "thesis-manifest-dbep"
# =============================================================================

param(
    [string]$ResourceGroup = "thesis-rg",
    [string]$DbServerName  = "thesis-manifest-db",
    [int]$NumWorkers       = 2
)

Write-Host "=== Stopping VMs ===" -ForegroundColor Cyan
for ($i = 1; $i -le $NumWorkers; $i++) {
    az vm deallocate --resource-group $ResourceGroup --name "thesis-worker-$i"
    Write-Host "thesis-worker-$i deallocated" -ForegroundColor Green
}

Write-Host "=== Stopping Postgres ===" -ForegroundColor Cyan
az postgres flexible-server stop `
    --resource-group $ResourceGroup `
    --name $DbServerName

Write-Host ""
Write-Host "=== DONE ===" -ForegroundColor Green
Write-Host "Compute billing stopped. Results are safe in Blob Storage." -ForegroundColor Green
Write-Host ""
Write-Host "To restart later:" -ForegroundColor Yellow
Write-Host "  az vm start --resource-group $ResourceGroup --name thesis-worker-1" -ForegroundColor Yellow
Write-Host "To delete everything permanently:" -ForegroundColor Yellow
Write-Host "  az group delete --name $ResourceGroup --yes" -ForegroundColor Red
