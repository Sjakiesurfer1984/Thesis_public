# =============================================================================
# azure_teardown.ps1
# Stops all VMs and the database. Blob Storage is preserved.
# Run when the experiment is complete.
# =============================================================================

$RESOURCE_GROUP = "thesis-rg"
$DB_SERVER_NAME  = "thesis-manifest-db"
$NUM_WORKERS     = 2

Write-Host "=== Stopping VMs ===" -ForegroundColor Cyan
for ($i = 1; $i -le $NUM_WORKERS; $i++) {
    az vm deallocate --resource-group $RESOURCE_GROUP --name "thesis-worker-$i"
    Write-Host "thesis-worker-$i deallocated" -ForegroundColor Green
}

Write-Host "=== Stopping Postgres ===" -ForegroundColor Cyan
az postgres flexible-server stop `
    --resource-group $RESOURCE_GROUP `
    --name $DB_SERVER_NAME

Write-Host ""
Write-Host "=== DONE ===" -ForegroundColor Green
Write-Host "Compute billing stopped. Results are safe in Blob Storage." -ForegroundColor Green
Write-Host ""
Write-Host "To restart later:" -ForegroundColor Yellow
Write-Host "  az vm start --resource-group $RESOURCE_GROUP --name thesis-worker-1" -ForegroundColor Yellow
Write-Host "To delete everything permanently:" -ForegroundColor Yellow
Write-Host "  az group delete --name $RESOURCE_GROUP --yes" -ForegroundColor Red








