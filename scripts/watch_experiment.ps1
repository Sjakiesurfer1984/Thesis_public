# =============================================================================
# watch_experiment.ps1
#
# Streams live training logs from a running Azure VM directly to this
# terminal. Every job shows tier, seed, checkpoint, job_type, and the
# key hyperparams (LR, dropout, threshold) on a [STARTING] line, then
# per-epoch MAE, then elapsed time and manifest totals on [DONE].
#
# Usage:
#   .\scripts\watch_experiment.ps1
#   .\scripts\watch_experiment.ps1 -ResourceGroup thesis-rg -VmName thesis-worker-1
#
# Press Ctrl+C to stop watching. The experiment keeps running on the VM.
# =============================================================================

param(
    [string]$ResourceGroup = "thesis-free-tier-test-rg",
    [string]$VmName        = "thesis-test-worker-1"
)

Write-Host "Fetching VM IP..." -ForegroundColor Cyan
$ip = az vm show `
    --resource-group $ResourceGroup `
    --name           $VmName `
    --show-details   `
    --query          publicIps `
    -o tsv

if (-not $ip) {
    Write-Host "Could not find public IP for $VmName in $ResourceGroup." -ForegroundColor Red
    Write-Host "Check that the VM is running:"
    Write-Host "  az vm list --resource-group $ResourceGroup --output table"
    exit 1
}

Write-Host "Connecting to $VmName at $ip..." -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop watching. The experiment keeps running on the VM." -ForegroundColor Yellow
Write-Host ""

# -t allocates a pseudo-terminal so Ctrl+C propagates cleanly.
# docker logs --follow streams the container stdout+stderr in real time.
# 2>&1 merges stderr (Python logging goes to stderr by default via basicConfig)
# into stdout so everything appears in this terminal.
ssh -t "azureuser@$ip" "docker logs -f `$(docker ps -q) 2>&1"


