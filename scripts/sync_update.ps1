# =============================================================================
# sync_update.ps1
#
# Run this after extracting a new zip over the repo root, every update round.
# Shows you exactly what changed before committing (so a silent extraction
# overwrite never surprises you), then commits and pushes in one go.
#
# Usage:
#   .\scripts\sync_update.ps1 "short description of what changed"
# =============================================================================

param(
    [Parameter(Mandatory=$true)]
    [string]$Message
)

Write-Host "=== What changed since the last commit ===" -ForegroundColor Cyan
git status --short

Write-Host ""
Write-Host "=== Files changed, lines added/removed ===" -ForegroundColor Cyan
git diff --stat

Write-Host ""
$confirm = Read-Host "Does this look right? Commit and push? (y/n)"
if ($confirm -ne "y") {
    Write-Host "Aborted. Nothing committed." -ForegroundColor Yellow
    exit
}

git add .
git commit -m "$Message"
git push origin main

Write-Host ""
Write-Host "=== Done. Pushed to origin/main. ===" -ForegroundColor Green








