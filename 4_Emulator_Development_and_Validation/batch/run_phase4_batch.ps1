
# Phase 4 Batch Runner - PowerShell 5.1 Compatible
# Processes all galaxies using parallel jobs
# IMPORTANT: This script must be run directly in PowerShell, not via -File

$rowsFile = "rows_to_process.txt"
if (Test-Path "rows_to_process_remaining.txt") {
    $rowsFile = "rows_to_process_remaining.txt"
}

$rows = Get-Content $rowsFile
$totalRows = $rows.Count
$parallelJobs = 8
$batchSize = [Math]::Ceiling($totalRows / $parallelJobs)

Write-Host "Starting Phase 4 batch processing..." -ForegroundColor Green
Write-Host "Rows file: $rowsFile" -ForegroundColor Yellow
Write-Host "Total rows: $totalRows"
Write-Host "Parallel jobs: $parallelJobs"
Write-Host "Rows per job: ~$batchSize"
Write-Host "Settings: --nwalkers 16 --nsteps 800 --burn-in 200 --thin 2" -ForegroundColor Yellow
Write-Host ""

# Change to script directory for jobs to work correctly
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $scriptDir) { $scriptDir = Get-Location }

$jobs = @()
for ($i = 0; $i -lt $parallelJobs; $i++) {
    $start = $i * $batchSize
    $end = [Math]::Min($start + $batchSize, $totalRows)
    if ($start -ge $end) { continue }
    $jobRows = $rows[$start..($end-1)]
    
    $scriptBlock = {
        param($rowList, $jobId, $workDir)
        Set-Location $workDir
        foreach ($row in $rowList) {
            python src/infer_continuous.py `
                --artifacts "models/emulator_extended" `
                --obs "data/processed/galaxies_science_ready_dereddened.csv" `
                --row $row `
                --use-logz-auroral-lines `
                --nwalkers 16 `
                --nsteps 800 `
                --burn-in 200 `
                --thin 2
        }
    }
    
    $job = Start-Job -ScriptBlock $scriptBlock -ArgumentList $jobRows, $i, $scriptDir
    $jobs += $job
    Write-Host "Started Job $($job.Id) (rows $start to $($end-1))" -ForegroundColor Cyan
}

Write-Host ""
Write-Host "All jobs started successfully!" -ForegroundColor Green
Write-Host ""
Write-Host "Monitor progress with: Get-Job | Format-Table" -ForegroundColor Yellow
Write-Host "Or use: .\monitor_batch.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "Expected completion: ~43 days" -ForegroundColor Gray
Write-Host "Jobs will continue running even if you close this window." -ForegroundColor Gray
