param([int]$Seconds = 30)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = 'src'

while ($true) {
    Clear-Host
    $status = (& '.\.venv\Scripts\python.exe' 'src\run_reference_stage1000_v410.py' status | Out-String | ConvertFrom-Json)
    $statePath = 'runs\ionrad_v3_20260910\PIPELINE_STATE.json'
    $actualWorkers = 3
    if (Test-Path -LiteralPath $statePath) {
        $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        if ($state.active_workers) { $actualWorkers = [int]$state.active_workers }
    }
    $correctedHours = $null
    if ($null -ne $status.median_case_seconds) {
        $correctedHours = [double]$status.remaining * [double]$status.median_case_seconds / $actualWorkers / 3600.0
    }
    $progress = 'runs\ionrad_v3_20260910\observation_model_v410\reference_stage1000\reference_stage1000_progress_v410.json'
    if (Test-Path -LiteralPath $progress) {
        $value = Get-Content -LiteralPath $progress -Raw | ConvertFrom-Json
        if ($value.status -eq 'running_memory_bounded') {
            $status = $value
            $correctedHours = $null
            if ($null -ne $status.median_success_seconds) {
                $correctedHours = [double]$status.remaining_until_1000_valid * [double]$status.median_success_seconds / $actualWorkers / 3600.0
            }
        }
    }
    $status | Add-Member -NotePropertyName actual_workers -NotePropertyValue $actualWorkers -Force
    $status | Add-Member -NotePropertyName corrected_remaining_hours_at_actual_workers -NotePropertyValue $correctedHours -Force
    $status | ConvertTo-Json -Depth 4
    if (Test-Path -LiteralPath $progress) {
        $value = Get-Content -LiteralPath $progress -Raw | ConvertFrom-Json
        if ($value.status -eq 'complete') { break }
    }
    Start-Sleep -Seconds $Seconds
}
