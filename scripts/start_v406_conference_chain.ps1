param(
    [int]$PollSeconds = 15
)

$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $workspace
$python = Join-Path $workspace '.venv\Scripts\python.exe'
$syntheticRoot = Join-Path $workspace 'runs\ionrad_v3_20260910\observation_model_v406\synthetic_pilot'
$syntheticProgress = Join-Path $syntheticRoot 'synthetic_pilot_progress_v406.json'
$syntheticSummary = Join-Path $syntheticRoot 'synthetic_pilot_summary_v406.json'
$mapRoot = Join-Path $workspace 'runs\ionrad_v3_20260910\gate_f\exploratory_map_v406'
$mapProgress = Join-Path $mapRoot 'progress_v406.json'
New-Item -ItemType Directory -Force -Path $mapRoot | Out-Null

while ($true) {
    if (Test-Path -LiteralPath $syntheticProgress) {
        $progress = Get-Content -LiteralPath $syntheticProgress -Raw | ConvertFrom-Json
        if ($progress.status -eq 'complete') {
            if ([int]$progress.failed -ne 0) {
                throw "Synthetic pilot completed with $($progress.failed) failures."
            }
            break
        }
    }
    Start-Sleep -Seconds ([Math]::Max($PollSeconds, 5))
}

& $python -u src\summarize_sii_synthetic_pilot_v406.py
if ($LASTEXITCODE -ne 0) {
    throw "Synthetic-pilot summarization failed with exit code $LASTEXITCODE."
}
$summary = Get-Content -LiteralPath $syntheticSummary -Raw | ConvertFrom-Json
if ($summary.synthetic_pilot_gate_passed -ne $true) {
    throw 'The preregistered synthetic pilot gate failed; the 1000-galaxy v4.0.6 MAP run was not started.'
}

& $python -u src\exploratory_map_v406.py run --workers 8 --max-cases 8
if ($LASTEXITCODE -ne 0) {
    throw "The eight-case v4.0.6 smoke run failed with exit code $LASTEXITCODE."
}
$smoke = Get-Content -LiteralPath $mapProgress -Raw | ConvertFrom-Json
if ([int]$smoke.failed -ne 0 -or [int]$smoke.completed -lt 8) {
    throw "The eight-case v4.0.6 smoke run did not complete cleanly."
}

& $python -u src\exploratory_map_v406.py run --workers 8
if ($LASTEXITCODE -ne 0) {
    throw "The v4.0.6 1000-galaxy MAP run failed with exit code $LASTEXITCODE."
}
