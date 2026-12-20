$ProjectRoot = Split-Path -Parent $PSScriptRoot
$GridRoot = Join-Path $ProjectRoot 'runs\ionrad_v2_20260825\gate_b\production_grid'
if (-not (Test-Path -LiteralPath $GridRoot)) {
    throw "Production-grid directory does not exist: $GridRoot"
}
$StopPath = Join-Path $GridRoot 'STOP_REQUESTED'
New-Item -ItemType File -Force -Path $StopPath | Out-Null
Write-Host 'Graceful grid stop requested. Running Cloudy models will finish; no new models will start.'
