$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$StopPath = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\gate_b\production_grid\STOP_REQUESTED'
New-Item -ItemType File -Force -Path $StopPath | Out-Null
Write-Host 'Graceful grid stop requested. Running Cloudy models will finish; no new models will start.'

