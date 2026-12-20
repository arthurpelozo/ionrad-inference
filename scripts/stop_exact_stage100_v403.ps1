$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$RunRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\gate_f\exact_stage100_v403'
$StopPath = Join-Path $RunRoot 'STOP_REQUESTED'
New-Item -ItemType File -Force -Path $StopPath | Out-Null
Write-Output 'Stop requested. Workers will stop after their current galaxy and retain completed cases.'
