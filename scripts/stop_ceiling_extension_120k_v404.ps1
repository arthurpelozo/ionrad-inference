$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$RunRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\gate_f\ceiling_extension_120k_v404'
New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null
New-Item -ItemType File -Force -Path (Join-Path $RunRoot 'STOP_REQUESTED') | Out-Null
Write-Output 'Stop requested. Active cases finish before each worker exits.'
