param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('100', '1000', '10000', 'full')]
    [string]$Stage
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$StopPath = Join-Path $ProjectRoot "runs\ionrad_v3_20260910\gate_f\survey\stage_$Stage\STOP_REQUESTED"
New-Item -ItemType File -Force -Path $StopPath | Out-Null
Write-Host "Graceful stop requested for v3 stage $Stage."

