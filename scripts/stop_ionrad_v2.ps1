param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('100', '1000', '10000', 'full')]
    [string]$Stage
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$StageRoot = Join-Path $ProjectRoot "runs\ionrad_v2_20260825\gate_f\survey\stage_$Stage"
if (-not (Test-Path -LiteralPath $StageRoot)) {
    throw "Stage directory does not exist: $StageRoot"
}
$StopPath = Join-Path $StageRoot 'STOP_REQUESTED'
New-Item -ItemType File -Force -Path $StopPath | Out-Null
Write-Host 'Graceful stop requested. Workers will stop after their current galaxy and can be resumed safely.'
