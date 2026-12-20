param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('100', '1000')]
    [string]$Stage
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$StageRoot = Join-Path $ProjectRoot "runs\ionrad_v3_20260910\gate_f\survey_v39\stage_$Stage"
if (-not (Test-Path -LiteralPath $StageRoot)) {
    throw "Stage directory does not exist: $StageRoot"
}
New-Item -ItemType File -Force -Path (Join-Path $StageRoot 'STOP_REQUESTED') | Out-Null
Write-Output "Graceful stop requested for v3.9 stage $Stage."
