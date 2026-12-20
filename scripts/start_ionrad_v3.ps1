param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('100', '1000', '10000', 'full')]
    [string]$Stage,
    [int]$Shards = 12,
    [switch]$RetryFailed,
    [string]$ConfirmFullRun = ''
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$ConfigPath = Join-Path $ProjectRoot 'config\galaxy_v3.yaml'
$SurveyRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\gate_f\survey'
$StageRoot = Join-Path $SurveyRoot "stage_$Stage"
$RowsPath = Join-Path $StageRoot 'rows.csv'
$ReadyPath = Join-Path $SurveyRoot 'READY_FOR_SURVEY.json'
if ($Stage -eq 'full' -and $ConfirmFullRun -ne 'USER_INITIATED_FULL_RUN_V31') {
    throw 'The full survey stage requires -ConfirmFullRun USER_INITIATED_FULL_RUN_V31.'
}
if (-not (Test-Path -LiteralPath $ReadyPath) -or -not (Test-Path -LiteralPath $RowsPath)) {
    throw 'Survey-ready marker or stage rows are absent; finish the upstream gates first.'
}
$ConfigHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $ConfigPath).Hash
$Ready = Get-Content -Raw -LiteralPath $ReadyPath | ConvertFrom-Json
if ($Ready.ready -ne $true -or $Ready.config_sha256 -ne $ConfigHash) { throw 'Survey-ready marker is false or stale.' }
$Previous = switch ($Stage) {'1000' {'100'} '10000' {'1000'} 'full' {'10000'} default {$null}}
if ($null -ne $Previous) {
    $GatePath = Join-Path $SurveyRoot "stage_$Previous\STAGE_GATE_PASSED.json"
    if (-not (Test-Path -LiteralPath $GatePath)) { throw "Stage $Previous has not passed." }
    $Gate = Get-Content -Raw -LiteralPath $GatePath | ConvertFrom-Json
    if ($Gate.passed -ne $true -or $Gate.config_sha256 -ne $ConfigHash) { throw "Stage $Previous marker is false or stale." }
}
if ($Shards -lt 1) { throw 'Shards must be at least one.' }
$StopPath = Join-Path $StageRoot 'STOP_REQUESTED'
if (Test-Path -LiteralPath $StopPath) { Remove-Item -LiteralPath $StopPath }
$LogRoot = Join-Path $StageRoot 'logs'
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$Restarts = if ($Stage -in @('100', '1000')) {2} else {1}
$Processes = @()
for ($Shard = 0; $Shard -lt $Shards; $Shard++) {
    $Arguments = @('src/run_survey_worker_v3.py', '--config', 'config/galaxy_v3.yaml', '--stage', $Stage, '--shard', $Shard, '--shards', $Shards, '--restarts', $Restarts, '--confirm-full-run', $ConfirmFullRun)
    if ($RetryFailed) { $Arguments += '--retry-failed' }
    $Stdout = Join-Path $LogRoot ("shard_{0:D3}.out.log" -f $Shard)
    $Stderr = Join-Path $LogRoot ("shard_{0:D3}.err.log" -f $Shard)
    $Process = Start-Process -FilePath $PythonExe -ArgumentList $Arguments -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
    $Processes += [pscustomobject]@{shard=$Shard; pid=$Process.Id; stdout=$Stdout; stderr=$Stderr}
}
$Processes | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $StageRoot 'worker_processes.json') -Encoding UTF8
Write-Host "Started $Shards IonRad v3.1 workers for stage $Stage."
Write-Host ".\.venv\Scripts\python.exe src\monitor_survey_v3.py --config config\galaxy_v3.yaml --stage $Stage --watch"
