param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('100', '1000')]
    [string]$Stage,
    [ValidateRange(1, 8)]
    [int]$Shards = 6,
    [switch]$RetryFailed,
    [switch]$RetryInvalid
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$SurveyRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\gate_f\survey_v39'
$StageRoot = Join-Path $SurveyRoot "stage_$Stage"
$RowsPath = Join-Path $StageRoot 'rows.csv'
$ReadyPath = Join-Path $SurveyRoot 'READY_FOR_STAGE_100_V39.json'
if (-not (Test-Path -LiteralPath $ReadyPath) -or -not (Test-Path -LiteralPath $RowsPath)) {
    throw 'The v3.9 pre-batch gate or stage rows are absent.'
}
if ($Stage -eq '1000') {
    $PriorGate = Join-Path $SurveyRoot 'stage_100\STAGE_GATE_PASSED_V39.json'
    $PriorSensitivity = Join-Path $SurveyRoot 'stage_100\sensitivity_summary_v39.json'
    if (-not (Test-Path -LiteralPath $PriorGate) -or -not (Test-Path -LiteralPath $PriorSensitivity)) {
        throw 'Stage 100 validation and sensitivity must pass before stage 1000.'
    }
}
$StopPath = Join-Path $StageRoot 'STOP_REQUESTED'
if (Test-Path -LiteralPath $StopPath) { Remove-Item -LiteralPath $StopPath }
$LogRoot = Join-Path $StageRoot 'logs'
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$Processes = @()
for ($Shard = 0; $Shard -lt $Shards; $Shard++) {
    $Arguments = @(
        'src/run_survey_worker_v39.py', '--stage', $Stage, '--shard', $Shard,
        '--shards', $Shards, '--restarts', 2
    )
    if ($RetryFailed) { $Arguments += '--retry-failed' }
    if ($RetryInvalid) { $Arguments += '--retry-invalid' }
    $Stdout = Join-Path $LogRoot ("shard_{0:D3}.out.log" -f $Shard)
    $Stderr = Join-Path $LogRoot ("shard_{0:D3}.err.log" -f $Shard)
    $Process = Start-Process -FilePath $PythonExe -ArgumentList $Arguments `
        -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
    $Processes += [pscustomobject]@{
        shard=$Shard; pid=$Process.Id; stdout=$Stdout; stderr=$Stderr
    }
}
$Processes | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $StageRoot 'worker_processes.json') -Encoding UTF8
Write-Output "Started $Shards IonRad v3.9 workers for stage $Stage."
Write-Output ".\.venv\Scripts\python.exe src\monitor_survey_v39.py --stage $Stage --watch"
