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
$ConfigPath = Join-Path $ProjectRoot 'config\galaxy.yaml'
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$SurveyRoot = Join-Path $ProjectRoot 'runs\ionrad_v2_20260825\gate_f\survey'
$StageRoot = Join-Path $SurveyRoot "stage_$Stage"
$ReadyPath = Join-Path $SurveyRoot 'READY_FOR_SURVEY.json'
$RowsPath = Join-Path $StageRoot 'rows.csv'

if ($Stage -eq 'full' -and $ConfirmFullRun -ne 'USER_INITIATED_FULL_RUN') {
    throw 'The full stage requires -ConfirmFullRun USER_INITIATED_FULL_RUN.'
}
if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw 'The project Python environment is missing. Create .venv and install requirements-v2.txt.'
}
if (-not (Test-Path -LiteralPath $ReadyPath)) {
    throw 'READY_FOR_SURVEY.json is missing. Complete the grid, emulator, and recovery gates first.'
}
$ConfigHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $ConfigPath).Hash
$Ready = Get-Content -Raw -LiteralPath $ReadyPath | ConvertFrom-Json
if ($Ready.ready -ne $true -or $Ready.config_sha256 -ne $ConfigHash) {
    throw 'READY_FOR_SURVEY.json is false or belongs to another configuration.'
}
$PreviousStage = switch ($Stage) {
    '1000' { '100' }
    '10000' { '1000' }
    'full' { '10000' }
    default { $null }
}
if ($null -ne $PreviousStage) {
    $PreviousRoot = Join-Path $SurveyRoot "stage_$PreviousStage"
    $PreviousGatePath = Join-Path $PreviousRoot 'STAGE_GATE_PASSED.json'
    $PreviousValidationPath = Join-Path $PreviousRoot 'stage_validation.json'
    if (-not (Test-Path -LiteralPath $PreviousGatePath) -or -not (Test-Path -LiteralPath $PreviousValidationPath)) {
        throw "Stage $PreviousStage must pass validation before stage $Stage can start."
    }
    $PreviousGate = Get-Content -Raw -LiteralPath $PreviousGatePath | ConvertFrom-Json
    $PreviousValidationHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $PreviousValidationPath).Hash
    if ($PreviousGate.passed -ne $true -or
        $PreviousGate.config_sha256 -ne $ConfigHash -or
        $PreviousGate.stage_validation_sha256 -ne $PreviousValidationHash) {
        throw "The validation marker for stage $PreviousStage is stale or invalid."
    }
}
if (-not (Test-Path -LiteralPath $RowsPath)) {
    throw 'The stage row list is missing. Run: python src/prepare_survey_v2.py'
}
if ($Shards -lt 1) {
    throw 'Shards must be at least 1.'
}
$DriveName = [System.IO.Path]::GetPathRoot($ProjectRoot).Substring(0, 1)
$FreeGB = (Get-PSDrive -Name $DriveName).Free / 1GB
if ($FreeGB -lt 50) {
    throw ("At least 50 GB free disk space is required; found {0:N2} GB." -f $FreeGB)
}

$StopPath = Join-Path $StageRoot 'STOP_REQUESTED'
$PidPath = Join-Path $StageRoot 'worker_processes.json'
if (Test-Path -LiteralPath $PidPath) {
    $ActivePids = @(
        Get-Content -Raw -LiteralPath $PidPath | ConvertFrom-Json |
            ForEach-Object { Get-Process -Id $_.pid -ErrorAction SilentlyContinue } |
            Where-Object { $_.ProcessName -match '^python' }
    )
    if ($ActivePids.Count -gt 0) {
        throw "Stage $Stage already has active Python worker processes."
    }
}
if (Test-Path -LiteralPath $StopPath) {
    Remove-Item -LiteralPath $StopPath
}
$LogRoot = Join-Path $StageRoot 'logs'
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$Restarts = if ($Stage -in @('100', '1000')) { 2 } else { 1 }
$Processes = @()

for ($Shard = 0; $Shard -lt $Shards; $Shard++) {
    $Arguments = @(
        'src/run_survey_worker_v2.py',
        '--config', 'config/galaxy.yaml',
        '--stage', $Stage,
        '--shard', $Shard,
        '--shards', $Shards,
        '--restarts', $Restarts
    )
    if ($RetryFailed) {
        $Arguments += '--retry-failed'
    }
    $Stdout = Join-Path $LogRoot ("shard_{0:D3}.out.log" -f $Shard)
    $Stderr = Join-Path $LogRoot ("shard_{0:D3}.err.log" -f $Shard)
    $Process = Start-Process -FilePath $PythonExe -ArgumentList $Arguments `
        -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
    $Processes += [pscustomobject]@{
        shard = $Shard
        pid = $Process.Id
        stdout = $Stdout
        stderr = $Stderr
    }
}

$Processes | ConvertTo-Json | Set-Content -LiteralPath $PidPath -Encoding UTF8
Write-Host "Started $Shards IonRad v2 workers for stage $Stage."
Write-Host "Monitor with: .\.venv\Scripts\python.exe src/monitor_survey_v2.py --stage $Stage --watch"
Write-Host "Request a graceful stop with: powershell -File scripts/stop_ionrad_v2.ps1 -Stage $Stage"
