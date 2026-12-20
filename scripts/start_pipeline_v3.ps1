param(
    [int]$Shards = 12,
    [string]$ConfirmFullRun = ''
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$RunRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910'
$PidPath = Join-Path $RunRoot 'pipeline_process.json'
if ($ConfirmFullRun -ne 'USER_INITIATED_FULL_RUN_V31') {
    throw 'Use -ConfirmFullRun USER_INITIATED_FULL_RUN_V31 to start the complete scientific pipeline.'
}
if ($Shards -lt 1) { throw 'Shards must be at least one.' }
if (Test-Path -LiteralPath $PidPath) {
    $Old = Get-Content -Raw -LiteralPath $PidPath | ConvertFrom-Json
    if (Get-Process -Id $Old.pid -ErrorAction SilentlyContinue) { throw 'The v3 pipeline is already running.' }
}
New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null
$LogRoot = Join-Path $RunRoot 'logs'
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$Stdout = Join-Path $LogRoot 'pipeline.out.log'
$Stderr = Join-Path $LogRoot 'pipeline.err.log'
$Arguments = @('-u', 'src/run_pipeline_v3.py', '--config', 'config/galaxy_v3.yaml', '--shards', $Shards, '--confirm-full-run', $ConfirmFullRun)
$Process = Start-Process -FilePath $PythonExe -ArgumentList $Arguments -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
[pscustomobject]@{pid=$Process.Id; stdout=$Stdout; stderr=$Stderr} | ConvertTo-Json | Set-Content -LiteralPath $PidPath -Encoding UTF8
Write-Host "IonRad v3.1 complete pipeline started with PID $($Process.Id)."
Write-Host '.\.venv\Scripts\python.exe src\monitor_pipeline_v3.py --config config\galaxy_v3.yaml --watch'
Write-Host 'Get-Content runs\ionrad_v3_20260910\logs\pipeline.out.log -Wait'
