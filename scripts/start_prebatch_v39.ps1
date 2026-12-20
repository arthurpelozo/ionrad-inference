param(
    [int]$Workers = 6
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$LogRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\logs'
$Stdout = Join-Path $LogRoot 'prebatch_v39.out.log'
$Stderr = Join-Path $LogRoot 'prebatch_v39.err.log'
$Runner = Join-Path $ProjectRoot 'scripts\run_prebatch_v39.ps1'
$RunnerArgument = '"' + $Runner + '"'

New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $Runner)) {
    throw "Runner not found: $Runner"
}

$process = Start-Process -FilePath 'powershell.exe' `
    -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $RunnerArgument, '-Workers', $Workers) `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $Stdout `
    -RedirectStandardError $Stderr `
    -WindowStyle Hidden `
    -PassThru

Write-Output "IonRad v3.9 pre-batch validation started. PID=$($process.Id)"
Write-Output "Monitor: .\.venv\Scripts\python.exe src\monitor_prebatch_v39.py --watch"
Write-Output "Log: Get-Content '$Stdout' -Wait"
