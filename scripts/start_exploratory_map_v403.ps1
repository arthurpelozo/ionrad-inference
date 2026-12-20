param(
    [ValidateRange(1, 8)]
    [int]$Workers = 6,
    [ValidateRange(1, 1000)]
    [int]$MaxCases = 1000,
    [switch]$RetryFailed
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$RunRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\gate_f\exploratory_map_v403'
$LogRoot = Join-Path $RunRoot 'logs'
$ProcessFile = Join-Path $RunRoot 'runner_process.json'

New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
if (Test-Path -LiteralPath $ProcessFile) {
    $Previous = Get-Content -LiteralPath $ProcessFile -Raw | ConvertFrom-Json
    $Existing = Get-CimInstance Win32_Process -Filter "ProcessId=$($Previous.pid)" -ErrorAction SilentlyContinue
    if ($null -ne $Existing -and $Existing.CommandLine -like '*exploratory_map_v403.py*') {
        throw "The v4.0.3 exploratory MAP runner is already active (PID $($Previous.pid))."
    }
}

$Arguments = @(
    '-u', 'src\exploratory_map_v403.py', 'run', '--config',
    'config\exploratory_map_v403.yaml', '--workers', $Workers,
    '--max-cases', $MaxCases
)
if ($RetryFailed) { $Arguments += '--retry-failed' }
$Stdout = Join-Path $LogRoot 'exploratory_map_v403.out.log'
$Stderr = Join-Path $LogRoot 'exploratory_map_v403.err.log'
$Process = Start-Process -FilePath $PythonExe -ArgumentList $Arguments `
    -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr

[pscustomobject]@{
    pid = $Process.Id
    started_utc = [DateTime]::UtcNow.ToString('o')
    workers = $Workers
    max_cases = $MaxCases
    stdout = $Stdout
    stderr = $Stderr
} | ConvertTo-Json | Set-Content -LiteralPath $ProcessFile -Encoding UTF8

Write-Output "Started v4.0.3 exploratory MAP (PID $($Process.Id), workers=$Workers, max_cases=$MaxCases)."
Write-Output ".\.venv\Scripts\python.exe src\exploratory_map_v403.py status --watch --interval 30"
