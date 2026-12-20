param(
    [ValidateRange(1, 8)]
    [int]$Workers = 6,
    [ValidateRange(1, 118)]
    [int]$MaxCases = 118,
    [switch]$RetryInvalid
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$RunRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\observation_model_v40\out_of_family_v402'
$LogRoot = Join-Path $RunRoot 'logs'
$ProcessFile = Join-Path $RunRoot 'runner_process.json'

New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
if (Test-Path -LiteralPath $ProcessFile) {
    $Previous = Get-Content -LiteralPath $ProcessFile -Raw | ConvertFrom-Json
    $Existing = Get-CimInstance Win32_Process -Filter "ProcessId=$($Previous.pid)" -ErrorAction SilentlyContinue
    if ($null -ne $Existing -and $Existing.CommandLine -like '*systematic_recovery_v402.py*') {
        throw "The v4.0.2 out-of-family runner is already active (PID $($Previous.pid))."
    }
}

$Arguments = @(
    '-u', 'src\systematic_recovery_v402.py', 'run', '--config',
    'config\out_of_family_v402.yaml',
    '--workers', $Workers, '--max-cases', $MaxCases
)
if ($RetryInvalid) { $Arguments += '--retry-invalid' }
$Stdout = Join-Path $LogRoot 'out_of_family_v402.out.log'
$Stderr = Join-Path $LogRoot 'out_of_family_v402.err.log'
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

Write-Output "Started v4.0.2 out-of-family recovery (PID $($Process.Id), workers=$Workers, max_cases=$MaxCases)."
Write-Output ".\.venv\Scripts\python.exe src\systematic_recovery_v402.py status --watch"
