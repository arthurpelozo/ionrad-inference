$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ProcessFile = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\gate_f\exploratory_map_v403\runner_process.json'
if (-not (Test-Path -LiteralPath $ProcessFile)) {
    Write-Output 'No v4.0.3 exploratory MAP process record exists.'
    exit 0
}
$Record = Get-Content -LiteralPath $ProcessFile -Raw | ConvertFrom-Json
$Process = Get-CimInstance Win32_Process -Filter "ProcessId=$($Record.pid)" -ErrorAction SilentlyContinue
if ($null -eq $Process -or $Process.CommandLine -notlike '*exploratory_map_v403.py*') {
    Write-Output "Recorded PID $($Record.pid) is not an active exploratory MAP runner."
    exit 0
}
Stop-Process -Id $Record.pid
Write-Output "Stopped v4.0.3 exploratory MAP runner PID $($Record.pid). Completed case files are retained for resume."
