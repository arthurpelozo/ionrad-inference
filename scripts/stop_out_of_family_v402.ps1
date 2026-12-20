$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ProcessFile = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\observation_model_v40\out_of_family_v402\runner_process.json'
if (-not (Test-Path -LiteralPath $ProcessFile)) {
    Write-Output 'No v4.0.2 out-of-family process record exists.'
    exit 0
}
$Record = Get-Content -LiteralPath $ProcessFile -Raw | ConvertFrom-Json
$Process = Get-CimInstance Win32_Process -Filter "ProcessId=$($Record.pid)" -ErrorAction SilentlyContinue
if ($null -eq $Process) {
    Write-Output "Recorded PID $($Record.pid) is no longer active."
    exit 0
}
if ($Process.CommandLine -notlike '*systematic_recovery_v402.py*') {
    throw "PID $($Record.pid) no longer belongs to the v4.0.2 runner; refusing to stop it."
}
Stop-Process -Id $Record.pid
Write-Output "Stop requested for v4.0.2 runner PID $($Record.pid). Completed case files remain resumable."
