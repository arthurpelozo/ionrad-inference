$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'
Push-Location $RepoRoot
try {
    & $Python 'src\expanded_recovery_v406.py' status
    $PidFile = 'runs\ionrad_v3_20260910\observation_model_v406\expanded_recovery\runner_process_v406.json'
    if (Test-Path -LiteralPath $PidFile) {
        $Record = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
        $Alive = [bool](Get-Process -Id $Record.pid -ErrorAction SilentlyContinue)
        Write-Output "runner_pid=$($Record.pid) alive=$Alive"
    }
} finally {
    Pop-Location
}

