param(
    [int]$Workers = 6,
    [int]$MaxCases = 0
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$OutputRoot = Join-Path $RepoRoot 'runs\ionrad_v3_20260910\observation_model_v406\expanded_recovery'
$LogRoot = Join-Path $RepoRoot 'runs\ionrad_v3_20260910\logs'
$PidFile = Join-Path $OutputRoot 'runner_process_v406.json'
$Stdout = Join-Path $LogRoot 'expanded_recovery_v406.out.log'
$Stderr = Join-Path $LogRoot 'expanded_recovery_v406.err.log'

New-Item -ItemType Directory -Force -Path $OutputRoot, $LogRoot | Out-Null

if (Test-Path -LiteralPath $PidFile) {
    $Previous = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
    if (Get-Process -Id $Previous.pid -ErrorAction SilentlyContinue) {
        throw "Expanded recovery is already running with PID $($Previous.pid)."
    }
}

& $Python 'src\expanded_recovery_v406.py' preflight
if ($LASTEXITCODE -ne 0) {
    throw 'Expanded-recovery preflight failed.'
}

$Arguments = @('src\expanded_recovery_v406.py', 'run', '--workers', "$Workers")
if ($MaxCases -gt 0) {
    $Arguments += @('--max-cases', "$MaxCases")
}
$Process = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $RepoRoot -WindowStyle Hidden -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -PassThru
@{
    pid = $Process.Id
    workers = $Workers
    max_cases = $MaxCases
    started_local = (Get-Date).ToString('o')
    stdout = $Stdout
    stderr = $Stderr
} | ConvertTo-Json | Set-Content -LiteralPath $PidFile -Encoding UTF8

Write-Output "Started v4.0.6 expanded recovery with PID $($Process.Id)."
Write-Output "Monitor: .\.venv\Scripts\python.exe src\expanded_recovery_v406.py status --watch"
Write-Output "Log: Get-Content '$Stdout' -Wait"

