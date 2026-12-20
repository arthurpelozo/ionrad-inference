param(
    [string]$ConfirmFullRun = ''
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$ConfigPath = Join-Path $ProjectRoot 'config\galaxy_v3.yaml'
$RunRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910'
$GridRoot = Join-Path $RunRoot 'gate_b\production_grid'
$PidPath = Join-Path $GridRoot 'grid_process.json'

if ($ConfirmFullRun -ne 'USER_INITIATED_FULL_RUN_V31') {
    throw 'Use -ConfirmFullRun USER_INITIATED_FULL_RUN_V31 to start or resume the production grid.'
}
if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw 'The project Python environment is missing.'
}
& $PythonExe 'src/preflight_v3.py' '--config' 'config/galaxy_v3.yaml'
if ($LASTEXITCODE -ne 0) { throw 'Scientific preflight failed.' }
& $PythonExe 'src/production_grid_v3.py' 'prepare' '--config' 'config/galaxy_v3.yaml'
if ($LASTEXITCODE -ne 0) { throw 'Production-grid preparation failed.' }
if (Test-Path -LiteralPath $PidPath) {
    $Old = Get-Content -Raw -LiteralPath $PidPath | ConvertFrom-Json
    if (Get-Process -Id $Old.pid -ErrorAction SilentlyContinue) {
        throw 'The production grid already has an active process.'
    }
}
$LogRoot = Join-Path $GridRoot 'logs'
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$Stdout = Join-Path $LogRoot 'grid.out.log'
$Stderr = Join-Path $LogRoot 'grid.err.log'
$Arguments = @('-u', 'src/production_grid_v3.py', 'run', '--config', 'config/galaxy_v3.yaml', '--confirm-full-run', $ConfirmFullRun)
$Process = Start-Process -FilePath $PythonExe -ArgumentList $Arguments -WorkingDirectory $ProjectRoot `
    -WindowStyle Hidden -PassThru -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
[pscustomobject]@{pid=$Process.Id; stdout=$Stdout; stderr=$Stderr} | ConvertTo-Json | Set-Content -LiteralPath $PidPath -Encoding UTF8
Write-Host "IonRad v3.1 production grid started with PID $($Process.Id)."
Write-Host 'Monitor: .\.venv\Scripts\python.exe src\production_grid_v3.py status --config config\galaxy_v3.yaml'
Write-Host 'Live log: Get-Content runs\ionrad_v3_20260910\gate_b\production_grid\logs\grid.out.log -Wait'
