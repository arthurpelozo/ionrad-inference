param(
    [int]$Workers = 6
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
Set-Location -LiteralPath $ProjectRoot

& $Python -u src\selection_forward_v39.py prepare
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python -u src\systematic_recovery_v39.py run --workers $Workers
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python -u src\systematic_recovery_v39.py summarize
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python -u src\selection_forward_v39.py run --workers $Workers
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python -u src\selection_forward_v39.py summarize
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python -u src\prebatch_gate_v39.py
exit $LASTEXITCODE
