param(
    [ValidateRange(1, 8)]
    [int]$Shards = 6,
    [switch]$RetryFailed,
    [switch]$RetryInvalid
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$RunRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\gate_f\exact_stage100_v403'
$LogRoot = Join-Path $RunRoot 'logs'
$ProcessFile = Join-Path $RunRoot 'worker_processes.json'

& $PythonExe 'src\run_exact_stage100_v403.py' prepare --config 'config\exact_stage100_v403.yaml' | Out-Null
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
if (Test-Path -LiteralPath $ProcessFile) {
    $Previous = Get-Content -LiteralPath $ProcessFile -Raw | ConvertFrom-Json
    foreach ($Item in @($Previous)) {
        $Existing = Get-CimInstance Win32_Process -Filter "ProcessId=$($Item.pid)" -ErrorAction SilentlyContinue
        if ($null -ne $Existing -and $Existing.CommandLine -like '*run_exact_stage100_v403.py*') {
            throw "An exact-stage worker is already active (PID $($Item.pid))."
        }
    }
}
$StopPath = Join-Path $RunRoot 'STOP_REQUESTED'
if (Test-Path -LiteralPath $StopPath) { Remove-Item -LiteralPath $StopPath }
$Processes = @()
for ($Shard = 0; $Shard -lt $Shards; $Shard++) {
    $Arguments = @(
        '-u', 'src\run_exact_stage100_v403.py', 'run-shard', '--config',
        'config\exact_stage100_v403.yaml', '--shard', $Shard, '--shards', $Shards
    )
    if ($RetryFailed) { $Arguments += '--retry-failed' }
    if ($RetryInvalid) { $Arguments += '--retry-invalid' }
    $Stdout = Join-Path $LogRoot ("shard_{0:D3}.out.log" -f $Shard)
    $Stderr = Join-Path $LogRoot ("shard_{0:D3}.err.log" -f $Shard)
    $Process = Start-Process -FilePath $PythonExe -ArgumentList $Arguments `
        -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
    $Processes += [pscustomobject]@{
        shard=$Shard; pid=$Process.Id; stdout=$Stdout; stderr=$Stderr
    }
}
$Processes | ConvertTo-Json | Set-Content -LiteralPath $ProcessFile -Encoding UTF8
Write-Output "Started $Shards exact v4.0.3 stage-100 workers."
Write-Output ".\.venv\Scripts\python.exe src\run_exact_stage100_v403.py status --watch --interval 30"
