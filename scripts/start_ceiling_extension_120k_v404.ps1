param(
    [ValidateRange(1, 8)]
    [int]$Shards = 6
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$ConfigPath = 'config\ceiling_extension_120k_v404.yaml'
$RunRoot = Join-Path $ProjectRoot 'runs\ionrad_v3_20260910\gate_f\ceiling_extension_120k_v404'
$LogRoot = Join-Path $RunRoot 'logs'
$ProcessFile = Join-Path $RunRoot 'worker_processes.json'

& $PythonExe 'src\run_exact_stage100_v403.py' prepare --config $ConfigPath | Out-Null
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
if (Test-Path -LiteralPath $ProcessFile) {
    $Previous = Get-Content -LiteralPath $ProcessFile -Raw | ConvertFrom-Json
    foreach ($Item in @($Previous)) {
        $Existing = Get-CimInstance Win32_Process -Filter "ProcessId=$($Item.pid)" -ErrorAction SilentlyContinue
        if ($null -ne $Existing -and $Existing.CommandLine -like '*ceiling_extension_120k_v404.yaml*') {
            throw "A ceiling-extension worker is already active (PID $($Item.pid))."
        }
    }
}
$StopPath = Join-Path $RunRoot 'STOP_REQUESTED'
if (Test-Path -LiteralPath $StopPath) { Remove-Item -LiteralPath $StopPath }
$Processes = @()
for ($Shard = 0; $Shard -lt $Shards; $Shard++) {
    $Arguments = @(
        '-u', 'src\run_exact_stage100_v403.py', 'run-shard', '--config',
        $ConfigPath, '--shard', $Shard, '--shards', $Shards
    )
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
Write-Output "Started $Shards diagnostic-only 120k ceiling-extension workers."
Write-Output ".\.venv\Scripts\python.exe src\run_exact_stage100_v403.py status --config config\ceiling_extension_120k_v404.yaml --watch --interval 30"

