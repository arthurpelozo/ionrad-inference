param(
    [string]$Config = "config/sampler_benchmark_v404.yaml"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$runRoot = Join-Path $projectRoot "runs\ionrad_v3_20260910\gate_f\sampler_benchmark_v404"
$logRoot = Join-Path $runRoot "logs"
$manifestPath = Join-Path $runRoot "phase0_processes.json"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found: $python"
}
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot $Config))) {
    throw "Benchmark configuration not found: $Config"
}

$alreadyRunning = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match "benchmark_samplers_v404\.py" -and
    $_.CommandLine -notmatch "Get-CimInstance"
}
if ($alreadyRunning) {
    $ids = ($alreadyRunning.ProcessId -join ", ")
    throw "A sampler benchmark is already running (PID(s): $ids)."
}

New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

$jobs = @()
foreach ($method in @("nautilus", "dynesty")) {
    foreach ($order in @(72, 92)) {
        $stem = "phase0_${method}_order_$('{0:D3}' -f $order)"
        $stdout = Join-Path $logRoot "${stem}.out.log"
        $stderr = Join-Path $logRoot "${stem}.err.log"
        $arguments = @(
            "-u",
            "src\benchmark_samplers_v404.py",
            "--config", $Config,
            "--method", $method,
            "--analysis-order", "$order",
            "--repetition", "0"
        )
        $process = Start-Process -FilePath $python `
            -ArgumentList $arguments `
            -WorkingDirectory $projectRoot `
            -RedirectStandardOutput $stdout `
            -RedirectStandardError $stderr `
            -WindowStyle Hidden `
            -PassThru
        $jobs += [ordered]@{
            method = $method
            analysis_order = $order
            repetition = 0
            pid = $process.Id
            stdout = $stdout
            stderr = $stderr
            result = Join-Path $runRoot "cases\${method}_order_$('{0:D3}' -f $order)_rep_00.json"
        }
    }
}

$manifest = [ordered]@{
    schema_version = 1
    phase = "phase0"
    started_local = (Get-Date).ToString("o")
    config = (Join-Path $projectRoot $Config)
    jobs = $jobs
}
$manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $manifestPath -Encoding utf8

Write-Host "Started $($jobs.Count) phase-0 jobs."
Write-Host "Process manifest: $manifestPath"
Write-Host "Monitor with: powershell -ExecutionPolicy Bypass -File scripts\status_sampler_benchmark_phase0_v404.ps1"

# Keep this supervisor alive. In managed terminals, detached child processes can
# be terminated when their parent shell exits even when Start-Process succeeds.
while ($true) {
    $active = @(
        $jobs | Where-Object {
            Get-Process -Id $_.pid -ErrorAction SilentlyContinue
        }
    )
    if ($active.Count -eq 0) {
        break
    }
    Start-Sleep -Seconds 5
}

$completed = @($jobs | Where-Object { Test-Path -LiteralPath $_.result }).Count
Write-Host "Phase-0 supervisor finished: $completed / $($jobs.Count) result files created."
if ($completed -ne $jobs.Count) {
    exit 1
}
