$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$manifestPath = Join-Path $projectRoot "runs\ionrad_v3_20260910\gate_f\sampler_benchmark_v404\phase0_processes.json"

if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw "No phase-0 process manifest exists: $manifestPath"
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$stopped = @()
foreach ($job in $manifest.jobs) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($job.pid)" -ErrorAction SilentlyContinue
    if ($process -and $process.CommandLine -match "benchmark_samplers_v404\.py") {
        Stop-Process -Id $job.pid -Force
        $stopped += $job.pid
    }
}
Write-Host "Stopped benchmark PID(s): $($stopped -join ', ')"
