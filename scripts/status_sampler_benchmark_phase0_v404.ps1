$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$runRoot = Join-Path $projectRoot "runs\ionrad_v3_20260910\gate_f\sampler_benchmark_v404"
$manifestPath = Join-Path $runRoot "phase0_processes.json"

if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw "No phase-0 process manifest exists: $manifestPath"
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$rows = foreach ($job in $manifest.jobs) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($job.pid)" -ErrorAction SilentlyContinue
    $isBenchmark = $process -and $process.CommandLine -match "benchmark_samplers_v404\.py"
    $state = if (Test-Path -LiteralPath $job.result) {
        "complete"
    } elseif ($isBenchmark) {
        "running"
    } else {
        "stopped/no result"
    }
    $evaluations = $null
    $ess = $null
    $elapsedMinutes = $null
    $stoppingRule = $null
    if ($state -eq "complete") {
        $result = Get-Content -LiteralPath $job.result -Raw | ConvertFrom-Json
        $evaluations = $result.diagnostics.likelihood_evaluations
        $ess = [math]::Round($result.posterior.weighted_effective_sample_size, 1)
        $elapsedMinutes = [math]::Round($result.elapsed_seconds / 60.0, 1)
        $stoppingRule = $result.diagnostics.completed_declared_stopping_rule
    }
    [pscustomobject]@{
        Method = $job.method
        Order = $job.analysis_order
        PID = $job.pid
        State = $state
        Evaluations = $evaluations
        ESS = $ess
        Minutes = $elapsedMinutes
        StoppingRule = $stoppingRule
    }
}

$rows | Format-Table -AutoSize
$complete = @($rows | Where-Object State -eq "complete").Count
$running = @($rows | Where-Object State -eq "running").Count
Write-Host "Complete: $complete / $($rows.Count); running: $running"

foreach ($job in $manifest.jobs) {
    if ((Test-Path -LiteralPath $job.stderr) -and
        (Get-Item -LiteralPath $job.stderr).Length -gt 0) {
        Write-Host "`nLast stderr lines for $($job.method), order $($job.analysis_order):"
        Get-Content -LiteralPath $job.stderr -Tail 5
    }
}
