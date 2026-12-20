$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$manifestPath = Join-Path $projectRoot "runs\ionrad_v3_20260910\gate_f\sampler_benchmark_v404\selected_validation\validation_processes.json"

if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw "No selected-validation process manifest exists: $manifestPath"
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$rows = foreach ($job in $manifest.jobs) {
    $state = $job.state
    if (Test-Path -LiteralPath $job.result) {
        $state = "complete"
    } elseif ($job.pid) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($job.pid)" -ErrorAction SilentlyContinue
        if ($process -and $process.CommandLine -match "benchmark_samplers_v404\.py") {
            $state = "running"
        } elseif ($state -eq "running") {
            $state = "stopped/no result"
        }
    }
    $evaluations = $null
    $ess = $null
    $minutes = $null
    $stoppingRule = $null
    if ($state -eq "complete") {
        $result = Get-Content -LiteralPath $job.result -Raw | ConvertFrom-Json
        $evaluations = $result.diagnostics.likelihood_evaluations
        $ess = [math]::Round($result.posterior.weighted_effective_sample_size, 1)
        $minutes = [math]::Round($result.elapsed_seconds / 60.0, 1)
        $stoppingRule = $result.diagnostics.completed_declared_stopping_rule
    }
    [pscustomobject]@{
        Order = $job.analysis_order
        Repetition = $job.repetition
        PID = $job.pid
        State = $state
        Evaluations = $evaluations
        ESS = $ess
        Minutes = $minutes
        StoppingRule = $stoppingRule
    }
}

$rows | Sort-Object Repetition,Order | Format-Table -AutoSize
$complete = @($rows | Where-Object State -eq "complete").Count
$running = @($rows | Where-Object State -eq "running").Count
$queued = @($rows | Where-Object State -eq "queued").Count
Write-Host "Complete: $complete / $($rows.Count); running: $running; queued: $queued"

foreach ($job in $manifest.jobs) {
    if ((Test-Path -LiteralPath $job.stderr) -and
        (Get-Item -LiteralPath $job.stderr).Length -gt 0) {
        Write-Host "`nLast stderr lines for order $($job.analysis_order), repetition $($job.repetition):"
        Get-Content -LiteralPath $job.stderr -Tail 5
    }
}
