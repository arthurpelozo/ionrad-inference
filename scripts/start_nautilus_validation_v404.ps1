param(
    [string]$Config = "config/nautilus_validation_v404.yaml"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$runRoot = Join-Path $projectRoot "runs\ionrad_v3_20260910\gate_f\sampler_benchmark_v404\selected_validation"
$logRoot = Join-Path $runRoot "logs"
$manifestPath = Join-Path $runRoot "validation_processes.json"
$maximumParallel = 4

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found: $python"
}
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot $Config))) {
    throw "Validation configuration not found: $Config"
}

$alreadyRunning = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match "benchmark_samplers_v404\.py" -and
    $_.CommandLine -match "selected_validation" -and
    $_.CommandLine -notmatch "Get-CimInstance"
}
if ($alreadyRunning) {
    $ids = ($alreadyRunning.ProcessId -join ", ")
    throw "A selected-method validation is already running (PID(s): $ids)."
}

New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

$jobs = @()
foreach ($repetition in @(0, 1)) {
    foreach ($order in @(1, 12, 72, 92)) {
        $stem = "nautilus_order_$('{0:D3}' -f $order)_rep_$('{0:D2}' -f $repetition)"
        $result = Join-Path $runRoot "cases\${stem}.json"
        $initialState = if (Test-Path -LiteralPath $result) { "complete" } else { "queued" }
        $jobs += [pscustomobject][ordered]@{
            method = "nautilus"
            analysis_order = $order
            repetition = $repetition
            pid = $null
            state = $initialState
            stdout = Join-Path $logRoot "${stem}.out.log"
            stderr = Join-Path $logRoot "${stem}.err.log"
            result = $result
        }
    }
}

$manifest = [ordered]@{
    schema_version = 1
    phase = "selected_validation"
    started_local = (Get-Date).ToString("o")
    completed_local = $null
    config = (Join-Path $projectRoot $Config)
    maximum_parallel_jobs = $maximumParallel
    jobs = $jobs
}

function Save-Manifest {
    $temporary = "${manifestPath}.tmp"
    $manifest | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $temporary -Encoding utf8
    Move-Item -LiteralPath $temporary -Destination $manifestPath -Force
}

Save-Manifest
Write-Host "Prepared $($jobs.Count) selected-validation jobs; maximum parallelism $maximumParallel."
Write-Host "Monitor with: powershell -ExecutionPolicy Bypass -File scripts\status_nautilus_validation_v404.ps1"

while ($true) {
    $changed = $false
    foreach ($job in @($jobs | Where-Object state -eq "running")) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($job.pid)" -ErrorAction SilentlyContinue
        if (-not $process) {
            $job.state = if (Test-Path -LiteralPath $job.result) { "complete" } else { "failed" }
            $changed = $true
        }
    }

    $running = @($jobs | Where-Object state -eq "running").Count
    while ($running -lt $maximumParallel) {
        $job = $jobs | Where-Object state -eq "queued" | Select-Object -First 1
        if (-not $job) {
            break
        }
        $arguments = @(
            "-u",
            "src\benchmark_samplers_v404.py",
            "--config", $Config,
            "--method", "nautilus",
            "--analysis-order", "$($job.analysis_order)",
            "--repetition", "$($job.repetition)",
            "--profile", "selected_validation"
        )
        $process = Start-Process -FilePath $python `
            -ArgumentList $arguments `
            -WorkingDirectory $projectRoot `
            -RedirectStandardOutput $job.stdout `
            -RedirectStandardError $job.stderr `
            -WindowStyle Hidden `
            -PassThru
        $job.pid = $process.Id
        $job.state = "running"
        $running += 1
        $changed = $true
    }

    if ($changed) {
        Save-Manifest
    }
    if (@($jobs | Where-Object { $_.state -in @("queued", "running") }).Count -eq 0) {
        break
    }
    Start-Sleep -Seconds 5
}

$manifest.completed_local = (Get-Date).ToString("o")
Save-Manifest
$completed = @($jobs | Where-Object state -eq "complete").Count
Write-Host "Selected validation supervisor finished: $completed / $($jobs.Count) result files created."
if ($completed -ne $jobs.Count) {
    exit 1
}
