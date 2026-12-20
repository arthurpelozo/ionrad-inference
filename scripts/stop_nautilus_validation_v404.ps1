$ErrorActionPreference = "Stop"
$matches = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match "benchmark_samplers_v404\.py" -and
    $_.CommandLine -match "selected_validation" -and
    $_.CommandLine -notmatch "Get-CimInstance"
}
$stopped = @()
foreach ($process in $matches | Sort-Object ParentProcessId -Descending) {
    Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
    $stopped += $process.ProcessId
}
Write-Host "Stopped selected-validation PID(s): $($stopped -join ', ')"
