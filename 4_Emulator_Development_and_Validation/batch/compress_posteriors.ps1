param(
    [string]$Root = "models/emulator_extended",
    [int]$OlderThanMinutes = 10,
    [int]$MaxFiles = 500,
    [switch]$WhatIf
)

# Compress per-galaxy CSVs to .gz to save disk. Skips files younger than OlderThanMinutes.
# Processes up to MaxFiles per run to avoid long locks. Safe to rerun; existing .gz are skipped.

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$cutoff = (Get-Date).AddMinutes(-1 * $OlderThanMinutes)
$rootPath = Resolve-Path $Root

Write-Host "Compressing posterior CSVs under $rootPath" -ForegroundColor Cyan
Write-Host "Cutoff (older than): $cutoff" -ForegroundColor Cyan
Write-Host "Max files this run: $MaxFiles" -ForegroundColor Cyan

Add-Type -AssemblyName System.IO.Compression.FileSystem

$files = Get-ChildItem -Path $rootPath -Filter "posterior_emulator_samples_row*.csv" -File |
    Where-Object { $_.LastWriteTime -lt $cutoff } |
    Sort-Object LastWriteTime |
    Select-Object -First $MaxFiles

if (-not $files) {
    Write-Host "No eligible files to compress." -ForegroundColor Yellow
    return
}

foreach ($file in $files) {
    $gzPath = "$($file.FullName).gz"
    if (Test-Path $gzPath) {
        continue
    }

    Write-Host "Compressing $($file.Name)" -ForegroundColor Green
    if (-not $WhatIf) {
        $input = [IO.File]::OpenRead($file.FullName)
        try {
            $output = [IO.File]::Create($gzPath)
            try {
                $gzip = New-Object IO.Compression.GzipStream($output, [IO.Compression.CompressionMode]::Compress)
                try {
                    $input.CopyTo($gzip)
                }
                finally {
                    $gzip.Dispose()
                }
            }
            finally {
                $output.Dispose()
            }
        }
        finally {
            $input.Dispose()
        }
        Remove-Item $file.FullName
    }
}

Write-Host "Done. Compressed $($files.Count) files." -ForegroundColor Cyan
