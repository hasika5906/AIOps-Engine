$ErrorActionPreference = "Stop"

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

& $py -m pytest
& $py -m aiops.eval.reports --output-dir results --epochs 6 --subsample-blocks 300 --max-lines 4000
Write-Host "All tables regenerated under results/benchmark_report.md"
