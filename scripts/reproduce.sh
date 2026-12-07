#!/usr/bin/env bash
set -euo pipefail

python -m pytest
python -m aiops.eval.reports --output-dir results --epochs 6 --subsample-blocks 300 --max-lines 4000
echo "All tables regenerated under results/benchmark_report.md"
