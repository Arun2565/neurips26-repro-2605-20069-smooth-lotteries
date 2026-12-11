#!/usr/bin/env bash
set -euo pipefail

if [ "${DRY_RUN:-}" = "1" ]; then
  DRY_RUN=1 python3 run_repro.py
  exit 0
fi

python3 run_repro.py "$@"
python3 src/build_summary.py
python3 src/make_plots.py
