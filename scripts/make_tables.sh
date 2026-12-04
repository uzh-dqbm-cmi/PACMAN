#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

for table in \
    table1_results \
    table2_task_composition \
    table3_calibration_baselines \
    table4_measured_candidates
do
    uv run --locked python -m "pacman.tables.$table"
done
