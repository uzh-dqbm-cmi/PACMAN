#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/make_pools.sh
bash scripts/run_experiments.sh
bash scripts/run_landscapes.sh
bash scripts/run_benchmarks.sh
bash scripts/make_numbers.sh
bash scripts/make_figures.sh
bash scripts/make_tables.sh
