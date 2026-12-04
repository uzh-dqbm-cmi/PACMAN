#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

tasks=(gfp_medium gfp_hard aav_medium aav_hard)
output_dir=outputs/benchmarks
cpu_model=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p')
mkdir -p "$output_dir"

for task in "${tasks[@]}"; do
    output="$output_dir/$task.txt"
    if [[ -e "$output" ]]; then
        echo "Warning: existing file will be overwritten: $output" >&2
    fi
    /usr/bin/time \
        -f "task=$task\ncpu_model=$cpu_model\nthreads=1\nelapsed_seconds=%e\nmax_rss_kib=%M" \
        -o "$output" \
        env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        uv run --locked python -m pacman.benchmark --task "$task"
done
