#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

output_root=outputs/substitutions
tasks=(gfp_medium gfp_hard aav_medium aav_hard)

for task in "${tasks[@]}"; do
    for count in {1..6}; do
        uv run --locked python -m pacman.run pacman \
            --task "$task" \
            --proposal-count 32768 \
            --prefilter-count 256 \
            --substitutions "$count" \
            --seed 0 \
            --output-dir "$output_root/$task/exact/$count"
    done

    for maximum in {2..6}; do
        substitutions=()
        for ((count = 1; count <= maximum; count++)); do
            substitutions+=("$count")
        done
        for weights in geometric uniform; do
            uv run --locked python -m pacman.run pacman \
                --task "$task" \
                --proposal-count 32768 \
                --prefilter-count 256 \
                --substitutions "${substitutions[@]}" \
                --substitution-weights "$weights" \
                --seed 0 \
                --output-dir "$output_root/$task/$weights/$maximum"
        done
    done
done

uv run --locked python -m pacman.figures.appendix_figure6_substitution_count_ablation \
    --input-dir "$output_root" \
    --output outputs/figures/appendix_figure6_substitution_count_ablation.pdf
