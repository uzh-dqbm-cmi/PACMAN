#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

output_root=outputs/proposal_count
tasks=(gfp_medium gfp_hard aav_medium aav_hard)

for task in "${tasks[@]}"; do
    for exponent in {9..20}; do
        proposal_count=$((2 ** exponent))
        uv run --locked python -m pacman.run pacman \
            --task "$task" \
            --proposal-count "$proposal_count" \
            --prefilter-count 256 \
            --seed 0 \
            --output-dir "$output_root/$task/$proposal_count"
    done
done

uv run --locked python -m pacman.figures.appendix_figure5_proposal_count_ablation \
    --input-dir "$output_root" \
    --output outputs/figures/appendix_figure5_proposal_count_ablation.pdf
