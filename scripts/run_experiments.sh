#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

tasks=(gfp_medium gfp_hard aav_medium aav_hard)

for task in "${tasks[@]}"; do
    uv run --locked python -m pacman.run pacman \
        --task "$task" \
        --seed 0 \
        --output-dir "outputs/main/$task"

    uv run --locked python -m pacman.run pacman \
        --task "$task" \
        --parent-source best \
        --seed 0 \
        --output-dir "outputs/controls/$task/different_parent"

    uv run --locked python -m pacman.run pacman \
        --task "$task" \
        --sampling independent \
        --seed 0 \
        --output-dir "outputs/controls/$task/independent_sampling"

    uv run --locked python -m pacman.run pacman \
        --task "$task" \
        --prefilter none \
        --seed 0 \
        --output-dir "outputs/controls/$task/no_marginal_prefilter"

    uv run --locked python -m pacman.run pacman \
        --task "$task" \
        --ranker random \
        --seed 0 \
        --output-dir "outputs/controls/$task/random_ranker"
done
