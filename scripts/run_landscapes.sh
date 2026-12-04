#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

for protein in GFP AAV; do
    uv run --locked python -m pacman.run landscape \
        --protein "$protein" \
        --output "outputs/landscapes/$protein.csv"
done
