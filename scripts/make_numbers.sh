#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

uv run --locked python -m pacman.paper_numbers \
    --results-dir outputs \
    --output-dir outputs
