#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

for task in gfp_medium gfp_hard aav_medium aav_hard
do
    uv run --locked python -m pacman.ggs.make_pools --task "$task"
done
