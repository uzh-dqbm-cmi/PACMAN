#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

for figure in \
    figure1_fitness_vs_distance \
    figure2_fitness_vs_position_aav \
    appendix_figure3_method \
    appendix_figure4_controls \
    appendix_figure7_fitness_vs_position_gfp \
    appendix_figure8_calibration_curve \
    appendix_figure9_above_parent_shift
do
    uv run --locked python -m "pacman.figures.$figure"
done
