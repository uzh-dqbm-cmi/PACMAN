from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .. import style
from ..analysis import TOP_FITNESS_QUANTILE, calibration
from ..data import hamming_to_parent
from ._common import figure_parser, grid, load_landscape, save


OUTPUT_NAME = "appendix_figure8_calibration_curve.pdf"
CALIBRATION_BINS = 10


def build(landscapes: dict[str, pd.DataFrame], output: Path) -> Path:
    plt.rcParams.update(style.for_width(7.0))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2))
    panel_labels = iter("ABCD")
    distance_threshold = 3
    top_fitness_percent = round((1 - TOP_FITNESS_QUANTILE) * 100)
    for row in range(2):
        for column, protein in enumerate(("GFP", "AAV")):
            landscape_table = landscapes[protein]
            measured_fitness = landscape_table["measured_fitness"].to_numpy(
                dtype=np.float64
            )
            oracle_score = landscape_table["oracle_fitness"].to_numpy(
                dtype=np.float64
            )
            hamming_distance_to_parent = hamming_to_parent(
                tuple(landscape_table["sequence"]), protein
            )
            top_fitness_mask = measured_fitness >= np.quantile(
                measured_fitness, TOP_FITNESS_QUANTILE
            )
            far_distance_label = (
                f"Hamming distance\n$>$ {distance_threshold}"
                if protein == "GFP"
                else f"Hamming distance $>$ {distance_threshold}"
            )
            panels = [
                (
                    f"top {top_fitness_percent}% by measured fitness",
                    [(top_fitness_mask, style.HIGHLIGHT, "--s", None)],
                ),
                (
                    f"top {top_fitness_percent}% by measured fitness, by distance",
                    [
                        (
                            top_fitness_mask
                            & (hamming_distance_to_parent <= distance_threshold),
                            style.MEDIUM,
                            "--^",
                            f"Hamming distance $\\leq$ {distance_threshold}",
                        ),
                        (
                            top_fitness_mask
                            & (hamming_distance_to_parent > distance_threshold),
                            style.HARD,
                            "--D",
                            far_distance_label,
                        ),
                    ],
                ),
            ]
            title, series = panels[row]
            axis = axes[row, column]
            plotted_scores = []
            for selection, colour, marker_style, label in series:
                calibration_curve = calibration(
                    measured_fitness[selection],
                    oracle_score[selection],
                    bins=CALIBRATION_BINS,
                )
                plotted_scores += [
                    calibration_curve.oracle_mean,
                    calibration_curve.measured_mean,
                ]
                axis.errorbar(
                    calibration_curve.measured_mean,
                    calibration_curve.oracle_mean,
                    xerr=calibration_curve.measured_sd,
                    yerr=calibration_curve.oracle_sd,
                    fmt=marker_style,
                    markersize=3.5,
                    color=colour,
                    ecolor=colour,
                    capsize=1.5,
                    elinewidth=0.6,
                    linewidth=1.1,
                    label=label,
                )
            score_limits = (
                float(min(values.min() for values in plotted_scores)),
                float(max(values.max() for values in plotted_scores)),
            )
            axis.plot(
                score_limits,
                score_limits,
                linestyle=":",
                color="black",
                linewidth=1.0,
                zorder=0,
            )
            axis.set_title(
                f"{next(panel_labels)}   {protein} · {title}",
                loc="left",
                fontsize=9,
            )
            if len(series) > 1:
                axis.legend(fontsize=7.5, loc="upper left")
            grid(axis)
        axes[row, 0].set_ylabel("Mean oracle score", fontsize=9.5)
    for axis in axes[1]:
        axis.set_xlabel("Mean measured fitness", fontsize=9.5)
    return save(fig, output)


def main() -> None:
    arguments = figure_parser("Render measured-oracle calibration.", OUTPUT_NAME).parse_args()
    landscapes = {
        protein: load_landscape(arguments.results_dir, protein)
        for protein in ("GFP", "AAV")
    }
    build(landscapes, arguments.output)


if __name__ == "__main__":
    main()
