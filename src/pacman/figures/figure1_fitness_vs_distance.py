from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .. import style
from ..analysis import MIN_BIN
from ..data import Inputs, load_inputs
from ._common import ROOT, figure_parser, grid, save


OUTPUT_NAME = "figure1_fitness_vs_distance.pdf"


def build(inputs: Inputs, output: Path) -> Path:
    plt.rcParams.update(style.for_width(12.0))
    fig, axes = plt.subplots(
        2, 2, figsize=(12.0, 4.8), height_ratios=[3.0, 0.9], sharex="col"
    )
    for column, protein in enumerate(("GFP", "AAV")):
        landscape = inputs.landscapes[protein]
        axis, count_axis = axes[0, column], axes[1, column]
        distances = np.arange(int(landscape.hamming_to_parent.max()) + 1)
        sequence_count_by_distance = np.bincount(
            landscape.hamming_to_parent, minlength=len(distances)
        )
        supported_distances = np.array(
            [
                distance
                for distance in distances[1:]
                if sequence_count_by_distance[distance] >= MIN_BIN
            ]
        )
        fitness_by_distance = [
            landscape.fitness[landscape.hamming_to_parent == distance]
            for distance in supported_distances
        ]
        boxes = axis.boxplot(
            fitness_by_distance,
            positions=supported_distances,
            widths=0.62,
            showfliers=False,
            whis=(5, 95),
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 1.2},
        )
        for patch in boxes["boxes"]:
            patch.set(
                facecolor=style.LANDSCAPE, alpha=0.35, linewidth=0.6, edgecolor="0.3"
            )
        for part in ("whiskers", "caps"):
            for line in boxes[part]:
                line.set(color="0.4", linewidth=0.8)
        sparse_distances = distances[1:][
            (sequence_count_by_distance[1:] > 0)
            & (sequence_count_by_distance[1:] < MIN_BIN)
        ]
        for distance in sparse_distances:
            values = landscape.fitness[landscape.hamming_to_parent == distance]
            spread = (
                np.linspace(-0.18, 0.18, len(values))
                if len(values) > 1
                else np.zeros(1)
            )
            axis.plot(
                distance + spread,
                values,
                linestyle="",
                marker="o",
                markersize=2.6,
                color="0.15",
            )
        axis.plot(
            supported_distances,
            [np.median(fitness) for fitness in fitness_by_distance],
            color="black",
            linewidth=1.2,
            label="Entire measured landscape",
        )
        is_parent = landscape.hamming_to_parent == 0
        parent_fitness = float(np.median(landscape.fitness[is_parent]))
        axis.axhline(
            parent_fitness,
            color="0.25",
            linestyle="--",
            linewidth=0.9,
            zorder=1.5,
            label=f"Parent fitness ({parent_fitness:.3f}, median)",
        )
        axis.plot(
            [0],
            [parent_fitness],
            marker="*",
            markersize=13,
            color="black",
            linestyle="",
            label="Parent",
        )
        for task, training_set in inputs.training_sets.items():
            if training_set.protein != protein:
                continue
            level = task.split("_", 1)[1]
            training_distances = np.unique(training_set.hamming_to_parent)
            training_medians = np.array(
                [
                    np.median(
                        training_set.fitness[training_set.hamming_to_parent == distance]
                    )
                    for distance in training_distances
                ]
            )
            has_few_sequences = np.array(
                [
                    (training_set.hamming_to_parent == distance).sum() < MIN_BIN
                    for distance in training_distances
                ]
            )
            axis.plot(
                training_distances,
                training_medians,
                "--",
                linewidth=1.4,
                color=style.LEVEL_COLOUR[level],
                label=f"{level.title()} training set",
            )
            axis.plot(
                training_distances[~has_few_sequences],
                training_medians[~has_few_sequences],
                linestyle="",
                marker=style.LEVEL_MARKER[level],
                markersize=4.5,
                color=style.LEVEL_COLOUR[level],
            )
            axis.plot(
                training_distances[has_few_sequences],
                training_medians[has_few_sequences],
                linestyle="",
                marker=style.LEVEL_MARKER[level],
                markersize=4.5,
                markerfacecolor="white",
                markeredgecolor=style.LEVEL_COLOUR[level],
            )
        axis.set_ylabel("Fitness", fontsize=17.5)
        axis.set_title(f"{'AB'[column]}   {protein}", loc="left", fontsize=20.5)
        singles = Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            markersize=3,
            color="0.15",
            label=f"< {MIN_BIN} measurements",
        )
        handles, _ = axis.get_legend_handles_labels()
        axis.legend(
            handles=[handles[0], singles, *handles[1:]],
            loc="upper right",
            bbox_to_anchor=(1, 0.88 if protein == "GFP" else 1),
            fontsize=9.5,
        )
        grid(axis)
        count_axis.bar(
            distances,
            sequence_count_by_distance,
            width=0.62,
            color=style.COUNT_FILL,
            edgecolor=style.COUNT,
            linewidth=0.5,
        )
        count_axis.set_yscale("log")
        count_axis.set_ylabel("Count", color=style.COUNT, fontsize=17.5)
        count_axis.tick_params(axis="y", colors=style.COUNT)
        every = max(1, len(distances) // 12)
        count_axis.set_xticks(
            distances[::every], [str(value) for value in distances[::every]]
        )
        count_axis.set_xlim(-0.8, distances[-1] + 0.8)
        count_axis.set_xlabel("Hamming distance from parent", fontsize=17.5)
        grid(count_axis)
    return save(fig, output)


def main() -> None:
    parser = figure_parser("Render fitness by distance.", OUTPUT_NAME, results=False)
    arguments = parser.parse_args()
    build(load_inputs(ROOT, dedup=True), arguments.output)


if __name__ == "__main__":
    main()
