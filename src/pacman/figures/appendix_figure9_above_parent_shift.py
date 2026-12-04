from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .. import style
from ..data import PARENTS
from ._common import figure_parser, grid, load_landscape, save


OUTPUT_NAME = "appendix_figure9_above_parent_shift.pdf"


def build(landscapes: dict[str, pd.DataFrame], output: Path) -> Path:
    plt.rcParams.update(style.for_width(6.5))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1))
    for axis, letter, protein in zip(axes, "AB", ("GFP", "AAV"), strict=True):
        table = landscapes[protein]
        measured = table["measured_fitness"].to_numpy(dtype=np.float64)
        oracle = table["oracle_fitness"].to_numpy(dtype=np.float64)
        is_parent = table["sequence"].to_numpy() == PARENTS[protein]
        if is_parent.sum() != 1:
            raise ValueError(f"{protein} landscape must contain its parent exactly once")
        parent_measured = float(measured[is_parent][0])
        parent_oracle = float(oracle[is_parent][0])
        better = (measured > parent_measured) & ~is_parent
        groups = [measured[better], oracle[better]]
        parents = [parent_measured, parent_oracle]
        colours = [style.LANDSCAPE, style.HIGHLIGHT]

        boxes = axis.boxplot(
            groups,
            positions=[1, 2],
            widths=0.52,
            showfliers=False,
            whis=(5, 95),
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 1.2},
        )
        for patch, colour in zip(boxes["boxes"], colours, strict=True):
            patch.set(facecolor=colour, alpha=0.35, linewidth=0.6, edgecolor="0.3")
        for part in ("whiskers", "caps"):
            for line in boxes[part]:
                line.set(color="0.4", linewidth=0.8)
        for position, parent in zip((1, 2), parents, strict=True):
            axis.plot(
                [position - 0.42, position + 0.42],
                [parent, parent],
                linestyle="--",
                color="0.25",
                linewidth=1.2,
                zorder=4,
            )
            axis.annotate(
                f"{parent:.3f}",
                (position + 0.42, parent),
                xytext=(2, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=7.5,
                color="0.25",
            )
        axis.set_xticks([1, 2], ["Measured", "Oracle"])
        axis.set_xlim(0.4, 2.9)
        axis.set_title(
            f"{letter}   {protein} · {int(better.sum()):,} measured improvements",
            loc="left",
            fontsize=9,
        )
        grid(axis)
    axes[0].set_ylabel("Normalized score", fontsize=8.5)
    return save(fig, output)


def main() -> None:
    arguments = figure_parser("Render the above-parent oracle shift.", OUTPUT_NAME).parse_args()
    landscapes = {
        protein: load_landscape(arguments.results_dir, protein)
        for protein in ("GFP", "AAV")
    }
    build(landscapes, arguments.output)


if __name__ == "__main__":
    main()
