from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .. import style  # noqa: E402
from ..data import TASKS  # noqa: E402
from ..method import PROPOSAL_COUNT  # noqa: E402
from ._common import METRICS, save  # noqa: E402


REQUIRED_COLUMNS = {
    "method",
    "task",
    "proposal_count",
    "prefilter_count",
    "seed",
    "parent_source",
    "sampling",
    "prefilter",
    "ranker",
    "fitness",
    "diversity",
    "novelty",
}
FIXED_COLUMNS = (
    "method",
    "prefilter_count",
    "seed",
    "parent_source",
    "sampling",
    "prefilter",
    "ranker",
)
def load_metrics(input_dir: Path) -> pd.DataFrame:
    paths = sorted(input_dir.rglob("metrics.csv"))
    if not paths:
        raise ValueError(f"no metrics.csv files found under {input_dir}")
    table = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    missing = REQUIRED_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(f"metrics are missing columns: {', '.join(sorted(missing))}")
    if table.duplicated(["task", "proposal_count"]).any():
        raise ValueError("duplicate task and proposal_count cells")
    if set(table["task"]) != set(TASKS):
        raise ValueError(f"expected tasks: {', '.join(TASKS)}")

    expected = set(
        table.loc[table["task"] == TASKS[0], "proposal_count"]
    )
    for task in TASKS[1:]:
        observed = set(
            table.loc[table["task"] == task, "proposal_count"]
        )
        if observed != expected:
            raise ValueError(
                f"{task} does not have the complete proposal-count grid"
            )
    for column in FIXED_COLUMNS:
        if table[column].nunique(dropna=False) != 1:
            raise ValueError(f"{column} must be fixed in a proposal-count ablation")
    return table


def plot_ablation(table: pd.DataFrame, output: Path) -> None:
    style.apply()
    plt.rcParams.update(style.for_width(10.0))
    figure, axes = plt.subplots(3, 2, figsize=(10.0, 8.5), sharex=True)
    marker = {"medium": "o", "hard": "^"}
    counts = sorted(table["proposal_count"].unique())

    for row, (metric, label) in enumerate(METRICS):
        axes[row, 0].set_ylabel(label)
        for column, protein in enumerate(("GFP", "AAV")):
            axis = axes[row, column]
            for level in ("medium", "hard"):
                task = f"{protein.lower()}_{level}"
                rows = table[table["task"] == task].sort_values("proposal_count")
                x = rows["proposal_count"].to_numpy()
                y = rows[metric].to_numpy()
                colour = style.LEVEL_COLOUR[level]
                axis.plot(
                    x,
                    y,
                    color=colour,
                    marker=marker[level],
                    label=level,
                )
            axis.axvline(
                PROPOSAL_COUNT,
                color="0.25",
                linestyle="-.",
                linewidth=1.0,
            )
            axis.set_xscale("log", base=2)
            axis.grid(alpha=0.25, linewidth=0.5)
            axis.set_axisbelow(True)
    axes[0, 0].set_title("GFP")
    axes[0, 1].set_title("AAV")
    tick_labels = [
        rf"$2^{{{int(count).bit_length() - 1}}}$" for count in counts
    ]
    for axis in axes[-1]:
        axis.set_xticks(counts, tick_labels)
        axis.set_xlabel("Sampled proposals")
    handles, _ = axes[0, 0].get_legend_handles_labels()
    handles.append(
        Line2D(
            [],
            [],
            color="0.25",
            linestyle="-.",
            label=r"PACMAN: $2^{15}$ proposals",
        )
    )
    figure.legend(
        handles,
        [
            "Medium starting pool",
            "Hard starting pool",
            r"PACMAN: $2^{15}$ proposals",
        ],
        loc="upper center",
        ncol=3,
    )
    save(figure, output, rect=(0, 0, 1, 0.96))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the PACMAN proposal-count ablation.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    plot_ablation(load_metrics(arguments.input_dir), arguments.output)


if __name__ == "__main__":
    main()
