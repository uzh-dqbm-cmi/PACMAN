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
from ..method import SUBSTITUTIONS  # noqa: E402
from ._common import METRICS, save  # noqa: E402


REQUIRED_COLUMNS = {
    "method",
    "task",
    "proposal_count",
    "prefilter_count",
    "seed",
    "substitutions",
    "substitution_weights",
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
    "proposal_count",
    "prefilter_count",
    "seed",
    "parent_source",
    "sampling",
    "prefilter",
    "ranker",
)
EXPECTED_CELLS = {((count,), "geometric") for count in range(1, 7)} | {
    (tuple(range(1, maximum + 1)), weights)
    for maximum in range(2, 7)
    for weights in ("geometric", "uniform")
}


def load_metrics(input_dir: Path) -> pd.DataFrame:
    paths = sorted(input_dir.rglob("metrics.csv"))
    if not paths:
        raise ValueError(f"no metrics.csv files found under {input_dir}")
    table = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    missing = REQUIRED_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(f"metrics are missing columns: {', '.join(sorted(missing))}")

    substitution_counts = [
        tuple(int(count) for count in str(value).split(","))
        for value in table["substitutions"]
    ]
    table["substitution_counts"] = substitution_counts
    table["substitutions"] = [
        ",".join(map(str, counts)) for counts in substitution_counts
    ]
    if table.duplicated(
        ["task", "substitutions", "substitution_weights"]
    ).any():
        raise ValueError("duplicate task, substitutions, and weights cells")
    if set(table["task"]) != set(TASKS):
        raise ValueError(f"expected tasks: {', '.join(TASKS)}")
    for task in TASKS:
        rows = table[table["task"] == task]
        observed = set(zip(rows["substitution_counts"], rows["substitution_weights"]))
        if observed != EXPECTED_CELLS:
            raise ValueError(f"{task} does not have the complete substitution grid")
    for column in FIXED_COLUMNS:
        if table[column].nunique(dropna=False) != 1:
            raise ValueError(f"{column} must be fixed in a substitution ablation")

    table["mode"] = [
        "exact" if len(counts) == 1 else weights
        for counts, weights in zip(
            table["substitution_counts"], table["substitution_weights"], strict=True
        )
    ]
    table["maximum_substitutions"] = [
        counts[-1] for counts in table["substitution_counts"]
    ]
    return table


def plot_ablation(table: pd.DataFrame, output: Path) -> None:
    style.apply()
    plt.rcParams.update(style.for_width(10.0))
    figure, axes = plt.subplots(3, 2, figsize=(10.0, 8.5), sharex=True)
    line_style = {"exact": "-", "geometric": "--", "uniform": ":"}
    marker = {"exact": "o", "geometric": "s", "uniform": "D"}
    modes = ("exact", "geometric", "uniform")

    for row, (metric, label) in enumerate(METRICS):
        axes[row, 0].set_ylabel(label)
        for column, protein in enumerate(("GFP", "AAV")):
            axis = axes[row, column]
            for level in ("medium", "hard"):
                task = f"{protein.lower()}_{level}"
                for mode in modes:
                    rows = table[(table["task"] == task) & (table["mode"] == mode)]
                    if mode != "exact":
                        rows = pd.concat(
                            [
                                table[
                                    (table["task"] == task)
                                    & (table["substitutions"] == "1")
                                ],
                                rows,
                            ]
                        )
                    rows = rows.sort_values("maximum_substitutions")
                    colour = style.LEVEL_COLOUR[level]
                    axis.plot(
                        rows["maximum_substitutions"],
                        rows[metric],
                        color=colour,
                        linestyle=line_style[mode],
                        marker=marker[mode],
                        markerfacecolor=colour if mode == "exact" else "white",
                        label=f"{level} · {mode}",
                    )
                    if mode == "geometric":
                        pacman = rows[
                            rows["maximum_substitutions"] == max(SUBSTITUTIONS)
                        ]
                        axis.plot(
                            max(SUBSTITUTIONS),
                            pacman[metric].item(),
                            color=colour,
                            marker="*",
                            markeredgecolor="black",
                            markeredgewidth=0.5,
                            markersize=12,
                            linestyle="none",
                            zorder=4,
                        )
            axis.set_xticks(range(1, 7))
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
            axis.grid(alpha=0.25, linewidth=0.5)
            axis.set_axisbelow(True)
    axes[0, 0].set_title("GFP")
    axes[0, 1].set_title("AAV")
    for axis in axes[-1]:
        axis.set_xlabel("Substitution count $k$")
    handles = [
        Line2D([], [], color=style.MEDIUM, label="Color: medium starting pool"),
        Line2D([], [], color=style.HARD, label="Color: hard starting pool"),
        Line2D(
            [],
            [],
            color="black",
            marker=marker["exact"],
            label="Exact: always $k$ substitutions",
        ),
        Line2D(
            [],
            [],
            color="black",
            linestyle=line_style["geometric"],
            marker=marker["geometric"],
            markerfacecolor="white",
            label="Geometric mix: 1 to $k$, halving weights",
        ),
        Line2D(
            [],
            [],
            color="black",
            linestyle=line_style["uniform"],
            marker=marker["uniform"],
            markerfacecolor="white",
            label="Uniform mix: 1 to $k$, equal weights",
        ),
        Line2D(
            [],
            [],
            color="0.25",
            marker="*",
            markeredgecolor="black",
            markersize=10,
            linestyle="none",
            label=f"PACMAN: {min(SUBSTITUTIONS)}–{max(SUBSTITUTIONS)} substitutions",
        ),
    ]
    figure.legend(handles=handles, loc="upper center", ncol=3)
    save(figure, output, rect=(0, 0, 1, 0.89))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot the PACMAN substitution-count ablation."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    plot_ablation(load_metrics(arguments.input_dir), arguments.output)


if __name__ == "__main__":
    main()
