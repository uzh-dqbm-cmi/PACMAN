from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .. import style
from ..data import PARENTS, TASK_PROTEIN
from ._common import (
    CONTROL_OVERRIDES,
    figure_parser,
    grid,
    load_control,
    load_landscape,
    load_main,
    save,
)


OUTPUT_NAME = "appendix_figure4_controls.pdf"
VARIANT_LABELS = {
    "main": "PACMAN",
    "different_parent": "Highest-fitness training\nsequence as parent",
    "independent_sampling": "Independent per-position\nsampling",
    "no_marginal_prefilter": "No mutation log-likelihood\nprefilter",
    "random_ranker": "Random ranking of\ntop 256",
}


def build(
    oracle_scores: dict[str, dict[str, object]],
    parent_oracle_scores: dict[str, float],
    output: Path,
) -> Path:
    variant_names = tuple(VARIANT_LABELS)
    panel_tasks = ("gfp_medium", "aav_medium", "gfp_hard", "aav_hard")
    plt.rcParams.update(style.for_width(7.2))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    for panel_index, (axis, task) in enumerate(
        zip(axes.ravel(), panel_tasks, strict=True)
    ):
        protein = TASK_PROTEIN[task]
        difficulty = task.split("_", 1)[1]
        color = style.LEVEL_COLOUR[difficulty]
        axis.axhspan(0.5, 1.5, color=color, alpha=0.08, zorder=0)
        axis.boxplot(
            [oracle_scores[task][variant] for variant in variant_names],
            orientation="horizontal",
            tick_labels=[VARIANT_LABELS[variant] for variant in variant_names],
            showfliers=True,
            whis=1.5,
            patch_artist=True,
            boxprops={"facecolor": "white", "edgecolor": color, "linewidth": 0.9},
            medianprops={"color": color, "linewidth": 1.0},
            whiskerprops={"color": color, "linewidth": 0.9},
            capprops={"color": color, "linewidth": 0.9},
            flierprops={
                "marker": ".",
                "markersize": 2.0,
                "markerfacecolor": color,
                "markeredgecolor": color,
                "alpha": 0.35,
            },
        )
        axis.axvline(
            parent_oracle_scores[protein],
            linestyle="--",
            linewidth=1.0,
            color="0.35",
        )
        axis.set_title(
            f"{'ABCD'[panel_index]}   {protein} · {difficulty}", loc="left"
        )
        axis.set_xlabel("Oracle fitness")
        if protein == "GFP":
            axis.set_xlim(-0.35, 1.0)
            axis.set_xticks([-0.3, 0.0, 0.3, 0.6, 0.9])
        else:
            axis.set_xlim(0.10, 0.80)
            axis.set_xticks([0.15, 0.30, 0.45, 0.60, 0.75])
        axis.invert_yaxis()
        grid(axis)
    return save(fig, output)


def main() -> None:
    arguments = figure_parser("Render the seed-0 method controls.", OUTPUT_NAME).parse_args()
    oracle_scores = {}
    for task in ("gfp_medium", "gfp_hard", "aav_medium", "aav_hard"):
        oracle_scores[task] = {
            "main": load_main(arguments.results_dir, task)["oracle_score"]
        }
        oracle_scores[task].update(
            {
                variant: load_control(arguments.results_dir, task, variant)["oracle_score"]
                for variant in CONTROL_OVERRIDES
            }
        )
    parent_oracle_scores = {}
    for protein in ("GFP", "AAV"):
        landscape_table = load_landscape(arguments.results_dir, protein)
        parent_rows = landscape_table.loc[
            landscape_table["sequence"] == PARENTS[protein], "oracle_fitness"
        ]
        if len(parent_rows) != 1:
            raise ValueError(f"{protein} landscape must contain its parent exactly once")
        parent_oracle_scores[protein] = float(parent_rows.iloc[0])
    build(oracle_scores, parent_oracle_scores, arguments.output)


if __name__ == "__main__":
    main()
