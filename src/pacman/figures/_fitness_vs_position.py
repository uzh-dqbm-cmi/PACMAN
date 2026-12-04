from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import style
from ..analysis import median_fitness_by_position, substitution_share
from ..data import TASKS, Geometry, Inputs
from ._common import grid, save


POSITION_SHARE_LIMITS = {
    "GFP": {"medium": 0.03, "hard": 0.03},
    "AAV": {"medium": 0.20, "hard": 0.40},
}


def build(
    protein: str,
    inputs: Inputs,
    libraries: dict[str, Geometry],
    output: Path,
) -> Path:
    plt.rcParams.update(style.for_width(11.0))
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 4.6), sharex="col")
    landscape = inputs.landscapes[protein]
    positions = np.arange(landscape.length) + 1
    position_median_fitness = median_fitness_by_position(landscape)
    non_parent_median_fitness = float(
        np.median(landscape.fitness[landscape.hamming_to_parent > 0])
    )
    landscape_substitution_share = substitution_share(landscape)

    fitness_axis = axes[0, 0]
    fitness_axis.plot(
        positions,
        position_median_fitness,
        color="0.15",
        linewidth=1.0,
        label="Mutated-position median",
    )
    fitness_axis.axhline(
        non_parent_median_fitness,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label=f"Non-parent median ({non_parent_median_fitness:.3f})",
    )
    fitness_axis.set_ylabel("Fitness", fontsize=15.5)
    fitness_axis.set_title("A", loc="left")
    low, high = fitness_axis.get_ylim()
    fitness_axis.set_ylim(low, high + 0.15 * (high - low))
    fitness_axis.legend(loc="upper right", ncols=2, fontsize=10.5)
    grid(fitness_axis)

    landscape_share_axis = axes[1, 0]
    landscape_share_axis.fill_between(
        positions,
        landscape_substitution_share,
        step="mid",
        color=style.LANDSCAPE,
        alpha=0.35,
        linewidth=0,
        label="Full landscape",
    )
    landscape_share_axis.plot(
        positions,
        landscape_substitution_share,
        color=style.LANDSCAPE,
        linewidth=0.8,
    )
    landscape_share_axis.axhline(
        1 / landscape.length,
        color="0.35",
        linestyle=":",
        linewidth=0.9,
        label=f"Uniform ({1 / landscape.length:.2%})",
    )
    landscape_share_axis.set_ylabel("Substitution\nshare", fontsize=15.5)
    landscape_share_axis.set_xlabel("Position", fontsize=15.5)
    landscape_share_axis.set_title("B", loc="left")
    landscape_share_axis.legend(ncols=2, fontsize=10.5)
    grid(landscape_share_axis)

    protein_tasks = [
        task for task in TASKS if inputs.training_sets[task].protein == protein
    ]
    for row, task in enumerate(protein_tasks):
        axis = axes[row, 1]
        difficulty = task.split("_", 1)[1]
        training_set_share = substitution_share(inputs.training_sets[task])
        designed_library_share = substitution_share(libraries[task])
        axis.fill_between(
            positions,
            landscape_substitution_share,
            step="mid",
            color=style.LANDSCAPE,
            alpha=0.25,
            linewidth=0,
            label="Full landscape",
        )
        axis.bar(
            positions,
            designed_library_share,
            width=0.85,
            color=style.LEVEL_COLOUR[difficulty],
            alpha=0.55,
            linewidth=0,
            label="Designed library",
        )
        axis.plot(
            positions,
            training_set_share,
            color=style.LEVEL_COLOUR[difficulty],
            linewidth=1.2,
            label="Training set",
        )
        axis.axhline(
            1 / landscape.length,
            color="0.35",
            linestyle=":",
            linewidth=0.9,
            label=f"Uniform ({1 / landscape.length:.2%})",
        )
        axis.set_ylabel("Substitution\nshare", fontsize=15.5)
        axis.set_title("CD"[row], loc="left")
        axis.legend(ncols=2, fontsize=10.5)
        axis.set_xlim(0, landscape.length + 1)
        axis.set_ylim(0, POSITION_SHARE_LIMITS[protein][difficulty] * 1.28)
        if row == 1:
            axis.set_xlabel("Position", fontsize=15.5)
        grid(axis)
    return save(fig, output)
