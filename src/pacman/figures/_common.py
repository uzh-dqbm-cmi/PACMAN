from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .. import style
from ..data import Geometry, TASK_PROTEIN, geometry
from ..method import CONTROL_OVERRIDES

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SETTINGS = {
    "proposal_count": 32_768,
    "prefilter_count": 256,
    "seed": 0,
    "parent_source": "consensus",
    "sampling": "local",
    "prefilter": "marginal",
    "ranker": "association",
}
METRICS = (
    ("fitness", "Median oracle fitness"),
    ("diversity", "Diversity"),
    ("novelty", "Novelty"),
)

style.apply()


def figure_parser(
    description: str, output_name: str, *, results: bool = True
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    if results:
        parser.add_argument("--results-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "figures" / output_name,
    )
    return parser


def warn_overwrite(path: Path) -> None:
    if path.exists():
        print(f"Warning: existing file will be overwritten: {path}", file=sys.stderr)


def save(fig, output: Path, *, rect=None) -> Path:
    warn_overwrite(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(output)
    plt.close(fig)
    print(f"Wrote {output}")
    return output


def grid(axis) -> None:
    axis.grid(alpha=0.25, linewidth=0.5)
    axis.set_axisbelow(True)


def load_scored_library(
    path: Path, task: str, overrides: dict[str, object] | None = None
) -> pd.DataFrame:
    table = pd.read_csv(path)
    settings = DEFAULT_SETTINGS | (overrides or {})
    required = {"task", "sequence", "oracle_score", *settings}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    expected = {"task": task, **settings}
    for column, value in expected.items():
        if set(table[column]) != {value}:
            raise ValueError(f"{path} does not contain the expected {column}={value}")
    if len(table) != 128 or table["sequence"].nunique() != 128:
        raise ValueError(f"{path} must contain 128 distinct library sequences")
    return table

def load_main(results_dir: Path, task: str) -> pd.DataFrame:
    return load_scored_library(
        results_dir / "main" / task / "scored_library.csv", task
    )


def load_main_geometry(results_dir: Path, task: str) -> Geometry:
    table = load_main(results_dir, task)
    return geometry(tuple(table["sequence"]), TASK_PROTEIN[task])


def load_control(results_dir: Path, task: str, variant: str) -> pd.DataFrame:
    return load_scored_library(
        results_dir / "controls" / task / variant / "scored_library.csv",
        task,
        CONTROL_OVERRIDES[variant],
    )


def load_landscape(results_dir: Path, protein: str) -> pd.DataFrame:
    path = results_dir / "landscapes" / f"{protein}.csv"
    table = pd.read_csv(path)
    required = {"protein", "sequence", "measured_fitness", "oracle_fitness"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    if set(table["protein"]) != {protein} or table["sequence"].duplicated().any():
        raise ValueError(f"{path} must contain one row per distinct {protein} sequence")
    if not np.isfinite(table[["measured_fitness", "oracle_fitness"]]).all().all():
        raise ValueError(f"{path} contains non-finite fitness values")
    return table
