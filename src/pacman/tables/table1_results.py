from __future__ import annotations

from pathlib import Path

import pandas as pd
from Levenshtein import distance

from ..data import PARENTS, TASKS, Inputs, load_inputs
from ..method import METHOD, PREFILTER_COUNT, PROPOSAL_COUNT, SEED
from ._common import GGS, ROOT, performance_table, table_parser, write

OUTPUT_NAME = "table1_results.tex"
RECENT_METHODS = [
    (
        "GPE*",
        (
            (0.84, "1.90", "7.0"),
            (0.88, "2.80", "7.0"),
            (0.53, "5.20", "5.6"),
            (0.54, "4.60", "6.6"),
        ),
    ),
    (
        "gg-dWJS",
        (
            (0.55, "52.30", "16.3"),
            (0.61, "68.00", "44.8"),
            (0.48, "9.48", "4.2"),
            (0.33, "14.30", "5.3"),
        ),
    ),
    (
        "LatProtRL",
        (
            (0.81, "3.00", "5.0"),
            (0.75, "3.00", "7.0"),
            (0.57, "3.00", "5.0"),
            (0.57, "3.00", "7.0"),
        ),
    ),
    (
        "GROOT",
        (
            (0.87, "2.70", "5.0"),
            (0.88, "2.70", "6.0"),
            (0.59, "5.10", "5.4"),
            (0.61, "5.00", "7.0"),
        ),
    ),
    (
        "VLGPO (unsmoothed)",
        (
            (0.87, "4.31", "6.0"),
            (0.75, "3.10", "6.0"),
            (0.58, "5.58", "5.0"),
            (0.51, "8.44", "7.8"),
        ),
    ),
    (
        "VLGPO (smoothed)",
        (
            (0.84, "2.06", "5.0"),
            (0.78, "2.50", "6.0"),
            (0.53, "4.96", "5.0"),
            (0.61, "4.29", "6.2"),
        ),
    ),
    (
        "CHASE",
        (
            (0.91, "4.10", "8.0"),
            (0.92, "1.10", "6.8"),
            (0.62, "4.70", "6.0"),
            (0.61, "4.40", "7.0"),
        ),
    ),
]


def _context(
    inputs: Inputs, parent_scores: dict[str, float]
) -> tuple[tuple[float, str, str], ...]:
    values = []
    for task in TASKS:
        training_set = inputs.training_sets[task]
        novelty = min(
            distance(PARENTS[training_set.protein], sequence)
            for sequence in training_set.sequences
        )
        values.append(
            (parent_scores[training_set.protein], "0.00", f"{novelty:.1f}")
        )
    return tuple(values)


def _pacman(metrics: dict[str, dict[str, float]]) -> tuple[tuple[float, str, str], ...]:
    return tuple(
        (
            metrics[task]["fitness"],
            f"{metrics[task]['diversity']:.2f}",
            f"{metrics[task]['novelty']:.1f}",
        )
        for task in TASKS
    )


def _rank_values(
    pacman: tuple[tuple[float, str, str], ...],
) -> list[tuple[float, float]]:
    ranked = []
    for column in range(4):
        values = {round(row[1][column][0], 2) for row in [GGS, *RECENT_METHODS]}
        values.add(round(pacman[column][0], 2))
        ordered = sorted(values, reverse=True)
        ranked.append((ordered[0], ordered[1]))
    return ranked


def build(
    inputs: Inputs,
    metrics: dict[str, dict[str, float]],
    parent_scores: dict[str, float],
) -> str:
    context = _context(inputs, parent_scores)
    pacman = _pacman(metrics)
    return performance_table(
        [
            GGS,
            *RECENT_METHODS,
            ("Recovered Parent", context),
            (f"{METHOD} (ours)", pacman),
        ],
        placement="t",
        caption="\\textbf{Results}. Baseline values as reported in \\citet{caceresarroyo2026repurposing}. PACMAN is shown in green; GGS (orange) introduced the benchmark; the recovered parent is shown in grey. Bold and underlining indicate the best and second-best distinct fitness values, respectively (excluding the parent).",
        label="tab:results",
        ranks=_rank_values(pacman),
        rules_after=("GGS‡", "CHASE", "Recovered Parent"),
    )


def load_metrics(results_dir: Path) -> dict[str, dict[str, float]]:
    metrics = {}
    expected = {
        "method": METHOD,
        "proposal_count": PROPOSAL_COUNT,
        "prefilter_count": PREFILTER_COUNT,
        "seed": SEED,
        "parent_source": "consensus",
        "sampling": "local",
        "prefilter": "marginal",
        "ranker": "association",
    }
    required = {*expected, "task", "fitness", "diversity", "novelty"}
    for task in TASKS:
        path = results_dir / "main" / task / "metrics.csv"
        table = pd.read_csv(path)
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        if len(table) != 1:
            raise ValueError(f"{path} must contain exactly one run")
        row = table.iloc[0]
        for column, value in {**expected, "task": task}.items():
            if row[column] != value:
                raise ValueError(
                    f"{path} does not contain the expected {column}={value}"
                )
        metrics[task] = {
            name: float(row[name]) for name in ("fitness", "diversity", "novelty")
        }
    return metrics


def load_parent_scores(results_dir: Path) -> dict[str, float]:
    scores = {}
    for protein in ("GFP", "AAV"):
        path = results_dir / "landscapes" / f"{protein}.csv"
        table = pd.read_csv(path)
        required = {"protein", "sequence", "oracle_fitness"}
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        parent = table[
            (table["protein"] == protein) & (table["sequence"] == PARENTS[protein])
        ]
        if len(parent) != 1:
            raise ValueError(f"{path} must contain the {protein} parent exactly once")
        scores[protein] = float(parent.iloc[0]["oracle_fitness"])
    return scores


def main() -> None:
    arguments = table_parser(
        "Render the main results table.", OUTPUT_NAME, results=True
    ).parse_args()
    write(
        build(
            load_inputs(ROOT),
            load_metrics(arguments.results_dir),
            load_parent_scores(arguments.results_dir),
        ),
        arguments.output,
    )


if __name__ == "__main__":
    main()
