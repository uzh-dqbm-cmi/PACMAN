from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Levenshtein import distance

from .analysis import (
    TOP_FITNESS_QUANTILE,
    calibration,
)
from .data import (
    AMINO_ACIDS,
    GAPS,
    PARENTS,
    PERCENTILE_BANDS,
    TASK_PROTEIN,
    TASKS,
    geometry,
    load_inputs,
)
from .method import (
    CONTROL_OVERRIDES,
    LIBRARY_SIZE,
    METHOD,
    PREFILTER_COUNT,
    PROPOSAL_COUNT,
    PSEUDOCOUNT,
    SEED,
    SUBSTITUTIONS,
    substitution_probabilities,
)
from .paper_summary import EvaluationResults, summarize_scientific_results
from .tables._common import GGS
from .tables.table1_results import RECENT_METHODS
from .tables.table3_calibration_baselines import CALIBRATION_BASELINES

ROOT = Path(__file__).resolve().parents[2]
PROTEINS = ("GFP", "AAV")
DEFAULT_SETTINGS = {
    "method": METHOD,
    "proposal_count": PROPOSAL_COUNT,
    "prefilter_count": PREFILTER_COUNT,
    "seed": SEED,
    "parent_source": "consensus",
    "sampling": "local",
    "prefilter": "marginal",
    "ranker": "association",
}
ReportedRow = tuple[str, tuple[tuple[float, str, str], ...]]


def _read_run(
    path: Path,
    task: str,
    required: set[str],
    overrides: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    table = pd.read_csv(path)
    settings: dict[str, object] = {
        **DEFAULT_SETTINGS,
        **(overrides or {}),
        "task": task,
    }
    missing = (required | set(settings)) - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    for column, value in settings.items():
        if set(table[column]) != {value}:
            raise ValueError(f"{path} does not contain the expected {column}={value}")
    return table


def _load_scored_library(
    path: Path, task: str, overrides: Mapping[str, object] | None = None
) -> pd.DataFrame:
    table = _read_run(path, task, {"sequence", "oracle_score"}, overrides)
    if len(table) != 128 or table["sequence"].nunique() != 128:
        raise ValueError(f"{path} must contain 128 distinct library sequences")
    if not np.isfinite(table["oracle_score"]).all():
        raise ValueError(f"{path} contains non-finite oracle scores")
    return table


def _load_landscape(
    path: Path, protein: str, expected: tuple[str, ...]
) -> pd.DataFrame:
    table = pd.read_csv(path)
    required = {"protein", "sequence", "measured_fitness", "oracle_fitness"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    if set(table["protein"]) != {protein} or tuple(table["sequence"]) != expected:
        raise ValueError(f"{path} is not exactly aligned with the {protein} landscape")
    if not np.isfinite(table[["measured_fitness", "oracle_fitness"]]).all().all():
        raise ValueError(f"{path} contains non-finite fitness values")
    return table


def measured_candidate_summary(
    task: str, library: pd.DataFrame, landscape: pd.DataFrame
) -> dict[str, float | int]:
    """Compare medians on exact matches to a normalized, deduplicated landscape."""
    matched = library.merge(
        landscape[["sequence", "measured_fitness"]],
        on="sequence",
        how="inner",
        validate="one_to_one",
    )
    if matched.empty:
        raise ValueError(f"{task} has no candidates with experimental measurements")
    measured_median = float(matched["measured_fitness"].median())
    oracle_median = float(matched["oracle_score"].median())
    return {
        "count": len(matched),
        "percent": 100 * len(matched) / len(library),
        "measured_median": measured_median,
        "oracle_median": oracle_median,
        "measured_median_minus_oracle_median": measured_median - oracle_median,
    }


def load_candidate_measurements(
    root: Path = ROOT, results_dir: Path | None = None
) -> dict[str, dict[str, float | int]]:
    """Load the default libraries and measured landscapes for Table 4."""
    results_dir = results_dir or root / "outputs"
    inputs = load_inputs(root, dedup=True)
    landscapes = {
        protein: _load_landscape(
            results_dir / "landscapes" / f"{protein}.csv",
            protein,
            inputs.landscapes[protein].sequences,
        )
        for protein in PROTEINS
    }
    return {
        task: measured_candidate_summary(
            task,
            _load_scored_library(
                results_dir / "main" / task / "scored_library.csv", task
            ),
            landscapes[TASK_PROTEIN[task]],
        )
        for task in TASKS
    }


def _calibration_summary(table: pd.DataFrame) -> dict[str, object]:
    measured = table["measured_fitness"].to_numpy(dtype=float)
    oracle = table["oracle_fitness"].to_numpy(dtype=float)
    protein = str(table.iloc[0]["protein"])
    distances = geometry(tuple(table["sequence"]), protein).hamming_to_parent
    top = measured >= np.quantile(measured, TOP_FITNESS_QUANTILE)
    differences = measured - oracle
    curve = calibration(measured[top], oracle[top])
    decile_means = (curve.measured_mean - curve.oracle_mean).tolist()
    return {
        "top_fifth_mean_measured_minus_oracle": float(differences[top].mean()),
        "top_fifth_within_three_mean_measured_minus_oracle": float(
            differences[top & (distances <= 3)].mean()
        ),
        "top_fifth_beyond_three_mean_measured_minus_oracle": float(
            differences[top & (distances > 3)].mean()
        ),
        "top_fifth_decile_measured_minus_oracle": decile_means,
        "top_fifth_lowest_decile_measured_minus_oracle": decile_means[0],
        "top_fifth_highest_decile_measured_minus_oracle": decile_means[-1],
    }


def _load_benchmarks(results_dir: Path) -> dict[str, object]:
    tasks: dict[str, dict[str, float | int | str]] = {}
    for task in TASKS:
        path = results_dir / "benchmarks" / f"{task}.txt"
        values = dict(
            line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
        )
        required = {"task", "cpu_model", "threads", "elapsed_seconds", "max_rss_kib"}
        missing = required - values.keys()
        if missing:
            raise ValueError(f"{path} is missing fields: {', '.join(sorted(missing))}")
        if values["task"] != task or values["threads"] != "1":
            raise ValueError(f"{path} does not describe single-threaded {task}")
        elapsed = float(values["elapsed_seconds"])
        max_rss_kib = int(values["max_rss_kib"])
        if elapsed <= 0 or max_rss_kib <= 0:
            raise ValueError(f"{path} contains a non-positive measurement")
        tasks[task] = {
            "elapsed_seconds": elapsed,
            "maximum_resident_memory_kib": max_rss_kib,
            "maximum_resident_memory_mib": max_rss_kib / 1024,
            "cpu_model": values["cpu_model"],
            "threads": 1,
        }
    return {
        "measurement": (
            "GNU time around Python startup, starting-pool loading, and default "
            "PACMAN construction; CNN scoring is excluded"
        ),
        "tasks": tasks,
        "maximum_elapsed_seconds": max(
            float(row["elapsed_seconds"]) for row in tasks.values()
        ),
        "maximum_resident_memory_mib": max(
            float(row["maximum_resident_memory_mib"]) for row in tasks.values()
        ),
    }


def _reported_values(
    rows: list[ReportedRow],
) -> dict[str, dict[str, dict[str, float]]]:
    reported: dict[str, dict[str, dict[str, float]]] = {}
    for name, cells in rows:
        reported[name] = {
            task: {
                "fitness": float(cell[0]),
                "diversity": float(cell[1]),
                "novelty": float(cell[2]),
            }
            for task, cell in zip(TASKS, cells, strict=True)
        }
    return reported


def compute_numbers(
    root: Path = ROOT, results_dir: Path | None = None
) -> dict[str, object]:
    results_dir = results_dir or root / "outputs"
    inputs = load_inputs(root, dedup=True)

    landscape_tables = {
        protein: _load_landscape(
            results_dir / "landscapes" / f"{protein}.csv",
            protein,
            inputs.landscapes[protein].sequences,
        )
        for protein in PROTEINS
    }
    landscape_scores = {
        protein: table["oracle_fitness"].to_numpy(dtype=float)
        for protein, table in landscape_tables.items()
    }

    main = {
        task: _load_scored_library(
            results_dir / "main" / task / "scored_library.csv", task
        )
        for task in TASKS
    }
    metrics: dict[str, dict[str, float | int]] = {}
    for task in TASKS:
        path = results_dir / "main" / task / "metrics.csv"
        table = _read_run(
            path,
            task,
            {
                "fitness",
                "diversity",
                "novelty",
                "proposal_unique_count",
                "candidate_count",
                "unique_candidate_count",
            },
        )
        if len(table) != 1:
            raise ValueError(f"{path} must contain exactly one run")
        row = table.iloc[0]
        metrics[task] = {
            "median_oracle_fitness": float(row["fitness"]),
            "diversity": float(row["diversity"]),
            "novelty": float(row["novelty"]),
            "proposal_unique_count": int(row["proposal_unique_count"]),
            "candidate_count": int(row["candidate_count"]),
            "unique_candidate_count": int(row["unique_candidate_count"]),
        }

    pool_scores: dict[str, np.ndarray] = {}
    for task in TASKS:
        protein = TASK_PROTEIN[task]
        score_by_sequence = dict(
            zip(
                landscape_tables[protein]["sequence"],
                landscape_tables[protein]["oracle_fitness"],
                strict=True,
            )
        )
        missing = set(inputs.training_sets[task].sequences) - score_by_sequence.keys()
        if missing:
            raise ValueError(
                f"{task} contains {len(missing)} sequences absent from the landscape"
            )
        pool_scores[task] = np.array(
            [
                score_by_sequence[sequence]
                for sequence in inputs.training_sets[task].sequences
            ]
        )

    controls = {
        task: {
            "main": main[task]["oracle_score"].to_numpy(dtype=float),
            **{
                name: _load_scored_library(
                    results_dir / "controls" / task / name / "scored_library.csv",
                    task,
                    overrides,
                )["oracle_score"].to_numpy(dtype=float)
                for name, overrides in CONTROL_OVERRIDES.items()
            },
        }
        for task in TASKS
    }
    raw = summarize_scientific_results(
        inputs,
        EvaluationResults(
            landscape_oracle=landscape_scores,
            pool_oracle=pool_scores,
            libraries={
                task: geometry(tuple(main[task]["sequence"]), TASK_PROTEIN[task])
                for task in TASKS
            },
            library_oracle={
                task: main[task]["oracle_score"].to_numpy(dtype=float)
                for task in TASKS
            },
            controls_oracle=controls,
        ),
    )

    libraries = _section(raw, "libraries")
    for task in TASKS:
        libraries[task]["measured_subset"] = measured_candidate_summary(
            task, main[task], landscape_tables[TASK_PROTEIN[task]]
        )

    composition = _section(raw, "composition")
    top_distance = _section(raw, "top_fitness_distance")
    landscapes = {
        protein: {
            "rows": composition[protein]["rows"],
            "distinct_sequences": composition[protein]["unique"],
            "repeated_measurements": {
                "identities": composition[protein]["repeated_identities"],
                "percent": composition[protein]["repeated_percent"],
                "median_range": composition[protein]["repeat_median_range"],
            },
            "parent": {
                "measured_fitness": composition[protein]["parent_measured"],
                "measured_percentile": composition[protein]["parent_percentile"],
                "oracle_fitness": composition[protein]["parent_oracle"],
            },
            "measured_above_parent": {
                "count": composition[protein]["above_parent_count"],
                "percent": composition[protein]["above_parent_percent"],
                "measured_median": composition[protein]["above_parent_measured_median"],
                "oracle_median": composition[protein]["above_parent_oracle_median"],
            },
            "all_mutant_median": composition[protein]["all_mutant_median"],
            "percent_above_half_by_distance": composition[protein][
                "percent_above_half_by_distance"
            ],
            "distance_medians": composition[protein]["distance_medians"],
            "top_fifth_distance": top_distance[protein],
        }
        for protein in PROTEINS
    }
    for protein in PROTEINS:
        table = landscape_tables[protein]
        parent_row = table[table["sequence"] == PARENTS[protein]]
        if len(parent_row) != 1:
            raise ValueError(
                f"{protein} landscape must contain the parent exactly once"
            )
        parent_oracle = float(parent_row.iloc[0]["oracle_fitness"])
        oracle_percentile = float(
            (table["oracle_fitness"] < parent_oracle).mean() * 100
        )
        parent = landscapes[protein]["parent"]
        parent["oracle_percentile"] = oracle_percentile
        parent["oracle_percentile_shift"] = (
            oracle_percentile - parent["measured_percentile"]
        )

        raw_table = inputs.raw_tables[f"{protein}_landscape"]
        threshold = float(raw_table["score"].quantile(0.99))
        is_parent = raw_table["sequence"] == PARENTS[protein]
        top_sequences = set(raw_table.loc[raw_table["score"] >= threshold, "sequence"])
        landscapes[protein]["parent_top_one_percent"] = {
            "measurement_rows": int(is_parent.sum()),
            "measurement_rows_at_or_above_threshold": int(
                (is_parent & (raw_table["score"] >= threshold)).sum()
            ),
            "minimum_distance": min(
                distance(PARENTS[protein], sequence) for sequence in top_sequences
            ),
        }

    positions = _section(raw, "positions")
    oracle = _section(raw, "oracle")
    survival = _section(raw, "improvement_survival")
    for protein in PROTEINS:
        oracle[protein] = {
            **oracle[protein],
            "improvement_survival": survival[protein],
            "calibration_difference": _calibration_summary(landscape_tables[protein]),
        }

    reported_results = _reported_values([GGS, *RECENT_METHODS])
    comparison = {
        task: {
            "pacman_fitness_rounded_to_table_precision": round(
                float(metrics[task]["median_oracle_fitness"]), 2
            ),
            "best_reported_fitness": max(
                float(method[task]["fitness"]) for method in reported_results.values()
            ),
        }
        for task in TASKS
    }
    for row in comparison.values():
        row["matches_or_exceeds_best_reported"] = (
            row["pacman_fitness_rounded_to_table_precision"]
            >= row["best_reported_fitness"]
        )

    control_section = _section(raw, "controls")
    largest_control_drop = {
        task: min(
            (name for name in CONTROL_OVERRIDES),
            key=lambda name: control_section[task][name],
        )
        for task in TASKS
    }

    return {
        "method_configuration": {
            "amino_acid_count": len(AMINO_ACIDS),
            "top_pool_fraction": 0.25,
            "residue_pseudocount": PSEUDOCOUNT,
            "proposal_count": PROPOSAL_COUNT,
            "substitution_counts": list(SUBSTITUTIONS),
            "substitution_probabilities": substitution_probabilities(
                SUBSTITUTIONS, "geometric"
            ).tolist(),
            "prefilter_count": PREFILTER_COUNT,
            "library_size": LIBRARY_SIZE,
            "seed": SEED,
        },
        "benchmark_definitions": {
            task: {
                "protein": TASK_PROTEIN[task],
                "starting_pool_percentile_band": PERCENTILE_BANDS[task],
                "minimum_parent_gap": GAPS[task],
            }
            for task in TASKS
        },
        "results": metrics,
        "comparison_to_published": {
            "tasks": comparison,
            "matching_or_exceeding_task_count": sum(
                bool(row["matches_or_exceeds_best_reported"])
                for row in comparison.values()
            ),
            "task_count": len(TASKS),
        },
        "landscapes": landscapes,
        "libraries": libraries,
        "positions": {
            "landscapes": positions["landscapes"],
            "tasks": {task: positions[task] for task in TASKS},
        },
        "oracle": oracle,
        "controls": control_section,
        "control_summary": {
            "largest_drop_variant_by_task": largest_control_drop,
            "different_parent_largest_drop_count": sum(
                variant == "different_parent"
                for variant in largest_control_drop.values()
            ),
            "task_count": len(TASKS),
        },
        "construction_benchmark": _load_benchmarks(results_dir),
        "published_values": {
            "main_results": reported_results,
            "calibration_baselines": _reported_values([*CALIBRATION_BASELINES, GGS]),
            "dataset_metadata": {
                "AAV": {
                    "capsid_residue_start": 561,
                    "capsid_residue_end": 588,
                }
            },
        },
    }


def _section(numbers: dict[str, object], name: str) -> dict[str, Any]:
    section = numbers[name]
    if not isinstance(section, dict):
        raise TypeError(f"{name} must be a dictionary")
    return section


def render_markdown(numbers: dict[str, object]) -> str:
    method_configuration = _section(numbers, "method_configuration")
    definitions = _section(numbers, "benchmark_definitions")
    results = _section(numbers, "results")
    comparison = _section(numbers, "comparison_to_published")
    landscapes = _section(numbers, "landscapes")
    libraries = _section(numbers, "libraries")
    position_section = _section(numbers, "positions")
    positions = _section(position_section, "tasks")
    landscape_positions = _section(position_section, "landscapes")
    oracle = _section(numbers, "oracle")
    controls = _section(numbers, "controls")
    control_summary = _section(numbers, "control_summary")
    benchmark = _section(numbers, "construction_benchmark")
    published = _section(numbers, "published_values")
    dataset_metadata = _section(published, "dataset_metadata")
    aav_metadata = _section(dataset_metadata, "AAV")
    lines = [
        "# Paper numbers",
        "",
        "Computed from the completed seed-0 PACMAN runs and exact-sequence-median landscapes.",
        "Cited comparator values are transcribed separately and are not recomputed here.",
        "",
        "## Method configuration — Algorithm and Appendix method",
        "",
        f"- Amino-acid alphabet size: {method_configuration['amino_acid_count']}",
        f"- Top pool fraction: {method_configuration['top_pool_fraction']}",
        f"- Residue pseudocount: {method_configuration['residue_pseudocount']}",
        f"- Proposals: {method_configuration['proposal_count']}",
        f"- Substitution counts: {method_configuration['substitution_counts']}",
        f"- Substitution probabilities: {method_configuration['substitution_probabilities']}",
        f"- Prefiltered candidates: {method_configuration['prefilter_count']}",
        f"- Final library size: {method_configuration['library_size']}",
        f"- Seed: {method_configuration['seed']}",
        (
            f"- AAV capsid residues assayed: {aav_metadata['capsid_residue_start']}–"
            f"{aav_metadata['capsid_residue_end']}"
        ),
        "",
        "## Benchmark definitions — Methods",
        "",
        "| Task | Protein | Rows | Unique | Starting-pool band | Gap | Parent distance |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        row = definitions[task]
        library = libraries[task]
        lines.append(
            f"| {task} | {row['protein']} | {library['input_rows']} "
            f"| {library['unique_input_sequences']} | {row['starting_pool_percentile_band']} "
            f"| {row['minimum_parent_gap']} | {library['pool_parent_distance']} |"
        )

    lines += [
        "",
        "## Results — abstract, Results, and Table 1",
        "",
        "| Task | Fitness | Table 1 | Diversity | Table 1 | Novelty | Table 1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        row = results[task]
        lines.append(
            f"| {task} | {row['median_oracle_fitness']} | {row['median_oracle_fitness']:.2f} "
            f"| {row['diversity']} | {row['diversity']:.2f} | {row['novelty']} | {row['novelty']:.1f} |"
        )
    lines += [
        "",
        (
            "PACMAN matches or exceeds the best reported fitness on "
            f"**{comparison['matching_or_exceeding_task_count']} of "
            f"{comparison['task_count']} tasks** at the two-decimal precision "
            "used by Table 1."
        ),
    ]

    lines += [
        "",
        "## Landscapes — benchmark and oracle sections",
        "",
        "| Protein | Rows | Distinct | Parent measured | Measured percentile | Parent oracle | Oracle percentile | Shift | Above-parent count |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for protein in PROTEINS:
        row = landscapes[protein]
        parent = row["parent"]
        above = row["measured_above_parent"]
        lines.append(
            f"| {protein} | {row['rows']} | {row['distinct_sequences']} "
            f"| {parent['measured_fitness']:.3f} | {parent['measured_percentile']:.1f} "
            f"| {parent['oracle_fitness']:.3f} | {parent['oracle_percentile']:.1f} "
            f"| {parent['oracle_percentile_shift']:+.1f} points | {above['count']} |"
        )

    lines += [
        "",
        "### Parent and the measured top 1%",
        "",
        "| Protein | Parent measurement rows | At or above threshold | Minimum parent distance to top 1% |",
        "|---|---:|---:|---:|",
    ]
    for protein in PROTEINS:
        row = landscapes[protein]["parent_top_one_percent"]
        lines.append(
            f"| {protein} | {row['measurement_rows']} "
            f"| {row['measurement_rows_at_or_above_threshold']} "
            f"| {row['minimum_distance']} |"
        )

    lines += [
        "",
        "### Distance-shell medians cited in Results",
        "",
        "| Protein | Distance | Median measured fitness |",
        "|---|---:|---:|",
        f"| GFP | 4 | {landscapes['GFP']['distance_medians']['4']:.3f} |",
        f"| GFP | 5 | {landscapes['GFP']['distance_medians']['5']:.3f} |",
    ]

    lines += [
        "",
        "## Top-fifth distance",
        "",
        "| Protein | Top-fifth sequences | Within distance 5 | Top-fifth median distance | Landscape median distance |",
        "|---|---:|---:|---:|---:|",
    ]
    for protein in PROTEINS:
        row = landscapes[protein]["top_fifth_distance"]
        lines.append(
            f"| {protein} | {row['count']} | {row['within_five']:.1f}% "
            f"| {row['median_distance']:.1f} | {row['landscape_median_distance']:.1f} |"
        )

    lines += [
        "",
        "## Libraries — method and Results sections",
        "",
        "| Task | Pool measured | Pool oracle | Parent distance | Nearest-pool distance | Positions touched |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        row = libraries[task]
        lines.append(
            f"| {task} | {row['pool_measured_median']:.3f} | {row['pool_oracle_median']:.3f} "
            f"| {row['parent_distance_min']}–{row['parent_distance_max']} "
            f"| {row['pool_distance_min']}–{row['pool_distance_max']} "
            f"| {row['positions_touched']} |"
        )

    lines += [
        "",
        "### Experimental measurements for PACMAN candidates — Table 4",
        "",
        f"We matched the {method_configuration['library_size']} distinct candidates in each PACMAN library to the measured landscape.",
        "Measured and oracle columns report median normalized fitness over the matched candidates only.",
        "Δ is the measured median minus the oracle median.",
        "",
        "| Task | Matched | Coverage | Measured | Oracle | Δ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        row = libraries[task]["measured_subset"]
        lines.append(
            f"| {task} | {row['count']}/{method_configuration['library_size']} "
            f"| {row['percent']:.1f}% | {row['measured_median']:.6f} "
            f"| {row['oracle_median']:.6f} "
            f"| {row['measured_median_minus_oracle_median']:+.6f} |"
        )

    lines += [
        "",
        "## Position analysis — Figure 2 and Appendix Figure 7",
        "",
        "| Task | Pool vs tolerance | Library vs tolerance | Library vs pool | Pool vs landscape |",
        "|---|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        row = positions[task]
        lines.append(
            f"| {task} | {row['pool_vs_tolerance']:.3f} | {row['library_vs_tolerance']:.3f} "
            f"| {row['library_vs_pool']:.3f} | {row['pool_vs_landscape']:.3f} |"
        )

    lines += [
        "",
        "| Complete landscape | Share vs tolerance | Partial correlation | Positions |",
        "|---|---:|---:|---:|",
    ]
    for protein in PROTEINS:
        row = landscape_positions[protein]
        lines.append(
            f"| {protein} | {row['share_vs_tolerance']:.3f} "
            f"| {row['partial_share_vs_tolerance']:.3f} | {row['positions']} |"
        )

    lines += [
        "",
        "## Oracle analysis — Appendix Figures 8 and 9",
        "",
        "| Protein | Improvements retained | Retained within 3 | Top fifth measured − oracle | Beyond 3 | Lowest decile | Highest decile |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for protein in PROTEINS:
        survival_row = oracle[protein]["improvement_survival"]
        calibration_row = oracle[protein]["calibration_difference"]
        retained = 100 * survival_row["survivors"] / survival_row["improvements"]
        lines.append(
            f"| {protein} | {survival_row['survivors']}/{survival_row['improvements']} ({retained:.1f}%) "
            f"| {survival_row['survivors_within_near']:.1f}% "
            f"| {calibration_row['top_fifth_mean_measured_minus_oracle']:.3f} "
            f"| {calibration_row['top_fifth_beyond_three_mean_measured_minus_oracle']:.3f} "
            f"| {calibration_row['top_fifth_lowest_decile_measured_minus_oracle']:.6f} "
            f"| {calibration_row['top_fifth_highest_decile_measured_minus_oracle']:.6f} |"
        )

    lines += [
        "",
        "## Controls — Appendix Figure 4",
        "",
        "| Task | Main | Different parent | Independent sampling | No marginal prefilter | Random ranker |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        row = controls[task]
        lines.append(
            f"| {task} | {row['main']:.3f} | {row['different_parent']:.3f} "
            f"| {row['independent_sampling']:.3f} | {row['no_marginal_prefilter']:.3f} "
            f"| {row['random_ranker']:.3f} |"
        )
    lines += [
        "",
        (
            "Changing the parent causes the largest median-fitness drop on "
            f"**{control_summary['different_parent_largest_drop_count']} of "
            f"{control_summary['task_count']} tasks**."
        ),
        "",
        "## Construction benchmark — Results",
        "",
        str(benchmark["measurement"]) + ".",
        "",
        "| Task | Elapsed seconds | Maximum resident memory (MiB) | CPU | Threads |",
        "|---|---:|---:|---|---:|",
    ]
    for task in TASKS:
        row = benchmark["tasks"][task]
        lines.append(
            f"| {task} | {row['elapsed_seconds']:.2f} "
            f"| {row['maximum_resident_memory_mib']:.1f} "
            f"| {row['cpu_model']} | {row['threads']} |"
        )
    lines += [
        "",
        (
            f"Maximum across tasks: **{benchmark['maximum_elapsed_seconds']:.2f} "
            f"seconds** and **{benchmark['maximum_resident_memory_mib']:.1f} MiB**."
        ),
    ]

    _append_reported_table(
        lines,
        "Published comparison values — Table 1",
        _section(published, "main_results"),
    )
    _append_reported_table(
        lines,
        "Published calibration baselines — Appendix table",
        _section(published, "calibration_baselines"),
    )
    return "\n".join(lines) + "\n"


def _append_reported_table(
    lines: list[str], title: str, reported: dict[str, Any]
) -> None:
    lines += [
        "",
        f"## {title}",
        "",
        "These values are cited, not recomputed.",
        "",
        "| Method | GFP medium F/D/N | GFP hard F/D/N | AAV medium F/D/N | AAV hard F/D/N |",
        "|---|---|---|---|---|",
    ]
    for name, tasks in reported.items():
        cells = []
        for task in TASKS:
            row = tasks[task]
            cells.append(
                f"{row['fitness']:.2f}/{row['diversity']:.2f}/{row['novelty']:.1f}"
            )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")


def write_outputs(numbers: dict[str, object], output_dir: Path) -> tuple[Path, Path]:
    json_path = output_dir / "numbers.json"
    markdown_path = output_dir / "numbers.md"
    existing = [str(path) for path in (json_path, markdown_path) if path.exists()]
    if existing:
        print(
            f"Warning: existing files will be overwritten: {', '.join(existing)}",
            file=sys.stderr,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(numbers, indent=2) + "\n")
    markdown_path.write_text(render_markdown(numbers))
    return json_path, markdown_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute the numbers cited in the PACMAN paper."
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    return parser.parse_args(argv)


def main() -> None:
    arguments = parse_args()
    for path in write_outputs(
        compute_numbers(ROOT, arguments.results_dir), arguments.output_dir
    ):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
