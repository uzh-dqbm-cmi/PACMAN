"""Assemble scientific calculations into the nested report used by the paper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .analysis import (
    MIN_BIN,
    TOP_FITNESS_QUANTILE,
    above_parent_oracle_agreement,
    calibration,
    median_fitness_by_position,
    nearest_pool_levenshtein,
    position_fitness_association,
    substitution_share,
    top_fitness_distance,
)
from .data import Geometry, Inputs, PARENTS, Population, TASKS


UPPER_DISTANCE_QUANTILE = 0.75


@dataclass(frozen=True)
class EvaluationResults:
    landscape_oracle: dict[str, np.ndarray]
    pool_oracle: dict[str, np.ndarray]
    libraries: dict[str, Geometry]
    library_oracle: dict[str, np.ndarray]
    controls_oracle: dict[str, dict[str, np.ndarray]]


def _landscape_summary(
    inputs: Inputs,
    protein: str,
    oracle_scores: np.ndarray,
) -> dict[str, object]:
    """Summarize one deduplicated landscape and its raw measurement multiplicity."""
    landscape = inputs.landscapes[protein]
    raw = inputs.raw_tables[f"{protein}_landscape"]
    low, high = inputs.bounds[protein]
    normalized_raw = (raw["score"] - low) / (high - low)
    measurements_by_sequence = normalized_raw.groupby(raw["sequence"])
    measurement_counts = measurements_by_sequence.size()
    repeated = measurement_counts[measurement_counts > 1]
    repeated_ranges = (
        measurements_by_sequence.max() - measurements_by_sequence.min()
    ).loc[repeated.index]

    parent = np.asarray(landscape.sequences) == PARENTS[protein]
    parent_measured = float(np.median(landscape.fitness[parent]))
    measured_above_parent = (landscape.fitness > parent_measured) & ~parent
    distinct_sequences = len(set(landscape.sequences))
    hamming_to_parent = landscape.hamming_to_parent

    return {
        "rows": len(raw),
        "unique": distinct_sequences,
        "repeated_identities": int(len(repeated)),
        "repeated_percent": float(len(repeated) / distinct_sequences * 100),
        "repeat_median_range": float(repeated_ranges.median()),
        "parent_percentile": float(
            (landscape.fitness < parent_measured).mean() * 100
        ),
        "above_parent_count": int(measured_above_parent.sum()),
        "above_parent_percent": float(measured_above_parent.mean() * 100),
        "parent_oracle": float(oracle_scores[parent][0]),
        "parent_measured": parent_measured,
        "above_parent_measured_median": float(
            np.median(landscape.fitness[measured_above_parent])
        ),
        "above_parent_oracle_median": float(
            np.median(oracle_scores[measured_above_parent])
        ),
        "all_mutant_median": float(
            np.median(landscape.fitness[hamming_to_parent > 0])
        ),
        "percent_above_half_by_distance": {
            str(distance): float(
                (landscape.fitness[hamming_to_parent == distance] > 0.5).mean()
                * 100
            )
            for distance in np.unique(hamming_to_parent)
        },
        "distance_medians": {
            str(distance): float(
                np.median(landscape.fitness[hamming_to_parent == distance])
            )
            for distance in range(int(hamming_to_parent.max()) + 1)
            if (hamming_to_parent == distance).sum() >= MIN_BIN
        },
    }


def _task_summaries(
    inputs: Inputs,
    task: str,
    library: Geometry,
    library_oracle_scores: np.ndarray,
    pool_oracle_scores: np.ndarray,
) -> tuple[dict[str, object], dict[str, float]]:
    """Summarize library geometry and positional associations for one task."""
    training_set = inputs.training_sets[task]
    landscape = inputs.landscapes[training_set.protein]
    position_median_fitness = median_fitness_by_position(landscape)
    supported_positions = ~np.isnan(position_median_fitness)
    training_set_substitution_share = substitution_share(training_set)
    library_substitution_share = substitution_share(library)
    landscape_substitution_share = substitution_share(landscape)
    levenshtein_to_pool = nearest_pool_levenshtein(library, training_set)

    library_summary = {
        "input_rows": int(len(inputs.raw_tables[task])),
        "unique_input_sequences": len(set(training_set.sequences)),
        "fitness": float(
            np.median(np.asarray(library_oracle_scores, dtype=np.float64))
        ),
        "pool_measured_median": float(np.median(training_set.fitness)),
        "pool_oracle_median": float(
            np.median(np.asarray(pool_oracle_scores, dtype=np.float64))
        ),
        "parent_distance_min": int(library.hamming_to_parent.min()),
        "parent_distance_median": float(np.median(library.hamming_to_parent)),
        "parent_distance_max": int(library.hamming_to_parent.max()),
        "pool_distance_min": int(levenshtein_to_pool.min()),
        "pool_distance_median": float(np.median(levenshtein_to_pool)),
        "pool_distance_max": int(levenshtein_to_pool.max()),
        "pool_parent_distance": int(training_set.hamming_to_parent.min()),
        "positions_touched": int((library.mutated.sum(axis=0) > 0).sum()),
    }
    position_summary = {
        "pool_vs_tolerance": float(
            stats.spearmanr(
                training_set_substitution_share[supported_positions],
                position_median_fitness[supported_positions],
            ).statistic
        ),
        "library_vs_tolerance": float(
            stats.spearmanr(
                library_substitution_share[supported_positions],
                position_median_fitness[supported_positions],
            ).statistic
        ),
        "library_vs_pool": float(
            stats.spearmanr(
                library_substitution_share, training_set_substitution_share
            ).statistic
        ),
        "pool_vs_landscape": float(
            stats.spearmanr(
                training_set_substitution_share, landscape_substitution_share
            ).statistic
        ),
        "pool_median_substitutions": float(
            np.median(training_set.hamming_to_parent)
        ),
    }
    return library_summary, position_summary


def _oracle_summary(
    landscape: Population,
    oracle_scores: np.ndarray,
) -> dict[str, object]:
    """Summarize oracle calibration and agreement for one measured landscape."""
    curve = calibration(landscape.fitness, oracle_scores)
    upper_distance_quartile_cut = np.quantile(
        landscape.hamming_to_parent, UPPER_DISTANCE_QUANTILE
    )
    upper_distance_quartile = (
        landscape.hamming_to_parent >= upper_distance_quartile_cut
    )
    upper_distance_quartile_curve = calibration(
        landscape.fitness[upper_distance_quartile],
        oracle_scores[upper_distance_quartile],
    )

    parent = np.asarray(landscape.sequences) == PARENTS[landscape.protein]
    parent_measured = float(np.median(landscape.raw_fitness[parent]))
    parent_oracle = float(oracle_scores[parent][0])
    measured_above_parent = (
        (landscape.raw_fitness > parent_measured) & ~parent
    )
    measured_above_parent_at_least_six = measured_above_parent & (
        landscape.hamming_to_parent >= 6
    )
    measured_top_fifth = landscape.fitness >= np.quantile(
        landscape.fitness, TOP_FITNESS_QUANTILE
    )
    oracle_minus_measured = oracle_scores - landscape.fitness
    residual_by_distance = {
        str(distance): float(
            oracle_minus_measured[
                measured_top_fifth
                & (landscape.hamming_to_parent == distance)
            ].mean()
        )
        for distance in np.unique(
            landscape.hamming_to_parent[measured_top_fifth]
        )
        if (
            measured_top_fifth & (landscape.hamming_to_parent == distance)
        ).sum()
        >= MIN_BIN
    }

    return {
        "far_distance_cut": int(upper_distance_quartile_cut),
        "calibration_slope": float(
            stats.linregress(curve.measured_mean, curve.oracle_mean).slope
        ),
        "far_calibration_slope": float(
            stats.linregress(
                upper_distance_quartile_curve.measured_mean,
                upper_distance_quartile_curve.oracle_mean,
            ).slope
        ),
        "measured_improvements": int(measured_above_parent.sum()),
        "improvements_ranked_above": float(
            (oracle_scores[measured_above_parent] > parent_oracle).mean()
        ),
        "improvements_at_least_six": int(
            measured_above_parent_at_least_six.sum()
        ),
        "improvements_at_least_six_ranked_above": int(
            (
                oracle_scores[measured_above_parent_at_least_six]
                > parent_oracle
            ).sum()
        ),
        "top_quintile_residual_by_distance": residual_by_distance,
    }


def summarize_scientific_results(
    inputs: Inputs,
    evaluated: EvaluationResults,
) -> dict[str, object]:
    """Assemble the scientific summaries consumed by the paper-number report."""
    composition = {
        protein: _landscape_summary(
            inputs, protein, evaluated.landscape_oracle[protein]
        )
        for protein in inputs.landscapes
    }
    library_section: dict[str, object] = {}
    position_section: dict[str, object] = {
        "landscapes": {
            protein: position_fitness_association(landscape)
            for protein, landscape in inputs.landscapes.items()
        }
    }
    for task in TASKS:
        library_section[task], position_section[task] = _task_summaries(
            inputs,
            task,
            evaluated.libraries[task],
            evaluated.library_oracle[task],
            evaluated.pool_oracle[task],
        )

    oracle_section = {
        protein: _oracle_summary(
            landscape, evaluated.landscape_oracle[protein]
        )
        for protein, landscape in inputs.landscapes.items()
    }
    control_section = {
        task: {
            name: float(np.median(np.asarray(values, dtype=np.float64)))
            for name, values in evaluated.controls_oracle[task].items()
        }
        for task in TASKS
    }

    return {
        "composition": composition,
        "libraries": library_section,
        "positions": position_section,
        "improvement_survival": {
            protein: above_parent_oracle_agreement(
                inputs.landscapes[protein], evaluated.landscape_oracle[protein]
            )
            for protein in ("GFP", "AAV")
        },
        "top_fitness_distance": {
            protein: top_fitness_distance(inputs.landscapes[protein])
            for protein in ("GFP", "AAV")
        },
        "oracle": oracle_section,
        "controls": control_section,
    }
