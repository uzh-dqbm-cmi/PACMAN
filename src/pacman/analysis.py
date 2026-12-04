"""Reusable scientific calculations for measured and designed protein sequences."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from Levenshtein import distance as levenshtein
from scipy import stats

from .data import Geometry, PARENTS, Population


MIN_BIN = 25
TOP_FITNESS_QUANTILE = 0.80


# Reusable scientific calculations


@dataclass(frozen=True)
class CalibrationCurve:
    measured_mean: np.ndarray
    oracle_mean: np.ndarray
    measured_sd: np.ndarray
    oracle_sd: np.ndarray
    count: np.ndarray


def substitution_share(variants: Population | Geometry) -> np.ndarray:
    """Return each position's share of all observed substitution events."""
    counts = variants.mutated.sum(axis=0).astype(float)
    total = counts.sum()
    if total == 0:
        return counts
    return counts / total


def median_fitness_by_position(
    landscape: Population, minimum: int = MIN_BIN
) -> np.ndarray:
    """Return median fitness at each sufficiently supported mutated position."""
    support = landscape.mutated.sum(axis=0)
    medians = np.full(landscape.length, np.nan)
    for position in np.flatnonzero(support >= minimum):
        medians[position] = np.median(
            landscape.fitness[landscape.mutated[:, position]]
        )
    return medians


def position_fitness_association(landscape: Population) -> dict[str, float | int]:
    """Relate mutation frequency to observed positional fitness, with and without mutation load."""
    median_fitness = median_fitness_by_position(landscape)
    supported_positions = np.flatnonzero(~np.isnan(median_fitness))
    substitution_frequency = substitution_share(landscape)[supported_positions]
    median_fitness = median_fitness[supported_positions]
    mutation_load = np.array(
        [
            landscape.hamming_to_parent[landscape.mutated[:, position]].mean()
            for position in supported_positions
        ]
    )
    frequency_rank, fitness_rank, load_rank = (
        stats.rankdata(values)
        for values in (substitution_frequency, median_fitness, mutation_load)
    )
    design = np.column_stack((np.ones_like(load_rank), load_rank))
    frequency_residual = frequency_rank - design @ np.linalg.lstsq(
        design, frequency_rank, rcond=None
    )[0]
    fitness_residual = fitness_rank - design @ np.linalg.lstsq(
        design, fitness_rank, rcond=None
    )[0]
    return {
        "length": landscape.length,
        "positions": len(supported_positions),
        "share_vs_tolerance": float(
            stats.spearmanr(substitution_frequency, median_fitness).statistic
        ),
        "partial_share_vs_tolerance": float(
            stats.pearsonr(frequency_residual, fitness_residual).statistic
        ),
    }


def calibration(
    measured: np.ndarray,
    oracle: np.ndarray,
    bins: int = 10,
) -> CalibrationCurve:
    """Bin by percentile of the measured fitness, then average both scores inside each bin.

    The edges are quantiles of `measured`, so the bins hold equal numbers of sequences by
    construction, except where ties collapse edges.
    """
    edges = np.unique(np.quantile(measured, np.linspace(0, 1, bins + 1)))
    assignment = np.clip(np.digitize(measured, edges[1:-1]), 0, len(edges) - 2)
    bin_indices = range(len(edges) - 1)
    return CalibrationCurve(
        measured_mean=np.array(
            [measured[assignment == index].mean() for index in bin_indices]
        ),
        oracle_mean=np.array(
            [oracle[assignment == index].mean() for index in bin_indices]
        ),
        measured_sd=np.array(
            [measured[assignment == index].std() for index in bin_indices]
        ),
        oracle_sd=np.array(
            [oracle[assignment == index].std() for index in bin_indices]
        ),
        count=np.array(
            [int((assignment == index).sum()) for index in bin_indices]
        ),
    )


def nearest_pool_levenshtein(library: Geometry, pool: Population) -> np.ndarray:
    """Return each library sequence's Levenshtein distance to its nearest pool sequence."""
    return np.array(
        [
            min(
                levenshtein(sequence, pool_sequence)
                for pool_sequence in pool.sequences
            )
            for sequence in library.sequences
        ],
        dtype=np.int16,
    )


def top_fitness_distance(landscape: Population, shells: int = 7) -> dict[str, object]:
    """Where the top fifth of a landscape sits relative to the parent.

    Reports, per distance shell, the share of the top fifth found there and the share of that shell
    which reaches the top fifth. The two read in opposite directions and the second is the one that
    corrects for how many sequences the assay made at each distance.
    """
    top = landscape.fitness >= np.quantile(landscape.fitness, TOP_FITNESS_QUANTILE)
    rows: dict[str, dict[str, float]] = {}
    for shell in range(shells + 1):
        at = (
            landscape.hamming_to_parent >= shells
            if shell == shells
            else landscape.hamming_to_parent == shell
        )
        if not at.sum():
            continue
        rows[f"{shell}+" if shell == shells else str(shell)] = {
            "of_top": float(100 * (top & at).sum() / top.sum()),
            "of_shell": float(100 * (top & at).sum() / at.sum()),
        }
    return {
        "count": int(top.sum()),
        "shells": rows,
        "within_five": float(
            100 * (top & (landscape.hamming_to_parent <= 5)).sum() / top.sum()
        ),
        "median_distance": float(np.median(landscape.hamming_to_parent[top])),
        "landscape_median_distance": float(np.median(landscape.hamming_to_parent)),
    }


def above_parent_oracle_agreement(
    landscape: Population,
    oracle_scores: np.ndarray,
    near_distance: int = 3,
    far_distance: int = 6,
) -> dict[str, object]:
    """Compare measured and oracle improvements above their respective parent scores.

    The retained variants are measured above the parent and also scored above the parent by the
    oracle. Distance summaries use aligned Hamming distance from the assay parent.
    """
    parent = np.asarray(landscape.sequences) == PARENTS[landscape.protein]
    parent_measured = float(np.median(landscape.fitness[parent]))
    parent_oracle = float(oracle_scores[parent][0])
    measured_above_parent = (landscape.fitness > parent_measured) & ~parent
    oracle_agrees = measured_above_parent & (oracle_scores > parent_oracle)
    hamming_to_parent = landscape.hamming_to_parent
    beyond_far = measured_above_parent & (hamming_to_parent >= far_distance)
    rates = {}
    for shell in range(int(hamming_to_parent[measured_above_parent].max()) + 1):
        at = measured_above_parent & (hamming_to_parent == shell)
        if at.sum() >= MIN_BIN:
            rates[str(shell)] = float(100 * (oracle_agrees & at).sum() / at.sum())
    return {
        "improvements": int(measured_above_parent.sum()),
        "survivors": int(oracle_agrees.sum()),
        "survivors_within_near": float(
            100 * (hamming_to_parent[oracle_agrees] <= near_distance).mean()
        ),
        "improvements_within_near": float(
            100
            * (hamming_to_parent[measured_above_parent] <= near_distance).mean()
        ),
        "beyond_far": int(beyond_far.sum()),
        "beyond_far_survivors": int((oracle_agrees & beyond_far).sum()),
        "survival_by_distance": rates,
    }
