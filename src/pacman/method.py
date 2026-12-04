from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .data import AMINO_ACIDS, encode_indices


PROPOSAL_COUNT = 32_768
PREFILTER_COUNT = 256
LIBRARY_SIZE = 128
SEED = 0
SUBSTITUTIONS = (1, 2, 3)
PSEUDOCOUNT = 0.25
METHOD = "PACMAN"
CONTROL_OVERRIDES = {
    "different_parent": {"parent_source": "best"},
    "independent_sampling": {"sampling": "independent"},
    "no_marginal_prefilter": {"prefilter": "none"},
    "random_ranker": {"ranker": "random"},
}
ParentSource = Literal["consensus", "best"]
Sampling = Literal["local", "independent"]
Prefilter = Literal["marginal", "none"]
Ranker = Literal["association", "random"]
SubstitutionWeights = Literal["geometric", "uniform"]


@dataclass(frozen=True)
class Design:
    sequences: tuple[str, ...]
    association_scores: np.ndarray
    parent: str
    proposal_unique_count: int


def substitution_probabilities(
    substitutions: tuple[int, ...], weights: SubstitutionWeights
) -> np.ndarray:
    if weights == "geometric":
        probabilities = 2.0 ** -np.asarray(substitutions)
    elif weights == "uniform":
        probabilities = np.ones(len(substitutions))
    else:
        raise ValueError("weights must be geometric or uniform")
    return probabilities / probabilities.sum()


def positional_consensus(encoded: np.ndarray) -> np.ndarray:
    counts = np.stack(
        [np.bincount(encoded[:, position], minlength=len(AMINO_ACIDS)) for position in range(encoded.shape[1])]
    )
    return counts.argmax(axis=1).astype(np.int16)


def residue_preferences(encoded: np.ndarray, fitness: np.ndarray) -> np.ndarray:
    elite_count = int(np.ceil(len(fitness) / 4))
    elite = np.argsort(-fitness, kind="stable")[:elite_count]
    weights = np.arange(elite_count, 0, -1, dtype=np.float64)
    counts = np.full((encoded.shape[1], len(AMINO_ACIDS)), PSEUDOCOUNT, dtype=np.float64)
    positions = np.arange(encoded.shape[1])
    for row, weight in zip(encoded[elite], weights, strict=True):
        counts[positions, row] += weight
    return counts / counts.sum(axis=1, keepdims=True)


def association_means(encoded: np.ndarray, fitness: np.ndarray) -> np.ndarray:
    length = encoded.shape[1]
    positions = np.arange(length)
    counts = np.zeros((length, len(AMINO_ACIDS)), dtype=np.int64)
    totals = np.zeros((length, len(AMINO_ACIDS)), dtype=np.float64)
    for row, value in zip(encoded, fitness, strict=True):
        counts[positions, row] += 1
        totals[positions, row] += value
    means = np.full_like(totals, float(fitness.mean()))
    observed = counts > 0
    means[observed] = totals[observed] / counts[observed]
    return means


def _sample_local(
    preferences: np.ndarray,
    parent: np.ndarray,
    rng: np.random.Generator,
    proposal_count: int,
    substitutions: tuple[int, ...],
    substitution_weights: SubstitutionWeights,
) -> tuple[np.ndarray, np.ndarray]:
    length = len(parent)
    positions = np.arange(length)
    alternatives = preferences.copy()
    position_mass = 1.0 - preferences[positions, parent]
    alternatives[positions, parent] = 0.0
    alternatives /= position_mass[:, None]
    position_probability = position_mass / position_mass.sum()
    mutation_counts = np.asarray(substitutions)
    mutation_probability = substitution_probabilities(
        substitutions, substitution_weights
    )
    proposals = np.repeat(parent[None, :], proposal_count, axis=0)
    scores = np.zeros(proposal_count, dtype=np.float64)
    for index in range(proposal_count):
        count = int(rng.choice(mutation_counts, p=mutation_probability))
        changed = rng.choice(length, size=count, replace=False, p=position_probability)
        for position_value in changed:
            position = int(position_value)
            residue = int(rng.choice(len(AMINO_ACIDS), p=alternatives[position]))
            proposals[index, position] = residue
            scores[index] += np.log(preferences[position, residue]) - np.log(
                preferences[position, parent[position]]
            )
    return proposals, scores


def _sample_independent(
    preferences: np.ndarray,
    parent: np.ndarray,
    rng: np.random.Generator,
    proposal_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    proposals = np.column_stack(
        [rng.choice(len(AMINO_ACIDS), size=proposal_count, p=row) for row in preferences]
    ).astype(np.int16)
    positions = np.arange(preferences.shape[0])
    changed = proposals != parent
    log_ratio = np.log(preferences[positions[None, :], proposals]) - np.log(
        preferences[positions, parent]
    )
    return proposals, np.where(changed, log_ratio, 0.0).sum(axis=1)


def _decode(encoded: np.ndarray) -> tuple[str, ...]:
    alphabet = np.asarray(list(AMINO_ACIDS))
    return tuple("".join(row) for row in alphabet[encoded])


def _first_unique(indices: np.ndarray, sequences: tuple[str, ...], count: int) -> np.ndarray:
    selected: list[int] = []
    seen: set[str] = set()
    for index_value in indices:
        index = int(index_value)
        sequence = sequences[index]
        if sequence not in seen:
            selected.append(index)
            seen.add(sequence)
            if len(selected) == count:
                return np.asarray(selected, dtype=np.int64)
    raise ValueError(f"only {len(selected)} distinct proposals were available; {count} are required")


def design_library(
    sequences: tuple[str, ...],
    fitness: np.ndarray,
    *,
    proposal_count: int = PROPOSAL_COUNT,
    prefilter_count: int = PREFILTER_COUNT,
    seed: int = SEED,
    substitutions: tuple[int, ...] = SUBSTITUTIONS,
    substitution_weights: SubstitutionWeights = "geometric",
    parent_source: ParentSource = "consensus",
    sampling: Sampling = "local",
    prefilter: Prefilter = "marginal",
    ranker: Ranker = "association",
) -> Design:
    if proposal_count < LIBRARY_SIZE:
        raise ValueError(f"proposal_count must be at least {LIBRARY_SIZE}")
    if prefilter == "marginal" and not LIBRARY_SIZE <= prefilter_count <= proposal_count:
        raise ValueError(
            f"prefilter_count must be between {LIBRARY_SIZE} and proposal_count"
        )
    if (
        not substitutions
        or tuple(sorted(set(substitutions))) != substitutions
        or substitutions[0] < 1
    ):
        raise ValueError("substitutions must be unique positive counts in increasing order")
    if sampling == "independent" and substitutions != SUBSTITUTIONS:
        raise ValueError("substitutions only applies to local sampling")
    if sampling == "independent" and substitution_weights != "geometric":
        raise ValueError("substitution_weights only applies to local sampling")
    encoded = encode_indices(sequences)
    fitness = np.asarray(fitness, dtype=np.float64)
    if substitutions[-1] > encoded.shape[1]:
        raise ValueError("substitutions cannot exceed the sequence length")

    consensus_parent = positional_consensus(encoded)
    parent_codes = consensus_parent
    if parent_source == "best":
        parent_codes = encoded[int(np.argsort(-fitness, kind="stable")[0])].copy()
    preferences = residue_preferences(encoded, fitness)
    rng = np.random.default_rng(seed)
    if sampling == "independent":
        proposal_codes, preference_scores = _sample_independent(
            preferences, parent_codes, rng, proposal_count
        )
    else:
        proposal_codes, preference_scores = _sample_local(
            preferences,
            parent_codes,
            rng,
            proposal_count,
            substitutions,
            substitution_weights,
        )
    proposal_sequences = _decode(proposal_codes)
    association = association_means(encoded, fitness)
    positions = np.arange(encoded.shape[1])
    substituted = proposal_codes != parent_codes
    association_scores = np.where(
        substituted,
        association[positions[None, :], proposal_codes],
        0.0,
    ).sum(axis=1)

    draw_order = np.arange(proposal_count)
    if prefilter == "marginal":
        preference_order = np.lexsort((draw_order, -preference_scores))
        candidates = _first_unique(
            preference_order, proposal_sequences, prefilter_count
        )
    else:
        candidates = _first_unique(
            draw_order, proposal_sequences, len(set(proposal_sequences))
        )
    if ranker == "random":
        selected = candidates[rng.permutation(len(candidates))[:LIBRARY_SIZE]]
    else:
        selected = candidates[
            np.lexsort((candidates, -association_scores[candidates]))
        ][:LIBRARY_SIZE]

    chosen = tuple(proposal_sequences[int(index)] for index in selected)
    if len(chosen) != LIBRARY_SIZE or len(set(chosen)) != LIBRARY_SIZE:
        raise AssertionError("the final library must contain exactly 128 distinct sequences")
    alphabet = np.asarray(list(AMINO_ACIDS))
    return Design(
        sequences=chosen,
        association_scores=association_scores[selected],
        parent="".join(alphabet[parent_codes]),
        proposal_unique_count=len(set(proposal_sequences)),
    )
