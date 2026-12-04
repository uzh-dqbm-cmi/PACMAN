from __future__ import annotations

import numpy as np
from Levenshtein import distance


def evaluate_metrics(
    candidates: tuple[str, ...],
    oracle_scores: np.ndarray,
    starting_pool: tuple[str, ...],
) -> dict[str, float | int]:
    scores = np.asarray(oracle_scores, dtype=float)
    pairwise = [
        distance(candidates[i], candidates[j])
        for i in range(len(candidates))
        for j in range(i + 1, len(candidates))
    ]
    nearest = [
        min(distance(sequence, pool_sequence) for pool_sequence in starting_pool)
        for sequence in candidates
    ]
    # Match the released GGS evaluator, which computes mean diversity despite Appendix B.2 saying median:
    # https://github.com/kirjner/GGS/blob/033c543c44aa76655e4868bb71e5713c962401ea/ggs/evaluate.py#L31-L41
    return {
        "fitness": float(np.median(scores)),
        "diversity": float(np.mean(pairwise)) if pairwise else 0.0,
        "novelty": float(np.median(nearest)) if nearest else float("nan"),
        "candidate_count": len(candidates),
        "unique_candidate_count": len(candidates),
    }
