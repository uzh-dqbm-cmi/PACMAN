from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
TASKS = ("gfp_medium", "gfp_hard", "aav_medium", "aav_hard")
TASK_PROTEIN = {task: task.split("_", 1)[0].upper() for task in TASKS}
GAPS = {"gfp_medium": 6, "gfp_hard": 7, "aav_medium": 6, "aav_hard": 7}
PERCENTILE_BANDS = {
    "gfp_medium": "20th--40th",
    "gfp_hard": "<30th",
    "aav_medium": "20th--40th",
    "aav_hard": "<30th",
}
POOL_PATHS = {task: Path("data/pools") / task / "base_seqs.csv" for task in TASKS}
LANDSCAPE_PATHS = {
    protein: Path("data/landscapes") / protein / "ground_truth.csv"
    for protein in ("GFP", "AAV")
}
PARENTS = {
    "GFP": (
        "SKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLSYGVQCFSRYPDHMKQHDFFKSAMPE"
        "GYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLAD"
        "HYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"
    ),
    "AAV": "DEEEIRTTNPVATEQYGSVSTNLQRGNR",
}


@dataclass(frozen=True)
class Geometry:
    sequences: tuple[str, ...]
    protein: str
    indices: np.ndarray
    hamming_to_parent: np.ndarray
    parent_index: np.ndarray

    @property
    def length(self) -> int:
        return int(self.indices.shape[1])

    @property
    def mutated(self) -> np.ndarray:
        return self.indices != self.parent_index


@dataclass(frozen=True)
class Population:
    name: str
    protein: str
    sequences: tuple[str, ...]
    raw_fitness: np.ndarray
    fitness: np.ndarray
    codes: np.ndarray
    indices: np.ndarray
    hamming_to_parent: np.ndarray
    parent_index: np.ndarray

    @property
    def length(self) -> int:
        return int(self.codes.shape[1])

    @property
    def mutated(self) -> np.ndarray:
        return self.indices != self.parent_index


@dataclass(frozen=True)
class Inputs:
    training_sets: dict[str, Population]
    landscapes: dict[str, Population]
    raw_tables: dict[str, pd.DataFrame]
    bounds: dict[str, tuple[float, float]]


def read_table(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    sequences = raw["sequence"].astype(str)
    return raw.assign(sequence=sequences)


def encode_indices(sequences: tuple[str, ...]) -> np.ndarray:
    residue_index = {residue: index for index, residue in enumerate(AMINO_ACIDS)}
    length = len(sequences[0])
    return np.fromiter(
        (residue_index[residue] for sequence in sequences for residue in sequence),
        dtype=np.int16,
        count=len(sequences) * length,
    ).reshape(len(sequences), length)


def hamming_to_parent(sequences: tuple[str, ...], protein: str) -> np.ndarray:
    """Count aligned substitutions from the assay parent for each sequence."""
    parent = np.frombuffer(PARENTS[protein].encode("ascii"), dtype=np.uint8)
    encoded = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8).reshape(
        len(sequences), len(parent)
    )
    return (encoded != parent).sum(axis=1).astype(np.int16)


def geometry(sequences: tuple[str, ...], protein: str) -> Geometry:
    """Represent aligned sequences by their mutations from the assay parent."""
    parent_index = np.array(
        [AMINO_ACIDS.index(residue) for residue in PARENTS[protein]], dtype=np.int16
    )
    return Geometry(
        sequences=sequences,
        protein=protein,
        indices=encode_indices(sequences),
        hamming_to_parent=hamming_to_parent(sequences, protein),
        parent_index=parent_index,
    )


def population(
    name: str,
    protein: str,
    table: pd.DataFrame,
    bounds: tuple[float, float],
) -> Population:
    sequences = tuple(table["sequence"].astype(str))
    raw_fitness = table["score"].to_numpy(dtype=np.float64)
    low, high = bounds
    sequence_geometry = geometry(sequences, protein)
    codes = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8).reshape(
        len(sequences), len(sequences[0])
    )
    return Population(
        name=name,
        protein=protein,
        sequences=sequences,
        raw_fitness=raw_fitness,
        fitness=(raw_fitness - low) / (high - low),
        codes=codes,
        indices=sequence_geometry.indices,
        hamming_to_parent=sequence_geometry.hamming_to_parent,
        parent_index=sequence_geometry.parent_index,
    )


def load_inputs(root: Path, dedup: bool = False) -> Inputs:
    raw_tables: dict[str, pd.DataFrame] = {}
    bounds: dict[str, tuple[float, float]] = {}
    landscapes: dict[str, Population] = {}
    for protein, relative in LANDSCAPE_PATHS.items():
        raw = read_table(root / relative)
        raw_tables[f"{protein}_landscape"] = raw
        bounds[protein] = (float(raw["score"].min()), float(raw["score"].max()))
        # --dedup collapses repeated measurements of a sequence to their median, so the landscape is
        # one row per variant. The starting pools are always read as the benchmark supplies them.
        table = raw.groupby("sequence", as_index=False, sort=False)["score"].median() if dedup else raw
        landscapes[protein] = population(f"{protein} landscape", protein, table, bounds[protein])

    training_sets: dict[str, Population] = {}
    for task, relative in POOL_PATHS.items():
        raw = read_table(root / relative)
        raw_tables[task] = raw
        protein_name = TASK_PROTEIN[task]
        training_sets[task] = population(task, protein_name, raw, bounds[protein_name])
    return Inputs(
        training_sets=training_sets,
        landscapes=landscapes,
        raw_tables=raw_tables,
        bounds=bounds,
    )


def load_pool_for_construction(root: Path, task: str) -> tuple[pd.DataFrame, int]:
    raw = read_table(root / POOL_PATHS[task])
    return raw, len(raw)
