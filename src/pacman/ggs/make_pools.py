from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from ..data import LANDSCAPE_PATHS, POOL_PATHS, TASKS, TASK_PROTEIN
from .data.sequence_dataset import SequenceDataset
from .ggs import ALPHABET


ROOT = Path(__file__).resolve().parents[3]
SETTINGS = {
    "medium": ((0.2, 0.4), 6),
    "hard": ((0.0, 0.3), 7),
}


def make_pool(task: str, output: Path) -> Path:
    if output.exists():
        print(f"Warning: existing file will be overwritten: {output}", file=sys.stderr)
    protein = TASK_PROTEIN[task]
    difficulty = task.rsplit("_", 1)[1]
    percentiles, minimum_distance = SETTINGS[difficulty]

    with tempfile.TemporaryDirectory() as temporary_dir:
        dataset = SequenceDataset(
            csv_path=str(ROOT / LANDSCAPE_PATHS[protein]),
            task_dir=temporary_dir,
            filter_percentile=percentiles,
            min_mutant_dist=minimum_distance,
            top_quantile=0.99,
            alphabet=ALPHABET,
            smoothing_params="unsmoothed",
            nbhd_params="",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dataset._write_path, output)

    print(f"Wrote {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recreate one GGS starting pool from its measured landscape."
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    output = arguments.output or ROOT / POOL_PATHS[arguments.task]
    make_pool(arguments.task, output)


if __name__ == "__main__":
    main()
