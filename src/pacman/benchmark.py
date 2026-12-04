from __future__ import annotations

import argparse
from pathlib import Path

from .data import TASKS, load_pool_for_construction
from .method import design_library

ROOT = Path(__file__).resolve().parents[2]


def construct(task: str) -> None:
    pool, _ = load_pool_for_construction(ROOT, task)
    design = design_library(
        tuple(pool["sequence"]), pool["score"].to_numpy(dtype=float)
    )
    print(f"Constructed {task}: {len(design.sequences)} distinct sequences")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construct one default PACMAN library without scoring it."
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    construct(parser.parse_args().task)


if __name__ == "__main__":
    main()
