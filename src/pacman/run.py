from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

from pacman.data import (
    LANDSCAPE_PATHS,
    TASK_PROTEIN,
    TASKS,
    load_pool_for_construction,
    read_table,
)
from pacman.method import (
    LIBRARY_SIZE,
    METHOD,
    PREFILTER_COUNT,
    PROPOSAL_COUNT,
    SEED,
    SUBSTITUTIONS,
    ParentSource,
    Prefilter,
    Ranker,
    Sampling,
    SubstitutionWeights,
    design_library,
)
from pacman.metrics import evaluate_metrics
from pacman.oracle import CnnOracle

ROOT = Path(__file__).resolve().parents[2]
CLEAN_PARTS = (
    "main",
    "controls",
    "proposal_count",
    "substitutions",
    "landscapes",
    "benchmarks",
    "figures",
    "tables",
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def warn_about_overwrites(paths: tuple[Path, ...]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        print(
            f"Warning: existing files will be overwritten: {', '.join(existing)}",
            file=sys.stderr,
        )


def run_pacman(
    *,
    task: str,
    proposal_count: int,
    prefilter_count: int,
    seed: int,
    substitutions: tuple[int, ...],
    substitution_weights: SubstitutionWeights,
    output_dir: Path,
    parent_source: ParentSource,
    sampling: Sampling,
    prefilter: Prefilter,
    ranker: Ranker,
) -> None:
    library_path = output_dir / "library.csv"
    scored_library_path = output_dir / "scored_library.csv"
    metrics_path = output_dir / "metrics.csv"
    warn_about_overwrites((library_path, scored_library_path, metrics_path))

    pool, _ = load_pool_for_construction(ROOT, task)
    design = design_library(
        tuple(pool["sequence"]),
        pool["score"].to_numpy(dtype=float),
        proposal_count=proposal_count,
        prefilter_count=prefilter_count,
        seed=seed,
        substitutions=substitutions,
        substitution_weights=substitution_weights,
        parent_source=parent_source,
        sampling=sampling,
        prefilter=prefilter,
        ranker=ranker,
    )
    settings = {
        "method": METHOD,
        "task": task,
        "proposal_count": proposal_count,
        "prefilter_count": prefilter_count,
        "seed": seed,
        "substitutions": (
            ",".join(map(str, substitutions)) if sampling == "local" else "independent"
        ),
        "substitution_weights": (
            substitution_weights if sampling == "local" else "independent"
        ),
        "parent_source": parent_source,
        "sampling": sampling,
        "prefilter": prefilter,
        "ranker": ranker,
    }
    library = pd.DataFrame(
        {
            **settings,
            "parent_sequence": design.parent,
            "proposal_unique_count": design.proposal_unique_count,
            "rank": range(1, LIBRARY_SIZE + 1),
            "sequence": design.sequences,
            "association_score": design.association_scores,
        }
    )
    library_path.parent.mkdir(parents=True, exist_ok=True)
    library.to_csv(library_path, index=False)

    protein = TASK_PROTEIN[task]
    landscape = read_table(ROOT / LANDSCAPE_PATHS[protein])
    bounds = (float(landscape["score"].min()), float(landscape["score"].max()))
    scores = CnnOracle(ROOT, protein, bounds).score(design.sequences)
    scored_library_path.parent.mkdir(parents=True, exist_ok=True)
    library.assign(oracle_score=scores).to_csv(scored_library_path, index=False)
    metrics = evaluate_metrics(design.sequences, scores, tuple(pool["sequence"]))
    pd.DataFrame(
        [{**settings, "proposal_unique_count": design.proposal_unique_count, **metrics}]
    ).to_csv(metrics_path, index=False)
    print(f"Wrote {output_dir}")


def run_landscape(*, protein: str, output: Path) -> None:
    warn_about_overwrites((output,))
    raw = read_table(ROOT / LANDSCAPE_PATHS[protein])
    low, high = float(raw["score"].min()), float(raw["score"].max())
    table = raw.groupby("sequence", as_index=False, sort=False)["score"].median()
    sequences = tuple(table["sequence"])
    result = pd.DataFrame(
        {
            "protein": protein,
            "sequence": sequences,
            "measured_fitness": (table["score"] - low) / (high - low),
            "oracle_fitness": CnnOracle(ROOT, protein, (low, high)).score(sequences),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Wrote {output}")


def clean_outputs(output_dir: Path, parts: tuple[str, ...]) -> None:
    output_dir = output_dir.resolve()
    if output_dir == ROOT or not output_dir.is_relative_to(ROOT):
        raise ValueError("clean only accepts an output directory inside this package")
    if "all" in parts and len(parts) != 1:
        raise ValueError("all cannot be combined with another clean target")

    targets = (
        (output_dir,)
        if parts == ("all",)
        else tuple(output_dir / part for part in parts)
    )
    removed = False
    for target in targets:
        if not target.exists():
            continue
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        print(f"Removed {target}")
        removed = True
    if not removed:
        print("Nothing to remove")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m pacman.run",
        description="Run one PACMAN experiment cell.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    pacman = commands.add_parser(
        "pacman", help="construct and score one PACMAN library"
    )
    pacman.add_argument("--task", required=True, choices=TASKS)
    pacman.add_argument("--proposal-count", type=positive_int, default=PROPOSAL_COUNT)
    pacman.add_argument("--prefilter-count", type=positive_int, default=PREFILTER_COUNT)
    pacman.add_argument("--seed", type=nonnegative_int, default=SEED)
    pacman.add_argument(
        "--substitutions",
        nargs="+",
        type=positive_int,
        default=SUBSTITUTIONS,
        metavar="K",
    )
    pacman.add_argument(
        "--substitution-weights",
        choices=("geometric", "uniform"),
        default="geometric",
    )
    pacman.add_argument("--output-dir", type=Path)
    pacman.add_argument(
        "--parent-source", choices=("consensus", "best"), default="consensus"
    )
    pacman.add_argument("--sampling", choices=("local", "independent"), default="local")
    pacman.add_argument("--prefilter", choices=("marginal", "none"), default="marginal")
    pacman.add_argument(
        "--ranker", choices=("association", "random"), default="association"
    )

    landscape = commands.add_parser(
        "landscape", help="score one exact-identity-median measured landscape"
    )
    landscape.add_argument("--protein", required=True, choices=("GFP", "AAV"))
    landscape.add_argument("--output", required=True, type=Path)

    clean = commands.add_parser("clean", help="remove generated output")
    clean.add_argument("parts", nargs="+", choices=("all", *CLEAN_PARTS))
    clean.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    arguments = parser.parse_args(argv)
    if arguments.command == "pacman":
        arguments.substitutions = tuple(arguments.substitutions)
        if tuple(sorted(set(arguments.substitutions))) != arguments.substitutions:
            parser.error("--substitutions must be unique and increasing")
        if (
            arguments.sampling == "independent"
            and arguments.substitutions != SUBSTITUTIONS
        ):
            parser.error("--substitutions only applies to local sampling")
        if (
            arguments.sampling == "independent"
            and arguments.substitution_weights != "geometric"
        ):
            parser.error("--substitution-weights only applies to local sampling")
        if arguments.output_dir is None:
            arguments.output_dir = ROOT / "outputs" / "main" / arguments.task
    return arguments


def main() -> None:
    arguments = parse_args()
    if arguments.command == "clean":
        try:
            clean_outputs(arguments.output_dir, tuple(arguments.parts))
        except ValueError as error:
            raise SystemExit(str(error)) from error
        return
    if arguments.command == "landscape":
        run_landscape(protein=arguments.protein, output=arguments.output)
        return
    run_pacman(
        task=arguments.task,
        proposal_count=arguments.proposal_count,
        prefilter_count=arguments.prefilter_count,
        seed=arguments.seed,
        substitutions=arguments.substitutions,
        substitution_weights=arguments.substitution_weights,
        output_dir=arguments.output_dir,
        parent_source=arguments.parent_source,
        sampling=arguments.sampling,
        prefilter=arguments.prefilter,
        ranker=arguments.ranker,
    )


if __name__ == "__main__":
    main()
