from __future__ import annotations

from ..data import TASKS
from ..method import LIBRARY_SIZE
from ..paper_numbers import load_candidate_measurements
from ._common import ROOT, table_parser, write

OUTPUT_NAME = "table4_measured_candidates.tex"


def build(measurements: dict[str, dict[str, float | int]]) -> str:
    rows = []
    for task in TASKS:
        protein, difficulty = task.split("_", 1)
        row = measurements[task]
        rows.append(
            f"    {protein.upper()} {difficulty} & {row['count']}/{LIBRARY_SIZE} "
            f"& {row['percent']:.1f}\\% & {row['measured_median']:.4f} "
            f"& {row['oracle_median']:.4f} "
            f"& ${row['measured_median_minus_oracle_median']:+.4f}$ \\\\"
        )
    return "\n".join(
        [
            r"\begin{table}[H]",
            r"  \centering",
            (
                r"  \caption{\textbf{Experimental measurements for PACMAN candidates.} "
                f"We matched the {LIBRARY_SIZE} distinct candidates in each PACMAN library to the measured landscape. "
                r"Measured and oracle columns report median normalized fitness over the matched candidates only. "
                r"$\Delta$ is the measured median minus the oracle median.}"
            ),
            r"  \label{tab:measured-candidates}",
            r"  \small",
            r"  \begin{tabular}{@{}lrrrrr@{}}",
            r"    \toprule",
            r"    & matched & coverage & measured & oracle & $\Delta$ \\",
            r"    \midrule",
            *rows,
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def main() -> None:
    arguments = table_parser(
        "Render experimental measurements for PACMAN candidates.",
        OUTPUT_NAME,
        results=True,
    ).parse_args()
    write(
        build(load_candidate_measurements(ROOT, arguments.results_dir)),
        arguments.output,
    )


if __name__ == "__main__":
    main()
