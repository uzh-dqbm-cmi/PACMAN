from __future__ import annotations

from ..data import GAPS, PERCENTILE_BANDS, TASKS, Inputs, load_inputs
from ._common import ROOT, table_parser, write

OUTPUT_NAME = "table2_task_composition.tex"
TASK_LABELS = {
    "gfp_medium": "GFP medium",
    "gfp_hard": "GFP hard",
    "aav_medium": "AAV medium",
    "aav_hard": "AAV hard",
}


def build(inputs: Inputs) -> str:
    rows: list[tuple[str, int, int, str, str, int]] = []
    for task in TASKS:
        training_set = inputs.training_sets[task]
        parent_distance = int(training_set.hamming_to_parent.min())
        rows.append(
            (
                TASK_LABELS[task],
                len(inputs.raw_tables[task]),
                len(set(training_set.sequences)),
                PERCENTILE_BANDS[task],
                str(GAPS[task]),
                parent_distance,
            )
        )
    for protein in ("GFP", "AAV"):
        rows.append(
            (
                f"{protein} landscape",
                len(inputs.raw_tables[f"{protein}_landscape"]),
                len(inputs.landscapes[protein].sequences),
                "---",
                "---",
                0,
            )
        )
    latex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Composition of the four tasks. The gap is the published minimum distance to the measured top 1\\% of sequences; parent distance is the smallest number of substitutions between a starting-pool sequence and the parent. Starting-pool rows are used as supplied. Repeated landscape measurements are aggregated by exact sequence using their median score for analysis.}",
        "\\small",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "& rows & unique & percentile band & gap & parent distance \\\\",
        "\\midrule",
    ]
    for name, count, unique, band, gap, parent in rows:
        latex_band = "$<$30th" if band == "<30th" else band
        latex.append(
            f"{name} & {count:,} & {unique:,} & {latex_band} & {gap} & {parent} \\\\".replace(
                ",", "{,}"
            )
        )
    latex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(latex)


def main() -> None:
    arguments = table_parser(
        "Render the task-composition table.", OUTPUT_NAME
    ).parse_args()
    write(build(load_inputs(ROOT, dedup=True)), arguments.output)


if __name__ == "__main__":
    main()
