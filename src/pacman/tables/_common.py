from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..method import METHOD

ROOT = Path(__file__).resolve().parents[3]
GGS = (
    "GGS‡",
    (
        (0.76, "3.70", "5.0"),
        (0.74, "3.60", "8.0"),
        (0.51, "4.00", "5.4"),
        (0.60, "4.50", "7.0"),
    ),
)


def table_parser(
    description: str, output_name: str, *, results: bool = False
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    if results:
        parser.add_argument("--results-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "tables" / output_name,
    )
    return parser


def write(latex: str, output: Path) -> Path:
    if output.exists():
        print(f"Warning: existing file will be overwritten: {output}", file=sys.stderr)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(latex)
    print(f"Wrote {output}")
    return output


def _format_fitness(
    value: float,
    column: int,
    ranks: list[tuple[float, float]],
    *,
    ranked: bool = True,
) -> str:
    shown = f"{value:.2f}"
    if not ranked:
        return shown
    rounded = round(value, 2)
    best, second = ranks[column]
    if rounded == best:
        return f"\\textbf{{{shown}}}"
    if rounded == second:
        return f"\\underline{{{shown}}}"
    return shown


def _latex_name(name: str) -> str:
    return (
        name.replace("†", "$^{\\dagger}$")
        .replace("‡", "$^{\\ddagger}$")
        .replace("*", "$^{*}$")
    )


def performance_table(
    rows: list[tuple[str, tuple[tuple[float, str, str], ...]]],
    *,
    placement: str,
    caption: str,
    label: str,
    ranks: list[tuple[float, float]] | None = None,
    rules_after: tuple[str, ...] = (),
) -> str:
    latex = [
        f"\\begin{{table}}[{placement}]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l|*{4}{rrr|}}",
        "\\cmidrule{2-13}",
        "& \\multicolumn{6}{c|}{GFP} & \\multicolumn{6}{c|}{AAV} \\\\",
        "\\cmidrule{2-13}",
        "& \\multicolumn{3}{c|}{Medium} & \\multicolumn{3}{c|}{Hard} & \\multicolumn{3}{c|}{Medium} & \\multicolumn{3}{c|}{Hard} \\\\",
        "& \\multicolumn{1}{c}{$F\\uparrow$} & \\multicolumn{1}{c}{$D$} & \\multicolumn{1}{c|}{$N$} & \\multicolumn{1}{c}{$F\\uparrow$} & \\multicolumn{1}{c}{$D$} & \\multicolumn{1}{c|}{$N$} & \\multicolumn{1}{c}{$F\\uparrow$} & \\multicolumn{1}{c}{$D$} & \\multicolumn{1}{c|}{$N$} & \\multicolumn{1}{c}{$F\\uparrow$} & \\multicolumn{1}{c}{$D$} & \\multicolumn{1}{c|}{$N$} \\\\",
        "\\midrule",
    ]
    for name, cells in rows:
        if name.endswith("†"):
            latex.append("\\rowcolor{blue!8}")
        elif name.endswith("‡"):
            latex.append("\\rowcolor{orange!14}")
        elif name == "Recovered Parent":
            latex.append("\\rowcolor{gray!15}")
        elif name.startswith(METHOD):
            latex.append("\\rowcolor{green!12}")
        rendered = [
            " & ".join(
                (
                    _format_fitness(
                        cell[0],
                        column,
                        ranks,
                        ranked=name != "Recovered Parent" and ranks is not None,
                    )
                    if ranks is not None
                    else f"{cell[0]:.2f}",
                    cell[1],
                    cell[2],
                )
            )
            for column, cell in enumerate(cells)
        ]
        latex.append(f"{_latex_name(name)} & " + " & ".join(rendered) + " \\\\")
        if name in rules_after:
            latex.append("\\midrule")
    latex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(latex)
