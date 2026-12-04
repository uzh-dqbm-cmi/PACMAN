from __future__ import annotations

from ._common import GGS, performance_table, table_parser, write

OUTPUT_NAME = "table3_calibration_baselines.tex"
CALIBRATION_BASELINES = [
    (
        "GFN-AL†",
        (
            (0.09, "25.10", "213.0"),
            (0.10, "23.60", "214.0"),
            (0.20, "9.60", "19.4"),
            (0.10, "11.60", "19.6"),
        ),
    ),
    (
        "CbAS†",
        (
            (0.14, "9.70", "7.2"),
            (0.18, "9.60", "7.8"),
            (0.43, "12.70", "7.2"),
            (0.36, "14.40", "8.6"),
        ),
    ),
    (
        "AdaLead†",
        (
            (0.56, "3.50", "2.0"),
            (0.18, "5.60", "2.8"),
            (0.46, "8.50", "2.8"),
            (0.40, "8.53", "3.4"),
        ),
    ),
    (
        "BOqei†",
        (
            (0.20, "19.30", "0.0"),
            (0.00, "94.60", "54.1"),
            (0.38, "15.22", "0.0"),
            (0.32, "17.90", "0.0"),
        ),
    ),
    (
        "CoMS†",
        (
            (0.00, "133.00", "192.0"),
            (0.00, "144.00", "201.0"),
            (0.37, "10.10", "8.2"),
            (0.26, "10.70", "10.0"),
        ),
    ),
    (
        "PEX†",
        (
            (0.47, "3.00", "1.4"),
            (0.00, "3.00", "1.3"),
            (0.40, "2.80", "1.4"),
            (0.30, "2.80", "1.3"),
        ),
    ),
    (
        "GWG†",
        (
            (0.10, "33.00", "12.8"),
            (0.00, "4.20", "7.6"),
            (0.43, "6.60", "7.7"),
            (0.33, "12.00", "12.2"),
        ),
    ),
]


def build() -> str:
    return performance_table(
        [*CALIBRATION_BASELINES, GGS],
        placement="H",
        caption="\\textbf{Calibration baselines.} Methods available when the tasks were introduced, whose failure to recover higher-fitness proteins set the Range and Gap of the medium and hard splits. Values are as reported in \\citet{caceresarroyo2026repurposing}; $F$, $D$ and $N$ are fitness, diversity and novelty as defined there.",
        label="tab:baselines",
        rules_after=("GWG†",),
    )


def main() -> None:
    arguments = table_parser(
        "Render the calibration-baseline table.", OUTPUT_NAME
    ).parse_args()
    write(build(), arguments.output)


if __name__ == "__main__":
    main()
