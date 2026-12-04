from __future__ import annotations

import matplotlib as mpl


MEDIUM = "#0072B2"
HARD = "#E69F00"
LANDSCAPE = "0.45"
HIGHLIGHT = "#CC79A7"
COUNT = "#0072B2"
COUNT_FILL = "#D9E8F1"
BAR_FILL = "#DCDCDC"
LEVEL_COLOUR = {"medium": MEDIUM, "hard": HARD}
LEVEL_MARKER = {"medium": "o", "hard": "^"}


TEXT_WIDTH = 6.5  # printed width of a figure included at the full line width
BASE_TEXT = {
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.0,
}


def for_width(width: float, fraction: float = 1.0) -> dict:
    """Text sizes for a canvas `width` inches wide so it prints at the same size as every other figure.

    A 12-inch canvas is shrunk to about half when included at the text width, so its type has to start
    proportionally larger to land on the page at the size a 6.5-inch canvas gives for free.
    """
    factor = width / (TEXT_WIDTH * fraction)
    return {key: value * factor for key, value in BASE_TEXT.items()}


def apply() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": BASE_TEXT["font.size"],
            "axes.titlesize": BASE_TEXT["axes.titlesize"],
            "axes.labelsize": BASE_TEXT["axes.labelsize"],
            "xtick.labelsize": BASE_TEXT["xtick.labelsize"],
            "ytick.labelsize": BASE_TEXT["ytick.labelsize"],
            "legend.fontsize": BASE_TEXT["legend.fontsize"],
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "lines.linewidth": 1.2,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.columnspacing": 1.2,
            "figure.dpi": 200,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
