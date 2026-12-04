from ..data import load_inputs
from ._common import ROOT, figure_parser, load_main_geometry
from ._fitness_vs_position import build


OUTPUT_NAME = "appendix_figure7_fitness_vs_position_gfp.pdf"


def main() -> None:
    arguments = figure_parser("Render GFP fitness by position.", OUTPUT_NAME).parse_args()
    libraries = {
        task: load_main_geometry(arguments.results_dir, task)
        for task in ("gfp_medium", "gfp_hard")
    }
    build("GFP", load_inputs(ROOT, dedup=True), libraries, arguments.output)


if __name__ == "__main__":
    main()
