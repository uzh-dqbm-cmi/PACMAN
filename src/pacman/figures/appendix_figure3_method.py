import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

from ._common import ROOT, figure_parser, warn_overwrite


OUTPUT_NAME = "appendix_figure3_method.pdf"


def build(source: Path, output: Path) -> Path:
    warn_overwrite(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary_dir:
        temporary_dir = Path(temporary_dir)
        rendered_pdf = temporary_dir / "method.pdf"
        outlined_svg = temporary_dir / "method.svg"
        outlined_drawio = temporary_dir / "method.drawio"

        subprocess.run(
            [
                "drawio",
                "--export",
                "--crop",
                "--format",
                "pdf",
                "--output",
                str(rendered_pdf),
                str(source),
            ],
            check=True,
        )
        subprocess.run(
            ["pdftocairo", "-svg", str(rendered_pdf), str(outlined_svg)],
            check=True,
        )

        svg = outlined_svg.read_text()
        svg_root = ET.fromstring(svg)
        width = float(svg_root.attrib["width"].removesuffix("pt")) / 0.72
        height = float(svg_root.attrib["height"].removesuffix("pt")) / 0.72
        image = "data:image/svg+xml," + quote(svg, safe="")
        outlined_drawio.write_text(
            f'<mxfile><diagram name="Page-1"><mxGraphModel page="1" '
            f'pageScale="1" pageWidth="{width}" pageHeight="{height}"><root>'
            '<mxCell id="0"/><mxCell id="1" parent="0"/>'
            f'<mxCell id="2" value="" style="shape=image;imageAspect=0;'
            f'aspect=fixed;image={image};" vertex="1" parent="1">'
            f'<mxGeometry x="0" y="0" width="{width}" height="{height}" '
            'as="geometry"/></mxCell></root></mxGraphModel></diagram></mxfile>'
        )
        subprocess.run(
            [
                "drawio",
                "--export",
                "--format",
                "pdf",
                "--output",
                str(output),
                str(outlined_drawio),
            ],
            check=True,
        )
    print(f"Wrote {output}")
    return output


def main() -> None:
    parser = figure_parser("Export the editable method figure.", OUTPUT_NAME, results=False)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "figures" / "appendix_figure3_method.drawio",
    )
    arguments = parser.parse_args()
    build(arguments.source, arguments.output)


if __name__ == "__main__":
    main()
