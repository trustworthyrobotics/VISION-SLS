"""Style and options that the figure scripts share."""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

PAPER_STYLE: dict[str, Any] = {"text.usetex": True, "font.family": "serif", "figure.dpi": 300}  # needs LaTeX


def use_paper_style(**sizes: float) -> None:
    """Draw as in the paper from now on.

    :param sizes: of the text, with an underscore for the point in the name: axes_labelsize=20
    """
    from matplotlib import pyplot as plt

    plt.rcParams.update({**PAPER_STYLE, **{name.replace("_", ".", 1): size for name, size in sizes.items()}})


def parser_for(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--results", type=Path, default=Path("."), metavar="FOLDER",
                        help="the --output of the runs, where the figure goes too; default: this folder")
    parser.add_argument("--pdf", action="store_true", help="save each figure as PDF too, for a paper")
    return parser


def save(figure: Any, path: str | Path, pdf: bool = False, **options: Any) -> None:
    """Save as path, a .png, and with pdf next to it as .pdf. The options are those of savefig."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for file in (path, path.with_suffix(".pdf"))[:2 if pdf else 1]:
        figure.savefig(file, **options)


def letter(ax: Any, name: str, x: float, y: float, color: str = "black", size: float = 40) -> None:
    """The letter of a panel, such as (a), with its top left corner at a position in the axes from 0 to 1."""
    from matplotlib import pyplot as plt

    text = rf"\textbf{{({name})}}" if plt.rcParams["text.usetex"] else f"({name})"
    ax.text(x, y, text, transform=ax.transAxes, fontsize=size, color=color, va="top", ha="left")


def add_time(figure: Any) -> None:
    """The date and time at the bottom right."""
    figure.text(0.99, 0.01, f"Generated on: {datetime.now():%Y-%m-%d %H:%M:%S}", ha="right", fontsize=8)
