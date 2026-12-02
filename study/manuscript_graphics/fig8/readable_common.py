"""Drawing and export helpers shared by the manuscript-width previews."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT = Path(r"D:\dual-system1120")
DATA = ROOT / "table5_320_candidate01"
CAPTION_FONT = ROOT / "dual-system-返修-稿子/tmp/word_fidelity_20261120/fonts/ttf/sfss0800-7.970.ttf"
sys.path.insert(0, str(Path.home() / ".codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

INK = "#1B252D"
MUTED = "#46545E"
TYPE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.0,
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.0,
    "axes.labelpad": 2.7,
    "axes.linewidth": 0.63,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.7,
    "ytick.major.size": 2.7,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "legend.fontsize": 7.0,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
}


def dimensions(stage, number):
    figures = json.loads((stage / "inventory.json").read_text(encoding="utf-8"))
    return next(fig for fig in figures if fig["figure"] == number)


def start(height, *, stage, number):
    width = dimensions(stage, number)["width_pt"]
    mpl.rcParams.update(TYPE)
    points_per_inch = 72
    return plt.figure(figsize=(width / points_per_inch, height / points_per_inch), dpi=points_per_inch)


def axes_at(figure, x, y, w, h):
    width, height = (value * 72 for value in figure.get_size_inches())
    return figure.add_axes((x / width, y / height, w / width, h / height))


def figure_text(figure, x, y, content, **kwargs):
    width, height = (value * 72 for value in figure.get_size_inches())
    return figure.text(x / width, y / height, content, **kwargs)


def subcaption(figure, x, y, label):
    marker, wording = label.split(" ", 1)
    marker_font = FontProperties(fname=CAPTION_FONT, size=7.9701)
    wording_font = FontProperties(fname=CAPTION_FONT, size=7.0)
    rend = figure.canvas.get_renderer()
    a = rend.get_text_width_height_descent(marker, marker_font, ismath=False)[0]
    b = rend.get_text_width_height_descent(wording, wording_font, ismath=False)[0]
    gap = 2.45
    start_x = x - (a + gap + b) / 2
    figure_text(figure, start_x, y, marker, fontproperties=marker_font, va="baseline", color="black")
    figure_text(figure, start_x + a + gap, y, wording, fontproperties=wording_font, va="baseline", color="black")


def legend_at(figure, x, y, handles, *, size=7.0, ncols=None, **kwargs):
    width, height = (v * 72 for v in figure.get_size_inches())
    settings = dict(handlelength=1.9, handletextpad=.55, columnspacing=1.20)
    settings.update(kwargs)
    return figure.legend(handles=handles, loc="center", bbox_to_anchor=(x / width, y / height),
                         ncols=ncols or len(handles), fontsize=size, borderaxespad=0,
                         borderpad=0, frameon=False, **settings)


def export(figure, axes, stage, number, *, row_groups, inset_axes=()):
    prefix = stage / f"Figure_{number}"
    layout = require_matplotlib_panel_alignment(
        figure, axes=axes, panel_ids=list("abcd")[:len(axes)], row_groups=row_groups,
        strict=True, json_out=prefix.with_suffix(".alignment.json"),
    )
    if inset_axes:
        require_matplotlib_panel_alignment(figure, axes=inset_axes, panel_ids=["inset a", "inset b"],
                                           row_groups=[["inset a", "inset b"]], strict=True)
    figure.savefig(prefix.with_suffix(".pdf"))
    figure.savefig(prefix.with_suffix(".svg"))
    figure.savefig(prefix.with_suffix(".png"), dpi=600)
    plt.close(figure)
    print(f"Figure {number}: alignment {layout['verdict']}, generated {prefix.name}")


def get_stage():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path)
    return parser.parse_args().stage
