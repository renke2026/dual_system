"""Plot decision agreement and calls for compound operating notices."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from branch_replay import read_json

ROOT = Path(__file__).resolve().parent


def main():
    data = read_json(ROOT / "matched_notices/summary.json")["formats"]["compound"]
    size = data["notices"]
    policy = ("rule", "qwen", "selective")
    labels = ("Rule parser", "Qwen for every notice", "Selective Qwen")
    colors = ("#677787", "#839DAF", "#136B99")
    calls = (0, size, data["selective_calls"])
    matches = tuple(data["policy"][key]["matches_typed_action"] for key in policy)
    settings = {
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#26333B", "axes.labelcolor": "#26333B", "text.color": "#26333B",
        "axes.linewidth": 0.6, "axes.titlesize": 8.3, "axes.titleweight": "bold",
        "pdf.fonttype": 42, "savefig.dpi": 600,
    }
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 2, figsize=(6.22, 2.25), sharey=True,
                                 gridspec_kw={"width_ratios": (1.07, 1)})
        fig.subplots_adjust(left=0.245, right=0.966, bottom=0.25, top=0.81, wspace=0.30)
        y = np.arange(len(policy))
        for axis, values, title, xlabel in zip(axes, (matches, calls),
                                               ("a   Station choice agreement", "b   Inference workload"),
                                               ("Matches to structured SC-MNL", "Qwen requests")):
            axis.barh(y, values, height=.43, color=colors, lw=0)
            axis.set_title(title, loc="left", pad=8)
            axis.set(xlabel=xlabel, xlim=(0, size + 17), xticks=(0, 30, 60, 90, size))
            axis.set_yticks(y, labels)
            axis.tick_params(axis="y", length=0, pad=5)
            axis.tick_params(axis="x", length=2.7)
            axis.grid(axis="x", color="#DEE6EC", lw=.55)
            axis.set_axisbelow(True)
            for i, value in enumerate(values):
                axis.text(value + 2.0, i, str(value), va="center", ha="left", color=colors[i], fontweight="bold")
        axes[0].invert_yaxis()
        axes[0].axvline(size, color="#A7B6C2", ls=(0, (2, 2)), lw=.72, zorder=0)
        out = ROOT / "figures/Figure_6_notice_decisions"
        fig.savefig(out.with_suffix(".pdf"))
        fig.savefig(out.with_suffix(".png"))
        plt.close(fig)


if __name__ == "__main__":
    main()
