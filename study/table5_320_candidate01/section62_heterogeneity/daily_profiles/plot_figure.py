"""Draw Fig. 9 from the two source-data tables, using a shared preference key."""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


HERE = Path(__file__).resolve().parent
AUDIT = Path.home() / ".codex/skills/nature-figure/scripts"
INK, MUTED, GRID = "#182c35", "#50616a", "#dce4e6"
COLORS = {"INSENSITIVE": "#176b82", "SENSITIVE": "#b45629"}
MARKERS = {"CALM": "o", "ANXIOUS": "^"}
STAGES = ("IDLE", "DRIVING", "CHARGING")
WORDS = {
    "zh": dict(a="全天出行与充电", b="充电决策", distance="日行驶里程（km/车）", energy="日充电量（kWh/车）",
               private="私家车", operating="营运车", choice="选择该动作的比例（%）",
               stages=["停车赴站", "途中改道充电", "接桩后续充"],
               price="价格敏感度", anxiety="续航焦虑", low="低", high="高"),
    "en": dict(a="Daily travel and charging", b="Charging decisions", distance="Distance driven (km per EV)",
               energy="Energy charged (kWh per EV)", private="Private cars", operating="Operating EVs",
               choice="Decisions selecting the action (%)", stages=["Seek a charger\nwhile parked",
               "Divert to charge\nen route", "Continue\ncharging"],
               price="Price sensitivity", anxiety="Range anxiety", low="Low", high="High"),
}


def draw_point(ax, x, y, price, anxiety):
    size = 6.5 if anxiety == "ANXIOUS" else 5.9
    ax.plot(x, y, ls="none", marker=MARKERS[anxiety], ms=size, mfc=COLORS[price], mec="white",
            mew=.7, zorder=4)


def day_panel(ax, data, w):
    ax.set(xlim=(0, 100), ylim=(0, 24), xticks=[0, 25, 50, 75, 100], yticks=[0, 5, 10, 15, 20],
           xlabel=w["distance"], ylabel=w["energy"])
    for row in data.itertuples():
        draw_point(ax, row.distance_km, row.energy_kwh, row.price, row.anxiety)
    # These labels identify two distinct sets of four group means, not clusters
    # fitted to the plotted data. Their positions follow the measured profiles.
    for name, label in (("COMMUTER", "private"), ("GIG_WORKER", "operating")):
        points = data[data.role.eq(name)]
        ax.annotate(w[label], (points.distance_km.mean(), points.energy_kwh.max()),
                    xytext=(0, 7.8), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.8, color=MUTED)


def decision_panel(ax, data, w):
    ax.set(xlim=(-.47, 2.47), ylim=(0, 100), xticks=range(3), yticks=[0, 25, 50, 75, 100],
           ylabel=w["choice"])
    ax.set_xticklabels(w["stages"], linespacing=1.35, fontsize=7.4)
    for position, state in enumerate(STAGES):
        for price, offset in (("INSENSITIVE", -.175), ("SENSITIVE", .175)):
            xs = [position + offset - .055, position + offset + .055]
            ys = [data.loc[(state, price, anxiety), "percent"] for anxiety in MARKERS]
            # Only join preferences assessed at the very same decision points.
            ax.plot(xs, ys, color=COLORS[price], alpha=.72, lw=1.45, solid_capstyle="round", zorder=2)
            for x, y, anxiety in zip(xs, ys, MARKERS):
                draw_point(ax, x, y, price, anxiety)


def shared_key(fig, w, lang):
    # Color and shape each encode one preference in both panels.
    price_handles = [Line2D([], [], color=col, lw=3.6, solid_capstyle="round",
                            label=w[label]) for col, label in zip(COLORS.values(), ("low", "high"))]
    anxiety_handles = [Line2D([], [], ls="none", marker=marker, ms=5.6, color=MUTED,
                              label=w[label]) for marker, label in zip(MARKERS.values(), ("low", "high"))]
    for title, handles, anchor in [(w["price"], price_handles, .468), (w["anxiety"], anxiety_handles, .830)]:
        blank = Line2D([], [], linestyle="none", label=title)
        leg = fig.legend(handles=[blank, *handles], bbox_to_anchor=(anchor,.044), loc="center right",
                         ncol=3, frameon=False, borderaxespad=0, borderpad=0, handlelength=1.25,
                         handletextpad=.45, columnspacing=.78, fontsize=7.8 if lang=="en" else 8.0)
        leg.get_texts()[0].set_fontweight("bold")


def draw(lang):
    w = WORDS[lang]
    font = "Microsoft YaHei" if lang == "zh" else "Arial"
    mpl.rcParams.update({
        "font.family":"sans-serif", "font.sans-serif":[font, "DejaVu Sans"], "font.size":8,
        "text.color":INK, "axes.labelcolor":INK, "axes.edgecolor":MUTED, "axes.linewidth":.7,
        "xtick.color":MUTED, "ytick.color":MUTED, "xtick.labelsize":7.5, "ytick.labelsize":7.5,
        "pdf.fonttype":42, "svg.fonttype":"none", "figure.facecolor":"white", "savefig.facecolor":"white",
    })
    means = pd.read_csv(HERE / "profile_daily_means.csv")
    choices = pd.read_csv(HERE / "choice_proportions.csv").set_index(["state", "price", "anxiety"])
    fig = plt.figure(figsize=(183/25.4, 80/25.4))
    left = fig.add_axes([.093, .255, .370, .565])
    right = fig.add_axes([.599, .255, .370, .565])
    for ax, letter, title in ((left, "a", w["a"]), (right, "b", w["b"])):
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        if ax is right:
            ax.grid(axis="y", linewidth=.55, color=GRID)
        ax.tick_params(width=.68, length=2.6, pad=3.1)
        ax.yaxis.labelpad = 4.9
        ax.xaxis.labelpad = 5.0
        ax.text(-.17, 1.112, letter, transform=ax.transAxes, va="baseline", fontsize=13, fontweight="bold")
        ax.text(0, 1.112, title, transform=ax.transAxes, va="baseline", fontsize=10.3, fontweight="bold")
    day_panel(left, means, w)
    decision_panel(right, choices, w)
    shared_key(fig, w, lang)
    fig.canvas.draw()
    stem = HERE / f"Figure_9_heterogeneity_{lang}"
    if (AUDIT / "audit_panel_alignment.py").is_file():
        sys.path.insert(0, str(AUDIT))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, axes=[left, right], panel_ids=["a","b"],
            row_groups=[["a","b"]], strict=True, json_out=stem.with_suffix(".alignment.json"))
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    if lang == "en":
        fig.savefig(stem.with_suffix(".svg"))
        fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    for language in WORDS:
        draw(language)
