"""Render the individual vehicle-day and matched-choice scatter panels."""

import json
import sys

from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plot_figure import AUDIT, HERE, mpl, plt
from render_nature_figure9 import read_tables
from summarize import ACTIONS, PRICE, PROFILES


WIDTH_MM = 183
HEIGHT_MM = 89
INK, MUTED, GUIDE = "#202C34", "#52616A", "#E7ECEF"
PRICE_COLORS = {"INSENSITIVE": "#24718D", "SENSITIVE": "#B15C31"}
ROLE_MARKERS = {"COMMUTER": ("o", "Private cars"), "GIG_WORKER": ("^", "Operating EVs")}
DECISION_MARKERS = {
    "IDLE": ("s", "Seek charger"),
    "DRIVING": ("D", "Divert to charge"),
    "CHARGING": ("P", "Continue charging"),
}


def read_scatter_data():
    means, choices = read_tables()
    cars = pd.read_csv(HERE / "vehicle_days.csv")
    if (len(cars) != 320 or cars.vehicle.duplicated().any()
            or cars[PROFILES].isna().any().any()):
        raise ValueError("Expected one complete vehicle-day record per EV")
    if (not cars.distance_km.between(0, 200).all()
            or not cars.energy_kwh.between(0, 68).all()):
        raise ValueError("Vehicle-day observations must lie within the plotted limits")

    grouped = cars.groupby(PROFILES)
    expected = means.set_index(PROFILES).sort_index()
    measurements = ["distance_km", "energy_kwh"]
    if not grouped.size().equals(expected.cars.rename(None)):
        raise ValueError("Vehicle scatter does not reproduce the profile group counts")
    np.testing.assert_allclose(grouped[measurements].mean(), expected[measurements], atol=1e-8, rtol=0)

    cases = pd.read_csv(HERE / "matched_decisions.csv")
    profile_arms = [f"{price}_{anxiety}" for price in PRICE for anxiety in ("CALM", "ANXIOUS")]
    valid = cases[cases[profile_arms].ne("ERROR").all(axis=1)]
    if cases["index"].duplicated().any() or not cases.agent.isin(cars.vehicle).all():
        raise ValueError("Mismatched identifiers in the decision replays")
    paired = []
    for state, action in ACTIONS.items():
        rows = valid[valid.state.eq(state)]
        for price in PRICE:
            low = choices.loc[state, price, "CALM"]
            high = choices.loc[state, price, "ANXIOUS"]
            selected = rows[[f"{price}_CALM", f"{price}_ANXIOUS"]].eq(action).sum()
            if (len(rows) != low.opportunities or len(rows) != high.opportunities
                    or list(selected) != [low.selected, high.selected]):
                raise ValueError("Paired rates disagree with the matched replay records")
            paired.append({"state": state, "action": action, "price_sensitivity": price,
                           "opportunities": len(rows), "low_anxiety_selected": int(low.selected),
                           "high_anxiety_selected": int(high.selected), "low_anxiety_pct": low.percent,
                           "high_anxiety_pct": high.percent})
    if len(valid) != 129 or len(cases) != 132 or sum(row["opportunities"] for row in paired) != 2 * len(valid):
        raise ValueError("Expected 129 usable matched cases out of 132")
    return cars, pd.DataFrame(paired)


def key(marker, label, color=MUTED):
    return Line2D([], [], marker=marker, linestyle="none", markersize=4.7,
                  markerfacecolor=color, markeredgewidth=0, label=label)


def draw_vehicle_days(ax, cars):
    ax.set(xlim=(0, 200), ylim=(-2.5, 68), xticks=[0, 50, 100, 150, 200],
           yticks=[0, 20, 40, 60], xlabel="Daily distance driven (km)",
           ylabel="Daily charging energy (kWh)")
    for (role, price), group in cars.groupby(["role", "price"], sort=False):
        marker, _ = ROLE_MARKERS[role]
        color = PRICE_COLORS[price]
        ax.scatter(group.distance_km, group.energy_kwh, marker=marker, s=13,
                   color=color, alpha=0.53, linewidths=0.24, edgecolors="white", zorder=2)
    handles = [key(marker, f"{label} ({cars.role.eq(role).sum()})")
               for role, (marker, label) in ROLE_MARKERS.items()]
    return handles


def draw_charging_choices(ax, data):
    ticks = [0, 20, 40, 60, 80]
    ax.set(xlim=(0, 80), ylim=(0, 80), xticks=ticks, yticks=ticks,
           xlabel="Choice rate with low range anxiety (%)",
           ylabel="Choice rate with high range anxiety (%)")
    ax.axline((0, 0), (80, 80), linewidth=0.9, linestyle=(0, (3, 2.5)), color="#8F9EA5", zorder=1)
    ax.text(75, 58, "Equal rates", color=MUTED, fontsize=6.8, ha="right", va="top")
    for row in data.itertuples(index=False):
        ax.scatter(row.low_anxiety_pct, row.high_anxiety_pct, marker=DECISION_MARKERS[row.state][0],
                   color=PRICE_COLORS[row.price_sensitivity], s=44, linewidths=0.65, edgecolors="white", zorder=3)
    return [key(marker, label) for marker, label in DECISION_MARKERS.values()]


def draw(cars, choices):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0, "axes.labelsize": 7.4, "axes.labelpad": 3.6, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "axes.edgecolor": MUTED, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.7, "ytick.major.size": 2.7,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65, "text.color": INK,
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    grid = fig.add_gridspec(1, 2, left=12.7 / WIDTH_MM, right=179 / WIDTH_MM,
                           bottom=19 / HEIGHT_MM, top=72.5 / HEIGHT_MM, wspace=0.34)
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    legends = [draw_vehicle_days(axes[0], cars), draw_charging_choices(axes[1], choices)]
    headings = ["Daily travel and charging", "Matched charging decisions"]
    for panel, heading, ax, handles in zip("ab", headings, axes, legends, strict=True):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GUIDE, linewidth=0.5)
        ax.text(0, 1.079, panel, transform=ax.transAxes, fontsize=10.1,
                va="baseline", ha="left", fontweight="bold")
        ax.text(0.073, 1.079, heading, transform=ax.transAxes, fontsize=8.4,
                va="baseline", ha="left", fontweight="semibold")
        bbox = ax.get_position()
        fig.legend(handles=handles, loc="center", bbox_to_anchor=((bbox.x0 + bbox.x1) / 2, 6.0 / HEIGHT_MM),
                   ncols=len(handles), fontsize=6.8, handlelength=0.82, handletextpad=0.50, columnspacing=1.15)
    prices = [key("o", label, PRICE_COLORS[price]) for price, label in
              zip(PRICE, ("Low price sensitivity", "High price sensitivity"), strict=True)]
    fig.legend(handles=prices, loc="center", bbox_to_anchor=(0.5, 85.2 / HEIGHT_MM),
               ncols=2, fontsize=7.0, handlelength=0.86, handletextpad=0.54, columnspacing=1.75)
    return fig, axes


def main():
    sys.path.insert(0, str(AUDIT))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    output = HERE / "scatter"
    qa = output / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    cars, choices = read_scatter_data()
    fig, axes = draw(cars, choices)
    fig.canvas.draw()
    report = require_matplotlib_panel_alignment(
        fig, axes=axes, panel_ids=["a", "b"], row_groups=[["a", "b"]],
        strict=True, require_panel_labels=True,
    )
    report["panels"] = {
        "a": {"source": "vehicle_days.csv", "vehicle_days": len(cars), "excluded_vehicle_days": 0,
              "coordinates": "Measured SUMO route distance and metered energy per vehicle-day"},
        "b": {"source": "matched_decisions.csv", "matched_cases": 129, "eligible_cases": 132,
              "excluded_cases": "Three charging cases with at least one replay error for the four profiles",
              "coordinate_pair": "Choice rates at low and high range anxiety, within the same price sensitivity and cases"},
    }
    (qa / "alignment.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    choices.to_csv(output / "Figure_9_scatter_paired_rates.csv", index=False)
    fig.savefig(output / "Figure_9_scatter.pdf")
    fig.savefig(output / "Figure_9_scatter.svg")
    fig.savefig(output / "Figure_9_scatter.png", dpi=300)
    fig.savefig(output / "Figure_9_scatter.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    main()
