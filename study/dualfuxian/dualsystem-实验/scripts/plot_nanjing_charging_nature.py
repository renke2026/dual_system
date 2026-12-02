"""Render the six empirical charging comparisons as an English manuscript figure."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy

from audit_panel_alignment import require_matplotlib_panel_alignment
from plot_nanjing_charging_policy_comparison import metric_text
from plot_nanjing_charging_three_policies import matched_charging_data
from plot_nanjing_foundation import shares


INK = "#1B252D"
REFERENCE = "#22282F"
REFERENCE_FILL = "#E6ECF1"
REFERENCE_DASH = (0, (3, 1.8))
SCORE_RULE = "#C5CED7"
SCORE_SUBDUED = "#48545E"
POLICY_STYLES = {
    "full": ("Dual-system", "#0072B2", "-", "o", 1.23),
    "rule": ("Rule-based", "#177F66", (0, (4.2, 1.6, 1.0, 1.6)), "s", .95),
    "event": ("Event-triggered LLM", "#AE5C87", (0, (5.5, 2.2)), "^", .95),
    "mnl": ("MNL", "#B56612", (0, (1.05, 1.65)), "D", 1.02),
}
POLICY_SHORT_NAMES = {"full": "Dual", "rule": "Rule", "event": "Event", "mnl": "MNL"}
FIGURE_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 6.7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": 7,
    "axes.labelpad": 3,
    "axes.edgecolor": INK,
    "axes.linewidth": .58,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 2.55,
    "ytick.major.size": 2.55,
    "xtick.major.width": .55,
    "ytick.major.width": .55,
    "xtick.major.pad": 2.7,
    "ytick.major.pad": 2.7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
}


def panel_heading(axis, letter, title):
    for text, indent, size in ((letter, 0, 8), (title, 12, 7)):
        axis.annotate(text, (0, 1), xycoords="axes fraction", xytext=(indent, 10),
                      textcoords="offset points", va="baseline", fontsize=size,
                      fontweight="bold", annotation_clip=False)


def hourly_panel(axis, observed, by_policy, ylabel, *, styles=POLICY_STYLES):
    hours = np.arange(24) + .5
    for key, values in by_policy.items():
        _, color, pattern, _, width = styles[key]
        axis.plot(hours, shares(values), color=color, ls=pattern, lw=width,
                  zorder=4 if key == "full" else 3)
    axis.plot(hours, shares(observed), color=REFERENCE, lw=1.37, marker="o",
              markersize=3.2, markerfacecolor="white", markeredgewidth=.79, zorder=5)
    axis.set(xlim=(0, 24), ylim=(0, None), xticks=(0, 6, 12, 18, 24),
             xlabel="Time of day (h)", ylabel=ylabel)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))


def session_panel(axis, observed, by_policy, bins, xlabel, *, styles=POLICY_STYLES):
    positions = np.arange(len(bins))
    reference = shares(observed)
    axis.bar(positions, reference, width=.8, color=REFERENCE_FILL, linewidth=0, zorder=1)
    axis.hlines(reference, positions - .4, positions + .4, color=REFERENCE, lw=.76, zorder=2)
    offsets = np.linspace(-.29, .29, len(by_policy))
    for (key, values), offset in zip(by_policy.items(), offsets, strict=True):
        _, color, _, marker, _ = styles[key]
        axis.scatter(positions + offset, shares(values), c=color, marker=marker,
                     s=15, linewidths=.40, edgecolors="white", zorder=5, clip_on=False)
    axis.set(xlim=(-.52, len(bins) - .48), ylim=(0, 100),
             xticks=positions, xticklabels=bins, yticks=(0, 25, 50, 75, 100),
             xlabel=xlabel, ylabel="Share of sessions (%)")


def soc_panel(axis, observed, by_policy, edges, xlabel, ylabel, *, styles=POLICY_STYLES):
    edges = np.asarray(edges) * 100
    reference = shares(observed)
    series = {key: shares(values) for key, values in by_policy.items()}
    axis.stairs(reference, edges, fill=True, color=REFERENCE_FILL, lw=0, zorder=1)
    axis.stairs(reference, edges, baseline=None, color=REFERENCE, ls=REFERENCE_DASH, lw=1.13, zorder=4)
    for key, values in series.items():
        _, color, pattern, _, width = styles[key]
        axis.stairs(values, edges, baseline=None, color=color, ls=pattern,
                    lw=width, zorder=5 if key == "full" else 3)
    axis.set(xlim=(0, 100), xticks=(0, 20, 40, 60, 80, 100), xlabel=xlabel, ylabel=ylabel)
    return max(reference.max(), *(values.max() for values in series.values()))


def fit_scores(comparison, formal, runs):
    metrics = [comparison["policies"][key]["metrics"] for key in formal]
    energy_correlations = [row["A_hourly_energy_stratified"]["pearson_r"] for row in metrics]
    start_correlations = [
        row["B_private_start"]["pearson_r"] for row in metrics
    ]
    operating = [data["operating_fast_charge_duration"] for data in formal.values()]
    arrival = [data["paired_completed_fast_charge_arrival_soc"] for data in formal.values()]
    private_end = [run["private_charge_end_soc"] for run in runs.values()]

    def cdf_gap(records, error_key):
        values = [record[error_key]["max_abs_cumulative_error_pp"] for record in records]
        return "Max. CDF gap (pp) ↓", values, 2, min

    return (
        ("Pearson r ↑", energy_correlations, 3, max),
        ("Pearson r ↑", start_correlations, 3, max),
        cdf_gap(operating, "duration_distribution_error"),
        cdf_gap(operating, "energy_distribution_error"),
        cdf_gap(arrival, "distribution_error"),
        cdf_gap(private_end, "distribution_error"),
    )


def fit_strip(axis, score, policies, *, styles=POLICY_STYLES, first_column=.377):
    columns = np.linspace(first_column, .926, len(policies))

    def place(text, x, y, *, indent=0, ha="left", **style):
        axis.annotate(text, (x, 0), xycoords="axes fraction", xytext=(indent, y),
                      textcoords="offset points", ha=ha, va="baseline", fontsize=6.35,
                      annotation_clip=False, **style)

    rule = offset_copy(axis.transAxes, fig=axis.figure, y=-24.0, units="points")
    axis.add_artist(Line2D((0, 1), (0, 0), transform=rule,
                           lw=.48, color=SCORE_RULE, clip_on=False))
    for x, key in zip(columns, policies, strict=True):
        _, color, _, marker, _ = styles[key]
        anchor = offset_copy(axis.transAxes, fig=axis.figure, x=-8.6, y=-29.15, units="points")
        axis.add_artist(Line2D([x], [0], transform=anchor, ls="none", marker=marker,
                               markersize=3.05, color=color, markeredgewidth=0, clip_on=False))
        place(POLICY_SHORT_NAMES[key], x, -31.2, indent=3.0, ha="center", color=SCORE_SUBDUED)
    label, values, digits, select_best = score
    place(label, 0, -40.1, color=SCORE_SUBDUED)
    best = select_best((round(value, digits) for value in values if value is not None), default=None)
    for x, value in zip(columns, values, strict=True):
        weight = "bold" if value is not None and round(value, digits) == best else "normal"
        place(metric_text(value, digits), x, -40.1, ha="center", fontweight=weight)


def draw_figure(comparison):
    included = comparison["policies"].keys()
    if not {"full", "rule", "mnl"} <= included <= POLICY_STYLES.keys():
        raise ValueError("Figure 5 requires matched dual-system, rule-based and MNL results")
    policies = [key for key in POLICY_STYLES if key in included]
    formal, observed, runs = matched_charging_data(comparison, policies)
    first = formal["full"]
    figure, grid = plt.subplots(3, 2, figsize=(183 / 25.4, 165 / 25.4),
                                gridspec_kw={"height_ratios": (1.16, 1, 1)})
    figure.subplots_adjust(left=.085, right=.983, bottom=.105, top=.909, hspace=.85, wspace=.245)
    load, starts, duration, energy, entry_soc, end_soc = grid.flat

    hourly_panel(load, first["hourly_charging_energy_reference"]["percent_by_hour"],
                 {key: data["hourly_stratified_energy_estimate_kwh"] for key, data in formal.items()},
                 "Share of daily energy (%)")
    panel_heading(load, "a", "Fleet charging energy")
    hourly_panel(starts, observed["private_charge_start_reference"]["percent_by_hour"],
                 {key: run["private_charge_start_time"]["simulated_counts_by_hour"] for key, run in runs.items()},
                 "Share of daily starts (%)")
    panel_heading(starts, "b", "Private-car charging starts")

    orders = first["duration_reference"]
    operating = {key: data["operating_fast_charge_duration"] for key, data in formal.items()}
    session_panel(duration, orders["duration_counts"],
                  {key: data["duration_counts"] for key, data in operating.items()},
                  ("<20", "20-90", "(90, 120]"), "Session duration (min)")
    panel_heading(duration, "c", "Fast-charge session duration")
    session_panel(energy, orders["energy_counts"],
                  {key: data["energy_counts"] for key, data in operating.items()},
                  ("<10", "10-20", "20-40", "40-60", "60-90", "(90, 200]"), "Delivered energy (kWh)")
    panel_heading(energy, "d", "Energy per fast-charge session")

    entry_ref = first["national_taxi_arrival_reference"]
    max_entry_share = soc_panel(
        entry_soc, entry_ref["fast_charge_percent_by_bin"],
        {key: data["paired_completed_fast_charge_arrival_soc"]["simulated_counts"] for key, data in formal.items()},
        entry_ref["bin_edges_soc"], "Mean SoC per vehicle (%)", "Share of vehicles (%)",
    )
    panel_heading(entry_soc, "e", "Operating-vehicle SoC before fast charging")
    end_ref = observed["private_charge_end_reference"]
    end_edges = [end_ref["bins_soc"][0][0], *[high for _, high in end_ref["bins_soc"]]]
    max_end_share = soc_panel(
        end_soc, end_ref["percent_by_bin"],
        {key: run["private_charge_end_soc"]["end_soc_counts"] for key, run in runs.items()},
        end_edges, "SoC at end of charge (%)", "Share of sessions (%)",
    )
    panel_heading(end_soc, "f", "Private-car SoC at charge end")
    soc_max = max(50, 10 * np.ceil(max(max_entry_share, max_end_share) / 10))
    for axis in (entry_soc, end_soc):
        axis.set_ylim(0, soc_max)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

    for axis, score in zip(grid.flat, fit_scores(comparison, formal, runs), strict=True):
        fit_strip(axis, score, policies)

    policy_legend(figure, policies)
    return figure


def policy_legend(figure, policies, *, styles=POLICY_STYLES, reference_area=True):
    reference_line = Line2D([], [], color=REFERENCE, lw=1.37, marker="o", markerfacecolor="white",
                            markeredgewidth=.79, markersize=3.2)
    reference_handle = (
        (reference_line, Patch(facecolor=REFERENCE_FILL, edgecolor=REFERENCE, lw=.50))
        if reference_area else reference_line
    )
    policy_handles = [
        Line2D([], [], label=label, color=color, ls=pattern, marker=marker,
               markersize=3.6, markeredgewidth=.35, markeredgecolor="white", lw=width)
        for label, color, pattern, marker, width in (styles[key] for key in policies)
    ]
    figure.legend([reference_handle, *policy_handles],
                  ["Observed benchmark", *[handle.get_label() for handle in policy_handles]],
                  ncols=len(policy_handles) + 1, loc="upper center", bbox_to_anchor=(.534, .979),
                  handler_map={tuple: HandlerTuple(ndivide=None)}, handlelength=3.10,
                  handletextpad=.63, columnspacing=1.65, borderaxespad=0)


def caption(comparison):
    size = comparison["policy_cohort_size"]
    policies = [key for key in POLICY_STYLES if key in comparison["policies"]]
    count = "four" if "event" in policies else "three"
    followup = comparison.get("session_followup_hours")
    session_window = (
        f"Sessions that started in the observed workday were followed to {followup:02d}:00 the next morning. "
        "Panels a and b use the first 24 hours. "
        if followup else ""
    )
    legend = (
        f"Fig. 5 | Charging behaviour of {count} policies against observed benchmarks\n\n"
        f"The policies were evaluated on the same {size} EVs during one workday in the calibrated "
        "37-node SUMO scenario with preset initial state of charge (SoC). "
        f"{session_window}"
        "a Hourly shares of daily charging energy for private and operating EVs. The benchmark combines "
        "seven-city workday curves (2020-2021) using fixed scenario energy weights. Simulated energy uses "
        "sampling-stratum expansion weights. b Hourly shares of private-car charging starts, compared with "
        "the 2018 Nanjing private plug-in EV profile. c,d Duration and delivered energy for completed "
        "operating-vehicle fast charges, compared with Nanjing orders (2021) under the respective 120-min "
        "and 200-kWh upper limits. Open black circles show observed hourly shares in a,b. "
        "Grey bars in c,d and grey-filled steps in e,f show observations. "
        "Coloured symbols in c,d mark simulated bin shares. "
        "e Distribution of vehicle-level mean SoC, using simulated fast-charge arrivals and observed "
        "fast-charge starts for battery-electric taxis nationwide (2021). f Distribution of end-of-charge "
        "SoC for completed private-car sessions, using a Nanjing benchmark (2018). "
        "LLM, large language model. MNL, multinomial logit."
    )
    lines = [
        legend,
        "\nFit scores. Pearson r in a and b compares the 24 hourly shares of daily energy and starts, "
        "respectively. The correlation in a uses the plotted expansion-weighted profile. In c-f, "
        "the maximum cumulative distribution function (CDF) gap is the largest "
        "absolute difference in cumulative share at the published bin boundaries. Errors are in "
        "percentage points (pp). Bold marks the best displayed score, including ties. These descriptive "
        "summaries were selected after examining the calibration runs. The metric-sensitivity analysis "
        "reports the original and alternative scores.",
    ]
    sample_fields = (
        ("b  Starts", "B_private_start_n"),
        ("c  Sessions", "C_operating_duration_n"),
        ("d  Sessions", "D_operating_energy_n"),
        ("e  Vehicles", "E_per_vehicle_arrival_soc_n"),
        ("f  Sessions", "G_private_departure_soc_complete_n"),
    )
    lines.append("\nSimulated sample sizes in policy-key order")
    for label, field in sample_fields:
        counts = [str(comparison["policies"][key]["metrics"][field]) for key in policies]
        lines.append(f"{label}  {'  |  '.join(counts)}")
    lines.extend((
        "\nEmpirical data sources",
        "a  Zhan et al., Fig. 3 (https://doi.org/10.1038/s44333-024-00023-3).",
        "b,f  WRI, Figs. 11 and 14 (https://doi.org/10.46830/wrirpt.19.00061).",
        "c,d  Wu et al., Tables 8 and 9 (https://doi.org/10.3390/su16114842).",
        "e  Wang, Fig. 5.43 (https://doi.org/10.1007/978-981-99-6411-6_5).",
    ))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output path without extension")
    args = parser.parse_args()
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(FIGURE_STYLE):
        figure = draw_figure(comparison)
        require_matplotlib_panel_alignment(
            figure,
            panel_ids=list("abcdef"),
            json_out=args.output.with_suffix(".alignment.json"),
            require_panel_labels=True,
            strict=True,
        )
        figure.savefig(args.output.with_suffix(".pdf"))
        figure.savefig(args.output.with_suffix(".svg"))
        figure.savefig(args.output.with_suffix(".png"), dpi=600)
        plt.close(figure)
    args.output.with_suffix(".caption.txt").write_text(caption(comparison), encoding="utf-8")


if __name__ == "__main__":
    main()
