"""Render four designs for the four retained charging comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy

from audit_panel_alignment import require_matplotlib_panel_alignment
from plot_nanjing_charging_nature import (
    FIGURE_STYLE,
    POLICY_STYLES,
    REFERENCE,
    REFERENCE_FILL,
    SCORE_RULE,
    SCORE_SUBDUED,
    fit_scores,
    fit_strip,
    hourly_panel,
    panel_heading,
    policy_legend,
    plt,
    session_panel,
    soc_panel,
)
from plot_nanjing_charging_policy_comparison import metric_text
from plot_nanjing_charging_three_policies import matched_charging_data
from plot_nanjing_foundation import shares


PALETTES = {
    "01_four_colour": ("#176AA5", "#237D68", "#985590", "#AC5C21"),
    "02_blue_accent": ("#006B95", "#626B75", "#777C86", "#4D5761"),
    "03_cumulative": ("#513AA2", "#A36B1D", "#168073", "#B14870"),
    "04_fleet_focus": ("#B54537", "#607B41", "#77528A", "#516780"),
}
DURATION_BINS = ("<20", "20-90", "(90, 120]")


def horizontal_duration_panel(axis, observed, by_policy, styles):
    positions = np.arange(len(DURATION_BINS))
    reference = shares(observed)
    axis.barh(positions, reference, height=.72, color=REFERENCE_FILL, linewidth=0, zorder=1)
    axis.vlines(reference, positions - .36, positions + .36, color=REFERENCE, lw=.76, zorder=2)
    offsets = np.linspace(-.27, .27, len(by_policy))
    for (key, values), offset in zip(by_policy.items(), offsets, strict=True):
        _, color, _, marker, _ = styles[key]
        axis.scatter(shares(values), positions + offset, c=color, marker=marker,
                     s=15, edgecolors="white", linewidths=.40, zorder=5, clip_on=False)
    axis.set(xlim=(0, 100), ylim=(len(positions) - .49, -.51),
             xticks=(0, 25, 50, 75, 100), yticks=positions, yticklabels=DURATION_BINS,
             xlabel="Share of sessions (%)", ylabel="Session duration (min)")


def cumulative_panel(axis, observed, by_policy, edges, styles, *, xlabel, ylabel):
    for key, values in by_policy.items():
        _, color, pattern, _, width = styles[key]
        cumulative = np.r_[0, np.cumsum(shares(values))]
        axis.step(edges, cumulative, where="post", color=color, ls=pattern, lw=width,
                  zorder=4 if key == "full" else 3)
    reference = np.r_[0, np.cumsum(shares(observed))]
    axis.step(edges, reference, where="post", color=REFERENCE, lw=1.37, marker="o",
              markevery=range(1, len(edges)), markersize=3.2, markerfacecolor="white",
              markeredgewidth=.79, zorder=5, clip_on=False)
    axis.set(xlim=(edges[0], edges[-1]), ylim=(0, 105), yticks=(0, 25, 50, 75, 100),
             xlabel=xlabel, ylabel=ylabel)


def difference_panels(duration, soc, duration_reference, duration_by_policy,
                      soc_reference, soc_by_policy, styles):
    duration_shares = shares(duration_reference)
    soc_shares = shares(soc_reference["fast_charge_percent_by_bin"])
    positions = np.arange(len(DURATION_BINS))
    soc_edges = np.asarray(soc_reference["bin_edges_soc"]) * 100
    offsets = np.linspace(-.29, .29, len(styles))
    peak = 0.0
    for (key, (_, color, pattern, marker, width)), offset in zip(styles.items(), offsets, strict=True):
        duration_difference = shares(duration_by_policy[key]) - duration_shares
        soc_difference = shares(soc_by_policy[key]) - soc_shares
        peak = max(peak, np.max(np.abs(duration_difference)), np.max(np.abs(soc_difference)))
        duration.scatter(positions + offset, duration_difference, c=color, marker=marker,
                         s=14, edgecolors="white", linewidths=.35, zorder=4)
        soc.stairs(soc_difference, soc_edges, baseline=None, color=color, ls=pattern,
                   lw=width, zorder=4 if key == "full" else 3)
    limit = max(20, 10 * np.ceil(peak / 10))
    for axis in (duration, soc):
        axis.axhline(0, color=REFERENCE, lw=.77, zorder=2)
        axis.set(ylim=(-limit, limit), yticks=np.linspace(-limit, limit, 5),
                 ylabel="Share difference (pp)")
    duration.set(xlim=(-.52, len(DURATION_BINS) - .48), xticks=positions,
                 xticklabels=DURATION_BINS, xlabel="Duration (min)")
    soc.set(xlim=(0, 100), xticks=(0, 25, 50, 75, 100), xlabel="Mean SoC per vehicle (%)")


def figure_axes(option):
    if option == "03_cumulative":
        figure = plt.figure(figsize=(183 / 25.4, 156 / 25.4))
        grid = figure.add_gridspec(3, 2, height_ratios=(1, 1, 1.05))
        locations = (grid[0, :], grid[1, :], grid[2, 0], grid[2, 1])
        figure.subplots_adjust(left=.096, right=.982, bottom=.102, top=.905, hspace=.72, wspace=.245)
        return figure, tuple(figure.add_subplot(location) for location in locations)
    if option == "04_fleet_focus":
        figure = plt.figure(figsize=(183 / 25.4, 128 / 25.4))
        grid = figure.add_gridspec(2, 3, height_ratios=(1.35, 1))
        locations = (grid[0, :], grid[1, 0], grid[1, 1], grid[1, 2])
        figure.subplots_adjust(left=.089, right=.981, bottom=.139, top=.886, hspace=.64, wspace=.365)
        return figure, tuple(figure.add_subplot(location) for location in locations)

    wide_timing = option == "02_blue_accent"
    width_ratios = (1.27, 1) if wide_timing else (1, 1)
    figure, grid = plt.subplots(2, 2, figsize=(183 / 25.4, 118 / 25.4),
                                gridspec_kw={"height_ratios": (1.10, 1), "width_ratios": width_ratios})
    figure.subplots_adjust(left=.096, right=.982, bottom=.148, top=.873, hspace=.709, wspace=.245)
    return figure, tuple(grid.T.flat if wide_timing else grid.flat)


def compact_fit_strip(axis, score, styles, *, narrow=False):
    label, values, digits, select_best = score
    columns = np.linspace(.128, .893, len(styles)) if narrow else np.linspace(.40, .94, len(styles))
    label_y = -31.6 if narrow else -33.2
    value_y = -40.1 if narrow else label_y
    rule = offset_copy(axis.transAxes, fig=axis.figure, y=-24.0, units="points")
    axis.add_artist(Line2D((0, 1), (0, 0), transform=rule,
                           lw=.48, color=SCORE_RULE, clip_on=False))
    axis.annotate(label, (0, 0), xycoords="axes fraction", xytext=(0, label_y),
                  textcoords="offset points", va="baseline", fontsize=6.35,
                  color=SCORE_SUBDUED, annotation_clip=False)
    best = select_best((round(value, digits) for value in values if value is not None), default=None)
    for x, (_, color, _, marker, _), value in zip(columns, styles.values(), values, strict=True):
        anchor = offset_copy(axis.transAxes, fig=axis.figure, x=-12.6, y=value_y + 1.95, units="points")
        axis.add_artist(Line2D([x], [0], transform=anchor, ls="none", marker=marker,
                               markersize=3.05, color=color, markeredgewidth=0, clip_on=False))
        weight = "bold" if value is not None and round(value, digits) == best else "normal"
        axis.annotate(metric_text(value, digits), (x, 0), xycoords="axes fraction",
                      xytext=(0, value_y), textcoords="offset points", ha="center",
                      va="baseline", fontsize=6.35, fontweight=weight, annotation_clip=False)


def draw_figure(comparison, option):
    policies = list(POLICY_STYLES)
    if comparison["policies"].keys() != POLICY_STYLES.keys():
        raise ValueError("The four-panel designs require the four matched policies")
    styles = {
        key: (label, color, pattern, marker, width)
        for (key, (label, _, pattern, marker, width)), color in zip(
            POLICY_STYLES.items(), PALETTES[option], strict=True
        )
    }
    formal, observed, runs = matched_charging_data(comparison, policies)
    first = formal["full"]
    figure, (load, starts, duration, soc) = figure_axes(option)

    hourly_panel(load, first["hourly_charging_energy_reference"]["percent_by_hour"],
                 {key: data["hourly_stratified_energy_estimate_kwh"] for key, data in formal.items()},
                 "Share of daily energy (%)", styles=styles)
    hourly_panel(starts, observed["private_charge_start_reference"]["percent_by_hour"],
                 {key: run["private_charge_start_time"]["simulated_counts_by_hour"] for key, run in runs.items()},
                 "Share of daily starts (%)", styles=styles)

    duration_reference = first["duration_reference"]["duration_counts"]
    duration_by_policy = {
        key: data["operating_fast_charge_duration"]["duration_counts"] for key, data in formal.items()
    }
    soc_reference = first["national_taxi_arrival_reference"]
    soc_by_policy = {
        key: data["paired_completed_fast_charge_arrival_soc"]["simulated_counts"]
        for key, data in formal.items()
    }
    if option == "04_fleet_focus":
        starts.set_ylabel("Daily start share (%)")
        difference_panels(duration, soc, duration_reference, duration_by_policy,
                          soc_reference, soc_by_policy, styles)
    elif option == "03_cumulative":
        cumulative_panel(duration, duration_reference, duration_by_policy, (0, 20, 90, 120), styles,
                         xlabel="Duration threshold (min)", ylabel="Cumulative sessions (%)")
        duration.set(xticks=(20, 90, 120), xticklabels=("<20", "≤90", "≤120"))
        soc_edges = np.asarray(soc_reference["bin_edges_soc"]) * 100
        cumulative_panel(soc, soc_reference["fast_charge_percent_by_bin"], soc_by_policy, soc_edges, styles,
                         xlabel="Mean SoC per vehicle (%)", ylabel="Cumulative vehicles (%)")
        soc.set(xticks=(0, 20, 40, 60, 80, 100))
    else:
        if option == "02_blue_accent":
            horizontal_duration_panel(duration, duration_reference, duration_by_policy, styles)
        else:
            session_panel(duration, duration_reference, duration_by_policy, DURATION_BINS,
                          "Session duration (min)", styles=styles)
        max_share = soc_panel(soc, soc_reference["fast_charge_percent_by_bin"], soc_by_policy,
                              soc_reference["bin_edges_soc"], "Mean SoC per vehicle (%)",
                              "Share of vehicles (%)", styles=styles)
        soc.set_ylim(0, max(50, 10 * np.ceil(max_share / 10)))
        soc.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

    scores = fit_scores(comparison, formal, runs)
    short_titles = option == "04_fleet_focus"
    for axis, letter, title, score_index in (
        (load, "a", "Fleet charging energy", 0),
        (starts, "b", "Private-car starts" if short_titles else "Private-car charging starts", 1),
        (duration, "c", "Fast-charge duration" if short_titles else "Fast-charge session duration", 2),
        (soc, "d", "Pre-charge SoC" if short_titles else "Operating-vehicle SoC before fast charging", 4),
    ):
        panel_heading(axis, letter, title)
        if option in ("03_cumulative", "04_fleet_focus"):
            compact_fit_strip(axis, scores[score_index], styles, narrow=short_titles and letter != "a")
        else:
            first_column = .422 if option == "02_blue_accent" and letter in "cd" else .377
            fit_strip(axis, scores[score_index], policies, styles=styles, first_column=first_column)
    policy_legend(figure, policies, styles=styles, reference_area=option in ("01_four_colour", "02_blue_accent"))
    return figure


def caption(comparison):
    followup = comparison.get("session_followup_hours")
    cutoff = (
        f" Sessions starting on that workday were followed to {followup:02d}:00 the next morning."
        if followup else ""
    )
    return (
        "Fig. 5 | Charging behaviour of four policies against observed benchmarks\n\n"
        f"The four policies use the same {comparison['policy_cohort_size']} EVs in a calibrated 37-node SUMO "
        f"workday with preset initial state of charge (SoC).{cutoff} "
        "a Hourly fleet energy shares in the first 24 hours. The benchmark combines seven-city "
        "workday profiles from 2020-2021 with fixed scenario energy weights. The simulated energy "
        "profiles use sampling-stratum expansion weights. "
        "b Hourly private-car charging starts in the first 24 hours, compared with Nanjing observations "
        "from 2018. c Duration of completed operating-vehicle fast-charge sessions up to 120 min, "
        "compared with 2021 Nanjing orders. d Mean SoC per operating vehicle before fast charging, "
        "using simulated fast-charge arrivals and observed fast-charge starts of battery-electric taxis "
        "nationwide in 2021. The black open circles in a,b identify the observed hourly shares. "
        "Pearson r compares 24 hourly shares in a,b. The maximum CDF gap in c,d is the largest absolute "
        "difference in cumulative share at the reported bin boundaries, in percentage points (pp). "
        "Bold marks the best displayed score.\n\n"
        "Options 1 and 2. Grey bars and the filled grey step show observed bin shares. Policy symbols "
        "in c and policy steps in d show the simulated bin shares.\n"
        "Option 3. Panels c,d plot cumulative shares from the same bins. Each step reaches its reported "
        "cumulative share at the upper bin boundary.\n"
        "Option 4. Panels c,d show the simulated share minus the observed share in each bin. "
        "The zero line indicates agreement within a bin.\n\n"
        "Empirical sources\n"
        "a  Zhan et al., Fig. 3 (https://doi.org/10.1038/s44333-024-00023-3).\n"
        "b  WRI, Fig. 11 (https://doi.org/10.46830/wrirpt.19.00061).\n"
        "c  Wu et al., Table 8 (https://doi.org/10.3390/su16114842).\n"
        "d  Wang, Fig. 5.43 (https://doi.org/10.1007/978-981-99-6411-6_5).\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(FIGURE_STYLE):
        for option in PALETTES:
            output = args.output / option
            figure = draw_figure(comparison, option)
            require_matplotlib_panel_alignment(
                figure, panel_ids=[axis.texts[0].get_text() for axis in figure.axes],
                json_out=output.with_suffix(".alignment.json"),
                require_panel_labels=True, strict=True,
            )
            figure.savefig(output.with_suffix(".pdf"))
            figure.savefig(output.with_suffix(".svg"))
            figure.savefig(output.with_suffix(".png"), dpi=600)
            plt.close(figure)
    (args.output / "figure5_caption.txt").write_text(caption(comparison), encoding="utf-8")


if __name__ == "__main__":
    main()
