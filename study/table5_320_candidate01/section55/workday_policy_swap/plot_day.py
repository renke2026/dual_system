"""Draw Figure 6 from the three complete workdays and the matched-choice decision log."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]
WORKSPACE = ARCHIVE.parent
POLICIES = {"sc_mnl": "SC-MNL", "qwen_shared": "Matched-condition LLM", "dual": "Complete dual-system"}
ROLES = {"COMMUTER": "Private cars", "GIG_WORKER": "Operating vehicles"}
SUBCAPTIONS = ("(a) Hourly energy error by vehicle type.", "(b) Contributions of peak and other hours.",
               "(c) Charging choices at matched states.")
HOURS = np.arange(24)
WIDTH_MM = 183
HEIGHT_MM = 68
INK = "#232e35"
AXIS = "#78858c"
PEAK_FILL = "#425e6c"
OTHER_FILL = "#c5d2d7"
PRIVATE_COLOR = "#a65f30"
OPERATING_COLOR = "#197568"


def compare_workday(results):
    """Keep all 24 hours. Both components of the reduction use the same baseline denominator."""
    reference = np.asarray(results["observations"]["energy_source"]["percent_by_hour"], dtype=float)
    starts_reference = np.asarray(results["observations"]["private_start_source"]["percent_by_hour"], dtype=float)
    if reference.shape != (24,) or not np.all(np.isfinite(reference)) or np.any(reference < 0):
        raise ValueError("Invalid hourly energy benchmark")
    if not np.isclose(reference.sum(), 100, atol=1e-8, rtol=0):
        raise ValueError("The reference must be the Table 8 hourly energy share in percent")
    peak_hours = np.flatnonzero(reference == reference.max())
    if len(peak_hours) != 1:
        raise ValueError("A unique peak is needed to partition hours by the observed reference")
    peak = int(peak_hours[0])

    simulated = []
    for key in POLICIES:
        arm = results["arms"][key]
        if arm["vehicles"] != 320 or arm["simulation"]["completed"] != 1015:
            raise ValueError(f"Unexpected workday cohort for {key}")
        profile = np.asarray(arm["hourly_energy_pp"], dtype=float)
        if (profile.shape != reference.shape or not np.all(np.isfinite(profile)) or
                np.any(profile < 0) or not np.isclose(profile.sum(), 100, atol=1e-8, rtol=0)):
            raise ValueError(f"Incomplete or invalid hourly energy shares for {key}")
        recorded = arm["hourly_energy"]
        if not np.isclose(np.mean(np.abs(profile - reference)), recorded["mean_abs_hourly_error_pp"]):
            raise ValueError(f"Hourly deviations do not reproduce Table 8 MAE for {key}")
        if not np.isclose(np.corrcoef(profile, reference)[0, 1], recorded["pearson_r"]):
            raise ValueError(f"Hourly energy correlation differs from Table 8 for {key}")
        starts = np.asarray(arm["private_start_counts"])
        if not np.isclose(np.corrcoef(starts, starts_reference)[0, 1], arm["private_starts"]["pearson_r"]):
            raise ValueError(f"Private charging-start correlation differs from Table 8 for {key}")
        simulated.append(profile)

    error = np.asarray(simulated) - reference
    absolute = np.abs(error)
    baseline_sum = absolute[0].sum()
    if baseline_sum <= 0:
        raise ValueError("A zero baseline MAE has no defined percentage reduction")
    hourly_gain = 100 * (absolute[0] - absolute) / baseline_sum
    parts = np.column_stack((hourly_gain[:, peak], hourly_gain[:, HOURS != peak].sum(axis=1)))
    mae = absolute.mean(axis=1)
    if not np.allclose(parts.sum(axis=1), 100 * (1 - mae / mae[0]), rtol=0, atol=1e-10):
        raise ValueError("Peak-hour and other-hour contributions do not reconstruct the total reduction")
    return reference, np.asarray(simulated), error, mae, hourly_gain, parts, peak


def class_profiles(results, reference, profiles):
    """Measure both classes as contributions to the same fleet-day denominator."""
    def extract(record):
        return np.asarray([record["hourly_energy_share_by_role"][r] for r in ROLES], dtype=float)

    observed = extract(results["observations"])
    simulated = np.asarray([extract(results["arms"][policy]) for policy in POLICIES])
    if (observed.shape != (2, 24) or simulated.shape != (3, 2, 24) or
            np.any(observed < 0) or np.any(simulated < 0) or
            not np.allclose(observed.sum(axis=0), reference, rtol=0, atol=1e-8) or
            not np.allclose(simulated.sum(axis=1), profiles, rtol=0, atol=1e-8)):
        raise ValueError("The two vehicle classes must reconstruct all 24 fleet shares for every policy")
    return observed, simulated


def decision_counts(ledger, arm):
    """Compare the actual choice with the SC-MNL mode on that same feasible menu."""
    selector = arm["selector"]
    if hashlib.sha256(ledger.read_bytes()).hexdigest() != selector["ledger_sha256"]:
        raise ValueError("The decision log does not match the full-day run in Table 8")
    counts = np.zeros((len(ROLES), 2, 2), dtype=int)
    drivers, keys, changed_drivers = set(), set(), set()
    exact_matches = 0
    with ledger.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            options = row["options"]
            if len(options) <= 1:
                continue
            event = (row["agent"], row["time"], row["index"])
            if event in keys:
                raise ValueError(f"Duplicate choice event: {event}")
            keys.add(event)
            drivers.add(row["agent"])
            best = max(opt["utility"] for opt in options)
            modes = [opt["station"] for opt in options if opt["utility"] == best]
            actual = row["chosen"]
            if len(modes) != 1 or actual not in [opt["station"] for opt in options]:
                raise ValueError(f"Ambiguous SC-MNL mode or infeasible recorded action: {event}")
            modal, = modes
            role = list(ROLES).index(row["role"])
            counts[role, int(modal is not None), int(actual is not None)] += 1
            if modal == actual:
                exact_matches += 1
            else:
                changed_drivers.add(row["agent"])
    if (len(keys) != arm["model_calls"] or len(keys) != selector["eligible_choices"] or
            len(drivers) != selector["unique_drivers"] or
            exact_matches != selector["choices"]["chosen_modal"] or
            len(changed_drivers) != selector["drivers_ever_nonmodal"]):
        raise ValueError("Recounted choices do not reconcile with the run manifest")
    return counts, len(drivers), len(changed_drivers), exact_matches


def write_source(path, reference, profiles, error, hourly_gain, peak, observed_classes, simulated_classes):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("strategy", "hour_start", "observed_peak_hour", "observed_daily_energy_share_pct",
                         "simulated_daily_energy_share_pct", "signed_error_pp", "absolute_error_pp",
                         "contribution_to_daily_mae_reduction_pct_of_sc_mnl",
                         "observed_private_fleet_share_pct", "simulated_private_fleet_share_pct",
                         "observed_operating_fleet_share_pct", "simulated_operating_fleet_share_pct"))
        for row, label in enumerate(POLICIES.values()):
            for hour in HOURS:
                writer.writerow((label, int(hour), int(hour == peak), reference[hour], profiles[row, hour],
                                 error[row, hour], abs(error[row, hour]), hourly_gain[row, hour],
                                 observed_classes[0, hour], simulated_classes[row, 0, hour],
                                 observed_classes[1, hour], simulated_classes[row, 1, hour]))


def write_decisions(path, counts):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sc_mnl_most_probable_action", "matched_llm_executed_action",
                         "private_decisions", "operating_decisions", "total_decisions"))
        actions = ("continue", "go_charge")
        for row, modal in enumerate(actions):
            for col, actual in enumerate(actions):
                cell = counts[:, row, col]
                writer.writerow((modal, actual, *cell, cell.sum()))


def policy_axis(ax):
    ticks = (POLICIES["sc_mnl"], POLICIES["qwen_shared"].replace("-", "-\n", 1),
             POLICIES["dual"].replace(" ", "\n", 1))
    ax.set_xticks(range(len(POLICIES)), labels=ticks)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.spines["left"].set_visible(True)
    ax.tick_params(axis="y", length=2, width=.5, color=AXIS)


def top_key(ax, handles):
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.095),
              borderaxespad=0, ncols=2, columnspacing=1.1, handlelength=1.25,
              handletextpad=.38, fontsize=6.3)


def draw_classes(ax, errors):
    # Both series are contributions to the whole fleet's daily energy share.
    x = np.arange(len(POLICIES))
    handles = []
    for values, name, color, marker, shift in zip(
        errors.T, ROLES.values(), (PRIVATE_COLOR, OPERATING_COLOR), ("o", "s"), (5, -6)
    ):
        line, = ax.plot(x, values, color=color, marker=marker, ms=4, lw=1.25, label=name)
        handles.append(line)
        for i, value in enumerate(values):
            ax.annotate(f"{value:.2f}", (i, value), xytext=(0, shift), textcoords="offset points",
                        ha="center", va="bottom" if shift > 0 else "top", color=color, fontsize=6.6)
    ymax = max(.4, .4 * np.ceil((errors.max() + .10) / .4))
    ax.set(xlim=(-.28, len(x) - .72), ylim=(0, ymax), yticks=np.arange(0, ymax + .01, .4),
           ylabel="Hourly energy-share MAE (pp) ↓")
    policy_axis(ax)
    top_key(ax, handles)


def draw_reduction(ax, parts, peak):
    x = np.arange(len(POLICIES))
    positive, negative = np.zeros(len(parts)), np.zeros(len(parts))
    for values, fill, label_color in zip(parts.T, (PEAK_FILL, OTHER_FILL), ("white", INK)):
        bottom = np.where(values >= 0, positive, negative)
        ax.bar(x, values, bottom=bottom, width=.54, color=fill, linewidth=0)
        for i, value in enumerate(values):
            if abs(value) >= 3:
                ax.text(i, bottom[i] + value / 2, f"{value:.2f}", fontsize=6.4,
                        ha="center", va="center", color=label_color)
        positive += np.maximum(0, values)
        negative += np.minimum(0, values)
    ymax = max(5., 5. * np.ceil((positive.max() + 3.) / 5.))
    ymin = min(0., 5. * np.floor(negative.min() / 5.))
    ax.axhline(0, color=AXIS, lw=.55)
    ax.plot(0, 0, marker="o", ms=3.1, mfc="white", mec=AXIS, mew=.65, clip_on=False)
    for i, total in enumerate(parts.sum(axis=1)):
        label = f"{total:.2f}%" if abs(total) > 1e-10 else "0%"
        ax.annotate(label, (i, positive[i]), xytext=(0, 3.3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax.set(xlim=(-.48, len(x) - .52), ylim=(ymin, ymax), yticks=np.arange(ymin, ymax + 1., 5.),
           ylabel="MAE reduction vs SC-MNL (%) ↑")
    policy_axis(ax)
    top_key(ax, [Patch(facecolor=PEAK_FILL, label=f"{peak:02d}:00–{peak + 1:02d}:00"),
                 Patch(facecolor=OTHER_FILL, label="Other 23 h")])


def draw_decisions(ax, counts, n_drivers):
    # Axis order: SC-MNL's most probable action by row, executed LLM action by column.
    totals = counts.sum(axis=0)
    for r in range(2):
        for c in range(2):
            private, operating = counts[:, r, c]
            disagreed = r != c
            fill = "#d8e9e4" if disagreed else "#f0f3f3"
            ax.add_patch(Rectangle((c - .495, r - .495), .99, .99, ec="white", lw=1.1, fc=fill))
            ax.text(c, r - .115, f"{totals[r, c]}", ha="center", va="center",
                    color="#155c52" if disagreed else INK, fontsize=11, weight="bold")
            ax.text(c, r + .19, f"Operating {operating}\nPrivate {private}",
                    ha="center", va="center", fontsize=5.95, color=INK, linespacing=1.16)
    actions = ("Continue trip", "Select station")
    ax.set(xlim=(-.5, 1.5), ylim=(1.5, -.5), xticks=(0, 1), yticks=(0, 1),
           xticklabels=actions, yticklabels=actions, xlabel=f'{POLICIES["qwen_shared"]} actual choice',
           ylabel="SC-MNL modal choice")
    ax.tick_params(axis="both", length=0, pad=3)
    ax.spines["bottom"].set_visible(False)
    ax.text(0, 1.15, f"{totals.sum():,} decisions from {n_drivers} drivers", transform=ax.transAxes,
            va="center", ha="left", fontsize=6.7, color="#41515b")


def set_style():
    mpl.rcParams.update({"font.family": ["Arial", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none", "ps.fonttype": 42,
                         "axes.unicode_minus": True, "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": AXIS, "axes.linewidth": .55,
                         "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
                         "axes.labelpad": 4, "xtick.color": AXIS, "ytick.color": INK,
                         "xtick.labelcolor": INK, "xtick.labelsize": 6.3,
                         "ytick.labelsize": 6.3, "xtick.major.size": 2.5, "xtick.major.width": .55,
                         "ytick.major.size": 0, "ytick.major.pad": 2.7,
                         "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white"})


def three_panel_layout():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    fig.subplots_adjust(left=13 / WIDTH_MM, right=180 / WIDTH_MM, bottom=16 / HEIGHT_MM,
                        top=55.5 / HEIGHT_MM, wspace=.42)
    return fig, axes


def main(results_file, output_dir, ledger_file):
    from audit_panel_alignment import require_matplotlib_panel_alignment
    sys.path.insert(0, str(ARCHIVE / "figure8" / "bc_options"))
    from manuscript_subcaptions import export_with_subcaptions

    results = json.loads(results_file.read_text(encoding="utf-8"))
    reference, profiles, error, mae, hourly_gain, parts, peak = compare_workday(results)
    observed_classes, simulated_classes = class_profiles(results, reference, profiles)
    class_maes = np.abs(simulated_classes - observed_classes).mean(axis=2)
    counts, n_drivers, changed_drivers, matches = decision_counts(ledger_file, results["arms"]["qwen_shared"])
    output_dir.mkdir(parents=True, exist_ok=True)
    qa = output_dir / "figure6_qa"
    qa.mkdir(exist_ok=True)
    output = output_dir / "Figure_6_workday"
    set_style()
    fig, axes = three_panel_layout()
    draw_classes(axes[0], class_maes)
    draw_reduction(axes[1], parts, peak)
    draw_decisions(axes[2], counts, n_drivers)

    alignment = require_matplotlib_panel_alignment(
        fig, axes=axes, panel_ids=["a", "b", "c"], row_groups=[["a", "b", "c"]], strict=True,
        tolerance_pt=1.5, gutter_tolerance_pt=1.5)
    fonts = WORKSPACE / "dual-system-返修-稿子/tmp/word_fidelity_20261120/fonts"
    ttf = fonts / "ttf/sfss0800-7.970.ttf"
    alignment["subcaptions"] = export_with_subcaptions(
        fig, axes, SUBCAPTIONS, output, WORKSPACE / "dual_system.pdf", ttf, row_sizes=(3,),
        source_type1=fonts / "type1/sfss0800.pfb",
    )
    (qa / "Figure_6_workday.alignment.json").write_text(json.dumps(alignment, indent=2) + "\n", encoding="utf-8")
    with Image.open(output.with_suffix(".png")) as raster:
        raster.save(output.with_suffix(".tiff"), dpi=(600, 600), compression="tiff_lzw")
    plt.close(fig)
    hourly_csv = output.with_name(output.name + "_source.csv")
    choice_csv = output.with_name("Figure_6_decision_source.csv")
    write_source(hourly_csv, reference, profiles, error, hourly_gain, peak, observed_classes, simulated_classes)
    write_decisions(choice_csv, counts)
    summary = {}
    for i, name in enumerate(POLICIES.values()):
        summary[name] = dict(class_mae_pp=dict(zip(ROLES.values(), class_maes[i].tolist())),
                             fleet_mae_pp=mae[i], class_error_cancellation_pp=class_maes[i].sum() - mae[i],
                             peak_hour=peak, peak_signed_error_pp=error[i, peak],
                             remaining_23h_mae_pp=float(np.abs(error[i, HOURS != peak]).mean()),
                             reduction_percent_of_sc_mnl=dict(peak=parts[i, 0], remaining=parts[i, 1],
                                                              total=parts[i].sum()))
    audit = dict(case=results["case"], workday_hours=24, vehicles_per_policy=320,
                 run_manifests={label: results["arms"][key]["manifest_sha256"] for key, label in POLICIES.items()},
                 matched_run_receipt=results["arms"]["qwen_shared"]["selector"],
                 class_reference="Empirical seven-city working-day curves with fixed scenario energy weights.",
                 class_denominator="All hours and both classes of the respective fleet-day energy total.",
                 policies=summary, decision_rows="SC-MNL most probable feasible action on the LLM trajectory",
                 decision_columns="Actual matched LLM action on the same menu",
                 decision_records=int(counts.sum()), unique_drivers=n_drivers, different_drivers=changed_drivers,
                 exact_action_agreements=matches, different_actions=int(counts.sum() - matches),
                 all_choice_cells=counts.sum(axis=0).tolist(),
                 operating_choice_cells=counts[1].tolist(), private_choice_cells=counts[0].tolist(),
                 size_mm=[WIDTH_MM, HEIGHT_MM],
                 sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (results_file, ledger_file, hourly_csv, choice_csv, output.with_suffix(".pdf"))})
    (qa / "verification.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=HERE / "workday_results.json")
    cli.add_argument("--output-dir", type=Path, default=HERE)
    cli.add_argument("--choices", type=Path, help="Matched LLM choice ledger associated with the results file")
    default_tools = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
    cli.add_argument("--audit-tools", type=Path, default=os.environ.get("NATURE_FIGURE_AUDIT_TOOLS", default_tools),
                     help="Directory containing audit_panel_alignment.py, if it is outside PYTHONPATH")
    args = cli.parse_args()
    if args.audit_tools is not None:
        sys.path.insert(0, str(args.audit_tools))
    main(args.results, args.output_dir, args.choices or args.results.parent / "qwen_42" / "choices.jsonl")
