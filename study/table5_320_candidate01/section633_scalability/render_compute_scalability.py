"""Compare full-day runtime per assigned EV and daily token budgets for three LLM policies."""
import csv
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path

from estimate_event import donor_weights
from evaluate_scaling import roster
from render_scalability import INK, RUST, TEAL, plt, require_matplotlib_panel_alignment, style, style_panel
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from run_scaling import CASE, ROOT, SIZES, read, sha


OUT = ROOT / "compute" / "three_policies"
PURE = "#62677a"
STAGES = ("decision", "reflection_evolution", "reflection_schedule")
LEGEND = dict(loc="upper left", bbox_to_anchor=(-.012, -.261), ncols=2,
              borderaxespad=0, borderpad=0, handlelength=1.65, handletextpad=.48, columnspacing=1.2)


def measured_clock(run):
    manifest_path = Path(run["manifest"])
    manifest = read(manifest_path)
    if (sha(manifest_path) != run["manifest_sha256"] or manifest["status"] != "completed"
            or manifest["completed_steps"] != 1440 or manifest["runtime"]["seed"] != 42):
        raise ValueError(f"Cannot verify the full-day run in {manifest_path}")
    seconds = manifest["world_init_s"] + manifest["controller_wall_s"]
    if not isclose(seconds, run["total_wall_s"], abs_tol=1e-6):
        raise ValueError(f"Full-day timers do not reconcile in {manifest_path}")
    return seconds


def read_token_ledger(run):
    manifest_path = Path(run["manifest"])
    manifest = read(manifest_path)
    ledger = manifest_path.with_name("llm_usage.csv")
    by_driver = defaultdict(Counter)
    totals, calls = Counter(), Counter()
    with ledger.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            k = row["Call_Type"]
            prompt = int(row["Prompt_Tokens"])
            completion = int(row["Completion_Tokens"])
            count = prompt + completion
            if row["Day"] != "1" or k not in STAGES or count != int(row["Total_Tokens"]):
                raise ValueError(f"Unexpected call or token record in {ledger}")
            calls[k] += 1
            usage = {k: count, "prompt": prompt, "completion": completion, "replies": 1}
            totals.update(usage)
            by_driver[row["Agent_ID"]].update(usage)
    # Length-limited attempts are metered in the daily manifest, without a driver or stage ID.
    ops = manifest["operations_by_day"]["1"]
    discarded = (ops.get("discarded_prompt_tokens", 0), ops.get("discarded_completion_tokens", 0))
    work = run["inference"]
    if (tuple(calls[k] for k in STAGES) != (work["daytime_decisions"], work["nightly_evolution"], work["nightly_schedule"])
            or set(by_driver) != set(manifest["decision_population"]["selected_vehicle_ids"])
            or totals["replies"] != work["captured_replies"]
            or totals["prompt"] + discarded[0] != work["prompt_tokens"]
            or totals["completion"] + discarded[1] != work["completion_tokens"]):
        raise ValueError(f"Stage totals do not match the audited run in {ledger}")
    return totals, by_driver, discarded


def token_budget(usage, discarded=(0, 0)):
    prompt = usage["prompt"] + discarded[0]
    completion = usage["completion"] + discarded[1]
    if sum(usage[k] for k in STAGES) + sum(discarded) != prompt + completion:
        raise ValueError("Charged prompt and completion tokens do not reconcile with the call stages")
    night = usage["reflection_evolution"] + usage["reflection_schedule"]
    return dict(decision_tokens=usage["decision"], reflection_tokens=usage["reflection_evolution"],
                planning_tokens=usage["reflection_schedule"], night_tokens=night, discarded_tokens=sum(discarded),
                prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)


def event_token_projection(target, strata, by_driver, totals, discarded):
    """Use shared EVs directly and represent added EVs using the original eight sampling strata."""
    weights = donor_weights(target, set(by_driver), strata)
    projected = Counter()
    for driver, weight in weights.items():
        projected.update({k: weight * v for k, v in by_driver[driver].items()})
    # The identities of the discarded attempts are unknown. Scale those tokens using the
    # observed discard cost per completed reply, retaining them separately from stage totals.
    reply_ratio = projected["replies"] / totals["replies"]
    return token_budget(projected, tuple(round(value * reply_ratio) for value in discarded))


def pure_probe_rates(reference_manifest):
    """Effective wall seconds and billed input/output tokens per request in the Table 5 probe."""
    probe = read(CASE / "pure_llm_estimate.json")
    manifest = read(Path(probe["source_manifest"]))
    batches = probe["probe_batches"]
    requests = sum(b["calls"] for b in batches)
    seconds = sum(b["batch_wall_s"] for b in batches)
    if (manifest["status"] != "completed" or manifest["reused_replies"] != 0
            or manifest["effective_local_server"] != reference_manifest["effective_local_server"]
            or manifest["runtime"]["concurrency"] != reference_manifest["runtime"]["concurrency"]
            or requests != probe["probe_requests"] or requests != probe["actual_request_attempts"]
            or not isclose(seconds, probe["sampled_model_batch_wall_s"]) or requests <= 0):
        raise ValueError("Pure LLM probe batches do not match the archived measurements or serving setup")
    rate = seconds / requests
    prompt_rate = sum(b["prompt_tokens"] for b in batches) / requests
    completion_rate = sum(b["completion_tokens"] for b in batches) / requests
    archived_seconds = probe["physical_overhead_wall_s"] + rate * probe["estimated_daily_api_calls"]
    calls = probe["estimated_daily_api_calls"]
    if (not isclose(archived_seconds, probe["estimated_wall_s"], abs_tol=0.01)
            or round(prompt_rate * calls) != probe["estimated_input_tokens"]
            or round(completion_rate * calls) != probe["estimated_output_tokens"]):
        raise ValueError("Cannot reproduce the 320-EV Pure LLM estimates in Table 5")
    return rate, prompt_rate, completion_rate


def timing_row(policy, basis, n, seconds, **values):
    if n <= 0 or not isfinite(seconds) or seconds <= 0:
        raise ValueError("Runtime normalisation and logarithmic axes require positive finite values")
    return dict(policy=policy, basis=basis, assigned_evs=n, wall_seconds=seconds,
                wall_hours=seconds / 3600, wall_s_per_assigned_ev=seconds / n, **values)


def figure_data():
    evidence = read(ROOT / "scalability_results.json")
    model = read(ROOT / "event_estimates.json")
    floor_run, = (r for r in evidence["full"] if r["n"] == 0)
    floor = measured_clock(floor_run)
    runs = sorted((r for r in evidence["full"] if r["n"]), key=lambda r: r["n"])
    event_run = evidence["event_anchor"]
    if (tuple(r["n"] for r in runs) != SIZES or tuple(r["n"] for r in model["rows"]) != SIZES
            or event_run["n"] != 320 or not isclose(floor, model["floor_s"])
            or model["source_day_sha256"] == event_run["manifest_sha256"]):
        raise ValueError("Incomplete scales or inconsistent event projection and validation runs")

    reference = read(Path(event_run["manifest"]))
    pure_seconds_per_call, prompt_rate, completion_rate = pure_probe_rates(reference)
    minutes_per_day = reference["runtime"]["steps_per_day"]
    event_usage, by_driver, discarded = read_token_ledger(event_run)
    fleet = reference["inputs"]["agents_file"]
    if sha(Path(fleet["path"])) != fleet["sha256"]:
        raise ValueError("The sampling frame differs from the event-triggered run")
    strata, ordered = roster(read(Path(fleet["path"])))
    anchor_n = event_run["n"]
    if set(ordered[:anchor_n]) != set(by_driver):
        raise ValueError("The observed event cohort differs from the scale experiment")
    event = timing_row("event_llm", "full_day_measurement", anchor_n, measured_clock(event_run),
                       token_basis="full_day_measurement", **token_budget(event_usage, discarded))
    pure, event_estimates, dual = [], [], []
    for run, timing in zip(runs, model["rows"], strict=True):
        n = run["n"]
        calls = minutes_per_day * n
        prompt, completion = round(prompt_rate * calls), round(completion_rate * calls)
        # The Pure LLM baseline queries every EV every minute and has no nightly stage.
        continuous = Counter(prompt=prompt, completion=completion, decision=prompt + completion)
        pure.append(timing_row("pure_llm", "short_probe_projection", n, floor + calls * pure_seconds_per_call,
                               token_basis="short_probe_projection", **token_budget(continuous)))
        # The runtime projection in A uses sampled serving times. B can sum tokens from all
        # 24 hours of event-policy receipts. The 320-EV token point is the measured calibration total.
        estimated = timing_row("event_llm", "sampled_trace_projection", n, timing["primary"]["total_wall_s"])
        if n != anchor_n:
            estimated.update(token_basis="stratified_320_ev_ledger_projection",
                             **event_token_projection(ordered[:n], strata, by_driver, event_usage, discarded))
        event_estimates.append(estimated)
        usage, assigned, lost = read_token_ledger(run)
        if set(ordered[:n]) != set(assigned):
            raise ValueError(f"Mismatched EVs at scale {n}")
        dual.append(timing_row("full", "full_day_measurement", n, measured_clock(run),
                               token_basis="full_day_measurement", **token_budget(usage, lost)))
    return pure, event_estimates, event, dual


def compare_policies(ax, pure, event_estimates, event, dual, *, field, divisor, unit, formats, labels_at_end=False):
    """Use the same method colors and evidence marks in both panels."""
    for rows, name, color, projected in (
        (pure, "Pure LLM", PURE, True), (event_estimates, "Event-triggered LLM", RUST, True),
        (dual, "Dual-system", TEAL, False),
    ):
        x = [r["assigned_evs"] for r in rows]
        y = [r[field] / divisor for r in rows]
        if not all(isfinite(v) and v > 0 for v in y):
            raise ValueError(f"Nonpositive or missing {field} in a log-scale curve")
        ax.plot(x, y, color=color, linewidth=1.35 if projected else 1.75,
                linestyle=(0, (3.6, 2.3)) if projected else "-",
                marker=None if projected else "o", markersize=4.2, zorder=3)
        label_index = -1 if labels_at_end else 0
        ax.annotate(name, (x[label_index], y[label_index]), xytext=(0, 4), textcoords="offset points",
                    ha="right" if labels_at_end else "left", va="bottom", color=color, fontsize=7.3, fontweight="bold")

    matched_size = event["assigned_evs"]
    point = (matched_size, event[field] / divisor)
    ax.plot(*point, marker="o", linestyle="none", color=RUST, markeredgecolor="white",
            markeredgewidth=.65, markersize=5.3, zorder=4)
    pure_match, = (r for r in pure if r["assigned_evs"] == matched_size)
    dual_match, = (r for r in dual if r["assigned_evs"] == matched_size)
    matched = (pure_match, event, dual_match)
    offset, ha, va = ((3, -4.5), "left", "top") if labels_at_end else ((0, 5), "center", "bottom")
    for row, color, precision in zip(matched, (PURE, RUST, TEAL), formats, strict=True):
        value = row[field] / divisor
        ax.annotate(f"{value:{precision}} {unit}", (matched_size, value), xytext=offset, textcoords="offset points",
                    ha=ha, va=va, color=color, fontsize=6.8)
    return matched


def runtime_panel(ax, pure, event_estimates, event, dual):
    ax.set_yscale("log")
    ax.set_ylim(1, 4200)
    ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Wall time per EV-day (s)")
    compare_policies(ax, pure, event_estimates, event, dual, field="wall_s_per_assigned_ev", divisor=1,
                     unit="s", formats=(",.0f", ".2f", ".2f"))
    keys = [Line2D([], [], ls="none", marker="o", color=INK, markersize=4),
            Line2D([], [], ls=(0, (3.6, 2.3)), color=INK, lw=1.25)]
    ax.legend(keys, ["Full-day measurement", "Projection"], **LEGEND)


def workload_panel(ax, pure, event_estimates, event, dual):
    ax.set_yscale("log")
    ax.set_ylabel("Input + output tokens per day (M)")
    ax.set_ylim(.065, 5600)
    ax.set_yticks([.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
    ax.yaxis.set_minor_locator(NullLocator())
    event_line = [event if r["assigned_evs"] == event["assigned_evs"] else r for r in event_estimates]
    matched = compare_policies(ax, pure, event_line, event, dual, field="total_tokens", divisor=1e6,
                               unit="M", formats=(".2f", ".3f", ".3f"), labels_at_end=True)
    ax.text(0, -.235, f'End-of-day share at {event["assigned_evs"]} EVs', transform=ax.transAxes,
            ha="left", va="top", fontsize=6.7)
    for x, name, color, row in zip((0, .275, .71), ("Pure LLM", "Event-triggered LLM", "Dual-system"),
                                  (PURE, RUST, TEAL), matched, strict=True):
        # Show only the precision supported by receipts with a known stage. At 320 EVs,
        # assigning all unclassified tokens to either stage gives the same rounded percentages.
        lo = round(100 * row["night_tokens"] / row["total_tokens"])
        hi = round(100 * (row["night_tokens"] + row["discarded_tokens"]) / row["total_tokens"])
        share = str(lo) if lo == hi else f"{lo}–{hi}"
        ax.text(x, -.317, f"{name} {share}%", transform=ax.transAxes, ha="left", va="top", color=color,
                fontsize=6.7)


def main():
    pure, event_estimates, event, dual = figure_data()
    OUT.mkdir(parents=True, exist_ok=True)
    qa = OUT / "qa"
    qa.mkdir(exist_ok=True)
    stem = OUT / "figure_scalability"
    style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 77 / 25.4))
    fig.subplots_adjust(left=.078, right=.98, top=.845, bottom=.24, wspace=.30)
    style_panel(axes[0], "a", "Runtime across decision policies")
    style_panel(axes[1], "b", "Daily inference workload")
    runtime_panel(axes[0], pure, event_estimates, event, dual)
    workload_panel(axes[1], pure, event_estimates, event, dual)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=["a", "b"], require_panel_labels=True,
                                       strict=True, tolerance_pt=1.5, json_out=qa / "alignment.json")
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=360)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    with (OUT / "figure_scalability_data.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dual[0]))
        writer.writeheader()
        writer.writerows([*pure, *event_estimates, event, *dual])


if __name__ == "__main__":
    main()
