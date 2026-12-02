"""Redraw Figure 8 from the 37-node, 320-vehicle Table 5 decision traces."""

from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
import numpy as np


HERE = Path(__file__).resolve().parent
SUMMARY = HERE.parent / "table5_data.json"
sys.path.insert(0, str(HERE.parent / "source"))
from scripts.paper_tables import read_rows, validate_reply_trace


DAY_MINUTES = 24 * 60
RASTER_SEED = 42
ROLES = ("COMMUTER", "GIG_WORKER")
ROLE_LABELS = {"COMMUTER": "Commuters", "GIG_WORKER": "Gig workers"}
ROLE_COLORS = {"COMMUTER": "#A6462C", "GIG_WORKER": "#0A6891"}
ROLE_STYLES = {"COMMUTER": (0, (3.2, 1.7)), "GIG_WORKER": "-"}
INK = "#20272D"
MUTED = "#495660"
GRID = "#DAE1E6"
SIZE_MM = (183, 126)
CLOCK_TICKS = tuple(range(0, 25, 4))
STEM = "Figure_8_cognitive_decision_triggers"


def elapsed_minute(clock):
    hour, minute = map(int, clock.split(":"))
    # Each timestamp labels the completed minute. Day 1 00:00 is 24:00.
    return hour * 60 + minute or DAY_MINUTES


def read_run(entry, cohort_size):
    path = Path(entry["manifest"])
    manifest = json.loads(path.read_text(encoding="utf-8"))
    settings = manifest["scientific_settings"]
    simulation = settings["simulation"]
    vehicles = set(manifest["decision_population"]["selected_vehicle_ids"])
    if (manifest["status"] != "completed" or manifest["kind"] != "live_llm"
            or manifest["runtime"]["seed"] != entry["seed"] or manifest["reused_replies"]
            or manifest["completed_steps"] != DAY_MINUTES or simulation["days"] != 1
            or (simulation["start_hour"], simulation["end_hour"], simulation["step_minutes"]) != (0, 24, 1)
            or settings["ablation"]["baseline_mode"] != "full" or len(vehicles) != cohort_size):
        raise ValueError(f"Expected the complete Table 5 dual-system run: {path}")

    zones = ElementTree.parse(manifest["inputs"]["taz_file"]["path"])
    if simulation["traffic_engine"] != "sumo" or len(zones.findall("taz")) != 37:
        raise ValueError(f"Expected the 37-node SUMO scenario: {path}")

    folder = path.parent
    validate_reply_trace(folder, manifest)
    usage = read_rows(folder, "llm_usage")
    attempts = manifest["operations_by_day"]["1"]["api_attempts"]
    if (Counter(row["Call_Type"] for row in usage) != entry["calls_by_type"]
            or len(usage) != entry["successful_calls"] or attempts != entry["api_attempts"]
            or any(row["Day"] != "1" or row["Agent_ID"] not in vehicles for row in usage)):
        raise ValueError(f"API usage differs from Table 5: {folder}")
    decisions = Counter((row["Agent_ID"], elapsed_minute(row["Time"]))
                        for row in usage if row["Call_Type"] == "decision")

    roles = {}
    flags = Counter()
    recorded_minutes = Counter()
    with (folder / "agent_trajectories.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        fields = next(rows)
        agent_col, role_col, day_col, time_col, thinking_col = (
            fields.index(name) for name in ("Agent_ID", "Role", "Day", "Time", "Is_Thinking")
        )
        for row in rows:
            agent = row[agent_col]
            if agent not in vehicles:
                continue
            role = row[role_col]
            if row[day_col] != "1" or roles.setdefault(agent, role) != role:
                raise ValueError(f"Unexpected day or role in the vehicle trace: {folder}")
            recorded_minutes[agent] += 1
            if row[thinking_col] == "1":
                flags[agent, elapsed_minute(row[time_col])] += 1

    if (recorded_minutes != dict.fromkeys(vehicles, DAY_MINUTES)
            or set(roles.values()) != set(ROLES) or flags != decisions
            or any(count != 1 for count in decisions.values())):
        raise ValueError(f"Vehicle trajectories and System 2 decision activations differ: {folder}")
    return roles, sorted(decisions)


def read_table5():
    table = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if table["policy_vehicles"] != 320 or len(table["seeds"]) != 5 or table["n"] != 5:
        raise ValueError("Expected the 320-vehicle Table 5 cohort")
    events_by_seed = {}
    for entry in table["seeds"]:
        run_roles, decisions = read_run(entry, table["policy_vehicles"])
        if not events_by_seed:
            roles = run_roles
        if run_roles != roles or entry["seed"] in events_by_seed:
            raise ValueError("Expected distinct seeds run on the same vehicle cohort")
        events_by_seed[entry["seed"]] = decisions
    return roles, events_by_seed


def hourly_profile(roles, events_by_seed):
    role_sizes = Counter(roles.values())
    rates = {role: [] for role in ROLES}
    for events in events_by_seed.values():
        counts = Counter((roles[agent], (minute - 1) // 60) for agent, minute in events)
        for role in ROLES:
            rates[role].append([100 * counts[role, hour] / role_sizes[role] for hour in range(24)])
    return {role: np.array(rates[role]) for role in ROLES}


def panel_heading(axis, label, title):
    scale = axis.figure.dpi_scale_trans
    label_transform = axis.transAxes + ScaledTranslation(-14 / 72, 8.2 / 72, scale)
    title_transform = axis.transAxes + ScaledTranslation(0, 8.2 / 72, scale)
    axis.text(0, 1, label, transform=label_transform, fontsize=8.5, fontweight="bold", va="baseline")
    axis.text(0, 1, title, transform=title_transform, fontsize=8, fontweight="bold", va="baseline")
    return title_transform


def draw_rates(axis, rates):
    panel_heading(axis, "a", "Hourly trigger rates")
    hour_edges = np.arange(25)
    for role in ROLES:
        center = rates[role].mean(axis=0)
        spread = rates[role].std(axis=0, ddof=1)
        lower = np.maximum(0, center - spread)
        upper = center + spread
        axis.fill_between(hour_edges, np.r_[lower, lower[-1]], np.r_[upper, upper[-1]], step="post",
                          color=ROLE_COLORS[role], alpha=.15, linewidth=0, zorder=2)
        axis.stairs(center, hour_edges, baseline=None, color=ROLE_COLORS[role],
                    linestyle=ROLE_STYLES[role], linewidth=1.18, zorder=3)

    axis.set(ylim=(-.32, 20), yticks=[0, 5, 10, 15, 20], ylabel="Triggers per 100 vehicles")
    axis.yaxis.grid(True, linewidth=.42, color=GRID)
    axis.tick_params(axis="x", bottom=False, labelbottom=False)
    handles = [Line2D([], [], color=ROLE_COLORS[role], linestyle=ROLE_STYLES[role], linewidth=1.18,
                      label=ROLE_LABELS[role]) for role in ROLES]
    axis.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.05), frameon=False,
                ncol=2, handlelength=2.2, columnspacing=1.65, borderaxespad=0, fontsize=7)


def draw_raster(axis, roles, events):
    title_transform = panel_heading(axis, "b", "Trigger times by vehicle")
    axis.text(1, 1, f"Seed {RASTER_SEED}", transform=title_transform, ha="right", va="baseline",
              fontsize=7, color=MUTED)

    positions = {}
    start = 0
    for role in ROLES:
        agents = sorted(agent for agent in roles if roles[agent] == role)
        stop = start + len(agents)
        positions.update(zip(agents, range(start, stop)))
        axis.hlines(np.arange(start, stop), 0, 24, color="#E1E7EA", linewidth=.11, zorder=1)
        axis.plot([-.007, -.007], [start - .5, stop - .5], transform=axis.get_yaxis_transform(),
                  linewidth=1, color=ROLE_COLORS[role], solid_capstyle="butt", clip_on=False)
        axis.text(-.025, (start + stop - 1) / 2, ROLE_LABELS[role], transform=axis.get_yaxis_transform(),
                  ha="right", va="center", fontsize=7.4, color=INK)
        start = stop + 7

    for role in ROLES:
        segments = [[(minute / 60, positions[agent] - .98), (minute / 60, positions[agent] + .98)]
                    for agent, minute in events if roles[agent] == role]
        axis.add_collection(LineCollection(segments, colors=ROLE_COLORS[role], linewidths=.74,
                                           capstyle="butt", zorder=3))

    axis.set(ylim=(max(positions.values()) + 1.5, -1.5), yticks=[], xlabel="Time of day")
    axis.spines["left"].set_visible(False)


def build_figure(roles, events_by_seed):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": .55,
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 5,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .55, "ytick.major.width": .55,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    width, height = SIZE_MM
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    left, right = 26, 177.5
    rates = fig.add_axes((left / width, 83 / height, (right - left) / width, 32 / height), label="a")
    raster = fig.add_axes((left / width, 14 / height, (right - left) / width, 59 / height),
                          sharex=rates, label="b")

    for axis in (rates, raster):
        axis.set_axisbelow(True)
        axis.set_xlim(-.12, 24.12)
        axis.set_xticks(CLOCK_TICKS, [f"{hour:02d}:00" for hour in CLOCK_TICKS])
        axis.tick_params(pad=3.5)
        axis.xaxis.grid(True, linewidth=.42, color=GRID, zorder=0)

    draw_rates(rates, hourly_profile(roles, events_by_seed))
    draw_raster(raster, roles, events_by_seed[RASTER_SEED])
    return fig


def caption(run_count, vehicle_count):
    return (
        "Figure 8. Temporal distribution of cognitive decision triggers across heterogeneous agent populations. "
        "(a) Hourly System 2 decision activations per 100 vehicles of each driver type in the 37-node SUMO scenario. "
        f"Lines show the mean across the {run_count} dual-system runs in Table 5. Shading shows ±1 sample "
        "standard deviation, with the lower bound clipped at zero. Bins include the hour-ending minute. "
        f"(b) Minute-level activation times for all {vehicle_count} policy-controlled vehicles in the seed-{RASTER_SEED} "
        "run. Each row represents one vehicle, ordered by identifier within its driver type. Each vertical "
        "mark denotes a logged System 2 decision activation. Table 5 also counts reflection, schedule updates "
        "and retry attempts.\n"
    )


def main():
    roles, events_by_seed = read_table5()
    fig = build_figure(roles, events_by_seed)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(HERE / f"{STEM}.{extension}", dpi=600)
    plt.close(fig)
    (HERE / f"{STEM}.caption.txt").write_text(caption(len(events_by_seed), len(roles)), encoding="utf-8")
    totals = [len(events) for events in events_by_seed.values()]
    print(f"System 2 activations per seed: {dict(zip(events_by_seed, totals))}")
    print(f"Mean ± sample SD activations per run: {mean(totals):.1f} ± {stdev(totals):.1f}")


if __name__ == "__main__":
    main()
