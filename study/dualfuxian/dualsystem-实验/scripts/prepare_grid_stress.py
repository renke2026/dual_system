"""Create a reproducible feeder stress case at a specified station bus and time."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, time
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.env.grid import GridTopology
from src.env.solver import PowerFlowSolver


def minutes(value):
    clock = time.fromisoformat(value)
    if clock.second or clock.microsecond:
        raise ValueError("Use whole-minute load boundaries")
    return clock.hour * 60 + clock.minute


def pick_active_window(baseline, width):
    manifest = json.loads((baseline / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or manifest["scientific_settings"]["ablation"]["baseline_mode"] != "pure_rule":
        raise ValueError("Select the feeder window from a completed rule-only baseline")
    station_file = manifest["inputs"]["station_file"]["path"]
    buses = {station.attrib["name"]: station.attrib["bus"] for station in ET.parse(station_file).getroot()}
    usage = defaultdict(lambda: [0.0] * 1440)
    with (baseline / "charging_events.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Day"] != "1" or row["Session_End_Status"] != "completed" or not row["First_Positive_Power"]:
                continue
            start = datetime.fromisoformat(row["First_Positive_Power"])
            end = datetime.fromisoformat(row["Disconnected_At"])
            first = start.hour * 60 + start.minute
            stop = min(1440, first + math.ceil((end - start).total_seconds() / 60))
            if stop > first:
                energy = float(row["Energy_kWh"]) / (stop - first)
                bus = buses[row["Station_ID"]]
                for minute in range(first, stop):
                    usage[bus][minute] += energy
    if not usage:
        raise ValueError("The baseline contains no completed positive-power sessions")
    bus, first, exposure = max(
        ((bus, start, sum(kw[start:start + width])) for bus, kw in sorted(usage.items())
         for start in range(1440 - width)), key=lambda row: row[2],
    )
    label = lambda minute: f"{minute // 60:02d}:{minute % 60:02d}"
    return bus, label(first), label(first + width), exposure


def prepare(args):
    first, last = minutes(args.start), minutes(args.end)
    if first >= last or not 0.8 < args.target < 1.0:
        raise ValueError("Specify a within-day stress interval and an undervoltage target")
    grid = GridTopology(str(args.grid))
    solver = PowerFlowSolver(grid, base_mva=grid.sb_mva, strict=True)
    center = (first + last) // 2
    base_p = {name: float(bus.pd_array[center]) for name, bus in grid.buses.items()}
    base_q = {name: float(bus.qd_array[center]) for name, bus in grid.buses.items()}
    reactive_ratio = sum(base_q.values()) / sum(base_p.values())

    def solve(extra_mw):
        p, q = base_p.copy(), base_q.copy()
        p[args.bus] += extra_mw
        q[args.bus] += extra_mw * reactive_ratio
        voltage = solver.solve(p, q)[args.bus]
        if solver.status not in ("optimal", "optimal_inaccurate") or not math.isfinite(voltage):
            raise ValueError(f"Load probe gave invalid power flow at {extra_mw} MW: {solver.status}")
        return voltage

    initial, probe = solve(0), solve(1)
    response = initial ** 2 - probe ** 2
    if initial <= args.target or response <= 0:
        raise ValueError("The specified bus must be nominal and sensitive to an additional load")
    extra = (initial ** 2 - args.target ** 2) / response
    voltage = solve(extra)
    if abs(voltage - args.target) > 0.001:
        raise ValueError("The available linear feeder model did not reach the target")

    tree = ET.parse(args.grid)
    element = next(bus for bus in tree.getroot().findall("bus") if bus.attrib["ID"] == args.bus)
    bus = grid.buses[args.bus]
    for field, baseline, increment in (
        ("Pd", bus.pd_array, extra), ("Qd", bus.qd_array, extra * reactive_ratio),
    ):
        previous = element.find(field)
        if previous is not None:
            element.remove(previous)
        profile = ET.SubElement(element, field)
        for minute, value in enumerate(baseline):
            load = value + (increment if first <= minute < last else 0.0)
            ET.SubElement(profile, "item", time=str(minute * 60), value=f"{load:.12g}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    tree.write(args.output, encoding="utf-8", xml_declaration=True)
    facts = dict(
        nominal_grid_sha256=sha256(args.grid.read_bytes()).hexdigest(), bus=args.bus,
        start=args.start, end=args.end, disturbance_mw=extra,
        disturbance_mvar=extra * reactive_ratio, nominal_bus_voltage_pu=initial,
        stressed_bus_voltage_pu_without_ev=voltage,
        line_limits_exceeded_in_load_probe=solver.line_limit_violations,
        scope="Engineered background-load intervention, fixed before evaluating decision policies",
    )
    if args.baseline is not None:
        facts["window_from_rule_baseline"] = str(args.baseline.resolve())
        facts["rule_session_energy_in_window_kwh"] = args.window_energy
    args.output.with_suffix(".json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(facts, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--bus")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--baseline", type=Path, help="Select an active feeder window from a rule-only run")
    parser.add_argument("--window-minutes", type=int, default=40)
    parser.add_argument("--target", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.baseline is not None:
        if any((args.bus, args.start, args.end)) or not 0 < args.window_minutes < 1440:
            parser.error("Use an explicit feeder window or select a within-day window from a baseline")
        args.bus, args.start, args.end, args.window_energy = pick_active_window(args.baseline, args.window_minutes)
    elif not all((args.bus, args.start, args.end)):
        parser.error("Specify --bus, --start and --end, or use --baseline")
    prepare(args)


if __name__ == "__main__":
    main()
