"""Replay matched, measured nodal EV demand during an upstream voltage sag."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from run_day import CASE_ROOT, HERE, SEEDS, SOURCE


SAG_LEVELS = (.94, .93)
KINDS = {
    "off": (False, 10., .10),
    "mild": (True, 5., .30),
    "default": (True, 10., .10),
    "strong": (True, 15., .05),
    "higher_floor": (True, 10., .90),
}
MAIN_REPLAY_SEED = 42

sys.path.insert(0, str(SOURCE))
from config import CONFIG
from src.env.grid import GridTopology
from src.env.grid_manager import GridManager
from src.env.stations import FCS

# Use the verifier from the main study. Its nonlinear AC sweep is independent
# of the simulation solver, and it respects the physical units in the XML.
VERIFIER = CASE_ROOT.parent / "dualfuxian/dualsystem-实验/scripts"
sys.path.append(str(VERIFIER))
from verify_foundation_power import ac_sweep


def baseline(seed):
    path, = (CASE_ROOT / "runs" / f"seed{seed}").glob("attempt_*/results/*/run_manifest.json")
    m = json.loads(path.read_text(encoding="utf-8"))
    if (m["status"] != "completed" or m["completed_steps"] != 1440 or m["runtime"]["seed"] != seed
            or m["decision_population"]["policies"]["full"] != 320):
        raise ValueError(f"Unexpected nominal input trace {path}")
    for key in ("v_safe", "v_critical", "price_linear_high", "price_surge_exp", "price_max"):
        if m["scientific_settings"]["grid"][key] != getattr(CONFIG.grid, key):
            raise ValueError(f"Pricing differs from the nominal source at {key}")
    return path, m


def extract_requests(path, manifest, hour):
    grid_ref = manifest["inputs"]["grid_file"]
    grid_path = Path(grid_ref["path"])
    if hashlib.sha256(grid_path.read_bytes()).hexdigest() != grid_ref["sha256"]:
        raise ValueError("Feeder input changed")
    grid = GridTopology(str(grid_path))
    ids = tuple(grid.buses)
    start = hour * 60 - 1                  # Previous minute seeds the controller.
    stop = (hour + 1) * 60 + 2             # Include the recovery minute and its successor.
    interval = pd.read_csv(path.parent / "grid_intervals.csv")
    if len(interval) != 1440 or not interval.Curtailed_Charging_kWh.eq(0).all():
        raise ValueError("Use an intact, uncurtailed nominal day")
    window = interval.iloc[start:stop]
    times = [datetime.fromisoformat(t) for t in window.Start]
    buses = pd.read_csv(path.parent / "grid_bus_intervals.csv").pivot(index="End", columns="Bus_ID")
    nodal_p = buses["Load_MW"].loc[window.End, list(ids)].to_numpy()
    nodal_q = buses["Load_Mvar"].loc[window.End, list(ids)].to_numpy()
    base = np.asarray([grid.buses[b].pd_array[start:stop] for b in ids]).T
    base_q = np.asarray([grid.buses[b].qd_array[start:stop] for b in ids]).T
    requests = nodal_p - base
    if requests.min() < -1.e-8:
        raise ValueError("Nodal EV demand should be nonnegative")
    np.testing.assert_allclose(requests.sum(axis=1), window.Agent_Charging_MW + window.Background_Charging_MW, atol=5.e-8)
    np.testing.assert_allclose(nodal_q, base_q + CONFIG.solver.tan_phi * requests, atol=5.e-8)
    station_path = Path(manifest["inputs"]["station_file"]["path"])
    eq = {station.get("bus") for station in ET.parse(station_path).getroot() if station.get("bus")}
    active = [(i, b) for i, b in enumerate(ids) if requests[:, i].max() > 1.e-8]
    if not {bus for _, bus in active} <= eq:
        raise ValueError("A nodal demand cannot be matched to a charging bus")
    requests = np.where(requests > 1.e-8, requests, 0.)
    expected_v = buses["Voltage_pu"].loc[window.End, list(ids)].to_numpy()
    return grid_path, ids, active, times, requests, expected_v


def replay(grid_path, sag_grid, ids, active, times, requests, kind):
    enabled, slope, floor = KINDS[kind]
    CONFIG.ablation.disable_curtailment = not enabled
    CONFIG.grid.limit_slope, CONFIG.grid.limit_floor = slope, floor
    # Each receiver represents all requests on one station bus, with the same
    # limiter factor as the corresponding stations in the full simulator.
    stations = {b: FCS(b, b, b, 1, [(0, 1.)]) for _, b in active}
    receivers = SimpleNamespace(stations=stations)
    models = [GridManager(str(p), receivers, strict=True) for p in (grid_path, sag_grid)]
    models[1].price_history = models[0].price_history
    timeseries, physical = [], []
    for i, (time, demand) in enumerate(zip(times, requests, strict=True)):
        sag = 1 <= i <= 60
        manager = models[sag]
        supplied = demand.copy()
        floor_binds = 0
        for j, bus in active:
            station = stations[bus]
            supplied[j] *= station._grid_limit_factor
            if enabled and demand[j] > 1.e-8 and abs(station._grid_limit_factor - floor) < 1.e-10:
                floor_binds += 1
            station.interval_agent_kwh = supplied[j] * 1000 / 60
        manager.update_power_flow(time, interval_minutes=1)
        if manager.solver.status not in ("optimal", "optimal_inaccurate"):
            raise ValueError(f"Invalid stress power flow at {time}")
        p, q, v = manager.interval_bus_state
        ordered = lambda d: [d[b] for b in ids]
        physical.append((ordered(p), ordered(q), ordered(v)))
        curtailed = demand - supplied
        timeseries.append({
            "start": time.isoformat(), "sag": sag, "min_model_pu": min(v.values()),
            "min_charging_bus_model_pu": min(v[b] for _, b in active),
            "peak_price_multiplier": max(manager.calculate_price_multiplier().values()),
            "p_total_mw": sum(p.values()), "request_kw": demand.sum()*1000,
            "delivered_kw": supplied.sum()*1000, "withheld_kwh": curtailed.sum()*1000/60,
            "curtailed_bus_minutes": int(np.count_nonzero(curtailed > 1.e-9)),
            "floor_binding_bus_minutes": floor_binds,
            "min_factor_next_minute": 1.,
        })
        manager.apply_smart_charging()    # Limits calculated here apply in the following interval.
        timeseries[-1]["min_factor_next_minute"] = min(s._grid_limit_factor for s in stations.values())
    table = pd.DataFrame(timeseries)
    p, q, lin = np.moveaxis(np.asarray(physical), 1, 0)
    ac = np.empty_like(lin)
    overloaded = np.zeros(len(timeseries), dtype=np.int64)
    for sag in (False, True):
        mask = table.sag.eq(sag).to_numpy()
        ac[mask], _, currents, limits = ac_sweep(models[sag].topology, ids, p[mask], q[mask])
        overloaded[mask] = np.count_nonzero(currents > limits, axis=1)
    table["min_ac_pu"] = ac.min(axis=1)
    table["min_charging_bus_ac_pu"] = ac[:, [i for i, _ in active]].min(axis=1)
    table["undervoltage_bus_minutes_ac"] = (ac < CONFIG.grid.v_critical).sum(axis=1)
    table["ac_branch_limit_violations"] = overloaded
    table["max_model_ac_error_pu"] = np.abs(lin - ac).max(axis=1)
    return table, lin


def summarize(seed, voltage, kind, table):
    sag = table[table.sag]
    request = sag.request_kw.sum()/60
    withheld = sag.withheld_kwh.sum()
    np.testing.assert_allclose(sag.delivered_kw.sum()/60 + withheld, request)
    return dict(seed=seed, slack_pu=voltage, limiter=kind,
                requested_kwh=request, withheld_kwh=withheld, withheld_pct=100*withheld/request,
                active_minutes=int(sag.withheld_kwh.gt(1.e-8).sum()),
                bus_minutes_curtailed=int(sag.curtailed_bus_minutes.sum()),
                floor_binding_bus_minutes=int(sag.floor_binding_bus_minutes.sum()),
                min_ac_pu=sag.min_ac_pu.min(), min_charging_bus_ac_pu=sag.min_charging_bus_ac_pu.min(),
                below_threshold_minutes=int(sag.min_ac_pu.lt(CONFIG.grid.v_critical).sum()),
                undervoltage_bus_minutes=int(sag.undervoltage_bus_minutes_ac.sum()),
                max_ac_error_pu=sag.max_model_ac_error_pu.max(),
                branch_limit_violations=int(sag.ac_branch_limit_violations.sum()),
                peak_total_mw=sag.p_total_mw.max(), peak_price_multiplier=sag.peak_price_multiplier.max(),
                first_recovery_minute_withheld_kwh=table.loc[61, "withheld_kwh"])


def base_load_only(grid_path, ids, hour):
    """Solve the same sag with all EV injections set to zero."""
    grid = GridTopology(str(grid_path))
    window = slice(hour * 60, (hour + 1) * 60)
    p = np.asarray([grid.buses[bus].pd_array[window] for bus in ids]).T
    q = np.asarray([grid.buses[bus].qd_array[window] for bus in ids]).T
    voltage, _, _, _ = ac_sweep(grid, ids, p, q)
    worst_bus = voltage.min(axis=1)
    return {"min_ac_pu": float(worst_bus.min()), "max_of_minute_minima_ac_pu": float(worst_bus.max()),
            "minutes_below_threshold": int(np.count_nonzero(worst_bus < CONFIG.grid.v_critical))}


def write_source_voltage(original, shifted, slack_ids, voltage):
    xml = ET.parse(original)
    for node in xml.getroot().findall("bus"):
        if node.get("ID") in slack_ids:
            node.set("V", str(voltage))
    xml.write(shifted, encoding="utf-8")


def marginal_source_voltage(original, shifted, slack_ids, ids, hour):
    """Keep the feeder-only minimum just above the trigger before adding EV demand."""
    target = CONFIG.grid.v_critical + .0005
    for milliperunit in range(940, 961):
        voltage = milliperunit / 1000
        write_source_voltage(original, shifted, slack_ids, voltage)
        without_ev = base_load_only(shifted, ids, hour)
        if without_ev["min_ac_pu"] >= target:
            return {"source_voltage_pu": voltage, "target_minimum_without_ev_pu": target,
                    "source_voltage_increment_pu": .001, "base_load_only": without_ev}
    raise ValueError("Cannot bracket the diagnostic source voltage")


def main():
    scope, ref = baseline(MAIN_REPLAY_SEED)
    e = pd.read_csv(scope.parent / "grid_intervals.csv").Total_Load_MW.to_numpy().reshape(24, 60)
    hour = int(np.argmax(e.mean(axis=1)))
    if not 0 < hour < 23:
        raise ValueError("The in-day sag requires a complete recovery and preceding interval")
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    all_rows, intervals, inputs, no_ev = [], [], [], {}
    marginal_rows, marginal_design = [], None
    slack_ids = ref["distribution_network"]["slack_voltage_pu"]
    with TemporaryDirectory(prefix="appendix_sag_") as tmp:
        marginal_grid = Path(tmp) / "near_threshold.xml"
        for seed in SEEDS:
            manifest_path, manifest = baseline(seed)
            if manifest["inputs"]["grid_file"]["sha256"] != ref["inputs"]["grid_file"]["sha256"]:
                raise ValueError("All pressure-test traces must share the same base-load profiles")
            grid_path, ids, active, times, request, expected = extract_requests(manifest_path, manifest, hour)
            if len(ids) != 33:
                raise ValueError("Expected 33 feeder buses")
            control, logged = replay(grid_path, grid_path, ids, active, times, request, "default")
            np.testing.assert_allclose(logged, expected, atol=2.e-8)
            if control.withheld_kwh.max() > 1.e-8:
                raise ValueError("The nominal comparison unexpectedly triggered curtailment")
            inputs.append({"seed": seed, "manifest": str(manifest_path), "active_site_buses": [b for _, b in active]})
            for voltage in SAG_LEVELS:
                shifted_grid = Path(tmp) / "grid.xml"
                write_source_voltage(grid_path, shifted_grid, slack_ids, voltage)
                if voltage not in no_ev:
                    no_ev[voltage] = base_load_only(shifted_grid, ids, hour)
                local_rows = []
                for kind in KINDS:
                    if kind == "higher_floor" and voltage != min(SAG_LEVELS):
                        continue
                    table, _ = replay(grid_path, shifted_grid, ids, active, times, request, kind)
                    point = summarize(seed, voltage, kind, table)
                    all_rows.append(point)
                    local_rows.append(point)
                    intervals.append(table.assign(seed=seed, slack_pu=voltage, limiter=kind))
                energy = [p["withheld_kwh"] for p in local_rows]
                if not energy[0] == 0 < energy[1] < energy[2] < energy[3]:
                    raise ValueError(f"Each enabled tier must deliver real curtailment on {seed}/{voltage}")
                if len(energy) == 5 and not 0 < energy[4] < energy[2]:
                    raise ValueError("The elevated floor must reduce withheld energy at a fixed slope")
            if marginal_design is None:
                marginal_design = marginal_source_voltage(grid_path, marginal_grid, slack_ids, ids, hour)
            voltage = marginal_design["source_voltage_pu"]
            for kind in ("off", "mild", "default", "strong"):
                table, _ = replay(grid_path, marginal_grid, ids, active, times, request, kind)
                point = summarize(seed, voltage, kind, table)
                sag = table[table.sag]
                point.update(min_controller_voltage_pu=sag.min_model_pu.min(),
                             minutes_controller_below_threshold=int(sag.min_model_pu.lt(CONFIG.grid.v_critical).sum()),
                             minutes_with_reduced_next_factor=int(sag.min_factor_next_minute.lt(1.).sum()))
                marginal_rows.append(point)
                intervals.append(table.assign(seed=seed, slack_pu=voltage, limiter=kind))
    data = pd.DataFrame(all_rows)
    data.to_csv(output / "table_c2_by_seed.csv", index=False, float_format="%.9f")
    pd.concat(intervals, ignore_index=True).to_csv(output / "table_c2_intervals.csv", index=False, float_format="%.9f")
    marginal = pd.DataFrame(marginal_rows)
    marginal.to_csv(output / "table_c2_near_threshold.csv", index=False, float_format="%.9f")
    cols = ["min_ac_pu", "min_charging_bus_ac_pu", "active_minutes", "bus_minutes_curtailed", "requested_kwh",
            "withheld_kwh", "withheld_pct", "below_threshold_minutes", "undervoltage_bus_minutes",
            "floor_binding_bus_minutes"]
    aggregate = data.groupby(["slack_pu", "limiter"], sort=False)[cols].agg(["mean", "std"])
    aggregate.columns = [f"{m}_{s}" for m, s in aggregate.columns]
    aggregate.to_csv(output / "table_c2_summary.csv", float_format="%.9f")
    design = dict(seeds=list(SEEDS), nominal_source_setpoint_pu=ref["distribution_network"]["slack_voltage_pu"],
                  setpoints_pu=SAG_LEVELS, controller_pu=CONFIG.grid.v_critical,
                  sag_start=f"{hour:02d}:00", sag_end=f"{hour + 1:02d}:00",
                  choose_window="Peak clock-hour mean total MW in the seed-42 nominal reference",
                  activation="Positive withheld EV energy in a one-minute interval",
                  initial_conditions="Previous interval at nominal source voltage; one-minute control lag",
                  scope="Matched demand feeder replay; charging rescheduling is outside the replay",
                  base_load_only=no_ev,
                  near_threshold=marginal_design,
                  input_sources=inputs, tiers=KINDS)
    (output / "table_c2_design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    print(f"Sag {hour:02d}:00–{hour+1:02d}:00 across {len(SEEDS)} traces")
    print(aggregate.round(5).to_string())
    fields = ["seed", "limiter", "min_ac_pu", "below_threshold_minutes", "minutes_controller_below_threshold",
              "minutes_with_reduced_next_factor", "active_minutes", "withheld_kwh"]
    print(marginal[fields].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
