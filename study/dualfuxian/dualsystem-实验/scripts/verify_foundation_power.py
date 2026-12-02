"""Check the 37-node run's actual metered injections with an independent AC sweep."""

import argparse
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.env.grid import GridTopology


def ac_sweep(grid, bus_ids, p_load, q_load):
    """Solve balanced constant-PQ radial feeders using complex currents."""
    position = {bus_id: index for index, bus_id in enumerate(bus_ids)}
    parents = {}
    children = {i: [] for i in range(len(bus_ids))}
    impedance = np.zeros(len(bus_ids), dtype=complex)
    limits = np.full(len(bus_ids), math.inf)
    z_base = grid.ub_kv**2 / grid.sb_mva
    for line in grid.lines:
        upstream, downstream = position[line.from_bus], position[line.to_bus]
        if downstream in parents:
            raise ValueError("The AC reference requires one upstream branch per bus")
        parents[downstream] = upstream
        children[upstream].append(downstream)
        impedance[downstream] = complex(line.r_ohm, line.x_ohm) / z_base
        limits[downstream] = line.max_i_ka

    roots = [i for i in range(len(bus_ids)) if i not in parents]
    order = roots[:]
    for bus in order:
        order.extend(children[bus])
    if len(order) != len(bus_ids):
        raise ValueError("The case is not a radial feeder forest")
    branches = order[len(roots):]

    s = (p_load + 1j * q_load) / grid.sb_mva
    volts = np.ones(s.shape, dtype=complex)
    for root in roots:
        volts[:, root] = grid.buses[bus_ids[root]].v_pu
    for _ in range(80):
        if not np.all(np.isfinite(volts)) or float(np.abs(volts).min()) <= 0:
            raise ValueError("AC sweep reached an invalid voltage")
        incoming = np.conj(s / volts)
        for child in reversed(branches):
            incoming[:, parents[child]] += incoming[:, child]
        next_volts = volts.copy()
        for child in branches:
            next_volts[:, child] = next_volts[:, parents[child]] - impedance[child] * incoming[:, child]
        if np.max(np.abs(next_volts - volts)) < 1e-10:
            current = np.abs(incoming[:, branches]) * grid.sb_mva / (math.sqrt(3) * grid.ub_kv)
            loss_mw = (np.abs(incoming[:, branches])**2 @ impedance[branches].real) * grid.sb_mva
            return np.abs(next_volts), loss_mw, current, limits[branches]
        volts = next_volts
    raise ValueError("Nonlinear reference did not converge")


def read_csv(folder, filename):
    with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or manifest["completed_steps"] != 1440:
        raise ValueError("A complete 1,440-interval case is required")
    folder = manifest_path.parent
    grid_input = manifest["inputs"]["grid_file"]
    with open(grid_input["path"], "rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != grid_input["sha256"]:
            raise ValueError("The grid file differs from the one used in the run")
    grid = GridTopology(grid_input["path"])
    bus_ids = tuple(grid.buses)
    intervals = read_csv(folder, "grid_intervals.csv")
    if len(intervals) != 1440:
        raise ValueError("Missing metered intervals")
    end_times = [row["End"] for row in intervals]
    if len(set(end_times)) != 1440:
        raise ValueError("Duplicate metered intervals")

    observations = {}
    for row in read_csv(folder, "grid_bus_intervals.csv"):
        key = row["End"], row["Bus_ID"]
        if key in observations:
            raise ValueError(f"Duplicate nodal observation {key}")
        observations[key] = [float(row[k]) for k in ("Load_MW", "Load_Mvar", "Voltage_pu")]
    if len(observations) != len(end_times) * len(bus_ids):
        raise ValueError("Missing nodal observations")
    nodal = np.array([[observations[(t, b)] for b in bus_ids] for t in end_times])
    if not np.all(np.isfinite(nodal)):
        raise ValueError("Nonfinite nodal observations")
    p_load, q_load, lin_v = (nodal[:, :, i] for i in range(3))
    aggregate = np.array([float(row["Total_Load_MW"]) for row in intervals])
    balancing_error = float(np.max(np.abs(p_load.sum(axis=1) - aggregate)))
    if balancing_error > 5e-8:
        raise ValueError("Nodal loads do not reproduce the metered system load")

    ac, losses, current, limits = ac_sweep(grid, bus_ids, p_load, q_load)
    error = np.abs(ac - lin_v)
    ev_mw = np.array([float(r["Agent_Charging_MW"]) + float(r["Background_Charging_MW"]) for r in intervals])
    return {
        "run_manifest": str(manifest_path.resolve()),
        "base_voltage_kv": grid.ub_kv,
        "slack_voltage_pu": manifest["distribution_network"]["slack_voltage_pu"],
        "intervals": len(intervals),
        "nodes_per_interval": len(bus_ids),
        "max_system_meter_balance_error_mw": balancing_error,
        "max_abs_voltage_difference_pu": float(error.max()),
        "voltage_rmse_pu": float(np.sqrt(np.mean(error**2))),
        "min_ac_voltage_pu": float(ac.min()),
        "minimum_ac_voltage_by_interval_pu": ac.min(axis=1).tolist(),
        "min_logged_voltage_pu": float(lin_v.min()),
        "max_ac_voltage_pu": float(ac.max()),
        "ac_thermal_violations": int(np.count_nonzero(current > limits)),
        "max_ac_branch_current_ka": float(current.max()),
        "max_fraction_of_branch_current_limit": float(np.max(current / limits)),
        "max_ac_feeder_loss_kw": float(losses.max() * 1000),
        "metered_ev_energy_kwh": float(np.sum(ev_mw) * 1000 / 60),
        "peak_ev_load_mw": float(ev_mw.max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(evaluate(args.manifest), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")

