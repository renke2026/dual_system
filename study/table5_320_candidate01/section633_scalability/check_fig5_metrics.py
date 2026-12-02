"""Recompute the plotted hourly shares with the original Figure 5 vehicle-meter reader."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from evaluate_scaling import ROOT, read
from nanjing_policy_charging import cohort_meter


def check(run, references):
    manifest = read(Path(run["manifest"]))
    folder = Path(run["manifest"]).parent
    vehicles = read(Path(manifest["inputs"]["agents_file"]["path"]))
    strata = {v["id"]: tuple(v["profile"][key] for key in ("role_type", "price_trait", "anxiety_trait"))
              for v in vehicles}
    selected = set(manifest["decision_population"]["selected_vehicle_ids"])
    role = {k: v[0] for k, v in strata.items()}
    population, sample = Counter(strata.values()), Counter(strata[v] for v in selected)
    expansion = {v: population[strata[v]] / sample[strata[v]] for v in selected}
    _, energy = cohort_meter(folder, role, selected, run["physical"]["metered_daily_kwh"], expansion)
    starts = np.zeros(24, dtype=int)
    with (folder / "charging_events.csv").open(encoding="utf-8-sig", newline="") as fd:
        for row in csv.DictReader(fd):
            if (row["ID"] in selected and role[row["ID"]] == "COMMUTER" and row["First_Positive_Power"]
                    and row.get("Started_Before_Window") != "1"):
                starts[datetime.fromisoformat(row["First_Positive_Power"]).hour] += 1
    result = {}
    for series, ref_key, values_key, fit_key in [
        (energy, "energy", "energy_stratified_kwh", "fleet_energy_fit"),
        (starts, "starts", "private_starts_hourly", "private_starts_fit"),
    ]:
        np.testing.assert_allclose(series, run["selected"][values_key], atol=1e-7, rtol=1e-10)
        ref = np.asarray(references[ref_key]["percent_by_hour"])
        err = np.mean(np.abs(series / sum(series) - ref / sum(ref))) * 100
        np.testing.assert_allclose(err, run["selected"][fit_key]["mean_abs_hourly_error_pp"], atol=1e-9, rtol=0)
        result[ref_key + "_mae_pp"] = float(err)
    result["native_clock_difference_s"] = run["total_wall_s"] - run["physical"]["sumo_session_wall_s"]
    result["n"] = run["n"]
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--available", action="store_true")
    args = cli.parse_args()
    bundle = read(ROOT / ("available_results.json" if args.available else "scalability_results.json"))
    items = [check(r, bundle["references"]) for r in bundle["full"] if r["n"]]
    target = ROOT / "qa"
    target.mkdir(exist_ok=True)
    name = "preflight_meter_check.json" if args.available else "figure5_reader_check.json"
    (target / name).write_text(json.dumps(items, indent=2, allow_nan=False), encoding="utf8")
    print(f"Verified {len(items)} curve pairs against per-vehicle records")


if __name__ == "__main__":
    main()
