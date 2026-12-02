"""Estimate effective DC charging inputs from an independent public sample."""

import argparse
from collections import defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random

from nanjing_observed_charging import BEIJING_SOURCE, PHYSICAL_SCREEN


def assign_recharge_size(agent, energy_kwh):
    schedule = agent["schedule"]
    cycle = schedule["recharge_cycle"]
    reserve, top = cycle["reserve_soc"], cycle["top_soc"]
    phase = (schedule["initial_soc"] - reserve) / (top - reserve)
    capacity = agent["profile"]["vehicle"]["capacity_kwh"]
    span = min(1.0 - reserve, energy_kwh / capacity)
    cycle["top_soc"] = reserve + span
    schedule["initial_soc"] = reserve + phase * span
    return span * capacity


def prepare(orders_file, agents_file, output, nominal_kw, seed, *, recharge_from_session_energy=False):
    import duckdb
    import numpy as np

    agents = json.loads(agents_file.read_text(encoding="utf-8-sig"))
    roles = defaultdict(list)
    for agent in sorted(agents, key=lambda row: row["id"]):
        roles[agent["profile"]["role_type"]].append(agent)
    probabilities = sorted({(i + .5) / len(cohort) for cohort in roles.values() for i in range(len(cohort))})
    if not probabilities:
        raise ValueError("Charge-rate calibration requires a controlled fleet")
    selection = f"equipment_classification = '直流设备' AND rated_gun_power_kw = ? AND {PHYSICAL_SCREEN}"
    with duckdb.connect() as db:
        db.from_parquet(str(orders_file)).create_view("orders")
        count, rates = db.execute(f"""
          SELECT count(*), quantile_cont(60 * total_elec_kwh / duration_min, ?::DOUBLE[])
          FROM orders WHERE {selection}
        """, [probabilities, nominal_kw]).fetchone()
        if not count:
            raise ValueError("Charge-rate calibration requires observed sessions")
        if recharge_from_session_energy:
            # Use both measurements from each sampled order so their dependence survives.
            ranks = [int(probability * count) + 1 for probability in probabilities]
            pairs = db.execute(f"""
                WITH ranked AS (
                    SELECT 60 * total_elec_kwh / duration_min AS power, total_elec_kwh AS energy,
                           row_number() OVER (ORDER BY 60 * total_elec_kwh / duration_min, total_elec_kwh) AS rank
                    FROM orders WHERE {selection}
                )
                SELECT rank, power, energy FROM ranked WHERE rank IN (SELECT unnest(?::BIGINT[]))
            """, [nominal_kw, ranks]).fetchall()
            records = {rank: (power, energy) for rank, power, energy in pairs}
            empirical = {probability: records[rank] for probability, rank in zip(probabilities, ranks)}
        else:
            empirical = dict(zip(probabilities, ((rate, None) for rate in rates)))
    # Recharge cycles are also stratified by role. A separate random stream
    # keeps the station sample rank independent of the initial cycle phase.
    rng = random.Random(f"public-charging-calibration:{seed}")
    summaries = {}
    for role, cohort in sorted(roles.items()):
        rng.shuffle(cohort)
        calibrated, targets = [], []
        for i, agent in enumerate(cohort):
            vehicle = agent["profile"]["vehicle"]
            rate, energy = empirical[(i + .5) / len(cohort)]
            value = round(min(rate, nominal_kw, vehicle.get("max_charge_power_kw", nominal_kw)), 3)
            vehicle["max_charge_power_kw"] = value
            calibrated.append(value)
            if energy is not None:
                targets.append(assign_recharge_size(agent, energy))
        summaries[role] = dict(vehicles=len(cohort), assigned_kw_q25_q50_q75=np.quantile(calibrated, [.25,.5,.75]).tolist())
        if targets:
            summaries[role]["recharge_kwh_q25_q50_q75"] = np.quantile(targets, [.25,.5,.75]).tolist()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(agents, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with orders_file.open("rb") as stream:
        source_sha256 = file_digest(stream, "sha256").hexdigest()
    metadata = dict(source=BEIJING_SOURCE, period="July 2025 Beijing public DC sessions",
                    source_sha256=source_sha256, input_agents_sha256=sha256(agents_file.read_bytes()).hexdigest(),
                    nominal_connector_kw=nominal_kw, screened_sessions=count, seed=seed, cohort_by_role=summaries,
                    assignment="Role-stratified order sample with a random stream independent of recharge phase",
                    interpretation="Effective rate over a completed metered transaction, used as a scenario power cap")
    if recharge_from_session_energy:
        metadata["recharge_target"] = ("Rate-stratified power and energy from the same transactions. "
            "Energy defines the default recharge span, truncated by battery capacity, with the original phase retained.")
    output.with_suffix(".power.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Assigned empirical DC rate limits to {len(agents)} vehicles from {count:,} reference sessions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=Path, required=True)
    parser.add_argument("--agents", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nominal-kw", type=float, default=120.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recharge-from-session-energy", action="store_true",
                        help="Use metered energy from the rate sample for the shared default recharge spans")
    args = parser.parse_args()
    prepare(args.orders, args.agents, args.output, args.nominal_kw, args.seed,
            recharge_from_session_energy=args.recharge_from_session_energy)


if __name__ == "__main__":
    main()
