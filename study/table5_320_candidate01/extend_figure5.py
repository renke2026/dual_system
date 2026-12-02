"""Add the matched event-triggered run to the selected Candidate 01 comparison."""

from hashlib import file_digest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent / "dualfuxian" / "dualsystem-实验"
CANDIDATE = PROJECT / "diagnostics/fit320/f5_parked_fast_recheck"
sys.path.insert(0, str(PROJECT / "scripts"))
from compare_nanjing_charging_policies import figure_metrics, load_followup_days, verify_shared_settings
from distribution_metrics import grouped_share_errors
from nanjing_policy_charging import summarize


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    output = ROOT / "figure5"
    comparison = read_json(CANDIDATE / "comparison.json")
    paths = {key: Path(value["manifest"]) for key, value in comparison["policies"].items()}
    state = read_json(ROOT / "event_figure_run/batch.json")["jobs"]["event_figure_seed42"]
    if state["status"] != "completed":
        raise ValueError("The event-triggered follow-up run is incomplete")
    paths["event"], = Path(state["output"]).glob("results/*/run_manifest.json")
    records = verify_shared_settings(paths, followup=True)
    reference = records["full"]
    event = records["event"]

    if (event["status"] != "completed" or event["completed_steps"] != 1980
            or event["expected_steps"] != 1980 or event["kind"] != "live_llm"
            or event["reused_replies"] or event["new_remote_calls"]
            or event["effective_local_server"] != reference["effective_local_server"]):
        raise ValueError("Expected uninterrupted local inference for the 24-hour day and nine-hour follow-up")
    checksums = {key: item["sha256"] for key, item in reference["inputs"].items()}
    if set(event["inputs"]) != set(checksums):
        raise ValueError("Input fields differ from the three archived runs")
    for key, item in event["inputs"].items():
        with Path(item["path"]).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != item["sha256"] or item["sha256"] != checksums[key]:
                raise ValueError(f"Input file differs from Candidate 01: {key}")
    # The Windows runner uses ASCII copies of the same inputs. Normalize only
    # the paths passed to the checks. Leave all recorded manifests untouched.
    comparable = records | {"event": event | {"inputs": reference["inputs"]}}
    day = load_followup_days(paths, comparable)["event"]

    prior_data = comparison["policies"]["full"]["figure_data"]
    payload = prior_data["figure_data"]
    references = {"hourly_charging_energy": payload["hourly_charging_energy_reference"],
                  "taxi_arrival_soc": payload["national_taxi_arrival_reference"],
                  "taxi_departure_soc": payload["national_taxi_departure_reference"]}
    foundation = prior_data["evidence"]
    bundle = summarize(paths["event"], references, foundation, followup=True)
    metrics = figure_metrics(bundle)
    distribution = bundle["figure_data"]["operating_fast_charge_duration"]["energy_counts"]
    observed = comparison["external_taxi_station_reference"]["energy_counts"]
    error = grouped_share_errors(distribution, observed)
    metrics.update(D_operating_energy_taxi_stations_mae_pp=error["mean_abs_share_error_pp"],
                   D_operating_energy_taxi_stations_max_cumulative_error_pp=error["max_abs_cumulative_error_pp"])
    comparison["policies"]["event"] = {
        "manifest": str(paths["event"].resolve()), "decision_mode": "event_llm",
        "compact_replies": event["protocol"]["compact_replies"], "wall_s": event["wall_s"],
        "inference": day["inference"], "assigned_trip_outcomes": day["trips"]["assigned_policy"],
        "metrics": metrics, "figure_data": bundle,
    }
    output.mkdir(exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
