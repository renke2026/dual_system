"""Audit the archived common history and report the full-day detour experiment."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "table7_grounded"
spec = spec_from_file_location("grounded_deadline_summary", PARENT / "summary.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
summary = previous.summary
summary.HERE = HERE
original_unique = summary.unique_manifest


def unique_manifest(directory):
    if directory == HERE / "runs/training":
        return Path(summary.load_json(HERE / "protocol.json")["shared_history"])
    return original_unique(directory)


def verify_scenario(path, run, arm, training, protocol, digest, days):
    if arm == "training":
        for name, expected in protocol["archive_sha256"].items():
            if sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"A frozen input or historical record changed: {name}")
        source_protocol = PARENT / "protocol.json"
        return previous.verify_scenario(path, run, arm, training, summary.load_json(source_protocol),
                                        sha256(source_protocol.read_bytes()).hexdigest(), days)

    adapter = {name: sha256((HERE / name).read_bytes()).hexdigest() for name in ("run.py", "observations.py")}
    expected = training | {"table7_recurrent": training["table7_recurrent"] | {"adapter_sha256": adapter}}
    previous.verify_scenario(path, run, arm, expected, protocol, digest, days)
    checks = run.get("scheduled_trip_feasibility", [])
    count = run["operations_by_day"]["2"].get("scheduled_trip_feasibility_checks", 0)
    if arm == "system1_only":
        if checks or count:
            raise ValueError("The System 1 arm ran the System 2 prompt")
        return
    if not checks or count != len(checks):
        raise ValueError(f"The planned-trip decision audit was incomplete: {path}")
    for row in checks:
        if row["decision"] == "FIND_CHARGER" and row["selected_station"] not in row["offered"]:
            raise ValueError(f"The action mask accepted an unoffered detour: {path}")
        if row["decision"] == "START_TRIP" and not row["direct_energy_feasible"]:
            raise ValueError(f"The action mask accepted a direct trip with insufficient energy: {path}")
        if row["direct_energy_feasible"]:
            timely = {quote["station"] for quote in row["forecasts"] if quote["full_target_on_time"]}
            if set(row["offered"]) != timely:
                raise ValueError(f"The optional-detour set did not match the deadline forecasts: {path}")


def render(protocol, results):
    report = previous.render(protocol, results)
    marker = "## 与前次实验的对照"
    revision = ("## 选站动作检查\n\n"
                "沿用已完成的共同历史日。进入评价日后，System 2 在停车选站时使用当前道路时间、"
                "排队、可用功率和原定到达期限核算各站方案。当直达电量充足时，仅提供可在期限内完成目标补能的选项。"
                "需要补能才能安全完成行程时，保留能在期限内补足的方案和必要的救援选择。\n\n")
    return report.replace(marker, revision + marker, 1)


if __name__ == "__main__":
    summary.unique_manifest = unique_manifest
    summary.verify_scenario = verify_scenario
    summary.render = render
    summary.main()
