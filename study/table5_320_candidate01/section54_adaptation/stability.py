"""Ten-workday stability assessment from the completed, matched seed-42 simulations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import ARMS, checksum, read_json, vehicle_hours
from figure import ARM, configure, require_matplotlib_panel_alignment, title
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results_scheduled"
OUT = ROOT / "results_stability"
PREFERENCES = {"anxiety": "Anxiety", "price_sensitivity": "PriceSens"}
TOL = 1e-10


def repeated_hours(power):
    """Identical, nonempty sets of charged clock hours on each of the included days."""
    occupied = power > 0
    return occupied[0].any(axis=1) & (occupied == occupied[:1]).all(axis=(0, 2))


def preference_updates(frame, folder, ids):
    opening = frame.set_index(["day", "driver"]).sort_index()
    evolution = pd.read_csv(folder / "agent_evolution.csv")
    evolution = evolution[evolution.Agent_ID.isin(ids) & evolution.Day.between(1, 9)].copy()
    evolution["day"] = evolution.Day + 1
    evolution = evolution.set_index(["day", "Agent_ID"]).sort_index()
    evolution.index.names = opening.index.names
    expected = pd.MultiIndex.from_product([range(2, 11), ids], names=opening.index.names)
    if not evolution.index.equals(expected):
        raise ValueError("Missing or duplicate reflections between observed workdays")
    result = pd.DataFrame(index=expected)
    for key, field in PREFERENCES.items():
        next_value = opening["opening_" + key].unstack().loc[2:10].to_numpy()
        before = opening["opening_" + key].unstack().loc[1:9].to_numpy()
        advised = evolution["Delta_" + field].to_numpy().reshape(9, len(ids))
        for side, value in (("Old_", before), ("New_", next_value)):
            journal = evolution[side + field].to_numpy().reshape(9, len(ids))
            np.testing.assert_allclose(value, journal, rtol=0, atol=0.000501)
        # The proposal journal stores three decimals. Check the actual applied update
        # independently, using the two consecutive morning snapshots at full precision.
        np.testing.assert_allclose(np.clip(before + advised, 0, 1), next_value, rtol=0, atol=0.000501)
        result[key + "_proposed"] = np.abs(advised).ravel()
        result[key + "_applied"] = np.abs(next_value - before).ravel()
        result[key + "_fully_clipped"] = (
            (((before <= TOL) & (advised < -TOL)) | ((before >= 1 - TOL) & (advised > TOL)))
            & (np.abs(next_value - before) <= TOL)
        ).ravel()
    result["preference_changed"] = result[["anxiety_applied", "price_sensitivity_applied"]].gt(TOL).any(axis=1)
    return result


def assess_arm(arm, record, frame, protocol, archive):
    path = Path(record["path"])
    if checksum(path) != record["sha256"]:
        raise ValueError("The run manifest differs from the validated archive")
    manifest = read_json(path)
    if (manifest["status"] != "completed" or manifest["runtime"]["seed"] != 42
            or manifest["completed_steps"] != 14400):
        raise ValueError("Expected the completed ten-day main-seed simulation")
    ids = sorted(manifest["decision_population"]["selected_vehicle_ids"])
    if len(ids) != 320 or set(frame.driver) != set(ids):
        raise ValueError("Unexpected policy cohort")
    fleet = sorted(v["id"] for v in read_json(Path(manifest["inputs"]["agents_file"]["path"])))
    positions = pd.Index(fleet).get_indexer(ids)
    if min(positions) < 0:
        raise ValueError("A policy vehicle is absent from the meter population")
    power = vehicle_hours(path.parent, fleet, 10)[:, positions, :]
    active = power[0].sum(axis=1) > 0
    if int(active.sum()) != archive["shared_first_day_positive_drivers"]:
        raise ValueError("Initial charging cohort changed")
    adj = np.abs(np.diff(power, axis=0)).mean(axis=2)
    old = frame.pivot(index="day", columns="driver", values="adjacent_hourly_mae_kwh").loc[2:10, ids]
    np.testing.assert_allclose(adj, old, rtol=0, atol=1e-10)
    occupied = power > 0
    switches = (occupied[1:] != occupied[:-1]).any(axis=2).sum(axis=1)
    np.testing.assert_array_equal(switches, archive["paired_charging_hours"]["within_arm"][arm]["per_day"])
    updates = preference_updates(frame, path.parent, ids)
    daily = updates.groupby("day").mean()
    daily["all_energy_change"] = adj.mean(axis=1)
    daily["active_energy_change"] = adj[:, active].mean(axis=1)
    daily["active_hours_changed"] = (occupied[1:, active] != occupied[:-1, active]).any(axis=2).sum(axis=1)
    daily["drivers_with_preference_update"] = updates.preference_changed.groupby("day").sum()
    if arm == "daily_reset" and updates.preference_changed.any():
        raise ValueError("The reset control carried a preference change")
    results, repeats = {}, {}
    for key in ("early", "late"):
        days = np.asarray(protocol[key + "_adjacent_day_transitions"])
        if not np.array_equal(days, np.arange(days[0], days[-1]+1)) or len(days) != 3:
            raise ValueError("Expected the three registered consecutive comparisons")
        # Transitions ending on days 2–4 cover four days (1–4), and likewise 7–10.
        block = power[days[0]-2:days[-1], active, :]
        repeats[key] = repeated_hours(block)
        u = updates.loc[updates.index.get_level_values("day").isin(days)]
        window = daily.loc[days]
        results[key] = dict(
            all_energy_change=float(window.all_energy_change.mean()),
            active_energy_change=float(window.active_energy_change.mean()),
            repeated_nonempty=int(repeats[key].sum()),
            entirely_inactive_in_block=int((block.sum(axis=(0, 2)) == 0).sum()),
            drivers_with_preference_update=int(u.preference_changed.groupby("driver").any().sum()),
        )
        for name in PREFERENCES:
            for measure in ("proposed", "applied", "fully_clipped"):
                col = name + "_" + measure
                results[key][col] = int(u[col].sum()) if measure == "fully_clipped" else float(u[col].mean())
        for name, cohort in (("all_energy_change","all"), ("active_energy_change","day1_chargers")):
            expected = archive["stability"][arm + "_" + cohort][key + "_mean"]
            np.testing.assert_allclose(results[key][name], expected, rtol=0, atol=1e-10)
    early, late = repeats["early"], repeats["late"]
    ten_day = repeated_hours(power[:, active])
    repeated_drivers = set(np.asarray(ids)[active][ten_day].tolist())
    results["routines"] = dict(
        both_windows=int((early & late).sum()), early_only=int((early & ~late).sum()),
        late_only=int((~early & late).sum()), neither=int((~early & ~late).sum()),
        all_ten_nonempty=len(repeated_drivers),
    )
    results["daily"] = daily.reset_index().to_dict("records")
    return results, power[0], repeated_drivers


def write_table(summary):
    metrics = [
        ("相邻日逐时充电量平均绝对差","全部 320 辆","第 2–4 天 → 第 8–10 天","kWh","all_energy_change"),
        ("相邻日逐时充电量平均绝对差","首日充电的 169 辆","第 2–4 天 → 第 8–10 天","kWh","active_energy_change"),
        ("连续四天均在相同小时充电","首日充电的 169 辆","第 1–4 天 → 第 7–10 天","辆","repeated_nonempty"),
        ("十天每天均在相同小时充电","首日充电的 169 辆","第 1–10 天","辆","all_ten_nonempty"),
        ("至少一项偏好实际更新过的车辆","全部 320 辆","第 2–4 天 → 第 8–10 天","辆","drivers_with_preference_update"),
    ]
    rows=[]
    for label, cohort, period, unit, key in metrics:
        row={"指标":label,"样本":cohort,"时期":period,"单位":unit}
        for arm,name in (("full","保留跨日经验"),("daily_reset","每日重置经验")):
            if key == "all_ten_nonempty":
                row[name] = str(summary[arm]["routines"][key])
            else:
                fmt = ".3f" if unit == "kWh" else "d"
                row[name] = " → ".join(format(summary[arm][window][key], fmt) for window in ("early","late"))
        row["说明"] = "重置组的偏好系数固定为设计值" if key == "drivers_with_preference_update" else ""
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"table8_stability.csv",index=False,encoding="utf-8-sig")


def plot(summary):
    configure()
    fig,axes=plt.subplots(1,3,figsize=(183/25.4,76/25.4))
    fig.subplots_adjust(left=.085,right=.983,bottom=.29,top=.80,wspace=.41)
    daily={arm: pd.DataFrame(summary[arm]["daily"]) for arm in ARMS}
    for ax, letter, name in zip(axes, "abc", ("相邻日的充电量变化","续航焦虑的更新","价格敏感度的更新")):
        title(ax,letter,name)
        ax.set(xlim=(1.8,10.2),xticks=(2,4,6,8,10),xlabel="工作日")
        ax.grid(axis="y",lw=.45,color="#dee5e8")
    for arm,(label,color,style,marker) in ARM.items():
        data=daily[arm]
        axes[0].plot(data.day,data.active_energy_change,color=color,ls=style,marker=marker,
                     ms=3,lw=1.3,mfc="white" if arm=="daily_reset" else color,mew=.7,label=label)
    axes[0].set(ylim=(0,.50),yticks=(0,.1,.2,.3,.4,.5),ylabel="逐车逐时电量绝对差（kWh）")
    p=daily["full"]
    for ax,key in zip(axes[1:],PREFERENCES):
        ax.plot(p.day,p[key+"_proposed"],"--",color="#aa603b",lw=1.1,marker="s",ms=3.2,
                mfc="white",mew=.8,label="反思建议")
        ax.plot(p.day,p[key+"_applied"],"-",color="#246e84",lw=1.35,marker="o",ms=2.9,
                label="实际生效")
        ax.set(ylim=(0,.025),yticks=(0,.01,.02))
    axes[1].set_ylabel("平均绝对调整量")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.207,.007),
               ncol=2,fontsize=6.65,handlelength=1.6,columnspacing=.8,handletextpad=.35)
    fig.legend(*axes[1].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.685,.007),
               ncol=2,fontsize=6.8,handlelength=1.9,columnspacing=1.1,handletextpad=.45)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=axes.tolist(),panel_ids=list("abc"),strict=True,
                                       tolerance_pt=1.5,require_panel_labels=True,
                                       json_out=ROOT/"qa/stability_figure_alignment.json")
    for ext in ("pdf","png"):
        fig.savefig(OUT/("figure6_stability."+ext),dpi=360)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    archive=read_json(SOURCE/"summary.json")
    protocol=read_json(ROOT/"protocol_scheduled.json")
    if checksum(ROOT/"protocol_scheduled.json") != archive["protocol_sha256"]:
        raise ValueError("The registered study changed")
    driver_days=pd.read_csv(SOURCE/"driver_days.csv")
    if len(driver_days)!=6400 or driver_days.duplicated(["arm","day","driver"]).any():
        raise ValueError("Expected all 6,400 unique driver-days")
    summary={"scope":"single seed 42, one repeated workday, 320 policy vehicles; 169 with metered energy before either nightly treatment",
             "time":"days 2–4 versus 8–10 for adjacent-day transitions; four-day charging schedules on days 1–4 and 7–10",
             "measures":"Hourly energy change and windows were registered before the simulations. The nonempty repeated-hour and reflection-update summaries were added retrospectively.",
             "protocol_sha256":archive["protocol_sha256"],"source_manifests":archive["manifests"]}
    common, repeats={},{}
    for arm in ARMS:
        summary[arm],common[arm],repeats[arm]=assess_arm(arm,archive["manifests"][arm],driver_days[driver_days.arm.eq(arm)],protocol,archive)
    np.testing.assert_array_equal(common["full"],common["daily_reset"])
    full, reset = repeats["full"], repeats["daily_reset"]
    summary["paired_ten_day_routines"] = dict(
        both=len(full & reset), full_only=len(full - reset), reset_only=len(reset - full),
        neither=archive["shared_first_day_positive_drivers"] - len(full | reset))
    (OUT/"stability_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    write_table(summary)
    plot(summary)


if __name__=="__main__":
    main()
