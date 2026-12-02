"""Plot assigned driver profiles over one workday and text effects at matched System 2 states."""
from collections import Counter
import csv
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from analyze import replay_summary
from persona_replay import OUT, digest, read

sys.path.insert(0, str(Path.home() / ".codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment


STEM = "Figure_profile_heterogeneity"
PRICES = {"INSENSITIVE":"Low", "SENSITIVE":"High"}
ANXIETIES = {"CALM":"Low", "ANXIOUS":"High"}
GROUPS = {"COMMUTER":"Private cars", "GIG_WORKER":"Operating vehicles",
          "seek_charge":"Seek a charger", "stay_charging":"Continue charging"}
STYLES = {"Low": ("#1b677b", "o", "-"), "High": ("#aa5230", "s", "--")}


def workday_counts():
    protocol = read(OUT / "replay_protocol.json")
    path = Path(protocol["manifest"])
    manifest = read(path)
    selected = set(manifest["decision_population"]["selected_vehicle_ids"])
    fleet_file = Path(manifest["inputs"]["agents_file"]["path"])
    if not (digest(path) == protocol["manifest_sha256"] and digest(fleet_file) == manifest["inputs"]["agents_file"]["sha256"]
            and len(selected) == 320 and manifest["decision_population"]["policies"]["full"] == 320
            and manifest["status"] == "completed" and manifest["completed_steps"] == manifest["expected_steps"] == 1440
            and manifest["runtime"]["seed"] == protocol["seed"] == 42):
        raise ValueError("Unexpected workday, fleet, or completion status")
    profiles = {v["id"]:tuple(v["profile"][k] for k in ("role_type","price_trait","anxiety_trait"))
                for v in read(fleet_file) if v["id"] in selected}
    if set(profiles) != selected:
        raise ValueError("A selected vehicle has no profile")
    charged = set()
    with (path.parent / "charging_events.csv").open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            if row["ID"] not in selected:
                continue
            delivered = float(row["Energy_kWh"]) > 0
            if row["Day"] != "1" or delivered != bool(row["First_Positive_Power"]):
                raise ValueError("Inconsistent charging-session day or first-power timestamp")
            if delivered:
                charged.add(row["ID"])
    # The independent minute-meter result includes cars with zero charging time.
    with (OUT / "vehicle_days.csv").open(encoding="utf-8-sig",newline="") as stream:
        meters = {r["agent"]:int(r["charging_min"]) for r in csv.DictReader(stream) if r["policy"] == "dual"}
    if set(meters) != selected or {v for v in meters if meters[v] > 0} != charged:
        raise ValueError("Charging sessions disagree with the driver-minute meters")
    return Counter(profiles.values()), Counter(profiles[v] for v in charged)


def source_rows():
    fleet, charged = workday_counts()
    replay = replay_summary()  # validate the existing responses without running inference
    rows = []
    for group in GROUPS:
        for price, price_label in PRICES.items():
            for anxiety, anxiety_label in ANXIETIES.items():
                if group in ("COMMUTER","GIG_WORKER"):
                    key = group,price,anxiety
                    total, positive, vehicles = fleet[key], charged[key], fleet[key]
                    panel, unit, rejected = "a", "vehicle", ""
                else:
                    summary = replay["by_state"][group]
                    arm = f"{price}_{anxiety}"
                    total, positive, vehicles = summary["n"], summary["validated_positive"][arm], summary["drivers"]
                    panel, unit, rejected = "b", "decision opportunity", summary["errors"][arm]
                rows.append(dict(panel=panel,group=GROUPS[group],price_sensitivity=price_label,range_anxiety=anxiety_label,
                                 numerator=positive,denominator=total,unit=unit,unique_vehicles=vehicles,
                                 rejected_responses=rejected,percent=100*positive/total))
    with (OUT / f"{STEM}_source.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def draw(rows):
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                        "font.size":8,"axes.labelsize":8.1,"xtick.labelsize":8,"ytick.labelsize":7.8,
                        "axes.labelcolor":"#27353c","text.color":"#27353c","xtick.color":"#34454d",
                        "ytick.color":"#34454d","axes.edgecolor":"#657780","axes.linewidth":.7,
                        "xtick.major.size":2.4,"ytick.major.size":2.4,"pdf.fonttype":42,
                        "svg.fonttype":"none","savefig.facecolor":"white"})
    fig, axes = plt.subplots(1,2,figsize=(183 / 25.4,79 / 25.4))
    fig.subplots_adjust(left=.095,right=.987,bottom=.20,top=.66,wspace=.33)
    groups = list(GROUPS.values())
    for panel,title,group_labels,ax in zip(("a","b"),("Charging by assigned driver profile","Choices at matched decision states"),
                                          (groups[:2],groups[2:]),axes):
        ax.text(-.16,1.36,panel,transform=ax.transAxes,fontsize=12,fontweight="bold",va="baseline")
        ax.text(-.035,1.36,title,transform=ax.transAxes,fontsize=9.0,fontweight="bold",va="baseline")
        ax.spines[["top","right"]].set_visible(False)
        ax.set(xlim=(-.52,4.12),ylim=(0,82),yticks=[0,20,40,60,80])
        ax.set_xticks([0,1,2.6,3.6],["Low","High","Low","High"])
        ax.set_xlabel("Range anxiety",labelpad=6)
        ax.set_ylabel("Vehicles receiving charge (%)" if panel=="a" else "Decisions selecting the action (%)",labelpad=4)
        for start, group in zip((0.,2.6),group_labels):
            data = {(r["price_sensitivity"],r["range_anxiety"]):r for r in rows if r["group"]==group}
            ax.text(start+.5,1.08,group,transform=ax.get_xaxis_transform(),fontsize=7.8,ha="center")
            for price in STYLES:
                color,marker,line = STYLES[price]
                x = start + np.array([0,1]) + (-.052 if price=="Low" else .052)
                cells = [data[price,anxiety] for anxiety in ("Low","High")]
                y = [cell["percent"] for cell in cells]
                ax.plot(x,y,color=color,marker=marker,markersize=5.0,markeredgewidth=1.0,
                        markerfacecolor=color if price=="Low" else "white",
                        linestyle="none" if panel=="a" else line,linewidth=1.2)
                for xx,cell in zip(x,cells):
                    other_price = "High" if price=="Low" else "Low"
                    above = cell["percent"] >= data[other_price,cell["range_anxiety"]]["percent"]
                    offset = 5.5 if above else -4.6
                    horizontal = 0
                    if panel == "b":
                        horizontal = 6 if cell["range_anxiety"] == "High" else -4
                    ax.annotate(f"{cell['numerator']}/{cell['denominator']}",(xx,cell["percent"]),xytext=(horizontal,offset),
                                textcoords="offset points",ha="center",va="bottom" if above else "top",
                                fontsize=6.8,color=color)
    legend = [Line2D([],[],linestyle="none",marker=mark,markersize=5.0,color=c,
                     markerfacecolor=c if label=="Low" else "white",label=f"{label} price sensitivity")
              for label,(c,mark,line) in STYLES.items()]
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.52,.98),ncol=2,frameon=False,
               handlelength=1.0,handletextpad=.35,columnspacing=2.2,fontsize=7.8)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=["a","b"],row_groups=[["a","b"]],
                                       strict=True,json_out=OUT / f"{STEM}.alignment.json")
    fig.savefig(OUT / f"{STEM}.pdf")
    fig.savefig(OUT / f"{STEM}.svg")
    fig.savefig(OUT / f"{STEM}.png",dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    draw(source_rows())
