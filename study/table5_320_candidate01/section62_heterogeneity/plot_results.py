"""Paired text effects and a separate empirical comparison by vehicle use."""
import json
import math
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home() / ".codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

INK = "#23343d"
GRID = "#e2e8eb"
BLUE = "#176a82"
ORANGE = "#ab582b"
PURPLE = "#765783"
STEM = "Figure_persona_choices"


def main():
    results = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    mpl.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
                        "font.size":8, "axes.labelsize":8, "xtick.labelsize":8, "ytick.labelsize":8,
                        "axes.linewidth":.7, "axes.edgecolor":"#657781", "axes.labelcolor":INK,
                        "text.color":INK, "xtick.color":INK, "ytick.color":INK,
                        "xtick.major.size":0, "ytick.major.size":2.5, "pdf.fonttype":42,
                        "svg.fonttype":"none", "savefig.facecolor":"white"})
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 78 / 25.4))
    fig.subplots_adjust(left=.099, right=.985, bottom=.20, top=.74, wspace=.35)
    for tag, title, ax in zip(("a","b"),("Effect of changing the persona text","Charging time by vehicle use"),axes):
        ax.text(-.178, 1.36, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", va="center")
        ax.text(-.045, 1.36, title, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="center")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color=GRID,linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(pad=4)
        ax.set_xlim(-.55,1.55)
    a,b = axes
    family = results["replay"]["by_state"]
    families = ["seek_charge","stay_charging"]
    limits = [0]
    for dim, label, color, mark, offset in (("anxiety","Range anxiety","#487795","o",-.13),
                                            ("price","Price sensitivity",ORANGE,"s",.13)):
        ef = [family[g]["contrasts"][dim] for g in families]
        means = np.array([v["pp"] for v in ef])
        ci = np.array([v["cluster95"] for v in ef])
        limits.extend(ci.ravel())
        a.errorbar(np.arange(2) + offset, means, yerr=np.array([means-ci[:,0],ci[:,1]-means]),
                   fmt=mark, color=color, linewidth=1.45, capsize=3, markersize=5.2,
                   markeredgecolor="white", markeredgewidth=.6, zorder=4, label=label)
    step = 20 if max(limits) - min(limits) > 65 else 10
    lo, hi = step*math.floor((min(limits)-2)/step), step*math.ceil((max(limits)+2)/step)
    a.set_ylim(lo,hi)
    a.set_yticks(np.arange(lo,hi+1,step))
    a.axhline(0, color="#74828a", linewidth=.8, linestyle=(0,(3,2)))
    a.set_xticks([0,1],[f"Seek a charger\n{family['seek_charge']['n']} decisions",
                         f"Keep charging\n{family['stay_charging']['n']} decisions"])
    a.set_ylabel("Action rate change (high − low, pp)")
    # Points are paired differences on one simulated day. Whiskers resample full vehicles.
    records = {(row["policy"],row["role"]):row for row in results["workday"]["by_role"]}
    for arm, label, color, marker, dx in (("observed","Observed",INK,"D",-.267),
                                          ("dual","Dual-system",BLUE,"o",0),
                                          ("sc_mnl","SC-MNL",PURPLE,"s",.267)):
        key = "observed_mean_charge_pct" if arm == "observed" else "mean_charge_pct"
        values = [records["dual" if arm == "observed" else arm, role][key] for role in ("COMMUTER","GIG_WORKER")]
        x = np.arange(2) + dx
        b.plot(x,values,linestyle="none",marker=marker,markersize=5.2,zorder=3,
               color=color,markerfacecolor="white" if arm=="observed" else color, label=label)
        for xx,yy in zip(x,values):
            b.annotate(f"{yy:.1f}",(xx,yy),xytext=(0,6),textcoords="offset points",
                       ha="center",va="bottom",fontsize=7.1,color=color)
    b.set_ylim(0,18.5)
    b.grid(False,axis="y")
    b.set_yticks([0,4,8,12,16])
    b.set_xticks([0,1],["Private cars","Operating vehicles"])
    b.set_ylabel("Time spent charging (%)")
    for ax,ncol in ((a,2),(b,3)):
        ax.legend(loc="lower left",bbox_to_anchor=(-.05,1.055),borderaxespad=0,
                  ncol=ncol,frameon=False,fontsize=7.1,columnspacing=.9,handlelength=1.0,
                  handletextpad=.4)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=["a","b"],row_groups=[["a","b"]],
                                       strict=True,json_out=HERE / f"{STEM}.alignment.json")
    fig.savefig(HERE / f"{STEM}.pdf")
    fig.savefig(HERE / f"{STEM}.svg")
    fig.savefig(HERE / f"{STEM}.png",dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
