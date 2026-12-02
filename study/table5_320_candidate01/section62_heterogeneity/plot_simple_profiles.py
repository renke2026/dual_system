"""Two views of the same 320-EV workday and its archived, matched persona responses."""
import csv
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from analyze import replay_summary
from persona_replay import OUT, SOURCE, digest, read
from plot_profile_heterogeneity import require_matplotlib_panel_alignment, workday_counts


DEST = OUT / "simple_profiles"
TRAITS = ("anxiety", "price")
LEVELS = {"anxiety": ("CALM", "ANXIOUS"), "price": ("INSENSITIVE", "SENSITIVE")}
PROFILE_FIELD = {"anxiety": "anxiety_trait", "price": "price_trait"}
INK, MUTED, TEAL, PALE = "#203139", "#50616a", "#12667a", "#d3dde0"
WORDS = {
    "zh": {
        "anxiety": "续航焦虑", "price": "价格敏感度", "low": "低", "high": "高",
        "threshold_title": "数值通道中的两个判断门槛",
        "threshold_sub": "320 辆车的初始画像，组内中位数",
        "reserve": "续航焦虑", "reserve_unit": "期望行程后余量，占电池容量",
        "markup": "价格敏感度", "markup_unit": "判为“很贵”的涨幅，相对基准价",
        "day_title": "哪些车当天充过电？",
        "day_sub": "320 辆车，按各自的初始画像分组",
        "day_x": "当天充过电的车辆比例（%）",
        "choice_title": "只改画像文字，充电选择如何变化？",
        "choice_sub": "69 辆车的同一批 88 个决策时点",
        "choice_x": "从低改为高后，选择去充电的比例变化（百分点）",
        "ci": "横线为按车辆重抽样得到的 95% 区间",
    },
    "en": {
        "anxiety": "Range anxiety", "price": "Price sensitivity", "low": "Low", "high": "High",
        "threshold_title": "Thresholds in the numerical channel",
        "threshold_sub": "Median at the start of the day, 320 EVs",
        "reserve": "Range anxiety", "reserve_unit": "Preferred post-trip charge (% of capacity)",
        "markup": "Price sensitivity", "markup_unit": "Very high price (% above the base tariff)",
        "day_title": "Which vehicles charged that day?",
        "day_sub": "320 EVs grouped by initial profile",
        "day_x": "Vehicles that received charge that day (%)",
        "choice_title": "How does wording change the choice?",
        "choice_sub": "The same 88 decision opportunities from 69 EVs",
        "choice_x": "Change in choosing a charger, high minus low (pp)",
        "ci": "Lines show 95% intervals from resampling vehicles",
    },
}


def collect():
    fleet, charged = workday_counts()  # Reconcile positive energy events with minute meters.
    protocol = read(OUT / "replay_protocol.json")
    manifest = read(Path(protocol["manifest"]))
    if digest(SOURCE / "src/agent/core.py") != manifest["source_sha256"][str(Path("src/agent/core.py"))]:
        raise ValueError("The numerical thresholds differ from the archived simulation source")
    if manifest["scientific_settings"]["ablation"]["uniform_numeric_params"]:
        raise ValueError("The workday used uniform rather than vehicle-specific parameters")
    selected = set(manifest["decision_population"]["selected_vehicle_ids"])
    profiles = [v["profile"] for v in read(Path(manifest["inputs"]["agents_file"]["path"])) if v["id"] in selected]
    config = manifest["scientific_settings"]["agent"]
    replay = replay_summary()["by_state"]["seek_charge"]
    if replay["complete_four"] != replay["n"] or any(replay["errors"].values()):
        raise ValueError("The matched charging choices include a rejected action")
    with (OUT / "matched_actions.csv").open(encoding="utf-8-sig", newline="") as stream:
        opportunities = [r for r in csv.DictReader(stream) if r["state"] in ("IDLE", "DRIVING")]
    if len({r["index"] for r in opportunities}) != replay["n"] or len({r["agent"] for r in opportunities}) != replay["drivers"]:
        raise ValueError("Opportunity and vehicle counts disagree")

    rows = []
    for trait in TRAITS:
        trait_index = 2 if trait == "anxiety" else 1  # (role, price, anxiety)
        for label, level in zip(("low", "high"), LEVELS[trait]):
            members = [p for p in profiles if p[PROFILE_FIELD[trait]] == level]
            n = sum(count for key, count in fleet.items() if key[trait_index] == level)
            positive = sum(count for key, count in charged.items() if key[trait_index] == level)
            if len(members) != n:
                raise ValueError("Fleet grouping differs between profiles and day logs")
            rows.append(dict(measure="charged_during_workday", trait=trait, level=label,
                             numerator=positive, denominator=n, value=100 * positive / n, unit="percent of EVs"))
            if trait == "anxiety":
                values = [100 * (config["comfort_base"] + config["comfort_anxiety_scale"] * p["range_anxiety_level"])
                          for p in members]
                unit = "percent of battery capacity"
            else:
                values = [100 * (config["price_tolerance_base"] - 1 - config["price_tolerance_scale"] * p["price_sensitivity"])
                          for p in members]
                unit = "percent above base tariff"
            rows.append(dict(measure="initial_threshold_median", trait=trait, level=label,
                             group_n=n, value=median(values), unit=unit))
            arms = [a for a in replay["validated_positive"] if a.split("_")[trait_index - 1] == level]
            if len(arms) != 2:
                raise ValueError("The other verbal trait must contribute equally at both levels")
            choices = sum(r[a] == r["target"] for r in opportunities for a in arms)
            if choices != sum(replay["validated_positive"][a] for a in arms):
                raise ValueError("Replayed choices disagree with the archived action counts")
            rows.append(dict(measure="choose_charger_now", trait=trait, level=label, numerator=choices,
                             denominator=2 * replay["n"], group_n=replay["drivers"], states=replay["n"],
                             value=100 * choices / (2 * replay["n"]), unit="percent of replay decisions"))
        effect = replay["contrasts"][trait]
        rates = [r["value"] for r in rows if r["trait"] == trait and r["measure"] == "choose_charger_now"]
        if abs(rates[1] - rates[0] - effect["pp"]) > 1e-8:
            raise ValueError("The paired contrast differs from its two marginal proportions")
        rows.append(dict(measure="paired_choice_difference", trait=trait, level="high minus low",
                         value=effect["pp"], low95=effect["cluster95"][0], high95=effect["cluster95"][1],
                         group_n=replay["drivers"], states=replay["n"], unit="percentage points"))
    index = {(r["measure"], r["trait"], r["level"]): r for r in rows}
    for trait in TRAITS:
        trait_index = 2 if trait == "anxiety" else 1
        for level, label in zip(LEVELS[trait], ("low", "high")):
            for role in ("COMMUTER", "GIG_WORKER"):
                members = [k for k in fleet if k[0] == role and k[trait_index] == level]
                n, positive = sum(fleet[k] for k in members), sum(charged[k] for k in members)
                rows.append(dict(measure="charged_during_workday_by_role", trait=trait, level=label,
                                 role=role, numerator=positive, denominator=n,
                                 value=100 * positive / n, unit="percent of EVs in role"))
    columns = ["measure", "trait", "level", "role", "numerator", "denominator", "group_n",
               "states", "value", "low95", "high95", "unit"]
    with (DEST / "source_data.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return index


def configure(lang):
    family = "Microsoft YaHei" if lang == "zh" else "Arial"
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [family, "DejaVu Sans"],
                         "font.size": 8.0, "text.color": INK, "axes.labelcolor": INK,
                         "axes.linewidth": .65, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": INK, "xtick.labelsize": 7.4, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})


def titles(ax, panel, title, subtitle):
    t = ax.transAxes
    ax.text(0, 1.31, panel, fontsize=12, weight="bold", transform=t)
    ax.text(.081, 1.31, title, fontsize=9.2, weight="bold", transform=t)
    ax.text(.081, 1.115, subtitle, fontsize=7.4, color=MUTED, transform=t)


def axes_base(ax, w, left):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_ylim(-.56, 1.50)
    ax.set_yticks([1, 0], [w[t] for t in TRAITS])
    ax.tick_params(axis="y", length=0, pad=5, labelsize=7.7)
    ax.tick_params(axis="x", length=3, pad=4)
    ax.set_axisbelow(True)
    # Keep a row label inside each panel's own column, independent of plot ticks.
    ax.spines["bottom"].set_bounds(*left)


def day_panel(ax, w, values):
    axes_base(ax, w, (30, 75))
    ax.set(xlim=(30, 75), xticks=[30, 45, 60, 75], xlabel=w["day_x"])
    ax.xaxis.labelpad = 6
    for y, trait in zip((1, 0), TRAITS):
        pair = [values["charged_during_workday", trait, s]["value"] for s in ("low", "high")]
        ax.plot(pair, [y, y], lw=1.45, color="#96a9af", solid_capstyle="round")
        for i, value in enumerate(pair):
            ax.plot(value, y, marker="o", markersize=6.0, markeredgewidth=1.25,
                    markeredgecolor=TEAL, markerfacecolor=TEAL if i else "white", zorder=3)
            right = value > pair[1 - i]
            label = w["high"] if i else w["low"]
            ax.annotate(f"{label} {value:.1f}%", (value, y), xytext=(5.6 if right else -5.6, 0),
                        textcoords="offset points", ha="left" if right else "right", va="center",
                        fontsize=8.2, color=TEAL if i else MUTED, weight="bold" if i else "normal")


def physical_panel(ax, w, values):
    ax.set_axis_off()
    t = ax.transAxes
    for x, level in ((.72, "low"), (.94, "high")):
        ax.text(x, .96, w[level], transform=t, ha="center", va="bottom", color=MUTED, fontsize=7.6)
    ax.plot([0, 1.0], [.90, .90], transform=t, color=PALE, linewidth=.65)
    ax.plot([0, 1.0], [.43, .43], transform=t, color=PALE, linewidth=.55)
    for y, trait, name, unit in ((.70, "anxiety", "reserve", "reserve_unit"), (.23, "price", "markup", "markup_unit")):
        ax.text(0, y + .035, w[name], transform=t, va="center", fontsize=8.2)
        ax.text(0, y - .123, w[unit], transform=t, va="center", fontsize=7.15, color=MUTED)
        for x, level in ((.72, "low"), (.94, "high")):
            v = values["initial_threshold_median", trait, level]["value"]
            ax.text(x, y, f"{v:.1f}%", transform=t, ha="center", va="center",
                    color=TEAL if level == "high" else MUTED, fontsize=9,
                    weight="bold" if level == "high" else "normal")


def choices_panel(ax, w, values):
    axes_base(ax, w, (-40, 40))
    ax.set(xlim=(-40, 40), xticks=[-40, -20, 0, 20, 40], xlabel=w["choice_x"])
    ax.xaxis.labelpad = 6
    ax.axvline(0, color="#95a7ad", ls=(0, (2, 2)), lw=.8, zorder=0)
    for y, trait in zip((1, 0), TRAITS):
        effect = values["paired_choice_difference", trait, "high minus low"]
        p, low, high = (effect[k] for k in ("value", "low95", "high95"))
        ax.errorbar(p, y, xerr=[[p - low], [high - p]], fmt="o", color=TEAL, mec=TEAL,
                    ecolor=TEAL, markersize=5.4, capsize=3.0, elinewidth=1.6, capthick=1.15)
        ax.annotate(f"{p:+.1f}".replace("-", "−"), (p, y), xytext=(0, 5.3), ha="center", va="bottom",
                    textcoords="offset points", fontsize=8.4, color=TEAL, weight="bold")
    ax.text(.5, -.53, w["ci"], transform=ax.transAxes, ha="center", fontsize=7, color=MUTED)


def draw(option, lang, values):
    configure(lang)
    w = WORDS[lang]
    fig = plt.figure(figsize=(183 / 25.4, 70 / 25.4))
    grid = fig.add_gridspec(1, 2, left=.128, right=.969, wspace=.53, bottom=.32, top=.72)
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    first = "day" if option == "workday" else "threshold"
    titles(axes[0], "a", w[first + "_title"], w[first + "_sub"])
    titles(axes[1], "b", w["choice_title"], w["choice_sub"])
    if option == "workday":
        day_panel(axes[0], w, values)
    else:
        physical_panel(axes[0], w, values)
    choices_panel(axes[1], w, values)
    fig.canvas.draw()
    stem = DEST / f"{option}_{lang}"
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=["a", "b"],
                                       row_groups=[["a", "b"]], strict=True,
                                       json_out=stem.with_suffix(".alignment.json"))
    fig.savefig(stem.with_suffix(".pdf"))
    # The vector English version is for the manuscript; the Chinese version previews in chat.
    if lang == "zh":
        fig.savefig(stem.with_suffix(".png"), dpi=600)
    else:
        fig.savefig(stem.with_suffix(".svg"))
        fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    data = collect()
    for option in ("channels", "workday"):
        for language in WORDS:
            draw(option, language, data)
