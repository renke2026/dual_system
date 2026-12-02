"""Typeset the verified tables and their manuscript text."""
import argparse
import json

import pandas as pd

from run_day import MODELS, SEEDS, TIERS
from summarize_appendices import OUT


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[top=21mm,bottom=21mm,left=18mm,right=18mm]{geometry}
\usepackage[OT1]{fontenc}
\renewcommand{\rmdefault}{cmr}
\usepackage{booktabs,amsmath}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.12}
\begin{document}
"""


def pm(row, key, places):
    return rf"\({row[key+'_mean']:,.{places}f} \pm {row[key+'_std']:,.{places}f}\)"


def block(caption, title, alignment, columns, body, note):
    lines = [r"\smallskip", rf"\noindent\textbf{{{caption}}}\par", title + r"\par",
             r"\smallskip", r"{\small", rf"\begin{{tabular}}{{{alignment}}}",
             r"\toprule", " & ".join(columns) + r" \\", r"\midrule"]
    for row in body:
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip", note, r"\par}", r"\medskip"]
    return "\n".join(lines)


def pressure():
    design = json.loads((OUT / "table_c2_design.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(OUT / "table_c2_by_seed.csv")
    df = pd.read_csv(OUT / "table_c2_summary.csv").set_index(["slack_pu", "limiter"])
    if len(df) != 9 or len(raw) != 45 or set(raw.seed) != set(SEEDS):
        raise ValueError("Complete pressure-test evidence is required")
    marginal = pd.read_csv(OUT / "table_c2_near_threshold.csv")
    marginal_design = design["near_threshold"]
    if (len(marginal) != 20 or marginal.duplicated(["seed", "limiter"]).any()
            or set(marginal.seed) != set(SEEDS) or not marginal.slack_pu.eq(marginal_design["source_voltage_pu"]).all()
            or set(marginal.limiter) != {"off", "mild", "default", "strong"}):
        raise ValueError("Check the matched near-threshold replays")
    labels = {"off":"Disabled", "mild":"Mild", "default":"Default", "strong":"Strong", "higher_floor":"High floor"}
    lines = []
    for (slack, kind), row in df.iterrows():
        on, slope, floor = design["tiers"][kind]
        lines.append([f"{slack:.3f}", labels[kind], f"{slope:g}" if on else "---", f"{floor:.2f}" if on else "---",
                      pm(row, "min_ac_pu", 5), f"{row.active_minutes_mean:.0f}",
                      f"{row.below_threshold_minutes_mean:.0f}", pm(row, "withheld_kwh", 2), pm(row, "withheld_pct", 2)])
    avg_request = df.loc[(.93,"off"), "requested_kwh_mean"]
    request_sd = df.loc[(.93,"off"), "requested_kwh_std"]
    default = df.loc[(.93,"default"), "withheld_kwh_mean"]
    off = df.loc[(.93,"off"), "min_ac_pu_mean"]
    strong = df.loc[(.93,"strong"), "min_ac_pu_mean"]
    higher = df.loc[(.93,"higher_floor"), "withheld_kwh_mean"]
    floor_minutes = df.loc[(.93,"higher_floor"), "floor_binding_bus_minutes_mean"]
    no_ev = design["base_load_only"]
    if any(case["minutes_below_threshold"] != 60 for case in no_ev.values()):
        raise ValueError("Check the base-load-only voltage comparison")
    no_ev_max = max(case["max_of_minute_minima_ac_pu"] for case in no_ev.values())
    marginal_base = marginal_design["base_load_only"]["min_ac_pu"]
    marginal_source = marginal_design["source_voltage_pu"]
    marginal_default = marginal[marginal.limiter.eq("default")]
    marginal_under = marginal_default.below_threshold_minutes.gt(0).sum()
    marginal_minutes = marginal_default.below_threshold_minutes.max()
    marginal_signals = marginal_default.minutes_with_reduced_next_factor.gt(0).sum()
    marginal_recovery_wh = marginal.first_recovery_minute_withheld_kwh.max() * 1000
    if marginal.withheld_kwh.abs().max() > 1.e-8:
        raise ValueError("Check the near-threshold energy result before composing the diagnostic")
    table = block("Table C.2", "Charging curtailment under a one-hour upstream voltage sag.", r"@{}llrrlrrll@{}",
                  [r"\shortstack{Source\\(p.u.)}", "Limiter", r"\(\kappa\)", r"\(\gamma_{\min}\)",
                   r"\shortstack{Min. AC voltage\\(p.u.)}", r"\shortstack{Curtail.\\(min)}",
                   r"\shortstack{Below 0.920\\(min)}", r"\shortstack{Withheld\\(kWh)}",
                   r"\shortstack{Withheld\\(\%)}"],
                  lines, (f"Mean $\\pm$ sample SD across five demand traces. Requested charging energy averaged "
                          f"{avg_request:.2f} $\\pm$ {request_sd:.2f} kWh per hour. Curtailment duration counts minutes with "
                          "positive withheld energy. The last column divides withheld energy by that trace's "
                          "requested charging energy."))
    return rf"""
\subsection*{{Voltage-triggered charging curtailment}}
We replayed the nodal charging demand from five nominal workdays during {design["sag_start"]}--{design["sag_end"]}, the clock hour with the highest mean feeder load in the seed-42 reference run. The feeder source voltage was set to 0.940 or 0.930 p.u. for that hour. Within each trace, the compared settings shared the same active and reactive base loads, charging requests, and pricing rule. The replay held charging requests fixed and evaluated the immediate response of the feeder.

At each charging bus the controller sets the next minute's charging-power factor to \(1\) when \(V_j \geq 0.920\) p.u. and to \(\max\bigl(\gamma_{{\min}},\,1-\kappa(0.920-V_j)\bigr)\) below the threshold. Each replay starts from the previous minute at the nominal source voltage. We verify the resulting nodal injections with a nonlinear AC power-flow calculation.

{table}
In both sags in Table C.2, every enabled setting reduced charging power in 59 of the 60 stressed minutes. The one-minute control lag accounts for the first minute. At 0.930 p.u., increasing the slope from 5 to 15 raised the average withheld energy from {df.loc[(.93,"mild"),"withheld_kwh_mean"]:.2f} to {df.loc[(.93,"strong"),"withheld_kwh_mean"]:.2f} kWh. The minimum AC voltage rose from {off:.5f} p.u. with the limiter disabled to {strong:.5f} p.u. with the strong setting. At least one bus remained below 0.920 p.u. throughout the sag in every run.

The original floors of 0.05--0.30 stayed below the limiting factors reached in these tests. At a fixed slope of 10, a 0.90 floor was binding for an average of {floor_minutes:.1f} charging-bus-minutes and reduced withheld energy from {default:.2f} to {higher:.2f} kWh. An AC calculation with all EV demand removed found that the lowest bus voltage in each minute stayed at or below {no_ev_max:.5f} p.u. under both sags. The controller relieved charging demand, and the base load under the upstream sag sustained the undervoltage.

We also selected the lowest source setpoint in 0.001-p.u. increments for which the base-load-only AC minimum remained at least 0.0005 p.u. above the threshold. At {marginal_source:.3f} p.u., the base-load-only minimum was {marginal_base:.5f} p.u. Adding EV demand caused AC undervoltage in {marginal_under} of the five traces, for up to {marginal_minutes} minutes. The default controller reduced a local limit in {marginal_signals} traces. There was no charging demand at those buses when the reduced limits took effect within the sag hour. The first minute after source-voltage recovery retained the prior limits and withheld at most {marginal_recovery_wh:.2f} Wh.
"""


def nominal():
    df = pd.read_csv(OUT / "table_c1_summary.csv").set_index("tier")
    raw = pd.read_csv(OUT / "table_c1_by_seed.csv")
    if len(raw) != 25 or not raw.curtailed_kwh.eq(0).all() or not raw.below_critical_minutes.eq(0).all():
        raise ValueError("Review the nominal operating regime before composing Appendix C.1")
    matched = raw.pivot(index="seed", columns="tier", values="peak_load_mw")
    if set(matched.index) != set(SEEDS) or set(matched.columns) != set(TIERS) or matched.isna().any().any():
        raise ValueError("Each nominal tier must include the same complete set of seeds")
    specs = {
        "reference": ("Reference", r"Default parameters"),
        "pricing_mild": ("Pricing, mild", r"\((0.96, 0.90, 2, 5, 5)\)"),
        "pricing_extreme": ("Pricing, extreme", r"\((0.99, 0.94, 4, 15, 15)\)"),
        "energy_mild": ("Energy, mild", r"\((0.01,0.03,0.10,0.20,0.35)\)"),
        "energy_tight": ("Energy, tight", r"\((0.04,0.08,0.20,0.40,0.60)\)"),
    }
    cells = [[*specs[tier], pm(df.loc[tier], "peak_load_mw", 3), pm(df.loc[tier], "min_voltage_pu", 5),
              pm(df.loc[tier], "peak_price_multiplier", 2), pm(df.loc[tier], "llm_requests", 1)] for tier in specs]
    tab = block("Table C.1", "Full-day sensitivity analysis in the 37-road-junction Nanjing scenario.",
                r"@{}llllll@{}", ["Configuration", "Perturbed parameters", r"\shortstack{Peak load\\(MW)}",
                 r"\shortstack{Min. voltage\\(p.u.)}", r"\shortstack{Peak price\\multiplier}",
                 r"\shortstack{LLM\\requests}"], cells,
                r"""Mean \(\pm\) sample SD for seeds 42, 123, 456, 789, and 1024. Peak load is the maximum one-minute feeder load, including charging and base load. Peak price is the highest nodal multiplier after the five-minute moving average. LLM requests include daytime decisions and end-of-day processing.""")
    avg = raw.groupby("tier").daytime_decisions.mean()
    mild_price = df.loc["pricing_mild", "peak_price_multiplier_mean"]
    extreme_price = df.loc["pricing_extreme", "peak_price_multiplier_mean"]
    p_min, p_max = df.peak_load_mw_mean.min(), df.peak_load_mw_mean.max()
    v_min, v_max = raw.min_voltage_pu.min(), raw.min_voltage_pu.max()
    max_threshold = raw.threshold_pu.max()
    paired_diff = matched.subtract(matched.reference, axis="index").abs().max().max()
    extreme_peak_change = matched.pricing_extreme - matched.reference
    return rf"""
\subsection*{{Full-day parameter sensitivity}}
We used the 37-junction Nanjing road network coupled to the 33-bus feeder, with the same 320 dual-system EVs, rule-controlled background EVs, trip plans and opening SoC as in the main experiments. Each setting ran from 00:00 to 24:00 and included nightly processing. We varied one parameter family at a time within each of the five execution seeds.

The pricing tuple contains the safe and critical voltages, the upper multiplier of the linear segment, the multiplier cap, and the exponential coefficient. Their default values are \((0.98,0.92,3,10,10)\). For the energy thresholds, the tuple contains the survival reserve, the comfort intercept and anxiety coefficient, and the corresponding panic intercept and coefficient. The default tuple is \((0.02,0.05,0.15,0.30,0.50)\). The alternate comfort coefficient is 0.05 lower in each tier. The tight tier keeps the panic threshold within the feasible SoC range for all assigned anxiety levels.

{tab}
The minimum bus voltages over the tested days ranged from {v_min:.5f} to {v_max:.5f} p.u., above the highest critical voltage of {max_threshold:.3f} p.u. The mild and extreme pricing tiers had mean peak multipliers of {mild_price:.2f} and {extreme_price:.2f}, respectively. Mean peak feeder demand ranged from {p_min:.3f} to {p_max:.3f} MW across tiers. Under extreme pricing, the within-seed change in peak demand relative to the reference ranged from \({extreme_peak_change.min():+.3f}\) to \({extreme_peak_change.max():+.3f}\) MW. Across all settings, the largest absolute difference from the reference within matched seeds was {paired_diff:.3f} MW. The mild and tight energy tiers averaged {avg.loc["energy_mild"]:.1f} and {avg.loc["energy_tight"]:.1f} daytime decisions. Metered curtailment was zero throughout, so we evaluated the active limiter under a source-voltage disturbance.
"""


def cross_model():
    df = pd.read_csv(OUT / "table_d3_summary.csv").set_index("model")
    raw = pd.read_csv(OUT / "table_d3_by_seed.csv")
    meta = json.loads((OUT / "table_c1_d3_status.json").read_text(encoding="utf-8"))
    pairs = set(raw[["model", "seed"]].itertuples(index=False, name=None))
    expected = {(model, seed) for model in MODELS for seed in SEEDS}
    if (len(raw) != len(expected) or pairs != expected or set(df.index) != set(MODELS)
            or any(key.startswith("D.3/") for key in meta["missing"])):
        raise ValueError("Complete and verified three-model data are required")
    metrics = [(r"Invalid JSON rate (\%)", "invalid_json_pct", 2),
               (r"Hallucinated station ID (\%)", "hallucinated_station_pct", 2),
               (r"Final illegal action (\%)", "final_illegal_pct", 2), ("Total tokens (M)", "total_tokens_m", 3),
               (r"Token reduction vs.\ Pure-LLM (\%)", "token_reduction_pct", 3)]
    body = [[label, *(pm(df.loc[model], key, dp) for model in MODELS)] for label, key, dp in metrics]
    estimates = [meta["pure_llm"][model]["estimated_tokens"] / 1.e6 for model in MODELS]
    tab = block("Table D.3", "Cross-model comparison in the 37-junction Nanjing scenario.",
                r"@{}lccc@{}", ["Metric", r"\shortstack{Qwen2.5-7B-Instruct\\(main-text model)}",
                                 "Qwen2.5-3B-Instruct", "Llama 3.1-8B-Instruct"], body,
                r"""Mean \(\pm\) sample SD across the five full-day execution seeds. The Pure-LLM denominator is a separate model-specific estimate shared across its five runs.""")
    raw_n = raw.groupby("model").decision_responses.sum()
    final_n = raw.groupby("model").forwarded_actions.sum()
    n_slots = raw.groupby("model").server_slots.unique()
    if any(len(n_slots[model]) != 1 for model in MODELS):
        raise ValueError("A model used different serving configurations across workdays")
    slots = ", ".join(str(n_slots[model][0]) for model in MODELS)
    timeouts = ", ".join(f"{raw.loc[raw.model.eq(model), 'api_timeout_s'].max():g}" for model in MODELS)
    continued = int(raw.resumed_reply_count.gt(0).sum())
    workdays = "workday" if continued == 1 else "workdays"
    recovery = (f" For {continued} interrupted {workdays}, the simulator restored the recorded responses "
                "from the same run before issuing further model requests." if continued else "")
    first, second, third = [f"{int(final_n[m]):,} of {int(raw_n[m]):,}" for m in MODELS]
    num = raw.groupby("model").final_illegal.sum()
    statement = (f"All forwarded decisions passed the final legality check. The planner forwarded "
                 f"{first}, {second}, and {third} replies, in table order."
                 if not num.any() else
                 "The numbers of illegal actions among forwarded decisions were "
                 + ", ".join(f"{int(num[m])} of {int(final_n[m])}" for m in MODELS) + " in table order.")
    return rf"""
\subsection*{{D.2. Cross-Model Robustness}}
We used the Qwen2.5-7B-Instruct workdays from the main experiments and repeated the experiment with Qwen2.5-3B-Instruct and Llama 3.1-8B-Instruct. The three models shared the 37-junction road network and 33-bus feeder, the same 320 EVs and architecture, and seeds 42, 123, 456, 789, and 1024. We ran all models locally with Q4\_K\_M weights, 8,192 tokens per slot, temperature 0.7, top-\(p=0.8\), top-\(k=20\), and JSON-object generation. The model-specific tokenizers and chat templates were retained. The servers allocated {slots} concurrent slots, with request deadlines of {timeouts} s, respectively.{recovery}

Invalid JSON is a decision reply that could not be parsed as an object. A station-ID error is a missing or out-of-list identifier for a reply that requires a charger. Both rates use the decision replies received by the parser as their denominator. The final illegal-action rate uses the actions forwarded by the constrained planner. The rule layer handles rejected replies. The reported tokens include metered day and night calls and the usage returned for responses discarded at the output limit.

As in the main runtime comparison, we measured the Pure-LLM token rate for each model on the same 24 vehicles and eight sampled minutes in a rule-driven workday. We scaled its 192 measured calls to one request per EV per simulated minute, for 460,800 requests. The estimates were {estimates[0]:.2f}, {estimates[1]:.2f}, and {estimates[2]:.2f} million tokens, in table order.

{tab}
{statement}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    section = p.add_mutually_exclusive_group()
    section.add_argument("--stress-only", action="store_true")
    section.add_argument("--cross-model-only", action="store_true")
    args = p.parse_args()
    appendix_c_title = r"\section*{C. Sensitivity Analysis of Key Mechanism Parameters}" + "\n"
    if args.stress_only:
        name = "Appendix_C_pressure_test"
        content = appendix_c_title + pressure()
    elif args.cross_model_only:
        name = "Table_D3_Cross_model_37node"
        content = cross_model()
    else:
        name = "Appendices_C_and_D3_37node"
        content = appendix_c_title + nominal() + r"\clearpage" + pressure() + r"\clearpage" + cross_model()
    text = PREAMBLE + content
    final = OUT / (name + ".tex")
    final.write_text(text + r"\end{document}" + "\n", encoding="utf-8")
    print(final)


if __name__ == "__main__":
    main()
