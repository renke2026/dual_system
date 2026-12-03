# Reproducing the Nanjing TN–PDN experiments

Figure and table numbers follow the December 2 study. The historical workspace kept earlier figure and table numbers in directory names. The repository contains a copy of the study files and a separate set of portable analysis tools.

## Installation

From a Git LFS checkout, use 64-bit Python 3.11.2. The tested system used Windows x64. The locked environment includes SUMO/libsumo 1.28.0, NumPy 1.26.4, pandas 2.2.3, Pydantic 2.10.6, CVXPY 1.6.5 and CPU PyTorch 2.7.1. A short ASCII checkout and virtual environment path, such as `D:\dual_github`, works with the original Windows native SUMO libraries. On Windows, Git supports long filenames with `git -c core.longpaths=true clone <URL>`.

```powershell
git lfs install
git lfs pull
py -3.11 reproduce.py check --deep

py -3.11 tools/install_offline.py
$py = (Resolve-Path ".venv/Scripts/python.exe").Path
& $py reproduce.py all
```

`check` reads all release files listed in the checksum manifest. `--deep` additionally streams and hashes every original ZIP member without extracting them to disk. The audit commands read only the members they need. To select another volume, append, for example, `--work E:/nanjing-audit`. Use that same value on subsequent commands to reuse the cache. Each checked result contains the raw values or interval-level records needed to inspect the comparison. Elapsed time is a hardware-dependent observation from the historical run.

For the independent-directory test, run `tools/isolated.py all`, `replay`, `rule` or `traffic` using the installed interpreter. It routes caches and temporary files to a new profile and blocks Python-level external network and study file access outside the supplied directories. The live GPU probe permits only its own loopback endpoint. [Independent verification report](VERIFICATION.md) · [Offline environment and licenses](environment/README.md)

## Paper-to-evidence map

Here, **case** denotes [the frozen study](study/table5_320_candidate01/). Each ZIP member keeps its original study-relative path. Use [archives.csv](metadata/archives.csv) to locate a ZIP, [runs.csv](metadata/runs.csv) to identify a specific manifest, and [raw_files.csv](metadata/raw_files.csv) to resolve a member by SHA-256.

| Final manuscript item | Primary evidence | What the reproduction computes |
| --- | --- | --- |
| Figures 1–3, Tables 1–5 | [Frozen simulator](study/table5_320_candidate01/source/), [case inputs](study/table5_320_candidate01/inputs/), [Figure 3 map sources](study/manuscript_graphics/map/) | Tables 1, 2, 4 and 5 describe the state machine, filters, personas and strategies. `scenario` checks all 15 entries in Table 3a and the 12 fleet cells, including printed shares, in Table 3b. |
| Figure 4 | `figure04-*` ZIPs, [historical four-policy comparison](study/table5_320_candidate01/figure5/comparison.json) | Re-aggregates minute-level energy and charging sessions for four strategies. The extra nine hours complete charging visits that start on day one. Restores the two role weights used for the observed hourly benchmark from the earlier parking-run meters. |
| Figure 5 | `figure05-*`, `main-seed42`, [matched workday protocol and original source tables](study/table5_320_candidate01/section55/workday_policy_swap/) | Rebuilds 72 strategy-hour rows from metered energy and compares all 583 discretionary choices. The top SC-MNL choice and the matched-condition LLM agree on 530. |
| Figure 6 and Table 6 | `main-seed*`, `event-*`, `pure-7b-short-probe`, [published-data input](study/table5_320_candidate01/figure8/combined_options/Figure_8_combined_source_data.json) | Reconciles accepted replies against token records and counts discarded tokens. Figure 6 counts decision calls in two-hour bins including their ending minute. Table 6 includes all call types and uses the controller wall clock. |
| Figure 7 | `figure07-*`, `main-seed42`, `event-42`, event timing and Pure-LLM probes, [scaling scripts](study/table5_320_candidate01/section633_scalability/) | Computes both series for each of 64, 160, 320, 640 and 1,024 assigned vehicles. All five dual-system points and the 320-vehicle event point are measured. Other event points use stratified projections. Every Pure-LLM point uses a short-probe projection. Figure 7 includes initialization in the measured timings. |
| Table 7 | `table07-contexts-*`, `table07-replies`, [paired contexts and study design](study/table5_320_candidate01/table6_five_seeds/) | Re-scores the original reply text using the archived parser, Pydantic repair rules and state-machine checks. There are 216 contexts, two prompt arms and five seeds, hence 2,160 replies. The formal panel uses the first 192 contexts, 48 per state, for 1,920 replies. The last three columns apply different handling to the same masked replies. |
| Table 8 | `table08-*`, [seed-123 metric definitions](study/table5_320_candidate01/table7_deadline/), [other seeds](study/table5_320_candidate01/table7_deadline_seeds/) | Reconstructs travel times, energy paid for and closing-battery adjustment separately for all 30 evaluation days, using activity records, charging meters and boundary SoC. Compares the six seed-123 rows with the reported values. |
| Figure 8 | `figure08-persona`, `main-seed42`, [analysis and protocol](study/table5_320_candidate01/section62_heterogeneity/) | Rebuilds distance from SUMO trip records and charging energy from the vehicle meters. Re-scores four persona variants plus a repeat control at 132 matched opportunities, 660 saved replies in all. |
| Figure 9 | `figure09-*`, [multiday protocol and source snapshot](study/table5_320_candidate01/section54_adaptation/) | For 320 selected vehicles, rebuilds prior-day recall, nightly preference changes and adverse episode rates for two ten-workday runs. The separate day-two no-retrieval reference has 23 adverse outcomes among 152 episodes. |
| Tables C.1 and C.2 | `appendix-c-*`, `main-seed*`, [sensitivity and feeder code](study/table5_320_candidate01/appendix_cd/) | C.1 reads each of five settings over five seeds. For C.2, `pressure` takes the five nominal metered-demand traces, applies the specified slack voltages and limiter settings and reruns the interval controller and independent AC sweep. It also checks the near-threshold control. |
| Tables D.1–D.3 | [Model provenance](metadata/models/), [main source](study/table5_320_candidate01/source/), `appendix-d-*`, `main-seed*` | D.1 and D.2 specify the inference and retrieval settings. D.3 recalculates action validity and token use for three models across five seeds, including the model-specific Pure-LLM projections. Original interrupted Llama prefixes and discarded-token accounting are included. |

The scenario and table checks compare frozen inputs and fresh calculations with the reported cell values, preserving their original rounding. The map generator accepts the network, feeder and frozen tiles as inputs. Its output stem can be set to the map path used by the historical Figure 3 layout script. The numerical figure commands export their data as CSV. [Reported numerical values](metadata/reported-values.json) · [Map source files](study/manuscript_graphics/map/)

## Running the original experiments

### Main workday, four charging strategies and scaling

The commands below create a fresh simulator working copy. CPU replay defaults to `work/simulator` in the checkout. Model acquisition, setup and live simulation default to a sibling directory named after the checkout plus `-runtime`. Use the same `--work PATH` throughout if choosing another volume. The runner validates the simulator files and physical inputs against the selected manifest. It relocates the machine-specific Python launcher, input paths and model path in the working copy. The source and records under `study/` and `raw/` retain their original bytes.

```powershell
& $py tools/simulate.py embeddings
& $py tools/simulate.py plan --seed 42
& $py tools/simulate.py replay --seed 42
& $py tools/simulate.py setup
& $py tools/simulate.py live --seed 42
& $py tools/simulate.py live --strategy event --seed 123
& $py tools/simulate.py live --archive figure04-rule
& $py tools/simulate.py live --archive figure07-n0064
```

For main dual-system runs choose seeds 42, 123, 456, 789 or 1024. The event-triggered workdays have completed data for 42, 123, 456 and 789. The event seed-1024 directory contains only an initiation log. For Figure 4 use `figure04-full`, `figure04-event-followup`, `figure04-rule` or `figure04-mnl`. For Figure 7 the available additional archives end in `n0000`, `n0064`, `n0160`, `n0640` and `n1024`. The 320-EV point uses the main seed-42 record. The zero-coverage run measures a physical timing baseline.

`embeddings` unpacks the two bundled revision-pinned retrieval models. The replay command does this automatically. `replay` feeds the original replies and memory identities to the running physical simulator. A new directory under `work/runs/` contains `invocation.json`, the output manifest and `replay_check.json`. The first `setup` obtains the pinned official Qwen2.5-7B BF16 checkpoint and tokenizer, reproduces the recorded BF16-to-Q4_K_M conversion with the b12556 Windows binary and eight quantizer threads, and verifies the complete GGUF against the study manifest. The converter archive and its extra SentencePiece wheel are hash-pinned. Quantization uses the pinned generic x64 CPU backend and requires about 35.2 GB for the checkpoint, temporary BF16 and quantized file together, plus the runtime. `--all-models` also obtains the two original comparison GGUFs from immutable Hugging Face revisions. The model requirements give the exact byte lengths and fingerprints. [Model requirements](model-requirements.json)

`live` generates fresh calls through the local server. The original profile uses build b12556-50518b64c with four slots at 8,192 tokens each. A GPU with a compatible CUDA driver is required for that profile. By default the local server uses loopback port 18080. The paper's wall-clock observations are available in each raw manifest.

### Matched probes, ablations, adaptation and appendix runs

These historical drivers cross-check original absolute Windows paths. The release includes the 37-node Nanjing inputs. When calling a frozen simulator’s `scripts/run_local.py` directly, pass `--case nanjing`. To use them unchanged, restore the original layout on a **fresh Windows installation or an empty D: drive workspace**. Keep the checkout at a different location, such as `D:\dual_github`. The restore tool accepts an empty destination or its own previously marked destination. A complete restore adds about 47.44 GB of raw files plus the source tree. For offline inspection use `--archive NAME.zip` one or more times.

```powershell
$runtimeWork = (Join-Path (Get-Location).Path "../dual-experiment-runtime")
$py = (Resolve-Path ".venv/Scripts/python.exe").Path
& $py tools/simulate.py setup --all-models --work $runtimeWork
& $py tools/restore.py --dest D:/dual-system1120 --runtime "$runtimeWork/simulator"
$case = "D:/dual-system1120/table5_320_candidate01"
$env:PYTHONUTF8 = "1"
$env:HF_HOME = "$runtimeWork/simulator/.cache/huggingface"
$env:PYTHONHASHSEED = "42"
```

`restore.py` recreates the recorded physical input aliases and, when passed `--runtime`, the environment and model-cache directory junctions. The specialized drivers write their own summaries and some use fixed output locations. Use this restored working copy for experiments. To retain the originals while rerunning a driver with a fixed result filename, archive or rename its output in the working copy first. The immutable evidence remains in the ZIPs.

| Experiment | Driver in the restored working copy |
| --- | --- |
| Table 6 Pure-LLM probe | `& $py "$case/probe_pure_llm.py" --output D:/new-results/pure7b`. The probe uses the eight specified minutes and 24 assigned vehicles. |
| Table 7 free-decoder probe | `& $py "$case/source/scripts/paper_action_validity.py" run --contexts "$case/table6_five_seeds/paired_contexts.json" --output D:/new-results/table7 --seeds 42 123 456 789 1024 --limit 216 --common-action-contract --explicit-mental-states --shared-context --max-output-tokens 512`. The recorded generation profile uses temperature 0.7 and free text decoding. |
| Table 8 matched full, shutdown and ablation arms | The seed-123 driver accepts e.g. `& $py "$case/table7_deadline/run.py" full_day2 --attempt 99`. For other roster seeds use e.g. `& $py "$case/table7_deadline_seeds/run.py" --seed 42 --arm full_day2 --attempt 99`. Use a fresh attempt number. The restored completed learning day supplies the history. Seed, arm, interruptions, battery settlement and six arm names are in the [protocol](study/table5_320_candidate01/table7_deadline/protocol.json). |
| Figure 5 choice substitution | `& $py "$case/section55/workday_policy_swap/run_day.py" qwen D:/new-results/choice`. The other switch values are `native`, `mode`, `qwen_timing` and `permuted_timing`. See [protocol and original source tables](study/table5_320_candidate01/section55/workday_policy_swap/). |
| Figure 8 matched persona replies | `& $py "$case/section62_heterogeneity/persona_replay.py" --run`. The driver resumes its ledger. For fresh calls in the restored copy, move the existing `persona_replies.jsonl` to a backup first. |
| Figure 9 paired ten-day runs | `& $py "$case/section54_adaptation/run_study.py" --output D:/new-results/ten-day`. This uses the dedicated scheduled-source snapshot and its registered job file. |
| Appendix C and D | `& $py "$case/appendix_cd/run_day.py" --seed 42 --tier pricing_extreme --output D:/new-results/pricing42`. For another model use e.g. `--model Qwen2.5-3B-Instruct --tier reference --audit`. Set `PYTHONHASHSEED` to the trial seed before each invocation. The local model served on the chosen port must match the requested profile. The launcher also accepts an unused `--port`. |

Inspect the command-line help and the corresponding archived protocol for further switches. The external work directory holds the three verified GGUFs under `simulator/.cache/local_models/`. On later runs, `tools/simulate.py models --all-models --offline --work PATH` verifies the cached files locally. Their original responses and counters are included in the repository.

## What was verified

The original independent check used a separate checkout and a new virtual environment. The statistics and recorded-response replay use the bundled assets. Fresh inference requires the model acquisition step above. The numerical checks, original-reply audit and fresh-inference coverage are documented separately. [Independent verification report](VERIFICATION.md) · [External model acquisition and file hashes](metadata/verification/model-acquisition.json)

- The case parameters and fleet counts in Tables 3a and 3b match the frozen XML, role rosters and runtime settings. The six quantitative tables match the archived reference values at the displayed precision, including the defined empty cells. [Case parameters](metadata/verification/scenario.json) · [Cell-level calculations](metadata/verification/tables.json)
- Figures 4–9 were recomputed from the logs and checked against archived source series. The feeder stress test was rerun for all five seeds and compared interval by interval to the archived results. Both public GPS files were reprocessed and reproduced the hourly activity and screening counts. [Numerical outputs](metadata/verification/)
- A complete seed-42 reply replay reproduced the four physical ledgers byte for byte with zero new local or remote calls. The lookup of source and input hashes in the run manifest is independent of the figure tables. [Replay fingerprints](metadata/verification/seed42_replay.json)
- The rule-only Figure 4 arm also ran from its physical inputs for 1,980 minutes with zero model calls. Its four newly produced ledgers matched the archived bytes. [File-by-file comparison](metadata/verification/independent-audit.json)
- Eight new local Qwen requests used the fixed four-state selector, both Table 7 prompt arms and seed 42. After generation, the original scorer recovered the same applied action name in eight cases, the same raw error categories in seven, and identical reply text in one. First obtain all three weights with `tools/simulate.py models --all-models`. Then run `tools/isolated.py setup` and `tools/isolated.py probe` using the same external working directory to repeat the panel. [Fresh replies](metadata/verification/table7-probe/replies.jsonl) · [Paired results](metadata/verification/table7-probe/comparison.json)
- The 108 archived simulation manifests include 101 marked completed, five marked failed or interrupted and two retaining their original running status. Several other ZIPs contain probes or panels with their own protocols instead of a simulation manifest. A resumed run can combine an earlier reply prefix with new calls. The manifest and reply ledger expose those counts. [Run status and lineage](metadata/runs.csv)
- The earlier parking-rule run provides the role weights for the Figure 4 charging reference. Its metered weights were independently recalculated. Five source files in that historical auxiliary run could not be recovered at the exact recorded revision. Their expected hashes and blank source paths are preserved. The original final main run, Figure 4 strategy runs and completed ten-day trials have matching frozen simulator sources. [Historical source coverage](metadata/historical_source.csv)
- The package-level check establishes consistency with the files assembled for this release. The replays and cross-checks provide computational evidence. There is no independently timestamped third-party attestation of the original execution. The full set of GPU inference trials was not rerun during packaging.
