# 数据来源和使用口径

主实验使用 [七个冻结的输入文件](study/table5_320_candidate01/inputs/)。`agents_file` 是 1,111 辆纯电动车的画像和行程，`npcs_file` 是 8,653 辆背景车，`net_file` 是 SUMO 路网，`grid_file` 是配电网，`station_file` 是充电站、接入母线和电价表，`taz_file` 和 `type_file` 描述交通分区。实验使用的具体文件和 SHA-256 记在每次运行的 `run_manifest.json` 中。[历史输入路径与仓库路径对照](metadata/input_origins.csv)

## 外部观测与工程案例

| 来源 | 论文中的用途 | 仓库材料 |
| --- | --- | --- |
| Xie (2025)，南京出租车轨迹，Mendeley Data v1，CC BY-NC-SA 4.0 | 在案例边界内，按小时统计去重后的行驶车辆分钟数。2019-10-17 用于交通参考，2019-10-18 为留出日。 | 原发布者已对涉及隐私的数据作脱敏处理。仓库保留两个公开 CSV 的原始字节，只重新打包。其使用和再分发遵循上游的署名、非商业和相同方式共享条款。[两日原始文件](data/nanjing-taxi-2019.zip) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) [原数据](https://data.mendeley.com/datasets/v7pspdn6sh/1) · [原始文件指纹](metadata/taxi_sources.json) · [归档交通统计](study/dualfuxian/dualsystem-实验/diagnostics/nanjing_experiments_20261122/37nodes/foundation_validation/) |
| Zhan et al. (2025)，2020–2021 年七城电动车观测，Zenodo v1.0，CC BY 4.0 | 对工作日私家和运营电动车的小时曲线按角色归一化，再用原停车实验各角色日充电量加权，构成图 4、5 的充电参照。 | 上游发表的数据表另存为九份命名 CSV。`source.json` 记录原始 URL、MD5 和 SHA-256。充电功率原表为 `charging_load.csv`。权重来源为 `raw/figure04-energy-weights.zip` 中的逐车计量记录。[Zenodo 数据](https://zenodo.org/records/13852045) · [存档数据表](study/dualfuxian/dualsystem-实验/diagnostics/physical_foundation_20261122/observations/zhan_2025/) |
| Xue et al. (2020)，世界资源研究所报告 | 图 4 私家车开始充电时刻。原观测为 2018 年南京私家插电车辆各充电方式合计。 | 从中文报告印刷页 35 的图 11 提取南京曲线的 24 个矢量顶点。JSON 记录报告校验值、提取方法及百分比，同目录有提取脚本。[报告](https://doi.org/10.46830/wrirpt.19.00061) · [数字化结果](study/dualfuxian/dualsystem-实验/diagnostics/nanjing_experiments_20261122/37nodes/foundation_validation/observations/wri_nanjing_private_starts_2018.json) |
| Wu et al. (2024)，南京中心城区运营电动车快充订单，2021 年 3–8 月 | 图 4 快充时长的三个分组。 | 归档的汇总计数依次为 400,127、6,647,523 和 1,304,983。分组边界和来源位于比较文件的 `duration_reference` 字段。原研究发表的是分组计数。[论文](https://doi.org/10.3390/su16114842) · [比较数据](study/table5_320_candidate01/figure5/comparison.json) |
| Wang (2024)，全国纯电动出租车快充 SoC 分布 | 图 4 使用 2021 年各车平均快充初始 SoC 的分箱分布。 | 从原书图 5.43 的蓝色柱高数字化并归一化，保留了分箱、年份与提取方法。该参照也用于运营车参数校准。[原书章节](https://doi.org/10.1007/978-981-99-6411-6_5) · [分箱和提取记录](study/dualfuxian/dualsystem-实验/diagnostics/37nodes_seed42/fixed_daily_validation/figure5_observed_references.json) |
| 南京统计、交通部门数据及江苏调查参数 | 按车型和用途配置表 3b 的车队规模与构成。文件区分南京存量数据和借用的江苏网约车占比。 | `fleet_calibration.json` 给出年份、数据项、原始链接、假设及取整后的车辆数。[车队口径和政府来源](study/dualfuxian/dualsystem-实验/diagnostics/37nodes_seed42/fleet_2025/inputs/fleet_calibration.json) |
| 南京路网、V2Sim B0 工程馈线、OpenStreetMap 底图 | 图 3 和仿真的路网与配电网；工程馈线用于计算模拟电压和负荷。 | 仿真使用冻结 XML。地图按 OpenFreeMap 快照保存了 42 个矢量瓦片和来源清单。底图数据 © OpenStreetMap contributors，瓦片经 OpenFreeMap / OpenMapTiles 提供。[V2Sim 论文](https://doi.org/10.1109/TSG.2025.3560976) · [地图来源](study/manuscript_graphics/map/nanjing_map_tiles_z12/source.json) · [OpenStreetMap 署名](https://www.openstreetmap.org/copyright) |

图 4 的拟合评估使用了参与校准的充电参照。仓库保留了最终共享车队、校准前车队、功率选择记录、候选比较和原运行的评分脚本。两天出租车活动曲线用于交通时序核查，不能代替南京实测馈线负荷或独立充电验证样本。[校准记录与候选比较](study/dualfuxian/dualsystem-实验/diagnostics/fit320/) · [最终功率选择](study/dualfuxian/dualsystem-实验/diagnostics/fit320/f5_shared_power_exposure/power_exposure_calibration.json)

在仓库根目录执行下列命令，可从本地压缩包取出两天 GPS 文件并核对各自的 SHA-256。第二条命令按原筛选规则重建两个工作日的小时分布。

```powershell
python tools/fetch_taxi.py --out work/observations
python tools/traffic.py --data work/observations --out work/results
```

## 仿真原始文件

每个 ZIP 中保存原实验文件本身。不同类型的运行会产生不同类型的日志。车辆 ID 是仿真车队中的标识。公开脱敏轨迹单独保存在 `data/`。

| 文件 | 可核查的内容 |
| --- | --- |
| `run_manifest.json`、`batch.json`、`process.json` | 运行状态、种子、设置、完成步数、输入文件、源码指纹、模型指纹、重试和续跑 |
| `api_replies.jsonl`、`llm_usage.csv`、`memory_identities.jsonl` | 逐次回复、调用类型、token、实际下发动作、回放顺序和记忆身份 |
| `agent_loads.csv`、`charging_events.csv`、`activity_outcomes.csv` | 逐车分钟充电量、插拔与到离站事件、行程起止和延误 |
| `agent_trajectories.csv`、`sumo/tripinfo_day_*.xml` | 仿真位置与状态、SUMO 记录的实际行驶距离和完成行程 |
| `grid_intervals.csv`、`grid_bus_intervals.csv`、`grid_stats.csv` | 分钟级电网总量、母线级电压与负荷、价格变化 |
| `episode_logs.csv`、`agent_evolution.csv`、`raw_memories.csv` | 回合评价、跨日偏好更新和记忆检索 |
| 专用实验的 `replies.jsonl`、`choices.jsonl` 及 action audit | 配对情境原始回复、站点选项、评分、验证及执行分母 |

归档保留原路径和本机运行时间，方便对照来源。使用 [压缩包索引](metadata/archives.csv)、[逐次运行清单](metadata/runs.csv) 和 [ZIP 成员指纹](metadata/raw_files.csv) 可从任意文件回到对应实验。零字节日志、只有表头的表和中断前缀均按当时状态保留。

## 模型、代码和署名

Built with Llama. 附录对照使用 Qwen2.5-3B 和 Llama-3.1-8B。两者均从需求文件指定的上游提交直接下载，完整 GGUF 的字节数和 SHA-256 与运行清单匹配。[模型需求文件](model-requirements.json) · [Qwen 研究许可证](models/licenses/Qwen-3B-LICENSE.txt) · [Llama 3.1 许可证](models/licenses/Llama-3.1-LICENSE.txt) · [可接受使用政策](models/licenses/Llama-3.1-ACCEPTABLE-USE.md) · [署名](models/licenses/NOTICE.txt)

主模型是从 Qwen2.5-7B-Instruct 原始权重本地量化的 GGUF，4,683,074,144 字节，SHA-256 为 `290402e907826be8e15ff88eb323bbcc40d77c630c5458b79cbdb69147215338`。读者下载固定提交的四个原始 safetensors 分片及配套元数据，用实验版本的转换器生成 BF16 GGUF，再以八个线程量化。下载的输入、BF16 中间文件和最终 GGUF 都有独立的 SHA-256 校验。两种小型检索模型的 17 个文件随仓库提供。公开模型沿用各自的上游条款。[主模型许可证](models/Qwen2.5-7B-LICENSE.txt) · [原模型发布页](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · [模型清单](metadata/models/)

引用实验时请注明论文题名和作者，引用观测数据时请同时注明对应的数据提供者。主项目原件未附作者自编代码的授权许可证，作者可在公开发布时指定。第三方数据、模型和地图继续适用其原有条款。
