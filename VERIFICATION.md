# 论文复现核查记录

2026 年 12 月 2 日，在原实验主机的独立目录复制完整仓库，另建 Windows x64、CPython 3.11.2 环境，用仓库自带的依赖和数据完成下列核查。公开版从原始记录计算结果，并与保留原显示精度的数值逐项对照。原核查记录保留了来源版本的 SHA-256。[用于比对的数值](metadata/reported-values.json) · [机器可读核查结果](metadata/verification/independent-audit.json)

## 从原始记录能复算什么

| 项目 | 底层材料与复核结果 |
| --- | --- |
| 表 3a、3b | 从路网、车队和冻结配置提取 15 项场景参数和 12 个车队单元格，均与论文一致。[逐项数据](metadata/verification/scenario.json) |
| 表 6、7、8、C.1、C.2、D.3 | 从运行日志、原始回复、充电计量和车辆活动记录等重建指标。6 张表的 104 个单元格在论文显示精度下全部匹配。表 7 原有 2,160 条配对回复，按正式样本规则选出 1,920 条参与评分。[原始回复](raw/table07-replies.zip) · [逐格对照](metadata/verification/tables.json) |
| 图 4–9 | 重新生成六幅数值图，核对绘图来源序列。共 20 份图表、场景和出租车数值输出文件与已归档的分析输出逐字节一致。[图表与日志对应关系](REPRODUCTION.md#paper-to-evidence-map) · [数值文件与指纹](metadata/verification/independent-audit.json) |
| 附录 C 馈线扰动 | 对五个种子的实测仿真负荷轨迹重新运行控制器和交流潮流，比较 4,095 条区间记录、45 条场景记录和 20 条近阈值检查。绝对与相对容差均为 `1e-7`。[复核代码](tools/pressure.py) |
| 外部观测数据 | 从 Zenodo 发布者处重新下载 9 份公开表，SHA-256 全部与仓库副本一致。另从仓库内两天的南京出租车原始 CSV 离线重建 48 个小时分箱和筛选统计，两天分别识别到 6,930 和 6,883 辆在途车。Mendeley 的分段下载请求本次未返回可用区间，因此两份 GPS 原件的核查范围是仓库内的字节指纹与统计结果。[Zenodo 原记录](https://zenodo.org/records/13852045) · [发布者与归档的双份指纹](metadata/verification/publisher_comparison.json) · [GPS 来源](DATA_SOURCES.md) |

## 从零运行、原回复回放与新推理

| 实际执行 | 结果 |
| --- | --- |
| 图 4 纯规则组从零运行 | 从冻结输入启动 SUMO 和配电网，不使用历史模型回复。完整运行 1,980 个一分钟步长，即一个工作日及次日 9 小时的充电随访。逐车分钟负荷、充电事件、活动结果、电网区间这四份新日志均与原件逐字节一致。 |
| 主实验种子 42 物理回放 | 重新运行 1,440 个一分钟步长，按原顺序消费 661 条历史回复，新增模型调用为 0。四份物理日志逐字节一致。这项检查同时检验回复与仿真状态的对应次序。 |
| 表 7 固定情境重新推理 | 按原选择函数事先固定四个状态各一个情境，种子 42，每个情境使用原始和掩码两种提示。使用归档协议、Qwen2.5-7B Q4_K_M、原版 llama.cpp、温度 0.7 和四个 8,192-token 推理槽重新生成 8 条回复，生成结束后才打开历史答案。最终动作名称匹配 **8/8**，原始错误类别匹配 **7/8**，完整回复文本匹配 **1/8**。八条新回复全部保留。此抽查没有覆盖全部 GPU 试验，也不能用来估计总体一致率。 |

两次物理测试分别记录了归档原件与新日志的 SHA-256。新推理的“最终动作”只比较 `decision` 字段，其他字段和自然语言可以不同。[物理日志逐文件指纹](metadata/verification/independent-audit.json) · [抽查的推理参数](metadata/verification/table7-probe/spec.json) · [八条新回复](metadata/verification/table7-probe/replies.jsonl) · [逐条对照](metadata/verification/table7-probe/comparison.json)

## 原始记录如何互相印证

- 60 个无损 ZIP 共保存 3,366 个原始文件。108 份仿真运行清单中，101 次标为完成，5 次失败或中断，2 次在归档时仍标为运行中。额外的提示词探测等小实验另有各自的协议和回复文件。[归档索引](metadata/archives.csv) · [逐次运行清单](metadata/runs.csv)
- 在全部 101 个已完成运行中，将 97,887 条回复记录逐车与用量日志配对，核对输入与输出 token 数，以及用量日志留存的最多 500 个字符的回复内容。并发造成的写入顺序差异按相同记录的出现次数处理。运行清单记载其中 93,984 条为新增本地调用，3,903 条为沿用回复。对 30 个续跑或回放关系，逐条按顺序核对了父运行的完整回复、提示摘要、车辆及 token 数。[每次运行的状态、计数及父记录](metadata/verification/records.json) · [核对代码](tools/records.py)
- 原始运行清单内的输入指纹均可在仓库内定位。7 份消融协议引用的 109 个文件指纹逐项匹配。图 4 的早期停车策略辅助实验有 5 个源文件缺少当时的精确版本；该实验提供的两个角色权重仍可从原始电表记录重算。主实验及图 4 的最终对照运行保存了与运行清单匹配的源码。[输入来源](metadata/input_origins.csv) · [早期源码缺口及预期指纹](metadata/historical_source.csv)
- 表 8 所印六组对应种子 123 的同一配对样本，含 26 辆车、84 段行程。五个种子均有原始结果，跨种子排名与单个种子的排名有差异。表 6 的 Pure-LLM 全日值按 192 次真实短测请求外推，图 7 也含外推点。可按标注分别审查实测值、配对样本和外推量。[表 8 协议](study/table5_320_candidate01/table7_deadline/protocol.json) · [各种子的重算值](metadata/verification/tables.json) · [图 7 数据](metadata/verification/figure7_scaling.csv)

图 4 的部分外部充电参照来自已出版图表。仓库提供实验实际使用的数字化曲线、分箱和提取记录；重新对照原报告或书中的图形时，需要访问相应出版物。[外部数据和提取口径](DATA_SOURCES.md)

这些证据支持对论文计算、输入来源和日志一致性的独立核查。文件指纹可以检出相对当前归档的字节变动。历史仿真运行缺少运行当时由第三方保管的签名或时间戳，所以仅凭作者发布的仓库无法证明历史上绝无造假。

## 外部推理模型的获取核查

从固定版本的公开地址完整下载 Qwen 3B 和 Llama 8B，两个 GGUF 均与实验原件逐字节等同。主模型 Qwen 7B 使用四个与发布者 Git LFS 指纹匹配的 BF16 分片；每个公开分片另比对了开头、中间和末尾的字节。用仓库锁定的 Python 环境、原版 b12556 转换器和通用 x64 CPU 后端重建，最终文件为 4,683,074,144 字节，SHA-256 与原件一致。取得三份权重后，独立工作目录中的离线安装也通过了三个文件的完整校验。[逐模型验证记录](metadata/verification/model-acquisition.json) · [精确下载需求](model-requirements.json)

## 在另一台机器重复核查

当前发布包有 65 个 Git LFS 对象。最初独立核查记录中的 81 个对象包括当时的 16 个推理权重分卷。现行获取方式、固定版本和最终指纹见仓库根目录的模型需求文件。[模型需求](model-requirements.json)

主机需具备 Windows x64 和 CPython 3.11，原测试使用 3.11.2。数值复算、规则组和原回复回放可使用 CPU。只有重新生成模型回复需要兼容的 NVIDIA 显卡及驱动。[离线环境](environment/README.md)

```powershell
git lfs pull
py -3.11 tools/install_offline.py
$py = (Resolve-Path ".venv/Scripts/python.exe").Path

& $py tools/isolated.py check   --work work/check
& $py tools/isolated.py all     --work work/analysis
& $py tools/isolated.py traffic --work work/traffic
& $py tools/isolated.py rule    --work work/rule
& $py tools/isolated.py replay  --seed 42 --work work/replay

# 新推理前先联网取得模型，默认保存在仓库旁边的运行目录
& $py tools/simulate.py models --all-models
& $py tools/isolated.py setup
& $py tools/isolated.py probe
```

`check` 流式校验发布清单及每个原始 ZIP 成员。`all` 和 `traffic` 的数值输出写入相应工作目录的 `results/`。物理回放与规则组的逐字节比较写入 `runs/`，GPU 抽查写入 `probes/`。每次成功执行的目录访问记录写入 `isolation/`。测试为 Python 子进程指定独立的配置、缓存和临时目录，在 Python 层限制本地文件和网络访问。数值绘图时，四次仓库外字体探测被拒绝。新推理仅放行专用本机端口。该记录的覆盖范围是 CPython 审计事件，原生 DLL 的内部文件操作超出该范围。[核查入口](tools/isolated.py) · [从头运行各实验的命令](REPRODUCTION.md)
