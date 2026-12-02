# 加速版与本地 Qwen

项目位置：`D:\dual-system1120\dualfuxian\dualsystem-实验`。

现在所有实验大模型推理均使用本机 **Qwen2.5-7B-Instruct**。覆盖智能体决策、每日人格演化、日程优化、记忆总结、原型生成和规模压测。客户端只接受回环地址；云端账户凭据不参与运行。

## 直接启动

在项目目录运行：

```powershell
.\.venv\Scripts\python.exe scripts\main.py
```

IDE 运行根目录 `main.py` 或 `scripts/main.py` 也会自动进入本项目的独立环境。

恢复版配置默认关闭记忆，这个选择已保留。启用完整记忆系统：

```powershell
.\.venv\Scripts\python.exe scripts\main.py --memory
# 或
.\run_fast.ps1 -Memory
```

默认窗口为 00:00–24:00，道路每秒推进、智能体每分钟更新。每日重置模式将车辆位置、初始 SoC、道路、充电站和配网控制恢复到日初，同时延续记忆、画像演化与计划调整。加上 `--day-boundary continuous` 可运行连续物理时间。运行清单的 `battery_reset_kwh_at_start` 单列初始化电量差，充电和电量闭合按各日实际计量。

默认需求在同一批规划车辆中划分控制组和背景组。12nodes 为 16 辆受控 EV 加 234 辆背景车，37 节点为 320 辆受控 EV 加 9,680 辆背景车。12nodes 慢充每槽为 7 kW，可用 `--scs-power-kw 10` 运行历史功率设置。运行设置、输入指纹与速率写入采集清单，历史回放加载捕获时记录的功率。

## 选择道路引擎

```powershell
.\.venv\Scripts\python.exe scripts\main.py --case nanjing --traffic-engine uxsim --baseline-mode pure_rule
.\.venv\Scripts\python.exe scripts\main.py --case nanjing --traffic-engine sumo --baseline-mode pure_rule
.\run_fast.ps1 -TrafficEngine uxsim -Memory
```

`--case nanjing` 默认读取 37 节点场景。完整南京沿用原来的 `--net-file`、`--taz-file`、`--type-file`、`--grid-file`、`--station-file`、`--agents-file` 和 `--npcs-file`，再用 `--traffic-engine` 选择引擎。批量实验可在作业 JSON 中写入 `"traffic_engine": "uxsim"`。也可设置环境变量 `DUALSYS_TRAFFIC_ENGINE`。默认引擎为 SUMO，`--backend libsumo` 和 `--backend traci` 用于选择 SUMO 的接入方式。

UXsim 读取同一份有向路网及车辆通行限制，按自由流时间分配初始路线，按输入信号周期和路段容量推进交通。每辆受控车以独立实体运行，在路段接入点更新到达事件，并在控制步结算实际里程和 SoC。换站、站内排队、充电计量、限充和反思由项目控制器处理。运行清单记录引擎及道路步长，用于区分结果和复现回放。同一组策略对照应使用同一个道路引擎。

## 本地模型

| 设置 | 当前值 |
|---|---|
| 原始模型 | `D:\llm_model_qwen2.5`，Qwen2.5-7B-Instruct |
| 推理文件 | `.cache/local_models/Qwen2.5-7B-Instruct.Q4_K_M.gguf`（12nodes 快速配置） |
| 精度 | 12nodes 快速配置使用 Q4_K_M，南京场景默认使用 Q8_0，两份权重均由原 BF16 权重生成 |
| 后端 | 固定版本 llama.cpp b12556 / CUDA |
| 显卡 | RTX 5060 Ti 16 GB |
| 接口 | `http://127.0.0.1:18080/v1` |
| 并行槽位 | 4，每槽 8192 token 上下文 |
| 采样 | temperature=0.7、top_p=0.8、top_k=20、repeat_penalty=1.05 |
| 输出上限 | 每次最多 4096 新 token；截断的回复会中止运行 |

模型在后台启动一次并驻留，多个智能体和独立实验共用这份 GPU 权重。启用连续批处理、Flash Attention、前缀 KV 缓存；不缓存或复用新的随机采样结果。该本地模型和量化精度是明确的模型替换，论文的前沿模型结果需要重新测量。

每日反思和日程优化使用现有 Pydantic 类型对应的 JSON schema 约束生成。移除了容易被小模型照抄的输出示例；演化幅度按原说明限制在 ±0.1，日程调整继续使用原有 5 分钟单位。

服务管理：

```powershell
.\.venv\Scripts\python.exe scripts\local_model.py --start
.\.venv\Scripts\python.exe scripts\local_model.py          # 状态
.\.venv\Scripts\python.exe scripts\local_model.py --stop  # 释放显存
```

启动和认证由项目自动处理。服务进程、日志及本机认证文件在 `.cache/local_server/`；停止命令会核验进程归属。

开始实测时会核验服务上实际加载的模型文件、量化精度、后端版本、槽数、每槽上下文及推测解码模式。实际配置写入 `run_manifest.json` 的 `effective_local_server`。修改服务配置后，需要等待当前实验完成，再重启服务。

12nodes 默认使用 Q4_K_M、4 并发和常规提示。用 `scripts/local_model.py` 查看实际槽数。单日内每个仿真分钟等待当前决策结束，多槽主要适合让多个独立实验同时提交请求。混合路网批次默认共享 Q8_0，也可用 `--precision` 显式指定。

在新环境先运行 `setup.ps1` 安装实验依赖，再运行 `setup_local_qwen.ps1`。后者使用单独的 `.convert-venv` 生成默认量化副本。安装需要下载推理程序和依赖，Qwen 权重使用本机已有文件。模型目录中的量化清单记录文件的 SHA-256、源模型元数据和转换方法。

## 已应用的加速

- 默认使用 libsumo，避免 TraCI 的逐条套接字开销；打开 GUI 时自动选择 TraCI。
- 同一物理帧复用车辆查询；每秒推进、车辆增删、改道、速度更改和重载均使缓存失效。TraCI 路径启用到达事件订阅。
- 缓存静态路网距离和车辆 ID 查找；动态寻路、价格和记忆检索继续按实际状态计算。
- 共享本地 Embedding/TinyBERT 实例；完整输入批次一致时复用 Embedding，LRU 上限 2048。
- CSV 和控制台缓冲写入，每个仿真分钟刷新；异步记忆写入在物理、认知和反思边界完成后再推进。
- 所有智能体与每日反思共享并发上限。默认 4 并发、额外请求等待为 0；CPU 推理每进程 4 线程。
- 日末没有行程记录时，日程优化直接返回空调整列表，仍执行策略与人格反思。跳过次数记在 `empty_schedules_skipped`。
- 单次推理有明确超时；关闭 SDK 隐式重试，保留有界、按错误类型执行的重试。服务错误会保存未完成状态。
- 每次运行录制回复、记忆标识、输入哈希和公开配置，支持开发回放与同一样本中断续跑。
- 独立实验可用多个进程运行，隔离 SUMO、结果、记忆库和日志，同时共用本地模型服务。

记忆写入使用仿真时间，午夜反思按实验日读取负面经历。用量表保留未通过动作格式校验的回复，非法标记和 Token 数进入原有列，失败分类汇总在 `decision_validation_errors`。窗口步数、每控制步的 SUMO 次数和结果清单按同一时间配置计算。

按时复查的等待动作会进入 LIGHT_SLEEP。启用认知状态机时，继续充电也进入 LIGHT_SLEEP 并按模型给出的时间复查，省略或未给有效时间时使用动作格式的 15 分钟默认值。紧急告警、生存风险和已就绪的计划发车按现有优先级处理。SUMO 在途距离用于计算到当前路线上目标的生存电量。结束充电会话时清除本次充电的电量目标和复查闹钟。启用认知状态机时，离桩后实际驶向目的地的车辆进入 COMMITTED，行驶途中仍会响应生存风险和紧急告警。电量在控制步结算时耗尽的车辆移出路网，并记录一次 FAILURE 和 STRANDED 状态，供该日复盘。目的地充电别名在执行前转回真实站点 ID。执行统计写在 `execution_stats`，采集清单记录所用的执行规则，旧回复回放自动使用采集时的版本。

## 可选推理对照

```powershell
.\.venv\Scripts\python.exe main.py --memory --compact-replies
```

`--compact-replies` 缩短动作 JSON 中的两段解释，保留现有动作字段与校验。采样可能产生不同动作，按独立配置统计仿真结果。默认关闭，运行记录会保存该选项。

```powershell
.\.venv\Scripts\python.exe scripts\local_model.py --stop
.\.venv\Scripts\python.exe main.py --memory --speculative ngram-simple
```

`ngram-simple` 用已有文本预测后续 token，由同一个 Qwen 验证。默认关闭。服务和实验必须使用一致的 `--speculative`、`--server-slots` 和 `--context-per-slot`。恢复默认时停止服务后再次运行普通启动命令即可。

Q4_K_M 和 Q8_0 各自有模型文件、校验值和运行记录。以下命令用 Q8_0 进行量化对照。

```powershell
.\.venv\Scripts\python.exe scripts\prepare_local_qwen.py --convert-only --precision Q8_0
.\.venv\Scripts\python.exe scripts\local_model.py --stop
.\.venv\Scripts\python.exe main.py --memory --precision Q8_0
```

## 开发回放与续跑

完成一次正常实验后：

```powershell
.\run_replay.ps1
# 指定记录
.\.venv\Scripts\python.exe scripts\replay_local.py --trace-directory 'results\某次运行目录'
```

回放重新执行物理仿真，遇到模型请求时返回当时保存的回复。请求内容、回复顺序和记忆标识均会核对；回放模式阻止新的推理请求。它适用于调试和性能比较，不能作为新的独立实验样本。修改提示、物理模型或输入文件后，旧记录可能不再匹配。

中断后续跑：

```powershell
.\.venv\Scripts\python.exe scripts\run_local.py --resume-from 'results\被中断的运行目录' --output 'diagnostics\continued_run'
```

会恢复该运行的窗口、种子和消融选择，先复用已保存前缀，再继续本地推理；要求输入及实验代码匹配。续跑属于原样本，不应重复计入独立重复次数。

## 独立实验并行

先查看计划，添加 `--run` 才执行：

```powershell
.\.venv\Scripts\python.exe scripts\run_batch.py --jobs batch_example.json --output diagnostics\batch
.\.venv\Scripts\python.exe scripts\run_batch.py --jobs batch_example.json --output diagnostics\batch --run
```

默认 2 个工作进程，共享 4 个推理名额，空闲名额由有请求的进程使用。`--api-budget` 设置批次总预算，上限为配置的服务槽数。`batch_example.json` 是两个开启记忆的独立种子。重复执行同一批次会跳过已完成项。中断项在源码和配额允许时续跑，其他情况从新目录重新运行。

在服务空闲时切换为 8 个槽，再启动新的批次。

```powershell
.\.venv\Scripts\python.exe scripts\local_model.py --stop
.\.venv\Scripts\python.exe scripts\local_model.py --start --server-slots 8
.\.venv\Scripts\python.exe scripts\run_batch.py --jobs batch_example.json --output diagnostics\batch8 --workers 2 --api-budget 8 --server-slots 8 --run
```

## 验证记录

本机实测，全部原始结果保存在 `diagnostics/`：

| 验证 | 结果 |
|---|---|
| 默认整日窗口的本地 MNL 对照 | 控制器 44.26 s → 16.34 s，约 2.71 倍；12 份 CSV 一致 |
| 本地短提示并发测试 | 1/2/4 并发，各 8 次请求，24 次全部成功；4 并发吞吐最高 |
| 开启记忆的真实 Qwen 调试窗口 | 16 Agent，60 个仿真分钟；30 次决策、16 次人格反思、7 次日程优化，反思解析错误为 0 |
| 中断续跑 | 复用 5 条已保存回复，新增 48 次本地推理后完整结束；云端调用为 0 |
| 同轨迹回放 | 53 条回复全部复用，新增推理为 0；控制器 2.24 s；12 份输出一致，LLM 日志比较时排除耗时列 |
| 原型生成与记忆总结 | 成功生成 8 个不同的角色/价格/焦虑组合，并生成实际本地模型洞察 |
| 独立进程隔离 | 两个 MNL 种子并行完成，各有独立结果目录 |

本轮复验数据保存在 `diagnostics/optimization_20261120_124627`。开启记忆的 06:00–07:00 切片完成 60 步、55 次本地推理，跳过 7 次空日程推理。两个 05:00–06:00 切片共享 3 个名额，服务端观测峰值为 3。新旧回复记录都通过了零推理回放，各有 12 份 CSV 一致，用量表比较时排除耗时列。

解码对照使用两条真实决策提示、每条四个固定采样种子，4 并发。常规模式耗时 12.18 秒。短回复耗时 6.09 秒，生成 token 从 1,519 降到 633，八次决策类别均与常规模式不同。`ngram-simple` 耗时 12.96 秒。本地服务恢复为常规模式。

执行规则修正后的单日复测为 18 分 14 秒、284 条本地回复、104 趟完成行程。对照使用同一输入和 Q8_0、4 并发配置，前一轮为 21 分 33 秒、333 条回复。独立的固定提示压测中，Q8_0 从 4 槽到 8 槽，16 条提示由 24.88 秒缩至 18.87 秒。相同 8 条串行提示用 Q4_K_M 由 33.53 秒缩至 22.84 秒，动作会随推理配置变化。原始对照记录位于 `diagnostics/guarded_qwen_20261120_133815`。

60 分钟窗口用于接口联调；默认实验窗口仍为 1080 分钟。MNL 的 2.71 倍是本地仿真开销对照；短提示吞吐和回放耗时都不能代替完整 Qwen 实验的实测总耗时。

详细文件：`diagnostics/mnl_equivalence.json`、`diagnostics/local_qwen_concurrency.json`、`diagnostics/local_qwen_replay_equivalence.json`、`diagnostics/local_component_checks/summary.json`。早期两次本地联调日志保留在各自目录中，用于定位格式适配问题。

重新检查：

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.\.venv\Scripts\python.exe -m pytest tests -q --assert=plain
.\.venv\Scripts\python.exe scripts\run_local.py --plan
.\.venv\Scripts\python.exe scripts\profile_runtime.py --check
```

需要进一步定位耗时，可给正常启动命令添加 `--measure`，记录各阶段耗时；`scripts/tune_concurrency.py --calls 8 --run` 用于重测本地服务并发。

实现参考：[Qwen 官方模型说明](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)、[llama.cpp 服务文档](https://github.com/ggml-org/llama.cpp/blob/b12556/tools/server/README.md)、[SUMO libsumo 文档](https://sumo.dlr.de/docs/Libsumo.html)。
