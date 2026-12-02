# Table 7. Behavioral ablation under recurring fast-charger interruptions

37 节点 SUMO–配电网完整联仿真，种子 123。每组的评价覆盖完整 24 小时。全部 26 辆策略车共 84 段计划行程。车辆由名义运行中充电会话与预定停运窗口重叠的条件确定。各组共用初始 SoC、日程、背景出行及停运时段。五个 Qwen 组共享首日经历，按配置分别撤掉一个组件。

| Configuration | 严重迟到或未到达 ↓ | 平均迟延 ↓（min） | 日末电量折算成本 ↓（元/车） |
| --- | ---: | ---: | ---: |
| Full Model (Ours) | **0.00%（0/84）** | 0.003 | **19.973** |
| No Memory (no retrieval) | **0.00%（0/84）** | 0.152 | 21.409 |
| No Neg.-Utility Bias | **0.00%（0/84）** | 0.030 | 23.194 |
| Fixed Personality (no evolution) | **0.00%（0/84）** | **0.000** | 22.041 |
| No Reflection (memory w/o distillation) | **0.00%（0/84）** | **0.000** | 21.502 |
| System 1 Only (Pure-Rule) | **0.00%（0/84）** | 0.053 | 21.439 |

严重迟到指超过原定到达期限 30 分钟。平均迟延对完成行程的正迟延求均值，准时计零。折算成本以实际账单为基础，按 0.6706 元/kWh 对日末电量缺口计费、对结余抵扣，再按车辆求均值。

## 过程核验

| Configuration | 未到达数 | 迟到数（含未到达） | 实付电费（元） | 日末减日初电量（kWh） | 策略车接枪停运时间（车·min） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Model (Ours) | 0 | 1 | 766.79 | 369.07 | 62.0 |
| No Memory (no retrieval) | 0 | 1 | 809.77 | 377.48 | 63.0 |
| No Neg.-Utility Bias | 0 | 2 | 881.02 | 414.51 | 61.0 |
| Fixed Personality (no evolution) | 0 | 0 | 847.77 | 409.62 | 3.0 |
| No Reflection (memory w/o distillation) | 0 | 0 | 824.45 | 395.76 | 61.0 |
| System 1 Only (Pure-Rule) | 0 | 2 | 829.91 | 406.34 | 241.0 |

## 选站动作检查

沿用已完成的共同历史日。进入评价日后，System 2 在停车选站时使用当前道路时间、排队、可用功率和原定到达期限核算各站方案。当直达电量充足时，仅提供可在期限内完成目标补能的选项。需要补能才能安全完成行程时，保留能在期限内补足的方案和必要的救援选择。

## 与前次实验的对照

充电价格反思采用实际计量电费及同时段同类报价。出行时间预估使用相同执行路线的实时道路状态。夜间规则须引用该车的具体负面经历，并交由次日决策结合当时条件判断。车队、停运计划、评价窗口、指标及其分母沿用前次协议。

| Configuration | 首夜人格更新（辆） | 首夜保留的蒸馏规则（条） |
| --- | ---: | ---: |
| Full Model (Ours) | 12 | 4 |
| No Memory (no retrieval) | 12 | 4 |
| No Neg.-Utility Bias | 12 | 4 |
| Fixed Personality (no evolution) | 0 | 4 |
| No Reflection (memory w/o distillation) | 12 | 0 |
| System 1 Only (Pure-Rule) | 0 | 0 |

完整模型在 2/3 项指标取得最优或并列最优，有 5/5 组对照至少一项指标的表现逊于完整模型。
