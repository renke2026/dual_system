# Table 7. Behavioral ablation of architectural components

37 节点 SUMO–配电网完整场景，同一批 26 辆策略车，六组各评估完整 24 小时。各组均完成 84 段原定行程。

| Configuration | Avg. Delay ↓ (min) | Avg. Cost ↓ (CNY/kWh) | Regret Rate ↓ (%) | Emergency Interven. ↓ (%) |
| --- | ---: | ---: | ---: | ---: |
| Full Model (Ours) | 0.0034 | **1.086** | 6.90 (2/29) | **0.00 (0/31)** |
| No Memory (no retrieval) | 0.1524 | 1.111 | 20.51 (8/39) | **0.00 (0/46)** |
| No Neg.-Utility Bias | 0.0304 | 1.138 | **3.57 (1/28)** | **0.00 (0/32)** |
| Fixed Personality (no evolution) | **0.0000** | 1.106 | 14.81 (4/27) | **0.00 (0/30)** |
| No Reflection (memory w/o distillation) | **0.0000** | 1.108 | 10.71 (3/28) | **0.00 (0/32)** |
| System 1 Only (Pure-Rule) | 0.0530 | 1.103 | — | — |

平均迟到按原定到达期限逐秒计算，准时和提前到达均计零。度电成本为实付费用除以实充电量。后悔率以 `FAILURE` 或 `REGRET` 标记的经历数除以已评价经历数。紧急干预率以因电量不足而被 System 1 拦下的 System 2 出发或离桩动作数除以当日 System 2 决策数。纯规则组的两项分母均为零，以 — 标示。括号报告计数及其分母。
