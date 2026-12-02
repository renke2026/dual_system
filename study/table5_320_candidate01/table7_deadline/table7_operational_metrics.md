# Table 7. Behavioral ablation of architectural components

37 节点 SUMO–配电网完整场景，种子 123，同一批 26 辆策略车。每组评价完整 24 小时。下表为基于同一评价日的描述性对照。各组均完成 84 段原定行程。

| Configuration | 计划出发至实到 ↓（min/段） | 平均度电成本 ↓（元/kWh） | 电量折算成本 ↓（元/车） |
| --- | ---: | ---: | ---: |
| Full Model (Ours) | **18.294** | **1.0859** | **19.973** |
| No Memory (no retrieval) | 18.495 | 1.1107 | 21.409 |
| No Neg.-Utility Bias | 19.160 | 1.1384 | 23.194 |
| Fixed Personality (no evolution) | 18.696 | 1.1058 | 22.041 |
| No Reflection (memory w/o distillation) | 18.699 | 1.1082 | 21.502 |
| System 1 Only (Pure-Rule) | 18.335 | 1.1029 | 21.439 |

计划出发至实到按完成的计划行程取均值，包含出发等待和途中补能。平均度电成本为总实付充电费用除以总实充电量。电量折算成本按 0.6706 元/kWh 计入相对日初的电量缺口或抵扣结余，再按车求均值。

原稿的平均迟到、后悔率和紧急干预率另见 `table7_original_metrics.md`。
