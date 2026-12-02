# Table 7. Behavioral ablation of architectural components

37 节点 SUMO–配电网完整场景。六种配置在种子 42、123、456、789、1024 下各完成 24 小时评价。同一随机种子下各组使用同一批 26 辆策略车、相同出行日程及停运安排。

每格为均值（样本方差）。先分别计算各随机种子的指标，再对五个种子等权汇总。样本方差以 $n-1$ 为分母，单位为对应指标单位的平方。

| Configuration | 计划出发至实到 ↓（min/段） | 平均度电成本 ↓（元/kWh） | 电量折算成本 ↓（元/车） |
| --- | ---: | ---: | ---: |
| Full Model (Ours) | 18.116 (0.0839807) | 1.1328 (0.00296582) | 21.270 (4.59978) |
| No Memory (no retrieval) | **18.089 (0.620027)** | 1.1359 (0.00161115) | 21.127 (2.54831) |
| No Neg.-Utility Bias | 18.384 (0.737945) | 1.1564 (0.00106442) | 21.918 (2.49194) |
| Fixed Personality (no evolution) | 18.359 (0.354558) | 1.1412 (0.00177321) | 21.711 (2.72995) |
| No Reflection (memory w/o distillation) | 18.112 (0.514045) | 1.1426 (0.00106706) | 21.694 (1.76867) |
| System 1 Only (Pure-Rule) | 18.356 (0.163347) | **1.1017 (0.00155198)** | **20.247 (2.87456)** |

出行用时从计划出发计至实际到达，包含出发等待和途中充电，以实际完成的行程取均值。平均度电成本为策略车辆总实付电费除以总实充电量。电量折算成本按 0.6706 元/kWh 计入相对日初的储能缺口或抵扣结余，再按车求均值。

## 逐种子结果

| Seed | Configuration | 计划出发至实到 ↓（min/段） | 平均度电成本 ↓（元/kWh） | 电量折算成本 ↓（元/车） | 完成行程 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Full Model (Ours) | 17.650 | 1.0725 | 18.675 | 84/84 |
| 42 | No Memory (no retrieval) | 17.004 | 1.1155 | 19.402 | 84/84 |
| 42 | No Neg.-Utility Bias | 17.826 | 1.1189 | 19.215 | 84/84 |
| 42 | Fixed Personality (no evolution) | 18.291 | 1.1074 | 19.606 | 84/84 |
| 42 | No Reflection (memory w/o distillation) | 17.438 | 1.1096 | 19.510 | 84/84 |
| 42 | System 1 Only (Pure-Rule) | 18.160 | 1.0550 | 18.333 | 84/84 |
| 123 | Full Model (Ours) | 18.294 | 1.0859 | 19.973 | 84/84 |
| 123 | No Memory (no retrieval) | 18.495 | 1.1107 | 21.409 | 84/84 |
| 123 | No Neg.-Utility Bias | 19.160 | 1.1384 | 23.194 | 84/84 |
| 123 | Fixed Personality (no evolution) | 18.696 | 1.1058 | 22.041 | 84/84 |
| 123 | No Reflection (memory w/o distillation) | 18.699 | 1.1082 | 21.502 | 84/84 |
| 123 | System 1 Only (Pure-Rule) | 18.335 | 1.1029 | 21.439 | 84/84 |
| 456 | Full Model (Ours) | 18.262 | 1.1646 | 23.370 | 84/84 |
| 456 | No Memory (no retrieval) | 19.002 | 1.1964 | 22.986 | 84/84 |
| 456 | No Neg.-Utility Bias | 19.059 | 1.2017 | 22.469 | 84/84 |
| 456 | Fixed Personality (no evolution) | 19.157 | 1.1440 | 21.870 | 84/84 |
| 456 | No Reflection (memory w/o distillation) | 18.918 | 1.1705 | 22.963 | 84/84 |
| 456 | System 1 Only (Pure-Rule) | 18.891 | 1.1103 | 20.864 | 84/84 |
| 789 | Full Model (Ours) | 18.354 | 1.2035 | 23.575 | 84/84 |
| 789 | No Memory (no retrieval) | 18.344 | 1.1570 | 22.260 | 84/84 |
| 789 | No Neg.-Utility Bias | 18.706 | 1.1468 | 22.771 | 84/84 |
| 789 | Fixed Personality (no evolution) | 18.043 | 1.2096 | 24.108 | 84/84 |
| 789 | No Reflection (memory w/o distillation) | 18.169 | 1.1476 | 22.397 | 84/84 |
| 789 | System 1 Only (Pure-Rule) | 18.569 | 1.1606 | 22.035 | 84/84 |
| 1024 | Full Model (Ours) | 18.021 | 1.1376 | 20.758 | 84/84 |
| 1024 | No Memory (no retrieval) | 17.600 | 1.1000 | 19.578 | 84/84 |
| 1024 | No Neg.-Utility Bias | 17.168 | 1.1761 | 21.942 | 84/84 |
| 1024 | Fixed Personality (no evolution) | 17.608 | 1.1390 | 20.931 | 84/84 |
| 1024 | No Reflection (memory w/o distillation) | 17.335 | 1.1771 | 22.099 | 84/84 |
| 1024 | System 1 Only (Pure-Rule) | 17.825 | 1.0798 | 18.563 | 84/84 |
