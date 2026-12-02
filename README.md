# 南京交通网与配电网双系统智能体实验

**A Heuristic-Reasoning Dual-System LLM Agent Architecture for Microscopic Simulation of Coupled Transportation and Power Distribution Networks**  
Xiangyu He, Ziyuan Gu, Yi Zhao, Zhiyuan Liu, Pan Liu

仿真场景有 37 个主要路口、33 个配电母线和 9,764 辆车。主实验的 1,111 辆纯电动车中，320 辆按角色、价格敏感度和续航焦虑分层抽取，交给受测策略控制。原始记录、当时的代码和重新计算结果的脚本均可单独查阅。[English reproduction guide](REPRODUCTION.md)

## 从这里找原始文件

| 位置 | 内容 |
| --- | --- |
| [raw](raw/) | 60 个无损 ZIP，包括完成、失败、中断和续跑记录，合计 3,366 个原始文件 |
| [study/table5_320_candidate01](study/table5_320_candidate01/) | 主实验冻结源码、七项实际输入、专用协议、评分和绘图脚本、归档汇总 |
| [study/dualfuxian/dualsystem-实验](study/dualfuxian/dualsystem-实验/) | 车队生成、路网和电网、公开资料提取、校准候选与环境锁文件 |
| [模型需求文件](model-requirements.json) | 三个推理模型的固定上游版本、获取方法、精确文件大小与 SHA-256 |
| [models](models/) | 离线回放所用的两个小型检索模型、许可证和署名（Built with Llama） |
| [environment](environment/) | Windows x64 / CPython 3.11 的 144 个离线安装包，以及原版 llama.cpp 和 CUDA 运行库 |
| [data](data/) | 南京出租车 2019-10-17 和 2019-10-18 两天的公开脱敏原始数据 |
| [metadata](metadata/) | 压缩包索引、运行清单、输入路径与 SHA-256 对照、逐文件校验清单、复核输出 |
| [tools](tools/) | 移植后的核查和重跑入口。原实验脚本位于 `study/` |

从一个论文数字追到原始记录，可以先在复核输出里找到对应图表，再用运行清单定位 ZIP 内的 `run_manifest.json`，按照其中的种子、源码指纹和输入指纹，核对接受的回复、重试计数、逐车日志及汇总。原工作区的图表编号在改稿时发生过移动，英文指南提供按最终论文编号整理的对照。[图表索引](REPRODUCTION.md#paper-to-evidence-map) · [压缩包索引](metadata/archives.csv) · [运行清单](metadata/runs.csv) · [原始文件 SHA-256](metadata/raw_files.csv)

**常用原件**　[双系统种子 42 完整运行](raw/main-seed42.zip) · [表 7 全部原始回复](raw/table07-replies.zip) · [表 8 种子 123 六组消融](raw/table08-seed123.zip) · [图 4 四策略归档汇总](study/table5_320_candidate01/figure5/comparison.json) · [外部数据来源](DATA_SOURCES.md)

## 可选复现步骤

首先用 Git LFS 取得完整仓库。随后在 Windows x64 和 CPython 3.11.2 上可离线安装依赖、复算图表、回放仿真。表格与图形复核使用 CPU，新生成模型回复使用兼容的 NVIDIA GPU 和驱动。60 个原始日志包合计 5.76 GB，完全展开另需 47.44 GB。脚本会按需解压。[独立复现报告](VERIFICATION.md) · [Git LFS 说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage)

下面是经验证的 Windows 环境用法。原实验使用 Python 3.11.2 x64。完整性检查只依赖 Python 标准库。输出默认写入本地 `work/`，也可用 `--work` 指定数据盘。

```powershell
git lfs install
git lfs pull
py -3.11 reproduce.py check --deep

py -3.11 tools/install_offline.py
$py = ".\.venv\Scripts\python.exe"
& $py reproduce.py all
```

`all` 会复核表 3a、3b 的场景参数和车队构成，复算表 6、7、8、C.1、C.2、D.3，绘制图 4–9，并对附录 C 的五条基准负荷轨迹重新施加电压扰动。输出包括可逐格对照的 JSON、作图用的 CSV 和 PNG。分项命令如下。

| 想复核的内容 | 在仓库根目录执行 |
| --- | --- |
| 逐次回复、token、输入指纹和续跑关系 | `python reproduce.py records` |
| 场景参数与车辆数量 | `python reproduce.py scenario` |
| 六张结果表的 104 个单元格及各随机种子的数值 | `python reproduce.py tables` |
| 单张实验图，例如图 5 | `python reproduce.py figures --figure 5` |
| 五个种子的馈线电压扰动与限流 | `python reproduce.py pressure` |
| 展开种子 42 的全部原始输出 | `python reproduce.py extract --archive main-seed42.zip` |

表格中的 `python` 指已安装依赖的解释器。若要复验在独立目录读取原件、阻止外网访问的过程，使用 `python tools/isolated.py all`、`python tools/isolated.py replay`、`python tools/isolated.py traffic`。各次验证范围和逐项结果见报告。[独立验证报告](VERIFICATION.md) · [数值输出](metadata/verification/)

## 可选仿真回放与新运行

物理回放会重新运行 SUMO 和配电网，按原次序送入当时记录的模型回复，随后逐字节比较四份日志。所用检索模型包含在仓库中。

```powershell
& $py tools/simulate.py replay --seed 42
```

种子 42 的实测回放走完 1,440 个一分钟步长，使用了全部 661 条原始回复，新增本地和远程推理均为 0。逐车分钟负荷、充电事件、活动结果和电网区间日志与归档逐字节相同。[回放结果和文件指纹](metadata/verification/seed42_replay.json)

复算论文图表和回放原回复都可以离线完成。只有重新生成模型回复时才需要取得相应权重。安装上面的 Python 环境后，在仓库根目录运行 `& $py tools/simulate.py models --all-models` 即可准备三个模型。默认工作目录是仓库旁边的 `dual_github-runtime/`（以仓库目录名为准），下载和重建的权重都保存在该目录。[模型需求文件](model-requirements.json)

| 实验模型 | 首次准备方式 | 最终文件大小 |
| --- | --- | ---: |
| Qwen2.5-7B-Instruct（主模型） | 从固定版本的官方仓库下载 BF16 权重和分词器，按原实验的 llama.cpp b12556 流程量化为 Q4_K_M，并核验最终文件 | 4,683,074,144 字节 |
| Qwen2.5-3B-Instruct | 直接下载 Qwen 官方的固定版本 Q4_K_M GGUF 并核验 | 2,104,932,768 字节 |
| Llama-3.1-8B-Instruct | 直接下载实验使用的 bartowski 固定版本 Q4_K_M GGUF 并核验 | 4,920,739,232 字节 |

主模型首次重建时，工作盘会同时存放约 15.24 GB 的公开输入、15.24 GB 的 BF16 中间文件和 4.68 GB 的量化输出，另需运行库空间。中间文件在重建后自动清理。量化在 CPU 上完成。三个最终文件必须逐一通过原实验的 SHA-256 校验，后续可直接复用。[下载与重建的实测指纹](metadata/verification/model-acquisition.json) · [完整重跑说明](REPRODUCTION.md#running-the-original-experiments)

```powershell
& $py tools/simulate.py setup --all-models
& $py tools/simulate.py live --seed 42
```

## GitHub 发布

从本目录作为仓库根目录提交，保留隐藏文件 `.gitattributes`。65 个 Git LFS 文件包含实验原始记录、公开数据、两个检索模型的压缩包和运行环境。三个推理模型由读者按需求文件获取。首次提交前运行 `git lfs install`，提交后可用 `git lfs ls-files` 查看大文件列表。
