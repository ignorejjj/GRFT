<p align="center"><img src="assets/readme/cover.gif" alt="G-RFT：面向长程搜索智能体的图引导轨迹演化" width="100%"></p>

<h1 align="center">G-RFT：面向长程搜索智能体的轨迹演化</h1>
<p align="center"><i>保留探索进展，尝试新的决策。</i></p>
<p align="center">对齐不同轨迹中的证据，保留完整父前缀，生成新后缀，构建智能体训练数据。</p>
<p align="center">
  <a href="docs/assets/paper.pdf"><img src="https://img.shields.io/badge/论文-PDF-B31B1B?style=for-the-badge" alt="论文 PDF"></a>
  <a href="docs/index.md"><img src="https://img.shields.io/badge/文档-使用指南-3776AB?style=for-the-badge" alt="文档"></a>
  <a href="examples/offline_demo.py"><img src="https://img.shields.io/badge/示例-无需_API_密钥-16866D?style=for-the-badge" alt="离线示例"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge" alt="MIT 许可证"></a>
</p>
<p align="center"><a href="README.md">English</a> · <b>简体中文</b></p>
<p align="center"><a href="#快速开始">快速开始</a> &nbsp;/&nbsp; <a href="#实验结果">实验结果</a> &nbsp;/&nbsp; <a href="#方法概览">方法概览</a> &nbsp;/&nbsp; <a href="#使用自己的任务">使用自己的任务</a> &nbsp;/&nbsp; <a href="#文档与开发">文档与开发</a></p>

## 为什么使用 G-RFT？

独立采样往往会反复搜集相同信息。G-RFT 利用跨轨迹经验，决定**在哪里续接、保留哪个前缀，以及如何分配下一次探索**。

- **保留完整历史**：保留父轨迹的消息和工具观察，以固定生成模型采样新后缀。
- **选择有价值的分叉**：结合共享事实、行动差异和观测回报，确定续接位置。
- **利用未成功的探索**：最终答案错误的轨迹，仍可能贡献有用事实和后续选择依据。
- **全过程可检查**：保存轨迹、信息图、续接来源、准入审查、用量与 SFT 导出。

本仓库实现**轨迹合成与筛选**。下游微调与评测需接入相应训练框架；复现范围见[研究说明](docs/research.md#reproduction-scope)。

## 快速开始

要求 **Python 3.10+**。先运行完整离线示例，运行时无需 API 密钥、模型下载或网络访问：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/offline_demo.py --output outputs/demo
```

Windows 使用 `.venv\Scripts\activate` 激活环境。每次运行使用新的输出目录。

离线示例采用虚构档案和脚本化模型，演示建图、两次续接、准入与筛选，最终得到 **4 条候选、2 条新续接、1 条 SFT 示范**。该示例用于理解实现，不代表真实模型效果。

## 实验结果

<p align="center"><img src="assets/readme/results.png" alt="五项搜索基准结果：相比 RFT，G-RFT 将 Qwen3-8B 平均分从 25.38 提升到 27.42，将 Qwen3-14B 从 36.06 提升到 38.65。" width="100%"></p>

下表为论文报告的三次运行均值，分数单位为百分数；完整标准差见[研究说明](docs/research.md)。BC、BC-ZH、HLE 使用准确率，DeepSearchQA、WideSearch 使用条目级 F1；Avg. 为五项均值的平均。

| 模型 | 方法 | BC | BC-ZH | DeepSearchQA | WideSearch | HLE | Avg. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | RFT | 20.17 | 19.17 | 46.18 | 24.90 | 16.50 | 25.38 |
| | RFT+ | 19.67 | 17.33 | 41.82 | **27.98** | 14.00 | 24.16 |
| | **G-RFT** | **21.17** | **21.00** | **47.78** | 26.49 | **20.67** | **27.42** |
| Qwen3-14B | RFT | 29.83 | 29.33 | 57.84 | 37.11 | **26.17** | 36.06 |
| | RFT+ | 30.33 | 28.83 | 55.09 | 40.91 | 26.00 | 36.23 |
| | **G-RFT** | **31.17** | **31.17** | **59.53** | **45.23** | **26.17** | **38.65** |

RFT 和 RFT+ 使用 4 次独立采样；G-RFT 使用 2 条初始轨迹和至多 2 次续接。论文的预算扩展实验还报告：在可比合成成本下，正确新轨迹产出约为独立采样的 **1.9 倍**，这不表示模型推理提速。

[论文 PDF](docs/assets/paper.pdf) · [完整结果和实验协议](docs/research.md) · [机器可读结果](docs/results.json)

## 方法概览

<p align="center"><img src="assets/readme/trajectory-evolution.gif" alt="三条轨迹并行生长，同形事实节点靠拢并合并为带多色环的共享节点；高亮选中前缀，生成新后缀，新证据再次合并入图，再选择并生成下一次续接。" width="100%"></p>

*动画以三条初始轨迹展示可配置的 N；论文实验使用两条。同形节点合并表示共享事实，彩色边保留轨迹来源；合并事实不表示拼接历史。该图为概念示意，不代表真实运行轨迹或相对成本。*

1. **对齐事实**：从工具观察中提取有证据支持的事实，建立跨轨迹语义对应；各条历史保持独立。
2. **选择位置**：用优势加权行动熵，比较共享信息之后的行动差异和回报差异。回报综合最终正确性与新增相关信息。
3. **轨迹演化**：保留完整父前缀，生成新后缀，再更新图与候选位置分数。
4. **筛选示范**：检查正确性、证据、消息协议和训练长度，再按过程质量排序。

合成期间生成模型保持固定；每个问题最终导出**零条或一条** SFT 示范。详见[原始方法图](docs/assets/paper_method_overview.png)和[方法实现说明](docs/paper_alignment.md)。

## 使用自己的任务

复制环境模板，然后配置模型端点和工具凭据：

```bash
cp .env.example .env
```

| 配置 | 用途 |
| :--- | :--- |
| `GRFT_MODEL`、`GRFT_BASE_URL`、`GRFT_API_KEY` | 生成模型和兼容 OpenAI 的聊天端点 |
| `GRFT_ANNOTATION_MODEL` | 事实抽取、行动分类、正确性和默认蕴含判断 |
| `GRFT_EMBEDDING_MODEL` | 事实匹配的候选检索 |
| `SERPER_API_KEY` | 默认 Web 智能体搜索 |
| `JINA_API_KEY` | 可选网页读取凭据 |

更多独立端点、质量审查和摘要模型设置见[配置指南](docs/usage.md#configuration)。

将问题保存为 JSONL，每行一条：

```json
{"query_id":"olympics_001","question":"Which city hosted the first modern Olympic Games in 1896?","reference_answer":"Athens"}
```

```bash
grft validate --input tasks.jsonl

# 2 条初始轨迹 + 至多 2 次续接
grft run --input tasks.jsonl --output outputs/grft \
  --env-file .env --method grft --num-trajectories 4 --num-seeds 2

# 独立采样，共用相同准入和质量筛选
grft run --input tasks.jsonl --output outputs/independent \
  --env-file .env --method rft --num-trajectories 4
```

`reference_answer` 仅用于独立正确性评估，不传给生成模型。`--num-trajectories` 是每个问题的候选总数目标，并非最终训练样本数；G-RFT 可能因尝试次数或可用前缀耗尽而提前停止。候选数相同不代表费用相同。

> `--method rft` 表示独立采样，仍然使用共用的准入与过程质量排名；它不复现论文中随机选择正确候选的 RFT 基线，筛选方式更接近 RFT+。见[方法对应说明](docs/research.md#paper-baselines-and-cli)。

输出根目录的 `sft.jsonl` 可接下游训练。每个问题的 `result.json` 保存完整候选与图，`evolution.json` 保存续接来源，`admissions.json` 保存准入判断。`GRFTResult.load(directory)` 可读取已完成结果。检查点保存已提交工作，但不自动恢复中断的演化调度。

## 文档与开发

| 目标 | 入口 |
| :--- | :--- |
| 配置模型、工具、评估器与 tokenizer | [使用指南](docs/usage.md) |
| 使用 Python 或已有轨迹 | [Python API](docs/python-api.md) |
| 理解建图、评分与准入 | [方法说明](docs/paper_alignment.md) |
| 查看结果与复现范围 | [研究说明](docs/research.md) |
| 贡献代码或报告实验 | [贡献指南](CONTRIBUTING.md) |
| 打包和更新视觉素材 | [维护指南](docs/maintaining.md) |

```bash
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
python -m build
```

## 引用与许可

论文：*Scaling Trajectory Evolution for Long-Horizon Search Agents*。
作者与论文元数据见 [CITATION.cff](CITATION.cff)，BibTeX 见[引用说明](docs/research.md#citation)。代码采用 [MIT License](LICENSE)。
