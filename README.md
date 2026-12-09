<p align="center">
  <img src="assets/readme/cover.gif" alt="G-RFT: graph-guided trajectory evolution for long-horizon search agents." width="100%">
</p>

<h1 align="center">G-RFT: Scaling Trajectory Evolution for Long-Horizon Search Agents</h1>

<p align="center"><i>Reuse the progress. Explore the next decision.</i></p>

<p align="center">
  Build agent training data through <b>graph-guided trajectory evolution</b>.<br>
  Align evidence across trajectories, retain a complete parent prefix, and explore a new continuation.
</p>

<p align="center">
  <a href="docs/assets/paper.pdf"><img src="https://img.shields.io/badge/Paper-Read_PDF-B31B1B?style=for-the-badge" alt="Read the paper"></a>
  <a href="docs/index.md"><img src="https://img.shields.io/badge/Docs-Read_the_guide-3776AB?style=for-the-badge" alt="Documentation"></a>
  <a href="examples/offline_demo.py"><img src="https://img.shields.io/badge/Demo-No_API_keys-16866D?style=for-the-badge" alt="Offline demo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge" alt="MIT License"></a>
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>
<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;/&nbsp;
  <a href="#results">Results</a> &nbsp;/&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;/&nbsp;
  <a href="#run-on-your-tasks">Run on your tasks</a> &nbsp;/&nbsp;
  <a href="#documentation">Documentation</a>
</p>

## Why G-RFT?

Independent rollouts often rediscover the same evidence. G-RFT turns accumulated
cross-trajectory experience into a guide for the next exploration: **where to
continue, which prefix to keep, and what new evidence to seek**.

- **Reuse complete histories.** Keep the parent's exact messages and tool observations; generate a fresh suffix with the frozen model.
- **Explore informative decisions.** Use shared facts, action diversity, and observed returns to prioritize continuation locations.
- **Learn from unsuccessful exploration.** A wrong final answer can still contribute useful evidence for later location selection.
- **Inspect every decision.** Save full trajectories, graph evidence, continuation provenance, admission reviews, usage, and SFT exports.

This repository implements **trajectory synthesis and selection**. Fine-tuning
and benchmark evaluation happen in downstream frameworks; see the
[research and reproduction notes](docs/research.md#reproduction-scope).

## Quick start

Start with the complete offline pipeline—**no credentials, model downloads, or
network access at runtime**. Requires Python **3.10+**.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/offline_demo.py --output outputs/demo
```

The fictional archive fixture uses scripted providers. It builds the graph,
generates two continuations, applies admission, and exports one selected
demonstration. It illustrates the implementation; it is not an LLM evaluation.
Use a new output directory for each run.

```text
4 candidate trajectories  ·  2 new continuations  ·  1 selected SFT record
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Results

<p align="center">
  <img src="assets/readme/results.png" alt="Paper results across five search benchmarks: G-RFT improves average scores from 25.38 to 27.42 on Qwen3-8B and from 36.06 to 38.65 on Qwen3-14B, compared with RFT." width="100%">
</p>

Paper-reported controlled experiments across five search benchmarks. Benchmark
cells show means over three runs; the full table includes standard deviations.
BrowseComp, BrowseComp-ZH, and HLE use accuracy; DeepSearchQA and WideSearch use
item-level F1. All scores are percentages; Avg. averages the five benchmark means.

| Backbone | Method | BC | BC-ZH | DeepSearchQA | WideSearch | HLE | Avg. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | RFT | 20.17 | 19.17 | 46.18 | 24.90 | 16.50 | 25.38 |
| | RFT+ | 19.67 | 17.33 | 41.82 | **27.98** | 14.00 | 24.16 |
| | **G-RFT** | **21.17** | **21.00** | **47.78** | 26.49 | **20.67** | **27.42** |
| Qwen3-14B | RFT | 29.83 | 29.33 | 57.84 | 37.11 | **26.17** | 36.06 |
| | RFT+ | 30.33 | 28.83 | 55.09 | 40.91 | 26.00 | 36.23 |
| | **G-RFT** | **31.17** | **31.17** | **59.53** | **45.23** | **26.17** | **38.65** |

RFT and RFT+ use four independent rollouts. G-RFT uses two seeds and up to two
continuations. The paper also reports approximately **1.9× as many correct new
trajectories at comparable synthesis cost** in its scaling analysis; this is a
candidate-yield result, not an inference-speed claim.

[Full results, uncertainty, and protocol](docs/research.md) ·
[Machine-readable results](docs/results.json) · [Paper PDF](docs/assets/paper.pdf)

## How it works

<p align="center">
  <img src="assets/readme/trajectory-evolution.gif" alt="Three trajectories grow in parallel. Matching fact shapes move together and merge into shared graph nodes with multicolored rings. A selected parent prefix is highlighted, a new suffix grows, its evidence merges into the graph, and a second continuation is selected and generated." width="100%">
</p>

*Conceptual animation with three illustrative seeds; the seed count is configurable.
The paper uses two seeds. Matching shapes merge into shared fact nodes; colored
edges retain trajectory provenance. Node merging does not splice histories.
The diagram does not represent a measured run or relative costs.*

1. **Align evidence.** Extract tool-supported facts and align semantic equivalents across complete trajectories. Shared facts connect experience; histories remain independent.
2. **Choose a continuation.** Advantage-weighted action entropy prioritizes locations where observed actions differ in meaning and return. Returns combine correctness and newly acquired relevant information.
3. **Evolve the trajectory.** Retain the complete parent prefix, generate a fresh suffix, and update graph evidence and location scores.
4. **Select training data.** Require correctness, direct evidence, valid protocol, and training-length fit; rank admitted candidates by process quality.

The generator stays fixed throughout synthesis. Each question contributes
**at most one** selected SFT demonstration; a question may contribute none.

<details>
<summary><b>View the original paper method figure</b></summary>

<p align="center"><img src="docs/assets/paper_method_overview.png" alt="Original paper figure showing cross-trajectory alignment, graph-guided location selection, trajectory evolution, and demonstration selection." width="100%"></p>

[Method details and implementation guarantees](docs/paper_alignment.md)

</details>

## Run on your tasks

### 1. Configure providers

```bash
cp .env.example .env
```

Edit `.env` with your deployment settings:

| Setting | Purpose |
| :--- | :--- |
| `GRFT_MODEL`, `GRFT_BASE_URL`, `GRFT_API_KEY` | Generator at an OpenAI-compatible chat endpoint |
| `GRFT_ANNOTATION_MODEL` | Fact extraction, action classification, correctness, and default entailment |
| `GRFT_EMBEDDING_MODEL` | Fact retrieval before bidirectional entailment checks |
| `SERPER_API_KEY` | Search in the included web agent |
| `JINA_API_KEY` | Optional credential for page reading |

Annotation settings inherit the generator endpoint and credentials unless
overridden. Separate quality, embedding, and visit-summary providers are
supported. [Configuration reference](docs/usage.md#configuration).

### 2. Prepare questions

```json
{"query_id":"olympics_001","question":"Which city hosted the first modern Olympic Games in 1896?","reference_answer":"Athens"}
```

Save one task per line in `tasks.jsonl`, then validate locally:

```bash
grft validate --input tasks.jsonl
```

`reference_answer` is used by the separate correctness evaluator; it is never
passed to the generator. Use the [Python API](docs/python-api.md) for custom
evaluators, tools, or existing trajectory pools.

### 3. Set the candidate budget

```bash
# G-RFT: two seeds + up to two graph-guided continuations
grft run --input tasks.jsonl --output outputs/grft \
  --env-file .env --method grft --num-trajectories 4 --num-seeds 2

# Independent sampling with the same admission and quality selection
grft run --input tasks.jsonl --output outputs/independent \
  --env-file .env --method rft --num-trajectories 4
```

`--num-trajectories` is the **total candidate target per question**; increase it
for a larger pool. G-RFT can stop below the target when attempts or eligible
prefixes run out. Both methods require annotation and embedding services in the
default setup. Equal candidate targets do not imply equal API costs.

> **CLI naming and paper baselines.** `--method rft` selects independent
> sampling, with the same admission and process-quality ranking as G-RFT. It
> does not reproduce the paper's random-selection RFT baseline; its selection
> is closer to RFT+. See the [exact mapping](docs/research.md#paper-baselines-and-cli).

### 4. Inspect and export

```text
outputs/grft/
├── summary.json          # Per-question counts and stopping reasons
├── sft.jsonl             # Selected demonstrations across questions
└── olympics_001/
    ├── result.json       # Complete histories, graph, reviews, usage
    ├── evolution.json    # Parent/cut provenance and attempt history
    ├── admissions.json   # Admission decisions
    ├── events.json       # Evolution events
    └── sft.jsonl         # Zero or one selected demonstration
```

Training records contain `{"messages": [...]}`. Graph metadata and correctness
labels stay outside the training messages. Load completed results with
`GRFTResult.load(directory)`. Checkpoints preserve committed work; interrupted
evolution schedules are not automatically resumed.

## Documentation

| I want to… | Start here |
| :--- | :--- |
| Run the pipeline without API keys | [Offline demo](examples/offline_demo.py) |
| Configure endpoints, tools, evaluators, and tokenizers | [Usage guide](docs/usage.md) |
| Use Python or continue my existing trajectories | [Python API](docs/python-api.md) |
| Understand scoring, graph updates, and admission | [Method and implementation](docs/paper_alignment.md) |
| Interpret the paper's results and reproduction scope | [Research notes](docs/research.md) |
| Contribute code or report a result | [Contributing](CONTRIBUTING.md) |
| Build a source release or maintain visual assets | [Maintainer guide](docs/maintaining.md) |

## Development

```bash
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
python -m build
```

CI checks Python 3.10–3.14, the offline example, formatting, package builds,
and installation from the built wheel. Real-provider runs require your own
credentials and are separate from the offline checks.

## Citation

If G-RFT supports your research, cite *Scaling Trajectory Evolution for
Long-Horizon Search Agents*. Machine-readable author and paper metadata are in
[CITATION.cff](CITATION.cff); a BibTeX entry is in the [research notes](docs/research.md#citation).

## License

Code is distributed under the [MIT License](LICENSE).
