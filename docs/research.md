# Research and reproduction

## Paper

**Scaling Trajectory Evolution for Long-Horizon Search Agents**

Jiajie Jin, Shihong Yi, ZhuoHui Sheng, Binze Hu, Yujia Chen, Xinyu Yang,
Guanting Dong, Yuyang Hu, Xiaoxi Li, Senjie Jin, Tao Gui, Qi Zhang, Yutao Zhu,
and Zhicheng Dou.

[Read the bundled paper](assets/paper.pdf). G-RFT stands for **Graph-based
Rejection Sampling Fine-Tuning**. It reuses cross-trajectory experience to guide
selective continuation, while keeping each complete interaction history separate.

## Main results

The following values are transcribed from Table 1 of the accompanying paper.
They are paper-reported results, not benchmark runs performed by this repository's
offline demo or CI. Controlled variants report mean ± standard deviation over
three runs. All scores are percentages. BrowseComp (BC), BrowseComp-ZH (BC-ZH),
and HLE use accuracy; DeepSearchQA and WideSearch use item-level F1. Avg. is the
average of the five benchmark means; no standard deviation for Avg. is supplied.

| Backbone | Method | BC | BC-ZH | DeepSearchQA | WideSearch | HLE | Avg. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | Base | 2.00 ± 0.00 | 7.50 ± 2.18 | 20.13 ± 1.14 | 25.49 ± 0.71 | 7.17 ± 0.76 | 12.46 |
| Qwen3-8B | SFT | 14.17 ± 0.76 | 12.17 ± 2.57 | 40.08 ± 1.87 | 15.29 ± 2.84 | 16.00 ± 2.29 | 19.54 |
| Qwen3-8B | RFT | 20.17 ± 0.29 | 19.17 ± 4.04 | 46.18 ± 1.84 | 24.90 ± 2.58 | 16.50 ± 1.73 | 25.38 |
| Qwen3-8B | RFT+ | 19.67 ± 0.76 | 17.33 ± 3.01 | 41.82 ± 2.01 | 27.98 ± 2.68 | 14.00 ± 2.18 | 24.16 |
| Qwen3-8B | G-RFT | 21.17 ± 0.29 | 21.00 ± 4.27 | 47.78 ± 2.32 | 26.49 ± 2.83 | 20.67 ± 2.75 | 27.42 |
| Qwen3-14B | Base | 3.17 ± 0.58 | 12.50 ± 2.29 | 25.94 ± 1.37 | 27.77 ± 2.52 | 8.83 ± 0.76 | 15.64 |
| Qwen3-14B | SFT | 22.00 ± 0.87 | 23.33 ± 2.31 | 51.98 ± 1.90 | 28.68 ± 2.46 | 21.67 ± 0.76 | 29.53 |
| Qwen3-14B | RFT | 29.83 ± 1.04 | 29.33 ± 1.89 | 57.84 ± 1.89 | 37.11 ± 2.64 | 26.17 ± 1.04 | 36.06 |
| Qwen3-14B | RFT+ | 30.33 ± 1.44 | 28.83 ± 2.75 | 55.09 ± 1.97 | 40.91 ± 2.73 | 26.00 ± 1.32 | 36.23 |
| Qwen3-14B | G-RFT | 31.17 ± 1.26 | 31.17 ± 1.61 | 59.53 ± 1.87 | 45.23 ± 2.17 | 26.17 ± 0.76 | 38.65 |

The paper evaluates 200 sampled questions per benchmark, using the same queries
across controlled variants. Its main synthesis setting uses 2,000 training
questions. RFT and RFT+ draw four independent rollouts; G-RFT starts with two
seeds and permits up to two continuations. See the paper's implementation details
and appendix for training, evaluation, model, and tool settings.

### Synthesis efficiency

In the scaling analysis, at comparable costs around $30 per query, the paper
reports 7.04 correct new candidates per query for G-RFT versus approximately 3.71
for independent rollout (about 1.9×). This measures correct-candidate yield at a
particular budget, not model inference speed or a universal cost reduction.
All-in cost comparisons must include generation, tools, graph construction and
updates, annotation, and selection. Saved provider usage alone does not include
all hosting or local-compute costs.

## Paper baselines and CLI

| Variant | Candidate expansion | Final selection in the paper | Correspondence in this repository |
| :--- | :--- | :--- | :--- |
| SFT | One independent rollout | Retain if correct | No dedicated SFT CLI preset |
| RFT | Four independent rollouts | Random correct candidate | `--method rft` changes sampling but does **not** implement this random selection |
| RFT+ | Four independent rollouts | LLM-based quality selection | CLI independent sampling uses a related quality-selection approach with this release's common admission gates |
| G-RFT | Two seeds + up to two continuations | Shared admission and process-quality ranking | `--method grft --num-trajectories 4 --num-seeds 2` |

The CLI's `rft` label names the **sampling strategy**. Both strategies build an
annotated graph and use the same admission and quality selection, which helps
isolate candidate expansion. The CLI comparison must not be presented as an
exact reproduction of all paper baselines.

## Reproduction scope

| Component | Included here |
| :--- | :--- |
| Graph construction, semantic fact matching, selection scoring | Source code and offline tests |
| Complete-prefix continuation and provenance | Source code, tests, and scripted demo |
| Correctness and process-quality admission, SFT export | Source code and tests |
| Web search/visit and optional Python tools | Configurable adapters; live execution requires providers |
| Exact training-token admission | Token-counter adapter; supply your downstream tokenizer |
| Full 2,000-question synthesis dataset and splits | Not bundled |
| Downstream fine-tuning and five-benchmark evaluation runners | Not bundled |
| Trained model checkpoints and raw multi-run experiment logs | Not bundled |

To report a reproduction, record the commit, model and provider revisions,
task identifiers and splits, prompts, tools, full configuration, sampling and
selection rules, realized candidate counts, training setup, evaluator protocol,
uncertainty, and full synthesis cost. Use the experiment-report issue form.

## Citation

```bibtex
@misc{jin2026grft,
  title = {Scaling Trajectory Evolution for Long-Horizon Search Agents},
  author = {Jin, Jiajie and Yi, Shihong and Sheng, ZhuoHui and Hu, Binze and Chen, Yujia and Yang, Xinyu and Dong, Guanting and Hu, Yuyang and Li, Xiaoxi and Jin, Senjie and Gui, Tao and Zhang, Qi and Zhu, Yutao and Dou, Zhicheng},
  year = {2026}
}
```

The title and author order follow the accompanying paper. An unverified arXiv
identifier or publication venue is deliberately not included.
