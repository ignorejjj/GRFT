# Configuration and extension

## Configuration

### Sampling strategy and trajectory budget

Choose a strategy and a **total candidate target per question** directly:

```bash
# N independent trajectories
grft run --input tasks.jsonl --output outputs/rft --env-file .env \
  --method rft --num-trajectories 16

# S seeds, then up to N - S graph-guided continuations
grft run --input tasks.jsonl --output outputs/grft --env-file .env \
  --method grft --num-trajectories 16 --num-seeds 2 --max-attempts 40
```

| CLI option | Meaning |
| --- | --- |
| `--method rft` / `--method grft` | Sampling strategy; requires `--num-trajectories` |
| `--num-trajectories N` | Total candidate target per question, including initial seeds; requires `--method` |
| `--num-seeds S` | GRFT initial pool size, default 2; requires `2 <= S <= N` |
| `--max-attempts A` | Continuation attempt limit; nonnegative; RFT accepts only 0 |
| `--config path.json` | Additional algorithm and resource settings, or a complete standalone configuration |

The strategy and total-budget shortcuts override the sampling fields in JSON;
other configuration fields are preserved. With GRFT, an explicit
`evolution.max_attempts` in JSON is preserved; otherwise the shortcut uses
`max(20, 2 * (N - S))`. `--max-attempts` takes precedence over either. RFT sets
both the additional target and attempt limit to zero. Using `--config` without
strategy shortcuts retains the original configuration behavior and defaults.

The corresponding configuration fields are:

| Strategy | `initial_trajectories` | `evolution.target_trajectories` |
| --- | --- | --- |
| RFT: independent sampling | `N >= 2` | `0` |
| GRFT: graph-guided evolution | `S`, where `2 <= S <= N` | `N - S` |

`examples/rft.json` samples four independent trajectories; `examples/grft.json`
uses two seeds and up to two continuations. `examples/config.json` retains the
paper GRFT defaults. Pass a preset with `grft run --config <path> ...`.

The additional target counts successfully incorporated trajectories, including
incorrect answers. `max_attempts` bounds continuation attempts, including failed
generation and incorporation. GRFT can stop below its target when attempts or
eligible prefixes run out. Check `trajectory_count`, `generated_count`, and
`stop_reason` in the saved summaries. RFT skips continuation generation but retains
graph annotation and shared admission and quality selection, so the default
pipeline still requires embedding and annotation services. Candidate counts do
not measure token or service cost.

If existing trajectories are supplied, all of them form the initial pool; the
pipeline does not trim or supplement it. With CLI strategy shortcuts, each
embedded pool must match `--num-seeds` (default 2) for GRFT or
`--num-trajectories` for RFT. Thus the requested total remains consistent with the
actual pool. To use a batch with variable-size existing pools, use `--config`
without the strategy shortcuts; its additional target applies to each question,
so total counts vary with the input pool size. In Python, for a desired total `N`,
set the additional target to `N - len(trajectories)`.

Neither strategy changes the final export policy: **at most one admitted
demonstration per question**, regardless of the candidate budget.

### Algorithm and resource settings

`GRFTConfig` contains algorithm and resource budgets. `EvolutionConfig` separates
attempts from successfully incorporated trajectories:

```python
from grft import GRFT, GRFTConfig, EvolutionConfig

config = GRFTConfig(
    initial_trajectories=2,
    evolution=EvolutionConfig(
        target_trajectories=2,
        max_attempts=20,
        lambda_correctness=0.5,
        selection_threshold=1e-6,
    ),
    max_new_steps=64,
    training_context_tokens=131_072,
)
pipeline = GRFT.from_env(config=config, env_file=".env")
# Use pipeline.run(...) and pipeline.close(), or use it as a context manager.
```

`fallback="coverage"` permits a valid coverage/repair prefix before the first
successful incorporation. `fallback="none"` uses scored shared locations only.
`allow_root_fallback=False` keeps continuation-only behavior. Enable it explicitly
to permit initial full-trajectory resampling. These choices are recorded in results.

| Environment prefix | Role | Fallback |
| --- | --- | --- |
| `GRFT` | Frozen generator | Required |
| `GRFT_ANNOTATION` | Fact extraction, action classification, correctness, LLM entailment | Generator settings |
| `GRFT_QUALITY` | Blinded process-quality review | Annotation settings |
| `GRFT_VISIT` | Webpage evidence summary | Generator settings |
| `GRFT_EMBEDDING` | Dense semantic retrieval | Generator URL/key; model is required |

For chat roles, set `<PREFIX>_MODEL`, `_BASE_URL`, `_API_KEY`, `_PARAMS_JSON`,
`_CONTEXT_TOKENS`, `_MAX_OUTPUT_TOKENS`, `_TIMEOUT`, `_MAX_RETRIES`, and
`_CONCURRENCY` as needed. Base URLs include the API prefix, for example
`https://api.example.org/v1`; the adapters append `/chat/completions` or
`/embeddings`. A role's `PARAMS_JSON` replaces the entire inherited parameter
object. Changing only its model name preserves inherited parameters and budgets.
Configure provider-specific thinking options there. Only one
output-token parameter is allowed, within the reserved output budget.

`from_env(env_file=...)` reads literal assignments; it never executes shell text.
Existing environment variables take precedence. Credentials and endpoint hostnames
are excluded from saved configuration and usage reports. Trajectories and annotation
caches contain the supplied task and tool evidence; choose their storage accordingly.

## Input format

The CLI accepts JSONL, a JSON list, or a single JSON object:

```json
{
  "query_id": "example_001",
  "question": "Which city hosted the first modern Olympic Games?",
  "reference_answer": "Athens",
  "trajectories": [
    {"id": "seed_1", "messages": [], "correct": true},
    {"id": "seed_2", "messages": [], "correct": false}
  ]
}
```

Replace each illustrative empty `messages` array with a complete history. Omit
`trajectories` to generate independent seeds. `correct` may be omitted or null;
the separate correctness evaluator labels it. Boolean labels already supplied
are preserved. For embedded rollout exports, `query` and `rollouts` are accepted
aliases for `question` and `trajectories`. The loader preserves every supplied
trajectory and performs no implicit seed filtering.

A valid history has task messages followed by assistant turns. Tool calls use
OpenAI function schemas with JSON-string arguments. Every call ID must be unique
and have one matching tool result. An assistant turn may issue several calls,
which remain one action sample. The history ends with nonempty assistant text.
Generated children additionally record `parent_id` and `parent_cut`; the latter
is the zero-based assistant-turn index replaced by generation.

`examples/trajectories.jsonl` contains two individual `Trajectory` records for the
offline archive example, rather than batch question records. Load it through
`Trajectory.from_dict` as shown in `examples/offline_demo.py`.

## Standalone search harness

```python
import asyncio
from grft import ModelConfig, OpenAIChatModel, SearchAgent, SearchTool, VisitTool


async def research():
    model = OpenAIChatModel(ModelConfig.from_env())
    agent = SearchAgent(
        model,
        [SearchTool(), VisitTool()],
        max_steps=64,
        max_context_tokens=model.config.context_tokens,
        reserve_output_tokens=model.config.max_output_tokens,
    )
    try:
        trajectory = await agent.run("Which city hosted the 1896 Olympic Games?")
        # A new trajectory can start at an existing complete tool-result boundary:
        # child = await agent.continue_from(trajectory.prefix(cut), "child_1")
        return trajectory
    finally:
        await agent.aclose()
        await model.aclose()


trajectory = asyncio.run(research())
```

Custom model adapters implement
`async complete(messages, tools=None) -> assistant_message`. They may attach
`usage` to the returned message. `ToolRegistry.register(schema, async_executor)`
adds a function with validated keyword arguments. Pass a separate summary model
to `VisitTool(summarizer=...)` when desired. A failed optional summary retains
raw webpage content. Page truncation is explicitly marked in the observation.

Provider failures and exhausted context/turn budgets raise typed harness errors
with the partial transcript. A missing final answer never becomes a completed
trajectory. Prefixes are neither trimmed nor reset.

## Matching and local entailment

The default matcher retrieves up to 50 neighbors per distinct fact statement.
Embedding similarity supplies possible pairs; both entailment directions must
pass before equivalence is accepted. Complete-link grouping prevents a chain of
pairwise similarities from merging mutually incompatible facts. Established
groups are retained during incremental updates.

For the optional local scorer:

```bash
python -m pip install -e '.[nli]'
# Put these values in .env or export them before constructing the pipeline:
export GRFT_ENTAILMENT=modernbert
export GRFT_NLI_DEVICE=cpu
```

`ModernBERTEntailment` uses `tasksource/ModernBERT-large-nli`, pinned at revision
`ca476cb923a8637073d4ceb0f19f7fc236e260d4`, with float32 computation. Matching
uses the minimum of the two directional entailment probabilities with threshold
`0.3976839780807495`. Use `GRFT_NLI_DEVICE=cuda` for an available GPU. Model
weights download on first use; they are not part of this repository. Statements
exceeding the configured NLI token budget cause an explicit error.

## Exact training-token counting

The portable token estimate is useful without a tokenizer. To enforce the exact
downstream chat-template length, supply its tokenizer and template options:

```python
from transformers import AutoTokenizer
from grft import GRFT, ChatTokenCounter

tokenizer = AutoTokenizer.from_pretrained("your-training-model")
counter = ChatTokenCounter(tokenizer)
pipeline = GRFT.from_env(env_file=".env", token_counter=counter)
```

Install `.[tokenizer]` for the optional tokenizer dependency. Use the same training
template, tool schemas, reasoning options and tokenizer revision as your trainer.
For different generator and training tokenizers, set the harness's
`token_estimator` separately and keep `GRFT(..., token_counter=counter)` for
training admission. An overlong demonstration is rejected as a whole.

## Replace annotation or evaluation

Construct `GRFT(agent, annotator, matcher, ...)` to inject your own components.
`JSONAnnotator` validates structured model responses and supports a content-addressed
`cache_dir`. The matcher implements `async group(observations, previous_groups=())`.
Pass an async `correctness_evaluator(question, trajectory) -> bool` for a benchmark
adapter. The generator and action classifier receive no reference answer.

For deeper integration, `EvolutionEngine` accepts an `EvolutionBackend` with
`build_graph`, `continue_trajectory`, `incorporate`, and `classify_actions`. Its
optional `on_event` callback exposes committed graph snapshots and attempts.

## Saved results and failures

`GRFTResult.load(directory)` reads an existing completed result. `sft.jsonl`
exports only the selected demonstration's chat fields; metadata, correctness labels
and graph statistics remain outside the training messages.

Completed seeds, committed graphs, evolution results and successful admission
reviews are checkpointed before later stages. A failed stage raises an error and
records its exception type. Checkpoints support inspection and recovery of completed
trajectories; this release does not automatically resume an interrupted evolution
schedule. Use a new output directory for a rerun. A shared annotation cache can
reuse validated calls with matching model settings, prompts and packets.

Per-question accounting records actual model and tool HTTP attempts. Usage remains
unknown when a provider omits it. Local entailment, hosting charges and monetary
prices require separate accounting. Annotation cache hits create no new HTTP attempt.
For a reused pipeline, accounting in each result covers that question only.
