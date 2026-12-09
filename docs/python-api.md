# Python API

Use the same budget definition in Python:

```python
from grft import GRFT, GRFTConfig, EvolutionConfig

method = "grft"  # "rft" or "grft"
num_trajectories = 16  # Total candidate target per question
num_seeds = 2  # Used by GRFT

if method not in {"rft", "grft"}:
    raise ValueError("Choose 'rft' or 'grft'")
initial = num_trajectories if method == "rft" else num_seeds
if not 2 <= initial <= num_trajectories:
    raise ValueError("Require 2 <= initial <= num_trajectories")
additional = num_trajectories - initial
config = GRFTConfig(
    initial_trajectories=initial,
    evolution=EvolutionConfig(
        target_trajectories=additional,
        max_attempts=max(20, 2 * additional) if method == "grft" else 0,
    ),
)

with GRFT.from_env(config=config, env_file=".env") as pipeline:
    result = pipeline.run(
        "Which city hosted the first modern Olympic Games in 1896?",
        reference_answer="Athens",
        output_dir=f"outputs/{method}-python",
    )

print(result.summary)
trajectories = result.graph.trajectories  # Full candidate pool
selected = result.selected  # Admitted demonstration, or None
```

In notebooks or asynchronous applications, use `async with` and
`await pipeline.arun(...)`.

### Start from existing trajectories

Reuse complete OpenAI-style histories from your own rollout pipeline:

```python
from grft import GRFT, GRFTConfig, EvolutionConfig, Trajectory

seeds = [Trajectory.from_dict(record) for record in records]
num_trajectories = 16
if not 2 <= len(seeds) <= num_trajectories:
    raise ValueError("Require 2 <= seed count <= total target")
additional = num_trajectories - len(seeds)
config = GRFTConfig(
    evolution=EvolutionConfig(
        target_trajectories=additional,
        max_attempts=max(20, 2 * additional),
    ),
)

with GRFT.from_env(config=config, env_file=".env") as pipeline:
    result = pipeline.run(
        question,
        trajectories=seeds,
        reference_answer=reference_answer,
        output_dir="outputs/continued",
    )
```

All supplied trajectories form the initial pool; the pipeline does not trim or
supplement it. Each history must have matching tool calls and results and a final
assistant answer. Boolean `correct` labels are preserved when supplied; otherwise
the correctness evaluator assigns them. The CLI also accepts embedded histories;
see [input format](usage.md#input-format).


See [configuration and extension](usage.md) for custom tools, model adapters, evaluators, and tokenizers.
