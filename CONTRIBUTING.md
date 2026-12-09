# Contributing to G-RFT

Bug reports, new tools and evaluators, clearer documentation, and reproducible
experiment reports are welcome.

## Develop locally

Use Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python examples/offline_demo.py --output outputs/contribution-check
ruff check .
ruff format --check .
python -m build
```

Use a fresh demo output directory on repeat runs. Offline tests require no model
credentials. Keep provider-dependent experiments separate and report their cost.

## Submit a change

Explain the concrete problem, the resulting behavior, and how you checked it.
For changes to graph construction, scoring, provenance, or admission, explain the
relationship to [the documented method](docs/paper_alignment.md) and add a focused
regression test when behavior changes.

Maintain these invariants:

- A child retains its exact complete parent prefix.
- Shared facts align experience without stitching different histories together.
- Copied prefix actions do not become independent samples.
- Reference answers and correctness labels do not reach generation or blinded process review.
- A selected demonstration must pass admission; each question exports at most one.

## Report a bug or experiment

Use the repository's issue forms. Include Python and package versions, a small
reproduction, relevant configuration, actual behavior, and expected behavior.
For experiments, specify sampling and selection separately, task splits, model
and tool providers, candidate and attempt budgets, realized counts, evaluation
protocol, and all-in cost. Distinguish paper-reported results from your own runs.

Replace credentials and private task contents before attaching logs or histories.
For a potential vulnerability, follow [SECURITY.md](SECURITY.md).

## Documentation and visual assets

Keep English and Chinese README facts, commands, and links consistent. Store
result changes in [docs/results.json](docs/results.json), document their source,
and regenerate images using the [maintainer guide](docs/maintaining.md).
