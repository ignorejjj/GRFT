# Maintaining the repository

## Verify a change

```bash
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python examples/offline_demo.py --output outputs/maintainer-check
grft validate --input examples/questions.jsonl
ruff check .
ruff format --check .
python -m build
```

Use a fresh output path on repeat runs. The GitHub Actions workflow configures
Python 3.10–3.14 and installs the built wheel in an isolated environment outside
the checkout. Real-provider experiments are not part of the offline CI checks.

## Update results

The result source is [results.json](results.json), transcribed from the bundled
[paper](assets/paper.pdf). Keep the two READMEs and the full uncertainty table in
[research.md](research.md) consistent with that source. Report measured values,
task splits, model and tool versions, selection rules, and all-in synthesis cost.
Do not turn conceptual animation geometry into a measured-efficiency claim.

## Regenerate the original visual assets

Visual dependencies are optional and are not needed to run G-RFT:

```bash
python -m pip install pillow playwright
playwright install chromium
python tools/render_assets.py
```

For an existing browser, pass `--browser /absolute/path/to/chromium`.
The renderer uses a local canvas source at
[media/repository-visuals.html](media/repository-visuals.html), deterministic
frame times, and one GIF palette per sequence. It writes:

- `assets/readme/cover.gif` and `.png`: eight-second repository cover.
- `assets/readme/trajectory-evolution.gif` and `.png`: sixteen-second conceptual loop.
- `assets/readme/results.png`: the paper's controlled RFT / RFT+ / G-RFT results.

GIFs are silent repository illustrations. Check the beginning, phase boundaries,
and final frames, plus the static posters. The user-supplied presentation
reference was FlashRSI; all G-RFT geometry and motion here are original, and no
FlashRSI graphic is redistributed.

The default output uses 20 fps. Rollout heads follow gently curved paths through
each fact node; merge groups settle with slight stagger, and selection emphasis
fades in rather than switching abruptly.

The animation first generates five independent seeds simultaneously (an example
of configurable N). Identically shaped facts physically coalesce into shared
nodes, whose colored ring segments retain their source memberships. A parent
prefix is selected, a continuation grows, and its new evidence joins the graph
before the next continuation is selected. Three successive continuations show
both a generated child and another seed supplying retained parent prefixes.
Light pulses trace the retained histories at selection time. Colored edges preserve provenance;
merging facts never authorizes splicing different histories. The final frame
highlights one complete training trajectory. The method GIF contains no text;
the cover contains only the large G-RFT wordmark. Keep explanations in the README
caption and alt text. Five illustrated seeds do not change the paper's two-seed
experimental preset. Use `--kind method` or `--kind cover` to regenerate one
animation without rebuilding the other assets.

## Build an archive

```bash
python tools/build_release.py --output ../grft-source.zip
```

Use a new destination. The archive includes code, tests, examples, documentation,
visual assets, citation metadata, and GitHub community/workflow files. It omits
Git history, outputs, credentials, caches, and workstation ownership metadata.
For compatibility with the earlier anonymous packaging convention:

```bash
python tools/build_release.py --output ../grft-review.zip --prefix grft-anonymous
```

The MIT license attributes the code to the G-RFT Authors. Add a verified permanent
paper identifier and repository URL when available. No external release, model,
or dataset URL is implied by this repository presentation.
