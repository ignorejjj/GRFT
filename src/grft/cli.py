"""Batch synthesis and offline input validation."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

from .config import GRFTConfig
from .llm import atomic_json
from .pipeline import GRFT
from .types import Trajectory


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Load canonical task JSONL or a JSON list; accept embedded rollout records."""
    path = Path(path)
    if path.suffix == ".jsonl":
        values = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        values = data if isinstance(data, list) else [data]
    tasks = []
    seen = set()
    for value in values:
        if not isinstance(value, dict):
            raise ValueError("Each task must be a JSON object")
        identifier = value.get("query_id", value.get("id"))
        question = value.get("question", value.get("query"))
        if (
            not isinstance(identifier, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", identifier)
            or identifier in seen
        ):
            raise ValueError("query_id must be unique and contain only letters, digits, _, - or .")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Each task needs a nonempty question")
        reference = value.get("reference_answer")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("Each CLI task needs a nonempty reference_answer")
        raw = value.get("trajectories", value.get("rollouts"))
        trajectories = None
        if raw is not None:
            if not isinstance(raw, list) or len(raw) < 2:
                raise ValueError(
                    "Provide at least two embedded trajectories or omit them to generate seeds"
                )
            trajectories = []
            for index, entry in enumerate(raw):
                item = {
                    **entry,
                    "id": entry.get("id", entry.get("trajectory_id", f"seed_{index + 1}")),
                }
                trajectory = Trajectory.from_dict(item)
                final = entry.get("final_response")
                if final is not None and final != trajectory.turns[-1].action["content"]:
                    raise ValueError("Embedded final_response does not match the complete messages")
                trajectories.append(trajectory)
            if len({trajectory.id for trajectory in trajectories}) != len(trajectories):
                raise ValueError("Trajectory IDs must be unique within a question")
        seen.add(identifier)
        tasks.append(
            {
                "query_id": identifier,
                "question": question,
                "reference_answer": reference,
                "trajectories": trajectories,
            }
        )
    if not tasks:
        raise ValueError("Input contains no tasks")
    return tasks


def sampling_config(args: argparse.Namespace, tasks: list[dict[str, Any]]) -> GRFTConfig:
    """Translate a total candidate budget into the existing pipeline settings."""
    data = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    config = GRFTConfig.from_dict(data)
    method, total = args.method, args.num_trajectories
    if (method is None) != (total is None):
        raise ValueError("Use --method and --num-trajectories together")
    if args.num_seeds is not None and method != "grft":
        raise ValueError("--num-seeds requires --method grft")
    if method is not None:
        initial = (
            total if method == "rft" else (args.num_seeds if args.num_seeds is not None else 2)
        )
        if not 2 <= initial <= total:
            raise ValueError("Require 2 <= seed count <= --num-trajectories")
        additional = total - initial
        evolution = config.to_dict()["evolution"]
        evolution["target_trajectories"] = additional
        if method == "rft":
            if args.max_attempts not in (None, 0):
                raise ValueError("RFT has no continuation attempts; omit --max-attempts or use 0")
            evolution["max_attempts"] = 0
        elif "max_attempts" not in data.get("evolution", {}):
            evolution["max_attempts"] = max(20, 2 * additional)
        config = GRFTConfig.from_dict(
            {**config.to_dict(), "initial_trajectories": initial, "evolution": evolution}
        )
        for task in tasks:
            seeds = task["trajectories"]
            if seeds is not None and len(seeds) != initial:
                raise ValueError(
                    "Embedded trajectory count must match the initial pool: "
                    "--num-trajectories for RFT, --num-seeds (default 2) for GRFT; "
                    "use --config alone for variable-size input pools"
                )
    if args.max_attempts is not None:
        config = GRFTConfig.from_dict(
            {
                **config.to_dict(),
                "evolution": {
                    **config.to_dict()["evolution"],
                    "max_attempts": args.max_attempts,
                },
            }
        )
    return config


async def _run(args: argparse.Namespace, tasks: list[dict[str, Any]]) -> None:
    config = sampling_config(args, tasks)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Batch output must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    async with GRFT.from_env(
        config=config,
        env_file=args.env_file,
        cache_dir=args.cache_dir,
        enable_python=args.enable_python,
    ) as pipeline:
        for task in tasks:
            result = await pipeline.arun(
                task["question"],
                trajectories=task["trajectories"],
                reference_answer=task["reference_answer"],
                output_dir=args.output / task["query_id"],
            )
            summary = {"query_id": task["query_id"], **result.summary}
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            atomic_json(args.output / "summary.json", summaries)
    with (args.output / "sft.jsonl").open("w", encoding="utf-8") as stream:
        for task in tasks:
            stream.write((args.output / task["query_id"] / "sft.jsonl").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(prog="grft", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate tasks without model calls")
    validate.add_argument("--input", type=Path, required=True)
    run = commands.add_parser("run", help="Synthesize and select demonstrations")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--config", type=Path)
    run.add_argument("--env-file", type=Path)
    run.add_argument("--cache-dir", type=Path)
    run.add_argument("--method", choices=("rft", "grft"), help="Candidate sampling strategy")
    run.add_argument(
        "--num-trajectories", type=int, help="Total candidate target per question (at least 2)"
    )
    run.add_argument(
        "--num-seeds", type=int, help="Initial independent trajectories for GRFT (default: 2)"
    )
    run.add_argument("--max-attempts", type=int, help="Override the continuation attempt limit")
    run.add_argument(
        "--enable-python",
        action="store_true",
        help="Enable local Python execution with the current user's permissions",
    )
    args = parser.parse_args()
    try:
        tasks = load_tasks(args.input)
        if args.command == "validate":
            print(json.dumps({"valid": True, "questions": len(tasks)}, ensure_ascii=False))
        else:
            asyncio.run(_run(args, tasks))
    except (OSError, ValueError, RuntimeError) as exc:
        # Built-in model/tool errors have allowlisted diagnostics. Do not print
        # arbitrary third-party traceback contents in the command-line wrapper.
        parser.exit(1, f"grft: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
