"""Check public sampling flags, early validation, and complete batch exports."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_pipeline import QUESTION, pipeline

from grft.cli import main, sampling_config


def arguments(**overrides):
    return argparse.Namespace(
        **{
            "config": None,
            "method": None,
            "num_trajectories": None,
            "num_seeds": None,
            "max_attempts": None,
            **overrides,
        }
    )


class SamplingBudgetTests(unittest.TestCase):
    def test_large_target_has_enough_default_attempts_and_preserves_resource_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"max_new_steps": 8}))
            config = sampling_config(
                arguments(config=path, method="grft", num_trajectories=100, num_seeds=4), []
            )
        self.assertEqual(config.initial_trajectories, 4)
        self.assertEqual(config.evolution.target_trajectories, 96)
        self.assertEqual(config.evolution.max_attempts, 192)
        self.assertEqual(config.max_new_steps, 8)

    def test_explicit_attempt_limit_precedence_and_legacy_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"evolution": {"max_attempts": 7}}))
            legacy = sampling_config(arguments(config=path), [])
            configured = sampling_config(
                arguments(config=path, method="grft", num_trajectories=16), []
            )
            overridden = sampling_config(
                arguments(config=path, method="grft", num_trajectories=16, max_attempts=40), []
            )
        self.assertEqual(legacy.evolution.target_trajectories, 2)
        self.assertEqual(configured.evolution.max_attempts, 7)
        self.assertEqual(overridden.evolution.max_attempts, 40)

    def test_invalid_combinations_and_budgets_are_rejected(self):
        cases = [
            {"method": "rft"},
            {"num_trajectories": 16},
            {"num_seeds": 4},
            {"method": "rft", "num_trajectories": 1},
            {"method": "rft", "num_trajectories": 4, "num_seeds": 2},
            {"method": "rft", "num_trajectories": 4, "max_attempts": 1},
            {"method": "grft", "num_trajectories": 4, "num_seeds": 5},
            {"method": "grft", "num_trajectories": 4, "num_seeds": 0},
            {"method": "grft", "num_trajectories": 4, "max_attempts": -1},
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                sampling_config(arguments(**case), [])

    def test_existing_pool_cannot_silently_exceed_the_requested_total(self):
        with self.assertRaisesRegex(ValueError, "Embedded trajectory count"):
            sampling_config(
                arguments(method="grft", num_trajectories=4),
                [{"trajectories": [object(), object(), object()]}],
            )
        config = sampling_config(
            arguments(method="grft", num_trajectories=4, num_seeds=3),
            [{"trajectories": [object(), object(), object()]}],
        )
        self.assertEqual(config.evolution.target_trajectories, 1)


class BatchSamplingTests(unittest.TestCase):
    def test_cli_strategies_produce_candidate_pools_and_separate_sft_exports(self):
        for method, total, generated in (("rft", 5, 0), ("grft", 3, 1)):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                tasks = root / "tasks.jsonl"
                tasks.write_text(
                    json.dumps(
                        {"query_id": "task_1", "question": QUESTION, "reference_answer": "42"}
                    )
                    + "\n"
                )
                output = root / "output"

                def offline_pipeline(**kwargs):
                    instance, _ = pipeline()
                    instance.config = kwargs["config"]
                    return instance

                argv = [
                    "grft",
                    "run",
                    "--input",
                    str(tasks),
                    "--output",
                    str(output),
                    "--method",
                    method,
                    "--num-trajectories",
                    str(total),
                ]
                with (
                    patch("sys.argv", argv),
                    patch("grft.cli.GRFT.from_env", side_effect=offline_pipeline),
                    patch("builtins.print"),
                ):
                    main()
                summary = json.loads((output / "summary.json").read_text())[0]
                self.assertEqual(summary["trajectory_count"], total)
                self.assertEqual(summary["generated_count"], generated)
                exported = (output / "sft.jsonl").read_text().splitlines()
                self.assertEqual(len(exported), 1)
                self.assertEqual(set(json.loads(exported[0])), {"messages"})

    def test_invalid_budget_fails_before_creating_output_or_loading_services(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = root / "tasks.jsonl"
            tasks.write_text(
                json.dumps({"query_id": "a", "question": "Q?", "reference_answer": "A"})
            )
            output = root / "output"
            argv = [
                "grft",
                "run",
                "--input",
                str(tasks),
                "--output",
                str(output),
                "--method",
                "grft",
                "--num-trajectories",
                "1",
            ]
            with (
                patch("sys.argv", argv),
                patch("grft.cli.GRFT.from_env") as create,
                patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                main()
            create.assert_not_called()
            self.assertFalse(output.exists())
