"""Offline checks for bounded continuation, transactional updates, and selection."""

from __future__ import annotations

import dataclasses
import unittest

from grft.evolution import EvolutionConfig, EvolutionEngine
from grft.graph import Candidate, CandidateRegistry, InformationGraph
from grft.selection import choose_location, choose_parent, score_candidate
from grft.types import Observation, SourcePosition, Trajectory, ValidationError


def messages(identifier: str, outputs: list[str]) -> list[dict]:
    result = [{"role": "user", "content": "Find the supported answer."}]
    for index, output in enumerate(outputs):
        call = f"{identifier}_call_{index}"
        result.extend(
            [
                {
                    "role": "assistant",
                    "content": "Check the source.",
                    "tool_calls": [
                        {
                            "id": call,
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"query":"source"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call, "content": output},
            ]
        )
    result.append({"role": "assistant", "content": "Supported answer."})
    return result


def fixture() -> InformationGraph:
    trajectories = [
        Trajectory("a", messages("a", ["Fact A.", "Fact B.", "Result."]), True),
        Trajectory("b", messages("b", ["Fact A.", "Fact B.", "Result."]), False),
    ]
    observations = [
        Observation(f"{record.id}_{index}", record.id, index, text, text)
        for record in trajectories
        for index, text in enumerate(["Fact A.", "Fact B."])
    ]
    return InformationGraph(trajectories, observations, [["a_0", "b_0"], ["a_1", "b_1"]])


class OfflineBackend:
    def __init__(
        self, *, fail_generation: int = 0, fail_incorporation: int = 0, incomplete: bool = False
    ) -> None:
        self.initial = fixture()
        self.fail_generation = fail_generation
        self.fail_incorporation = fail_incorporation
        self.incomplete = incomplete
        self.calls: list[tuple[str, int]] = []

    async def build_graph(self, question, trajectories):
        return self.initial

    async def classify_actions(self, question, graph, candidate, samples):
        return {position: position.trajectory_id for position in samples}

    async def continue_trajectory(self, question, parent, cut, trajectory_id):
        self.calls.append((parent.id, cut))
        if self.fail_generation:
            self.fail_generation -= 1
            raise RuntimeError("provider details must not enter the attempt log")
        suffix = messages(trajectory_id, ["New evidence."])[1:]
        return Trajectory(
            trajectory_id, parent.prefix(cut) + suffix, parent_id=parent.id, parent_cut=cut
        )

    async def incorporate(self, question, graph, child):
        if self.fail_incorporation:
            self.fail_incorporation -= 1
            raise RuntimeError("private annotation details")
        labeled = dataclasses.replace(child, correct=False)
        observation = Observation(
            child.id + "_new", child.id, child.parent_cut, "New evidence.", "New evidence."
        )
        complete = list(graph.complete_trajectories)
        if not self.incomplete:
            complete.append(child.id)
        return InformationGraph(
            [*graph.trajectories, labeled],
            [*graph.observations, observation],
            graph.canonical_groups,
            complete,
        )


class ImmutableRecordTests(unittest.TestCase):
    def test_nested_messages_are_snapshotted_and_immutable(self):
        original = messages("record", ["Evidence."])
        record = Trajectory("record", original, True)
        original[1]["tool_calls"][0]["function"]["arguments"] = '{"query":"modified"}'
        self.assertEqual(
            record.to_messages()[1]["tool_calls"][0]["function"]["arguments"], '{"query":"source"}'
        )
        with self.assertRaises(TypeError):
            record.messages[1]["tool_calls"][0]["function"]["arguments"] = "changed"
        exported = record.to_messages()
        exported[0]["content"] = "changed"
        self.assertEqual(record.to_messages()[0]["content"], "Find the supported answer.")

    def test_roundtrip_preserves_graph_and_exact_prefix(self):
        graph = fixture()
        self.assertEqual(InformationGraph.from_dict(graph.to_dict()).to_dict(), graph.to_dict())
        record = graph.trajectory("a")
        child = Trajectory(
            "child", record.prefix(1) + messages("child", ["New."])[1:], False, record.id, 1
        )
        child.validate_parent(record)
        changed = child.to_messages()
        changed[1]["content"] = "A rewritten rationale."
        with self.assertRaises(ValidationError):
            Trajectory("changed", changed, False, record.id, 1).validate_parent(record)

    def test_graph_retains_empty_turns_and_chronological_edges(self):
        record = Trajectory(
            "record", messages("record", ["First fact.", "No new facts.", "Last fact."]), True
        )
        graph = InformationGraph(
            [record],
            [
                Observation("first", record.id, 0, "First fact.", "First fact."),
                Observation("last", record.id, 2, "Last fact.", "Last fact."),
            ],
        )
        self.assertEqual(len(graph.paths[record.id]), len(record.turns))
        second_action = graph.action_id(SourcePosition(record.id, 1))
        third_action = graph.action_id(SourcePosition(record.id, 2))
        self.assertTrue(
            any(
                edge.source == second_action
                and edge.target == third_action
                and edge.kind == "trajectory_progression"
                for edge in graph.edges
            )
        )
        self.assertTrue(all(edge.trajectory_id == record.id for edge in graph.edges))

    def test_public_validation_survives_optimized_python(self):
        with self.assertRaises(ValidationError):
            Trajectory(
                "empty", [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "  "}]
            )
        with self.assertRaises(ValidationError):
            Observation("invalid", "a", True, "Fact.", "Fact.")
        with self.assertRaises(ValidationError):
            EvolutionConfig(max_attempts=True)


class CoreSelectionTests(unittest.TestCase):
    def test_parent_prefers_direct_facts_then_shorter_prefix_and_blocks_hashes(self):
        graph = fixture()
        positions = (SourcePosition("a", 1), SourcePosition("b", 2))
        candidate = Candidate("compare", (), positions)
        self.assertEqual(choose_parent(graph, candidate), SourcePosition("b", 2))
        attempted = {graph.trajectory("b").prefix_hash(2)}
        self.assertEqual(choose_parent(graph, candidate, attempted), SourcePosition("a", 1))

    def test_equal_category_means_do_not_qualify_as_equal_sample_returns(self):
        graph = fixture()
        records = [
            dataclasses.replace(graph.trajectory("a"), id="c"),
            dataclasses.replace(graph.trajectory("b"), id="d"),
        ]
        expanded = InformationGraph(
            [*graph.trajectories, *records], graph.observations, graph.canonical_groups
        )
        positions = tuple(SourcePosition(identifier, 1) for identifier in ("a", "b", "c", "d"))
        candidate = Candidate("balanced", (), positions)
        classes = {
            position: "first" if position.trajectory_id in {"a", "b"} else "second"
            for position in positions
        }
        score = score_candidate(expanded, candidate, classes, lambda_correctness=1)
        self.assertGreater(score.entropy, 0)
        self.assertEqual(score.weighted_entropy, 0)
        self.assertFalse(score.equal_returns)
        self.assertIsNone(choose_location([score]))

    def test_retired_credit_propagates_when_a_group_splits(self):
        graph = fixture()
        # Both facts initially precede the same next action.
        moved = [
            dataclasses.replace(observation, turn=0, quote="Fact A.", statement="Fact B.")
            if observation.id.endswith("_1")
            else observation
            for observation in graph.observations
        ]
        initial = InformationGraph(graph.trajectories, moved, graph.canonical_groups)
        registry = CandidateRegistry()
        candidate = registry.refresh(initial)[0]
        registry.retire(candidate.id)
        self.assertEqual(registry.refresh(graph), ())


class EvolutionAccountingTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_generation_consumes_attempt_without_retiring_location(self):
        backend = OfflineBackend(fail_generation=5)
        result = await EvolutionEngine(backend, EvolutionConfig(max_attempts=1)).run(
            "Find the answer.", backend.initial.trajectories
        )
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(result.generated, ())
        self.assertEqual(result.retired, ())
        self.assertEqual(result.stop_reason, "attempt_limit_reached")
        self.assertEqual(result.attempts[0].stage, "generation")
        self.assertEqual(result.attempts[0].error_type, "RuntimeError")
        self.assertNotIn("provider details", str(result.to_dict()))

    async def test_failed_prefix_is_not_retried_and_wrong_child_is_incorporated(self):
        backend = OfflineBackend(fail_generation=1)
        result = await EvolutionEngine(
            backend, EvolutionConfig(target_trajectories=1, max_attempts=2)
        ).run("Find the answer.", backend.initial.trajectories)
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual(len(result.generated), 1)
        self.assertIs(result.generated[0].correct, False)
        self.assertNotEqual(backend.calls[0], backend.calls[1])
        self.assertEqual(len(result.attempted_prefixes), 2)
        self.assertTrue(result.retired)
        self.assertEqual(result.stop_reason, "target_reached")
        child = result.generated[0]
        child.validate_parent(result.graph.trajectory(child.parent_id))
        self.assertTrue(
            any(observation.trajectory_id == child.id for observation in result.graph.observations)
        )

    async def test_incorporation_failure_keeps_previous_graph_and_consumes_budget(self):
        backend = OfflineBackend(fail_incorporation=1)
        result = await EvolutionEngine(backend, EvolutionConfig(max_attempts=1)).run(
            "Find the answer.", backend.initial.trajectories
        )
        self.assertEqual(result.graph.to_dict(), backend.initial.to_dict())
        self.assertEqual(result.attempts[0].stage, "incorporation")
        self.assertEqual(result.retired, ())

    async def test_incomplete_observation_coverage_defers_retirement(self):
        backend = OfflineBackend(incomplete=True)
        result = await EvolutionEngine(backend, EvolutionConfig(target_trajectories=1)).run(
            "Find the answer.", backend.initial.trajectories
        )
        self.assertEqual(len(result.generated), 1)
        self.assertEqual(result.retired, ())
        self.assertNotIn(result.generated[0].id, result.graph.complete_trajectories)

    async def test_successful_coverage_fallback_retires_its_linked_location(self):
        backend = OfflineBackend()

        async def equivalent_actions(question, graph, candidate, samples):
            return {position: "same_request" for position in samples}

        backend.classify_actions = equivalent_actions
        result = await EvolutionEngine(backend, EvolutionConfig(target_trajectories=1)).run(
            "Find the answer.", backend.initial.trajectories
        )
        self.assertEqual(result.attempts[0].selection_mode, "coverage_fallback")
        self.assertIsNotNone(result.attempts[0].candidate_id)
        self.assertIn(result.attempts[0].candidate_id, result.retired)

    async def test_continuation_only_does_not_restart_from_question(self):
        record = Trajectory("short", messages("short", ["Fact."]), False)
        backend = OfflineBackend()
        backend.initial = InformationGraph(
            [record], [Observation("one", "short", 0, "Fact.", "Fact.")]
        )
        result = await EvolutionEngine(backend).run("Find the answer.", [record])
        self.assertEqual(result.attempts, ())
        self.assertEqual(backend.calls, [])
        self.assertEqual(result.stop_reason, "eligible_prefixes_exhausted")

    async def test_checkpoint_callback_observes_committed_graph(self):
        backend = OfflineBackend()
        events = []

        async def checkpoint(event):
            events.append(event)

        result = await EvolutionEngine(backend, EvolutionConfig(target_trajectories=1)).run(
            "Find the answer.", backend.initial.trajectories, on_event=checkpoint
        )
        committed = [event for event in events if event["event"] == "attempt_finished"]
        self.assertEqual(committed[0]["graph"], result.graph.to_dict())
        self.assertEqual(committed[0]["attempt"]["status"], "incorporated")


if __name__ == "__main__":
    unittest.main()
