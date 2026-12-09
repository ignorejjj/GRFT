"""Independent checks of the paper's sampling and evidence invariants."""

from __future__ import annotations

import json
import math
import unittest

from grft.annotations import GraphAnnotator, LiveBackend
from grft.config import GRFTConfig
from grft.evolution import EvolutionConfig, EvolutionEngine
from grft.graph import Candidate, CandidateRegistry, InformationGraph
from grft.matching import EmbeddingFactMatcher
from grft.pipeline import GRFT
from grft.review import DIMENSIONS, GATES, TrajectoryReviewer, blinded_messages
from grft.selection import choose_location, continuation_return, score_candidate
from grft.types import Observation, SourcePosition, Trajectory, ValidationError


def trajectory(
    identifier: str,
    feedback: list[str],
    *,
    correct: bool = True,
    parent: Trajectory | None = None,
    cut: int | None = None,
) -> Trajectory:
    messages = [{"role": "user", "content": "Identify the supported answer."}]
    for turn, text in enumerate(feedback):
        call_id = f"{identifier}_call_{turn}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": f"Check source {turn}.",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"query":"fact"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call_id, "content": text},
            ]
        )
    messages.append({"role": "assistant", "content": "The answer is supported."})
    if parent is not None:
        assert cut is not None
        messages[: 1 + 2 * cut] = parent.prefix(cut)
    return Trajectory(
        identifier,
        messages,
        correct,
        parent_id=parent.id if parent else None,
        parent_cut=cut,
    )


def fact(identifier: str, owner: str, turn: int, text: str) -> Observation:
    return Observation(identifier, owner, turn, text, text)


class PaperGraphAlignmentTests(unittest.TestCase):
    def test_new_shared_information_registers_without_two_initial_supporters(self) -> None:
        first = trajectory("seed_a", ["Shared fact. New shared fact.", "Other evidence."])
        second = trajectory("seed_b", ["Shared fact.", "Other evidence."])
        child = trajectory(
            "child",
            ["Shared fact.", "New shared fact.", "More evidence."],
            parent=second,
            cut=1,
        )
        observations = [
            fact("a_shared", first.id, 0, "Shared fact."),
            fact("a_new", first.id, 0, "New shared fact."),
            fact("b_shared", second.id, 0, "Shared fact."),
        ]
        registry = CandidateRegistry()
        initial = InformationGraph(
            [first, second],
            observations,
            [["a_shared", "b_shared"]],
        )
        initial_candidates = registry.refresh(initial)
        self.assertEqual(len(initial_candidates), 1)
        updated = InformationGraph(
            [first, second, child],
            [*observations, fact("child_new", child.id, 1, "New shared fact.")],
            [["a_shared", "b_shared"], ["a_new", "child_new"]],
        )
        current = registry.refresh(updated)
        self.assertEqual(len(current), 2)
        self.assertIn(initial_candidates[0].id, {candidate.id for candidate in current})
        self.assertTrue(
            any(
                {position.trajectory_id for position in candidate.source_positions}
                == {first.id, child.id}
                for candidate in current
            )
        )

    def test_copied_actions_resolve_to_the_original_generator_recursively(self) -> None:
        seed = trajectory("seed", ["Early fact.", "Middle fact.", "Late fact."])
        child = trajectory(
            "child",
            ["Early fact.", "Middle fact.", "Child fact."],
            parent=seed,
            cut=2,
        )
        grandchild = trajectory(
            "grandchild",
            ["Early fact.", "Middle fact.", "Grandchild fact."],
            parent=child,
            cut=2,
        )
        graph = InformationGraph(
            [seed, child, grandchild],
            [
                fact("source", seed.id, 0, "Early fact."),
                fact("copied", child.id, 0, "Early fact."),
                fact("copied_again", grandchild.id, 0, "Early fact."),
            ],
            [["source", "copied", "copied_again"]],
        )
        self.assertEqual(
            graph.origin_position(SourcePosition(grandchild.id, 1)),
            SourcePosition(seed.id, 1),
        )
        self.assertEqual(
            graph.origin_position(SourcePosition(grandchild.id, 2)),
            SourcePosition(grandchild.id, 2),
        )
        self.assertEqual(len(graph.events(grandchild.id)), 1)
        self.assertEqual(graph.events(grandchild.id)[0][2].id, "source")
        fresh_positions = graph.eligible_positions(graph.node_for("source"))
        self.assertNotIn(SourcePosition(child.id, 1), fresh_positions)
        self.assertNotIn(SourcePosition(grandchild.id, 1), fresh_positions)

    def test_retired_location_does_not_reappear_when_a_child_adds_support(self) -> None:
        first = trajectory("first", ["Shared fact.", "First result."])
        second = trajectory("second", ["Shared fact.", "Second result."])
        observations = [
            fact("first_fact", first.id, 0, "Shared fact."),
            fact("second_fact", second.id, 0, "Shared fact."),
        ]
        groups = [["first_fact", "second_fact"]]
        registry = CandidateRegistry()
        original = registry.refresh(InformationGraph([first, second], observations, groups))
        registry.retire(original[0].id)
        child = trajectory("child", ["Shared fact.", "Child result."], parent=first, cut=1)
        self.assertEqual(
            registry.refresh(InformationGraph([first, second, child], observations, groups)),
            (),
        )

    def test_new_source_positions_can_separate_previously_grouped_facts(self) -> None:
        first = trajectory("first", ["Setup.", "Fact A. Fact B.", "First result."])
        second = trajectory("second", ["Setup.", "Fact A. Fact B.", "Second result."])
        child = trajectory(
            "child",
            ["Setup.", "Fact A.", "Fact B.", "Child result."],
            parent=first,
            cut=1,
        )
        observations = [
            fact("first_a", first.id, 1, "Fact A."),
            fact("first_b", first.id, 1, "Fact B."),
            fact("second_a", second.id, 1, "Fact A."),
            fact("second_b", second.id, 1, "Fact B."),
        ]
        registry = CandidateRegistry()
        self.assertEqual(
            len(
                registry.refresh(
                    InformationGraph(
                        [first, second],
                        observations,
                        [["first_a", "second_a"], ["first_b", "second_b"]],
                    )
                )
            ),
            1,
        )
        updated = InformationGraph(
            [first, second, child],
            [
                *observations,
                fact("child_a", child.id, 1, "Fact A."),
                fact("child_b", child.id, 2, "Fact B."),
            ],
            [["first_a", "second_a", "child_a"], ["first_b", "second_b", "child_b"]],
        )
        self.assertEqual(len(updated.candidates()), 2)
        current = registry.refresh(updated)
        self.assertEqual(len(current), 2)
        self.assertEqual(len({candidate.id for candidate in current}), 2)

    def test_graph_rejects_a_child_that_rewrites_parent_tool_feedback(self) -> None:
        parent = trajectory("parent", ["Original tool evidence.", "Later evidence."])
        child = trajectory(
            "child",
            ["Original tool evidence.", "New evidence."],
            parent=parent,
            cut=1,
        )
        changed = child.to_messages()
        changed[2]["content"] = "Rewritten evidence."
        invalid = Trajectory("changed", changed, True, parent.id, 1)
        with self.assertRaises(ValidationError):
            InformationGraph([parent, invalid], [])

    def test_assistant_text_is_not_tool_evidence(self) -> None:
        record = trajectory("record", ["Observed fact."])
        unsupported = fact("unsupported", record.id, 0, "Check source 0.")
        with self.assertRaises(ValidationError):
            InformationGraph([record], [unsupported])


class PaperScoringAlignmentTests(unittest.TestCase):
    def test_penalties_count_only_suffix_revisits_of_prefix_information(self) -> None:
        record = trajectory(
            "record",
            [
                "Known fact.",
                "Known fact. ERROR before cut.",
                "Known fact. New fact. ERROR after cut.",
                "New fact.",
            ],
        )
        observations = [
            fact("known_0", record.id, 0, "Known fact."),
            fact("known_1", record.id, 1, "Known fact."),
            fact("known_2", record.id, 2, "Known fact."),
            fact("known_2_duplicate", record.id, 2, "Known fact."),
            fact("new_2", record.id, 2, "New fact."),
            fact("new_3", record.id, 3, "New fact."),
            Observation(
                "error_before",
                record.id,
                1,
                "Tool failed.",
                "ERROR before cut.",
                kind="execution_error",
            ),
            Observation(
                "error_after",
                record.id,
                2,
                "Tool failed.",
                "ERROR after cut.",
                kind="execution_error",
            ),
        ]
        graph = InformationGraph(
            [record],
            observations,
            [
                ["known_0", "known_1", "known_2", "known_2_duplicate"],
                ["new_2", "new_3"],
            ],
        )
        result = continuation_return(graph, SourcePosition(record.id, 2))
        self.assertEqual(result.prefix_repeats, 1)
        self.assertEqual(result.execution_errors, 1)
        self.assertEqual(result.new_facts, 1)
        self.assertEqual(result.remaining_facts, 1)
        self.assertAlmostEqual(result.information_gain, 1 / 3)
        self.assertAlmostEqual(result.total, 2 / 3)

    def test_entropy_uses_observed_class_frequencies_and_absolute_advantage(self) -> None:
        records = [
            trajectory("good", ["Shared fact.", "More evidence."], correct=True),
            trajectory("bad_a", ["Shared fact.", "More evidence."], correct=False),
            trajectory("bad_b", ["Shared fact.", "More evidence."], correct=False),
        ]
        observations = [
            fact(record.id + "_fact", record.id, 0, "Shared fact.") for record in records
        ]
        graph = InformationGraph(records, observations, [[item.id for item in observations]])
        candidate = graph.candidates()[0]
        classes = {
            position: "successful" if position.trajectory_id == "good" else "other"
            for position in candidate.source_positions
        }
        result = score_candidate(graph, candidate, classes, lambda_correctness=1.0)
        expected = (1 / 3) * math.log(3) * (2 / 3) + (2 / 3) * math.log(3 / 2) * (1 / 3)
        self.assertAlmostEqual(result.baseline, 1 / 3)
        self.assertAlmostEqual(result.weighted_entropy, expected)
        self.assertFalse(result.equal_returns)

    def test_equal_return_probe_prefers_greatest_positive_action_entropy(self) -> None:
        records = [
            trajectory(f"seed_{index}", ["Shared fact.", "More evidence."]) for index in range(3)
        ]
        observations = [
            fact(record.id + "_fact", record.id, 0, "Shared fact.") for record in records
        ]
        graph = InformationGraph(records, observations, [[item.id for item in observations]])
        complete = graph.candidates()[0]
        reduced = Candidate("two_sources", complete.node_ids, complete.source_positions[:2])
        scores = [
            score_candidate(
                graph,
                candidate,
                {position: position.trajectory_id for position in candidate.source_positions},
                lambda_correctness=1.0,
            )
            for candidate in (reduced, complete)
        ]
        self.assertEqual([item.weighted_entropy for item in scores], [0, 0])
        self.assertEqual(choose_location(scores).candidate.id, complete.id)

    def test_a_copied_prefix_cannot_be_supplied_as_an_independent_action_sample(self) -> None:
        seed = trajectory("seed", ["Shared fact.", "More evidence.", "Later evidence."])
        child = trajectory(
            "child",
            ["Shared fact.", "More evidence.", "New evidence."],
            parent=seed,
            cut=2,
        )
        graph = InformationGraph([seed, child], [fact("shared", seed.id, 0, "Shared fact.")])
        positions = (SourcePosition(seed.id, 1), SourcePosition(child.id, 1))
        copied = Candidate("copied", (graph.node_for("shared"),), positions)
        with self.assertRaises(ValidationError):
            score_candidate(graph, copied, {position: "action" for position in positions})


class PaperAnnotationAlignmentTests(unittest.IsolatedAsyncioTestCase):
    async def test_incremental_matching_preserves_an_established_semantic_node(self) -> None:
        class Embeddings:
            async def encode(self, texts: list[str]) -> list[list[float]]:
                return [[1.0, 0.0] for _ in texts]

        class Entailment:
            async def score(self, left: str, right: str) -> float:
                return {
                    frozenset(("A", "B")): 0.90,
                    frozenset(("A", "C")): 0.95,
                    frozenset(("B", "C")): 0.10,
                }[frozenset((left, right))]

        matcher = EmbeddingFactMatcher(Embeddings(), Entailment(), threshold=0.5)
        observations = [fact(name, "owner", 0, name) for name in ("A", "B", "C")]
        initial = await matcher.group(observations[:2])
        self.assertEqual(initial, [["A", "B"]])
        current = await matcher.group(observations, initial)
        self.assertIn(["A", "B"], current)
        self.assertIn(["C"], current)

    async def test_process_review_removes_nested_source_metadata(self) -> None:
        record = trajectory("record", ["Shared fact.", "More evidence."])
        messages = record.to_messages()
        messages[1]["reference_answer"] = "PRIVATE_REFERENCE_SENTINEL"
        messages[1]["tool_calls"][0]["function"]["private_reference"] = "PRIVATE_REFERENCE_SENTINEL"
        with_metadata = Trajectory(record.id, messages, True)
        self.assertNotIn("PRIVATE_REFERENCE_SENTINEL", json.dumps(blinded_messages(with_metadata)))

    async def test_mixed_visit_results_keep_evidence_and_count_each_failed_page(self) -> None:
        class Annotator:
            def __init__(self) -> None:
                self.inputs: list[str] = []

            async def ask(self, prompt, packet, validator=None):
                text = packet["observation"]
                self.inputs.append(text)
                response = {
                    "coverage": "complete",
                    "facts": [
                        {"statement": quote, "quote": quote, "relevant": True, "source_url": None}
                        for quote in ("Prefix fact.", "Known page fact.")
                        if quote in text
                    ],
                }
                if validator:
                    validator(response)
                return response

        pages = {
            "pages": [
                {
                    "url": "https://example.org/good",
                    "content": "Known page fact.",
                    "summary_error": "Optional summary failed; raw text remains.",
                },
                {"url": "https://example.org/bad1", "error": "HTTP_FAILURE_SENTINEL"},
                {"url": "https://example.org/bad2", "error": "HTTP_FAILURE_SENTINEL"},
            ]
        }
        record = trajectory("record", ["Prefix fact.", json.dumps(pages, indent=2)])
        annotator = Annotator()
        observations = await GraphAnnotator(annotator, GRFTConfig()).extract("Question", record)
        errors = [item for item in observations if item.kind == "execution_error"]
        facts = [item for item in observations if item.kind == "fact"]
        self.assertEqual(len(errors), 2)
        self.assertEqual(len({item.id for item in errors}), 2)
        self.assertTrue(any(item.statement == "Known page fact." for item in facts))
        self.assertNotIn("HTTP_FAILURE_SENTINEL", " ".join(annotator.inputs))
        graph = InformationGraph([record], observations)
        result = continuation_return(graph, SourcePosition(record.id, 1))
        self.assertEqual(result.execution_errors, 2)
        self.assertAlmostEqual(result.information_gain, 1 / 3)

    async def test_nonzero_python_exit_is_an_execution_error(self) -> None:
        class UnusedAnnotator:
            async def ask(self, *args, **kwargs):
                raise AssertionError("A failed execution must not be annotated as factual evidence")

        record = trajectory("record", [json.dumps({"exit_code": 1, "output": "Traceback"})])
        observations = await GraphAnnotator(UnusedAnnotator(), GRFTConfig()).extract(
            "Question", record
        )
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0].kind, "execution_error")

    async def test_action_classification_receives_no_reference_or_source_metadata(self) -> None:
        class CapturingAnnotator:
            packet = None

            async def ask(self, prompt, packet, validator=None):
                self.packet = packet
                value = {"classes": [[item["sample_id"] for item in packet["samples"]]]}
                if validator:
                    validator(value)
                return value

        first = trajectory("first", ["Shared fact.", "More evidence."])
        second = trajectory("second", ["Shared fact.", "More evidence."])
        messages = first.to_messages()
        messages[1]["reference_answer"] = "PRIVATE_REFERENCE_SENTINEL"
        messages[1]["tool_calls"][0]["function"]["private_reference"] = "PRIVATE_REFERENCE_SENTINEL"
        messages[3]["correctness_label"] = "PRIVATE_REFERENCE_SENTINEL"
        first = Trajectory(first.id, messages, True)
        observations = [
            fact("first_fact", first.id, 0, "Shared fact."),
            fact("second_fact", second.id, 0, "Shared fact."),
        ]
        graph = InformationGraph(
            [first, second], observations, [[item.id for item in observations]]
        )
        candidate = graph.candidates()[0]
        annotator = CapturingAnnotator()
        backend = LiveBackend(
            None, annotator, None, GRFTConfig(), reference_answer="GROUND_TRUTH_SENTINEL"
        )
        await backend.classify_actions("Question", graph, candidate, candidate.source_positions)
        packet_text = json.dumps(annotator.packet)
        self.assertNotIn("PRIVATE_REFERENCE_SENTINEL", packet_text)
        self.assertNotIn("GROUND_TRUTH_SENTINEL", packet_text)
        self.assertNotIn("first_call_", packet_text)

    async def test_extraction_covers_the_end_of_a_long_tool_observation(self) -> None:
        class CapturingAnnotator:
            segments: list[str] = []

            async def ask(self, prompt, packet, validator=None):
                self.segments.append(packet["observation"])
                value = {"coverage": "complete", "facts": []}
                if validator:
                    validator(value)
                return value

        text = "abcdefghijklmnopqrstuvwxyz" * 5 + "FINAL_EVIDENCE_MARKER"
        record = trajectory("record", [text])
        annotator = CapturingAnnotator()
        config = GRFTConfig(extraction_chunk_chars=40, extraction_overlap_chars=10)
        await GraphAnnotator(annotator, config).extract("Question", record)
        covered = "".join([annotator.segments[0], *(part[10:] for part in annotator.segments[1:])])
        self.assertEqual(covered, text)
        self.assertTrue(annotator.segments[-1].endswith("FINAL_EVIDENCE_MARKER"))


class PaperAdmissionAlignmentTests(unittest.IsolatedAsyncioTestCase):
    async def test_correct_but_ungrounded_pool_produces_no_demonstration(self) -> None:
        class Annotator:
            async def ask(self, prompt, packet, validator=None):
                if "observation" in packet:
                    response = {
                        "coverage": "complete",
                        "facts": [
                            {
                                "statement": "Observed fact.",
                                "quote": "Observed fact.",
                                "relevant": True,
                                "source_url": None,
                            }
                        ],
                    }
                else:
                    gates = {gate: "pass" for gate in GATES}
                    gates["evidence_grounding"] = "unclear"
                    response = {
                        "scores": {dimension: 4 for dimension in DIMENSIONS},
                        "gates": gates,
                        "claim_coverage": "unclear",
                        "claims": [
                            {"claim": "Unsupported answer.", "support": "missing", "evidence": []}
                        ],
                        "citation_exemption": None,
                        "reason": "The answer chain lacks evidence.",
                    }
                if validator:
                    validator(response)
                return response

        class Matcher:
            async def group(self, observations, previous_groups=()):
                return [[item.id for item in observations]]

        class Registry:
            def validate_call(self, name, arguments):
                if name != "search" or set(arguments) != {"query"}:
                    raise ValueError("Invalid test tool")

        class Agent:
            tools = Registry()

        config = GRFTConfig(evolution=EvolutionConfig(target_trajectories=0))
        pipeline = GRFT(Agent(), Annotator(), Matcher(), config=config)
        records = [trajectory(f"seed_{index}", ["Observed fact."]) for index in range(2)]
        result = await pipeline.arun("Question", trajectories=records, reference_answer="Answer")
        self.assertIsNone(result.selected)
        self.assertFalse(any(item.admitted for item in result.admissions))

    async def test_training_token_counter_is_an_admission_gate(self) -> None:
        class UnusedAnnotator:
            async def ask(self, *args, **kwargs):
                raise AssertionError("Overlong training data must be rejected before paid review")

        reviewer = TrajectoryReviewer(
            UnusedAnnotator(),
            training_context_tokens=10,
            token_counter=lambda messages: 11,
        )
        admission = await reviewer.assess("Question", trajectory("record", ["Observed fact."]))
        self.assertFalse(admission.admitted)
        self.assertIn("training_context_exceeded", admission.reasons)

    async def test_generation_failure_consumes_attempt_without_retiring_location(self) -> None:
        first = trajectory("first", ["Shared fact.", "First result."])
        second = trajectory("second", ["Shared fact.", "Second result."])
        observations = [
            fact("first_fact", first.id, 0, "Shared fact."),
            fact("second_fact", second.id, 0, "Shared fact."),
        ]
        graph = InformationGraph(
            [first, second], observations, [[item.id for item in observations]]
        )

        class Backend:
            prefixes = []

            async def build_graph(self, question, trajectories):
                return graph

            async def classify_actions(self, question, graph, candidate, samples):
                return {position: position.trajectory_id for position in samples}

            async def continue_trajectory(self, question, parent, cut, trajectory_id):
                self.prefixes.append(parent.prefix_hash(cut))
                raise RuntimeError("Simulated generation failure")

            async def incorporate(self, *args):
                raise AssertionError("A generation failure cannot be incorporated")

        backend = Backend()
        result = await EvolutionEngine(
            backend,
            EvolutionConfig(target_trajectories=1, max_attempts=2, fallback="none"),
        ).run("Question", [first, second])
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual(len(set(backend.prefixes)), 2)
        self.assertEqual(result.generated, ())
        self.assertEqual(result.retired, ())
        self.assertEqual(result.stop_reason, "attempt_limit_reached")


if __name__ == "__main__":
    unittest.main()
