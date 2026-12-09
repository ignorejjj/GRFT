"""Public pipeline checks using the real adapters over an offline HTTP fixture."""

from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from grft import GRFT, GRFTConfig, GRFTResult, ModelConfig, SearchAgent, Trajectory
from grft.evolution import EvolutionConfig
from grft.llm import JSONAnnotator, ModelError, OpenAIChatModel, semantic_messages
from grft.review import GATES
from grft.tools import ToolRegistry

REFERENCE = "REFERENCE_ONLY_SENTINEL_42"
METADATA = "SOURCE_METADATA_SENTINEL"
QUESTION = "What value does the source establish?"
ANSWER_EVIDENCE = "Answer evidence: the value is 42."


def action(call_id: str, query: str) -> dict:
    return {
        "role": "assistant",
        "content": "Check supporting evidence.",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps({"query": query})},
            }
        ],
    }


def seed(identifier: str, correct: bool) -> Trajectory:
    first = action(identifier + "_first", "bridge")
    first["private_reference"] = METADATA
    first["tool_calls"][0]["function"]["private_reference"] = METADATA
    return Trajectory(
        identifier,
        [
            {"role": "user", "content": QUESTION},
            first,
            {"role": "tool", "tool_call_id": identifier + "_first", "content": "Bridge fact."},
            action(identifier + "_second", "answer" if correct else "unrelated"),
            {"role": "tool", "tool_call_id": identifier + "_second", "content": ANSWER_EVIDENCE},
            {"role": "assistant", "content": "The value is 42." if correct else "The value is 7."},
        ],
        correct,
    )


class Response:
    status_code = 200

    def __init__(self, message: dict, *, tool_calls: bool = False) -> None:
        self.payload = {
            "choices": [
                {"finish_reason": "tool_calls" if tool_calls else "stop", "message": message}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    def json(self):
        return deepcopy(self.payload)


class FixtureHTTP:
    """Produce provider-shaped completions for every live pipeline operation."""

    def __init__(self, *, reject_reviews: bool = False) -> None:
        self.requests = []
        self.generator_count = 0
        self.reject_reviews = reject_reviews

    async def post(self, url, **kwargs):
        body = kwargs["json"]
        self.requests.append(deepcopy(body))
        messages = body["messages"]
        if "tools" in body:
            last_tool = next(
                (
                    message["content"]
                    for message in reversed(messages)
                    if message.get("role") == "tool"
                ),
                None,
            )
            if last_tool == ANSWER_EVIDENCE:
                return Response({"role": "assistant", "content": "The value is 42."})
            self.generator_count += 1
            query = "bridge" if last_tool is None else "answer"
            return Response(action(f"fresh_{self.generator_count}", query), tool_calls=True)
        packet = json.loads(messages[1]["content"])
        if "observation" in packet:
            text = packet["observation"]
            value = {
                "coverage": "complete",
                "facts": [{"statement": text, "quote": text, "relevant": True, "source_url": None}],
            }
        elif "reference_answer" in packet:
            value = {"correct": "42" in packet["final_response"], "reason": "The values match."}
        elif "samples" in packet:
            value = {"classes": [[sample["sample_id"]] for sample in packet["samples"]]}
        elif "messages" in packet:
            evidence_index = next(
                index
                for index, message in enumerate(packet["messages"])
                if message["role"] == "tool" and message["content"] == ANSWER_EVIDENCE
            )
            gates = {gate: "pass" for gate in GATES}
            gates["evidence_grounding"] = "fail" if self.reject_reviews else "pass"
            value = {
                "scores": {
                    dimension: 4 for dimension in ("evidence", "logic", "instruction", "efficiency")
                },
                "gates": gates,
                "claim_coverage": "complete",
                "claims": [
                    {
                        "claim": "The value is 42.",
                        "support": "missing" if self.reject_reviews else "direct",
                        "evidence": []
                        if self.reject_reviews
                        else [{"message_index": evidence_index, "quote": ANSWER_EVIDENCE}],
                    }
                ],
                "citation_exemption": None,
                "reason": "All process checks completed.",
            }
        else:
            raise AssertionError("Unexpected annotation packet")
        return Response({"role": "assistant", "content": json.dumps(value)})


class ExactMatcher:
    async def group(self, observations, existing=()):
        groups = {}
        for observation in observations:
            groups.setdefault((observation.kind, observation.statement), []).append(observation.id)
        return list(groups.values())


def pipeline(*, reject_reviews=False, target=1):
    http = FixtureHTTP(reject_reviews=reject_reviews)
    model = OpenAIChatModel(
        ModelConfig(
            "fixture-model",
            "https://api.example.invalid/v1",
            "test-key",
            max_retries=0,
            max_output_tokens=512,
        ),
        client=http,
    )
    tools = ToolRegistry()
    schema = {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }

    async def lookup(query):
        return "Bridge fact." if query == "bridge" else ANSWER_EVIDENCE

    tools.register(schema, lookup)
    agent = SearchAgent(model, tools, max_steps=4, max_retries=0)
    config = GRFTConfig(evolution=EvolutionConfig(target_trajectories=target, max_attempts=2))
    return GRFT(agent, JSONAnnotator(model), ExactMatcher(), config=config), http


class PublicPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_live_shaped_path_evolves_labels_and_selects(self):
        method, http = pipeline()
        result = await method.arun(
            QUESTION,
            trajectories=[seed("seed_a", True), seed("seed_b", False)],
            reference_answer=REFERENCE,
        )
        self.assertEqual(result.summary["generated_count"], 1)
        self.assertEqual(result.summary["attempt_count"], 1)
        self.assertEqual(len(result.graph.trajectories), 3)
        generated = result.graph.trajectory(result.evolution["generated_ids"][0])
        self.assertIs(generated.correct, True)
        self.assertEqual(generated.parent_cut, 1)
        generated.validate_parent(result.graph.trajectory(generated.parent_id))
        self.assertIsNotNone(result.selected)
        self.assertEqual(sum(admission.admitted for admission in result.admissions), 2)
        # Reference answers are only present in the independent correctness call.
        for body in http.requests:
            packet = json.dumps(body)
            self.assertNotIn(METADATA, packet)
            if REFERENCE in packet:
                self.assertNotIn("tools", body)
                self.assertIn("reference_answer", json.loads(body["messages"][1]["content"]))

    async def test_no_admitted_candidate_means_no_selection_and_empty_sft(self):
        method, _ = pipeline(reject_reviews=True, target=0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            result = await method.arun(
                QUESTION,
                trajectories=[seed("seed_a", True), seed("seed_b", False)],
                reference_answer=REFERENCE,
                output_dir=output,
            )
            self.assertIsNone(result.selected)
            self.assertEqual(result.summary["admitted_count"], 0)
            self.assertEqual((output / "sft.jsonl").read_text(), "")
            self.assertIsNone(GRFTResult.load(output).selected)

    async def test_save_load_preserves_result_and_exports_only_transport_messages(self):
        method, _ = pipeline()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            result = await method.arun(
                QUESTION,
                trajectories=[seed("seed_a", True), seed("seed_b", False)],
                reference_answer=REFERENCE,
                output_dir=output,
            )
            loaded = GRFTResult.load(output)
            self.assertEqual(loaded.to_dict(), result.to_dict())
            exported = json.loads((output / "sft.jsonl").read_text())
            self.assertEqual(
                exported, {"messages": semantic_messages(result.selected.to_messages())}
            )
            self.assertNotIn(METADATA, json.dumps(exported))
            self.assertNotIn("correct", exported)
            self.assertNotIn("parent_id", exported)
            self.assertEqual(len((output / "sft.jsonl").read_text().splitlines()), 1)
            self.assertTrue((output / "graph_checkpoint.json").exists())
            self.assertTrue((output / "admissions.json").exists())
            with self.assertRaises(FileExistsError):
                await method.arun(
                    QUESTION,
                    trajectories=[seed("seed_a", True), seed("seed_b", False)],
                    reference_answer=REFERENCE,
                    output_dir=output,
                )

    async def test_unknown_reference_fails_before_generation_without_revealing_it(self):
        method, http = pipeline()
        with self.assertRaisesRegex(ValueError, "reference answer"):
            await method.arun(QUESTION, trajectories=[seed("seed_a", True), seed("seed_b", False)])
        self.assertEqual(http.requests, [])
        self.assertFalse(method._running)

    async def test_empty_or_invalid_reference_fails_before_provider_calls(self):
        for reference in ("", "  ", 42):
            method, http = pipeline()
            with self.subTest(reference=reference):
                with self.assertRaises(ValueError):
                    await method.arun(
                        QUESTION,
                        trajectories=[seed("seed_a", True), seed("seed_b", False)],
                        reference_answer=reference,
                    )
                self.assertEqual(http.requests, [])

    async def test_accounting_is_scoped_to_one_question_when_reusing_pipeline(self):
        method, _ = pipeline(target=0)
        method._resources = [method.agent.model]
        first = await method.arun(
            QUESTION,
            trajectories=[seed("seed_a", True), seed("seed_b", False)],
            reference_answer=REFERENCE,
        )
        second = await method.arun(
            QUESTION,
            trajectories=[seed("seed_a", True), seed("seed_b", False)],
            reference_answer=REFERENCE,
        )
        self.assertGreater(len(first.accounting["provider_0"]), 0)
        self.assertEqual(len(second.accounting["provider_0"]), len(first.accounting["provider_0"]))
        self.assertEqual(
            len(method.agent.model.accounting),
            len(first.accounting["provider_0"]) + len(second.accounting["provider_0"]),
        )

    async def test_initial_provider_failure_has_sanitized_error_and_preserves_seeds(self):
        method, _ = pipeline()

        class FailureHTTP:
            async def post(self, *args, **kwargs):
                raise OSError("Bearer PRIVATE_SECRET https://private.example.invalid/request")

        method.agent.model._client = FailureHTTP()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            with self.assertRaises(ModelError) as raised:
                await method.arun(
                    QUESTION,
                    trajectories=[seed("seed_a", True), seed("seed_b", False)],
                    reference_answer=REFERENCE,
                    output_dir=output,
                )
            self.assertNotIn("PRIVATE_SECRET", str(raised.exception))
            self.assertNotIn("private.example.invalid", str(raised.exception))
            self.assertTrue((output / "seeds_checkpoint.json").exists())
            self.assertFalse(method._running)

    async def test_run_inside_event_loop_gives_actionable_error(self):
        method, http = pipeline()
        with self.assertRaisesRegex(RuntimeError, "arun"):
            method.run(
                QUESTION,
                trajectories=[seed("seed_a", True), seed("seed_b", False)],
                reference_answer=REFERENCE,
            )
        self.assertEqual(http.requests, [])

    async def test_checkpoint_survives_review_failure_and_run_state_resets(self):
        method, _ = pipeline()

        async def broken_review(question, trajectory):
            raise RuntimeError("A separate process review failed")

        method.reviewer.assess = broken_review
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            with self.assertRaisesRegex(RuntimeError, "process review"):
                await method.arun(
                    QUESTION,
                    trajectories=[seed("seed_a", True), seed("seed_b", False)],
                    reference_answer=REFERENCE,
                    output_dir=output,
                )
            self.assertTrue((output / "evolution.json").exists())
            self.assertTrue((output / "graph_checkpoint.json").exists())
            self.assertFalse((output / "sft.jsonl").exists())
            self.assertFalse(method._running)


class SynchronousPipelineTests(unittest.TestCase):
    def test_synchronous_pipeline_can_be_reused_for_two_questions(self):
        method, _ = pipeline(target=0)
        for _ in range(2):
            result = method.run(
                QUESTION,
                trajectories=[seed("seed_a", True), seed("seed_b", False)],
                reference_answer=REFERENCE,
            )
            self.assertIsNotNone(result.selected)
            self.assertEqual(result.summary["generated_count"], 0)


if __name__ == "__main__":
    unittest.main()
