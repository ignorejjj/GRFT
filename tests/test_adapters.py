"""Independent adapter checks using HTTP and model doubles only."""

import json
import math
import unittest
from copy import deepcopy
from types import MappingProxyType
from unittest.mock import AsyncMock, patch

from grft.config import GRFTConfig, ModelConfig
from grft.llm import (
    ModelContextError,
    ModelError,
    OpenAIChatModel,
    OpenAIEmbeddings,
    semantic_messages,
)
from grft.tools import ToolRegistry


class Response:
    def __init__(self, status=200, payload=None):
        self.status_code, self.payload = status, payload

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return deepcopy(self.payload)


class HTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def post(self, url, **kwargs):
        self.requests.append((url, deepcopy(kwargs)))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def completion(content="Answer", *, usage=None):
    return Response(
        payload={
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": content}}
            ],
            "usage": usage,
        }
    )


def config(**kwargs):
    return ModelConfig(
        model="test-model",
        base_url="https://api.example.org/v1",
        api_key="dummy-credential",
        **kwargs,
    )


class ConfigTests(unittest.TestCase):
    def test_rejects_invalid_numeric_budgets_and_credential_endpoints(self):
        for kwargs in (
            {"timeout": math.nan},
            {"timeout": True},
            {"concurrency": True},
            {"max_retries": 1.5},
            {"max_output_tokens": True},
            {"context_tokens": 10},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                config(**kwargs)
        for endpoint in (
            "https://user:password@example.org/v1",
            "https://example.org/v1?api_key=secret",
            "file:///tmp/model",
        ):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                ModelConfig(model="m", base_url=endpoint, api_key="dummy")
        with self.assertRaises(ValueError):
            GRFTConfig(initial_trajectories=True)

    def test_request_params_cannot_escape_output_reserve(self):
        for params in (
            {"max_tokens": 101},
            {"max_completion_tokens": 101},
            {"max_tokens": 10, "max_completion_tokens": 10},
            {"extra_body": {"max_completion_tokens": 101}},
            {"extra_body": {"messages": []}},
            {"extra_body": {"api_key": "secret"}},
            {"temperature": math.nan},
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                config(max_output_tokens=100, params=params)
        self.assertEqual(
            config(
                max_output_tokens=100, params={"extra_body": {"max_completion_tokens": 50}}
            ).request_params()["max_completion_tokens"],
            50,
        )

    def test_params_and_public_config_are_independent_copies(self):
        params = {"extra_body": {"enable_thinking": True}}
        value = config(params=params)
        params["extra_body"]["enable_thinking"] = False
        self.assertTrue(value.params["extra_body"]["enable_thinking"])
        exported = value.public_dict()
        exported["params"]["extra_body"]["enable_thinking"] = False
        self.assertTrue(value.params["extra_body"]["enable_thinking"])
        self.assertNotIn("dummy-credential", repr(value))
        self.assertNotIn("api_key", exported)

    def test_semantic_view_drops_nested_evaluation_metadata(self):
        messages = [
            {"role": "user", "content": "Question", "reference_answer": "hidden"},
            {
                "role": "assistant",
                "content": None,
                "correct": True,
                "tool_calls": [
                    {
                        "id": "source-seed-1",
                        "type": "function",
                        "origin": "seed",
                        "function": {
                            "name": "search",
                            "arguments": '{"query":"q"}',
                            "reference_answer": "hidden",
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "source-seed-1",
                "content": "Evidence",
                "is_error": False,
                "metrics": {"correct": True},
            },
        ]
        original = deepcopy(messages)
        wire = semantic_messages(messages, anonymize_call_ids=True)
        self.assertEqual(messages, original)
        self.assertNotIn("hidden", json.dumps(wire))
        self.assertNotIn("origin", json.dumps(wire))
        self.assertEqual(wire[1]["tool_calls"][0]["id"], wire[2]["tool_call_id"])
        self.assertEqual(wire[2]["tool_call_id"], "call_0")


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_uses_semantic_wire_and_numeric_usage_only(self):
        http = HTTP(
            [
                completion(
                    usage={
                        "prompt_tokens": 10,
                        "completion_tokens": 2,
                        "total_tokens": 12,
                        "api_key": "never-log",
                        "prompt_tokens_details": {"cached_tokens": 4, "secret": "never-log"},
                    }
                )
            ]
        )
        model = OpenAIChatModel(config(max_retries=0), client=http)
        messages = [{"role": "user", "content": "Question", "correct": True}]
        result = await model.complete(messages)
        wire = http.requests[0][1]["json"]
        self.assertEqual(wire["messages"], [{"role": "user", "content": "Question"}])
        self.assertEqual(wire["max_tokens"], model.config.max_output_tokens)
        self.assertEqual(result["usage"]["total_tokens"], 12)
        self.assertNotIn("never-log", json.dumps(model.accounting))
        self.assertEqual(
            model.accounting[0]["usage"]["prompt_tokens_details"], {"cached_tokens": 4}
        )

    async def test_chat_retries_transient_status_but_not_authentication(self):
        http = HTTP([Response(429), completion()])
        with patch("grft.llm.asyncio.sleep", new=AsyncMock()):
            result = await OpenAIChatModel(config(max_retries=1), client=http).complete(
                [{"role": "user", "content": "Q"}]
            )
        self.assertEqual(result["content"], "Answer")
        self.assertEqual(len(http.requests), 2)
        http = HTTP([Response(401)])
        model = OpenAIChatModel(config(max_retries=3), client=http)
        with self.assertRaises(ModelError):
            await model.complete([{"role": "user", "content": "Q"}])
        self.assertEqual(len(http.requests), 1)

    async def test_context_rejection_and_mutated_output_budget_do_not_call_http(self):
        http = HTTP([])
        model = OpenAIChatModel(config(context_tokens=100, max_output_tokens=10), client=http)
        with self.assertRaises(ModelContextError):
            await model.complete([{"role": "user", "content": "x" * 1000}])
        model.config.params["max_tokens"] = 1000
        with self.assertRaises(ValueError):
            await model.complete([{"role": "user", "content": "Q"}])
        self.assertEqual(http.requests, [])

    async def test_provider_exception_diagnostic_excludes_credentials(self):
        http = HTTP([OSError("Bearer dummy-credential private endpoint body")])
        model = OpenAIChatModel(config(max_retries=0), client=http)
        with self.assertRaises(ModelError) as raised:
            await model.complete([{"role": "user", "content": "Q"}])
        self.assertNotIn("dummy-credential", str(raised.exception))
        self.assertNotIn("dummy-credential", json.dumps(model.accounting))

    async def test_embeddings_sort_indices_and_reject_invalid_vectors(self):
        valid = {
            "data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}],
            "usage": {"total_tokens": 2},
        }
        http = HTTP([Response(payload=valid)])
        model = OpenAIEmbeddings(
            model="embed",
            base_url="https://api.example.org/v1",
            api_key="dummy",
            client=http,
            max_retries=0,
        )
        self.assertEqual(await model.encode(["a", "b"]), [[1.0, 0.0], [0.0, 1.0]])
        invalid = [
            {"data": [{"index": True, "embedding": [1]}]},
            {"data": [{"index": 0, "embedding": [True]}]},
            {"data": [{"index": 0, "embedding": [math.nan]}]},
            {"data": [{"index": 0, "embedding": [0.0]}]},
            {"data": [{"index": 1, "embedding": [1.0]}]},
        ]
        for payload in invalid:
            with self.subTest(payload=payload):
                model = OpenAIEmbeddings(
                    model="embed",
                    base_url="https://api.example.org/v1",
                    api_key="dummy",
                    client=HTTP([Response(payload=payload)]),
                    max_retries=0,
                )
                with self.assertRaises(ModelError):
                    await model.encode(["a"])

    async def test_empty_embeddings_do_not_create_a_client(self):
        model = OpenAIEmbeddings(
            model="embed", base_url="https://api.example.org/v1", api_key="dummy"
        )
        self.assertEqual(await model.encode([]), [])
        self.assertIsNone(model._client)

    async def test_registry_accepts_immutable_schema_and_arguments(self):
        schema = MappingProxyType(
            {
                "type": "function",
                "function": MappingProxyType(
                    {
                        "name": "echo",
                        "parameters": MappingProxyType(
                            {
                                "type": "object",
                                "properties": MappingProxyType(
                                    {"value": MappingProxyType({"type": "string"})}
                                ),
                                "required": ("value",),
                            }
                        ),
                    }
                ),
            }
        )

        async def echo(value):
            return value

        registry = ToolRegistry()
        registry.register(schema, echo)
        self.assertEqual(
            await registry.execute("echo", MappingProxyType({"value": "text"})), "text"
        )


if __name__ == "__main__":
    unittest.main()
