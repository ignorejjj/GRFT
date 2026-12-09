"""Offline checks for tool grouping, exact prefixes, and honest failures."""

import asyncio
import json
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock, patch

from grft.harness import AgentBudgetExceeded, ModelCallError, ModelResponseError, SearchAgent
from grft.llm import semantic_messages
from grft.tools import PythonTool, SearchTool, ToolError, ToolRegistry, VisitTool


def action(*calls):
    return {
        "role": "assistant",
        "content": None,
        "reasoning_content": "Choose evidence sources.",
        "tool_calls": [
            {"id": identity, "type": "function", "function": {"name": name, "arguments": arguments}}
            for identity, name, arguments in calls
        ],
    }


class FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def complete(self, messages, tools=None):
        self.requests.append((deepcopy(messages), deepcopy(tools)))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return deepcopy(response)


class FakeResponse:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self.payload, self.text = status, payload, text

    def json(self):
        return self.payload


class FakeHTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def request(self, method, url, **kwargs):
        self.requests.append((method, url, deepcopy(kwargs)))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_prefix_and_grouped_calls(self):
        registry = ToolRegistry()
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
            return {"result": query}

        registry.register(schema, lookup)
        prefix = [
            {"role": "system", "content": "Use evidence."},
            {"role": "developer", "content": "Cite sources."},
            {"role": "user", "content": "Compare two sources."},
            action(("prior", "lookup", '{"query":"earlier"}')),
            {
                "role": "tool",
                "tool_call_id": "prior",
                "content": "Earlier evidence.",
                "is_error": False,
            },
        ]
        original = deepcopy(prefix)
        first = action(("a", "lookup", '{"query":"first"}'), ("b", "lookup", '{"query":"second"}'))
        first["usage"] = {"prompt_tokens": 12, "completion_tokens": 4}
        model = FakeModel(
            [
                first,
                {
                    "role": "assistant",
                    "content": "Both sources agree.",
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                },
            ]
        )
        agent = SearchAgent(model, registry)
        result = await agent.continue_from(prefix, "continued")
        messages = result.to_messages()
        self.assertEqual(prefix, original)
        self.assertEqual(messages[: len(prefix)], original)
        self.assertEqual(model.requests[0][0], semantic_messages(original))
        self.assertEqual(len(result.turns), 3)
        self.assertEqual(len(result.turns[1].tool_messages), 2)
        self.assertEqual(messages[len(prefix)]["reasoning_content"], "Choose evidence sources.")
        self.assertNotIn("usage", messages[len(prefix)])
        self.assertEqual(agent.last_usage, {"prompt_tokens": 32, "completion_tokens": 9})

    async def test_schema_errors_are_tool_observations(self):
        http = FakeHTTP([])
        registry = ToolRegistry([SearchTool("test-key", client=http)])
        model = FakeModel(
            [
                action(("bad", "search", '{"query":7}')),
                {"role": "assistant", "content": "The search call failed validation."},
            ]
        )
        result = await SearchAgent(model, registry).run("Find a source.")
        error = result.to_messages()[3]
        self.assertTrue(error["is_error"])
        self.assertEqual(json.loads(error["content"])["error"]["code"], "invalid_arguments")
        self.assertEqual(http.requests, [])

    async def test_step_limit_does_not_fabricate_a_final_answer(self):
        model = FakeModel([action(("a", "missing", "{}"))])
        agent = SearchAgent(model, max_steps=1)
        with self.assertRaises(AgentBudgetExceeded) as raised:
            await agent.run("Find evidence.")
        self.assertEqual(raised.exception.reason, "step_limit")
        self.assertEqual(raised.exception.messages[-1]["role"], "tool")
        self.assertEqual(len(model.requests), 1)

    async def test_context_limit_preserves_prefix_without_a_request(self):
        model = FakeModel([])
        prefix = [{"role": "user", "content": "long " * 500}]
        with self.assertRaises(AgentBudgetExceeded) as raised:
            await SearchAgent(model, max_context_tokens=50, reserve_output_tokens=10).continue_from(
                prefix, "limited"
            )
        self.assertEqual(raised.exception.reason, "context_limit")
        self.assertEqual(raised.exception.messages, prefix)
        self.assertEqual(model.requests, [])

    async def test_provider_failures_have_sanitized_diagnostics(self):
        model = FakeModel(
            [OSError("Authorization: Bearer secret-value https://private.invalid/endpoint")]
        )
        with self.assertRaises(ModelCallError) as raised:
            await SearchAgent(model, max_retries=0).run("Find evidence.")
        self.assertNotIn("secret-value", str(raised.exception))
        self.assertNotIn("private.invalid", str(raised.exception))
        self.assertEqual(len(raised.exception.messages), 2)

    async def test_invalid_model_call_ids_and_json_fail_before_execution(self):
        malformed = [
            action(("same", "search", "{}"), ("same", "search", "{}")),
            action(("a", "search", "{broken}")),
            {"role": "assistant", "content": "Incomplete", "finish_reason": "length"},
        ]
        for response in malformed:
            with self.subTest(response=response):
                with self.assertRaises(ModelResponseError) as raised:
                    await SearchAgent(FakeModel([response])).run("Question")
                self.assertEqual(len(raised.exception.messages), 2)

    async def test_tool_timeout_is_local_and_can_be_recovered(self):
        class SlowTool:
            schema = {
                "type": "function",
                "function": {"name": "slow", "parameters": {"type": "object", "properties": {}}},
            }

            async def __call__(self):
                await asyncio.sleep(1)

        model = FakeModel(
            [
                action(("a", "slow", "{}")),
                {"role": "assistant", "content": "The tool timed out; evidence is unavailable."},
            ]
        )
        result = await SearchAgent(model, [SlowTool()], tool_timeout=0.01).run("Question")
        self.assertEqual(json.loads(result.to_messages()[3]["content"])["error"]["code"], "timeout")

    async def test_network_tools_accept_injected_http_clients(self):
        search_http = FakeHTTP(
            [
                FakeResponse(
                    payload={"organic": [{"title": "Example", "link": "https://example.org"}]}
                )
            ]
        )
        search = SearchTool(
            "example-key", endpoint="https://search.example.org/query", client=search_http
        )
        result = await search(query="query")
        self.assertEqual(result["organic"][0]["title"], "Example")
        self.assertEqual(search_http.requests[0][2]["json"], {"q": "query"})
        visitor_http = FakeHTTP([FakeResponse(text="evidence " * 10)])
        visitor = VisitTool(client=visitor_http, max_content_chars=20)
        page = await visitor(url="https://example.org", goal="Find evidence")
        self.assertTrue(page["truncated"])
        self.assertEqual(len(page["content"]), 20)

    async def test_visit_summary_failure_keeps_evidence(self):
        visitor = VisitTool(
            client=FakeHTTP([FakeResponse(text="Source evidence.")]),
            summarizer=FakeModel([OSError("private diagnostic")]),
        )
        page = await visitor("https://example.org", "Find evidence")
        self.assertEqual(page["content"], "Source evidence.")
        self.assertIn("summary_error", page)
        self.assertNotIn("private diagnostic", str(page))

    async def test_network_attempt_accounting_contains_no_request_data(self):
        http = FakeHTTP([FakeResponse(status=503), FakeResponse(payload={"organic": []})])
        tool = SearchTool("dummy-credential", client=http, max_retries=1)
        with patch("grft.tools.asyncio.sleep", new=AsyncMock()):
            await tool("private query")
        self.assertEqual(
            tool.accounting,
            [
                {"attempt": 1, "status": "http_error", "http_status": 503},
                {"attempt": 2, "status": "completed", "http_status": 200},
            ],
        )
        self.assertNotIn("private query", str(tool.accounting))
        self.assertNotIn("dummy-credential", str(tool.accounting))

    async def test_registry_schema_enforces_extra_arguments(self):
        registry = ToolRegistry([SearchTool("example-key", client=FakeHTTP([]))])
        with self.assertRaises(ToolError):
            registry.validate_call("search", {"query": "q", "unexpected": True})
        with self.assertRaises(ToolError):
            registry.validate_call("search", {})
        registry.validate_call("search", {"query": "q"})

    async def test_python_requires_opt_in_and_bounds_execution(self):
        with self.assertRaises(ValueError):
            PythonTool()
        tool = PythonTool(allow_execution=True, timeout=2, max_output_bytes=10)
        result = await tool("print('x' * 100)")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["output"], "x" * 10)
        self.assertTrue(result["output_truncated"])
        with self.assertRaises(ToolError) as raised:
            await PythonTool(allow_execution=True, timeout=0.05)("while True: pass")
        self.assertEqual(raised.exception.code, "timeout")


if __name__ == "__main__":
    unittest.main()
