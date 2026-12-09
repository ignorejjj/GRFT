"""Small chat and embedding adapters with bounded retries and explicit accounting."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .config import ModelConfig, validate_base_url
from .types import thaw


class ModelError(RuntimeError):
    """A provider request failed; messages contain no raw response or credential."""


class ModelContextError(ModelError):
    """A complete request cannot fit within the configured model context."""


def stable_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Conservative portable estimate; inject a tokenizer for exact admission checks."""
    return math.ceil(len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) / 2)


def semantic_messages(
    messages: Sequence[Mapping[str, Any]], *, anonymize_call_ids: bool = False
) -> list[dict[str, Any]]:
    """Copy only chat semantics, excluding arbitrary provenance and evaluation metadata.

    Stored trajectories keep their exact messages. This transport view also
    filters nested tool-call and function metadata. Optional local call IDs
    prevent source identifiers from revealing trajectory provenance to judges.
    """
    allowed = {"role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name"}
    result = [
        {key: thaw(value) for key, value in message.items() if key in allowed}
        for message in messages
    ]
    identifiers: dict[str, str] = {}
    for message in result:
        calls = message.get("tool_calls")
        if calls is None:
            continue
        cleaned = []
        for call in calls:
            function = call.get("function", {})
            item = {key: copy.deepcopy(call[key]) for key in ("id", "type") if key in call}
            item["function"] = {
                key: copy.deepcopy(function[key])
                for key in ("name", "arguments")
                if key in function
            }
            if anonymize_call_ids and "id" in item:
                identifiers.setdefault(item["id"], f"call_{len(identifiers)}")
                item["id"] = identifiers[item["id"]]
            cleaned.append(item)
        message["tool_calls"] = cleaned
    if anonymize_call_ids:
        for message in result:
            if "tool_call_id" in message:
                call_id = message["tool_call_id"]
                identifiers.setdefault(call_id, f"call_{len(identifiers)}")
                message["tool_call_id"] = identifiers[call_id]
    return result


def _usage_counts(value: Any) -> dict[str, Any] | None:
    """Keep known numeric counters; arbitrary provider payloads are not logs."""
    if not isinstance(value, dict):
        return None
    fields = {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "reasoning_tokens",
        "audio_tokens",
        "accepted_prediction_tokens",
        "rejected_prediction_tokens",
    }
    details = {
        "prompt_tokens_details",
        "completion_tokens_details",
        "input_tokens_details",
        "output_tokens_details",
    }
    result = {}
    for key, item in value.items():
        if key in fields and type(item) in {int, float} and math.isfinite(item) and item >= 0:
            result[key] = item
        elif key in details:
            nested = _usage_counts(item)
            if nested is not None:
                result[key] = nested
    return result or None


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            encoding="utf-8",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class OpenAIChatModel:
    """One configured frozen model, usable by both the harness and annotations.

    ``complete`` returns an assistant message with a separate ``usage`` field.
    Each HTTP attempt is counted, including failures and missing usage records.
    """

    def __init__(self, config: ModelConfig, *, client: Any = None) -> None:
        self.config = config
        self._client = client
        self._owns_client = client is None
        self._semaphore = asyncio.Semaphore(config.concurrency)
        self.accounting: list[dict[str, Any]] = []

    def _http(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=self.config.timeout)
        return self._client

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        config = self.config
        wire_messages = semantic_messages(messages)
        estimated = estimate_tokens(wire_messages) + estimate_tokens([{"tools": tools or []}])
        if estimated + config.max_output_tokens > config.context_tokens:
            raise ModelContextError(
                "Complete model input exceeds the configured context; increase the budget"
            )
        params = config.request_params()
        body = {**params, "model": config.model, "messages": wire_messages, "stream": False}
        if tools:
            body["tools"] = copy.deepcopy(tools)
        for attempt in range(config.max_retries + 1):
            event: dict[str, Any] = {"model": config.model, "attempt": attempt + 1, "usage": None}
            status = None
            try:
                async with self._semaphore:
                    response = await asyncio.wait_for(
                        self._http().post(
                            config.base_url.rstrip("/") + "/chat/completions",
                            headers={"Authorization": f"Bearer {config.api_key}"},
                            json=body,
                            timeout=config.timeout,
                        ),
                        config.timeout,
                    )
                status = response.status_code
                event["http_status"] = status
                if not 200 <= status < 300:
                    event["status"] = "http_error"
                    if status not in {408, 409, 425, 429} and status < 500:
                        raise ModelError(f"Model request rejected (HTTP {status})")
                    if attempt == config.max_retries:
                        raise ModelError(f"Model request failed (HTTP {status})")
                else:
                    payload = response.json()
                    event["usage"] = _usage_counts(payload.get("usage"))
                    choice = payload["choices"][0]
                    if choice.get("finish_reason") not in {"stop", "tool_calls", "function_call"}:
                        raise ModelError("Model completion is incomplete or filtered")
                    message = choice["message"]
                    if not isinstance(message, dict) or message.get("role") != "assistant":
                        raise ModelError("Model returned an invalid assistant message")
                    event["status"] = "completed"
                    return {**message, "usage": event["usage"] or {}}
            except ModelError:
                event.setdefault("status", "invalid_completion")
                raise
            except Exception as exc:
                event["status"] = "request_error"
                event["error_type"] = type(exc).__name__
                if attempt == config.max_retries:
                    raise ModelError(f"Model request failed ({type(exc).__name__})") from None
            finally:
                self.accounting.append(event)
            await asyncio.sleep(min(2**attempt, 8))
        raise ModelError("Model request exhausted its retry budget")


class JSONAnnotator:
    """Validated JSON annotations, cached only after successful validation."""

    def __init__(
        self, model: Any, *, cache_dir: Path | str | None = None, validation_retries: int = 1
    ) -> None:
        if type(validation_retries) is not int or validation_retries < 0:
            raise ValueError("validation_retries must be a nonnegative integer")
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.validation_retries = validation_retries

    async def ask(
        self,
        prompt: str,
        packet: dict[str, Any],
        validator: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        config = getattr(self.model, "config", None)
        identity = (
            {"model": config.public_dict(), "endpoint": config.base_url}
            if config
            else {"class": type(self.model).__qualname__}
        )
        key = stable_hash([identity, prompt, packet])
        cache = self.cache_dir / (key + ".json") if self.cache_dir is not None else None
        if cache is not None and cache.exists():
            result = json.loads(cache.read_text(encoding="utf-8"))
            if validator is not None:
                validator(result)
            return result
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
        ]
        for attempt in range(self.validation_retries + 1):
            response = await self.model.complete(messages)
            try:
                result = json.loads(response.get("content") or "")
                if not isinstance(result, dict):
                    raise ValueError("Expected a JSON object")
                if validator is not None:
                    validator(result)
            except (ValueError, KeyError, TypeError):
                if attempt == self.validation_retries:
                    raise ModelError("Annotation failed JSON or evidence validation") from None
                messages = [
                    *messages[:2],
                    {
                        "role": "user",
                        "content": "The response failed schema or evidence validation. Return valid JSON and use only exact supplied evidence; check all required fields.",
                    },
                ]
                continue
            if cache is not None:
                atomic_json(cache, result)
            return result
        raise ModelError("Annotation validation exhausted")


class OpenAIEmbeddings:
    """OpenAI-compatible dense embeddings for matching candidate retrieval."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        client: Any = None,
        batch_size: int = 32,
        max_retries: int = 3,
        timeout: float = 120,
    ) -> None:
        validate_base_url(base_url)
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self._client, self._owns_client = client, client is None
        self.batch_size, self.max_retries = batch_size, max_retries
        self.timeout = timeout
        self.accounting: list[dict[str, Any]] = []
        if (
            not isinstance(model, str)
            or not model.strip()
            or not isinstance(api_key, str)
            or not api_key.strip()
            or type(batch_size) is not int
            or type(max_retries) is not int
            or batch_size < 1
            or max_retries < 0
        ):
            raise ValueError("Embedding model, key and valid batch/retry budgets are required")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Embedding timeout must be positive and finite")

    async def encode(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
            raise TypeError("Embedding inputs must be a list of strings")
        if not texts:
            return []
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=self.timeout)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            for attempt in range(self.max_retries + 1):
                event = {"model": self.model, "attempt": attempt + 1, "usage": None}
                try:
                    response = await asyncio.wait_for(
                        self._client.post(
                            self.base_url + "/embeddings",
                            json={"model": self.model, "input": batch},
                            headers={"Authorization": f"Bearer {self.api_key}"},
                            timeout=self.timeout,
                        ),
                        self.timeout,
                    )
                    event["http_status"] = response.status_code
                    if not 200 <= response.status_code < 300:
                        if (
                            response.status_code not in {408, 409, 425, 429}
                            and response.status_code < 500
                        ):
                            raise ModelError(
                                f"Embedding request rejected (HTTP {response.status_code})"
                            )
                        raise OSError("retryable_embedding_response")
                    payload = response.json()
                    event["usage"] = _usage_counts(payload.get("usage"))
                    data = payload.get("data")
                    if not isinstance(data, list) or any(
                        not isinstance(row, dict) or type(row.get("index")) is not int
                        for row in data
                    ):
                        raise ModelError("Invalid embedding response rows")
                    rows = sorted(data, key=lambda row: row["index"])
                    if [row["index"] for row in rows] != list(range(len(batch))):
                        raise ModelError("Embedding response does not cover the full batch")
                    values = [row["embedding"] for row in rows]
                    if any(
                        not isinstance(vector, list)
                        or not vector
                        or any(type(v) not in {int, float} or not math.isfinite(v) for v in vector)
                        for vector in values
                    ):
                        raise ModelError("Invalid embedding vectors")
                    vectors.extend(values)
                    event["status"] = "completed"
                    break
                except ModelError:
                    event["status"] = "invalid_response"
                    raise
                except Exception as exc:
                    event["status"] = "request_error"
                    if attempt == self.max_retries:
                        raise ModelError(
                            f"Embedding request failed ({type(exc).__name__})"
                        ) from None
                finally:
                    self.accounting.append(event)
                await asyncio.sleep(min(2**attempt, 8))
        if vectors and (len({len(v) for v in vectors}) != 1 or any(not any(v) for v in vectors)):
            raise ModelError("Embeddings must be nonzero and have a common dimension")
        return vectors

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
