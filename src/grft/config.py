"""Explicit configuration for the public pipeline and model adapters."""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

from .evolution import EvolutionConfig


def validate_base_url(value: str) -> None:
    """Reject credentials and request-specific fields in endpoint configuration."""
    try:
        parsed = urlsplit(value)
        valid = (
            isinstance(value, str)
            and parsed.scheme in {"http", "https"}
            and bool(parsed.hostname)
            and not any((parsed.username, parsed.password, parsed.query, parsed.fragment))
        )
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(
            "Use an HTTP(S) base URL without credentials, query parameters, or fragments"
        )


def _positive_integer(value: Any, name: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def _check_params(params: Any, max_output_tokens: int) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise ValueError("Model params must be a JSON object")
    forbidden = {"model", "messages", "tools", "stream", "api_key", "base_url"}
    credentials = {
        "api_key",
        "apikey",
        "api-key",
        "authorization",
        "password",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "headers",
        "extra_headers",
        "default_headers",
    }

    def inspect(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str) or key.lower() in credentials:
                    raise ValueError("Model params cannot contain credentials or HTTP headers")
                inspect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                inspect(item)

    inspect(params)
    try:
        json.dumps(params, allow_nan=False)
    except (TypeError, ValueError):
        raise ValueError("Model params must contain finite JSON values") from None
    extra = params.get("extra_body", {})
    if (
        not isinstance(extra, dict)
        or forbidden.intersection(params)
        or forbidden.intersection(extra)
    ):
        raise ValueError("Model params cannot replace routing, messages, credentials, or tools")
    effective = {**extra, **{key: value for key, value in params.items() if key != "extra_body"}}
    output_fields = {"max_tokens", "max_completion_tokens"}.intersection(effective)
    if len(output_fields) > 1:
        raise ValueError("Use only one output-token parameter")
    for field_name in output_fields:
        value = effective[field_name]
        _positive_integer(value, field_name)
        if value > max_output_tokens:
            raise ValueError("A request output budget cannot exceed max_output_tokens")
    if not output_fields:
        effective["max_tokens"] = max_output_tokens
    if "n" in effective and (type(effective["n"]) is not int or effective["n"] != 1):
        raise ValueError("The chat adapter requires n=1; generate separate trajectories explicitly")
    return copy.deepcopy(effective)


@dataclass(frozen=True)
class ModelConfig:
    """An OpenAI-compatible chat endpoint; credentials never enter saved configs."""

    model: str
    base_url: str
    api_key: str = field(repr=False)
    params: dict[str, Any] = field(default_factory=lambda: {"temperature": 0.7})
    context_tokens: int = 262_144
    max_output_tokens: int = 16_384
    timeout: float = 300.0
    max_retries: int = 3
    concurrency: int = 4

    def __post_init__(self) -> None:
        if (
            not isinstance(self.model, str)
            or not self.model.strip()
            or not isinstance(self.api_key, str)
            or not self.api_key.strip()
        ):
            raise ValueError("A model name, HTTP(S) base URL, and API key are required")
        validate_base_url(self.base_url)
        _positive_integer(self.context_tokens, "context_tokens")
        _positive_integer(self.max_output_tokens, "max_output_tokens")
        _positive_integer(self.max_retries, "max_retries", 0)
        _positive_integer(self.concurrency, "concurrency")
        if self.context_tokens <= self.max_output_tokens:
            raise ValueError("Model context must exceed the reserved output budget")
        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("Invalid model timeout, retries, or concurrency")
        _check_params(self.params, self.max_output_tokens)
        object.__setattr__(self, "params", copy.deepcopy(self.params))

    def request_params(self) -> dict[str, Any]:
        """Return validated parameters, rechecking mutable nested configuration."""
        return _check_params(self.params, self.max_output_tokens)

    @classmethod
    def from_env(cls, prefix: str = "GRFT", fallback: ModelConfig | None = None) -> ModelConfig:
        """Load PREFIX_MODEL, PREFIX_BASE_URL, PREFIX_API_KEY and optional PARAMS_JSON."""

        def value(name: str, default: Any) -> Any:
            return os.environ.get(f"{prefix}_{name}") or default

        return cls(
            model=value("MODEL", fallback.model if fallback else ""),
            base_url=value("BASE_URL", fallback.base_url if fallback else ""),
            api_key=value("API_KEY", fallback.api_key if fallback else ""),
            params=json.loads(
                value(
                    "PARAMS_JSON", json.dumps(fallback.params if fallback else {"temperature": 0.7})
                )
            ),
            context_tokens=int(
                value("CONTEXT_TOKENS", fallback.context_tokens if fallback else 262_144)
            ),
            max_output_tokens=int(
                value("MAX_OUTPUT_TOKENS", fallback.max_output_tokens if fallback else 16_384)
            ),
            timeout=float(value("TIMEOUT", fallback.timeout if fallback else 300)),
            max_retries=int(value("MAX_RETRIES", fallback.max_retries if fallback else 3)),
            concurrency=int(value("CONCURRENCY", fallback.concurrency if fallback else 4)),
        )

    def public_dict(self) -> dict[str, Any]:
        """Record portable model settings without hostnames or credentials."""
        self.request_params()
        return {
            "model": self.model,
            "params": copy.deepcopy(self.params),
            "context_tokens": self.context_tokens,
            "max_output_tokens": self.max_output_tokens,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "concurrency": self.concurrency,
        }


@dataclass(frozen=True)
class GRFTConfig:
    """Paper defaults for two seeds and up to two additional trajectories."""

    initial_trajectories: int = 2
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    max_new_steps: int = 64
    training_context_tokens: int = 131_072
    extraction_chunk_chars: int = 16_000
    extraction_overlap_chars: int = 256
    annotation_concurrency: int = 4
    embedding_top_k: int = 50
    entailment_threshold: float = 0.3976839780807495

    def __post_init__(self) -> None:
        for name in (
            "initial_trajectories",
            "max_new_steps",
            "training_context_tokens",
            "extraction_chunk_chars",
            "annotation_concurrency",
            "embedding_top_k",
        ):
            _positive_integer(getattr(self, name), name)
        _positive_integer(self.extraction_overlap_chars, "extraction_overlap_chars", 0)
        if not isinstance(self.evolution, EvolutionConfig):
            raise ValueError("evolution must be an EvolutionConfig")
        if self.initial_trajectories < 2:
            raise ValueError("G-RFT requires at least two initial trajectories")
        if (
            min(
                self.max_new_steps,
                self.training_context_tokens,
                self.annotation_concurrency,
                self.embedding_top_k,
            )
            < 1
        ):
            raise ValueError("Budgets and concurrency must be positive")
        if not 0 <= self.extraction_overlap_chars < self.extraction_chunk_chars:
            raise ValueError("Extraction overlap must be smaller than its chunk")
        if (
            isinstance(self.entailment_threshold, bool)
            or not isinstance(self.entailment_threshold, (int, float))
            or not math.isfinite(self.entailment_threshold)
            or not 0 <= self.entailment_threshold <= 1
        ):
            raise ValueError("Entailment threshold must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> GRFTConfig:
        data = dict(value)
        data["evolution"] = EvolutionConfig(**data.get("evolution", {}))
        return cls(**data)
