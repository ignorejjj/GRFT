"""Validated, immutable interaction records used by the synthesis pipeline."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence


class ValidationError(ValueError):
    """An input record violates the interaction or evidence contract."""


def thaw(value: Any) -> Any:
    """Return ordinary JSON containers from an immutable record."""
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [thaw(item) for item in value]
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValidationError("JSON object keys must be strings")
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValidationError("Messages must contain finite JSON values")


def digest(value: Any) -> str:
    encoded = json.dumps(thaw(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def estimate_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """A deterministic length estimate for tie-breaking, not a context guarantee."""
    encoded = json.dumps(thaw(messages), ensure_ascii=False, separators=(",", ":"))
    return math.ceil(len(encoded.encode("utf-8")) / 2)


@dataclass(frozen=True, order=True)
class SourcePosition:
    trajectory_id: str
    turn: int

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory_id, str) or not self.trajectory_id.strip():
            raise ValidationError("A source position needs a trajectory ID")
        if isinstance(self.turn, bool) or not isinstance(self.turn, int) or self.turn < 0:
            raise ValidationError("A source turn must be a nonnegative integer")

    @property
    def id(self) -> str:
        return f"{self.trajectory_id}:{self.turn}"

    def to_dict(self) -> dict[str, Any]:
        return {"trajectory_id": self.trajectory_id, "turn": self.turn}


@dataclass(frozen=True)
class Turn:
    """One complete assistant action and all of its tool feedback."""

    index: int
    message_start: int
    message_end: int
    action: Mapping[str, Any]
    tool_messages: tuple[Mapping[str, Any], ...]

    @property
    def uses_tools(self) -> bool:
        return bool(self.action.get("tool_calls"))


def _turns(messages: tuple[Mapping[str, Any], ...]) -> tuple[Turn, ...]:
    if not messages:
        raise ValidationError("A trajectory cannot be empty")
    starts: list[int] = []
    seen_assistant = False
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValidationError("Every message must be a JSON object")
        role = message.get("role")
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            raise ValidationError("Unsupported message role")
        if role == "assistant":
            starts.append(index)
            seen_assistant = True
        elif role == "tool":
            if not seen_assistant:
                raise ValidationError("Tool feedback cannot precede an assistant action")
        elif seen_assistant:
            raise ValidationError("A trajectory cannot change its task after generation starts")
    if not starts or starts[0] == 0:
        raise ValidationError("A trajectory needs task messages before its first action")
    if not any(message.get("role") == "user" for message in messages[: starts[0]]):
        raise ValidationError("A trajectory needs a user task")
    result: list[Turn] = []
    used_call_ids: set[str] = set()
    for turn, start in enumerate(starts):
        end = starts[turn + 1] if turn + 1 < len(starts) else len(messages)
        action = messages[start]
        calls = action.get("tool_calls") or ()
        if not isinstance(calls, (tuple, list)):
            raise ValidationError("tool_calls must be a list")
        ids: list[str] = []
        for call in calls:
            if not isinstance(call, Mapping):
                raise ValidationError("Every tool call must be an object")
            call_id = call.get("id")
            function = call.get("function")
            if not isinstance(call_id, str) or not call_id or call_id in used_call_ids:
                raise ValidationError("Tool call IDs must be nonempty and unique")
            if (
                not isinstance(function, Mapping)
                or not isinstance(function.get("name"), str)
                or not function["name"].strip()
            ):
                raise ValidationError("Every tool call needs a function name")
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                raise ValidationError("Function arguments must be a JSON string")
            try:
                decoded = json.loads(arguments)
            except (ValueError, TypeError) as exc:
                raise ValidationError("Function arguments must contain valid JSON") from exc
            if not isinstance(decoded, dict):
                raise ValidationError("Function arguments must encode an object")
            ids.append(call_id)
            used_call_ids.add(call_id)
        feedback = tuple(messages[start + 1 : end])
        if any(message.get("role") != "tool" for message in feedback):
            raise ValidationError("Only matching tool feedback may follow an action")
        returned = [message.get("tool_call_id") for message in feedback]
        if any(not isinstance(call_id, str) or not call_id for call_id in returned):
            raise ValidationError("Tool feedback needs a nonempty tool_call_id")
        if any(not isinstance(message.get("content"), str) for message in feedback):
            raise ValidationError("Tool feedback content must be text")
        if len(returned) != len(ids) or set(returned) != set(ids):
            raise ValidationError("Every tool call needs exactly one matching result")
        if not calls and turn != len(starts) - 1:
            raise ValidationError("A final answer must be the last action")
        if not calls and (
            not isinstance(action.get("content"), str) or not action["content"].strip()
        ):
            raise ValidationError("A final answer needs text content")
        result.append(Turn(turn, start, end, action, feedback))
    if result[-1].uses_tools:
        raise ValidationError("A complete trajectory must end with an assistant answer")
    return tuple(result)


@dataclass(frozen=True)
class Trajectory:
    """A complete interaction with optional exact-prefix continuation provenance.

    ``parent_cut`` counts assistant turns. It identifies the action that was
    replaced, so turns strictly before the cut are inherited from the parent.
    """

    id: str
    messages: Sequence[Mapping[str, Any]]
    correct: bool | None = None
    parent_id: str | None = None
    parent_cut: int | None = None
    turns: tuple[Turn, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValidationError("A trajectory needs a nonempty ID")
        if self.correct is not None and not isinstance(self.correct, bool):
            raise ValidationError("correct must be true, false, or null")
        if (self.parent_id is None) != (self.parent_cut is None):
            raise ValidationError("parent_id and parent_cut must be supplied together")
        if self.parent_id is not None:
            if (
                not isinstance(self.parent_id, str)
                or not self.parent_id
                or self.parent_id == self.id
            ):
                raise ValidationError("A parent must have a distinct nonempty trajectory ID")
            if (
                isinstance(self.parent_cut, bool)
                or not isinstance(self.parent_cut, int)
                or self.parent_cut < 0
            ):
                raise ValidationError("parent_cut must be a nonnegative assistant-turn index")
        immutable = _freeze(self.messages)
        if not isinstance(immutable, tuple):
            raise ValidationError("messages must be a sequence of objects")
        turns = _turns(immutable)
        if self.parent_cut is not None and self.parent_cut >= len(turns):
            raise ValidationError("The child must include a new action at its parent cut")
        object.__setattr__(self, "messages", immutable)
        object.__setattr__(self, "turns", turns)

    @property
    def fresh_start(self) -> int:
        return self.parent_cut if self.parent_cut is not None else 0

    def prefix(self, cut: int) -> list[dict[str, Any]]:
        if isinstance(cut, bool) or not isinstance(cut, int) or not 0 <= cut < len(self.turns):
            raise ValidationError("cut must identify an existing assistant turn")
        return thaw(self.messages[: self.turns[cut].message_start])

    def prefix_hash(self, cut: int) -> str:
        return digest(self.prefix(cut))

    def validate_parent(self, parent: Trajectory) -> None:
        if self.parent_id != parent.id or self.parent_cut is None:
            raise ValidationError("Continuation provenance does not name the selected parent")
        if self.prefix_hash(self.parent_cut) != parent.prefix_hash(self.parent_cut):
            raise ValidationError("A continuation must preserve the complete parent prefix exactly")

    def to_messages(self) -> list[dict[str, Any]]:
        return thaw(self.messages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "messages": self.to_messages(),
            "correct": self.correct,
            "parent_id": self.parent_id,
            "parent_cut": self.parent_cut,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Trajectory:
        return cls(
            id=value["id"],
            messages=value["messages"],
            correct=value.get("correct"),
            parent_id=value.get("parent_id"),
            parent_cut=value.get("parent_cut"),
        )


@dataclass(frozen=True)
class Observation:
    """One quoted statement acquired from tool feedback at an assistant turn."""

    id: str
    trajectory_id: str
    turn: int
    statement: str
    quote: str
    source_url: str | None = None
    relevant: bool = True
    support: str = "direct"
    tool_call_id: str | None = None
    kind: str = "fact"

    def __post_init__(self) -> None:
        SourcePosition(self.trajectory_id, self.turn)
        for name in ("id", "statement", "quote"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValidationError(f"Observation {name} must be nonempty text")
        if not isinstance(self.relevant, bool):
            raise ValidationError("Observation relevant must be a boolean")
        if self.support not in {"direct", "inferred"}:
            raise ValidationError("Observation support must be direct or inferred")
        if self.kind not in {"fact", "execution_error"}:
            raise ValidationError("Observation kind must be fact or execution_error")
        for name in ("source_url", "tool_call_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValidationError(f"Observation {name} must be nonempty text or null")

    @property
    def identity(self) -> str:
        return digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Observation:
        return cls(**dict(value))
