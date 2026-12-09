"""Bounded trajectory evolution with replaceable annotation and generation."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence

from .graph import Candidate, CandidateRegistry, InformationGraph
from .selection import CandidateScore, choose_location, choose_parent, score_candidate
from .types import SourcePosition, Trajectory, ValidationError, digest, estimate_tokens


class EvolutionBackend(Protocol):
    """Model-dependent operations; the engine owns scheduling and accounting."""

    async def build_graph(
        self, question: str, trajectories: Sequence[Trajectory]
    ) -> InformationGraph:
        """Label correctness, extract quoted facts, and group equivalent statements."""
        ...

    async def continue_trajectory(
        self, question: str, parent: Trajectory, cut: int, trajectory_id: str
    ) -> Trajectory:
        """Generate a terminal suffix while retaining the exact parent prefix."""
        ...

    async def incorporate(
        self, question: str, graph: InformationGraph, child: Trajectory
    ) -> InformationGraph:
        """Label and incorporate a child without rewriting existing evidence."""
        ...

    async def classify_actions(
        self,
        question: str,
        graph: InformationGraph,
        candidate: Candidate,
        samples: Sequence[SourcePosition],
    ) -> Mapping[SourcePosition, str]:
        """Partition whole-turn requests using question and pre-tool context only."""
        ...


@dataclass(frozen=True)
class EvolutionConfig:
    target_trajectories: int = 2
    max_attempts: int = 20
    lambda_correctness: float = 0.5
    selection_threshold: float = 1e-6
    max_prefix_tokens: int | None = None
    fallback: str = "coverage"
    allow_root_fallback: bool = False

    def __post_init__(self) -> None:
        for name in ("target_trajectories", "max_attempts"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValidationError(f"{name} must be a nonnegative integer")
        if (
            isinstance(self.lambda_correctness, bool)
            or not isinstance(self.lambda_correctness, (int, float))
            or not 0 <= self.lambda_correctness <= 1
        ):
            raise ValidationError("lambda_correctness must lie in [0, 1]")
        if (
            isinstance(self.selection_threshold, bool)
            or not isinstance(self.selection_threshold, (int, float))
            or not math.isfinite(self.selection_threshold)
            or self.selection_threshold < 0
        ):
            raise ValidationError("selection_threshold must be finite and nonnegative")
        if self.max_prefix_tokens is not None and (
            isinstance(self.max_prefix_tokens, bool)
            or not isinstance(self.max_prefix_tokens, int)
            or self.max_prefix_tokens <= 0
        ):
            raise ValidationError("max_prefix_tokens must be a positive integer or null")
        if self.fallback not in {"none", "coverage"}:
            raise ValidationError("fallback must be none or coverage")
        if not isinstance(self.allow_root_fallback, bool):
            raise ValidationError("allow_root_fallback must be a boolean")


@dataclass(frozen=True)
class EvolutionAttempt:
    index: int
    candidate_id: str | None
    parent: SourcePosition
    trajectory_id: str
    selection_mode: str
    status: str
    stage: str
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "candidate_id": self.candidate_id,
            "parent": self.parent.to_dict(),
            "trajectory_id": self.trajectory_id,
            "selection_mode": self.selection_mode,
            "status": self.status,
            "stage": self.stage,
            "error_type": self.error_type,
        }


@dataclass(frozen=True)
class EvolutionResult:
    graph: InformationGraph
    generated: tuple[Trajectory, ...]
    attempts: tuple[EvolutionAttempt, ...]
    retired: tuple[str, ...]
    attempted_prefixes: tuple[str, ...]
    stop_reason: str
    scores: tuple[CandidateScore, ...] = ()
    annotation_errors: tuple[Mapping[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph": self.graph.to_dict(),
            "generated": [trajectory.to_dict() for trajectory in self.generated],
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "retired": list(self.retired),
            "attempted_prefixes": list(self.attempted_prefixes),
            "stop_reason": self.stop_reason,
            "scores": [score.to_dict() for score in self.scores],
            "annotation_errors": [dict(error) for error in self.annotation_errors],
        }


EventCallback = Callable[[Mapping[str, Any]], Awaitable[None] | None]


def _validate_incorporation(
    before: InformationGraph, after: InformationGraph, child: Trajectory
) -> None:
    if not isinstance(after, InformationGraph):
        raise ValidationError("Backend incorporation must return an InformationGraph")
    old_ids = {trajectory.id for trajectory in before.trajectories}
    if {trajectory.id for trajectory in after.trajectories} != old_ids | {child.id}:
        raise ValidationError("Incorporation must add exactly the generated child")
    for trajectory in before.trajectories:
        if digest(after.trajectory(trajectory.id).to_dict()) != digest(trajectory.to_dict()):
            raise ValidationError("Incorporation cannot rewrite existing trajectories")
    incorporated = after.trajectory(child.id)
    expected = child.to_dict()
    actual = incorporated.to_dict()
    expected.pop("correct")
    actual.pop("correct")
    if digest(actual) != digest(expected) or incorporated.correct is None:
        raise ValidationError(
            "The incorporated child must preserve messages and have a correctness label"
        )
    if child.correct is not None and incorporated.correct != child.correct:
        raise ValidationError("Incorporation cannot rewrite an existing correctness label")
    old_observations = {observation.id: observation for observation in before.observations}
    new_observations = {observation.id: observation for observation in after.observations}
    for identifier, observation in old_observations.items():
        if new_observations.get(identifier) != observation:
            raise ValidationError("Incorporation must preserve every existing observation")
    for group in before.canonical_groups:
        if len({after.node_for(identifier) for identifier in group}) != 1:
            raise ValidationError("Incorporation cannot split an established semantic fact")
    for observation in after.observations:
        if observation.id not in old_observations and observation.trajectory_id != child.id:
            raise ValidationError("New evidence must belong to the generated child")


class EvolutionEngine:
    """Generate bounded continuations and incorporate useful failed-answer evidence.

    An attempted prefix is consumed before calling the generator. A location
    retires only after graph incorporation with complete parent/child coverage.
    No generation path can silently restart from the root in continuation mode.
    """

    def __init__(self, backend: EvolutionBackend, config: EvolutionConfig | None = None) -> None:
        self.backend = backend
        self.config = config or EvolutionConfig()

    async def _emit(self, callback: EventCallback | None, event: Mapping[str, Any]) -> None:
        if callback is not None:
            result = callback(event)
            if inspect.isawaitable(result):
                await result

    def _fallback(
        self, graph: InformationGraph, attempted: set[str]
    ) -> tuple[SourcePosition, str] | None:
        if self.config.fallback == "none":
            return None
        repair: list[SourcePosition] = []
        coverage: list[SourcePosition] = []
        for trajectory in graph.trajectories:
            if trajectory.id not in graph.complete_trajectories:
                continue
            error_turns = {
                turn
                for turn, _, observation in graph.events(trajectory.id)
                if observation.kind == "execution_error"
            }
            for turn in trajectory.turns[max(1, trajectory.fresh_start) :]:
                if not turn.uses_tools:
                    continue
                position = SourcePosition(trajectory.id, turn.index)
                if trajectory.prefix_hash(turn.index) in attempted:
                    continue
                if (
                    self.config.max_prefix_tokens is not None
                    and estimate_tokens(trajectory.prefix(turn.index))
                    > self.config.max_prefix_tokens
                ):
                    continue
                if graph.known_facts(trajectory.id, turn.index):
                    coverage.append(position)
                    if trajectory.correct is False and turn.index in error_turns:
                        repair.append(position)
        choices = repair or coverage
        if choices:
            candidate = Candidate("fallback", (), tuple(choices))
            position = choose_parent(graph, candidate, attempted, self.config.max_prefix_tokens)
            if position is not None:
                return position, "repair_fallback" if repair else "coverage_fallback"
        if self.config.allow_root_fallback:
            roots = [
                SourcePosition(trajectory.id, 0)
                for trajectory in graph.trajectories
                if trajectory.parent_id is None and trajectory.prefix_hash(0) not in attempted
            ]
            candidate = Candidate("root", (), tuple(roots))
            position = choose_parent(graph, candidate, attempted, self.config.max_prefix_tokens)
            if position is not None:
                return position, "root_fallback"
        return None

    async def run(
        self, question: str, initial: Sequence[Trajectory], *, on_event: EventCallback | None = None
    ) -> EvolutionResult:
        if not isinstance(question, str) or not question.strip():
            raise ValidationError("Evolution requires a nonempty question")
        seeds = tuple(initial)
        if not seeds or any(not isinstance(trajectory, Trajectory) for trajectory in seeds):
            raise ValidationError("Evolution requires initial Trajectory records")
        if any(trajectory.parent_id is not None for trajectory in seeds):
            raise ValidationError("Initial trajectories must be independent seeds")
        graph = await self.backend.build_graph(question, seeds)
        if not isinstance(graph, InformationGraph):
            raise ValidationError("build_graph must return an InformationGraph")
        if {trajectory.id for trajectory in graph.trajectories} != {
            trajectory.id for trajectory in seeds
        }:
            raise ValidationError("The initial graph must contain exactly the supplied seeds")
        for seed in seeds:
            labeled = graph.trajectory(seed.id)
            if digest(labeled.messages) != digest(seed.messages) or labeled.parent_id is not None:
                raise ValidationError("Graph construction cannot rewrite initial interactions")
            if labeled.correct is None or (
                seed.correct is not None and labeled.correct != seed.correct
            ):
                raise ValidationError("Initial correctness must be labeled consistently")
        registry = CandidateRegistry()
        generated: list[Trajectory] = []
        attempts: list[EvolutionAttempt] = []
        attempted: set[str] = set()
        classification_cache: dict[tuple[SourcePosition, ...], Mapping[SourcePosition, str]] = {}
        annotation_errors: list[Mapping[str, str]] = []
        last_scores: tuple[CandidateScore, ...] = ()
        stop_reason = "eligible_prefixes_exhausted"
        await self._emit(on_event, {"event": "graph_initialized", "graph": graph.to_dict()})
        while True:
            if len(generated) >= self.config.target_trajectories:
                stop_reason = "target_reached"
                break
            if len(attempts) >= self.config.max_attempts:
                stop_reason = "attempt_limit_reached"
                break
            candidates = registry.refresh(graph)
            scores: list[CandidateScore] = []
            unresolved = False
            incomplete = False
            for candidate in candidates:
                if not all(
                    position.trajectory_id in graph.complete_trajectories
                    for position in candidate.source_positions
                ):
                    incomplete = True
                    continue
                if (
                    choose_parent(graph, candidate, attempted, self.config.max_prefix_tokens)
                    is None
                ):
                    continue
                try:
                    classes = classification_cache.get(candidate.source_positions)
                    if classes is None:
                        classes = await self.backend.classify_actions(
                            question, graph, candidate, candidate.source_positions
                        )
                    score = score_candidate(
                        graph, candidate, classes, self.config.lambda_correctness
                    )
                    classification_cache[candidate.source_positions] = classes
                    scores.append(score)
                except Exception as exc:
                    unresolved = True
                    error = {"candidate_id": candidate.id, "error_type": type(exc).__name__}
                    annotation_errors.append(error)
                    await self._emit(on_event, {"event": "action_annotation_failed", **error})
            last_scores = tuple(scores)
            choice = choose_location(scores, self.config.selection_threshold)
            candidate_id: str | None = None
            if choice is not None:
                position = choose_parent(
                    graph, choice.candidate, attempted, self.config.max_prefix_tokens
                )
                candidate_id = choice.candidate.id
                mode = (
                    "equal_return_probe"
                    if choice.weighted_entropy < self.config.selection_threshold
                    else "weighted_entropy"
                )
            else:
                fallback = self._fallback(graph, attempted) if not generated else None
                if fallback is None:
                    stop_reason = (
                        "action_annotation_failed"
                        if unresolved
                        else (
                            "observation_coverage_incomplete"
                            if incomplete
                            else "eligible_prefixes_exhausted"
                        )
                    )
                    break
                position, mode = fallback
                linked = [
                    candidate.id
                    for candidate in candidates
                    if position in candidate.source_positions
                ]
                if linked:
                    candidate_id = min(linked)
            if position is None:
                raise ValidationError("Selected location has no usable parent")
            parent = graph.trajectory(position.trajectory_id)
            attempted.add(parent.prefix_hash(position.turn))
            attempt_index = len(attempts) + 1
            child_id = f"continuation_{attempt_index:04d}"
            existing_ids = {trajectory.id for trajectory in graph.trajectories}
            while child_id in existing_ids:
                child_id = "new_" + child_id
            stage = "generation"
            await self._emit(
                on_event,
                {
                    "event": "attempt_started",
                    "index": attempt_index,
                    "candidate_id": candidate_id,
                    "parent": position.to_dict(),
                    "trajectory_id": child_id,
                    "selection_mode": mode,
                },
            )
            try:
                child = await self.backend.continue_trajectory(
                    question, parent, position.turn, child_id
                )
                if not isinstance(child, Trajectory) or child.id != child_id:
                    raise ValidationError(
                        "Generator must return the requested validated trajectory ID"
                    )
                child.validate_parent(parent)
                if child.parent_cut != position.turn:
                    raise ValidationError("Generated continuation changed its selected cut")
                stage = "incorporation"
                updated = await self.backend.incorporate(question, graph, child)
                _validate_incorporation(graph, updated, child)
                graph = updated
                incorporated = graph.trajectory(child.id)
                generated.append(incorporated)
                if (
                    candidate_id is not None
                    and parent.id in graph.complete_trajectories
                    and child.id in graph.complete_trajectories
                ):
                    registry.retire(candidate_id)
                attempt = EvolutionAttempt(
                    attempt_index, candidate_id, position, child_id, mode, "incorporated", stage
                )
            except Exception as exc:
                attempt = EvolutionAttempt(
                    attempt_index,
                    candidate_id,
                    position,
                    child_id,
                    mode,
                    "failed",
                    stage,
                    type(exc).__name__,
                )
            attempts.append(attempt)
            await self._emit(
                on_event,
                {
                    "event": "attempt_finished",
                    "attempt": attempt.to_dict(),
                    "graph": graph.to_dict(),
                },
            )
        # Register newly exposed locations even when the successful attempt met L.
        registry.refresh(graph)
        result = EvolutionResult(
            graph,
            tuple(generated),
            tuple(attempts),
            tuple(sorted(registry.retired)),
            tuple(sorted(attempted)),
            stop_reason,
            last_scores,
            tuple(annotation_errors),
        )
        await self._emit(
            on_event,
            {
                "event": "evolution_finished",
                "stop_reason": stop_reason,
                "attempt_count": len(attempts),
                "generated_count": len(generated),
            },
        )
        return result
