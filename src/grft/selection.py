"""Continuation returns, advantage-weighted action entropy, and parent choice."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .graph import Candidate, InformationGraph
from .types import SourcePosition, ValidationError, estimate_tokens


@dataclass(frozen=True)
class ContinuationReturn:
    total: float
    correctness: int
    information_gain: float
    new_facts: int
    remaining_facts: int
    prefix_repeats: int
    execution_errors: int


def continuation_return(
    graph: InformationGraph,
    position: SourcePosition,
    lambda_correctness: float = 0.5,
) -> ContinuationReturn:
    """Equation (4): new relevant coverage, with suffix repeat/error penalties.

    Duplicate quote variants count once per canonical fact and tool turn. An
    observation is a repeat only when that fact was known before this cut;
    repeating a fact first acquired in the suffix is not a prefix repeat.
    """
    if (
        not isinstance(lambda_correctness, (float, int))
        or isinstance(lambda_correctness, bool)
        or not 0 <= lambda_correctness <= 1
    ):
        raise ValidationError("lambda_correctness must lie in [0, 1]")
    trajectory = graph.trajectory(position.trajectory_id)
    if position.turn >= len(trajectory.turns):
        raise ValidationError("Return cut is outside its trajectory")
    if trajectory.correct is None:
        raise ValidationError("Correctness must be labeled before computing returns")
    reference = graph.reference_facts
    known = graph.known_facts(trajectory.id, position.turn)
    acquired = graph.full_facts(trajectory.id)
    new = len((acquired - known) & reference)
    remaining = len(reference - known)
    repeat_events: set[tuple[int, str]] = set()
    error_events: set[str] = set()
    for turn, node_id, observation in graph.events(trajectory.id):
        if turn < position.turn:
            continue
        if observation.kind == "execution_error":
            # Extraction assigns one deterministic ID to each failed result part.
            # A batched visit can contain several failures in one tool call.
            error_events.add(observation.id)
        elif node_id in known and node_id in reference:
            repeat_events.add((turn, node_id))
    gain = new / max(1, remaining + len(repeat_events) + len(error_events))
    correctness = int(trajectory.correct)
    total = lambda_correctness * correctness + (1 - lambda_correctness) * gain
    return ContinuationReturn(
        total, correctness, gain, new, remaining, len(repeat_events), len(error_events)
    )


@dataclass(frozen=True)
class ActionClassScore:
    label: str
    count: int
    probability: float
    mean_return: float
    advantage: float


@dataclass(frozen=True)
class CandidateScore:
    candidate: Candidate
    samples: tuple[SourcePosition, ...]
    returns: tuple[float, ...]
    classes: tuple[ActionClassScore, ...]
    baseline: float
    entropy: float
    weighted_entropy: float
    equal_returns: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate.to_dict(),
            "samples": [position.to_dict() for position in self.samples],
            "returns": list(self.returns),
            "baseline": self.baseline,
            "entropy": self.entropy,
            "weighted_entropy": self.weighted_entropy,
            "equal_returns": self.equal_returns,
            "classes": [vars(item) for item in self.classes],
        }


def score_candidate(
    graph: InformationGraph,
    candidate: Candidate,
    classes: Mapping[SourcePosition, str],
    lambda_correctness: float = 0.5,
) -> CandidateScore:
    """Score a complete semantic partition of whole-turn tool actions."""
    samples = candidate.source_positions
    if len(samples) < 2 or len(set(samples)) != len(samples):
        raise ValidationError("A candidate needs at least two unique action samples")
    if len({position.trajectory_id for position in samples}) != len(samples):
        raise ValidationError("Each trajectory contributes at most one action sample per location")
    if set(classes) != set(samples):
        raise ValidationError("Action classes must cover every sample exactly once")
    if any(not isinstance(label, str) or not label.strip() for label in classes.values()):
        raise ValidationError("Every action needs a nonempty semantic class")
    grouped: dict[str, list[float]] = defaultdict(list)
    returns: list[float] = []
    for position in samples:
        if graph.origin_position(position) != position:
            raise ValidationError("Copied prefix actions cannot contribute new samples")
        if not graph.trajectory(position.trajectory_id).turns[position.turn].uses_tools:
            raise ValidationError("Action samples must be complete tool-using turns")
        reward = continuation_return(graph, position, lambda_correctness).total
        returns.append(reward)
        grouped[classes[position]].append(reward)
    baseline = math.fsum(returns) / len(returns)
    entropy_terms: list[float] = []
    weighted_terms: list[float] = []
    scores: list[ActionClassScore] = []
    for label, values in sorted(grouped.items()):
        probability = len(values) / len(samples)
        mean_return = math.fsum(values) / len(values)
        advantage = mean_return - baseline
        contribution = probability * math.log(1 / probability)
        entropy_terms.append(contribution)
        weighted_terms.append(contribution * abs(advantage))
        scores.append(ActionClassScore(label, len(values), probability, mean_return, advantage))
    return CandidateScore(
        candidate,
        samples,
        tuple(returns),
        tuple(scores),
        baseline,
        math.fsum(entropy_terms),
        math.fsum(weighted_terms),
        all(value == returns[0] for value in returns),
    )


def choose_location(
    scores: Sequence[CandidateScore], threshold: float = 1e-6
) -> CandidateScore | None:
    """Choose positive weighted entropy, then equal-return positive-entropy probes."""
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not math.isfinite(threshold)
        or threshold < 0
    ):
        raise ValidationError("Selection threshold must be a finite nonnegative number")
    qualifying = [
        score for score in scores if score.weighted_entropy >= threshold and score.entropy > 0
    ]
    if qualifying:
        return min(
            qualifying,
            key=lambda score: (-score.weighted_entropy, -score.entropy, score.candidate.id),
        )
    probes = [score for score in scores if score.equal_returns and score.entropy > 0]
    return min(probes, key=lambda score: (-score.entropy, score.candidate.id)) if probes else None


def choose_parent(
    graph: InformationGraph,
    candidate: Candidate,
    attempted_prefixes: set[str] | frozenset[str] = frozenset(),
    max_prefix_tokens: int | None = None,
) -> SourcePosition | None:
    """Prefer directly known facts, then shorter complete prefixes and stable IDs."""
    eligible = []
    for position in candidate.source_positions:
        trajectory = graph.trajectory(position.trajectory_id)
        if graph.origin_position(position) != position:
            continue
        if trajectory.id not in graph.complete_trajectories:
            continue
        tokens = estimate_tokens(trajectory.prefix(position.turn))
        if trajectory.prefix_hash(position.turn) in attempted_prefixes:
            continue
        if max_prefix_tokens is not None and tokens > max_prefix_tokens:
            continue
        eligible.append((position, len(graph.known_facts(trajectory.id, position.turn)), tokens))
    if not eligible:
        return None
    return min(eligible, key=lambda item: (-item[1], item[2], item[0].turn, item[0].trajectory_id))[
        0
    ]
