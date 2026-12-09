"""Cross-trajectory facts with explicit evidence and action provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .types import Observation, SourcePosition, Trajectory, ValidationError, digest


@dataclass(frozen=True)
class InformationNode:
    id: str
    observations: tuple[Observation, ...]

    @property
    def kind(self) -> str:
        return self.observations[0].kind


@dataclass(frozen=True)
class InformationEdge:
    """A chronological action or observation link, with original provenance."""

    source: str
    target: str
    trajectory_id: str
    turn: int
    kind: str
    origin: SourcePosition

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "trajectory_id": self.trajectory_id,
            "turn": self.turn,
            "kind": self.kind,
            "origin": self.origin.to_dict(),
        }


@dataclass(frozen=True)
class Candidate:
    """Shared facts that expose the same eligible next-action positions."""

    id: str
    node_ids: tuple[str, ...]
    source_positions: tuple[SourcePosition, ...]
    observation_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValidationError("A candidate needs a nonempty ID")
        for name in ("node_ids", "observation_ids"):
            values = tuple(getattr(self, name))
            if any(not isinstance(value, str) or not value for value in values) or len(
                set(values)
            ) != len(values):
                raise ValidationError(f"Candidate {name} must contain unique nonempty IDs")
            object.__setattr__(self, name, values)
        positions = tuple(self.source_positions)
        if any(not isinstance(position, SourcePosition) for position in positions) or len(
            set(positions)
        ) != len(positions):
            raise ValidationError("Candidate source_positions must be unique source records")
        object.__setattr__(self, "source_positions", positions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "node_ids": list(self.node_ids),
            "source_positions": [position.to_dict() for position in self.source_positions],
            "observation_ids": list(self.observation_ids),
        }


@dataclass(frozen=True)
class InformationGraph:
    """Semantic groups over quoted observations and complete trajectory histories.

    ``canonical_groups`` contains lists of equivalent observation IDs. Missing
    observations form singleton nodes. Matching belongs to the backend: this
    container never infers equivalence from surface similarity.
    """

    trajectories: Sequence[Trajectory]
    observations: Sequence[Observation]
    canonical_groups: Sequence[Sequence[str]] = ()
    complete_trajectories: Sequence[str] | None = None
    nodes: Mapping[str, InformationNode] = field(init=False, repr=False, compare=False)
    _trajectory_index: Mapping[str, Trajectory] = field(init=False, repr=False, compare=False)
    _observation_nodes: Mapping[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        trajectories = tuple(self.trajectories)
        observations = tuple(self.observations)
        if not trajectories or any(not isinstance(item, Trajectory) for item in trajectories):
            raise ValidationError("A graph needs validated trajectories")
        index = {item.id: item for item in trajectories}
        if len(index) != len(trajectories):
            raise ValidationError("Trajectory IDs must be unique")
        for trajectory in trajectories:
            ancestors: set[str] = {trajectory.id}
            current = trajectory
            while current.parent_id is not None:
                if current.parent_id not in index or current.parent_id in ancestors:
                    raise ValidationError(
                        "Trajectory lineage must be an acyclic graph with known parents"
                    )
                parent = index[current.parent_id]
                current.validate_parent(parent)
                ancestors.add(parent.id)
                current = parent
        by_observation: dict[str, Observation] = {}
        for observation in observations:
            if not isinstance(observation, Observation):
                raise ValidationError("Graph observations must be Observation records")
            if observation.id in by_observation:
                raise ValidationError("Observation IDs must be unique")
            if observation.trajectory_id not in index:
                raise ValidationError("Observation refers to an unknown trajectory")
            trajectory = index[observation.trajectory_id]
            if observation.turn >= len(trajectory.turns):
                raise ValidationError("Observation turn is outside its trajectory")
            turn = trajectory.turns[observation.turn]
            feedback = turn.tool_messages
            if observation.tool_call_id is not None:
                feedback = tuple(
                    message
                    for message in feedback
                    if message.get("tool_call_id") == observation.tool_call_id
                )
            quote = observation.quote
            if not any(quote in str(message.get("content", "")) for message in feedback):
                raise ValidationError("Observation quote must occur in its own tool feedback")
            by_observation[observation.id] = observation
        groups: list[tuple[str, ...]] = []
        covered: set[str] = set()
        for group in self.canonical_groups:
            if not isinstance(group, (list, tuple)) or not all(
                isinstance(member, str) for member in group
            ):
                raise ValidationError("Each canonical group must be a list of observation IDs")
            members = tuple(sorted(group))
            if not members or len(set(members)) != len(members):
                raise ValidationError("Canonical groups must be nonempty and contain unique IDs")
            if not set(members) <= set(by_observation) or covered.intersection(members):
                raise ValidationError("Canonical groups must partition known observation IDs")
            kinds = {by_observation[member].kind for member in members}
            if len(kinds) != 1 or ("execution_error" in kinds and len(members) != 1):
                raise ValidationError(
                    "Execution errors must remain separate from semantic fact groups"
                )
            covered.update(members)
            groups.append(members)
        groups.extend((key,) for key in sorted(set(by_observation) - covered))
        groups.sort()
        nodes: dict[str, InformationNode] = {}
        owners: dict[str, str] = {}
        for group in groups:
            node_id = "fact_" + digest(group)[:20]
            nodes[node_id] = InformationNode(node_id, tuple(by_observation[key] for key in group))
            owners.update({key: node_id for key in group})
        complete = frozenset(
            index if self.complete_trajectories is None else self.complete_trajectories
        )
        if not complete <= set(index):
            raise ValidationError("Coverage markers must name known trajectories")
        object.__setattr__(self, "trajectories", trajectories)
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "canonical_groups", tuple(groups))
        object.__setattr__(self, "complete_trajectories", complete)
        object.__setattr__(self, "nodes", MappingProxyType(nodes))
        object.__setattr__(self, "_trajectory_index", MappingProxyType(index))
        object.__setattr__(self, "_observation_nodes", MappingProxyType(owners))

    def trajectory(self, trajectory_id: str) -> Trajectory:
        try:
            return self._trajectory_index[trajectory_id]
        except KeyError as exc:
            raise ValidationError("Unknown trajectory ID") from exc

    def node_for(self, observation_id: str) -> str:
        try:
            return self._observation_nodes[observation_id]
        except KeyError as exc:
            raise ValidationError("Unknown observation ID") from exc

    def origin_position(self, position: SourcePosition) -> SourcePosition:
        """Resolve a copied action recursively to the trajectory that generated it."""
        trajectory = self.trajectory(position.trajectory_id)
        if position.turn >= len(trajectory.turns):
            raise ValidationError("Source position is outside its trajectory")
        if trajectory.parent_id is not None and position.turn < trajectory.fresh_start:
            return self.origin_position(SourcePosition(trajectory.parent_id, position.turn))
        return position

    def action_id(self, position: SourcePosition) -> str:
        trajectory = self.trajectory(position.trajectory_id)
        if position.turn >= len(trajectory.turns):
            raise ValidationError("Source position is outside its trajectory")
        return "turn_" + digest(position.to_dict())[:20]

    @property
    def paths(self) -> Mapping[str, tuple[str, ...]]:
        """Complete action sequences; shared facts never splice histories."""
        return MappingProxyType(
            {
                trajectory.id: tuple(
                    self.action_id(SourcePosition(trajectory.id, turn.index))
                    for turn in trajectory.turns
                )
                for trajectory in self.trajectories
            }
        )

    @property
    def edges(self) -> tuple[InformationEdge, ...]:
        """Link previous-turn facts to the next action and its acquired facts.

        Empty-observation turns remain connected through their action node.
        These links encode execution order and do not claim causal dependence.
        """
        edges: list[InformationEdge] = []
        for trajectory in self.trajectories:
            events: dict[int, set[str]] = {}
            for turn, node_id, _ in self.events(trajectory.id):
                events.setdefault(turn, set()).add(node_id)
            previous_action: str | None = None
            for turn in trajectory.turns:
                position = SourcePosition(trajectory.id, turn.index)
                action_id = self.action_id(position)
                origin = self.origin_position(position)
                sources = sorted(events.get(turn.index - 1, ())) or [previous_action or "ROOT"]
                edges.extend(
                    InformationEdge(
                        source,
                        action_id,
                        trajectory.id,
                        turn.index,
                        "trajectory_progression",
                        origin,
                    )
                    for source in sources
                )
                edges.extend(
                    InformationEdge(
                        action_id,
                        node_id,
                        trajectory.id,
                        turn.index,
                        "obtained_information",
                        origin,
                    )
                    for node_id in sorted(events.get(turn.index, ()))
                )
                previous_action = action_id
        return tuple(edges)

    def events(self, trajectory_id: str) -> tuple[tuple[int, str, Observation], ...]:
        """Direct evidence events in the actual history, including inherited turns.

        Copied-prefix extraction rows, if supplied, do not create new events.
        The parent remains the authoritative source of the inherited evidence.
        """
        trajectory = self.trajectory(trajectory_id)
        inherited: tuple[tuple[int, str, Observation], ...] = ()
        if trajectory.parent_id is not None:
            inherited = tuple(
                event
                for event in self.events(trajectory.parent_id)
                if event[0] < trajectory.fresh_start
            )
        own = tuple(
            (observation.turn, self.node_for(observation.id), observation)
            for observation in self.observations
            if observation.trajectory_id == trajectory_id
            and observation.turn >= trajectory.fresh_start
            and observation.support == "direct"
        )
        return tuple(
            sorted((*inherited, *own), key=lambda event: (event[0], event[1], event[2].id))
        )

    @property
    def reference_facts(self) -> frozenset[str]:
        return frozenset(
            self.node_for(observation.id)
            for observation in self.observations
            if observation.kind == "fact"
            and observation.relevant
            and observation.support == "direct"
            and observation.turn >= self.trajectory(observation.trajectory_id).fresh_start
        )

    def known_facts(self, trajectory_id: str, cut: int) -> frozenset[str]:
        trajectory = self.trajectory(trajectory_id)
        if (
            isinstance(cut, bool)
            or not isinstance(cut, int)
            or not 0 <= cut <= len(trajectory.turns)
        ):
            raise ValidationError("A fact cut must be a valid assistant-turn boundary")
        return frozenset(
            node_id
            for turn, node_id, observation in self.events(trajectory_id)
            if turn < cut and observation.kind == "fact"
        )

    def full_facts(self, trajectory_id: str) -> frozenset[str]:
        return self.known_facts(trajectory_id, len(self.trajectory(trajectory_id).turns))

    def eligible_positions(self, node_id: str) -> tuple[SourcePosition, ...]:
        """First fresh tool action after direct acquisition, once per trajectory."""
        if node_id not in self.nodes:
            raise ValidationError("Unknown information node")
        result: list[SourcePosition] = []
        for trajectory in sorted(self.trajectories, key=lambda item: item.id):
            acquisitions = [
                turn
                for turn, node, observation in self.events(trajectory.id)
                if node == node_id and observation.kind == "fact"
            ]
            if not acquisitions:
                continue
            start = max(min(acquisitions) + 1, trajectory.fresh_start)
            for turn in trajectory.turns[start:]:
                if turn.uses_tools:
                    result.append(SourcePosition(trajectory.id, turn.index))
                    break
        return tuple(result)

    def candidates(self) -> tuple[Candidate, ...]:
        grouped: dict[tuple[SourcePosition, ...], list[str]] = {}
        for node_id in sorted(self.reference_facts):
            positions = self.eligible_positions(node_id)
            if len({position.trajectory_id for position in positions}) >= 2:
                grouped.setdefault(positions, []).append(node_id)
        result = []
        for positions, nodes in grouped.items():
            observation_ids = tuple(
                sorted(
                    observation.id
                    for node_id in nodes
                    for observation in self.nodes[node_id].observations
                )
            )
            identity = [position.to_dict() for position in positions]
            result.append(
                Candidate(
                    "location_" + digest(identity)[:20], tuple(nodes), positions, observation_ids
                )
            )
        return tuple(sorted(result, key=lambda item: item.id))

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectories": [item.to_dict() for item in self.trajectories],
            "observations": [item.to_dict() for item in self.observations],
            "canonical_groups": [list(group) for group in self.canonical_groups],
            "complete_trajectories": sorted(self.complete_trajectories),
            "paths": {key: list(path) for key, path in self.paths.items()},
            "edges": [edge.to_dict() for edge in self.edges],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> InformationGraph:
        return cls(
            [Trajectory.from_dict(item) for item in value["trajectories"]],
            [Observation.from_dict(item) for item in value["observations"]],
            value.get("canonical_groups", ()),
            value.get("complete_trajectories"),
        )


class CandidateRegistry:
    """Keep location identities and retirement credit across graph updates."""

    def __init__(self) -> None:
        self._entries: dict[str, Candidate] = {}
        self.retired: set[str] = set()
        self._retired_observations: set[str] = set()

    def refresh(self, graph: InformationGraph) -> tuple[Candidate, ...]:
        previous = tuple(self._entries.values())
        assigned: set[str] = set()
        current_entries: dict[str, Candidate] = {}
        result: list[Candidate] = []
        for candidate in graph.candidates():
            matched = [
                entry
                for entry in previous
                if set(entry.observation_ids).intersection(candidate.observation_ids)
                or entry.source_positions == candidate.source_positions
            ]
            available = [entry for entry in matched if entry.id not in assigned]
            if available:
                chosen = min(
                    available,
                    key=lambda entry: (
                        entry.source_positions != candidate.source_positions,
                        -len(set(entry.observation_ids).intersection(candidate.observation_ids)),
                        entry.id,
                    ),
                )
                identifier = chosen.id
            else:
                identifier = candidate.id
                if identifier in assigned:
                    identifier = "location_" + digest(candidate.to_dict())[:20]
            assigned.add(identifier)
            current = Candidate(
                identifier,
                candidate.node_ids,
                candidate.source_positions,
                candidate.observation_ids,
            )
            current_entries[identifier] = current
            if self._retired_observations.intersection(candidate.observation_ids):
                self.retired.add(identifier)
            if identifier not in self.retired:
                result.append(current)
        self._entries = current_entries
        return tuple(sorted(result, key=lambda item: item.id))

    def retire(self, candidate_id: str) -> None:
        if candidate_id not in self._entries:
            raise ValidationError("Cannot retire an unregistered location")
        self.retired.add(candidate_id)
        self._retired_observations.update(self._entries[candidate_id].observation_ids)
