"""The public G-RFT pipeline: generate, evolve, admit, and export."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .annotations import LiveBackend
from .config import GRFTConfig, ModelConfig
from .evolution import EvolutionEngine
from .graph import InformationGraph
from .harness import SearchAgent
from .llm import JSONAnnotator, OpenAIChatModel, OpenAIEmbeddings, atomic_json, estimate_tokens
from .matching import EmbeddingFactMatcher, LLMEntailment, ModernBERTEntailment
from .review import Admission, TrajectoryReviewer
from .tools import PythonTool, SearchTool, ToolRegistry, VisitTool
from .types import Trajectory


def load_env(path: str | Path) -> None:
    """Read literal KEY=value assignments without evaluating shell expressions."""
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.removeprefix("export ").partition("=")
        key = key.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"Invalid environment assignment on line {number}")
        tokens = shlex.split(value, comments=True, posix=True)
        if len(tokens) > 1:
            raise ValueError(f"Quote environment values containing spaces on line {number}")
        os.environ.setdefault(key, tokens[0] if tokens else "")


def _synchronous(coroutine_factory: Callable[[], Any]) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine_factory())
    raise RuntimeError("An event loop is already running; use await pipeline.arun(...) instead")


@dataclass(frozen=True)
class GRFTResult:
    """Complete synthesis evidence plus at most one admitted demonstration."""

    question: str
    graph: InformationGraph
    admissions: tuple[Admission, ...]
    selected: Trajectory | None
    evolution: dict[str, Any]
    config: dict[str, Any]
    accounting: dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "trajectory_count": len(self.graph.trajectories),
            "generated_count": len(self.evolution.get("generated_ids", [])),
            "attempt_count": len(self.evolution.get("attempts", [])),
            "failed_attempt_count": sum(
                attempt["status"] == "failed" for attempt in self.evolution.get("attempts", [])
            ),
            "admitted_count": sum(admission.admitted for admission in self.admissions),
            "selected_id": self.selected.id if self.selected is not None else None,
            "stop_reason": self.evolution["stop_reason"],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "question": self.question,
            "graph": self.graph.to_dict(),
            "admissions": [admission.to_dict() for admission in self.admissions],
            "selected_id": self.selected.id if self.selected else None,
            "evolution": self.evolution,
            "config": self.config,
            "accounting": self.accounting,
        }

    def save(self, directory: str | Path) -> None:
        """Write inspectable artifacts; an empty selection produces an empty SFT file."""
        directory = Path(directory)
        path = directory / "result.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != self.to_dict():
            raise FileExistsError("A different result already exists; use a new output directory")
        atomic_json(path, self.to_dict())
        atomic_json(directory / "summary.json", self.summary)
        from .llm import semantic_messages

        record = (
            {"messages": semantic_messages(self.selected.to_messages())} if self.selected else None
        )
        temporary = directory / "sft.jsonl.tmp"
        temporary.write_text(
            json.dumps(record, ensure_ascii=False) + "\n" if record else "", encoding="utf-8"
        )
        temporary.replace(directory / "sft.jsonl")

    @classmethod
    def load(cls, directory: str | Path) -> GRFTResult:
        value = json.loads((Path(directory) / "result.json").read_text(encoding="utf-8"))
        if value.get("schema_version") != 1:
            raise ValueError("Unsupported result schema")
        graph = InformationGraph.from_dict(value["graph"])
        admissions = tuple(
            Admission(**{**entry, "reasons": tuple(entry["reasons"])})
            for entry in value["admissions"]
        )
        selected = graph.trajectory(value["selected_id"]) if value["selected_id"] else None
        if selected is not None and (
            selected.correct is not True
            or not any(
                admission.trajectory_id == selected.id and admission.admitted
                for admission in admissions
            )
        ):
            raise ValueError("A saved selected trajectory must have passed admission")
        return cls(
            value["question"],
            graph,
            admissions,
            selected,
            value["evolution"],
            value["config"],
            value.get("accounting", {}),
        )


class GRFT:
    """A reusable trajectory-synthesis pipeline with injectable components.

    ``run`` accepts existing complete trajectories or generates the configured
    number of seeds. ``arun`` is the asynchronous equivalent. Model weights
    remain fixed; this class exports demonstrations for a separate SFT trainer.
    """

    def __init__(
        self,
        agent: SearchAgent,
        annotator: JSONAnnotator,
        matcher: Any,
        *,
        config: GRFTConfig | None = None,
        quality_annotator: JSONAnnotator | None = None,
        correctness_evaluator: Any = None,
        token_counter: Callable[[list[dict[str, Any]]], int] | None = None,
    ) -> None:
        self.agent, self.annotator, self.matcher = agent, annotator, matcher
        self.config = config or GRFTConfig()
        self.correctness_evaluator = correctness_evaluator
        self.reviewer = TrajectoryReviewer(
            quality_annotator or annotator,
            training_context_tokens=self.config.training_context_tokens,
            tool_registry=agent.tools,
            token_counter=token_counter or estimate_tokens,
        )
        self._resources: list[Any] = []
        self._model_settings: dict[str, Any] = {}
        self._running = False
        self._sync_loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    def from_env(
        cls,
        *,
        config: GRFTConfig | None = None,
        env_file: str | Path | None = None,
        cache_dir: str | Path | None = None,
        enable_python: bool = False,
        token_counter: Callable[[list[dict[str, Any]]], int] | None = None,
    ) -> GRFT:
        """Configure model and tool adapters from explicit environment settings."""
        if env_file is not None:
            load_env(env_file)
        config = config or GRFTConfig()
        generator_config = ModelConfig.from_env()
        generator = OpenAIChatModel(generator_config)
        annotation_config = ModelConfig.from_env("GRFT_ANNOTATION", generator_config)
        annotation_model = OpenAIChatModel(annotation_config)
        annotation = JSONAnnotator(annotation_model, cache_dir=cache_dir)
        quality_model = OpenAIChatModel(ModelConfig.from_env("GRFT_QUALITY", annotation_config))
        quality = JSONAnnotator(quality_model, cache_dir=cache_dir)
        visit_model = OpenAIChatModel(ModelConfig.from_env("GRFT_VISIT", generator_config))
        embedding_model = os.environ.get("GRFT_EMBEDDING_MODEL", "")
        if not embedding_model:
            raise ValueError(
                "Set GRFT_EMBEDDING_MODEL to an embedding model served by your endpoint"
            )
        if not os.environ.get("SERPER_API_KEY"):
            raise ValueError("Set SERPER_API_KEY before creating the default search tools")
        embeddings = OpenAIEmbeddings(
            model=embedding_model,
            base_url=os.environ.get("GRFT_EMBEDDING_BASE_URL") or generator_config.base_url,
            api_key=os.environ.get("GRFT_EMBEDDING_API_KEY") or generator_config.api_key,
        )
        mode = os.environ.get("GRFT_ENTAILMENT", "llm")
        if mode == "llm":
            entailment = LLMEntailment(annotation)
        elif mode == "modernbert":
            entailment = ModernBERTEntailment(device=os.environ.get("GRFT_NLI_DEVICE", "cpu"))
        else:
            raise ValueError("GRFT_ENTAILMENT must be llm or modernbert")
        matcher = EmbeddingFactMatcher(
            embeddings,
            entailment,
            top_k=config.embedding_top_k,
            threshold=config.entailment_threshold,
            concurrency=config.annotation_concurrency,
        )
        tools = [
            SearchTool(os.environ.get("SERPER_API_KEY")),
            VisitTool(os.environ.get("JINA_API_KEY"), summarizer=visit_model),
        ]
        if enable_python:
            tools.append(PythonTool(allow_execution=True))
        agent = SearchAgent(
            generator,
            ToolRegistry(tools),
            max_steps=config.max_new_steps,
            max_context_tokens=generator_config.context_tokens,
            reserve_output_tokens=generator_config.max_output_tokens,
            model_timeout=generator_config.timeout,
            token_estimator=token_counter or estimate_tokens,
        )
        pipeline = cls(
            agent,
            annotation,
            matcher,
            config=config,
            quality_annotator=quality,
            token_counter=token_counter,
        )
        pipeline._resources = [
            generator,
            annotation_model,
            quality_model,
            visit_model,
            embeddings,
            *tools,
        ]
        pipeline._model_settings = {
            "generator": generator_config.public_dict(),
            "annotation": annotation_config.public_dict(),
            "quality": quality_model.config.public_dict(),
            "visit": visit_model.config.public_dict(),
            "embeddings": {"model": embedding_model},
            "entailment": {
                "mode": mode,
                "model": getattr(entailment, "model_name", annotation_config.model),
                "revision": getattr(entailment, "revision", None),
            },
        }
        return pipeline

    def run(
        self,
        question: str,
        *,
        trajectories: Sequence[Trajectory | Mapping[str, Any]] | None = None,
        reference_answer: str | None = None,
        output_dir: str | Path | None = None,
        system_prompt: str | None = None,
    ) -> GRFTResult:
        """Run from synchronous Python; use ``await arun`` in notebooks and servers."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "An event loop is already running; use await pipeline.arun(...) instead"
            )
        # Keep sessions and async synchronization on the same loop when a
        # configured instance is reused across synchronous calls.
        if self._sync_loop is None or self._sync_loop.is_closed():
            self._sync_loop = asyncio.new_event_loop()
        return self._sync_loop.run_until_complete(
            self.arun(
                question,
                trajectories=trajectories,
                reference_answer=reference_answer,
                output_dir=output_dir,
                system_prompt=system_prompt,
            )
        )

    async def arun(
        self,
        question: str,
        *,
        trajectories: Sequence[Trajectory | Mapping[str, Any]] | None = None,
        reference_answer: str | None = None,
        output_dir: str | Path | None = None,
        system_prompt: str | None = None,
    ) -> GRFTResult:
        if self._running:
            raise RuntimeError("Use one GRFT instance per concurrent question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a nonempty string")
        if reference_answer is not None and (
            not isinstance(reference_answer, str) or not reference_answer.strip()
        ):
            raise ValueError("reference_answer must be nonempty text when supplied")
        if reference_answer is None and self.correctness_evaluator is None:
            raise ValueError(
                "A reference answer or custom correctness evaluator is required for new continuations"
            )
        output = Path(output_dir) if output_dir is not None else None
        if output is not None:
            if output.exists() and any(output.iterdir()):
                raise FileExistsError("Output directory must be new or empty")
            output.mkdir(parents=True, exist_ok=True)
        self._running = True
        offsets = {
            id(resource): len(resource.accounting)
            for resource in self._resources
            if hasattr(resource, "accounting")
        }
        try:
            if trajectories is None:
                seeds = []
                for index in range(self.config.initial_trajectories):
                    seeds.append(
                        await self.agent.run(
                            question, system_prompt=system_prompt, trajectory_id=f"seed_{index + 1}"
                        )
                    )
                    if output is not None:
                        atomic_json(
                            output / "seeds_checkpoint.json", [seed.to_dict() for seed in seeds]
                        )
            else:
                seeds = [
                    item if isinstance(item, Trajectory) else Trajectory.from_dict(item)
                    for item in trajectories
                ]
                if len(seeds) < 2:
                    raise ValueError("Provide at least two complete initial trajectories")
                if output is not None:
                    atomic_json(
                        output / "seeds_checkpoint.json", [seed.to_dict() for seed in seeds]
                    )
            backend = LiveBackend(
                self.agent,
                self.annotator,
                self.matcher,
                self.config,
                reference_answer=reference_answer,
                correctness_evaluator=self.correctness_evaluator,
            )
            events: list[dict[str, Any]] = []

            def on_event(event: Mapping[str, Any]) -> None:
                if output is not None:
                    # Graph snapshots and attempt history are inspectable if a
                    # subsequent provider call or process-quality review fails.
                    snapshot = event.get("graph")
                    if snapshot is not None:
                        atomic_json(output / "graph_checkpoint.json", snapshot)
                    events.append({key: value for key, value in event.items() if key != "graph"})
                    atomic_json(output / "events.json", events)

            evolved = await EvolutionEngine(backend, self.config.evolution).run(
                question, seeds, on_event=on_event
            )
            if output is not None:
                atomic_json(output / "evolution.json", evolved.to_dict())
            admissions = []
            for trajectory in evolved.graph.trajectories:
                admissions.append(await self.reviewer.assess(question, trajectory))
                if output is not None:
                    atomic_json(
                        output / "admissions.json",
                        [admission.to_dict() for admission in admissions],
                    )
            admitted = [entry for entry in admissions if entry.admitted]
            best = (
                min(admitted, key=lambda entry: (-entry.quality, entry.trajectory_id))
                if admitted
                else None
            )
            selected = evolved.graph.trajectory(best.trajectory_id) if best is not None else None
            detail = evolved.to_dict()
            detail.pop("graph")
            detail["generated_ids"] = [trajectory.id for trajectory in evolved.generated]
            detail.pop("generated")
            accounting = {
                f"provider_{index}": list(resource.accounting[offsets[id(resource)] :])
                for index, resource in enumerate(self._resources)
                if hasattr(resource, "accounting")
            }
            settings = self.config.to_dict()
            if self._model_settings:
                settings["models"] = self._model_settings
            result = GRFTResult(
                question, evolved.graph, tuple(admissions), selected, detail, settings, accounting
            )
            if output is not None:
                result.save(output)
            return result
        except Exception as exc:
            if output is not None:
                atomic_json(output / "error.json", {"error_type": type(exc).__name__})
                if hasattr(exc, "messages"):
                    atomic_json(
                        output / "partial_generation.json",
                        {"messages": exc.messages, "usage": getattr(exc, "usage", {})},
                    )
            raise
        finally:
            self._running = False

    async def aclose(self) -> None:
        """Close sessions created by ``from_env`` and tool resources."""
        await self.agent.aclose()
        for resource in self._resources:
            await resource.aclose()

    async def __aenter__(self) -> GRFT:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    def close(self) -> None:
        if self._sync_loop is not None and not self._sync_loop.is_closed():
            try:
                self._sync_loop.run_until_complete(self.aclose())
            finally:
                self._sync_loop.close()
                self._sync_loop = None
        else:
            _synchronous(self.aclose)

    def __enter__(self) -> GRFT:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
