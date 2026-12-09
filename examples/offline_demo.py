"""Synthetic archive fixture: exercise G-RFT locally without HTTP or credentials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grft import GRFT, GRFTConfig, SearchAgent, Trajectory
from grft.llm import JSONAnnotator
from grft.matching import EmbeddingFactMatcher
from grft.review import DIMENSIONS, GATES

QUESTION = "Which exhibit in the fictional Northbridge Archive opened in 2012, and which studio designed it?"
OPENED = "Glass Atlas opened in 2012."
DESIGNED = "Glass Atlas was designed by Studio Cedar."
REFERENCE = "Glass Atlas opened in 2012 and was designed by Studio Cedar."
ARCHIVE = {
    "archive exhibits": f"Synthetic exhibit catalogue: {OPENED}",
    "Glass Atlas design": f"Synthetic design register: {DESIGNED}",
    "Glass Atlas conservation": "Synthetic conservation log: the exhibit was inspected in 2015.",
    "Glass Atlas schedule": "Synthetic location register: the exhibit occupies Hall Seven.",
    "Glass Atlas plaque": f"Synthetic exhibit plaque: {OPENED} {DESIGNED}",
    "Glass Atlas construction": f"Synthetic workshop note: {DESIGNED}",
}


class ArchiveSearch:
    """A local fictional source with the search(query) interface."""

    schema = {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Read a record from a synthetic local archive.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }

    async def __call__(self, query: str) -> str:
        return ARCHIVE.get(query, "The synthetic archive contains no matching record.")


class ScriptedGenerator:
    """Continue a supplied history; the reference answer is never an input."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages, tools=None):
        observed = [message["content"] for message in messages if message["role"] == "tool"]
        if len(observed) < 3:
            query = "Glass Atlas plaque" if len(observed) == 1 else "Glass Atlas construction"
            self.calls += 1
            return {
                "role": "assistant",
                "content": "Verify the exhibit using another archive record.",
                "tool_calls": [
                    {
                        "id": f"demo_call_{self.calls}",
                        "type": "function",
                        "function": {"name": "search", "arguments": json.dumps({"query": query})},
                    }
                ],
            }
        evidence = " ".join(observed)
        answer = (
            f"{OPENED} {DESIGNED}"
            if OPENED in evidence and DESIGNED in evidence
            else "The archive evidence is incomplete."
        )
        return {"role": "assistant", "content": answer}


class ScriptedAnnotationModel:
    """Deterministic annotations for this fixture's two exact factual statements."""

    async def complete(self, messages, tools=None):
        packet = json.loads(messages[1]["content"])
        if "observation" in packet:
            result = {
                "coverage": "complete",
                "facts": [
                    {"statement": fact, "quote": fact, "relevant": True, "source_url": None}
                    for fact in (OPENED, DESIGNED)
                    if fact in packet["observation"]
                ],
            }
        elif "reference_answer" in packet:
            answer = packet["final_response"]
            result = {
                "correct": "Glass Atlas" in answer
                and "2012" in answer
                and "Studio Cedar" in answer,
                "reason": "Compare the fictional exhibit, year, and studio.",
            }
        elif "samples" in packet:
            classes = {}
            for sample in packet["samples"]:
                query = json.loads(sample["action"]["tool_calls"][0]["function"]["arguments"])[
                    "query"
                ]
                classes.setdefault(query, []).append(sample["sample_id"])
            result = {"classes": list(classes.values())}
        else:
            claims = []
            for fact in (OPENED, DESIGNED):
                evidence = [
                    {"message_index": index, "quote": fact}
                    for index, message in enumerate(packet["messages"])
                    if message["role"] == "tool" and fact in message["content"]
                ]
                claims.append(
                    {
                        "claim": fact,
                        "support": "direct" if evidence else "missing",
                        "evidence": evidence,
                    }
                )
            supported = all(claim["evidence"] for claim in claims)
            gates = {gate: "pass" for gate in GATES}
            if not supported:
                gates["evidence_grounding"] = "fail"
            result = {
                "scores": {dimension: 3 for dimension in DIMENSIONS},
                "gates": gates,
                "claim_coverage": "complete",
                "claims": claims,
                "citation_exemption": None,
                "reason": "Both answer facts must occur in exact local tool observations.",
            }
        return {"role": "assistant", "content": json.dumps(result)}


class ScriptedEmbeddings:
    async def encode(self, texts):
        return [[1.0, 0.0] if text == OPENED else [0.0, 1.0] for text in texts]


class ScriptedEntailment:
    async def score(self, left, right):
        return float(left == right)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args()
    fixture = Path(__file__).with_name("trajectories.jsonl")
    seeds = [Trajectory.from_dict(json.loads(line)) for line in fixture.read_text().splitlines()]
    agent = SearchAgent(ScriptedGenerator(), [ArchiveSearch()], max_steps=6)
    annotator = JSONAnnotator(ScriptedAnnotationModel())
    matcher = EmbeddingFactMatcher(ScriptedEmbeddings(), ScriptedEntailment())
    with GRFT(agent, annotator, matcher, config=GRFTConfig(max_new_steps=6)) as pipeline:
        result = pipeline.run(
            QUESTION, trajectories=seeds, reference_answer=REFERENCE, output_dir=args.output
        )
    if result.summary["generated_count"] != 2 or result.selected is None:
        raise RuntimeError(
            "The synthetic fixture did not complete its two continuations and admission"
        )
    print(
        json.dumps(
            {"fixture": "synthetic; not research or evaluation data", **result.summary}, indent=2
        )
    )


if __name__ == "__main__":
    main()
