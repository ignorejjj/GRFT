# Method and implementation

G-RFT replaces the sampling stage of rejection sampling fine-tuning. It builds an
information graph from complete agent trajectories, uses experience in that graph
to choose a retained prefix, and generates a new continuation. The generator stays
fixed throughout synthesis. Supervised fine-tuning is a subsequent step.

This document specifies the behavior described in the paper's method sections and
Algorithm 1. Model choices, service endpoints, concurrency, and storage locations
are configuration choices rather than parts of the method.

| Paper component | Required behavior |
| --- | --- |
| Information graph | Atomic facts retain links to the tool observations that support them. Semantically equivalent facts align trajectories without combining their histories. |
| Candidate locations | Shared relevant information must support at least two trajectories with eligible source actions. Locations are updated after each successful graph incorporation. |
| Action diversity | Classify the complete assistant action and its jointly issued tool requests by requested information and acquisition strategy. Estimate action frequencies from observed samples. |
| Continuation return | Combine final-answer correctness with newly acquired relevant facts, with duplicate observations and execution errors counted in the continuation. |
| Location selection | Maximize advantage-weighted action entropy. When all sample returns are equal, positive action entropy supplies the fallback criterion. |
| Parent selection | Prefer more acquired information, then fewer estimated prefix tokens, with deterministic tie-breaking. |
| Trajectory evolution | Retain the exact complete parent prefix and generate a fresh suffix. Incorporate structurally valid children even when their answers are incorrect. |
| Demonstration selection | Apply the same admission requirements to initial and generated trajectories, then retain at most one admitted trajectory per question. |

## Information graph and source actions

A turn contains the assistant's complete action and every corresponding tool
result. Candidate cuts occur before an eligible tool-using action and after all
results from the preceding prefix have arrived. The prefix preserves its system
and user messages, assistant reasoning, tool calls, and tool observations in order.

Facts used for information acquisition must have direct tool support and be
relevant to a question constraint or an answer candidate. Assistant statements
alone do not establish external facts. Equivalence requires bidirectional
entailment; embedding similarity may retrieve possible matches but does not by
itself justify merging them. Contradictory statements remain distinct facts;
relevance and direct support determine membership in the reference set.

Each trajectory contributes at most one source action to a location: its first
eligible tool-using action after acquiring the shared information. Actions retain
their source trajectory, cut, and complete pre-execution prefix. Shared nodes
provide comparison points; they do not authorize stitching histories from
different trajectories.

## Return and advantage-weighted action entropy

For a source action at cut `k` in trajectory `r`, let `I` be the current relevant
reference facts, `O` the facts directly observed before the cut, and `F` the facts
directly observed over the complete trajectory. Sets are deduplicated through the
current graph.

```text
new_facts = (F - O) intersect I
remaining_facts = I - O
gain = len(new_facts) / max(1, len(remaining_facts) + D + E)
return = lambda * correct + (1 - lambda) * gain
```

`D` counts continuation observations of relevant reference facts already present
in the retained prefix. Repeated evidence for the same fact within one turn counts
once. `E` counts execution errors from the cut onward, once per recorded failed
result part. Events strictly before the cut do not contribute to either continuation
penalty. A repeated fact acquired for the first time in the suffix does not count
as a revisit of the retained prefix.

For each semantic action category `a`, `p[a]` is its fraction of eligible source
samples, `Q[a]` is their mean return, and `V = sum(p[a] * Q[a])`. Selection uses
natural logarithms:

```text
A[a] = Q[a] - V
H = sum(p[a] * log(1 / p[a]))
score = sum(p[a] * log(1 / p[a]) * abs(A[a]))
```

The main configuration uses `lambda = 0.5` and a selection threshold of `1e-6`.
When no location reaches the threshold, select the location with greatest positive
entropy among locations whose sample returns are equal. Generator token
probabilities are unnecessary. Correctness and information acquisition influence
sampling allocation; neither replaces final admission.

## Candidate updates, provenance, and stopping

The location registry is initialized from the initial graph and updated after every
successful incorporation. Shared nodes linked to identical eligible source-position
sets share a location identifier. Existing locations preserve their identity and
retirement status; newly eligible shared information and source positions can add
locations. Recompute action frequencies, returns, and location scores using the
updated graph, including new reference facts.

A generated trajectory records its parent and cut. Its copied prefix remains part
of its context and acquired information, while copied actions contribute no new
independent action samples. Only actions at or after its generation cut can supply
new samples. This rule applies recursively when a generated trajectory becomes a
parent.

Reserve each parent prefix by its complete-content hash before attempting
generation. An attempted prefix is not generated again. A selected location
retires only after generation and graph incorporation succeed and both parent and
child observations are complete. Locations with unresolved observation coverage
remain deferred. A generation failure consumes an attempt without adding a child
or retiring the location.

Stop when the attempt limit is reached, the target number of incorporated children
is reached, or no eligible location remains. Before the first incorporation, a
valid repair or coverage prefix may supply an initial fallback. Starting again
from the question is permitted only in the explicitly enabled full-rollout mode.
Continuation-only mode may stop with fewer children than the requested target.
The main paper configuration starts with two trajectories and allows up to two
additional continuations.

## Admission and process-quality selection

Evaluate the combined pool of initial and incorporated trajectories under the same
criteria. A training demonstration must have all of the following:

1. A correct final answer, assessed separately from process quality.
2. Direct tool evidence for the key factual answer chain.
3. Valid message order, complete tool results, valid tool arguments, and compliance
   with the applicable answer and citation instructions.
4. A complete trajectory that fits the configured training context.

The process reviewer receives the question and transcript. It must not receive the
reference answer, correctness label, trajectory origin, graph return, or selection
history. Evidence references must resolve to actual tool observations. Missing,
unclear, or unsupported key claims do not pass admission. A failed or incomplete
review does not establish admission.

Among admitted candidates, the fixed process-quality criterion ranks evidence use,
reasoning, instruction adherence, and search efficiency, with deterministic
tie-breaking. Return no selected demonstration when no candidate passes. Retained
demonstrations preserve their complete messages and can be exported for supervised
fine-tuning; synthesis itself performs no model updates.

The default length check uses a portable estimate. Supply the downstream model's
tokenizer as the token counter to enforce its exact training-context limit. The
optional local entailment adapter uses `tasksource/ModernBERT-large-nli` at revision
`ca476cb923a8637073d4ceb0f19f7fc236e260d4`; the default adapter uses the configured
annotation model to assess both entailment directions.
