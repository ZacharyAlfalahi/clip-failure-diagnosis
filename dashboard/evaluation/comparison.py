"""Side-by-side comparison of agent vs baseline tagging strategies."""

from __future__ import annotations

import csv
import io
import json

from dashboard.data.schemas import Event, ReviewAction
from dashboard.evaluation.baselines import (
    always_on_rag_tags,
    similarity_only_with_event_map,
)
from dashboard.evaluation.metrics import jaccard_similarity


def run_comparison(
    events: list[Event],
    actions: list[ReviewAction],
) -> dict[str, dict]:
    """Compare agent-orchestrated vs similarity-only vs always-on RAG.

    Returns a dict keyed by strategy name, each containing:
      - workload_reduction: fraction that wouldn't need review
      - tag_agreement_with_human: avg Jaccard of strategy tags vs human-approved tags
      - tag_consistency: avg Jaccard across neighbours
      - coverage: fraction of events that get at least one tag
      - avg_tags_per_event: mean tag count
    """
    event_map = {e.event_id: e for e in events}

    # Build map of human-approved final tags
    human_final: dict[str, set[str]] = {}
    for a in actions:
        if a.action in ("approved", "modified"):
            human_final[a.event_id] = set(a.final_tags)

    strategies = {
        "Agent-Orchestrated": _agent_tags(events),
        "Similarity-Only": _sim_only_tags(events, event_map),
        "Always-On RAG": _always_on_tags(events),
    }

    results = {}
    for name, tag_map in strategies.items():
        results[name] = _compute_strategy_metrics(
            events, tag_map, human_final, event_map, name,
        )

    return results


def _agent_tags(events: list[Event]) -> dict[str, list[str]]:
    """Agent strategy: use existing tags (proposed + routing decisions)."""
    result = {}
    for e in events:
        if e.tags:
            result[e.event_id] = list(e.tags)
        else:
            result[e.event_id] = list(e.tag_proposal.proposed_tags)
    return result


def _sim_only_tags(
    events: list[Event],
    event_map: dict[str, Event],
) -> dict[str, list[str]]:
    """Similarity-only baseline tags."""
    return {
        e.event_id: similarity_only_with_event_map(e, event_map)
        for e in events
    }


def _always_on_tags(events: list[Event]) -> dict[str, list[str]]:
    """Always-on RAG baseline tags."""
    return {e.event_id: always_on_rag_tags(e) for e in events}


def _compute_strategy_metrics(
    events: list[Event],
    tag_map: dict[str, list[str]],
    human_final: dict[str, set[str]],
    event_map: dict[str, Event],
    strategy_name: str,
) -> dict:
    """Compute metrics for a single strategy."""

    # Tag agreement with human reviewers
    agreement_scores = []
    for eid, human_tags in human_final.items():
        strategy_tags = set(tag_map.get(eid, []))
        if human_tags or strategy_tags:
            agreement_scores.append(jaccard_similarity(strategy_tags, human_tags))

    # Tag consistency across neighbours
    consistency_scores = []
    for e in events:
        e_tags = set(tag_map.get(e.event_id, []))
        if not e_tags or not e.retrieved_neighbours:
            continue
        for n in e.retrieved_neighbours:
            n_tags = set(tag_map.get(n.event_id, []))
            if n_tags:
                consistency_scores.append(jaccard_similarity(e_tags, n_tags))

    # Workload reduction
    if strategy_name == "Agent-Orchestrated":
        auto = sum(1 for e in events if e.annotation_state == "auto_accepted")
    elif strategy_name == "Always-On RAG":
        auto = 0  # every event goes through review
    else:
        auto = 0  # similarity-only has no confidence routing

    # Coverage and avg tags
    tagged = [eid for eid, tags in tag_map.items() if tags]
    all_tag_counts = [len(tags) for tags in tag_map.values()]

    return {
        "workload_reduction": round(auto / max(len(events), 1), 4),
        "tag_agreement_with_human": round(
            sum(agreement_scores) / max(len(agreement_scores), 1), 4
        ),
        "tag_consistency": round(
            sum(consistency_scores) / max(len(consistency_scores), 1), 4
        ),
        "coverage": round(len(tagged) / max(len(events), 1), 4),
        "avg_tags_per_event": round(
            sum(all_tag_counts) / max(len(all_tag_counts), 1), 2
        ),
    }


def comparison_to_csv(comparison: dict[str, dict]) -> str:
    """Export comparison results as CSV string."""
    output = io.StringIO()
    writer = csv.writer(output)

    metrics = list(next(iter(comparison.values())).keys())
    writer.writerow(["Strategy"] + metrics)

    for strategy, values in comparison.items():
        row = [strategy] + [values[m] for m in metrics]
        writer.writerow(row)

    return output.getvalue()


def comparison_to_json(comparison: dict[str, dict]) -> str:
    """Export comparison results as formatted JSON string."""
    return json.dumps(comparison, indent=2)
