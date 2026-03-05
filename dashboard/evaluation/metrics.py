""" Evaluation metrics: acceptance rate, tag consistency, workload reduction."""

from __future__ import annotations

from dashboard.data.schemas import Event, ReviewAction


def jaccard_similarity(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def acceptance_rate(events: list[Event], actions: list[ReviewAction]) -> float:
    """% of reviewed events where the reviewer approved (tags unchanged)."""
    if not actions:
        return 0.0
    approved = sum(1 for a in actions if a.action == "approved")
    return round(approved / len(actions), 4)


def tag_consistency(events: list[Event]) -> float:
    """Average Jaccard similarity of tags between each event and its neighbours."""
    scores = []
    event_map = {e.event_id: e for e in events}

    for event in events:
        if not event.tags or not event.retrieved_neighbours:
            continue
        event_tags = set(event.tags)
        for neighbour in event.retrieved_neighbours:
            n = event_map.get(neighbour.event_id)
            if n and n.tags:
                scores.append(jaccard_similarity(event_tags, set(n.tags)))

    return round(sum(scores) / max(len(scores), 1), 4)


def workload_reduction(events: list[Event]) -> float:
    """% of events that did not require human review (auto-accepted)."""
    if not events:
        return 0.0
    auto = sum(1 for e in events if e.annotation_state == "auto_accepted")
    return round(auto / len(events), 4)


def invalid_output_rate(validation_summary: dict) -> float:
    """% of events failing validation. Takes output from harness.validate_dataset."""
    return validation_summary.get("invalid_rate", 0.0)


def tag_breakdown(events: list[Event]) -> dict[str, int]:
    """Count occurrences of each tag across all events with final tags."""
    counts: dict[str, int] = {}
    for event in events:
        for tag in event.tags:
            counts[tag] = counts.get(tag, 0) + 1
    return dict(sorted(counts.items(), key=lambda x: -x[1]))


def discard_rate(events: list[Event]) -> float:
    """ % of events that were discarded."""
    if not events:
        return 0.0
    discarded = sum(1 for e in events if e.annotation_state == "discarded")
    return round(discarded / len(events), 4)


def modification_rate(actions: list[ReviewAction]) -> float:
    """ % of reviews where the reviewer modified the proposed tags."""
    if not actions:
        return 0.0
    modified = sum(1 for a in actions if a.action == "modified")
    return round(modified / len(actions), 4)


def agent_decision_distribution(events: list[Event]) -> dict[str, int]:
    """ Count events per agent decision type."""
    counts: dict[str, int] = {}
    for e in events:
        d = e.agent_decision.decision if e.agent_decision else "unknown"
        counts[d] = counts.get(d, 0) + 1
    return counts


def compute_all_metrics(
    events: list[Event],
    actions: list[ReviewAction],
    validation_summary: dict,
) -> dict:
    """ Compute all evaluation metrics."""
    return {
        "acceptance_rate": acceptance_rate(events, actions),
        "tag_consistency": tag_consistency(events),
        "workload_reduction": workload_reduction(events),
        "invalid_output_rate": invalid_output_rate(validation_summary),
        "discard_rate": discard_rate(events),
        "modification_rate": modification_rate(actions),
        "tag_breakdown": tag_breakdown(events),
        "total_events": len(events),
        "total_reviews": len(actions),
        "events_by_state": _state_counts(events),
        "agent_decisions": agent_decision_distribution(events),
    }


def _state_counts(events: list[Event]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in events:
        counts[e.annotation_state] = counts.get(e.annotation_state, 0) + 1
    return counts
