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
        "confidence_calibration": confidence_calibration(events, actions),
        "per_tag_precision_recall": per_tag_precision_recall(events, actions),
        "duplicate_detection": duplicate_detection_rate(events, actions),
        "rare_case_identification": rare_case_identification(events, actions),
    }


def confidence_calibration(
    events: list[Event],
    actions: list[ReviewAction],
) -> dict[str, dict]:
    """Bin events by confidence and measure human approval rate per bin."""
    bins = [
        ("low (0.0–0.4)", 0.0, 0.4),
        ("medium (0.4–0.7)", 0.4, 0.7),
        ("high (0.7–1.0)", 0.7, 1.01),
    ]
    approved_ids = {a.event_id for a in actions if a.action == "approved"}
    reviewed_ids = {a.event_id for a in actions}

    result = {}
    for label, lo, hi in bins:
        in_bin = [e for e in events if lo <= e.tag_proposal.confidence < hi and e.event_id in reviewed_ids]
        approved_in_bin = [e for e in in_bin if e.event_id in approved_ids]
        total = len(in_bin)
        result[label] = {
            "total": total,
            "approved": len(approved_in_bin),
            "approval_rate": round(len(approved_in_bin) / max(total, 1), 4),
        }
    return result


def per_tag_precision_recall(
    events: list[Event],
    actions: list[ReviewAction],
) -> dict[str, dict]:
    """Per-tag precision and recall comparing proposed vs final (reviewed) tags."""
    action_map: dict[str, ReviewAction] = {}
    for a in actions:
        action_map[a.event_id] = a

    tag_tp: dict[str, int] = {}
    tag_proposed: dict[str, int] = {}
    tag_final: dict[str, int] = {}

    for event in events:
        a = action_map.get(event.event_id)
        if not a:
            continue
        proposed = set(a.original_tags)
        final = set(a.final_tags)

        for t in proposed:
            tag_proposed[t] = tag_proposed.get(t, 0) + 1
            if t in final:
                tag_tp[t] = tag_tp.get(t, 0) + 1
        for t in final:
            tag_final[t] = tag_final.get(t, 0) + 1

    all_tags = set(tag_proposed) | set(tag_final)
    result = {}
    for t in sorted(all_tags):
        tp = tag_tp.get(t, 0)
        p = tag_proposed.get(t, 0)
        f = tag_final.get(t, 0)
        result[t] = {
            "precision": round(tp / max(p, 1), 4),
            "recall": round(tp / max(f, 1), 4),
            "proposed": p,
            "final": f,
            "true_positive": tp,
        }
    return result


def duplicate_detection_rate(
    events: list[Event],
    actions: list[ReviewAction],
) -> dict:
    """How well does the system flag NEAR_DUPLICATE events?"""
    approved_ids = {a.event_id for a in actions if a.action == "approved"}
    discarded_ids = {a.event_id for a in actions if a.action == "discarded"}
    reviewed_ids = approved_ids | discarded_ids | {a.event_id for a in actions if a.action == "modified"}

    flagged = [e for e in events if e.annotation_state in ("near_duplicate",) or "NEAR_DUPLICATE" in e.tag_proposal.proposed_tags]
    flagged_reviewed = [e for e in flagged if e.event_id in reviewed_ids]
    confirmed = [e for e in flagged_reviewed if e.event_id in approved_ids]

    total = len(flagged_reviewed)
    return {
        "total_flagged": len(flagged),
        "reviewed": total,
        "confirmed": len(confirmed),
        "rejected": total - len(confirmed),
        "confirmation_rate": round(len(confirmed) / max(total, 1), 4),
    }


def rare_case_identification(
    events: list[Event],
    actions: list[ReviewAction],
) -> dict:
    """Precision/recall for RARE_COMPOSITION tagging."""
    approved_ids = {a.event_id for a in actions if a.action == "approved"}
    reviewed_ids = {a.event_id for a in actions}

    flagged = [e for e in events if e.annotation_state == "rare_case" or "RARE_COMPOSITION" in e.tag_proposal.proposed_tags]
    flagged_reviewed = [e for e in flagged if e.event_id in reviewed_ids]
    confirmed = [e for e in flagged_reviewed if e.event_id in approved_ids]

    total = len(flagged_reviewed)
    return {
        "total_flagged": len(flagged),
        "reviewed": total,
        "confirmed": len(confirmed),
        "rejected": total - len(confirmed),
        "confirmation_rate": round(len(confirmed) / max(total, 1), 4),
    }


def _state_counts(events: list[Event]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in events:
        counts[e.annotation_state] = counts.get(e.annotation_state, 0) + 1
    return counts
