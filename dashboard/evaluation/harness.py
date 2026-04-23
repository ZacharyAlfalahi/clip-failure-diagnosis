""" Evaluation harness — validates pipeline outputs against schema and constraints."""

from __future__ import annotations

from pydantic import ValidationError

from dashboard.config import CONTROLLED_VOCABULARY
from dashboard.data.schemas import Event


def validate_schema(raw_event: dict) -> tuple[bool, str | None]:
    """Validate that a raw dict conforms to the Event schema."""
    try:
        Event.model_validate(raw_event)
        return True, None
    except ValidationError as e:
        return False, str(e)


def validate_vocabulary(proposed_tags: list[str]) -> tuple[bool, list[str]]:
    """Check all proposed tags are in the controlled vocabulary."""
    invalid = [t for t in proposed_tags if t not in CONTROLLED_VOCABULARY]
    return len(invalid) == 0, invalid


def validate_evidence_grounding(
    evidence_ids: list[str],
    all_event_ids: set[str],
) -> tuple[bool, list[str]]:
    """Check all evidence event IDs exist in the dataset."""
    missing = [eid for eid in evidence_ids if eid not in all_event_ids]
    return len(missing) == 0, missing


def validate_confidence(confidence: float) -> tuple[bool, str | None]:
    """Check confidence is in [0.0, 1.0]."""
    if 0.0 <= confidence <= 1.0:
        return True, None
    return False, f"Confidence {confidence} out of bounds [0.0, 1.0]"


def validate_event(raw_event: dict, all_event_ids: set[str]) -> dict:
    """Run all validation checks on a single event. Returns a report dict."""
    report = {"event_id": raw_event.get("event_id", "unknown"), "errors": []}

    ok, err = validate_schema(raw_event)
    if not ok:
        report["errors"].append({"check": "schema", "detail": err})

    proposal = raw_event.get("tag_proposal", {})

    ok, invalid = validate_vocabulary(proposal.get("proposed_tags", []))
    if not ok:
        report["errors"].append({"check": "vocabulary", "detail": f"Invalid tags: {invalid}"})

    ok, missing = validate_evidence_grounding(
        proposal.get("evidence_event_ids", []),
        all_event_ids,
    )
    if not ok:
        report["errors"].append({"check": "evidence_grounding", "detail": f"Missing IDs: {missing}"})

    ok, err = validate_confidence(proposal.get("confidence", -1))
    if not ok:
        report["errors"].append({"check": "confidence", "detail": err})

    # Validate agent decision if present
    agent = raw_event.get("agent_decision")
    if agent:
        decision = agent.get("decision", "")
        if decision not in ("auto_accept", "send_to_review", "discard"):
            report["errors"].append({
                "check": "agent_decision",
                "detail": f"Invalid agent decision: {decision}",
            })
        agent_conf = agent.get("confidence", -1)
        if not (0.0 <= agent_conf <= 1.0):
            report["errors"].append({
                "check": "agent_confidence",
                "detail": f"Agent confidence {agent_conf} out of bounds [0.0, 1.0]",
            })

        # Validate pipeline stage results
        retrieval = agent.get("retrieval_route", {})
        retrieval_route = retrieval.get("route", "")
        if retrieval_route and retrieval_route not in ("history", "llm", "low_similarity"):
            report["errors"].append({
                "check": "retrieval_route",
                "detail": f"Invalid retrieval route: {retrieval_route}",
            })

        tt = agent.get("tag_trust", {})
        tt_status = tt.get("status", "")
        if tt_status and tt_status not in ("auto_accept", "human_review", "tag_conflict"):
            report["errors"].append({
                "check": "tag_trust_status",
                "detail": f"Invalid tag trust status: {tt_status}",
            })

    report["valid"] = len(report["errors"]) == 0
    return report


def validate_dataset(raw_events: list[dict]) -> dict:
    """Validate an entire dataset. Returns summary + per-event reports."""
    all_ids = {e.get("event_id", "") for e in raw_events}
    reports = [validate_event(e, all_ids) for e in raw_events]

    valid_count = sum(1 for r in reports if r["valid"])
    return {
        "total": len(raw_events),
        "valid": valid_count,
        "invalid": len(raw_events) - valid_count,
        "invalid_rate": round((len(raw_events) - valid_count) / max(len(raw_events), 1), 4),
        "reports": reports,
    }
