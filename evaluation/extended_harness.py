"""
Layer B — Sanity and consistency checks for the failure-auditing pipeline.

Extends the schema-level validation in dashboard/evaluation/harness.py with:
  - Routing coherence: agent decision ↔ annotation_state agreement
  - Confidence floor: auto-accepted events must satisfy the acceptance threshold
  - Impossible values: out-of-range signals, confidences, and severities
  - Failure-path integrity: missing signals, empty diagnoses, broken refs
  - Evidence file existence: failure_diagnosis.evidence_ids are image paths on disk

All check functions return a list of violation dicts, each with at least:
  {event_id, check, severity, detail}

severity is one of "error" (data is definitively wrong) or "warning"
(surprising but not impossible, e.g. may reflect a post-review state change).
"""

from __future__ import annotations

import os
from typing import Any


# ---------------------------------------------------------------------------
# Routing-coherence tables (derived from dashboard/agent.py)
# ---------------------------------------------------------------------------

# Standard agent decisions produced by run_agent_pipeline / derive_final_decision
DECISION_ALLOWED_STATES: dict[str, set[str]] = {
    "auto_accept":   {"auto_accepted", "reviewed"},
    "send_to_review": {"near_duplicate", "rare_case", "human_review",
                       "reviewed", "discarded", "edge_case"},
    "discard":       {"human_review", "discarded"},
}

# Failure-agent decisions produced by run_failure_agent_pipeline
FAILURE_DECISION_ALLOWED_STATES: dict[str, set[str]] = {
    "auto_failure_tag":    {"auto_failure_tagged", "reviewed", "failure_confirmed"},
    "novel_failure_review": {"novel_failure", "reviewed", "discarded"},
}

ALL_ALLOWED = {**DECISION_ALLOWED_STATES, **FAILURE_DECISION_ALLOWED_STATES}

# Tag-trust thresholds (mirror dashboard/config.py — hardcoded to avoid import)
TAG_CONFIDENCE_HIGH = 0.55
TAG_CONFIDENCE_LOW  = 0.25

# Fields that must lie in [0.0, 1.0]
BOUNDED_FIELDS: list[tuple[str, ...]] = [
    ("agent_decision", "confidence"),
    ("tag_proposal", "confidence"),
    ("failure_diagnosis", "severity"),
]

# Per-neighbour bounded field
NEIGHBOUR_SIM_FIELD = "similarity_score"

# model_signals fields bounded to [0, 1].
# clip_entropy is Shannon entropy (unbounded) — excluded intentionally.
# sam_iou_score is checked separately with a floating-point tolerance.
SIGNAL_BOUNDED = [
    "clip_confidence",
    "clip_neighbourhood_purity",
    "sam_stability_score",
    "clip_retrieval_instability",
    "sam_prompt_sensitivity",
]

# Cross-model disagreement field bounded to [0, 1]
DISAGREEMENT_BOUNDED = ["clip_sam_boundary_disagreement"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get(d: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
    return d


def _violation(event_id: str, check: str, severity: str, detail: str) -> dict:
    return {"event_id": event_id, "check": check, "severity": severity, "detail": detail}


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_routing_coherence(events: list[dict]) -> list[dict]:
    """
    Verify that each event's agent_decision.decision is consistent with its
    annotation_state.  Flags events whose state is not in the allowed set for
    that decision, accounting for valid post-review state transitions.
    """
    violations: list[dict] = []
    for e in events:
        eid = e.get("event_id", "unknown")
        decision = _get(e, "agent_decision", "decision")
        state = e.get("annotation_state", "unknown")

        if decision is None:
            violations.append(_violation(
                eid, "routing_coherence", "warning",
                "agent_decision.decision is missing — event may not have been processed by the agent.",
            ))
            continue

        allowed = ALL_ALLOWED.get(decision)
        if allowed is None:
            violations.append(_violation(
                eid, "routing_coherence", "error",
                f"Unknown agent decision value '{decision}'.",
            ))
            continue

        if state not in allowed:
            violations.append(_violation(
                eid, "routing_coherence", "error",
                f"decision='{decision}' but annotation_state='{state}' "
                f"(expected one of {sorted(allowed)}).",
            ))
    return violations


def check_confidence_floors(events: list[dict]) -> list[dict]:
    """
    Auto-accepted events must have tag_trust.confidence >= TAG_CONFIDENCE_HIGH
    and tag_trust.status == 'auto_accept'.  Violations indicate the agent
    accepted an event that did not meet its own threshold.
    """
    violations: list[dict] = []
    for e in events:
        eid = e.get("event_id", "unknown")
        decision = _get(e, "agent_decision", "decision")

        if decision == "auto_accept":
            tt_status = _get(e, "agent_decision", "tag_trust", "status")
            tt_conf   = _get(e, "agent_decision", "tag_trust", "confidence")

            if tt_status != "auto_accept":
                violations.append(_violation(
                    eid, "confidence_floor", "error",
                    f"decision='auto_accept' but tag_trust.status='{tt_status}' "
                    "(expected 'auto_accept').",
                ))

            if tt_conf is not None and tt_conf < TAG_CONFIDENCE_HIGH:
                violations.append(_violation(
                    eid, "confidence_floor", "error",
                    f"decision='auto_accept' but tag_trust.confidence={tt_conf:.4f} "
                    f"< TAG_CONFIDENCE_HIGH={TAG_CONFIDENCE_HIGH}.",
                ))

        elif decision == "auto_failure_tag":
            agent_conf = _get(e, "agent_decision", "confidence")
            if agent_conf is not None and agent_conf < TAG_CONFIDENCE_LOW:
                violations.append(_violation(
                    eid, "confidence_floor", "warning",
                    f"decision='auto_failure_tag' but agent confidence={agent_conf:.4f} "
                    f"is below TAG_CONFIDENCE_LOW={TAG_CONFIDENCE_LOW}.",
                ))

    return violations


def check_impossible_values(events: list[dict]) -> list[dict]:
    """
    Detect out-of-range numeric values:
      - Top-level bounded fields (confidence, severity) outside [0, 1]
      - Neighbour similarity scores outside [0, 1]
      - model_signals fields outside [0, 1]
      - sam_fragmentation_index < 0
      - cross_model_disagreement fields outside [0, 1]
    """
    violations: list[dict] = []

    for e in events:
        eid = e.get("event_id", "unknown")

        # Top-level bounded fields
        for path in BOUNDED_FIELDS:
            v = _get(e, *path)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                violations.append(_violation(
                    eid, "impossible_value", "error",
                    f"{'.'.join(path)} is not numeric: {v!r}",
                ))
                continue
            if not (0.0 <= fv <= 1.0):
                violations.append(_violation(
                    eid, "impossible_value", "error",
                    f"{'.'.join(path)}={fv} is outside [0, 1].",
                ))

        # Neighbour similarity scores
        for i, n in enumerate(e.get("retrieved_neighbours") or []):
            sim = n.get(NEIGHBOUR_SIM_FIELD)
            if sim is None:
                continue
            try:
                fv = float(sim)
            except (TypeError, ValueError):
                violations.append(_violation(
                    eid, "impossible_value", "error",
                    f"retrieved_neighbours[{i}].similarity_score is not numeric: {sim!r}",
                ))
                continue
            # FAISS cosine similarity can slightly exceed 1.0 due to floating-point;
            # the schema clamps it, so values > 1.01 indicate clamping did not occur.
            if fv < 0.0 or fv > 1.01:
                violations.append(_violation(
                    eid, "impossible_value", "error",
                    f"retrieved_neighbours[{i}].similarity_score={fv} outside [0, 1.01].",
                ))

        # model_signals bounded fields
        signals = e.get("model_signals") or {}
        for field in SIGNAL_BOUNDED:
            v = signals.get(field)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                violations.append(_violation(
                    eid, "impossible_value", "error",
                    f"model_signals.{field} is not numeric: {v!r}",
                ))
                continue
            if not (0.0 <= fv <= 1.0):
                violations.append(_violation(
                    eid, "impossible_value", "error",
                    f"model_signals.{field}={fv} outside [0, 1].",
                ))

        # sam_iou_score can slightly exceed 1.0 due to floating-point precision;
        # tolerate up to 1.01 (consistent with neighbour similarity handling).
        iou = signals.get("sam_iou_score")
        if iou is not None:
            try:
                fv = float(iou)
                if fv < 0.0 or fv > 1.01:
                    violations.append(_violation(
                        eid, "impossible_value", "error",
                        f"model_signals.sam_iou_score={fv} outside [0, 1.01].",
                    ))
            except (TypeError, ValueError):
                violations.append(_violation(
                    eid, "impossible_value", "error",
                    f"model_signals.sam_iou_score is not numeric: {iou!r}",
                ))

        frag = signals.get("sam_fragmentation_index")
        if frag is not None:
            try:
                fv = float(frag)
                if fv < 0.0:
                    violations.append(_violation(
                        eid, "impossible_value", "error",
                        f"model_signals.sam_fragmentation_index={fv} is negative.",
                    ))
            except (TypeError, ValueError):
                violations.append(_violation(
                    eid, "impossible_value", "error",
                    f"model_signals.sam_fragmentation_index is not numeric: {frag!r}",
                ))

        # cross_model_disagreement
        disagree = e.get("cross_model_disagreement") or {}
        for field in DISAGREEMENT_BOUNDED:
            v = disagree.get(field)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                violations.append(_violation(
                    eid, "impossible_value", "error",
                    f"cross_model_disagreement.{field} is not numeric: {v!r}",
                ))
                continue
            if not (0.0 <= fv <= 1.0):
                violations.append(_violation(
                    eid, "impossible_value", "error",
                    f"cross_model_disagreement.{field}={fv} outside [0, 1].",
                ))

    return violations


def check_failure_path_integrity(events: list[dict]) -> list[dict]:
    """
    Checks specific to the failure-auditing path:
      1. failure_diagnosis present but model_signals absent
         (signals are the upstream precondition for failure detection).
      2. failure_diagnosis.causal_summary empty for rag_diagnosis route
         (RAG route should always produce an explanation).
      3. failure_diagnosis.failure_tags empty
         (at least one tag must be assigned by the LLM).
      4. failure_diagnosis route is an unexpected value.
      5. failure_diagnosis.evidence_ids empty for rag_diagnosis or known_failure
         (LLM or known-cluster route should cite evidence).
    """
    violations: list[dict] = []
    valid_routes = {"known_failure", "rag_diagnosis", "novel_failure", ""}

    for e in events:
        eid = e.get("event_id", "unknown")
        diag = e.get("failure_diagnosis")
        signals = e.get("model_signals")

        if diag is None:
            continue

        # 1. Missing model_signals despite having a diagnosis
        if signals is None:
            violations.append(_violation(
                eid, "failure_path_integrity", "error",
                "failure_diagnosis is present but model_signals is absent. "
                "Signals are required as the upstream precondition for failure detection.",
            ))

        route = diag.get("route", "")

        # 2. Empty causal_summary for rag_diagnosis
        summary = diag.get("causal_summary", "")
        if route == "rag_diagnosis" and not summary.strip():
            violations.append(_violation(
                eid, "failure_path_integrity", "error",
                "failure_diagnosis.route='rag_diagnosis' but causal_summary is empty. "
                "RAG diagnosis should always produce a causal explanation.",
            ))

        # 3. Empty failure_tags
        tags = diag.get("failure_tags") or []
        if not tags:
            violations.append(_violation(
                eid, "failure_path_integrity", "error",
                f"failure_diagnosis.failure_tags is empty (route='{route}'). "
                "At least one failure mode tag must be assigned.",
            ))

        # 4. Unexpected route value
        if route not in valid_routes:
            violations.append(_violation(
                eid, "failure_path_integrity", "error",
                f"failure_diagnosis.route='{route}' is not a recognised value "
                f"(expected one of {sorted(valid_routes - {''})}).",
            ))

        # 5. Empty evidence for routes that should cite sources
        evidence = diag.get("evidence_ids") or []
        if route in {"known_failure", "rag_diagnosis"} and not evidence:
            violations.append(_violation(
                eid, "failure_path_integrity", "warning",
                f"failure_diagnosis.route='{route}' but evidence_ids is empty. "
                "Known-failure and RAG-diagnosis routes should cite at least one evidence image.",
            ))

    return violations


def check_evidence_file_paths(
    events: list[dict],
    image_dir: str | None = None,
) -> list[dict]:
    """
    Verify that paths listed in failure_diagnosis.evidence_ids exist on disk.

    evidence_ids in the failure-path schema are image file paths (not event IDs).
    If image_dir is provided, relative paths are resolved against it.
    """
    if image_dir is None:
        return []

    violations: list[dict] = []

    for e in events:
        eid = e.get("event_id", "unknown")
        diag = e.get("failure_diagnosis")
        if not diag:
            continue

        for path_str in diag.get("evidence_ids") or []:
            if not isinstance(path_str, str):
                violations.append(_violation(
                    eid, "evidence_file_path", "error",
                    f"evidence_ids entry {path_str!r} is not a string path.",
                ))
                continue
            resolved = (
                path_str if os.path.isabs(path_str)
                else os.path.join(image_dir, path_str)
            )
            if not os.path.isfile(resolved):
                violations.append(_violation(
                    eid, "evidence_file_path", "warning",
                    f"Evidence path does not exist on disk: '{resolved}'.",
                ))

    return violations


def check_missing_neighbours(events: list[dict]) -> list[dict]:
    """
    Flag events that have a tag_proposal with evidence_event_ids but no
    retrieved_neighbours, or evidence IDs that reference non-existent events.
    """
    violations: list[dict] = []
    all_event_ids = {e.get("event_id") for e in events}

    for e in events:
        eid = e.get("event_id", "unknown")
        proposal = e.get("tag_proposal") or {}
        evidence_ids = proposal.get("evidence_event_ids") or []
        neighbours = e.get("retrieved_neighbours") or []

        if evidence_ids and not neighbours:
            violations.append(_violation(
                eid, "missing_neighbours", "warning",
                f"tag_proposal cites {len(evidence_ids)} evidence IDs but "
                "retrieved_neighbours is empty.",
            ))

        for ev_id in evidence_ids:
            if ev_id not in all_event_ids:
                violations.append(_violation(
                    eid, "missing_neighbours", "error",
                    f"tag_proposal.evidence_event_ids contains '{ev_id}' "
                    "which does not exist in this dataset.",
                ))

    return violations


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------

def run_sanity_checks(
    events: list[dict],
    image_dir: str | None = None,
) -> dict[str, Any]:
    """
    Run all Layer-B sanity checks and return a structured summary.

    Parameters
    ----------
    events : list[dict]
        Raw event dicts from events.json.
    image_dir : str | None
        If provided, resolve relative evidence paths against this directory
        to check whether files exist on disk.

    Returns
    -------
    dict with keys:
        total_events      — number of events checked
        total_violations  — total violation count across all checks
        error_count       — violations with severity="error"
        warning_count     — violations with severity="warning"
        by_check          — dict[check_name → {errors, warnings, violations[]}]
        all_violations    — flat list of all violation dicts
    """
    checkers = [
        ("routing_coherence",      check_routing_coherence(events)),
        ("confidence_floors",      check_confidence_floors(events)),
        ("impossible_values",      check_impossible_values(events)),
        ("failure_path_integrity", check_failure_path_integrity(events)),
        ("evidence_file_paths",    check_evidence_file_paths(events, image_dir)),
        ("missing_neighbours",     check_missing_neighbours(events)),
    ]

    all_violations: list[dict] = []
    by_check: dict[str, dict] = {}

    for check_name, violations in checkers:
        errors   = [v for v in violations if v["severity"] == "error"]
        warnings = [v for v in violations if v["severity"] == "warning"]
        by_check[check_name] = {
            "error_count":   len(errors),
            "warning_count": len(warnings),
            "violations":    violations,
        }
        all_violations.extend(violations)

    error_count   = sum(v["severity"] == "error"   for v in all_violations)
    warning_count = sum(v["severity"] == "warning" for v in all_violations)

    return {
        "total_events":     len(events),
        "total_violations": len(all_violations),
        "error_count":      error_count,
        "warning_count":    warning_count,
        "by_check":         by_check,
        "all_violations":   all_violations,
    }
