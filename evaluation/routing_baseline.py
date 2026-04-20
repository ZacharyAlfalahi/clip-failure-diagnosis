"""
Layer C — Threshold-only routing baseline and comparison.

The existing baselines in dashboard/evaluation/baselines.py answer "which
tags to assign" using neighbour consensus or always-on RAG.  This module
answers a different question: "how should the event be routed" using raw
confidence alone, with no quality gate, duplication check, or tag-trust
stage.

Baseline definition
-------------------
threshold_route(confidence) applies the same thresholds the agent uses
(TAG_CONFIDENCE_HIGH=0.55, TAG_CONFIDENCE_LOW=0.25) but to the raw
tag_proposal.confidence only, bypassing all three agent stages.

Comparison
----------
run_routing_comparison() compares baseline decisions vs full-agent decisions
on the same events, producing:
  - per-system workload reduction (fraction auto-accepted)
  - delta_workload  (agent minus baseline)
  - agreement rate across all three categories
  - 3×3 contingency table  (baseline_decision × agent_decision)
  - Cohen's kappa between the two systems

cohen_kappa() is exported for reuse by Layer E (human-label vs agent).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

# ---------------------------------------------------------------------------
# Constants — mirror dashboard/config.py without importing Streamlit
# ---------------------------------------------------------------------------

TAG_CONFIDENCE_HIGH: float = 0.55
TAG_CONFIDENCE_LOW:  float = 0.25

# Canonical three-way routing vocabulary used throughout Layers C and E
ROUTING_CATEGORIES: tuple[str, ...] = ("auto_accept", "send_to_review", "discard")

# Map the agent's extended decision vocabulary to the 3-way space.
# auto_failure_tag   → auto_accept   (system handled it without human intervention)
# novel_failure_review → send_to_review (needs human attention)
_AGENT_NORMALISE: dict[str, str] = {
    "auto_accept":          "auto_accept",
    "send_to_review":       "send_to_review",
    "discard":              "discard",
    "auto_failure_tag":     "auto_accept",
    "novel_failure_review": "send_to_review",
}


# ---------------------------------------------------------------------------
# Baseline router
# ---------------------------------------------------------------------------

def threshold_route(confidence: float | None) -> str:
    """
    Route an event using raw tag_proposal.confidence alone.

    Thresholds match TAG_CONFIDENCE_HIGH / TAG_CONFIDENCE_LOW so the
    comparison is fair: any difference in routing is attributable to the
    agent's additional stages, not to different threshold values.

    Parameters
    ----------
    confidence : float | None
        The tag_proposal.confidence for the event.  None or 0.0 (low-
        similarity events with no proposal) is treated as zero confidence
        and routes to "discard".

    Returns
    -------
    str  — one of "auto_accept", "send_to_review", "discard"
    """
    if confidence is None:
        return "send_to_review"
    if confidence >= TAG_CONFIDENCE_HIGH:
        return "auto_accept"
    if confidence >= TAG_CONFIDENCE_LOW:
        return "send_to_review"
    return "discard"


def normalise_agent_decision(decision: str | None) -> str:
    """
    Collapse the agent's 5-decision vocabulary to the 3-way routing space.

    Exported so Layer E can reuse it when mapping agent decisions to
    the same category space as human review actions.
    """
    if decision is None:
        return "send_to_review"
    return _AGENT_NORMALISE.get(decision, "send_to_review")


# ---------------------------------------------------------------------------
# Cohen's kappa
# ---------------------------------------------------------------------------

def cohen_kappa(
    rater_a: list[str],
    rater_b: list[str],
    categories: tuple[str, ...] = ROUTING_CATEGORIES,
) -> dict[str, Any]:
    """
    Compute Cohen's kappa between two lists of categorical labels.

    Exported for reuse by Layer E (human-label vs agent agreement).

    Parameters
    ----------
    rater_a, rater_b : list[str]
        Parallel lists of category labels, same length.
    categories : tuple[str, ...]
        Ordered category names; defines row/column order in the
        confusion matrix.

    Returns
    -------
    dict with keys:
        kappa           — Cohen's kappa ∈ (-1, 1]; None if n == 0
        agreement_rate  — raw observed agreement p_o
        n               — number of paired observations
        confusion_matrix — dict[str, dict[str, int]]  (rater_a rows, rater_b cols)
        interpretation  — qualitative label for kappa magnitude
        p_observed      — same as agreement_rate (alias for legibility)
        p_expected      — expected agreement under independence
    """
    if len(rater_a) != len(rater_b):
        raise ValueError(
            f"rater_a and rater_b must be the same length "
            f"({len(rater_a)} vs {len(rater_b)})"
        )

    n = len(rater_a)
    if n == 0:
        return {
            "kappa": None,
            "agreement_rate": None,
            "n": 0,
            "confusion_matrix": {},
            "interpretation": "no data",
            "p_observed": None,
            "p_expected": None,
        }

    cats = list(categories)
    cat_idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)

    # Build k×k observed count matrix
    matrix = [[0] * k for _ in range(k)]
    for a, b in zip(rater_a, rater_b):
        i = cat_idx.get(a, -1)
        j = cat_idx.get(b, -1)
        if i >= 0 and j >= 0:
            matrix[i][j] += 1

    # Observed agreement
    p_o = sum(matrix[i][i] for i in range(k)) / n

    # Expected agreement from marginals
    row_totals = [sum(matrix[i]) for i in range(k)]
    col_totals = [sum(matrix[i][j] for i in range(k)) for j in range(k)]
    p_e = sum((row_totals[i] / n) * (col_totals[i] / n) for i in range(k))

    if abs(1.0 - p_e) < 1e-12:
        # Perfect marginal agreement — kappa undefined; treat as 1 if p_o==1
        kappa_val: float | None = 1.0 if p_o >= 1.0 else None
    else:
        kappa_val = (p_o - p_e) / (1.0 - p_e)

    # Qualitative interpretation (Landis & Koch, 1977)
    if kappa_val is None:
        interp = "undefined"
    elif kappa_val < 0.0:
        interp = "less than chance"
    elif kappa_val < 0.20:
        interp = "slight"
    elif kappa_val < 0.40:
        interp = "fair"
    elif kappa_val < 0.60:
        interp = "moderate"
    elif kappa_val < 0.80:
        interp = "substantial"
    else:
        interp = "almost perfect"

    # Convert matrix to named dict for readability
    conf_dict = {
        cats[i]: {cats[j]: matrix[i][j] for j in range(k)}
        for i in range(k)
    }

    return {
        "kappa": round(kappa_val, 4) if kappa_val is not None else None,
        "agreement_rate": round(p_o, 4),
        "n": n,
        "confusion_matrix": conf_dict,
        "interpretation": interp,
        "p_observed": round(p_o, 4),
        "p_expected": round(p_e, 4),
    }


# ---------------------------------------------------------------------------
# Main comparison
# ---------------------------------------------------------------------------

def run_routing_comparison(events: list[dict]) -> dict[str, Any]:
    """
    Compare the threshold-only baseline against the full agent on all events.

    Both are reduced to the same 3-way vocabulary (auto_accept / send_to_review
    / discard) before comparison so the numbers are directly comparable.

    Parameters
    ----------
    events : list[dict]
        Raw event dicts from events.json.

    Returns
    -------
    dict with keys:
        n                       — number of events
        baseline
            workload_reduction  — fraction routed to auto_accept by baseline
            decision_counts     — Counter per routing category
        agent
            workload_reduction  — fraction routed to auto_accept by agent
            decision_counts     — Counter per routing category
            raw_decision_counts — Counter of original (non-normalised) agent decisions
        delta_workload          — agent.workload_reduction - baseline.workload_reduction
                                  (negative means agent is more conservative)
        agreement_rate          — fraction where both systems agree
        kappa                   — Cohen's kappa between baseline and agent
        contingency_table       — dict[baseline_decision → dict[agent_decision → count]]
        per_event               — list of per-event dicts with both decisions
        note                    — explanation of the delta_workload sign convention
    """
    n = len(events)
    if n == 0:
        return {
            "n": 0,
            "baseline": {"workload_reduction": 0.0, "decision_counts": {}},
            "agent": {"workload_reduction": 0.0, "decision_counts": {}, "raw_decision_counts": {}},
            "delta_workload": 0.0,
            "agreement_rate": 0.0,
            "kappa": cohen_kappa([], []),
            "contingency_table": {},
            "per_event": [],
            "note": "",
        }

    baseline_decisions: list[str] = []
    agent_decisions_raw: list[str] = []
    agent_decisions_norm: list[str] = []
    per_event: list[dict] = []

    for e in events:
        eid = e.get("event_id", "unknown")

        # Baseline: raw confidence only
        conf = (e.get("tag_proposal") or {}).get("confidence")
        b_dec = threshold_route(conf)

        # Agent: normalise to 3-way space
        raw_dec = (e.get("agent_decision") or {}).get("decision")
        a_dec = normalise_agent_decision(raw_dec)

        baseline_decisions.append(b_dec)
        agent_decisions_raw.append(raw_dec or "unknown")
        agent_decisions_norm.append(a_dec)

        per_event.append({
            "event_id": eid,
            "tag_proposal_confidence": conf,
            "baseline_decision": b_dec,
            "agent_decision_raw": raw_dec,
            "agent_decision_normalised": a_dec,
            "agreement": b_dec == a_dec,
        })

    b_counts = Counter(baseline_decisions)
    a_counts_raw  = Counter(agent_decisions_raw)
    a_counts_norm = Counter(agent_decisions_norm)

    b_workload = round(b_counts.get("auto_accept", 0) / n, 4)
    a_workload = round(a_counts_norm.get("auto_accept", 0) / n, 4)
    agreement  = sum(1 for r in per_event if r["agreement"])

    kappa_result = cohen_kappa(baseline_decisions, agent_decisions_norm)

    return {
        "n": n,
        "baseline": {
            "workload_reduction": b_workload,
            "decision_counts": dict(b_counts),
        },
        "agent": {
            "workload_reduction": a_workload,
            "decision_counts": dict(a_counts_norm),
            "raw_decision_counts": dict(a_counts_raw),
        },
        "delta_workload": round(a_workload - b_workload, 4),
        "agreement_rate": round(agreement / n, 4),
        "kappa": kappa_result,
        "contingency_table": _build_contingency(baseline_decisions, agent_decisions_norm),
        "per_event": per_event,
        "note": (
            "delta_workload = agent_workload_reduction - baseline_workload_reduction. "
            "A negative value means the agent sends more events to human review than "
            "the threshold-only baseline (the agent is more conservative)."
        ),
    }


def _build_contingency(
    row_labels: list[str],
    col_labels: list[str],
) -> dict[str, dict[str, int]]:
    """Build a baseline×agent contingency table with all ROUTING_CATEGORIES present."""
    cats = list(ROUTING_CATEGORIES)
    table: dict[str, dict[str, int]] = {r: {c: 0 for c in cats} for r in cats}
    for r, c in zip(row_labels, col_labels):
        if r in table and c in table[r]:
            table[r][c] += 1
    return table
