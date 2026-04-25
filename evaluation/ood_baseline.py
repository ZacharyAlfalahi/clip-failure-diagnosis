"""
Layer F — OOD baseline comparison.

The full pipeline routes events using cross-model signals, a quality gate,
duplication check, and tag-trust scoring.  This layer tests whether a simpler
out-of-distribution (OOD) detector — flagging events whose CLIP confidence
falls below the cohort mean — captures the same failure candidates.

Baseline definition
-------------------
ood_flag(event) returns True when model_signals.clip_confidence is below the
mean clip_confidence across all events that have a model_signals block.
Events that lack model_signals entirely are treated as flagged (conservative:
missing signals = unknown signal = potential OOD).

OOD routing vocabulary
-----------------------
The OOD baseline produces a binary verdict:
    flagged     → "send_to_review"  (unusual, needs human attention)
    not flagged → "auto_accept"     (within normal confidence range)

This is mapped to the same three-category space used by Layer C
(auto_accept / send_to_review / discard) so kappa and the contingency table
are directly comparable.  The OOD baseline never emits "discard" because it
has no mechanism to rule an event fully invalid — only the full agent does
that via the quality gate.

The agent's five-decision vocabulary is normalised to the same three-category
space using normalise_agent_decision() from routing_baseline.py.

Comparison outputs
------------------
run_ood_comparison() returns:
  - ood_threshold         — mean clip_confidence used as the flag cutoff
  - n_flagged / flag_rate — how many events the OOD baseline flags
  - ood_routing           — routing counts under the OOD baseline
  - agent_routing         — normalised agent routing counts
  - agreement_rate        — fraction where both systems agree
  - kappa                 — Cohen's kappa between OOD baseline and agent
  - contingency_table     — 3×3 table (OOD decision × agent decision)
  - per_event             — per-event breakdown for inspection

Assumptions
-----------
1. The OOD flag threshold is the mean, not the median or a fixed percentile.
   This makes approximately half of events flagged by construction on any
   symmetric distribution.  A one-sided flag rate near 50% is therefore
   expected and not a sign of an over-sensitive detector.
2. Events missing model_signals are treated as flagged.  In the current
   dataset all 100 events have model_signals, so this has no effect; the
   assumption is documented for future partial-signal runs.
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

from evaluation.routing_baseline import (
    ROUTING_CATEGORIES,
    cohen_kappa,
    normalise_agent_decision,
)


# ---------------------------------------------------------------------------
# OOD flag
# ---------------------------------------------------------------------------

def _mean_clip_confidence(events: list[dict]) -> float | None:
    """Return mean clip_confidence across events that have model_signals."""
    vals = [
        e["model_signals"]["clip_confidence"]
        for e in events
        if isinstance(e.get("model_signals"), dict)
        and "clip_confidence" in e["model_signals"]
    ]
    return statistics.mean(vals) if vals else None


def ood_route(clip_confidence: float | None, threshold: float) -> str:
    """
    Route one event under the OOD baseline.

    Parameters
    ----------
    clip_confidence : float | None
        model_signals.clip_confidence for the event.  None → flagged.
    threshold : float
        Mean clip_confidence across the cohort.

    Returns
    -------
    "send_to_review" if below threshold (flagged as OOD),
    "auto_accept"    otherwise.
    """
    if clip_confidence is None or clip_confidence < threshold:
        return "send_to_review"
    return "auto_accept"


# ---------------------------------------------------------------------------
# Main comparison
# ---------------------------------------------------------------------------

def run_ood_comparison(events: list[dict]) -> dict[str, Any]:
    """
    Compare the OOD CLIP-confidence baseline against the full agent on all
    events.

    Parameters
    ----------
    events : list[dict]
        Raw event dicts from events.json.

    Returns
    -------
    dict with keys:
        n                    — number of events
        n_with_signals       — events that have a model_signals block
        ood_threshold        — mean clip_confidence (flag cutoff)
        threshold_note       — human-readable description of the threshold
        n_flagged            — events flagged as OOD
        flag_rate            — n_flagged / n
        ood_routing          — Counter for OOD routing decisions
        agent_routing        — Counter for normalised agent decisions
        agreement_rate       — fraction where both systems agree
        kappa                — Cohen's kappa result dict (see routing_baseline)
        contingency_table    — dict[ood_decision → dict[agent_decision → count]]
        per_event            — list[dict] with per-event details
        note                 — interpretation guidance
    """
    n = len(events)
    if n == 0:
        return {
            "n": 0,
            "n_with_signals": 0,
            "ood_threshold": None,
            "threshold_note": "no events",
            "n_flagged": 0,
            "flag_rate": 0.0,
            "ood_routing": {},
            "agent_routing": {},
            "agreement_rate": 0.0,
            "kappa": cohen_kappa([], []),
            "contingency_table": {},
            "per_event": [],
            "note": "",
        }

    threshold = _mean_clip_confidence(events)
    n_with_signals = sum(
        1 for e in events if isinstance(e.get("model_signals"), dict)
    )

    ood_decisions: list[str] = []
    agent_decisions: list[str] = []
    per_event: list[dict] = []

    for e in events:
        eid = e.get("event_id", "unknown")
        ms = e.get("model_signals") or {}
        clip_conf = ms.get("clip_confidence")

        o_dec = ood_route(clip_conf, threshold) if threshold is not None else "send_to_review"
        raw_agent = (e.get("agent_decision") or {}).get("decision")
        a_dec = normalise_agent_decision(raw_agent)

        ood_decisions.append(o_dec)
        agent_decisions.append(a_dec)

        per_event.append({
            "event_id":              eid,
            "clip_confidence":       clip_conf,
            "ood_flagged":           o_dec == "send_to_review",
            "ood_decision":          o_dec,
            "agent_decision_raw":    raw_agent,
            "agent_decision_norm":   a_dec,
            "agreement":             o_dec == a_dec,
        })

    ood_counts   = Counter(ood_decisions)
    agent_counts = Counter(agent_decisions)
    n_flagged    = ood_counts.get("send_to_review", 0)
    agreement    = sum(1 for r in per_event if r["agreement"])

    kappa_result = cohen_kappa(ood_decisions, agent_decisions)

    cats = list(ROUTING_CATEGORIES)
    table: dict[str, dict[str, int]] = {r: {c: 0 for c in cats} for r in cats}
    for o, a in zip(ood_decisions, agent_decisions):
        if o in table and a in table[o]:
            table[o][a] += 1

    return {
        "n":            n,
        "n_with_signals": n_with_signals,
        "ood_threshold": round(threshold, 4) if threshold is not None else None,
        "threshold_note": (
            "mean clip_confidence across events with model_signals; "
            "events below this value are flagged as OOD"
        ),
        "n_flagged":    n_flagged,
        "flag_rate":    round(n_flagged / n, 4),
        "ood_routing":  {c: ood_counts.get(c, 0) for c in cats},
        "agent_routing": {c: agent_counts.get(c, 0) for c in cats},
        "agreement_rate": round(agreement / n, 4),
        "kappa":          kappa_result,
        "contingency_table": table,
        "per_event":      per_event,
        "note": (
            "The OOD baseline flags ~50% of events by construction (threshold = cohort mean). "
            "Low kappa vs the agent indicates the agent's additional stages "
            "(quality gate, duplication check, tag-trust) contribute routing signal "
            "beyond raw CLIP confidence alone."
        ),
    }
