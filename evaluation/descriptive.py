"""
Layer A — Descriptive statistics for the failure-auditing pipeline.

Operates on raw event dicts (as loaded from events.json) so it does not
require the Streamlit/Pydantic stack to be importable.  All functions return
plain dicts that are safe to serialise to JSON.
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _summary_stats(values: list[float]) -> dict[str, Any]:
    """Return count, mean, std, min, p25, median, p75, max for a float list."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None,
                "min": None, "p25": None, "median": None, "p75": None, "max": None}
    sorted_v = sorted(values)
    p25 = sorted_v[max(0, int(0.25 * n) - 1)]
    p75 = sorted_v[min(n - 1, int(0.75 * n))]
    return {
        "n": n,
        "mean": round(statistics.mean(values), 4),
        "std": round(statistics.pstdev(values), 4),
        "min": round(sorted_v[0], 4),
        "p25": round(p25, 4),
        "median": round(statistics.median(values), 4),
        "p75": round(p75, 4),
        "max": round(sorted_v[-1], 4),
    }


def _histogram(values: list[float], bins: list[tuple[str, float, float]]) -> dict[str, int]:
    """Bin a list of floats into named ranges; right edge is exclusive except last."""
    counts: dict[str, int] = {label: 0 for label, _, _ in bins}
    for v in values:
        for label, lo, hi in bins:
            if lo <= v < hi:
                counts[label] += 1
                break
        else:
            # Catch exactly-1.0 values in the last bucket
            last_label = bins[-1][0]
            counts[last_label] += 1
    return counts


def _safe_get(d: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
    return d


# ---------------------------------------------------------------------------
# Sub-section computers
# ---------------------------------------------------------------------------

def _route_distribution(events: list[dict]) -> dict[str, Any]:
    """Agent routing decisions and annotation states."""
    n = len(events)

    decisions = Counter(
        _safe_get(e, "agent_decision", "decision", default="unknown")
        for e in events
    )
    states = Counter(e.get("annotation_state", "unknown") for e in events)

    # Tagging-pipeline route from agent_decision.retrieval_route (llm / history / low_similarity)
    tag_routes = Counter(
        _safe_get(e, "agent_decision", "retrieval_route", "route", default="")
        for e in events
    )

    # Failure-agent route (known_failure / rag_diagnosis / novel_failure)
    failure_routes = Counter(
        _safe_get(e, "failure_diagnosis", "route", default="")
        for e in events
        if e.get("failure_diagnosis")
    )

    def _pct(c: Counter) -> dict[str, dict]:
        return {
            k: {"count": v, "pct": round(v / max(n, 1), 4)}
            for k, v in sorted(c.items(), key=lambda x: -x[1])
        }

    return {
        "agent_decision": _pct(decisions),
        "annotation_state": _pct(states),
        "tagging_pipeline_route": _pct(tag_routes),
        "failure_agent_route": _pct(failure_routes),
    }


def _failure_candidate_stats(events: list[dict]) -> dict[str, Any]:
    """Failure-path coverage: how many events reached failure auditing."""
    n = len(events)
    failure_events = [e for e in events if e.get("failure_diagnosis")]
    no_diag_but_signals = [
        e for e in events
        if e.get("model_signals") and not e.get("failure_diagnosis")
    ]

    candidate_rate = round(len(failure_events) / max(n, 1), 4)

    # Diagnosis completeness among failure candidates
    complete = sum(
        1 for e in failure_events
        if _safe_get(e, "failure_diagnosis", "causal_summary", default="")
    )
    coverage = round(complete / max(len(failure_events), 1), 4)

    return {
        "total_events": n,
        "failure_candidates": len(failure_events),
        "failure_candidate_rate": candidate_rate,
        "has_model_signals": len(failure_events) + len(no_diag_but_signals),
        "diagnosis_complete": complete,
        "diagnosis_coverage": coverage,
        "note": (
            "No failure-path data in this dataset — pipeline was run in tag mode, "
            "not audit mode. Re-run pipeline.py --mode audit to populate model_signals "
            "and failure_diagnosis fields."
        ) if len(failure_events) == 0 else None,
    }


def _failure_mode_frequency(events: list[dict]) -> dict[str, Any]:
    """Per failure-mode-tag counts and co-occurrence pairs."""
    all_tags: list[str] = []
    for e in events:
        diag = e.get("failure_diagnosis")
        if diag:
            all_tags.extend(diag.get("failure_tags", []))

    tag_counts = Counter(all_tags)

    # Also count proposed scene tags (always available)
    proposed_tag_counts = Counter(
        t
        for e in events
        for t in _safe_get(e, "tag_proposal", "proposed_tags", default=[])
    )

    return {
        "failure_mode_tags": dict(tag_counts.most_common()),
        "proposed_scene_tags": dict(proposed_tag_counts.most_common()),
        "total_failure_tag_assignments": len(all_tags),
        "note": (
            "failure_mode_tags is empty because no audit-mode data is present."
        ) if not all_tags else None,
    }


def _severity_distribution(events: list[dict]) -> dict[str, Any]:
    """Severity histogram and summary stats (failure-path only)."""
    severities = [
        e["failure_diagnosis"]["severity"]
        for e in events
        if e.get("failure_diagnosis") and e["failure_diagnosis"].get("severity") is not None
    ]

    BINS = [
        ("0.0–0.2", 0.0, 0.2),
        ("0.2–0.4", 0.2, 0.4),
        ("0.4–0.6", 0.4, 0.6),
        ("0.6–0.8", 0.6, 0.8),
        ("0.8–1.0", 0.8, 1.01),
    ]

    return {
        "summary": _summary_stats(severities),
        "histogram": _histogram(severities, BINS) if severities else {},
        "escalated_count": sum(1 for s in severities if s >= 0.70),
        "note": "No severity data — run pipeline.py --mode audit." if not severities else None,
    }


def _confidence_distributions(events: list[dict]) -> dict[str, Any]:
    """Agent confidence and tag-proposal confidence summaries."""
    agent_confs = [
        e["agent_decision"]["confidence"]
        for e in events
        if _safe_get(e, "agent_decision", "confidence") is not None
    ]
    tag_confs = [
        e["tag_proposal"]["confidence"]
        for e in events
        if _safe_get(e, "tag_proposal", "confidence") is not None
    ]

    CONF_BINS = [
        ("low (0.0–0.25)", 0.0, 0.25),
        ("medium (0.25–0.55)", 0.25, 0.55),
        ("high (0.55–1.0)", 0.55, 1.01),
    ]

    return {
        "agent_confidence": {
            "summary": _summary_stats(agent_confs),
            "histogram": _histogram(agent_confs, CONF_BINS),
        },
        "tag_proposal_confidence": {
            "summary": _summary_stats(tag_confs),
            "histogram": _histogram(tag_confs, CONF_BINS),
        },
    }


def _signal_summaries(events: list[dict]) -> dict[str, Any]:
    """CLIP/SAM signal summaries, split by agent routing decision."""
    TIER1 = [
        "clip_confidence",
        "clip_entropy",
        "clip_neighbourhood_purity",
        "sam_iou_score",
        "sam_stability_score",
    ]
    TIER2 = [
        "clip_retrieval_instability",
        "sam_prompt_sensitivity",
        "sam_fragmentation_index",
    ]
    DISAGREEMENT = ["clip_sam_boundary_disagreement"]

    def _collect(field: str, source_key: str, events_subset: list[dict]) -> list[float]:
        vals = []
        for e in events_subset:
            src = e.get(source_key) or {}
            v = src.get(field)
            if v is not None:
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    pass
        return vals

    events_with_signals = [e for e in events if e.get("model_signals")]

    if not events_with_signals:
        return {
            "note": (
                "No model_signals present in this dataset. "
                "Run pipeline.py --mode audit to generate signal data."
            ),
            "by_route": {},
            "overall": {},
        }

    # Group by agent decision for split summary
    by_decision: dict[str, list[dict]] = {}
    for e in events_with_signals:
        dec = _safe_get(e, "agent_decision", "decision", default="unknown")
        by_decision.setdefault(dec, []).append(e)

    def _signal_block(subset: list[dict]) -> dict[str, Any]:
        block: dict[str, Any] = {}
        for f in TIER1:
            block[f] = _summary_stats(_collect(f, "model_signals", subset))
        for f in TIER2:
            vals = _collect(f, "model_signals", subset)
            if vals:
                block[f] = _summary_stats(vals)
        for f in DISAGREEMENT:
            block[f] = _summary_stats(_collect(f, "cross_model_disagreement", subset))
        return block

    return {
        "overall": _signal_block(events_with_signals),
        "by_route": {dec: _signal_block(subset) for dec, subset in by_decision.items()},
    }


def _neighbour_similarity_stats(events: list[dict]) -> dict[str, Any]:
    """Distribution of retrieved-neighbour similarity scores."""
    all_sims: list[float] = []
    top_sims: list[float] = []  # highest similarity per event

    for e in events:
        neighbours = e.get("retrieved_neighbours") or []
        event_sims = [
            n["similarity_score"]
            for n in neighbours
            if n.get("similarity_score") is not None
        ]
        all_sims.extend(event_sims)
        if event_sims:
            top_sims.append(max(event_sims))

    SIM_BINS = [
        ("<0.35 rare", 0.0, 0.35),
        ("0.35–0.70 low", 0.35, 0.70),
        ("0.70–0.80 medium", 0.70, 0.80),
        ("0.80–0.96 high", 0.80, 0.96),
        ("≥0.96 near-duplicate", 0.96, 1.01),
    ]

    return {
        "all_neighbour_sims": {
            "summary": _summary_stats(all_sims),
            "histogram": _histogram(all_sims, SIM_BINS),
        },
        "top_sim_per_event": {
            "summary": _summary_stats(top_sims),
            "histogram": _histogram(top_sims, SIM_BINS),
        },
    }


def _quality_gate_stats(events: list[dict]) -> dict[str, Any]:
    """Quality gate pass/fail breakdown and failure reasons."""
    quality_checks = [
        _safe_get(e, "agent_decision", "quality_check")
        for e in events
        if _safe_get(e, "agent_decision", "quality_check")
    ]

    passed = sum(1 for qc in quality_checks if qc.get("passed"))
    failed = len(quality_checks) - passed

    failure_reasons = Counter(
        qc.get("reason", "unknown")
        for qc in quality_checks
        if not qc.get("passed")
    )

    coverages = []
    widths = []
    heights = []
    for qc in quality_checks:
        m = qc.get("metrics") or {}
        if m.get("detection_coverage") is not None:
            coverages.append(float(m["detection_coverage"]))
        if m.get("image_width"):
            widths.append(float(m["image_width"]))
        if m.get("image_height"):
            heights.append(float(m["image_height"]))

    return {
        "total_checked": len(quality_checks),
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / max(len(quality_checks), 1), 4),
        "failure_reasons": dict(failure_reasons.most_common()),
        "detection_coverage": _summary_stats(coverages),
        "image_width": _summary_stats(widths),
        "image_height": _summary_stats(heights),
    }


def _duplication_stats(events: list[dict]) -> dict[str, Any]:
    """Retrieval route stats (status, max/avg similarity) — formerly duplication_check."""
    dup_checks = [
        _safe_get(e, "agent_decision", "retrieval_route")
        for e in events
        if _safe_get(e, "agent_decision", "retrieval_route")
    ]

    statuses = Counter(dc.get("status", "unknown") for dc in dup_checks)
    max_sims = [dc["max_similarity"] for dc in dup_checks if dc.get("max_similarity") is not None]
    avg_sims = [dc["avg_similarity"] for dc in dup_checks if dc.get("avg_similarity") is not None]

    return {
        "status_counts": dict(statuses.most_common()),
        "max_similarity": _summary_stats(max_sims),
        "avg_similarity": _summary_stats(avg_sims),
    }


def _tag_trust_stats(events: list[dict]) -> dict[str, Any]:
    """Tag trust stage distribution and agreement scores."""
    tt_checks = [
        _safe_get(e, "agent_decision", "tag_trust")
        for e in events
        if _safe_get(e, "agent_decision", "tag_trust")
    ]

    statuses = Counter(tt.get("status", "unknown") for tt in tt_checks)
    agreements = [tt["tag_agreement"] for tt in tt_checks if tt.get("tag_agreement") is not None]
    confidences = [tt["confidence"] for tt in tt_checks if tt.get("confidence") is not None]

    return {
        "status_counts": dict(statuses.most_common()),
        "tag_agreement": _summary_stats(agreements),
        "llm_confidence": _summary_stats(confidences),
    }


def _feature_stats(events: list[dict]) -> dict[str, Any]:
    """Object count and scene density distributions."""
    object_counts = [
        int(e["features"]["object_count"])
        for e in events
        if e.get("features") and e["features"].get("object_count") is not None
    ]
    densities = [
        float(e["features"]["scene_density"])
        for e in events
        if e.get("features") and e["features"].get("scene_density") is not None
    ]
    areas = [
        float(e["features"]["avg_object_area"])
        for e in events
        if e.get("features") and e["features"].get("avg_object_area") is not None
    ]
    category_counts = [
        len(e["features"].get("unique_categories", []))
        for e in events
        if e.get("features")
    ]

    return {
        "object_count": _summary_stats([float(x) for x in object_counts]),
        "scene_density": _summary_stats(densities),
        "avg_object_area": _summary_stats(areas),
        "unique_category_count": _summary_stats([float(x) for x in category_counts]),
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def compute_descriptive_stats(events: list[dict]) -> dict[str, Any]:
    """
    Compute all Layer-A descriptive statistics from a list of raw event dicts.

    Parameters
    ----------
    events : list[dict]
        Raw dicts as loaded from events.json.

    Returns
    -------
    dict
        Nested dict of statistics, safe for JSON serialisation.
    """
    return {
        "total_events": len(events),
        "route_distribution": _route_distribution(events),
        "failure_candidate_stats": _failure_candidate_stats(events),
        "failure_mode_frequency": _failure_mode_frequency(events),
        "severity_distribution": _severity_distribution(events),
        "confidence_distributions": _confidence_distributions(events),
        "signal_summaries": _signal_summaries(events),
        "neighbour_similarity": _neighbour_similarity_stats(events),
        "quality_gate": _quality_gate_stats(events),
        "duplication": _duplication_stats(events),
        "tag_trust": _tag_trust_stats(events),
        "features": _feature_stats(events),
    }
