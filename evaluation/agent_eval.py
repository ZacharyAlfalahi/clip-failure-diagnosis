"""Agent Pipeline Evaluation
============================
Adapted from eval-harness for the updated agentic routing pipeline.

Reads batch_results.json (the pipeline's primary output) and evaluates
routing decisions, signal discrimination, confidence calibration, and
retrieval quality without re-running the model.

Layers
------
  A — Descriptive statistics (route distribution, signals, confidence)
  B — Sanity / consistency checks (routing coherence, bounded values)
  C — Routing baseline (threshold-only vs full agent, Cohen's kappa)
  D — Learning curve (simulated from batch order, single-run caveat)
  E — Human-agent agreement (Cohen's kappa, requires review_actions.json)
  F — OOD baseline (CLIP confidence flag vs agent routing)
  G — Failure tag coverage (full 7-tag taxonomy + geometry types)
  H — Signal discrimination (CLIP + interpretability vs routing decision)
  I — Confidence calibration (distribution, variance flag, bins)
  J — Geometry signal traceability (hypothesis testing per type)
  K — Retrieval quality (similarity-based, from agent_result.retrieval_route)

Usage
-----
    python -m evaluation.agent_eval
    python -m evaluation.agent_eval --batch batch_results.json
    python -m evaluation.agent_eval --batch b.json --reviews review_actions.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

try:
    from scipy.stats import mannwhitneyu as _mannwhitneyu
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DECISION_HIGH_CONF: float = 0.55
DECISION_LOW_CONF: float = 0.25

ROUTING_CATEGORIES: tuple[str, ...] = ("auto_accept", "send_to_review", "discard")

_NORMALISE_DECISION: dict[str, str] = {
    "auto_accept":          "auto_accept",
    "send_to_review":       "send_to_review",
    "discard":              "discard",
    "auto_failure_tag":     "auto_accept",
    "novel_failure_review": "send_to_review",
}

# Geometry failure types from interpretability.geometry_failure_type
GEOMETRY_TYPES: list[str] = ["OOD", "BOUNDARY", "AMBIGUOUS"]

# Full 7-tag failure taxonomy from schemas.py (failure_diagnosis.tags)
FAILURE_TAXONOMY: list[str] = [
    "OOD_FAILURE",
    "BOUNDARY_FAILURE",
    "ZERO_SHOT_CONFUSION",
    "FINE_GRAINED_CONFUSION",
    "SCALE_MISMATCH",
    "LOW_TEXTURE_REGION",
    "LIGHTING_EXTREME",
]

# Which tags are assigned by rule vs LLM-only
# All 7 tags are now rule-based from interpretability signals.
# SCALE_MISMATCH, LOW_TEXTURE_REGION, LIGHTING_EXTREME use failure_layer
# as the primary discriminator — calibrated to actual signal percentiles.
RULE_BASED_TAGS: set[str] = {
    "OOD_FAILURE", "BOUNDARY_FAILURE", "ZERO_SHOT_CONFUSION", "FINE_GRAINED_CONFUSION",
    "SCALE_MISMATCH", "LOW_TEXTURE_REGION", "LIGHTING_EXTREME",
}
LLM_ONLY_TAGS: set[str] = set()  # LLM now generates explanation only, not tags

# CLIP + interpretability signals present in new pipeline
CLIP_SIGNALS: list[str] = [
    "clip_confidence",
    "clip_entropy",
    "clip_neighbourhood_purity",
    "clip_margin",
]

INTERP_SIGNALS: list[str] = [
    "failure_layer",
    "mean_neighbour_distance",
    "neighbourhood_purity",
    "local_density",
]

ALL_SIGNALS: list[str] = CLIP_SIGNALS + INTERP_SIGNALS

N_TESTS: int = len(ALL_SIGNALS)
ALPHA_FAMILY: float = 0.05
ALPHA_PER_TEST: float = ALPHA_FAMILY / N_TESTS

NOVEL_FAILURE_DECISION: str = "novel_failure_review"

DOMINANCE_THRESHOLD: float = 0.80
LOW_VARIANCE_THRESHOLD: float = 0.01
N_CALIB_BINS: int = 10
BIN_WIDTH: float = 1.0 / N_CALIB_BINS


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_batch(path: str) -> list[dict]:
    if not os.path.exists(path):
        print(f"  '{path}' not found. Run the pipeline first.")
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("results", data) if isinstance(data, dict) else data


def _load_review_actions(path: str) -> list[dict]:
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------

def _get(d: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
    return d


def _summary_stats(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "median": None, "max": None}
    sv = sorted(values)
    return {
        "n":      n,
        "mean":   round(statistics.mean(values), 4),
        "std":    round(statistics.pstdev(values), 4),
        "min":    round(sv[0], 4),
        "median": round(statistics.median(values), 4),
        "max":    round(sv[-1], 4),
    }


def _agent_decision(rec: dict) -> str | None:
    return _get(rec, "agent_result", "decision")


def _agent_confidence(rec: dict) -> float | None:
    v = _get(rec, "agent_result", "confidence")
    return float(v) if v is not None else None


def _clip_signal(rec: dict, field: str) -> float | None:
    v = _get(rec, "model_signals", field)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _interp_signal(rec: dict, field: str) -> float | None:
    v = _get(rec, "interpretability", field)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _get_signal(rec: dict, field: str) -> float | None:
    if field in CLIP_SIGNALS:
        return _clip_signal(rec, field)
    return _interp_signal(rec, field)


def _geometry_type(rec: dict) -> str | None:
    return _get(rec, "interpretability", "geometry_failure_type")


def _failure_tags(rec: dict) -> frozenset[str]:
    """Return the set of failure tags assigned to a record (may be empty)."""
    raw = _get(rec, "failure_diagnosis", "tags") or []
    return frozenset(t for t in raw if isinstance(t, str))


def _normalise(decision: str | None) -> str:
    if decision is None:
        return "send_to_review"
    return _NORMALISE_DECISION.get(decision, "send_to_review")


# ---------------------------------------------------------------------------
# Cohen's kappa (self-contained, no module dependency)
# ---------------------------------------------------------------------------

def _cohen_kappa(
    rater_a: list[str],
    rater_b: list[str],
    categories: tuple[str, ...] = ROUTING_CATEGORIES,
) -> dict[str, Any]:
    n = len(rater_a)
    if n == 0 or len(rater_a) != len(rater_b):
        return {"kappa": None, "agreement_rate": None, "n": n, "confusion_matrix": {},
                "interpretation": "no data", "p_observed": None, "p_expected": None}

    cats = list(categories)
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    matrix = [[0] * k for _ in range(k)]
    for a, b in zip(rater_a, rater_b):
        i, j = idx.get(a, -1), idx.get(b, -1)
        if i >= 0 and j >= 0:
            matrix[i][j] += 1

    p_o = sum(matrix[i][i] for i in range(k)) / n
    row_tot = [sum(matrix[i]) for i in range(k)]
    col_tot = [sum(matrix[i][j] for i in range(k)) for j in range(k)]
    p_e = sum((row_tot[i] / n) * (col_tot[i] / n) for i in range(k))

    if abs(1.0 - p_e) < 1e-12:
        kappa_val: float | None = 1.0 if p_o >= 1.0 else None
    else:
        kappa_val = (p_o - p_e) / (1.0 - p_e)

    def _interp(kv: float | None) -> str:
        if kv is None:
            return "undefined"
        if kv < 0.0:
            return "less than chance"
        if kv < 0.20:
            return "slight"
        if kv < 0.40:
            return "fair"
        if kv < 0.60:
            return "moderate"
        if kv < 0.80:
            return "substantial"
        return "almost perfect"

    return {
        "kappa":          round(kappa_val, 4) if kappa_val is not None else None,
        "agreement_rate": round(p_o, 4),
        "n":              n,
        "confusion_matrix": {cats[i]: {cats[j]: matrix[i][j] for j in range(k)} for i in range(k)},
        "interpretation": _interp(kappa_val),
        "p_observed":     round(p_o, 4),
        "p_expected":     round(p_e, 4),
    }


# ---------------------------------------------------------------------------
# Mann-Whitney U helper
# ---------------------------------------------------------------------------

def _mann_whitney(x: list[float], y: list[float]) -> dict[str, Any]:
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return {"u_statistic": None, "p_value_raw": None, "rank_biserial_r": None,
                "computable": False, "note": "one or both groups empty"}
    if not _SCIPY_AVAILABLE:
        return {"u_statistic": None, "p_value_raw": None, "rank_biserial_r": None,
                "computable": False, "note": "scipy not available"}
    if len(set(x + y)) == 1:
        return {"u_statistic": n1 * n2 / 2, "p_value_raw": 1.0, "rank_biserial_r": 0.0,
                "computable": True, "note": "all values identical"}
    res = _mannwhitneyu(x, y, alternative="two-sided")
    u1 = res.statistic
    r_rb = (2.0 * u1) / (n1 * n2) - 1.0
    return {"u_statistic": round(u1, 2), "p_value_raw": float(res.pvalue),
            "rank_biserial_r": round(r_rb, 4), "computable": True, "note": ""}


def _effect_label(r: float | None) -> str:
    if r is None:
        return "unknown"
    a = abs(r)
    if a < 0.10:
        return "negligible"
    if a < 0.30:
        return "small"
    if a < 0.50:
        return "medium"
    return "large"


def _direction(r: float | None) -> str:
    if r is None:
        return "unknown"
    if abs(r) < 0.02:
        return "no_difference"
    return "higher_in_failure" if r > 0 else "lower_in_failure"


# ===========================================================================
# Layer A — Descriptive statistics
# ===========================================================================

def layer_a_descriptive(records: list[dict]) -> dict[str, Any]:
    """Route distribution, confidence, signal summaries, retrieval quality."""
    n = len(records)
    if n == 0:
        return {"n": 0, "note": "no records"}

    # Route distribution
    decisions = Counter(_agent_decision(r) for r in records)
    norm_decisions = Counter(_normalise(_agent_decision(r)) for r in records)
    geo_types = Counter(_geometry_type(r) for r in records if _geometry_type(r))
    routes = Counter(_get(r, "agent_result", "route") for r in records
                     if _get(r, "agent_result", "route"))
    annotation_states = Counter(_get(r, "agent_result", "annotation_state") for r in records
                                 if _get(r, "agent_result", "annotation_state"))

    def _pct(c: Counter) -> dict:
        return {k: {"count": v, "pct": round(v / max(n, 1), 4)}
                for k, v in sorted(c.items(), key=lambda x: -x[1])}

    # Confidence distribution
    confs = [_agent_confidence(r) for r in records if _agent_confidence(r) is not None]
    llm_confs = [float(v) for r in records
                 if (v := _get(r, "agent_result", "llm_confidence")) is not None]
    quality_scores = [float(v) for r in records
                      if (v := _get(r, "agent_result", "quality_score")) is not None]
    evidence_strengths = [float(v) for r in records
                          if (v := _get(r, "agent_result", "evidence_strength")) is not None]

    # CLIP signal summaries by routing decision
    def _signals_by_decision(recs: list[dict]) -> dict[str, Any]:
        by_dec: dict[str, list[dict]] = {}
        for rec in recs:
            dec = _agent_decision(rec) or "unknown"
            by_dec.setdefault(dec, []).append(rec)
        result = {}
        for dec, subset in by_dec.items():
            result[dec] = {
                sig: _summary_stats([v for r in subset if (v := _get_signal(r, sig)) is not None])
                for sig in ALL_SIGNALS
            }
        return result

    # Retrieval route stats (agent_result.top_failure_similarity + agent_result.route)
    retrieval_statuses = Counter(
        _get(r, "agent_result", "route")
        for r in records
        if _get(r, "agent_result", "route")
    )
    max_sims = [float(v) for r in records
                if (v := _get(r, "agent_result", "top_failure_similarity")) is not None]

    # Signal missingness (all records)
    signal_missingness: dict[str, dict] = {}
    for sig in ALL_SIGNALS:
        n_present = sum(1 for r in records if _get_signal(r, sig) is not None)
        signal_missingness[sig] = {
            "n_present":    n_present,
            "n_missing":    n - n_present,
            "n_total":      n,
            "present_rate": round(n_present / max(n, 1), 4),
        }

    # Failure candidates
    n_failures = sum(1 for r in records if r.get("is_failure_candidate"))
    failures = [r for r in records if r.get("is_failure_candidate")]

    # Failure rate by class (features.ground_truth_label)
    class_totals:   Counter = Counter()
    class_failures: Counter = Counter()
    for r in records:
        label = _get(r, "features", "ground_truth_label")
        if label is None:
            continue
        label = str(label)
        class_totals[label] += 1
        if r.get("is_failure_candidate"):
            class_failures[label] += 1
    failure_rate_by_class = sorted(
        [
            {
                "class":        label,
                "total":        class_totals[label],
                "failures":     class_failures.get(label, 0),
                "successes":    class_totals[label] - class_failures.get(label, 0),
                "failure_rate": round(class_failures.get(label, 0) / class_totals[label], 4),
            }
            for label in class_totals
        ],
        key=lambda x: (-x["failure_rate"], -x["total"]),
    )

    # Failure diagnosis severity (failure_diagnosis.severity, failures only)
    diag_severities = [
        float(v) for r in failures
        if (v := _get(r, "failure_diagnosis", "severity")) is not None
    ]
    sev_stats = _summary_stats(diag_severities)
    sev_buckets: dict[str, int] = {"high_ge_0.7": 0, "medium_0.4_0.7": 0, "low_lt_0.4": 0}
    for s in diag_severities:
        if s >= 0.7:
            sev_buckets["high_ge_0.7"] += 1
        elif s >= 0.4:
            sev_buckets["medium_0.4_0.7"] += 1
        else:
            sev_buckets["low_lt_0.4"] += 1

    # Failure layer distribution (interpretability.failure_layer, failures only)
    layer_counts: Counter = Counter()
    n_inconclusive = 0
    for r in failures:
        lv = _get(r, "interpretability", "failure_layer")
        if lv is None:
            n_inconclusive += 1
        else:
            try:
                layer_counts[int(lv)] += 1
            except (TypeError, ValueError):
                n_inconclusive += 1

    return {
        "n": n,
        "failure_candidate_rate": round(n_failures / n, 4),
        "n_failure_candidates": n_failures,
        "route_distribution": {
            "raw_decisions":        _pct(decisions),
            "normalised_decisions": _pct(norm_decisions),
            "routing_route":        _pct(routes),
            "annotation_state":     _pct(annotation_states),
        },
        "geometry_type_distribution": _pct(geo_types),
        "confidence": {
            "agent_confidence":    _summary_stats(confs),
            "llm_confidence":      _summary_stats(llm_confs),
            "quality_score":       _summary_stats(quality_scores),
            "evidence_strength":   _summary_stats(evidence_strengths),
        },
        "signal_summaries_by_decision": _signals_by_decision(records),
        "retrieval_route": {
            "status_counts":  dict(retrieval_statuses.most_common()),
            "max_similarity": _summary_stats(max_sims),
        },
        "failure_diagnosis_severity": {
            "n_with_severity": len(diag_severities),
            **sev_stats,
            "buckets": sev_buckets,
        },
        "failure_layer_distribution": {
            "by_layer":       dict(sorted(layer_counts.items())),
            "n_inconclusive": n_inconclusive,
        },
        "signal_missingness":    signal_missingness,
        "failure_rate_by_class": failure_rate_by_class,
    }


# ===========================================================================
# Layer B — Sanity checks
# ===========================================================================

# Valid annotation states per decision
_ALLOWED_STATES: dict[str, set[str]] = {
    "auto_accept":          {"auto_accepted", "reviewed"},
    "auto_failure_tag":     {"auto_failure_tagged", "reviewed", "failure_confirmed"},
    "send_to_review":       {"human_review", "reviewed", "discarded", "near_duplicate",
                             "rare_case", "edge_case"},
    "novel_failure_review": {"novel_failure", "reviewed", "discarded"},
    "discard":              {"human_review", "discarded"},
}


def layer_b_sanity(records: list[dict]) -> dict[str, Any]:
    """Routing coherence, bounded values, and structural integrity."""
    violations: list[dict] = []

    for rec in records:
        eid = rec.get("image_path", "unknown")
        decision = _agent_decision(rec)
        annotation_state = _get(rec, "agent_result", "annotation_state")

        # Routing coherence
        if decision and annotation_state:
            allowed = _ALLOWED_STATES.get(decision, set())
            if allowed and annotation_state not in allowed:
                violations.append({
                    "image": eid, "check": "routing_coherence",
                    "severity": "warning",
                    "detail": f"decision={decision} but annotation_state={annotation_state} not in {allowed}",
                })

        # Bounded confidence [0, 1]
        conf = _agent_confidence(rec)
        if conf is not None and not (0.0 <= conf <= 1.0):
            violations.append({"image": eid, "check": "confidence_range",
                                "severity": "error", "detail": f"confidence={conf} outside [0,1]"})

        # Auto-accept requires confidence >= threshold
        if decision == "auto_accept" and conf is not None and conf < DECISION_HIGH_CONF:
            violations.append({"image": eid, "check": "auto_accept_confidence_floor",
                                "severity": "warning",
                                "detail": f"auto_accept with confidence={conf:.3f} < {DECISION_HIGH_CONF}"})

        # Severity bounded [0, 1]
        sev = _get(rec, "agent_result", "severity")
        if sev is not None:
            try:
                sev_f = float(sev)
                if not (0.0 <= sev_f <= 1.0):
                    violations.append({"image": eid, "check": "severity_range",
                                       "severity": "error", "detail": f"severity={sev_f} outside [0,1]"})
            except (TypeError, ValueError):
                pass

        # CLIP signals bounded [0, 1]
        for sig in ["clip_confidence", "clip_neighbourhood_purity"]:
            v = _clip_signal(rec, sig)
            if v is not None and not (0.0 <= v <= 1.0001):
                violations.append({"image": eid, "check": f"signal_range_{sig}",
                                   "severity": "warning", "detail": f"{sig}={v:.4f} outside [0,1]"})

        # is_failure_candidate must be bool/int
        ifc = rec.get("is_failure_candidate")
        if ifc is not None and not isinstance(ifc, (bool, int)):
            violations.append({"image": eid, "check": "is_failure_candidate_type",
                               "severity": "error", "detail": f"type={type(ifc).__name__}"})

    error_count   = sum(1 for v in violations if v["severity"] == "error")
    warning_count = sum(1 for v in violations if v["severity"] == "warning")

    return {
        "n_violations": len(violations),
        "n_errors":     error_count,
        "n_warnings":   warning_count,
        "pass": error_count == 0,
        "violations": violations,
        "note": (
            f"{error_count} errors, {warning_count} warnings across {len(records)} records. "
            "Errors indicate definitive schema violations; warnings indicate surprising but "
            "not impossible states (e.g. post-review annotation transitions)."
        ),
    }


# ===========================================================================
# Layer C — Routing baseline
# ===========================================================================

def _threshold_route(confidence: float | None) -> str:
    """Route using raw agent_confidence alone, bypassing all agent stages."""
    if confidence is None:
        return "send_to_review"
    if confidence >= DECISION_HIGH_CONF:
        return "auto_accept"
    if confidence >= DECISION_LOW_CONF:
        return "send_to_review"
    return "discard"


def layer_c_routing_baseline(records: list[dict]) -> dict[str, Any]:
    """Compare threshold-only baseline vs full agent on routing decisions."""
    n = len(records)
    if n == 0:
        return {"n": 0, "note": "no records"}

    baseline_decs: list[str] = []
    agent_decs_raw: list[str] = []
    agent_decs_norm: list[str] = []

    for rec in records:
        conf = _agent_confidence(rec)
        b_dec = _threshold_route(conf)
        raw_dec = _agent_decision(rec)
        a_dec = _normalise(raw_dec)

        baseline_decs.append(b_dec)
        agent_decs_raw.append(raw_dec or "unknown")
        agent_decs_norm.append(a_dec)

    b_counts = Counter(baseline_decs)
    a_counts_raw  = Counter(agent_decs_raw)
    a_counts_norm = Counter(agent_decs_norm)

    b_workload = round(b_counts.get("auto_accept", 0) / n, 4)
    a_workload = round(a_counts_norm.get("auto_accept", 0) / n, 4)
    agreement  = sum(1 for b, a in zip(baseline_decs, agent_decs_norm) if b == a)

    kappa = _cohen_kappa(baseline_decs, agent_decs_norm)

    cats = list(ROUTING_CATEGORIES)
    table: dict[str, dict[str, int]] = {r: {c: 0 for c in cats} for r in cats}
    for b, a in zip(baseline_decs, agent_decs_norm):
        if b in table and a in table[b]:
            table[b][a] += 1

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
        "kappa": kappa,
        "contingency_table": table,
        "note": (
            "delta_workload = agent - baseline. Negative = agent is more conservative. "
            "Kappa measures routing agreement beyond the threshold-only heuristic."
        ),
    }


# ===========================================================================
# Layer D — Learning curve (simulated)
# ===========================================================================

SIMULATION_DISCLAIMER: str = (
    "SIMULATION LIMITATION: This curve is computed over a single batch of records "
    "treated as an ordered arrival stream (by list position, since batch_results.json "
    "has no per-record timestamp). The FAISS index was built once on the full corpus, "
    "so similarity scores are fixed regardless of processing order. A genuine learning "
    "curve requires incremental pipeline runs with the failure library rebuilt between "
    "batches. A flat or noisy curve is expected on single-batch data."
)


def _linear_slope(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return round(num / den, 6) if abs(den) > 1e-12 else None


def _default_checkpoints(n: int) -> list[int]:
    candidates = [1, 5, 10, 20, 50, 100, 200, 300, 500]
    pts = [c for c in candidates if c <= n]
    if not pts or pts[-1] != n:
        pts.append(n)
    return pts


def layer_d_learning_curve(records: list[dict]) -> dict[str, Any]:
    """Simulated learning curve: running mean of retrieval similarity over batch order."""
    n = len(records)
    failure_recs = [r for r in records if r.get("is_failure_candidate")]

    cps = _default_checkpoints(n)

    # Retrieval quality: max_similarity from agent_result.retrieval_route
    max_sims: list[float | None] = [
        (lambda v: float(v) if v is not None else None)(
            _get(r, "agent_result", "retrieval_route", "max_similarity")
        )
        for r in records
    ]

    def _running_mean(values: list[float | None], checkpoints: list[int]) -> list[dict]:
        result = []
        for k in checkpoints:
            window = values[:k]
            data = [v for v in window if v is not None]
            result.append({
                "k": k,
                "mean_max_sim": round(statistics.mean(data), 4) if data else None,
                "n_with_data": len(data),
                "n_total": k,
            })
        return result

    retrieval_curve = _running_mean(max_sims, cps)

    rq_xs = [float(pt["k"]) for pt in retrieval_curve if pt["mean_max_sim"] is not None]
    rq_ys = [pt["mean_max_sim"] for pt in retrieval_curve if pt["mean_max_sim"] is not None]
    slope = _linear_slope(rq_xs, rq_ys)

    slope_interp = (
        "improving" if slope is not None and slope > 0.001
        else "declining" if slope is not None and slope < -0.001
        else "flat"
    )

    return {
        "total_records": n,
        "failure_candidates": len(failure_recs),
        "checkpoints": cps,
        "retrieval_quality_curve": retrieval_curve,
        "retrieval_quality_slope": slope,
        "slope_interpretation": slope_interp,
        "limitation": SIMULATION_DISCLAIMER,
        "note": (
            f"Retrieval quality over {n} records (batch order). "
            f"Slope={slope} ({slope_interp}). "
            f"{len(failure_recs)} failure candidates in batch."
        ),
    }


# ===========================================================================
# Layer E — Human-agent agreement (Cohen's kappa)
# ===========================================================================

_HUMAN_ACTION_MAP: dict[str, str] = {
    "approved":  "auto_accept",
    "modified":  "send_to_review",
    "discarded": "discard",
}


def layer_e_human_agent_kappa(records: list[dict], actions: list[dict]) -> dict[str, Any]:
    """Cohen's kappa between agent routing decisions and human review labels."""
    if not actions:
        return {
            "kappa": None, "n_paired": 0, "n_actions_loaded": 0,
            "agreement_rate": None, "confusion_matrix": {},
            "interpretation": "no data", "status": "no_labels",
            "message": (
                "No review actions loaded. Populate review_actions.json via the "
                "dashboard, then re-run with --reviews review_actions.json."
            ),
        }

    # Build lookup: image_path (or event_id) → record
    rec_map: dict[str, dict] = {}
    for r in records:
        key = r.get("image_path") or r.get("event_id")
        if key:
            rec_map[key] = r

    agent_cats: list[str] = []
    human_cats: list[str] = []
    paired: list[dict] = []
    skipped: list[dict] = []

    latest_action: dict[str, dict] = {}
    for a in actions:
        eid = a.get("event_id") or a.get("image_path")
        if not eid:
            continue
        existing = latest_action.get(eid)
        if existing is None or a.get("timestamp", "") >= existing.get("timestamp", ""):
            latest_action[eid] = a

    for eid, action in latest_action.items():
        rec = rec_map.get(eid)
        if rec is None:
            skipped.append({"id": eid, "reason": "id not found in batch_results"})
            continue
        raw_dec = _agent_decision(rec)
        agent_cat = _normalise(raw_dec)
        human_action = action.get("action")
        human_cat = _HUMAN_ACTION_MAP.get(human_action)
        if human_cat is None:
            skipped.append({"id": eid, "reason": f"unrecognised action '{human_action}'"})
            continue
        agent_cats.append(agent_cat)
        human_cats.append(human_cat)
        paired.append({
            "id": eid,
            "agent_decision_raw": raw_dec,
            "agent_category": agent_cat,
            "human_action": human_action,
            "human_category": human_cat,
            "agree": agent_cat == human_cat,
        })

    n_paired = len(paired)
    if n_paired == 0:
        return {
            "kappa": None, "n_paired": 0, "n_actions_loaded": len(actions),
            "n_skipped": len(skipped), "agreement_rate": None,
            "confusion_matrix": {}, "interpretation": "no data",
            "status": "insufficient_data",
            "message": f"{len(actions)} action(s) loaded but none could be paired.",
            "skipped": skipped,
        }

    kappa_result = _cohen_kappa(agent_cats, human_cats)
    status = "computed" if kappa_result["kappa"] is not None else "insufficient_data"

    # Per-category breakdown
    breakdown: dict[str, dict] = {}
    for cat in ROUTING_CATEGORIES:
        agent_pred = [r for r in paired if r["agent_category"] == cat]
        human_asgn = [r for r in paired if r["human_category"] == cat]
        tp = [r for r in paired if r["agent_category"] == cat and r["human_category"] == cat]
        breakdown[cat] = {
            "agent_predicted": len(agent_pred),
            "human_assigned":  len(human_asgn),
            "true_positive":   len(tp),
            "precision": round(len(tp) / max(len(agent_pred), 1), 4),
            "recall":    round(len(tp) / max(len(human_asgn), 1), 4),
        }

    return {
        "kappa":            kappa_result["kappa"],
        "n_paired":         n_paired,
        "n_actions_loaded": len(actions),
        "n_skipped":        len(skipped),
        "agreement_rate":   kappa_result["agreement_rate"],
        "confusion_matrix": kappa_result["confusion_matrix"],
        "interpretation":   kappa_result["interpretation"],
        "p_observed":       kappa_result["p_observed"],
        "p_expected":       kappa_result["p_expected"],
        "per_pair":         paired,
        "skipped":          skipped,
        "category_breakdown": breakdown,
        "status":  status,
        "message": (
            f"Kappa computed from {n_paired} pairs. "
            f"Interpretation: {kappa_result['interpretation']}."
        ),
    }


# ===========================================================================
# Layer F — OOD baseline
# ===========================================================================

def layer_f_ood_baseline(records: list[dict]) -> dict[str, Any]:
    """CLIP-confidence OOD flag vs full agent routing comparison."""
    n = len(records)
    if n == 0:
        return {"n": 0, "note": "no records"}

    # Compute mean clip_confidence as threshold
    clip_confs = [v for r in records if (v := _clip_signal(r, "clip_confidence")) is not None]
    threshold = statistics.mean(clip_confs) if clip_confs else None

    def _ood_route(clip_conf: float | None, thr: float | None) -> str:
        if thr is None or clip_conf is None or clip_conf < thr:
            return "send_to_review"
        return "auto_accept"

    ood_decs: list[str] = []
    agent_decs: list[str] = []
    per_rec: list[dict] = []

    for rec in records:
        clip_conf = _clip_signal(rec, "clip_confidence")
        o_dec = _ood_route(clip_conf, threshold)
        raw_dec = _agent_decision(rec)
        a_dec = _normalise(raw_dec)

        ood_decs.append(o_dec)
        agent_decs.append(a_dec)
        per_rec.append({
            "image": rec.get("image_path"),
            "clip_confidence": clip_conf,
            "ood_flagged": o_dec == "send_to_review",
            "ood_decision": o_dec,
            "agent_decision_raw": raw_dec,
            "agent_decision_norm": a_dec,
            "agreement": o_dec == a_dec,
        })

    ood_counts   = Counter(ood_decs)
    agent_counts = Counter(agent_decs)
    n_flagged    = ood_counts.get("send_to_review", 0)
    agreement    = sum(1 for r in per_rec if r["agreement"])
    kappa = _cohen_kappa(ood_decs, agent_decs)

    cats = list(ROUTING_CATEGORIES)
    table: dict[str, dict[str, int]] = {r: {c: 0 for c in cats} for r in cats}
    for o, a in zip(ood_decs, agent_decs):
        if o in table and a in table[o]:
            table[o][a] += 1

    return {
        "n": n,
        "n_with_clip_signal": len(clip_confs),
        "ood_threshold": round(threshold, 4) if threshold is not None else None,
        "threshold_note": "mean clip_confidence across records with signal data",
        "n_flagged": n_flagged,
        "flag_rate": round(n_flagged / n, 4),
        "ood_routing": {c: ood_counts.get(c, 0) for c in cats},
        "agent_routing": {c: agent_counts.get(c, 0) for c in cats},
        "agreement_rate": round(agreement / n, 4),
        "kappa": kappa,
        "contingency_table": table,
        "per_record": per_rec,
        "note": (
            "OOD baseline flags ~50% of records by construction (threshold = cohort mean). "
            "Low kappa vs agent indicates the agent's additional stages (retrieval history, "
            "LLM diagnosis, geometry analysis) contribute routing signal beyond CLIP alone."
        ),
    }


# ===========================================================================
# Layer G — Failure tag coverage (full taxonomy + geometry types)
# ===========================================================================

def _rule_based_tags_from_record(rec: dict) -> frozenset[str]:
    """Recompute what _tags_from_interpretability() would assign from stored signals.

    Mirrors pipeline_audit.py v5.0 logic — all 7 tags are rule-based.
    Thresholds calibrated to actual ImageNet-A signal percentiles:
      - FINE_GRAINED_CONFUSION: purity < median (0.068)
      - ZERO_SHOT_CONFUSION:    confidence < median (0.0129)
      - LIGHTING_EXTREME:       layer 0-1 + margin < p75 (0.0027)
      - LOW_TEXTURE_REGION:     layer 2-3
      - SCALE_MISMATCH:         layer 4-7 + mean_dist > p25 (0.195)
    """
    geo = _geometry_type(rec)
    tags: list[str] = []
    if geo == "OOD":
        tags.append("OOD_FAILURE")
    elif geo == "BOUNDARY":
        tags.append("BOUNDARY_FAILURE")

    # FINE_GRAINED_CONFUSION — purity below median
    purity = _get(rec, "interpretability", "neighbourhood_purity")
    if geo == "BOUNDARY" and purity is not None and purity < 0.068:
        tags.append("FINE_GRAINED_CONFUSION")

    # ZERO_SHOT_CONFUSION — confidence below median
    conf = _clip_signal(rec, "clip_confidence")
    if conf is not None and conf < 0.0129:
        tags.append("ZERO_SHOT_CONFUSION")

    # Layer-dependent visual tags
    layer = _get(rec, "interpretability", "failure_layer")
    margin = _clip_signal(rec, "clip_margin")
    mean_dist = _get(rec, "interpretability", "mean_neighbour_distance")

    if layer is not None:
        if layer <= 1:
            if margin is not None and margin < 0.0027:
                tags.append("LIGHTING_EXTREME")
        elif layer <= 3:
            tags.append("LOW_TEXTURE_REGION")
        elif layer <= 7:
            if mean_dist is not None and mean_dist > 0.195:
                tags.append("SCALE_MISMATCH")

    if not tags:
        tags = ["OOD_FAILURE"]
    return frozenset(tags)


def layer_g_geometry_coverage(records: list[dict]) -> dict[str, Any]:
    """Full 7-tag failure taxonomy coverage plus geometry type distribution."""
    n = len(records)
    failure_recs = [r for r in records if r.get("is_failure_candidate")]
    n_fail = len(failure_recs)

    # ---- Part 1: failure_diagnosis.tags (full 7-tag taxonomy) ----

    all_tag_sets: list[frozenset[str]] = [_failure_tags(r) for r in failure_recs]
    n_tagged = sum(1 for ts in all_tag_sets if ts)

    # Per-tag counts
    tag_counts: Counter = Counter()
    for ts in all_tag_sets:
        for t in ts:
            if t in FAILURE_TAXONOMY:
                tag_counts[t] += 1

    # Out-of-vocabulary tags (present in data but not in taxonomy)
    all_seen_tags: set[str] = set()
    for ts in all_tag_sets:
        all_seen_tags.update(ts)
    oov_tags = sorted(all_seen_tags - set(FAILURE_TAXONOMY))

    # Co-occurrence matrix (symmetric, diagonal = per-tag count)
    co_matrix: dict[str, dict[str, int]] = {
        t: {u: 0 for u in FAILURE_TAXONOMY} for t in FAILURE_TAXONOMY
    }
    for ts in all_tag_sets:
        in_vocab = [t for t in ts if t in FAILURE_TAXONOMY]
        for t in in_vocab:
            co_matrix[t][t] += 1
        for t_a, t_b in combinations(in_vocab, 2):
            co_matrix[t_a][t_b] += 1
            co_matrix[t_b][t_a] += 1

    # Always-co-occurring pairs
    always_pairs: list[dict] = []
    for t_a, t_b in combinations(FAILURE_TAXONOMY, 2):
        both   = sum(1 for ts in all_tag_sets if t_a in ts and t_b in ts)
        a_only = sum(1 for ts in all_tag_sets if t_a in ts and t_b not in ts)
        b_only = sum(1 for ts in all_tag_sets if t_b in ts and t_a not in ts)
        if both > 0 and a_only == 0 and b_only == 0:
            always_pairs.append({
                "tag_a": t_a, "tag_b": t_b, "count": both,
                "note": (
                    f"Always co-occur ({both} events). Never seen independently. "
                    "Cannot evaluate as separate signals on this dataset."
                ),
            })

    # Tag combination distribution
    combo_counter: Counter = Counter(ts for ts in all_tag_sets if ts)
    combo_dist = sorted(
        [{"tags": sorted(combo), "count": cnt,
          "fraction": round(cnt / max(n_fail, 1), 4)}
         for combo, cnt in combo_counter.items()],
        key=lambda x: -x["count"],
    )

    # Routing distribution per tag (which decisions do tagged records get?)
    routing_by_tag: dict[str, Counter] = {t: Counter() for t in FAILURE_TAXONOMY}
    for r in failure_recs:
        dec = _normalise(_agent_decision(r))
        for t in _failure_tags(r):
            if t in FAILURE_TAXONOMY:
                routing_by_tag[t][dec] += 1

    # Signal profiles per tag
    tag_signal_profiles: dict[str, dict[str, dict]] = {}
    for tag in FAILURE_TAXONOMY:
        tagged_recs = [r for r in failure_recs if tag in _failure_tags(r)]
        tag_signal_profiles[tag] = {
            sig: _summary_stats([v for r in tagged_recs if (v := _get_signal(r, sig)) is not None])
            for sig in ALL_SIGNALS
        }

    # ---- Part 2: interpretability.geometry_failure_type (OOD/BOUNDARY/AMBIGUOUS) ----

    geo_counts: Counter = Counter()
    for r in failure_recs:
        gt = _geometry_type(r)
        if gt:
            geo_counts[gt] += 1

    n_with_geo = sum(geo_counts.values())
    oov_geo = [t for t in geo_counts if t not in GEOMETRY_TYPES]

    routing_by_geo: dict[str, Counter] = {}
    for r in failure_recs:
        gt = _geometry_type(r)
        dec = _normalise(_agent_decision(r))
        if gt:
            routing_by_geo.setdefault(gt, Counter())[dec] += 1

    geo_signal_profiles: dict[str, dict[str, dict]] = {}
    for gt in GEOMETRY_TYPES:
        gt_recs = [r for r in failure_recs if _geometry_type(r) == gt]
        geo_signal_profiles[gt] = {
            sig: _summary_stats([v for r in gt_recs if (v := _get_signal(r, sig)) is not None])
            for sig in ALL_SIGNALS
        }

    absent_tags = [t for t in FAILURE_TAXONOMY if tag_counts.get(t, 0) == 0]
    absent_rule = [t for t in absent_tags if t in RULE_BASED_TAGS]
    absent_llm  = [t for t in absent_tags if t in LLM_ONLY_TAGS]

    # ---- Part 3: LLM faithfulness — rule-based vs actual tags ----
    # Records where geometry_failure_type or model_signals are available
    n_llm_eligible = 0
    n_llm_override = 0
    tag_additions: Counter = Counter()   # tags added by LLM vs rule-based
    tag_removals:  Counter = Counter()   # tags removed by LLM vs rule-based
    override_examples: list[dict] = []

    for r in failure_recs:
        # Only assess records where we can reconstruct rule-based tags
        if _geometry_type(r) is None and _get(r, "model_signals", "zero_shot_fail") is None:
            continue
        n_llm_eligible += 1
        expected = _rule_based_tags_from_record(r)
        actual   = _failure_tags(r) & set(RULE_BASED_TAGS)  # compare only rule-based domain
        if actual != expected:
            n_llm_override += 1
            added   = actual - expected
            removed = expected - actual
            for t in added:
                tag_additions[t] += 1
            for t in removed:
                tag_removals[t] += 1
            if len(override_examples) < 5:
                override_examples.append({
                    "image":    str(r.get("image_path", "?")).split("\\")[-1].split("/")[-1],
                    "geometry": _geometry_type(r),
                    "expected": sorted(expected),
                    "actual":   sorted(actual),
                    "added":    sorted(added),
                    "removed":  sorted(removed),
                })

    llm_faithfulness = {
        "n_eligible":      n_llm_eligible,
        "n_overrides":     n_llm_override,
        "override_rate":   round(n_llm_override / max(n_llm_eligible, 1), 4),
        "tags_added_by_llm":   dict(tag_additions.most_common()),
        "tags_removed_by_llm": dict(tag_removals.most_common()),
        "override_examples": override_examples,
        "note": (
            "Compares rule-based tag assignment (geometry_failure_type + model_signals) "
            "against the final failure_diagnosis.tags. LLM-only tags (SCALE_MISMATCH, "
            "LOW_TEXTURE_REGION, LIGHTING_EXTREME) are excluded from this comparison."
        ),
    }

    return {
        "n_total":             n,
        "n_failure_candidates": n_fail,

        # Full taxonomy coverage
        "taxonomy": FAILURE_TAXONOMY,
        "n_with_any_tag":      n_tagged,
        "tagging_rate":        round(n_tagged / max(n_fail, 1), 4),
        "per_tag": {
            t: {
                "count":       tag_counts.get(t, 0),
                "fraction":    round(tag_counts.get(t, 0) / max(n_fail, 1), 4),
                "present":     tag_counts.get(t, 0) > 0,
                "assignment":  "rule_based" if t in RULE_BASED_TAGS else "llm_only",
                "routing_distribution": dict(routing_by_tag[t].most_common()),
            }
            for t in FAILURE_TAXONOMY
        },
        "absent_tags":           absent_tags,
        "absent_rule_based":     absent_rule,
        "absent_llm_only":       absent_llm,
        "out_of_vocabulary_tags": oov_tags,
        "co_occurrence_matrix":  co_matrix,
        "always_co_occurring_pairs": always_pairs,
        "combination_distribution": combo_dist,
        "n_unique_combinations": len(combo_counter),
        "signal_profiles_by_tag": tag_signal_profiles,

        # Geometry type sub-section
        "geometry_types":        GEOMETRY_TYPES,
        "n_with_geometry_type":  n_with_geo,
        "per_geometry_type": {
            gt: {
                "count":    geo_counts.get(gt, 0),
                "fraction": round(geo_counts.get(gt, 0) / max(n_fail, 1), 4),
                "present":  geo_counts.get(gt, 0) > 0,
                "routing_distribution": dict(routing_by_geo.get(gt, Counter()).most_common()),
            }
            for gt in GEOMETRY_TYPES
        },
        "absent_geometry_types": [gt for gt in GEOMETRY_TYPES if geo_counts.get(gt, 0) == 0],
        "out_of_vocabulary_geo": oov_geo,
        "signal_profiles_by_geometry_type": geo_signal_profiles,

        # LLM faithfulness sub-section
        "llm_faithfulness": llm_faithfulness,

        "note": (
            f"{n_tagged}/{n_fail} failure candidates have at least one tag assigned. "
            f"Absent tags: {absent_tags or 'none'}. "
            + (f"Always-co-occurring pairs: {[(p['tag_a'], p['tag_b']) for p in always_pairs]}. " if always_pairs else "")
            + (f"Out-of-vocabulary tags in data: {oov_tags}. " if oov_tags else "")
            + f"LLM-only tags (SCALE_MISMATCH, LOW_TEXTURE_REGION, LIGHTING_EXTREME) "
            f"require Ollama to be available during pipeline run."
        ),
    }


# ===========================================================================
# Layer H — Signal discrimination
# ===========================================================================

def layer_h_signal_discrimination(records: list[dict]) -> dict[str, Any]:
    """Mann-Whitney U test: each signal vs novel_failure_review routing decision."""
    n_total = len(records)

    failure_recs:    list[dict] = []
    nonfailure_recs: list[dict] = []
    n_missing = 0
    nonfailure_decisions: set[str] = set()

    for rec in records:
        # Require at least one signal present
        has_signal = any(_get_signal(rec, s) is not None for s in ALL_SIGNALS)
        if not has_signal:
            n_missing += 1
            continue
        dec = _agent_decision(rec) or "unknown"
        if dec == NOVEL_FAILURE_DECISION:
            failure_recs.append(rec)
        else:
            nonfailure_recs.append(rec)
            nonfailure_decisions.add(dec)

    n1, n2 = len(failure_recs), len(nonfailure_recs)

    power_note = (
        f"Failure group (novel_failure_review) n={n1}, non-failure n={n2}. "
        f"Bonferroni-corrected alpha = {ALPHA_FAMILY}/{N_TESTS} = {ALPHA_PER_TEST:.5f}. "
        f"Small group sizes reduce power; effect size (rank-biserial r) should be "
        f"interpreted alongside p-values."
    )

    if n1 == 0 or n2 == 0:
        return {
            "n_total": n_total, "n_failure": n1, "n_nonfailure": n2,
            "n_missing_signals": n_missing,
            "power_note": power_note,
            "results": {s: {"computable": False, "note": "insufficient data"} for s in ALL_SIGNALS},
            "significant_signals": [], "n_significant": 0, "ranked_by_effect": [],
            "note": "Cannot run: one group is empty.",
        }

    per_signal: dict[str, Any] = {}
    for sig in ALL_SIGNALS:
        f_vals  = [v for r in failure_recs    if (v := _get_signal(r, sig)) is not None]
        nf_vals = [v for r in nonfailure_recs if (v := _get_signal(r, sig)) is not None]
        mw = _mann_whitney(f_vals, nf_vals)
        p_raw       = mw["p_value_raw"]
        p_corrected = min(p_raw * N_TESTS, 1.0) if p_raw is not None else None
        r_rb        = mw["rank_biserial_r"]
        significant = p_corrected is not None and p_corrected < ALPHA_FAMILY

        per_signal[sig] = {
            "failure_stats":      _summary_stats(f_vals),
            "nonfailure_stats":   _summary_stats(nf_vals),
            "u_statistic":        mw["u_statistic"],
            "p_value_raw":        round(p_raw, 6) if p_raw is not None else None,
            "p_value_corrected":  round(p_corrected, 6) if p_corrected is not None else None,
            "rank_biserial_r":    r_rb,
            "effect_size_label":  _effect_label(r_rb),
            "direction":          _direction(r_rb),
            "significant_corrected": bool(significant),
            "computable":         mw["computable"],
            "note":               mw["note"],
            "power_limited": bool(r_rb is not None and not significant and abs(r_rb) >= 0.20),
        }

    significant_list = [s for s in ALL_SIGNALS if per_signal[s].get("significant_corrected")]
    ranked = sorted(
        [{"signal": s, "rank_biserial_r": per_signal[s]["rank_biserial_r"],
          "abs_r": abs(per_signal[s]["rank_biserial_r"]) if per_signal[s]["rank_biserial_r"] is not None else 0.0,
          "effect_size_label": per_signal[s]["effect_size_label"],
          "direction": per_signal[s]["direction"],
          "p_value_corrected": per_signal[s]["p_value_corrected"],
          "significant_corrected": per_signal[s]["significant_corrected"]}
         for s in ALL_SIGNALS if per_signal[s].get("rank_biserial_r") is not None],
        key=lambda x: x["abs_r"], reverse=True,
    )

    n_power_limited = sum(1 for s in ALL_SIGNALS if per_signal[s].get("power_limited"))

    return {
        "n_total":           n_total,
        "n_failure":         n1,
        "n_nonfailure":      n2,
        "n_missing_signals": n_missing,
        "failure_group":     NOVEL_FAILURE_DECISION,
        "nonfailure_group":  sorted(nonfailure_decisions),
        "n_signals_tested":  N_TESTS,
        "bonferroni_alpha":  round(ALPHA_PER_TEST, 6),
        "power_note":        power_note,
        "results":           per_signal,
        "significant_signals": significant_list,
        "n_significant":     len(significant_list),
        "ranked_by_effect":  ranked,
        "note": (
            f"{len(significant_list)} of {N_TESTS} signals pass Bonferroni-corrected "
            f"significance (alpha={ALPHA_FAMILY}, per-test p<{ALPHA_PER_TEST:.5f}). "
            f"{n_power_limited} show |r|>=0.20 but below significance — likely real "
            f"effects masked by small group sizes."
        ),
    }


# ===========================================================================
# Layer I — Confidence calibration
# ===========================================================================

def _bin_label(i: int) -> str:
    lo, hi = i * BIN_WIDTH, (i + 1) * BIN_WIDTH
    return f"[{lo:.1f}, 1.0]" if i == N_CALIB_BINS - 1 else f"[{lo:.1f}, {hi:.1f})"


def _assign_bin(conf: float) -> int:
    return min(int(conf / BIN_WIDTH), N_CALIB_BINS - 1)


def layer_i_confidence_calibration(records: list[dict]) -> dict[str, Any]:
    """Distribution and calibration of agent_result.confidence."""
    conf_decision: list[tuple[float, str]] = []
    n_missing = 0

    for rec in records:
        c = _agent_confidence(rec)
        d = _agent_decision(rec) or "unknown"
        if c is None:
            n_missing += 1
        else:
            conf_decision.append((c, d))

    n_with = len(conf_decision)
    if n_with == 0:
        return {"n_total": len(records), "n_with_confidence": 0,
                "n_missing_confidence": n_missing, "note": "No confidence data."}

    all_confs = [c for c, _ in conf_decision]
    overall = _summary_stats(all_confs)

    grouped: dict[str, list[float]] = defaultdict(list)
    for c, d in conf_decision:
        grouped[d].append(c)
    by_decision = {dec: _summary_stats(vals) for dec, vals in sorted(grouped.items())}

    value_counts: Counter = Counter(all_confs)
    dominant_value, dominant_count = value_counts.most_common(1)[0]
    dominant_fraction = dominant_count / n_with
    variance = overall.get("std", 0.0) or 0.0
    variance_val = variance ** 2

    if dominant_fraction >= DOMINANCE_THRESHOLD:
        variance_flag, severity = True, "degenerate"
        flag_reason = (
            f"{dominant_fraction:.1%} of records share confidence={dominant_value:.4f}. "
            f"The confidence formula collapses to a constant for the dominant routing class, "
            f"making it insensitive to input difficulty."
        )
    elif variance_val < LOW_VARIANCE_THRESHOLD:
        variance_flag, severity = True, "low_variance"
        flag_reason = f"Variance={variance_val:.6f} < threshold {LOW_VARIANCE_THRESHOLD}."
    else:
        variance_flag, severity = False, "none"
        flag_reason = f"Variance={variance_val:.6f}, dominant fraction={dominant_fraction:.1%}. No flag."

    overall_failure_rate = sum(1 for _, d in conf_decision if d == NOVEL_FAILURE_DECISION) / n_with

    bin_counts   = [0] * N_CALIB_BINS
    bin_failures = [0] * N_CALIB_BINS
    for c, d in conf_decision:
        b = _assign_bin(c)
        bin_counts[b] += 1
        if d == NOVEL_FAILURE_DECISION:
            bin_failures[b] += 1

    calib_bins = [
        {
            "bin_index":        i,
            "bin_label":        _bin_label(i),
            "bin_lo":           round(i * BIN_WIDTH, 1),
            "bin_hi":           round((i + 1) * BIN_WIDTH, 1),
            "bin_midpoint":     round(i * BIN_WIDTH + BIN_WIDTH / 2, 2),
            "n_events":         bin_counts[i],
            "n_failure_routed": bin_failures[i],
            "failure_rate":     round(bin_failures[i] / bin_counts[i], 4) if bin_counts[i] > 0 else None,
        }
        for i in range(N_CALIB_BINS)
    ]

    n_empty_bins = sum(1 for b in calib_bins if b["n_events"] == 0)

    return {
        "n_total":               len(records),
        "n_with_confidence":     n_with,
        "n_missing_confidence":  n_missing,
        "overall":               overall,
        "by_decision":           by_decision,
        "dominant_value":        dominant_value,
        "dominant_value_count":  dominant_count,
        "dominant_value_fraction": round(dominant_fraction, 4),
        "variance_flag":         variance_flag,
        "variance_flag_severity": severity,
        "variance_flag_reason":  flag_reason,
        "calibration_bins":      calib_bins,
        "overall_failure_rate":  round(overall_failure_rate, 4),
        "note": (
            f"Variance flag: {severity}. {n_empty_bins}/{N_CALIB_BINS} bins empty. "
            f"Well-calibrated confidence should show declining failure_rate as confidence rises."
        ),
    }


# ===========================================================================
# Layer J — Tag signal traceability
# ===========================================================================

# Hypothesised signal → (tag, expected_direction) triples.
# Rule-based tags have direct signal triggers; LLM-only tags have no
# computable trigger, so no hypothesis is testable for them.
_TAG_HYPOTHESES: dict[str, tuple[str, str]] = {
    # OOD_FAILURE: geometry places it in sparse far-from-cluster region
    "mean_neighbour_distance": ("OOD_FAILURE",          "higher_in_tagged"),
    "neighbourhood_purity":    ("BOUNDARY_FAILURE",     "lower_in_tagged"),
    # ZERO_SHOT_CONFUSION: confidence below median (0.0129) — bottom 50%
    "clip_confidence":         ("ZERO_SHOT_CONFUSION",  "lower_in_tagged"),
    "clip_entropy":            ("ZERO_SHOT_CONFUSION",  "higher_in_tagged"),
    # FINE_GRAINED_CONFUSION: purity below median (0.068) — bottom 50% of BOUNDARY
    "clip_neighbourhood_purity": ("FINE_GRAINED_CONFUSION", "lower_in_tagged"),
    # LOW_TEXTURE_REGION: layer 2-3 — earlier layer than LIGHTING or SCALE
    "failure_layer":           ("LOW_TEXTURE_REGION",   "lower_in_tagged"),
    # SCALE_MISMATCH: layer 4-7 + high mean_dist
    "mean_neighbour_distance": ("SCALE_MISMATCH",       "higher_in_tagged"),
}

# Also test geometry types as an independent section
_GEO_HYPOTHESES: dict[str, tuple[str, str]] = {
    "mean_neighbour_distance": ("OOD",      "higher_in_target"),
    "neighbourhood_purity":    ("BOUNDARY", "lower_in_target"),
    "clip_entropy":            ("BOUNDARY", "higher_in_target"),
    "clip_confidence":         ("OOD",      "lower_in_target"),
}


def _run_hypothesis(
    sig: str,
    target_recs: list[dict],
    other_recs: list[dict],
    expected_dir: str,
    n_hyp: int,
) -> dict[str, Any]:
    """Run one Mann-Whitney test and classify the outcome."""
    t_vals = [v for r in target_recs if (v := _get_signal(r, sig)) is not None]
    o_vals = [v for r in other_recs  if (v := _get_signal(r, sig)) is not None]

    mw = _mann_whitney(t_vals, o_vals)
    p_raw  = mw["p_value_raw"]
    p_corr = min(p_raw * n_hyp, 1.0) if p_raw is not None else None
    r_rb   = mw["rank_biserial_r"]
    significant = p_corr is not None and p_corr < ALPHA_FAMILY

    if r_rb is None or abs(r_rb) < 0.02:
        obs_dir = "no_difference"
    else:
        obs_dir = "higher_in_tagged" if r_rb > 0 else "lower_in_tagged"

    exp_key = expected_dir
    if abs(r_rb or 0) < 0.10:
        outcome = "absent"
    elif obs_dir == exp_key:
        outcome = "confirmed" if significant else "direction_only"
    else:
        outcome = "reversed"

    return {
        "n_target":           len(t_vals),
        "n_other":            len(o_vals),
        "target_stats":       _summary_stats(t_vals),
        "other_stats":        _summary_stats(o_vals),
        "u_statistic":        mw["u_statistic"],
        "p_value_raw":        round(p_raw, 6) if p_raw is not None else None,
        "p_value_corrected":  round(p_corr, 6) if p_corr is not None else None,
        "rank_biserial_r":    r_rb,
        "effect_size_label":  _effect_label(r_rb),
        "observed_direction": obs_dir,
        "expected_direction": expected_dir,
        "significant_corrected": bool(significant),
        "hypothesis_outcome": outcome,
        "computable":         mw["computable"],
    }


def layer_j_geometry_traceability(records: list[dict]) -> dict[str, Any]:
    """
    Test whether the signals that define each failure tag actually discriminate
    tagged records from untagged ones (tag-level), and geometry types from each
    other (geometry-level).
    """
    failure_recs = [r for r in records if r.get("is_failure_candidate")]
    n_total = len(records)
    n_fail  = len(failure_recs)

    # Filter to records with at least one signal
    recs_with_signals = [r for r in failure_recs
                         if any(_get_signal(r, s) is not None for s in ALL_SIGNALS)]
    n_missing = n_fail - len(recs_with_signals)

    # ---- Part 1: Tag-level traceability (failure_diagnosis.tags) ----
    n_hyp_tag = len(_TAG_HYPOTHESES)

    tag_results: dict[str, dict] = {}
    for sig, (tag, expected_dir) in _TAG_HYPOTHESES.items():
        tagged = [r for r in recs_with_signals if tag in _failure_tags(r)]
        other  = [r for r in recs_with_signals if tag not in _failure_tags(r)]
        tag_results[sig] = {
            "tag": tag,
            **_run_hypothesis(sig, tagged, other, expected_dir, n_hyp_tag),
        }

    # LLM-only tags: report that no hypothesis is testable
    llm_only_report = {
        tag: {
            "assignment": "llm_only",
            "count": sum(1 for r in recs_with_signals if tag in _failure_tags(r)),
            "note": (
                f"No computable signal trigger defined for {tag}. "
                "Tag is assigned by the LLM based on causal reasoning; "
                "signal traceability cannot be evaluated without a domain-specific "
                "signal (e.g. texture detector for LOW_TEXTURE_REGION)."
            ),
        }
        for tag in LLM_ONLY_TAGS
    }

    tag_confirmed  = [s for s, v in tag_results.items() if v["hypothesis_outcome"] == "confirmed"]
    tag_dir_only   = [s for s, v in tag_results.items() if v["hypothesis_outcome"] == "direction_only"]
    tag_reversed   = [s for s, v in tag_results.items() if v["hypothesis_outcome"] == "reversed"]
    tag_absent     = [s for s, v in tag_results.items() if v["hypothesis_outcome"] == "absent"]

    # ---- Part 2: Geometry-type traceability (interpretability.geometry_failure_type) ----
    n_hyp_geo = len(_GEO_HYPOTHESES)

    geo_groups: dict[str, list[dict]] = {gt: [] for gt in GEOMETRY_TYPES}
    for r in recs_with_signals:
        gt = _geometry_type(r)
        if gt in GEOMETRY_TYPES:
            geo_groups[gt].append(r)

    geo_results: dict[str, dict] = {}
    for sig, (target_type, expected_dir) in _GEO_HYPOTHESES.items():
        target = geo_groups.get(target_type, [])
        other  = [r for gt, recs in geo_groups.items() if gt != target_type for r in recs]
        geo_results[sig] = {
            "target_type": target_type,
            **_run_hypothesis(sig, target, other, expected_dir, n_hyp_geo),
        }

    geo_confirmed = [s for s, v in geo_results.items() if v["hypothesis_outcome"] == "confirmed"]
    geo_dir_only  = [s for s, v in geo_results.items() if v["hypothesis_outcome"] == "direction_only"]
    geo_reversed  = [s for s, v in geo_results.items() if v["hypothesis_outcome"] == "reversed"]
    geo_absent    = [s for s, v in geo_results.items() if v["hypothesis_outcome"] == "absent"]

    geo_group_sizes = {gt: len(recs) for gt, recs in geo_groups.items()}

    return {
        "n_total":             n_total,
        "n_failure":           n_fail,
        "n_with_signals":      len(recs_with_signals),
        "n_missing_signals":   n_missing,

        # Tag-level results
        "tag_hypotheses":      _TAG_HYPOTHESES,
        "tag_results":         tag_results,
        "tag_confirmed":       tag_confirmed,
        "tag_direction_only":  tag_dir_only,
        "tag_reversed":        tag_reversed,
        "tag_absent":          tag_absent,
        "llm_only_tags":       llm_only_report,

        # Geometry-level results
        "geo_hypotheses":      _GEO_HYPOTHESES,
        "geo_results":         geo_results,
        "geo_group_sizes":     geo_group_sizes,
        "geo_confirmed":       geo_confirmed,
        "geo_direction_only":  geo_dir_only,
        "geo_reversed":        geo_reversed,
        "geo_absent":          geo_absent,

        "note": (
            f"Tag-level: {len(tag_confirmed)} confirmed, {len(tag_dir_only)} direction-only, "
            f"{len(tag_reversed)} reversed, {len(tag_absent)} absent "
            f"({n_hyp_tag} hypotheses, Bonferroni n={n_hyp_tag}). "
            f"Geo-level: {len(geo_confirmed)} confirmed, {len(geo_dir_only)} direction-only, "
            f"{len(geo_reversed)} reversed, {len(geo_absent)} absent "
            f"({n_hyp_geo} hypotheses). "
            f"All tags are rule-based — signal hypotheses testable for all 7 tags."
        ),
    }


# ===========================================================================
# Layer K — Retrieval quality
# ===========================================================================

def layer_k_retrieval_quality(records: list[dict]) -> dict[str, Any]:
    """Aggregate retrieval similarity analysis from agent_result.retrieval_route."""
    n = len(records)

    # Retrieval status distribution and similarity by route
    status_groups: dict[str, list[float]] = defaultdict(list)
    max_sims: list[float] = []

    for rec in records:
        route  = _get(rec, "agent_result", "route")
        top_sim = _get(rec, "agent_result", "top_failure_similarity")

        if top_sim is not None:
            max_sims.append(float(top_sim))
            if route:
                status_groups[route].append(float(top_sim))

    # Similarity by geometry type
    sim_by_geo: dict[str, list[float]] = {}
    for rec in records:
        gt  = _geometry_type(rec)
        ms  = _get(rec, "agent_result", "top_failure_similarity")
        if gt and ms is not None:
            sim_by_geo.setdefault(gt, []).append(float(ms))

    # Similarity by routing decision
    sim_by_decision: dict[str, list[float]] = {}
    for rec in records:
        dec = _agent_decision(rec) or "unknown"
        ms  = _get(rec, "agent_result", "top_failure_similarity")
        if ms is not None:
            sim_by_decision.setdefault(dec, []).append(float(ms))

    # Mann-Whitney: rag_diagnosis (history match) vs novel_failure similarity
    known_sims = status_groups.get("rag_diagnosis", [])
    novel_sims = [
        float(mss) for rec in records
        if (mss := _get(rec, "agent_result", "top_failure_similarity")) is not None
        and _get(rec, "agent_result", "route") == "novel_failure"
    ]
    mw_kn = _mann_whitney(known_sims, novel_sims)

    return {
        "n_total": n,
        "n_with_retrieval_data": len(max_sims),
        "max_similarity": _summary_stats(max_sims),
        "by_route": {
            status: {"n": len(sims), "mean_max_sim": _summary_stats(sims)}
            for status, sims in sorted(status_groups.items())
        },
        "by_geometry_type": {
            gt: _summary_stats(sims) for gt, sims in sorted(sim_by_geo.items())
        },
        "by_routing_decision": {
            dec: _summary_stats(sims) for dec, sims in sorted(sim_by_decision.items())
        },
        "known_vs_novel_similarity": {
            "n_known": len(known_sims),
            "n_novel": len(novel_sims),
            "mann_whitney": mw_kn,
            "note": (
                "Tests whether known_failure retrievals (high similarity = history match) "
                "have significantly higher similarity scores than novel_failure_review records "
                "(expected: known failures should retrieve closer neighbours)."
            ),
        },
        "note": (
            f"{len(max_sims)} records have retrieval data. "
            f"Mean max_similarity={_summary_stats(max_sims).get('mean', 'N/A')}. "
            f"Routing via history match (known_failure) expected to show higher similarity "
            f"than novel failures."
        ),
    }


# ===========================================================================
# Main entry point
# ===========================================================================

def _section(title: str) -> None:
    bar = "=" * (len(title) + 4)
    print(f"\n{bar}\n  {title}\n{bar}\n")


def _save(result: dict, name: str, output_dir: str) -> None:
    json_dir = os.path.join(output_dir, "jsons")
    os.makedirs(json_dir, exist_ok=True)
    path = os.path.join(json_dir, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"  Saved: {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Agent pipeline evaluation (Layers A-K).")
    parser.add_argument("--batch",      default="batch_results.json")
    parser.add_argument("--reviews",    default="",
                        help="Path to review_actions.json (optional, for Layer E kappa)")
    parser.add_argument("--output-dir", default="evaluation_outputs")
    parser.add_argument("--skip-b",  action="store_true", help="Skip sanity checks")
    parser.add_argument("--skip-e",  action="store_true", help="Skip human-agent kappa")
    args = parser.parse_args(argv)

    records = _load_batch(args.batch)
    if not records:
        print("No records loaded. Exiting.")
        return

    print(f"Loaded {len(records)} records from '{args.batch}'.")
    actions = _load_review_actions(args.reviews)
    if actions:
        print(f"Loaded {len(actions)} review actions from '{args.reviews}'.")

    results: dict[str, dict] = {}

    _section("Layer A — Descriptive Statistics")
    results["agent_eval_a_descriptive"] = layer_a_descriptive(records)
    _save(results["agent_eval_a_descriptive"], "agent_eval_a_descriptive", args.output_dir)

    if not args.skip_b:
        _section("Layer B — Sanity Checks")
        results["agent_eval_b_sanity"] = layer_b_sanity(records)
        _save(results["agent_eval_b_sanity"], "agent_eval_b_sanity", args.output_dir)
        b = results["agent_eval_b_sanity"]
        print(f"  Sanity: {'PASS' if b['pass'] else 'FAIL'} "
              f"({b['n_errors']} errors, {b['n_warnings']} warnings)")

    _section("Layer C — Routing Baseline")
    results["agent_eval_c_routing"] = layer_c_routing_baseline(records)
    _save(results["agent_eval_c_routing"], "agent_eval_c_routing", args.output_dir)
    c = results["agent_eval_c_routing"]
    print(f"  Workload reduction — agent: {c['agent']['workload_reduction']:.1%}, "
          f"baseline: {c['baseline']['workload_reduction']:.1%}, "
          f"delta: {c['delta_workload']:+.3f}")
    print(f"  Routing kappa: {c['kappa']['kappa']} ({c['kappa']['interpretation']})")

    _section("Layer D — Learning Curve (simulated)")
    results["agent_eval_d_learning"] = layer_d_learning_curve(records)
    _save(results["agent_eval_d_learning"], "agent_eval_d_learning", args.output_dir)
    d = results["agent_eval_d_learning"]
    print(f"  Retrieval slope: {d['retrieval_quality_slope']} ({d['slope_interpretation']})")

    if not args.skip_e:
        _section("Layer E — Human-Agent Kappa")
        results["agent_eval_e_kappa"] = layer_e_human_agent_kappa(records, actions)
        _save(results["agent_eval_e_kappa"], "agent_eval_e_kappa", args.output_dir)
        e = results["agent_eval_e_kappa"]
        print(f"  Status: {e['status']} | kappa={e['kappa']} | n_paired={e['n_paired']}")

    _section("Layer F — OOD Baseline")
    results["agent_eval_f_ood"] = layer_f_ood_baseline(records)
    _save(results["agent_eval_f_ood"], "agent_eval_f_ood", args.output_dir)
    f_res = results["agent_eval_f_ood"]
    print(f"  OOD threshold: {f_res['ood_threshold']} | flag rate: {f_res['flag_rate']:.1%}")
    print(f"  OOD vs agent kappa: {f_res['kappa']['kappa']} ({f_res['kappa']['interpretation']})")

    _section("Layer G — Failure Tag Coverage")
    results["agent_eval_g_geometry"] = layer_g_geometry_coverage(records)
    _save(results["agent_eval_g_geometry"], "agent_eval_g_geometry", args.output_dir)
    g = results["agent_eval_g_geometry"]
    print(f"  Tagged: {g['n_with_any_tag']}/{g['n_failure_candidates']} failure candidates")
    for tag in FAILURE_TAXONOMY:
        info = g["per_tag"][tag]
        mark = " (llm-only)" if tag in LLM_ONLY_TAGS else ""
        print(f"  {tag}: {info['count']} ({info['fraction']:.1%}){mark}")
    if g["absent_tags"]:
        print(f"  Absent: {g['absent_tags']}")
    if g["always_co_occurring_pairs"]:
        print(f"  Always co-occurring pairs: {[(p['tag_a'], p['tag_b']) for p in g['always_co_occurring_pairs']]}")

    _section("Layer H — Signal Discrimination")
    results["agent_eval_h_signals"] = layer_h_signal_discrimination(records)
    _save(results["agent_eval_h_signals"], "agent_eval_h_signals", args.output_dir)
    h = results["agent_eval_h_signals"]
    print(f"  Significant signals: {h['n_significant']}/{h['n_signals_tested']}")
    if h["ranked_by_effect"]:
        top = h["ranked_by_effect"][0]
        print(f"  Top signal: {top['signal']} (r={top['rank_biserial_r']}, {top['effect_size_label']})")

    _section("Layer I — Confidence Calibration")
    results["agent_eval_i_calibration"] = layer_i_confidence_calibration(records)
    _save(results["agent_eval_i_calibration"], "agent_eval_i_calibration", args.output_dir)
    i_res = results["agent_eval_i_calibration"]
    print(f"  Variance flag: {i_res.get('variance_flag_severity', 'N/A')} "
          f"(dominant={i_res.get('dominant_value_fraction', 0):.1%})")

    _section("Layer J — Tag Signal Traceability")
    results["agent_eval_j_traceability"] = layer_j_geometry_traceability(records)
    _save(results["agent_eval_j_traceability"], "agent_eval_j_traceability", args.output_dir)
    j = results["agent_eval_j_traceability"]
    print(f"  Tag-level: {len(j['tag_confirmed'])} confirmed, {len(j['tag_direction_only'])} direction-only, "
          f"{len(j['tag_reversed'])} reversed, {len(j['tag_absent'])} absent")
    print(f"  Geo-level: {len(j['geo_confirmed'])} confirmed, {len(j['geo_direction_only'])} direction-only, "
          f"{len(j['geo_reversed'])} reversed, {len(j['geo_absent'])} absent")
    print(f"  LLM-only tags (no testable hypothesis): {sorted(LLM_ONLY_TAGS)}")

    _section("Layer K — Retrieval Quality")
    results["agent_eval_k_retrieval"] = layer_k_retrieval_quality(records)
    _save(results["agent_eval_k_retrieval"], "agent_eval_k_retrieval", args.output_dir)
    k = results["agent_eval_k_retrieval"]
    print(f"  Records with retrieval data: {k['n_with_retrieval_data']}/{k['n_total']}")
    print(f"  Mean max_similarity: {k['max_similarity'].get('mean', 'N/A')}")

    print(f"\n[Agent Eval] All layers complete. Outputs in '{args.output_dir}/'")


if __name__ == "__main__":
    main()