"""
Layer I — Confidence calibration analysis.

The pipeline assigns a composite confidence score to every routing decision
via the agent_decision.confidence field.  This layer characterises how that
score is distributed, whether it separates routing outcomes, and whether the
calibration plot (confidence → empirical failure rate) is informative.

Confidence formula (from dashboard/agent.py):
    agent_confidence = 0.55 × llm_confidence
                     + 0.20 × quality_score
                     + 0.25 × evidence_strength

Calibration bins
----------------
The user specification requests "confidence decile" binning.  In the current
dataset, p10 through p80 all collapse to exactly 0.0 because 86% of events
have agent_decision.confidence = 0.0 (all novel_failure_review events).
Quantile-based deciles are therefore uninformative: a single bin would contain
86 events and nine bins would share the remaining 14.

Equal-width bins of width 0.10 covering [0, 1] are used instead.  This
preserves the shape of the distribution and makes the calibration plot
readable.  The choice is documented in the `bin_note` output field and in
the markdown report.

Near-zero variance flag
-----------------------
Two thresholds trigger the insensitivity flag:

    DOMINANCE_THRESHOLD = 0.80
        If >= 80% of events share a single confidence value, the formula
        is labelled "degenerate" — it is effectively a constant for the
        dominant routing class, not a graded measure of difficulty.

    LOW_VARIANCE_THRESHOLD = 0.01
        If population variance is below 0.01 but no single value dominates,
        the formula is labelled "low_variance" — it is insensitive to input
        variation even when no single value completely dominates.

In the current dataset both conditions are met simultaneously (variance =
0.0435 globally, but 86% of events share confidence = 0.0), so "degenerate"
takes precedence.  The global variance appears non-trivial because the small
cluster of non-zero values (max = 0.86) inflates the spread; the degenerate
check correctly identifies that the formula collapses to a single value for
the dominant routing class.

Assumptions
-----------
1.  agent_decision.confidence is used directly.  Events without an
    agent_decision block default to confidence = None and are excluded from
    all statistics (counted in n_missing_confidence).
2.  The "failure routing" outcome for calibration is novel_failure_review,
    consistent with Layers F, G, and H.
3.  The overall failure rate (base rate) used as the calibration reference
    line equals n_novel_failure_review / n_with_confidence.
4.  Bins are labelled by their midpoint for the calibration plot x-axis.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FAILURE_DECISION: str = "novel_failure_review"

# Variance / dominance thresholds for the insensitivity flag
DOMINANCE_THRESHOLD: float = 0.80      # fraction sharing one value → degenerate
LOW_VARIANCE_THRESHOLD: float = 0.01   # population variance below this → low_variance

# Equal-width calibration bins covering [0, 1]
N_BINS: int = 10
BIN_WIDTH: float = 1.0 / N_BINS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _summary(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {
            "n": 0, "mean": None, "std": None, "variance": None,
            "min": None, "median": None, "max": None, "p25": None, "p75": None,
        }
    sv = sorted(values)
    return {
        "n":        n,
        "mean":     round(statistics.mean(values), 4),
        "std":      round(statistics.pstdev(values), 4),
        "variance": round(statistics.pvariance(values), 6),
        "min":      round(sv[0], 4),
        "p25":      round(sv[max(0, int(0.25 * n) - 1)], 4),
        "median":   round(statistics.median(values), 4),
        "p75":      round(sv[min(n - 1, int(0.75 * n))], 4),
        "max":      round(sv[-1], 4),
    }


def _bin_label(i: int) -> str:
    lo = i * BIN_WIDTH
    hi = lo + BIN_WIDTH
    if i == N_BINS - 1:
        return f"[{lo:.1f}, 1.0]"
    return f"[{lo:.1f}, {hi:.1f})"


def _assign_bin(confidence: float) -> int:
    """Return bin index 0–9 for a confidence value in [0, 1]."""
    idx = int(confidence / BIN_WIDTH)
    return min(idx, N_BINS - 1)   # clamp 1.0 into last bin


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def compute_confidence_calibration(events: list[dict]) -> dict[str, Any]:
    """
    Characterise the agent_decision.confidence distribution and compute a
    calibration table mapping confidence bins to empirical failure routing rate.

    Parameters
    ----------
    events : list[dict]
        Raw event dicts from events.json.

    Returns
    -------
    dict with keys:
        n_total                — total events
        n_with_confidence      — events with a non-None confidence value
        n_missing_confidence   — events excluded (no confidence field)

        overall                — summary stats across all events with confidence
        by_decision            — per-routing-decision summary stats

        dominant_value         — most common single confidence value
        dominant_value_count   — how many events share it
        dominant_value_fraction— fraction of total
        variance_flag          — True if formula is insensitive
        variance_flag_severity — "degenerate" | "low_variance" | "none"
        variance_flag_reason   — human-readable explanation

        calibration_bins       — list of 10 equal-width bin dicts
        bin_note               — explains equal-width over quantile choice
        overall_failure_rate   — base rate (novel_failure_review / total)

        note                   — overall interpretation
    """
    n_total = len(events)

    # Extract confidence values and decisions
    conf_decision: list[tuple[float, str]] = []
    n_missing = 0

    for e in events:
        ad = e.get("agent_decision") or {}
        c  = ad.get("confidence")
        d  = ad.get("decision") or "unknown"
        if c is None:
            n_missing += 1
        else:
            conf_decision.append((float(c), d))

    n_with = len(conf_decision)
    all_confs = [c for c, _ in conf_decision]

    if n_with == 0:
        empty_bins = [
            {
                "bin_index":       i,
                "bin_label":       _bin_label(i),
                "bin_lo":          round(i * BIN_WIDTH, 1),
                "bin_hi":          round((i + 1) * BIN_WIDTH, 1),
                "bin_midpoint":    round(i * BIN_WIDTH + BIN_WIDTH / 2, 2),
                "n_events":        0,
                "n_failure_routed":0,
                "failure_rate":    None,
            }
            for i in range(N_BINS)
        ]
        return {
            "n_total": n_total,
            "n_with_confidence": 0,
            "n_missing_confidence": n_missing,
            "overall": _summary([]),
            "by_decision": {},
            "dominant_value": None,
            "dominant_value_count": 0,
            "dominant_value_fraction": 0.0,
            "variance_flag": False,
            "variance_flag_severity": "none",
            "variance_flag_reason": "No confidence data.",
            "calibration_bins": empty_bins,
            "bin_note": "",
            "overall_failure_rate": 0.0,
            "note": "No confidence data.",
        }

    # Overall stats
    overall = _summary(all_confs)

    # By-decision breakdown
    grouped: dict[str, list[float]] = defaultdict(list)
    for c, d in conf_decision:
        grouped[d].append(c)

    by_decision: dict[str, Any] = {
        dec: _summary(vals)
        for dec, vals in sorted(grouped.items())
    }

    # Dominance / variance flag
    value_counts: Counter = Counter(all_confs)
    dominant_value, dominant_count = value_counts.most_common(1)[0]
    dominant_fraction = dominant_count / n_with

    variance = overall["variance"] or 0.0

    if dominant_fraction >= DOMINANCE_THRESHOLD:
        variance_flag      = True
        severity           = "degenerate"
        flag_reason        = (
            f"{dominant_fraction:.1%} of events share confidence = {dominant_value:.4f}. "
            f"The confidence formula collapses to a constant for the dominant routing class "
            f"({FAILURE_DECISION}), making it insensitive to input difficulty within that group. "
            f"The formula is not functioning as a graded measure of certainty."
        )
    elif variance < LOW_VARIANCE_THRESHOLD:
        variance_flag      = True
        severity           = "low_variance"
        flag_reason        = (
            f"Population variance = {variance:.6f} < threshold {LOW_VARIANCE_THRESHOLD}. "
            f"Confidence scores cluster too tightly to discriminate event difficulty."
        )
    else:
        variance_flag      = False
        severity           = "none"
        flag_reason        = (
            f"Variance = {variance:.6f}, dominant value fraction = {dominant_fraction:.1%}. "
            f"No insensitivity flag triggered."
        )

    # Calibration bins
    overall_failure_rate = sum(
        1 for _, d in conf_decision if d == FAILURE_DECISION
    ) / n_with

    bin_event_counts:   list[int] = [0] * N_BINS
    bin_failure_counts: list[int] = [0] * N_BINS

    for c, d in conf_decision:
        b = _assign_bin(c)
        bin_event_counts[b]   += 1
        if d == FAILURE_DECISION:
            bin_failure_counts[b] += 1

    calibration_bins: list[dict[str, Any]] = []
    for i in range(N_BINS):
        n_ev  = bin_event_counts[i]
        n_fail = bin_failure_counts[i]
        calibration_bins.append({
            "bin_index":        i,
            "bin_label":        _bin_label(i),
            "bin_lo":           round(i * BIN_WIDTH, 1),
            "bin_hi":           round((i + 1) * BIN_WIDTH, 1),
            "bin_midpoint":     round(i * BIN_WIDTH + BIN_WIDTH / 2, 2),
            "n_events":         n_ev,
            "n_failure_routed": n_fail,
            "failure_rate":     round(n_fail / n_ev, 4) if n_ev > 0 else None,
        })

    # Check whether quantile deciles would have been degenerate
    sorted_c = sorted(all_confs)
    p80_val = sorted_c[min(int(0.80 * n_with), n_with - 1)]
    bin_note = (
        f"Equal-width bins (width = 0.10) are used instead of quantile-based "
        f"deciles because {dominant_fraction:.0%} of events share a single "
        f"confidence value ({dominant_value:.4f}), causing p10–p80 to all "
        f"collapse to {p80_val:.4f}. Quantile deciles would place {dominant_count} "
        f"events in one bin and distribute the remaining {n_with - dominant_count} "
        f"unevenly across nine bins, making the plot uninterpretable."
    )

    # Overall note
    n_empty_bins = sum(1 for b in calibration_bins if b["n_events"] == 0)
    note = (
        f"Variance flag: {severity}. "
        + (flag_reason if variance_flag else "")
        + f" {n_empty_bins} of {N_BINS} calibration bins are empty due to the "
        f"concentration of {dominant_count} events at confidence = {dominant_value:.4f}. "
        f"A well-calibrated confidence score should show declining failure_rate "
        f"as confidence increases; the current distribution does not permit this "
        f"assessment for the dominant routing class."
    )

    return {
        "n_total":               n_total,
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
        "calibration_bins":      calibration_bins,
        "bin_note":              bin_note,
        "overall_failure_rate":  round(overall_failure_rate, 4),
        "note":                  note,
    }
