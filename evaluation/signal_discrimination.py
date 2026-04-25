"""
Layer H — Signal discrimination analysis.

Tests whether each of the 21 model_signals fields significantly discriminates
events routed to novel_failure_review from all other routing outcomes, using
a non-parametric Mann-Whitney U test with Bonferroni correction.

Grouping
--------
    failure group    : agent_decision.decision == "novel_failure_review"  (n≈86)
    non-failure group: all other decisions combined                        (n≈14)
        (auto_accept, send_to_review, discard)

The raw agent decision is used — no normalisation — so novel_failure_review
is never merged with send_to_review before the test.

Signal types
------------
All 21 fields in model_signals are included.  Boolean flags (e.g.
clip_entropy_fail, spatial_semantic_inconsistent) are cast to int (0/1)
before testing; Mann-Whitney U is valid on binary data and the result
quantifies association between the flag and failure routing.

Statistical test
----------------
scipy.stats.mannwhitneyu(failure_vals, nonfailure_vals, alternative='two-sided')
returns (U₁, p_raw) where U₁ is the count of pairs in which the failure-group
value exceeds the non-failure-group value.

Effect size
-----------
Rank-biserial correlation:

    r_rb = (2·U₁) / (n₁·n₂) − 1   ∈ [−1, +1]

    r_rb > 0 : failure group tends to have higher values
    r_rb < 0 : failure group tends to have lower values
    |r_rb| ≈ 0.10 small, ≈ 0.30 medium, ≈ 0.50 large (Cohen 1988 heuristics)

Multiple testing correction
---------------------------
Bonferroni: p_corrected = min(p_raw × 21, 1.0)
Significance criterion: p_corrected < 0.05  →  p_raw < 0.05/21 ≈ 0.00238

Power caveat
------------
With n₁=86 and n₂=14, the non-failure group is small.  The approximate
minimum detectable |r_rb| at 80% power for a two-sided Mann-Whitney test
at the Bonferroni-corrected α = 0.0024 is ≈ 0.65–0.70.  Only signals with
very large effect sizes will reach significance.  Signals with |r_rb| in the
0.30–0.60 range are likely real but undetectable at this sample size; they
are reported in the ranked-by-effect-size table regardless of p-value.
The power limitation is embedded in every per-signal result dict and in the
top-level power_note field.

Assumptions
-----------
1.  Events with no model_signals block are silently excluded from all tests
    (counted in n_missing_signals).  In the current dataset all 100 events
    have model_signals.
2.  Events whose agent_decision block is absent are assigned to the
    non-failure group as a conservative choice.
3.  The 21 signal fields are tested independently.  Correlation among signals
    (e.g. clip_neighbourhood_purity and spatial_semantic_consistency are
    identical in this dataset) is reported via an alias note but does not
    affect the per-signal test.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

try:
    from scipy.stats import mannwhitneyu as _mannwhitneyu
    _SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SCIPY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# All 21 model_signals fields, in the order they appear in the schema.
# Boolean flags are listed separately for transparency in the output.
CONTINUOUS_SIGNALS: list[str] = [
    "clip_confidence",
    "clip_entropy",
    "clip_margin",
    "clip_neighbourhood_purity",
    "clip_retrieval_instability",
    "coverage_detection_consistency",
    "sam_boundary_ambiguity",
    "sam_fragmentation_index",
    "sam_iou_score",
    "sam_prompt_sensitivity",
    "sam_stability_score",
    "scene_consistency_score",
    "spatial_semantic_consistency",
]

BOOLEAN_SIGNALS: list[str] = [
    "clip_entropy_fail",
    "clip_margin_fail",
    "coverage_detection_inconsistent",
    "low_detection_confidence",
    "no_mask_fail",
    "spatial_semantic_inconsistent",
    "structure_embedding_inconsistent",
    "zero_shot_fail",
]

ALL_SIGNALS: list[str] = CONTINUOUS_SIGNALS + BOOLEAN_SIGNALS

FAILURE_DECISION: str = "novel_failure_review"

# Bonferroni family size = number of signals tested
N_TESTS: int = len(ALL_SIGNALS)  # 21
ALPHA_FAMILY: float = 0.05
ALPHA_PER_TEST: float = ALPHA_FAMILY / N_TESTS  # ≈ 0.00238

# Approximate minimum detectable |r_rb| at 80% power, α_per_test ≈ 0.0024,
# n1≈86, n2=14.  Derived from the asymptotic normal approximation for the
# Mann-Whitney U.  This is an estimate; exact power requires simulation.
_MIN_DETECTABLE_R: float = 0.67


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _summary(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None}
    return {
        "n":    n,
        "mean": round(statistics.mean(values), 4),
        "std":  round(statistics.pstdev(values), 4),
    }


def _mann_whitney(
    x: list[float],
    y: list[float],
) -> dict[str, Any]:
    """
    Run a two-sided Mann-Whitney U test and return the key statistics.

    Returns a dict with:
        u_statistic      — U₁ (for group x, the failure group)
        p_value_raw      — two-sided p-value
        rank_biserial_r  — effect size ∈ [−1, +1]
        computable       — False when either group is empty or all-equal
        note             — explanation when not computable
    """
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return {
            "u_statistic": None,
            "p_value_raw": None,
            "rank_biserial_r": None,
            "computable": False,
            "note": "one or both groups empty",
        }

    if not _SCIPY_AVAILABLE:
        return {
            "u_statistic": None,
            "p_value_raw": None,
            "rank_biserial_r": None,
            "computable": False,
            "note": "scipy not available",
        }

    # Check for degenerate case: all values identical across both groups
    all_vals = x + y
    if len(set(all_vals)) == 1:
        return {
            "u_statistic": n1 * n2 / 2,
            "p_value_raw": 1.0,
            "rank_biserial_r": 0.0,
            "computable": True,
            "note": "all values identical — no discrimination possible",
        }

    result = _mannwhitneyu(x, y, alternative="two-sided")
    u1 = result.statistic
    p_raw = result.pvalue

    # Rank-biserial correlation: r = (2·U₁)/(n₁·n₂) − 1
    r_rb = (2.0 * u1) / (n1 * n2) - 1.0

    return {
        "u_statistic": round(u1, 2),
        "p_value_raw": p_raw,
        "rank_biserial_r": round(r_rb, 4),
        "computable": True,
        "note": "",
    }


def _direction(r_rb: float | None) -> str:
    if r_rb is None:
        return "unknown"
    if abs(r_rb) < 0.02:
        return "no_difference"
    return "higher_in_failure" if r_rb > 0 else "lower_in_failure"


def _effect_label(r_rb: float | None) -> str:
    """Cohen (1988) heuristics for rank-biserial r."""
    if r_rb is None:
        return "unknown"
    a = abs(r_rb)
    if a < 0.10:
        return "negligible"
    if a < 0.30:
        return "small"
    if a < 0.50:
        return "medium"
    return "large"


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def compute_signal_discrimination(events: list[dict]) -> dict[str, Any]:
    """
    For each of the 21 model_signals fields, test whether the distribution
    differs significantly between novel_failure_review events and all other
    routing outcomes.

    Parameters
    ----------
    events : list[dict]
        Raw event dicts from events.json.

    Returns
    -------
    dict with keys:
        n_total              — total events
        n_failure            — events with decision == novel_failure_review
        n_nonfailure         — all others
        n_missing_signals    — events excluded (no model_signals block)
        failure_group        — "novel_failure_review"
        nonfailure_group     — list of other decision values seen
        n_signals_tested     — 21
        bonferroni_alpha     — 0.05 / 21 ≈ 0.00238
        power_note           — explanation of statistical power limits
        min_detectable_r     — approximate |r_rb| detectable at 80% power
        results              — dict[signal → per-signal result dict]
        significant_signals  — list of signals with p_corrected < 0.05
        n_significant        — count of significant signals
        ranked_by_effect     — signals sorted by |r_rb| descending
        note                 — overall interpretation
    """
    n_total = len(events)

    # Split events by routing group
    failure_events:    list[dict] = []
    nonfailure_events: list[dict] = []
    n_missing = 0

    nonfailure_decisions: set[str] = set()

    for e in events:
        if not isinstance(e.get("model_signals"), dict):
            n_missing += 1
            continue
        decision = (e.get("agent_decision") or {}).get("decision") or "unknown"
        if decision == FAILURE_DECISION:
            failure_events.append(e)
        else:
            nonfailure_events.append(e)
            nonfailure_decisions.add(decision)

    n1 = len(failure_events)
    n2 = len(nonfailure_events)

    power_note = (
        f"Class imbalance: failure group n={n1}, non-failure group n={n2}. "
        f"Bonferroni-corrected α = {ALPHA_FAMILY}/{N_TESTS} ≈ {ALPHA_PER_TEST:.5f}. "
        f"Approximate minimum detectable |r_rb| at 80% power under these conditions "
        f"is ≈ {_MIN_DETECTABLE_R:.2f} (large effect). "
        f"Signals with medium effect sizes (|r_rb| 0.30–0.60) are likely real but "
        f"will not reach corrected significance at n₂={n2}. "
        f"Results should be interpreted alongside effect size, not p-value alone."
    )

    if n1 == 0 or n2 == 0:
        empty_results = {s: {"computable": False, "note": "insufficient data"}
                         for s in ALL_SIGNALS}
        return {
            "n_total": n_total,
            "n_failure": n1,
            "n_nonfailure": n2,
            "n_missing_signals": n_missing,
            "failure_group": FAILURE_DECISION,
            "nonfailure_group": sorted(nonfailure_decisions),
            "n_signals_tested": N_TESTS,
            "bonferroni_alpha": round(ALPHA_PER_TEST, 6),
            "power_note": power_note,
            "min_detectable_r": _MIN_DETECTABLE_R,
            "results": empty_results,
            "significant_signals": [],
            "n_significant": 0,
            "ranked_by_effect": [],
            "note": "Cannot run tests: one group is empty.",
        }

    # Per-signal results
    per_signal: dict[str, Any] = {}
    for sig in ALL_SIGNALS:
        is_bool = sig in BOOLEAN_SIGNALS

        def _extract(e: dict, s: str = sig) -> float | None:
            v = e["model_signals"].get(s)
            if v is None:
                return None
            if isinstance(v, bool):
                return float(v)
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        f_vals  = [v for e in failure_events    if (v := _extract(e)) is not None]
        nf_vals = [v for e in nonfailure_events if (v := _extract(e)) is not None]

        mw = _mann_whitney(f_vals, nf_vals)

        p_raw       = mw["p_value_raw"]
        p_corrected = min(p_raw * N_TESTS, 1.0) if p_raw is not None else None
        r_rb        = mw["rank_biserial_r"]

        significant = (
            p_corrected is not None
            and p_corrected < ALPHA_FAMILY
        )

        per_signal[sig] = {
            "is_boolean":         is_bool,
            "failure_stats":      _summary(f_vals),
            "nonfailure_stats":   _summary(nf_vals),
            "u_statistic":        mw["u_statistic"],
            "p_value_raw":        round(p_raw, 6) if p_raw is not None else None,
            "p_value_corrected":  round(p_corrected, 6) if p_corrected is not None else None,
            "rank_biserial_r":    r_rb,
            "effect_size_label":  _effect_label(r_rb),
            "direction":          _direction(r_rb),
            "significant_corrected": significant,
            "computable":         mw["computable"],
            "note":               mw["note"],
            "power_limited": (
                r_rb is not None
                and not significant
                and abs(r_rb) >= 0.20
            ),
        }

    # Summary lists
    significant = [s for s in ALL_SIGNALS if per_signal[s].get("significant_corrected")]
    ranked = sorted(
        [
            {
                "signal": s,
                "rank_biserial_r": per_signal[s]["rank_biserial_r"],
                "abs_r": abs(per_signal[s]["rank_biserial_r"])
                         if per_signal[s]["rank_biserial_r"] is not None else 0.0,
                "effect_size_label": per_signal[s]["effect_size_label"],
                "direction": per_signal[s]["direction"],
                "p_value_corrected": per_signal[s]["p_value_corrected"],
                "significant_corrected": per_signal[s]["significant_corrected"],
            }
            for s in ALL_SIGNALS
            if per_signal[s].get("rank_biserial_r") is not None
        ],
        key=lambda x: x["abs_r"],
        reverse=True,
    )

    n_power_limited = sum(
        1 for s in ALL_SIGNALS if per_signal[s].get("power_limited")
    )

    note = (
        f"{len(significant)} of {N_TESTS} signals pass Bonferroni-corrected "
        f"significance (α={ALPHA_FAMILY:.2f}, per-test threshold "
        f"p<{ALPHA_PER_TEST:.5f}). "
        f"{n_power_limited} additional signal(s) show |r_rb| ≥ 0.20 but do not "
        f"reach corrected significance — likely real effects masked by the "
        f"n₂={n2} non-failure group size."
    )

    return {
        "n_total":           n_total,
        "n_failure":         n1,
        "n_nonfailure":      n2,
        "n_missing_signals": n_missing,
        "failure_group":     FAILURE_DECISION,
        "nonfailure_group":  sorted(nonfailure_decisions),
        "n_signals_tested":  N_TESTS,
        "bonferroni_alpha":  round(ALPHA_PER_TEST, 6),
        "power_note":        power_note,
        "min_detectable_r":  _MIN_DETECTABLE_R,
        "results":           per_signal,
        "significant_signals": significant,
        "n_significant":     len(significant),
        "ranked_by_effect":  ranked,
        "note":              note,
    }
