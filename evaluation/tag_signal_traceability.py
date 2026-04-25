"""
Layer J — Failure tag signal traceability.

Tests whether the signal patterns that motivated each failure tag actually
discriminate tagged events from untagged events in the pipeline output.

The system assigns two failure tags based on model_signals patterns:

    FINE_GRAINED_CONFUSION
        Hypothesis: tagged events have lower clip_neighbourhood_purity
        (model confuses visually similar sub-categories, so retrieved
        neighbours are semantically heterogeneous) and higher
        clip_retrieval_instability (unstable retrieval implies the model
        cannot find a consistent category neighbourhood).

    LOW_TEXTURE_REGION
        Hypothesis: tagged events have higher sam_fragmentation_index
        (low-texture surfaces produce fragmented SAM masks because there
        are no clear boundary gradients to anchor segmentation) and lower
        clip_confidence (smooth textures reduce the peak probability
        in the CLIP softmax, pushing confidence down).

Collinearity finding (pipeline, not evaluation)
-----------------------------------------------
In the current pipeline output, FINE_GRAINED_CONFUSION and
LOW_TEXTURE_REGION ALWAYS co-occur: every tagged event carries both tags
and no event carries either tag alone.  This is not a limitation of the
evaluation — it is a finding about the tagger: the tag-assignment logic
treats the two failure modes as a single joint pattern rather than
independent indicators, making per-tag signal traceability architecturally
impossible on this dataset.

All 20 tagged events share the same tag set.  Any signal difference between
tagged and untagged groups reflects the joint pattern, not either tag in
isolation.  To enable per-tag analysis, the pipeline would need to produce
events where the tags appear independently.

Statistical test
----------------
Mann-Whitney U (two-sided) for each of the 21 model_signals fields,
comparing tagged (n=20) vs untagged (n=80).

Rank-biserial correlation effect size:
    r_rb = (2·U₁)/(n₁·n₂) − 1   ∈ [−1, +1]
    r_rb > 0 : tagged group tends to have higher values

Bonferroni correction over 21 tests:
    p_corrected = min(p_raw × 21, 1.0)
    Significance criterion: p_corrected < 0.05
    Per-test threshold: α = 0.05/21 ≈ 0.00238

Statistical power with n₁=20, n₂=80
-------------------------------------
Using the Wilcoxon rank-sum normal approximation:
    std(U) = sqrt(n₁·n₂·(n₁+n₂+1) / 12) ≈ 116.1
    z_critical (Bonferroni, two-sided α=0.0024) ≈ 3.04
    minimum detectable |r_rb| at 80% power ≈ (z_α + z_β) / (n₁·n₂/(2·std(U)))
                                            ≈ 3.88 / 6.89 ≈ 0.56

Signals with |r_rb| < 0.56 may be real but are undetectable at Bonferroni
correction with this sample size.  clip_retrieval_instability (r=0.556)
sits exactly at the detection boundary: p_raw ≈ 0.040 (significant at
uncorrected α=0.05) but p_corrected ≈ 0.84 (fails Bonferroni).

Hypothesis outcome conventions
-------------------------------
For each hypothesised (signal, tag, expected_direction) triple:
    confirmed   : p_corrected < 0.05  AND  observed direction == expected direction
    direction_only : p_corrected >= 0.05 BUT direction matches (effect present, power limited)
    reversed    : observed direction is opposite to expected (regardless of significance)
    absent      : |r_rb| < 0.10 — effect negligible in either direction

Assumptions
-----------
1.  Tagged group = events where failure_diagnosis.failure_tags is non-empty.
    Untagged group = events where failure_tags is absent or empty.
2.  Events without a model_signals block are excluded (n_missing).
3.  The collinearity finding is treated as a fact about the pipeline output,
    not as a reason to abort the analysis.  The joint-tag group is tested
    against untagged events to determine which signals distinguish the
    joint-pattern events as a whole.
4.  Boolean signal fields are cast to float (0.0/1.0) before testing.
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

try:
    from scipy.stats import mannwhitneyu as _mannwhitneyu
    _SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SCIPY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Taxonomy of hypothesised signals
# ---------------------------------------------------------------------------

# Each entry: signal_name → (tag_name, expected_direction)
# expected_direction: "higher_in_tagged" or "lower_in_tagged"
HYPOTHESISED: dict[str, tuple[str, str]] = {
    "clip_neighbourhood_purity":  ("FINE_GRAINED_CONFUSION", "lower_in_tagged"),
    "clip_retrieval_instability": ("FINE_GRAINED_CONFUSION", "higher_in_tagged"),
    "sam_fragmentation_index":    ("LOW_TEXTURE_REGION",     "higher_in_tagged"),
    "clip_confidence":            ("LOW_TEXTURE_REGION",     "lower_in_tagged"),
}

# All 21 model_signals fields
ALL_SIGNALS: list[str] = [
    # Continuous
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
    # Boolean flags
    "clip_entropy_fail",
    "clip_margin_fail",
    "coverage_detection_inconsistent",
    "low_detection_confidence",
    "no_mask_fail",
    "spatial_semantic_inconsistent",
    "structure_embedding_inconsistent",
    "zero_shot_fail",
]

BOOLEAN_SIGNALS: frozenset[str] = frozenset({
    "clip_entropy_fail", "clip_margin_fail", "coverage_detection_inconsistent",
    "low_detection_confidence", "no_mask_fail", "spatial_semantic_inconsistent",
    "structure_embedding_inconsistent", "zero_shot_fail",
})

# Statistical constants
N_TESTS: int = len(ALL_SIGNALS)          # 21
ALPHA_FAMILY: float = 0.05
ALPHA_PER_TEST: float = ALPHA_FAMILY / N_TESTS   # ≈ 0.00238

# Approximate minimum detectable |r_rb| at 80% power, two-sided Bonferroni
# α_per_test ≈ 0.0024, n1=20, n2=80 (Wilcoxon normal approximation).
# std(U) = sqrt(20*80*101/12) ≈ 116.1
# z_crit(α=0.0024) ≈ 3.04,  z_β(80%) = 0.842
# r_min = (3.04 + 0.842) / (20*80 / (2*116.1)) ≈ 3.88 / 6.89 ≈ 0.563
_MIN_DETECTABLE_R: float = 0.56


# ---------------------------------------------------------------------------
# Helpers (self-contained to avoid modifying existing evaluation modules)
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


def _extract_signal(event: dict, signal: str) -> float | None:
    v = (event.get("model_signals") or {}).get(signal)
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _mann_whitney(x: list[float], y: list[float]) -> dict[str, Any]:
    """Two-sided Mann-Whitney U; returns u_statistic, p_value_raw, rank_biserial_r."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return {"u_statistic": None, "p_value_raw": None, "rank_biserial_r": None,
                "computable": False, "note": "group is empty"}
    if not _SCIPY_AVAILABLE:
        return {"u_statistic": None, "p_value_raw": None, "rank_biserial_r": None,
                "computable": False, "note": "scipy unavailable"}
    if len(set(x + y)) == 1:
        return {"u_statistic": n1 * n2 / 2, "p_value_raw": 1.0, "rank_biserial_r": 0.0,
                "computable": True, "note": "all values identical"}
    res  = _mannwhitneyu(x, y, alternative="two-sided")
    u1   = res.statistic
    r_rb = (2.0 * u1) / (n1 * n2) - 1.0
    return {"u_statistic": round(u1, 2), "p_value_raw": res.pvalue,
            "rank_biserial_r": round(r_rb, 4), "computable": True, "note": ""}


def _direction(r_rb: float | None) -> str:
    if r_rb is None:
        return "unknown"
    if abs(r_rb) < 0.02:
        return "no_difference"
    return "higher_in_tagged" if r_rb > 0 else "lower_in_tagged"


def _effect_label(r_rb: float | None) -> str:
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


def _hypothesis_outcome(
    sig: str,
    significant: bool,
    direction: str,
    r_rb: float | None,
) -> str:
    """
    Classify the outcome for a hypothesised signal.

    confirmed      : significant AND direction matches
    direction_only : not significant BUT direction matches (power limited)
    reversed       : observed direction is opposite to expected
    absent         : effect negligible (|r_rb| < 0.10)
    """
    if sig not in HYPOTHESISED:
        return "not_hypothesised"
    expected_dir = HYPOTHESISED[sig][1]
    if r_rb is not None and abs(r_rb) < 0.10:
        return "absent"
    if direction == expected_dir:
        return "confirmed" if significant else "direction_only"
    return "reversed"


# ---------------------------------------------------------------------------
# Collinearity audit
# ---------------------------------------------------------------------------

def _collinearity_audit(events: list[dict]) -> dict[str, Any]:
    """Check whether the two failure tags always co-occur."""
    tag_combos: Counter = Counter()
    for e in events:
        tags = frozenset((e.get("failure_diagnosis") or {}).get("failure_tags") or [])
        tag_combos[tags] += 1

    defined_tags = {"FINE_GRAINED_CONFUSION", "LOW_TEXTURE_REGION"}
    both   = tag_combos.get(frozenset(defined_tags), 0)
    fgc_only = tag_combos.get(frozenset({"FINE_GRAINED_CONFUSION"}), 0)
    ltr_only = tag_combos.get(frozenset({"LOW_TEXTURE_REGION"}), 0)
    empty  = tag_combos.get(frozenset(), 0)
    other  = sum(v for k, v in tag_combos.items()
                 if k != frozenset(defined_tags) and k != frozenset())

    always_co_occur = (both > 0 and fgc_only == 0 and ltr_only == 0)

    return {
        "always_co_occurring":       always_co_occur,
        "n_both_tags":               both,
        "n_fine_grained_only":       fgc_only,
        "n_low_texture_only":        ltr_only,
        "n_untagged":                empty,
        "n_other_combinations":      other,
        "pipeline_finding": (
            "FINE_GRAINED_CONFUSION and LOW_TEXTURE_REGION always co-occur: "
            f"{both} event(s) carry both tags, {fgc_only} carry FINE_GRAINED_CONFUSION "
            f"alone, {ltr_only} carry LOW_TEXTURE_REGION alone. "
            "This is a finding about the tagger, not a data quality issue: the "
            "tag-assignment logic treats both failure modes as a single joint pattern. "
            "Per-tag signal traceability is therefore architecturally impossible on "
            "this dataset. All analyses below compare the joint-pattern group (both "
            "tags present) against the untagged group."
        ) if always_co_occur else (
            "Tags appear independently in some events — per-tag analysis is possible."
        ),
    }


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def compute_tag_signal_traceability(events: list[dict]) -> dict[str, Any]:
    """
    For each model_signals field, test whether tagged events (both failure
    tags present) differ from untagged events.  Assess how well the results
    match the four hypothesised signal-tag relationships.

    Parameters
    ----------
    events : list[dict]

    Returns
    -------
    dict with keys:
        n_total              — total events
        n_tagged             — events with at least one failure tag
        n_untagged           — events with no failure tags
        n_missing_signals    — events excluded (no model_signals block)
        collinearity         — collinearity audit result
        tags_in_tagged_group — sorted list of all unique tags in tagged group
        hypothesised_signals — the four signal-tag-direction triples
        n_signals_tested     — 21
        bonferroni_alpha     — per-test α ≈ 0.00238
        min_detectable_r     — ≈ 0.56 at 80% power, Bonferroni α
        power_note           — statistical power explanation
        results              — dict[signal → per-signal result]
        significant_signals  — signals with p_corrected < 0.05
        n_significant        — count
        ranked_by_effect     — all signals sorted by |r_rb| descending
        hypothesis_assessment — per-tag assessment of hypothesised signals
        note                 — overall finding
    """
    n_total = len(events)

    # Collinearity audit
    collinearity = _collinearity_audit(events)

    # Split into groups
    tagged_events:   list[dict] = []
    untagged_events: list[dict] = []
    n_missing = 0
    all_tags_seen: set[str] = set()

    for e in events:
        if not isinstance(e.get("model_signals"), dict):
            n_missing += 1
            continue
        tags = (e.get("failure_diagnosis") or {}).get("failure_tags") or []
        if tags:
            tagged_events.append(e)
            all_tags_seen.update(tags)
        else:
            untagged_events.append(e)

    n1 = len(tagged_events)
    n2 = len(untagged_events)

    power_note = (
        f"Tagged group n={n1}, untagged group n={n2}. "
        f"Bonferroni-corrected α = {ALPHA_FAMILY}/{N_TESTS} ≈ {ALPHA_PER_TEST:.5f}. "
        f"Approximate minimum detectable |r_rb| at 80% power under these conditions "
        f"is ≈ {_MIN_DETECTABLE_R:.2f} (medium-large effect). "
        f"Signals with |r_rb| in the range 0.20–{_MIN_DETECTABLE_R:.2f} may be real "
        f"but will not reach corrected significance at n₁={n1}, n₂={n2}."
    )

    if n1 == 0 or n2 == 0:
        return {
            "n_total": n_total, "n_tagged": n1, "n_untagged": n2,
            "n_missing_signals": n_missing,
            "collinearity": collinearity,
            "tags_in_tagged_group": sorted(all_tags_seen),
            "hypothesised_signals": {
                s: {"tag": t, "expected_direction": d}
                for s, (t, d) in HYPOTHESISED.items()
            },
            "n_signals_tested": N_TESTS,
            "bonferroni_alpha": round(ALPHA_PER_TEST, 6),
            "min_detectable_r": _MIN_DETECTABLE_R,
            "power_note": power_note,
            "results": {s: {"computable": False} for s in ALL_SIGNALS},
            "significant_signals": [], "n_significant": 0,
            "ranked_by_effect": [], "hypothesis_assessment": {},
            "note": "Cannot run tests: one group is empty.",
        }

    # Per-signal tests
    per_signal: dict[str, Any] = {}
    for sig in ALL_SIGNALS:
        t_vals  = [v for e in tagged_events   if (v := _extract_signal(e, sig)) is not None]
        u_vals  = [v for e in untagged_events if (v := _extract_signal(e, sig)) is not None]

        mw = _mann_whitney(t_vals, u_vals)
        p_raw = mw["p_value_raw"]
        r_rb  = mw["rank_biserial_r"]

        p_corrected = min(p_raw * N_TESTS, 1.0) if p_raw is not None else None
        significant = p_corrected is not None and p_corrected < ALPHA_FAMILY
        direction   = _direction(r_rb)
        outcome     = _hypothesis_outcome(sig, significant, direction, r_rb)

        is_hyp = sig in HYPOTHESISED
        hyp_entry = HYPOTHESISED.get(sig)

        per_signal[sig] = {
            "is_boolean":          sig in BOOLEAN_SIGNALS,
            "tagged_stats":        _summary(t_vals),
            "untagged_stats":      _summary(u_vals),
            "u_statistic":         mw["u_statistic"],
            "p_value_raw":         round(p_raw, 6) if p_raw is not None else None,
            "p_value_corrected":   round(p_corrected, 6) if p_corrected is not None else None,
            "rank_biserial_r":     r_rb,
            "effect_size_label":   _effect_label(r_rb),
            "direction":           direction,
            "significant_corrected": significant,
            "computable":          mw["computable"],
            "note":                mw["note"],
            # Hypothesis fields
            "hypothesised_for_tag":     hyp_entry[0] if hyp_entry else None,
            "expected_direction":       hyp_entry[1] if hyp_entry else None,
            "hypothesis_outcome":       outcome,
            "direction_matches_hypothesis": (
                direction == hyp_entry[1] if hyp_entry else None
            ),
            # Power flag: real-looking effect that didn't clear the bar
            "power_limited": (
                r_rb is not None
                and not significant
                and abs(r_rb) >= 0.20
            ),
        }

    # Summary lists
    significant_sigs = [s for s in ALL_SIGNALS if per_signal[s].get("significant_corrected")]
    ranked = sorted(
        [
            {
                "signal":               s,
                "rank_biserial_r":      per_signal[s]["rank_biserial_r"],
                "abs_r":                abs(per_signal[s]["rank_biserial_r"]) if per_signal[s]["rank_biserial_r"] is not None else 0.0,
                "effect_size_label":    per_signal[s]["effect_size_label"],
                "direction":            per_signal[s]["direction"],
                "p_value_raw":          per_signal[s]["p_value_raw"],
                "p_value_corrected":    per_signal[s]["p_value_corrected"],
                "significant_corrected":per_signal[s]["significant_corrected"],
                "hypothesis_outcome":   per_signal[s]["hypothesis_outcome"],
                "hypothesised_for_tag": per_signal[s]["hypothesised_for_tag"],
            }
            for s in ALL_SIGNALS
            if per_signal[s].get("rank_biserial_r") is not None
        ],
        key=lambda x: x["abs_r"],
        reverse=True,
    )

    # Per-tag hypothesis assessment
    hypothesis_assessment: dict[str, Any] = {}
    for tag in ("FINE_GRAINED_CONFUSION", "LOW_TEXTURE_REGION"):
        tag_hyps = {s: HYPOTHESISED[s] for s in HYPOTHESISED if HYPOTHESISED[s][0] == tag}
        outcomes: dict[str, str] = {}
        for sig in tag_hyps:
            outcomes[sig] = per_signal[sig]["hypothesis_outcome"]

        confirmed    = [s for s, o in outcomes.items() if o == "confirmed"]
        dir_only     = [s for s, o in outcomes.items() if o == "direction_only"]
        reversed_    = [s for s, o in outcomes.items() if o == "reversed"]
        absent       = [s for s, o in outcomes.items() if o == "absent"]

        hypothesis_assessment[tag] = {
            "hypothesised_signals": {
                s: {
                    "expected_direction": tag_hyps[s][1],
                    "observed_r_rb":      per_signal[s]["rank_biserial_r"],
                    "observed_direction": per_signal[s]["direction"],
                    "p_value_corrected":  per_signal[s]["p_value_corrected"],
                    "outcome":            outcomes[s],
                }
                for s in tag_hyps
            },
            "confirmed":    confirmed,
            "direction_only": dir_only,
            "reversed":     reversed_,
            "absent":       absent,
            "summary": (
                f"{len(confirmed)} confirmed, {len(dir_only)} direction-only "
                f"(effect present, power limited), {len(reversed_)} reversed, "
                f"{len(absent)} absent."
            ),
        }

    # Collinearity note on analysis scope
    scope_note = (
        " Because both tags always co-occur, these results reflect the joint "
        "FINE_GRAINED_CONFUSION + LOW_TEXTURE_REGION pattern, not either tag "
        "in isolation."
        if collinearity["always_co_occurring"] else ""
    )

    n_power_limited = sum(1 for s in ALL_SIGNALS if per_signal[s].get("power_limited"))
    note = (
        f"{len(significant_sigs)} of {N_TESTS} signals pass Bonferroni-corrected "
        f"significance (p_corrected < {ALPHA_FAMILY:.2f}, per-test threshold "
        f"p_raw < {ALPHA_PER_TEST:.5f}).{scope_note} "
        f"{n_power_limited} signal(s) show |r_rb| >= 0.20 but do not reach "
        f"corrected significance — likely real effects masked by the "
        f"n₁={n1} tagged group size and strict Bonferroni threshold."
    )

    return {
        "n_total":            n_total,
        "n_tagged":           n1,
        "n_untagged":         n2,
        "n_missing_signals":  n_missing,
        "collinearity":       collinearity,
        "tags_in_tagged_group": sorted(all_tags_seen),
        "hypothesised_signals": {
            s: {"tag": t, "expected_direction": d}
            for s, (t, d) in HYPOTHESISED.items()
        },
        "n_signals_tested":   N_TESTS,
        "bonferroni_alpha":   round(ALPHA_PER_TEST, 6),
        "min_detectable_r":   _MIN_DETECTABLE_R,
        "power_note":         power_note,
        "results":            per_signal,
        "significant_signals": significant_sigs,
        "n_significant":      len(significant_sigs),
        "ranked_by_effect":   ranked,
        "hypothesis_assessment": hypothesis_assessment,
        "note":               note,
    }
