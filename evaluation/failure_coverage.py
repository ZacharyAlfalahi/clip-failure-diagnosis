"""
Layer G — Failure mode coverage analysis.

The failure-auditing pipeline tags events with failure modes drawn from an
eight-tag controlled vocabulary.  This layer analyses how well the taxonomy
is covered by the current event batch:

  - Which tags appear and how often (per-tag frequency + image-space fraction)
  - Which tags never appear in any event (absent tags)
  - Which tag pairs always co-occur (one is never seen without the other)
  - How many unique tag combinations exist vs how many are possible
  - The full co-occurrence matrix across all tag pairs

Taxonomy
--------
The eight failure-mode tags mirror CONTROLLED_VOCABULARY in dashboard/config.py.
They are reproduced inline here to avoid importing the Streamlit-dependent
dashboard package and to make this module self-contained.

    ZERO_SHOT_CONFUSION    — model fails on categories absent from training
    BOUNDARY_AMBIGUITY     — SAM produces ambiguous or unstable boundaries
    FINE_GRAINED_CONFUSION — model confuses visually similar sub-categories
    OCCLUSION_FAILURE      — detection fails due to object occlusion
    SCALE_MISMATCH         — model misroutes due to unusual object scale
    LOW_TEXTURE_REGION     — low-texture surfaces reduce embedding quality
    LIGHTING_EXTREME       — extreme lighting conditions degrade detection
    CROWDING_FAILURE       — dense scenes exceed the model's counting capacity

Source for failure tags
-----------------------
Failure tags are read from event["failure_diagnosis"]["failure_tags"].
Events where failure_diagnosis is absent or failure_tags is empty/null are
counted as untagged; they contribute to the denominator of all fractions.

Always-co-occurring pairs
-------------------------
A pair (A, B) is flagged as always co-occurring when:
  - at least one event has both A and B, AND
  - no event has A without B, AND
  - no event has B without A
This is a strict definition: if there is even one event with only A or only B,
the pair is not flagged.

Co-occurrence matrix
--------------------
The matrix counts events that carry both tag_i and tag_j simultaneously.
The diagonal counts events carrying tag_i at all (same as per_tag[tag].count).
The matrix is symmetric.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Any


# ---------------------------------------------------------------------------
# Taxonomy — mirrors dashboard/config.py CONTROLLED_VOCABULARY
# ---------------------------------------------------------------------------

FAILURE_TAXONOMY: list[str] = [
    "ZERO_SHOT_CONFUSION",
    "BOUNDARY_AMBIGUITY",
    "FINE_GRAINED_CONFUSION",
    "OCCLUSION_FAILURE",
    "SCALE_MISMATCH",
    "LOW_TEXTURE_REGION",
    "LIGHTING_EXTREME",
    "CROWDING_FAILURE",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _event_tags(event: dict) -> frozenset[str]:
    """Return the set of failure tags for one event (empty set if none)."""
    fd = event.get("failure_diagnosis") or {}
    raw = fd.get("failure_tags") or []
    return frozenset(t for t in raw if isinstance(t, str))


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def compute_failure_coverage(events: list[dict]) -> dict[str, Any]:
    """
    Analyse failure-mode tag coverage across all events.

    Parameters
    ----------
    events : list[dict]
        Raw event dicts from events.json.

    Returns
    -------
    dict with keys:
        n_events            — total events analysed
        taxonomy            — ordered list of the 8 defined failure tags
        n_taxonomy_tags     — 8
        n_covered           — events with at least one failure tag
        coverage_rate       — n_covered / n_events
        per_tag             — dict[tag → {count, fraction, present}]
        absent_tags         — list of tags with count == 0
        n_absent            — number of absent tags
        co_occurrence_matrix — dict[tag → dict[tag → count]] (symmetric)
        always_co_occurring_pairs — list of {tag_a, tag_b, count, note}
        combination_distribution  — sorted list of {tags, count, fraction}
        n_unique_combinations — number of distinct tag-set combinations
                                 (excluding the empty set)
        out_of_vocabulary   — failure tags found in events but not in taxonomy
        note                — interpretation guidance
    """
    n = len(events)
    if n == 0:
        empty_matrix = {t: {u: 0 for u in FAILURE_TAXONOMY} for t in FAILURE_TAXONOMY}
        return {
            "n_events": 0,
            "taxonomy": FAILURE_TAXONOMY,
            "n_taxonomy_tags": len(FAILURE_TAXONOMY),
            "n_covered": 0,
            "coverage_rate": 0.0,
            "per_tag": {t: {"count": 0, "fraction": 0.0, "present": False}
                        for t in FAILURE_TAXONOMY},
            "absent_tags": list(FAILURE_TAXONOMY),
            "n_absent": len(FAILURE_TAXONOMY),
            "co_occurrence_matrix": empty_matrix,
            "always_co_occurring_pairs": [],
            "combination_distribution": [],
            "n_unique_combinations": 0,
            "out_of_vocabulary": [],
            "note": "No events.",
        }

    # Collect per-event tag sets
    event_tag_sets: list[frozenset[str]] = [_event_tags(e) for e in events]

    # Per-tag counts (taxonomy only)
    tag_counts: Counter[str] = Counter()
    for tags in event_tag_sets:
        for t in tags:
            if t in FAILURE_TAXONOMY:
                tag_counts[t] += 1

    # Out-of-vocabulary tags
    all_seen: set[str] = set()
    for tags in event_tag_sets:
        all_seen.update(tags)
    oov = sorted(all_seen - set(FAILURE_TAXONOMY))

    # Coverage
    n_covered = sum(1 for tags in event_tag_sets if tags)

    # Co-occurrence matrix
    co_matrix: dict[str, dict[str, int]] = {
        t: {u: 0 for u in FAILURE_TAXONOMY} for t in FAILURE_TAXONOMY
    }
    for tags in event_tag_sets:
        in_vocab = [t for t in tags if t in FAILURE_TAXONOMY]
        for t in in_vocab:
            co_matrix[t][t] += 1          # diagonal = per-tag count
        for t_a, t_b in combinations(in_vocab, 2):
            co_matrix[t_a][t_b] += 1
            co_matrix[t_b][t_a] += 1

    # Always-co-occurring pairs
    always_pairs: list[dict[str, Any]] = []
    for t_a, t_b in combinations(FAILURE_TAXONOMY, 2):
        both   = sum(1 for tags in event_tag_sets if t_a in tags and t_b in tags)
        a_only = sum(1 for tags in event_tag_sets if t_a in tags and t_b not in tags)
        b_only = sum(1 for tags in event_tag_sets if t_b in tags and t_a not in tags)
        if both > 0 and a_only == 0 and b_only == 0:
            always_pairs.append({
                "tag_a": t_a,
                "tag_b": t_b,
                "count": both,
                "note": (
                    f"These two tags appear together in all {both} tagged event(s) "
                    "and are never seen independently. They cannot be evaluated "
                    "as separate failure signals in this dataset."
                ),
            })

    # Combination distribution (non-empty tag sets only)
    combo_counter: Counter[frozenset] = Counter(
        tags for tags in event_tag_sets if tags
    )
    combo_dist = sorted(
        [
            {
                "tags": sorted(combo),
                "count": cnt,
                "fraction": round(cnt / n, 4),
            }
            for combo, cnt in combo_counter.items()
        ],
        key=lambda x: -x["count"],
    )

    absent = [t for t in FAILURE_TAXONOMY if tag_counts[t] == 0]

    return {
        "n_events":       n,
        "taxonomy":       FAILURE_TAXONOMY,
        "n_taxonomy_tags": len(FAILURE_TAXONOMY),
        "n_covered":      n_covered,
        "coverage_rate":  round(n_covered / n, 4),
        "per_tag": {
            t: {
                "count":    tag_counts[t],
                "fraction": round(tag_counts[t] / n, 4),
                "present":  tag_counts[t] > 0,
            }
            for t in FAILURE_TAXONOMY
        },
        "absent_tags": absent,
        "n_absent":    len(absent),
        "co_occurrence_matrix": co_matrix,
        "always_co_occurring_pairs": always_pairs,
        "combination_distribution": combo_dist,
        "n_unique_combinations": len(combo_counter),
        "out_of_vocabulary": oov,
        "note": (
            f"{len(absent)} of {len(FAILURE_TAXONOMY)} taxonomy tags are absent from "
            "this batch. "
            + (
                f"{len(always_pairs)} tag pair(s) always co-occur, "
                "making per-tag signal analysis infeasible without larger or more "
                "diverse failure data. "
                if always_pairs else
                "No always-co-occurring pairs detected. "
            )
            + (
                f"Out-of-vocabulary tags found: {oov}. "
                if oov else ""
            )
        ),
    }
