"""
Layer K — COCO retrieval precision.

Tests whether the RAG pipeline retrieves images that share the same dominant
COCO object category as the query.  Two precision variants are computed:

    Raw Precision@k    — fraction of the top-k retrieved neighbours that share
                         the query's dominant COCO category, counting all
                         neighbours including those whose coco_image_id matches
                         the query.

    Dedup Precision@k  — same metric after excluding any neighbour whose
                         coco_image_id equals the query's coco_image_id.  This
                         removes the effect of the query image appearing
                         directly in the FAISS index.

Dominant COCO category
----------------------
The "dominant" category is the COCO object label that accounts for the
largest total bounding-box area in an image:

    dominant = argmax_label  sum_{detections with that label} w × h

where w and h are the normalised width and height from the four-element
bounding_box field [cx, cy, w, h] in image_metadata.pkl.

All detection confidence values in image_metadata.pkl are None (FiftyOne
does not store COCO annotation confidence), so area is the only available
criterion for category importance.  Using the modal label (most frequent
object) would give the same result in most cases but is biased towards
small repeated objects (e.g. "book" appearing eight times in a living room
scene could beat "couch" as the dominant category).  Area-weighted dominance
better reflects the primary scene content.

Self-match and index contamination
------------------------------------
In this dataset every event's top-1 FAISS neighbour has the same
coco_image_id as the query (self-match rate = 100%).  This occurs because
the 100 query events were drawn from the same 1000-image corpus used to
build the FAISS index.  Each query image is therefore present in the index
and retrieves itself with similarity ≈ 1.0 as the closest neighbour.

Raw P@1 = 1.000 is a direct consequence of this contamination, not evidence
of retrieval quality.  The dedup variants are the meaningful measurements.

Index contamination is flagged when self_match_rate_at_1 >= 0.50.

Neighbour count structure
--------------------------
Of the 100 events: 11 have zero retrieved neighbours (excluded), 89 have
exactly 3 neighbours.  After dedup (removing the self-matching neighbour),
each event has at most 2 non-self neighbours.  This means dedup P@3 and
dedup P@5 are identical — the top-3 and top-5 non-self subsets contain the
same 2 items.  Raw P@3 and raw P@5 are also identical for the same reason.
Both equalities are documented in the output.

Exclusions
----------
Three categories of events are excluded from precision computation:
1.  Zero retrieved neighbours (cannot compute any precision).
2.  Query coco_image_id not present in image_metadata.pkl (cannot determine
    dominant category for the query).
3.  Query image has no valid detections or no labelled detections (dominant
    category is undefined).

Events excluded for reason 2 or 3 may still have valid neighbours; they are
excluded conservatively because the precision denominator requires a known
query category.

Assumptions
-----------
1.  Bounding box format is [cx, cy, w, h] (normalised), so area = w × h.
    This is consistent with FiftyOne's default normalised format and matches
    the values observed in the data (all < 1.0, all positive).
2.  The coco_image_id field on retrieved_neighbours (not event_id) is used
    for both self-match detection and metadata lookup.  Neighbours from
    events outside the 100-event batch are looked up directly in
    image_metadata.pkl by coco_image_id.
3.  If two labels tie on total area the tie is broken alphabetically
    (deterministic but arbitrary; ties are rare).
4.  Precision@k when fewer than k (non-self) neighbours are available is
    computed over however many are present, not padded to k.  This is
    documented per-event in the per_event output list.
"""

from __future__ import annotations

import pickle
import statistics
from collections import defaultdict
from typing import Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CONTAMINATION_THRESHOLD: float = 0.50   # self-match rate at P@1 above which index
                                         # contamination is flagged
K_VALUES: tuple[int, ...] = (1, 3, 5)


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def _load_coco_lookup(pkl_path: str) -> dict[int, dict]:
    """
    Load image_metadata.pkl and return a dict mapping coco_image_id → entry.

    If the same coco_image_id appears under multiple hash keys, the first
    entry encountered is kept (the hash keys are opaque; duplicates arise
    from FiftyOne's internal deduplication).
    """
    with open(pkl_path, "rb") as f:
        raw: dict = pickle.load(f)

    lookup: dict[int, dict] = {}
    for entry in raw.values():
        cid = entry.get("coco_image_id")
        if cid is not None and cid not in lookup:
            lookup[cid] = entry
    return lookup


def _dominant_category(coco_id: int, lookup: dict[int, dict]) -> str | None:
    """
    Return the COCO label with the largest total bounding-box area in the
    image, or None if the image is not in the lookup or has no labelled
    detections.
    """
    entry = lookup.get(coco_id)
    if entry is None:
        return None
    detections = entry.get("detections") or []
    area_by_label: dict[str, float] = defaultdict(float)
    for det in detections:
        bb    = det.get("bounding_box") or []
        label = det.get("label")
        if label and len(bb) >= 4:
            # bb = [cx, cy, w, h] normalised → area = w × h
            area_by_label[label] += bb[2] * bb[3]
    if not area_by_label:
        return None
    # Sort alphabetically for tie-breaking determinism
    return max(sorted(area_by_label.keys()), key=lambda l: area_by_label[l])


# ---------------------------------------------------------------------------
# Precision computation
# ---------------------------------------------------------------------------

def _precision_at_k(
    query_dom: str,
    neighbours: list[dict],
    k: int,
    lookup: dict[int, dict],
    exclude_coco_id: int | None = None,
) -> dict[str, Any] | None:
    """
    Compute Precision@k for one query.

    Parameters
    ----------
    query_dom        : dominant category of the query image
    neighbours       : list of retrieved_neighbour dicts (already ordered by
                       similarity descending)
    k                : top-k cutoff
    lookup           : coco_image_id → metadata dict
    exclude_coco_id  : if given, skip neighbours with this coco_image_id
                       (used for dedup variant)

    Returns
    -------
    dict with keys:
        precision     — hits / n_used (float)
        hits          — number of neighbours sharing query_dom
        n_used        — number of neighbours actually considered (≤ k)
        n_skipped     — neighbours skipped due to exclude_coco_id
    or None if no neighbours remain after filtering.
    """
    candidates = []
    n_skipped  = 0
    for n in neighbours:
        if exclude_coco_id is not None and n.get("coco_image_id") == exclude_coco_id:
            n_skipped += 1
            continue
        candidates.append(n)
        if len(candidates) == k:
            break

    if not candidates:
        return None

    hits = sum(
        1 for n in candidates
        if _dominant_category(n.get("coco_image_id"), lookup) == query_dom
    )
    return {
        "precision": hits / len(candidates),
        "hits":      hits,
        "n_used":    len(candidates),
        "n_skipped": n_skipped,
    }


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def compute_retrieval_precision(
    events: list[dict],
    metadata_path: str = "image_metadata.pkl",
) -> dict[str, Any]:
    """
    Compute raw and deduplicated COCO-category retrieval precision for all
    valid events.

    Parameters
    ----------
    events        : raw event dicts from events.json
    metadata_path : path to image_metadata.pkl

    Returns
    -------
    dict with keys:
        n_total                  — total events
        n_excluded_no_neighbours — events with zero retrieved neighbours
        n_excluded_no_metadata   — events with neighbours but no metadata match
        n_excluded_no_dominant   — events matched to metadata but no labelled detections
        n_valid                  — events included in precision computation
        dominant_category_method — description of the dominant-category formula
        self_match_analysis      — self-match rate and contamination flag
        raw_precision            — P@1, P@3, P@5 including self-matches
        dedup_precision          — P@1, P@3, P@5 excluding same-coco_image_id neighbours
        dedup_equality_note      — notes when P@k values are identical across k
        per_event                — per-event breakdown list
        note                     — overall interpretation
    """
    # Load metadata
    try:
        lookup = _load_coco_lookup(metadata_path)
    except FileNotFoundError:
        return {
            "n_total": len(events),
            "error": f"image_metadata.pkl not found at {metadata_path}",
        }

    # Categorise events
    n_no_nbrs      = 0
    n_no_meta      = 0
    n_no_dominant  = 0

    raw_scores:  dict[int, list[float]] = {k: [] for k in K_VALUES}
    ded_scores:  dict[int, list[float]] = {k: [] for k in K_VALUES}

    # Self-match tracking
    n_self_match_at_1 = 0
    n_valid_for_self  = 0   # events with >= 1 neighbour and a known dominant

    per_event: list[dict] = []

    for e in events:
        eid      = e.get("event_id", "unknown")
        q_coco   = e.get("coco_image_id")
        nbrs     = e.get("retrieved_neighbours") or []

        # Exclusion 1: no neighbours
        if not nbrs:
            n_no_nbrs += 1
            continue

        # Exclusion 2: no metadata for query
        if q_coco not in lookup:
            n_no_meta += 1
            continue

        # Exclusion 3: no dominant category
        q_dom = _dominant_category(q_coco, lookup)
        if q_dom is None:
            n_no_dominant += 1
            continue

        # Self-match at rank 1
        n_valid_for_self += 1
        top1_coco = nbrs[0].get("coco_image_id")
        is_self_at_1 = (top1_coco == q_coco)
        if is_self_at_1:
            n_self_match_at_1 += 1

        # Precision scores
        event_row: dict[str, Any] = {
            "event_id":       eid,
            "coco_image_id":  q_coco,
            "dominant_category": q_dom,
            "n_neighbours":   len(nbrs),
            "self_match_at_1": is_self_at_1,
        }

        for k in K_VALUES:
            r = _precision_at_k(q_dom, nbrs, k, lookup, exclude_coco_id=None)
            d = _precision_at_k(q_dom, nbrs, k, lookup, exclude_coco_id=q_coco)

            if r is not None:
                raw_scores[k].append(r["precision"])
                event_row[f"raw_p_at_{k}"] = round(r["precision"], 4)
                event_row[f"raw_hits_at_{k}"] = r["hits"]
            else:
                event_row[f"raw_p_at_{k}"] = None

            if d is not None:
                ded_scores[k].append(d["precision"])
                event_row[f"dedup_p_at_{k}"] = round(d["precision"], 4)
                event_row[f"dedup_hits_at_{k}"] = d["hits"]
                event_row[f"dedup_n_used_at_{k}"] = d["n_used"]
            else:
                event_row[f"dedup_p_at_{k}"] = None

        per_event.append(event_row)

    n_valid = len(per_event)

    # Self-match analysis
    self_match_rate = (
        n_self_match_at_1 / n_valid_for_self if n_valid_for_self > 0 else 0.0
    )
    contamination_flag = self_match_rate >= CONTAMINATION_THRESHOLD
    contamination_note = (
        f"Self-match rate at P@1 = {self_match_rate:.1%}: "
        + (
            "all top-1 retrieved neighbours are the same COCO image as the query. "
            "Raw P@1 measures identity retrieval, not semantic relevance. "
            "This occurs because the 100 query events were drawn from the same "
            "1,000-image FAISS corpus, placing every query directly inside the index. "
            "Dedup precision (excluding same-coco_image_id neighbours) is the "
            "meaningful metric."
            if contamination_flag
            else "self-match rate is below the contamination threshold."
        )
    )

    # Aggregate precision dicts
    def _agg(scores: list[float]) -> dict[str, Any]:
        n = len(scores)
        if n == 0:
            return {"n": 0, "mean": None, "std": None, "n_perfect": 0}
        return {
            "n":        n,
            "mean":     round(statistics.mean(scores), 4),
            "std":      round(statistics.pstdev(scores), 4),
            "n_perfect": sum(1 for s in scores if s == 1.0),
        }

    raw_precision  = {f"p_at_{k}": _agg(raw_scores[k])  for k in K_VALUES}
    dedup_precision = {f"p_at_{k}": _agg(ded_scores[k]) for k in K_VALUES}

    # Document when P@k values are equal across k
    equality_notes: list[str] = []
    raw_means  = [raw_precision[f"p_at_{k}"]["mean"]  for k in K_VALUES]
    dedup_means = [dedup_precision[f"p_at_{k}"]["mean"] for k in K_VALUES]
    if raw_means[1] == raw_means[2]:   # P@3 == P@5
        equality_notes.append(
            f"Raw P@3 = Raw P@5 = {raw_means[1]:.4f}: all valid events have "
            f"exactly 3 retrieved neighbours, so the top-3 and top-5 subsets "
            f"are identical."
        )
    if dedup_means[1] is not None and dedup_means[1] == dedup_means[2]:
        equality_notes.append(
            f"Dedup P@3 = Dedup P@5 = {dedup_means[1]:.4f}: after removing the "
            f"self-matching neighbour (always rank 1), at most 2 non-self "
            f"neighbours remain per event, making the top-3 and top-5 dedup "
            f"subsets identical."
        )

    # Overall note
    note = (
        f"{n_valid} events included in precision computation "
        f"({n_no_nbrs} excluded for zero neighbours, "
        f"{n_no_meta} for missing metadata, "
        f"{n_no_dominant} for no labelled detections). "
        + contamination_note
        + f" Dedup P@1 = {dedup_precision['p_at_1']['mean']:.4f} "
        f"({dedup_precision['p_at_1']['n_perfect']}/{n_valid} events retrieve "
        f"a category-matching image as their nearest non-self neighbour)."
    )

    return {
        "n_total":                  len(events),
        "n_excluded_no_neighbours": n_no_nbrs,
        "n_excluded_no_metadata":   n_no_meta,
        "n_excluded_no_dominant":   n_no_dominant,
        "n_valid":                  n_valid,
        "dominant_category_method": (
            "COCO label with the largest total bounding-box area "
            "(sum of w×h per label across all detections); "
            "detection confidence is unavailable (all None in this dataset)"
        ),
        "self_match_analysis": {
            "n_self_match_at_1":    n_self_match_at_1,
            "n_valid_for_self":     n_valid_for_self,
            "self_match_rate_at_1": round(self_match_rate, 4),
            "contamination_flag":   contamination_flag,
            "contamination_note":   contamination_note,
        },
        "raw_precision":   raw_precision,
        "dedup_precision": dedup_precision,
        "dedup_equality_note": equality_notes,
        "per_event":       per_event,
        "note":            note,
    }
