"""
Layer D — Learning curve metric for the failure-auditing pipeline.

╔══════════════════════════════════════════════════════════════════════╗
║  SIMULATION LIMITATION — READ BEFORE INTERPRETING RESULTS           ║
║                                                                      ║
║  This module simulates a learning curve using a single batch of      ║
║  events ordered by their provenance.created_at timestamp.  It does   ║
║  NOT reflect a true incremental measurement.                         ║
║                                                                      ║
║  The FAISS index was built once on the full 1000-image corpus before  ║
║  any events were processed.  Retrieved-neighbour similarity scores    ║
║  are therefore fixed regardless of how many events have been          ║
║  "seen" so far.  Treating arrival order as a growth proxy produces    ║
║  a running mean of a static distribution, not a genuine improvement   ║
║  signal.                                                              ║
║                                                                      ║
║  A real learning curve requires multiple incremental pipeline runs    ║
║  in which the failure library index is rebuilt between batches.       ║
║  The metric infrastructure here will produce meaningful results       ║
║  once that data exists.                                               ║
╚══════════════════════════════════════════════════════════════════════╝

What is measured
----------------
Two parallel curves are computed from the ordered event stream:

  library_growth_curve
      For each event at arrival position i, the maximum similarity
      score among its retrieved neighbours whose event_id already
      appears in positions 0..i-1 (the "library so far").
      This is the failure-library-specific curve: a genuine upward
      trend would indicate that as more failures are indexed, new
      failures find closer matches.
      *Requires failure_diagnosis data; returns an empty curve otherwise.*

  retrieval_quality_curve
      For each event at arrival position i, the maximum similarity
      score across ALL its retrieved neighbours (the top-1 FAISS
      cosine similarity for that event).  The running mean of this
      value is a baseline picture of retrieval quality over the batch.
      This is always computable and does not require failure data.

Both curves are parameterised by checkpoints — pool sizes at which the
running mean is evaluated — and include a linear slope estimate to
detect monotone trends.
"""

from __future__ import annotations

import statistics
from typing import Any

# ---------------------------------------------------------------------------
# Disclaimer (also embedded in every output dict)
# ---------------------------------------------------------------------------

SIMULATION_DISCLAIMER: str = (
    "SIMULATION LIMITATION: This learning curve is computed by ordering a "
    "single batch of events by their provenance.created_at timestamp and "
    "treating arrival order as a proxy for failure-library growth. The FAISS "
    "index was built once on the full corpus before any events were processed, "
    "so retrieved-neighbour similarity scores are fixed and do not genuinely "
    "reflect index growth. A flat or noisy curve is therefore expected on "
    "single-batch data. A real learning curve requires multiple incremental "
    "pipeline runs in which the failure library index is rebuilt between "
    "batches. This infrastructure will produce meaningful results once that "
    "data is available."
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_timestamp(ts: str | None) -> str:
    """Return a sort key from an ISO timestamp string; empty string if absent."""
    return ts or ""


def _linear_slope(xs: list[float], ys: list[float]) -> float | None:
    """
    Ordinary-least-squares slope for (x, y) pairs.

    Returns None if fewer than 2 points or if x has zero variance.
    Uses only stdlib — no numpy required.
    """
    n = len(xs)
    if n < 2:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den = sum((x - mean_x) ** 2 for x in xs)
    if abs(den) < 1e-12:
        return None
    return round(num / den, 6)


def _running_mean_at_checkpoints(
    values: list[float | None],
    checkpoints: list[int],
) -> list[dict[str, Any]]:
    """
    For each checkpoint k, return the mean of non-None values[0..k-1].

    Parameters
    ----------
    values    : one entry per event in arrival order; None = no data
    checkpoints : ascending list of pool-size k values

    Returns
    -------
    list of dicts: {k, mean, n_with_data, n_total}
    """
    result = []
    for k in checkpoints:
        window = values[:k]
        data = [v for v in window if v is not None]
        result.append({
            "k": k,
            "mean_max_sim": round(statistics.mean(data), 4) if data else None,
            "n_with_data": len(data),
            "n_total": len(window),
        })
    return result


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def _sort_events_by_arrival(events: list[dict]) -> list[dict]:
    """Return events sorted by provenance.created_at (ascending)."""
    return sorted(
        events,
        key=lambda e: _parse_timestamp(
            (e.get("provenance") or {}).get("created_at")
        ),
    )


def _max_neighbour_sim(event: dict) -> float | None:
    """Max similarity across all retrieved neighbours (top-1 FAISS score)."""
    neighbours = event.get("retrieved_neighbours") or []
    sims = [
        n["similarity_score"]
        for n in neighbours
        if n.get("similarity_score") is not None
    ]
    return max(sims) if sims else None


def _max_in_library_sim(event: dict, library_ids: set[str]) -> float | None:
    """
    Max similarity among neighbours whose event_id is already in the library.

    Returns None if no neighbour is in the library yet.
    """
    neighbours = event.get("retrieved_neighbours") or []
    sims = [
        n["similarity_score"]
        for n in neighbours
        if n.get("event_id") in library_ids and n.get("similarity_score") is not None
    ]
    return max(sims) if sims else None


def _default_checkpoints(n: int) -> list[int]:
    """
    Return a set of checkpoints spanning [1, n].

    Uses fixed milestones up to n, plus n itself.
    """
    candidates = [1, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500]
    points = [c for c in candidates if c <= n]
    if not points or points[-1] != n:
        points.append(n)
    return points


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def compute_learning_curve(
    events: list[dict],
    checkpoints: list[int] | None = None,
    failure_only: bool = False,
) -> dict[str, Any]:
    """
    Compute the learning curve metric for the failure-auditing pipeline.

    Parameters
    ----------
    events : list[dict]
        Raw event dicts from events.json.
    checkpoints : list[int] | None
        Pool sizes at which to evaluate the running mean.  If None, a
        default set is chosen based on len(events).
    failure_only : bool
        If True, restrict the library-growth curve to events that have a
        failure_diagnosis (the intended use case).  Setting this to False
        (the default) uses all events and labels the curve accordingly.

    Returns
    -------
    dict with keys:
        total_events        — total number of events
        failure_candidates  — events with failure_diagnosis present
        events_used         — events included in the ordered stream
        arrival_order       — list of event_ids in timestamp order
        checkpoints         — the k values evaluated
        retrieval_quality_curve
            — always computed; running mean of top-1 FAISS similarity
        library_growth_curve
            — computed when failure candidates exist; otherwise empty
        retrieval_quality_slope
            — OLS slope across checkpoints (positive = improving retrieval)
        library_growth_slope
            — OLS slope for library-growth curve; None if insufficient data
        summary             — human-readable string of key findings
        limitation          — SIMULATION_DISCLAIMER (prominent)
        failure_only_mode   — whether failure_only was set
    """
    n_total = len(events)
    failure_events = [e for e in events if e.get("failure_diagnosis")]
    n_failure = len(failure_events)

    # Choose the event stream
    if failure_only:
        stream = _sort_events_by_arrival(failure_events)
        stream_label = "failure candidates only"
    else:
        stream = _sort_events_by_arrival(events)
        stream_label = "all events"

    n_stream = len(stream)
    arrival_order = [e.get("event_id", f"pos_{i}") for i, e in enumerate(stream)]

    # Default checkpoints
    cps = checkpoints if checkpoints is not None else _default_checkpoints(n_stream)
    cps = [k for k in cps if 0 < k <= n_stream]
    if not cps:
        cps = [n_stream] if n_stream > 0 else []

    # --- Retrieval quality curve (always computable) ---
    # max_sim_i = top-1 FAISS similarity for event i regardless of library
    retrieval_sims: list[float | None] = [_max_neighbour_sim(e) for e in stream]
    retrieval_curve = _running_mean_at_checkpoints(retrieval_sims, cps)

    # --- Library-growth curve ---
    # max_in_library_sim_i = best match among neighbours already indexed
    library_ids: set[str] = set()
    library_sims: list[float | None] = []

    for event in stream:
        sim = _max_in_library_sim(event, library_ids)
        library_sims.append(sim)
        eid = event.get("event_id")
        if eid:
            library_ids.add(eid)

    library_curve = _running_mean_at_checkpoints(library_sims, cps)

    # --- Slope estimates ---
    rq_xs = [float(pt["k"]) for pt in retrieval_curve if pt["mean_max_sim"] is not None]
    rq_ys = [pt["mean_max_sim"] for pt in retrieval_curve if pt["mean_max_sim"] is not None]
    retrieval_slope = _linear_slope(rq_xs, rq_ys)

    lg_xs = [float(pt["k"]) for pt in library_curve if pt["mean_max_sim"] is not None]
    lg_ys = [pt["mean_max_sim"] for pt in library_curve if pt["mean_max_sim"] is not None]
    library_slope = _linear_slope(lg_xs, lg_ys)

    # --- Summary string ---
    rq_final = next(
        (pt["mean_max_sim"] for pt in reversed(retrieval_curve) if pt["mean_max_sim"] is not None),
        None,
    )
    lg_final = next(
        (pt["mean_max_sim"] for pt in reversed(library_curve) if pt["mean_max_sim"] is not None),
        None,
    )

    slope_interp = (
        "improving" if retrieval_slope is not None and retrieval_slope > 0.001
        else "declining" if retrieval_slope is not None and retrieval_slope < -0.001
        else "flat"
    )

    summary_parts = [
        f"Stream: {stream_label} ({n_stream} events).",
        f"Retrieval quality (top-1 FAISS sim): final mean={rq_final}, slope={retrieval_slope} ({slope_interp}).",
    ]
    if n_failure == 0:
        summary_parts.append(
            "No failure_diagnosis data present — library-growth curve requires "
            "audit-mode pipeline run (pipeline.py --mode audit)."
        )
    else:
        summary_parts.append(
            f"Library-growth curve: {n_failure} failure candidates; "
            f"final mean={lg_final}, slope={library_slope}."
        )

    return {
        "total_events":    n_total,
        "failure_candidates": n_failure,
        "events_used":     n_stream,
        "arrival_order":   arrival_order,
        "checkpoints":     cps,
        "retrieval_quality_curve":  retrieval_curve,
        "library_growth_curve":     library_curve,
        "retrieval_quality_slope":  retrieval_slope,
        "library_growth_slope":     library_slope,
        "summary":         " ".join(summary_parts),
        "limitation":      SIMULATION_DISCLAIMER,
        "failure_only_mode": failure_only,
        "stream_label":    stream_label,
    }
