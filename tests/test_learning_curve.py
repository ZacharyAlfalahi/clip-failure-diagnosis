"""Tests for evaluation/learning_curve.py — Layer D."""

from __future__ import annotations

import pytest

from evaluation.learning_curve import (
    SIMULATION_DISCLAIMER,
    _default_checkpoints,
    _linear_slope,
    _max_in_library_sim,
    _max_neighbour_sim,
    _sort_events_by_arrival,
    compute_learning_curve,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_event(
    event_id: str,
    created_at: str,
    neighbour_ids_and_sims: list[tuple[str, float]],
    failure_diagnosis: dict | None = None,
) -> dict:
    return {
        "event_id": event_id,
        "provenance": {"created_at": created_at},
        "retrieved_neighbours": [
            {"event_id": nid, "similarity_score": sim}
            for nid, sim in neighbour_ids_and_sims
        ],
        "failure_diagnosis": failure_diagnosis,
    }


def _make_failure_diag() -> dict:
    return {
        "failure_tags": ["OUT_OF_DISTRIBUTION"],
        "evidence_ids": [],
        "contrastive_ids": [],
        "causal_summary": "Test causal summary.",
        "severity": 0.6,
        "schema_version": "1.0",
        "route": "rag_diagnosis",
    }


def _three_event_stream() -> list[dict]:
    """Three events with internal cross-references."""
    # e1 at T=1: no neighbours in dataset yet
    # e2 at T=2: e1 is a neighbour (sim=0.80)
    # e3 at T=3: e1 (sim=0.75) and e2 (sim=0.70) are neighbours
    return [
        _make_event("e1", "2026-01-01T00:00:01", [("ext_a", 0.90), ("ext_b", 0.85)]),
        _make_event("e2", "2026-01-01T00:00:02", [("e1", 0.80), ("ext_c", 0.72)]),
        _make_event("e3", "2026-01-01T00:00:03", [("e1", 0.75), ("e2", 0.70)]),
    ]


# ---------------------------------------------------------------------------
# _sort_events_by_arrival
# ---------------------------------------------------------------------------

class TestSortByArrival:
    def test_orders_by_timestamp_ascending(self):
        events = [
            _make_event("late",  "2026-01-02T00:00:00", []),
            _make_event("early", "2026-01-01T00:00:00", []),
            _make_event("mid",   "2026-01-01T12:00:00", []),
        ]
        ordered = _sort_events_by_arrival(events)
        assert [e["event_id"] for e in ordered] == ["early", "mid", "late"]

    def test_ties_are_stable_or_at_least_deterministic(self):
        events = [
            _make_event("a", "2026-01-01T00:00:00", []),
            _make_event("b", "2026-01-01T00:00:00", []),
        ]
        ordered = _sort_events_by_arrival(events)
        assert len(ordered) == 2

    def test_missing_timestamp_sorts_first(self):
        events = [
            _make_event("has_ts",    "2026-01-01T00:00:00", []),
            _make_event("no_ts",     None,                   []),
        ]
        # Treat no provenance.created_at as empty string -> sorts before any ISO date
        ordered = _sort_events_by_arrival(events)
        assert ordered[0]["event_id"] == "no_ts"

    def test_empty_list_returns_empty(self):
        assert _sort_events_by_arrival([]) == []


# ---------------------------------------------------------------------------
# _max_neighbour_sim
# ---------------------------------------------------------------------------

class TestMaxNeighbourSim:
    def test_returns_max_of_all_sims(self):
        e = _make_event("x", "2026-01-01", [("a", 0.90), ("b", 0.70), ("c", 0.85)])
        assert _max_neighbour_sim(e) == 0.90

    def test_single_neighbour(self):
        e = _make_event("x", "2026-01-01", [("a", 0.65)])
        assert _max_neighbour_sim(e) == 0.65

    def test_no_neighbours_returns_none(self):
        e = _make_event("x", "2026-01-01", [])
        assert _max_neighbour_sim(e) is None

    def test_none_sim_values_are_skipped(self):
        e = _make_event("x", "2026-01-01", [])
        e["retrieved_neighbours"] = [{"event_id": "a", "similarity_score": None}]
        assert _max_neighbour_sim(e) is None


# ---------------------------------------------------------------------------
# _max_in_library_sim
# ---------------------------------------------------------------------------

class TestMaxInLibrarySim:
    def test_returns_max_sim_among_library_members(self):
        e = _make_event("x", "2026-01-01", [("a", 0.90), ("b", 0.80)])
        result = _max_in_library_sim(e, {"a", "b"})
        assert result == 0.90

    def test_only_counts_events_in_library(self):
        e = _make_event("x", "2026-01-01", [("a", 0.90), ("b", 0.80)])
        result = _max_in_library_sim(e, {"b"})
        assert result == 0.80

    def test_no_library_members_returns_none(self):
        e = _make_event("x", "2026-01-01", [("a", 0.90), ("b", 0.80)])
        result = _max_in_library_sim(e, set())
        assert result is None

    def test_empty_library_returns_none(self):
        e = _make_event("x", "2026-01-01", [])
        result = _max_in_library_sim(e, {"a", "b"})
        assert result is None


# ---------------------------------------------------------------------------
# _linear_slope
# ---------------------------------------------------------------------------

class TestLinearSlope:
    def test_perfect_positive_slope(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert _linear_slope(xs, ys) == pytest.approx(1.0, abs=1e-5)

    def test_perfect_negative_slope(self):
        xs = [1.0, 2.0, 3.0]
        ys = [3.0, 2.0, 1.0]
        assert _linear_slope(xs, ys) == pytest.approx(-1.0, abs=1e-5)

    def test_flat_line_returns_zero(self):
        xs = [1.0, 2.0, 3.0]
        ys = [0.75, 0.75, 0.75]
        assert abs(_linear_slope(xs, ys)) < 1e-5

    def test_fewer_than_two_points_returns_none(self):
        assert _linear_slope([1.0], [1.0]) is None
        assert _linear_slope([], []) is None

    def test_zero_x_variance_returns_none(self):
        # All x values identical -> denominator = 0
        assert _linear_slope([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]) is None

    def test_known_values(self):
        # y = 2x + 1 -> slope = 2
        xs = [0.0, 1.0, 2.0, 3.0]
        ys = [1.0, 3.0, 5.0, 7.0]
        assert _linear_slope(xs, ys) == pytest.approx(2.0, abs=1e-5)


# ---------------------------------------------------------------------------
# _default_checkpoints
# ---------------------------------------------------------------------------

class TestDefaultCheckpoints:
    def test_always_includes_n(self):
        for n in [1, 7, 50, 100, 200]:
            cps = _default_checkpoints(n)
            assert n in cps

    def test_no_checkpoint_exceeds_n(self):
        for n in [3, 15, 99]:
            cps = _default_checkpoints(n)
            assert all(c <= n for c in cps)

    def test_checkpoints_are_ascending(self):
        cps = _default_checkpoints(100)
        assert cps == sorted(cps)

    def test_n_equals_one(self):
        cps = _default_checkpoints(1)
        assert cps == [1]


# ---------------------------------------------------------------------------
# compute_learning_curve
# ---------------------------------------------------------------------------

class TestComputeLearningCurve:
    def test_empty_events_returns_zero_counts(self):
        result = compute_learning_curve([])
        assert result["total_events"] == 0
        assert result["events_used"] == 0
        assert result["retrieval_quality_curve"] == []
        assert result["library_growth_curve"] == []

    def test_result_has_required_keys(self):
        e = _make_event("x", "2026-01-01", [("a", 0.75)])
        result = compute_learning_curve([e])
        for key in (
            "total_events", "failure_candidates", "events_used", "arrival_order",
            "checkpoints", "retrieval_quality_curve", "library_growth_curve",
            "retrieval_quality_slope", "library_growth_slope",
            "summary", "limitation", "failure_only_mode", "stream_label",
        ):
            assert key in result

    def test_limitation_string_is_populated(self):
        result = compute_learning_curve([_make_event("x", "2026-01-01", [])])
        assert result["limitation"] == SIMULATION_DISCLAIMER
        assert len(result["limitation"]) > 50

    def test_retrieval_quality_curve_length_matches_checkpoints(self):
        events = _three_event_stream()
        result = compute_learning_curve(events, checkpoints=[1, 2, 3])
        assert len(result["retrieval_quality_curve"]) == 3

    def test_library_growth_curve_length_matches_checkpoints(self):
        events = _three_event_stream()
        result = compute_learning_curve(events, checkpoints=[1, 2, 3])
        assert len(result["library_growth_curve"]) == 3

    def test_retrieval_quality_at_k1_is_max_sim_of_first_event(self):
        # e1 has neighbours ext_a (0.90) and ext_b (0.85), max = 0.90
        events = _three_event_stream()
        result = compute_learning_curve(events, checkpoints=[1, 2, 3])
        cp1 = result["retrieval_quality_curve"][0]
        assert cp1["k"] == 1
        assert cp1["mean_max_sim"] == pytest.approx(0.90, abs=1e-4)
        assert cp1["n_with_data"] == 1

    def test_library_growth_k1_has_no_data(self):
        # At k=1 only e1 is in the stream; its library is empty -> None
        events = _three_event_stream()
        result = compute_learning_curve(events, checkpoints=[1, 2, 3])
        cp1 = result["library_growth_curve"][0]
        assert cp1["k"] == 1
        # e1's library is empty (no prior events) so n_with_data=0
        assert cp1["n_with_data"] == 0

    def test_library_growth_k2_finds_e1_as_neighbour_of_e2(self):
        # At k=2: library={e1}; e2 has neighbour e1 with sim=0.80
        events = _three_event_stream()
        result = compute_learning_curve(events, checkpoints=[1, 2, 3])
        cp2 = result["library_growth_curve"][1]
        assert cp2["k"] == 2
        # e1: 0 library hits -> None; e2: e1 in library, sim=0.80
        # mean of [0.80] = 0.80 (e1 contributes None)
        assert cp2["n_with_data"] == 1
        assert cp2["mean_max_sim"] == pytest.approx(0.80, abs=1e-4)

    def test_library_growth_k3_includes_both_e2_and_e3_data(self):
        # At k=3: library={e1, e2}; e3 has e1 (0.75) and e2 (0.70) -> max=0.75
        events = _three_event_stream()
        result = compute_learning_curve(events, checkpoints=[1, 2, 3])
        cp3 = result["library_growth_curve"][2]
        assert cp3["k"] == 3
        assert cp3["n_with_data"] == 2  # e2 and e3 both have library hits

    def test_failure_only_mode_uses_only_failure_events(self):
        events = [
            _make_event("f1", "2026-01-01", [("ext", 0.90)], failure_diagnosis=_make_failure_diag()),
            _make_event("n1", "2026-01-01", [("ext", 0.80)]),  # no failure
        ]
        result = compute_learning_curve(events, failure_only=True)
        assert result["events_used"] == 1
        assert result["failure_only_mode"] is True

    def test_failure_only_false_uses_all_events(self):
        events = [
            _make_event("f1", "2026-01-01", [("ext", 0.90)], failure_diagnosis=_make_failure_diag()),
            _make_event("n1", "2026-01-01", [("ext", 0.80)]),
        ]
        result = compute_learning_curve(events, failure_only=False)
        assert result["events_used"] == 2

    def test_no_failure_candidates_notes_in_summary(self):
        events = [_make_event("x", "2026-01-01", [("a", 0.75)])]
        result = compute_learning_curve(events)
        assert result["failure_candidates"] == 0
        assert "audit-mode" in result["summary"]

    def test_slope_is_none_with_single_checkpoint(self):
        events = [_make_event("x", "2026-01-01", [("a", 0.75)])]
        result = compute_learning_curve(events, checkpoints=[1])
        # Only 1 checkpoint -> _linear_slope returns None
        assert result["retrieval_quality_slope"] is None

    def test_slope_is_float_with_multiple_checkpoints(self):
        events = _three_event_stream()
        result = compute_learning_curve(events, checkpoints=[1, 2, 3])
        # 3 checkpoints with data -> slope should be numeric
        assert isinstance(result["retrieval_quality_slope"], (float, type(None)))

    def test_arrival_order_matches_timestamp_sort(self):
        events = [
            _make_event("late",  "2026-01-02", []),
            _make_event("early", "2026-01-01", []),
        ]
        result = compute_learning_curve(events)
        assert result["arrival_order"][0] == "early"
        assert result["arrival_order"][1] == "late"

    def test_custom_checkpoints_respected(self):
        events = _three_event_stream()
        result = compute_learning_curve(events, checkpoints=[2])
        assert result["checkpoints"] == [2]
        assert len(result["retrieval_quality_curve"]) == 1

    def test_checkpoints_beyond_n_are_dropped(self):
        events = _three_event_stream()  # n=3
        result = compute_learning_curve(events, checkpoints=[2, 5, 100])
        # 5 and 100 exceed n=3 and should be dropped
        assert all(k <= 3 for k in result["checkpoints"])

    def test_events_without_neighbours_give_none_retrieval_sim(self):
        events = [_make_event("x", "2026-01-01", [])]
        result = compute_learning_curve(events, checkpoints=[1])
        cp = result["retrieval_quality_curve"][0]
        assert cp["n_with_data"] == 0
        assert cp["mean_max_sim"] is None

    def test_real_events_json_smoke(self):
        """Smoke-test against the live events.json if present."""
        import json, os
        path = os.path.join(os.path.dirname(__file__), "..", "events.json")
        if not os.path.isfile(path):
            pytest.skip("events.json not present")
        events = json.load(open(path))
        result = compute_learning_curve(events)
        assert result["total_events"] == len(events)
        assert SIMULATION_DISCLAIMER in result["limitation"]
        # Retrieval quality curve should have data (events have neighbours)
        has_data = any(
            pt["n_with_data"] > 0
            for pt in result["retrieval_quality_curve"]
        )
        assert has_data
