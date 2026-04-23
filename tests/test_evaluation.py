"""Tests for evaluation metrics, baselines, and comparison."""

import sys
from pathlib import Path

# Ensure imports resolve
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from dashboard.data.schemas import (
    AgentDecision,
    Event,
    Features,
    Provenance,
    RetrievedNeighbour,
    ReviewAction,
    TagProposal,
)
from dashboard.evaluation.metrics import (
    acceptance_rate,
    confidence_calibration,
    compute_all_metrics,
    discard_rate,
    duplicate_detection_rate,
    jaccard_similarity,
    modification_rate,
    per_tag_precision_recall,
    rare_case_identification,
    tag_breakdown,
    tag_consistency,
    workload_reduction,
)
from dashboard.evaluation.baselines import (
    always_on_rag_tags,
    similarity_only_tags,
    similarity_only_with_event_map,
)
from dashboard.evaluation.comparison import (
    comparison_to_csv,
    comparison_to_json,
    run_comparison,
)
from dashboard.evaluation.harness import (
    validate_confidence,
    validate_dataset,
    validate_event,
    validate_schema,
    validate_vocabulary,
)


# ---- Fixtures ----

def _make_features(**overrides):
    defaults = {"object_count": 5, "avg_object_area": 0.1, "scene_density": 0.5, "unique_categories": ["person", "car"]}
    defaults.update(overrides)
    return Features(**defaults)


def _make_event(event_id="evt_0001", tags=None, proposed_tags=None, state="human_review", confidence=0.6, neighbours=None):
    return Event(
        event_id=event_id,
        image_path="http://example.com/img.jpg",
        coco_image_id=139,
        features=_make_features(),
        annotation_state=state,
        tags=tags or [],
        tag_proposal=TagProposal(
            proposed_tags=proposed_tags or ["ZERO_SHOT_CONFUSION"],
            evidence_event_ids=["evt_0002"],
            evidence_summary="Test evidence.",
            confidence=confidence,
        ),
        retrieved_neighbours=neighbours or [],
        provenance=Provenance(),
        agent_decision=AgentDecision(decision="send_to_review", confidence=confidence),
    )


def _make_action(event_id="evt_0001", action="approved", original=None, final=None):
    return ReviewAction(
        event_id=event_id,
        reviewer="Omar",
        action=action,
        original_tags=original or ["ZERO_SHOT_CONFUSION"],
        final_tags=final or ["ZERO_SHOT_CONFUSION"],
    )


def _make_neighbour(event_id="evt_0002", similarity=0.85):
    return RetrievedNeighbour(
        event_id=event_id,
        similarity_score=similarity,
        features=_make_features(),
    )


# ---- Jaccard ----

class TestJaccard:
    def test_identical_sets(self):
        assert jaccard_similarity({"a", "b"}, {"a", "b"}) == 1.0

    def test_disjoint_sets(self):
        assert jaccard_similarity({"a"}, {"b"}) == 0.0

    def test_partial_overlap(self):
        assert jaccard_similarity({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)

    def test_both_empty(self):
        assert jaccard_similarity(set(), set()) == 1.0

    def test_one_empty(self):
        assert jaccard_similarity({"a"}, set()) == 0.0


# ---- Core Metrics ----

class TestAcceptanceRate:
    def test_all_approved(self):
        actions = [_make_action(action="approved") for _ in range(5)]
        assert acceptance_rate([], actions) == 1.0

    def test_none_approved(self):
        actions = [_make_action(action="modified"), _make_action(action="discarded")]
        assert acceptance_rate([], actions) == 0.0

    def test_no_actions(self):
        assert acceptance_rate([], []) == 0.0

    def test_mixed(self):
        actions = [_make_action(action="approved"), _make_action(action="modified")]
        assert acceptance_rate([], actions) == 0.5


class TestWorkloadReduction:
    def test_all_auto(self):
        events = [_make_event(state="auto_accepted") for _ in range(4)]
        assert workload_reduction(events) == 1.0

    def test_none_auto(self):
        events = [_make_event(state="human_review") for _ in range(3)]
        assert workload_reduction(events) == 0.0

    def test_empty(self):
        assert workload_reduction([]) == 0.0


class TestDiscardRate:
    def test_some_discarded(self):
        events = [_make_event(state="discarded"), _make_event(state="reviewed")]
        assert discard_rate(events) == 0.5


class TestModificationRate:
    def test_some_modified(self):
        actions = [_make_action(action="modified"), _make_action(action="approved")]
        assert modification_rate(actions) == 0.5


class TestTagBreakdown:
    def test_counts_tags(self):
        events = [
            _make_event(tags=["ZERO_SHOT_CONFUSION", "BOUNDARY_AMBIGUITY"]),
            _make_event(tags=["ZERO_SHOT_CONFUSION"]),
        ]
        bd = tag_breakdown(events)
        assert bd["ZERO_SHOT_CONFUSION"] == 2
        assert bd["BOUNDARY_AMBIGUITY"] == 1

    def test_empty(self):
        assert tag_breakdown([]) == {}


# ---- Extended Metrics ----

class TestConfidenceCalibration:
    def test_bins_correctly(self):
        events = [
            _make_event(event_id="e1", confidence=0.2),
            _make_event(event_id="e2", confidence=0.5),
            _make_event(event_id="e3", confidence=0.9),
        ]
        actions = [
            _make_action(event_id="e1", action="approved"),
            _make_action(event_id="e2", action="modified"),
            _make_action(event_id="e3", action="approved"),
        ]
        cal = confidence_calibration(events, actions)
        assert cal["low (0.0–0.4)"]["total"] == 1
        assert cal["low (0.0–0.4)"]["approved"] == 1
        assert cal["medium (0.4–0.7)"]["approved"] == 0
        assert cal["high (0.7–1.0)"]["approved"] == 1


class TestPerTagPrecisionRecall:
    def test_perfect_match(self):
        events = [_make_event(event_id="e1")]
        actions = [_make_action(event_id="e1", original=["ZERO_SHOT_CONFUSION"], final=["ZERO_SHOT_CONFUSION"])]
        pr = per_tag_precision_recall(events, actions)
        assert pr["ZERO_SHOT_CONFUSION"]["precision"] == 1.0
        assert pr["ZERO_SHOT_CONFUSION"]["recall"] == 1.0

    def test_tag_removed(self):
        events = [_make_event(event_id="e1")]
        actions = [_make_action(event_id="e1", original=["ZERO_SHOT_CONFUSION", "BOUNDARY_AMBIGUITY"], final=["ZERO_SHOT_CONFUSION"])]
        pr = per_tag_precision_recall(events, actions)
        assert pr["BOUNDARY_AMBIGUITY"]["precision"] == 0.0
        assert pr["ZERO_SHOT_CONFUSION"]["precision"] == 1.0

    def test_tag_added(self):
        events = [_make_event(event_id="e1")]
        actions = [_make_action(event_id="e1", original=["ZERO_SHOT_CONFUSION"], final=["ZERO_SHOT_CONFUSION", "SCALE_MISMATCH"])]
        pr = per_tag_precision_recall(events, actions)
        assert pr["SCALE_MISMATCH"]["recall"] == 0.0  # wasn't proposed


class TestDuplicateDetection:
    def test_flagged_and_confirmed(self):
        events = [
            _make_event(event_id="e1", state="near_duplicate", proposed_tags=["OCCLUSION_FAILURE"]),
            _make_event(event_id="e2", state="human_review"),
        ]
        actions = [_make_action(event_id="e1", action="approved")]
        result = duplicate_detection_rate(events, actions)
        assert result["total_flagged"] == 1
        assert result["confirmed"] == 1
        assert result["confirmation_rate"] == 1.0


class TestRareCaseIdentification:
    def test_flagged_rare(self):
        events = [_make_event(event_id="e1", state="rare_case", proposed_tags=["FINE_GRAINED_CONFUSION"])]
        actions = [_make_action(event_id="e1", action="approved")]
        result = rare_case_identification(events, actions)
        assert result["total_flagged"] == 1
        assert result["confirmed"] == 1


# ---- Baselines ----

class TestBaselines:
    def test_always_on_rag(self):
        event = _make_event(proposed_tags=["ZERO_SHOT_CONFUSION", "BOUNDARY_AMBIGUITY"])
        assert always_on_rag_tags(event) == ["ZERO_SHOT_CONFUSION", "BOUNDARY_AMBIGUITY"]

    def test_similarity_only_infers_from_features(self):
        n = _make_neighbour()
        event = _make_event(neighbours=[n])
        tags = similarity_only_tags(event)
        assert len(tags) > 0  # should infer at least one tag from features

    def test_similarity_only_with_event_map(self):
        e1 = _make_event(event_id="e1", tags=["ZERO_SHOT_CONFUSION"], neighbours=[_make_neighbour(event_id="e2")])
        e2 = _make_event(event_id="e2", tags=["ZERO_SHOT_CONFUSION", "BOUNDARY_AMBIGUITY"])
        event_map = {"e1": e1, "e2": e2}
        tags = similarity_only_with_event_map(e1, event_map)
        assert "ZERO_SHOT_CONFUSION" in tags


# ---- Comparison ----

class TestComparison:
    def test_run_comparison_returns_three_strategies(self):
        events = [_make_event(event_id=f"e{i}", neighbours=[_make_neighbour()]) for i in range(5)]
        actions = [_make_action(event_id="e0")]
        result = run_comparison(events, actions)
        assert "Agent-Orchestrated" in result
        assert "Similarity-Only" in result
        assert "Always-On RAG" in result

    def test_comparison_has_expected_metrics(self):
        events = [_make_event(event_id="e0")]
        result = run_comparison(events, [])
        for strategy_data in result.values():
            assert "workload_reduction" in strategy_data
            assert "tag_consistency" in strategy_data
            assert "coverage" in strategy_data

    def test_csv_export(self):
        events = [_make_event()]
        result = run_comparison(events, [])
        csv_str = comparison_to_csv(result)
        assert "Strategy" in csv_str
        assert "Agent-Orchestrated" in csv_str

    def test_json_export(self):
        events = [_make_event()]
        result = run_comparison(events, [])
        json_str = comparison_to_json(result)
        parsed = __import__("json").loads(json_str)
        assert len(parsed) == 3


# ---- Validation Harness ----

class TestHarness:
    def test_valid_event_passes(self):
        event = _make_event()
        raw = event.model_dump()
        report = validate_event(raw, {event.event_id, "evt_0002"})
        assert report["valid"] is True

    def test_invalid_confidence_fails(self):
        ok, err = validate_confidence(1.5)
        assert ok is False

    def test_valid_confidence_passes(self):
        ok, err = validate_confidence(0.7)
        assert ok is True

    def test_invalid_vocabulary_fails(self):
        ok, invalid = validate_vocabulary(["NOT_A_REAL_TAG"])
        assert ok is False
        assert "NOT_A_REAL_TAG" in invalid

    def test_valid_vocabulary_passes(self):
        ok, invalid = validate_vocabulary(["ZERO_SHOT_CONFUSION", "SCALE_MISMATCH"])
        assert ok is True

    def test_validate_dataset(self):
        # Need two events so evidence_event_ids cross-reference resolves
        e1 = _make_event(event_id="evt_0001", proposed_tags=["ZERO_SHOT_CONFUSION"])
        e2 = _make_event(event_id="evt_0002", proposed_tags=["SCALE_MISMATCH"])
        raw = [e1.model_dump(), e2.model_dump()]
        summary = validate_dataset(raw)
        assert summary["total"] == 2
        assert summary["valid"] == 2
        assert summary["invalid_rate"] == 0.0


# ---- Compute All Metrics ----

class TestComputeAllMetrics:
    def test_returns_all_keys(self):
        events = [_make_event()]
        actions = [_make_action()]
        validation = {"total": 1, "valid": 1, "invalid": 0, "invalid_rate": 0.0, "reports": []}
        result = compute_all_metrics(events, actions, validation)

        expected_keys = [
            "acceptance_rate", "tag_consistency", "workload_reduction",
            "invalid_output_rate", "discard_rate", "modification_rate",
            "tag_breakdown", "total_events", "total_reviews",
            "events_by_state", "agent_decisions",
            "confidence_calibration", "per_tag_precision_recall",
            "duplicate_detection", "rare_case_identification",
        ]
        for key in expected_keys:
            assert key in result, f"Missing key: {key}"
