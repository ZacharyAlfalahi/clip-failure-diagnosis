"""Tests for evaluation/extended_harness.py — Layer B sanity checks."""

from __future__ import annotations

import copy
import pytest

from evaluation.extended_harness import (
    check_confidence_floors,
    check_evidence_file_paths,
    check_failure_path_integrity,
    check_impossible_values,
    check_missing_neighbours,
    check_routing_coherence,
    run_sanity_checks,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_event(**overrides) -> dict:
    """Minimal valid event dict that passes all checks."""
    base = {
        "event_id": "evt_0001",
        "annotation_state": "human_review",
        "tags": [],
        "retrieved_neighbours": [
            {"event_id": "evt_0002", "similarity_score": 0.75, "features": {}},
        ],
        "tag_proposal": {
            "proposed_tags": ["OUT_OF_DISTRIBUTION"],
            "evidence_event_ids": ["evt_0002"],
            "evidence_summary": "test",
            "confidence": 0.45,
        },
        "agent_decision": {
            "decision": "discard",
            "confidence": 0.40,
            "reasoning": "Quality gate failed.",
            "quality_check": {"passed": False, "reason": "Resolution too low (0x0)", "metrics": {}},
            "duplication_check": {"status": "pass", "max_similarity": 0.75, "avg_similarity": 0.75, "num_above_threshold": 0},
            "tag_trust": {"status": "tag_conflict", "tag_agreement": 0.0, "confidence": 0.45, "reasoning": ""},
        },
        "model_signals": None,
        "cross_model_disagreement": None,
        "failure_diagnosis": None,
    }
    base.update(overrides)
    return base


def _make_event_pair() -> list[dict]:
    """Two events that reference each other — used for evidence grounding tests."""
    e1 = _make_event(event_id="evt_0001")
    e2 = _make_event(
        event_id="evt_0002",
        annotation_state="human_review",
        retrieved_neighbours=[{"event_id": "evt_0001", "similarity_score": 0.75, "features": {}}],
        tag_proposal={
            "proposed_tags": ["OUT_OF_DISTRIBUTION"],
            "evidence_event_ids": ["evt_0001"],
            "evidence_summary": "test",
            "confidence": 0.45,
        },
    )
    return [e1, e2]


# ---------------------------------------------------------------------------
# check_routing_coherence
# ---------------------------------------------------------------------------

class TestRoutingCoherence:
    def test_discard_with_human_review_is_clean(self):
        events = [_make_event(annotation_state="human_review")]
        assert check_routing_coherence(events) == []

    def test_auto_accept_with_auto_accepted_is_clean(self):
        e = _make_event(
            annotation_state="auto_accepted",
            agent_decision={
                "decision": "auto_accept",
                "confidence": 0.60,
                "reasoning": "",
                "quality_check": {"passed": True, "reason": "", "metrics": {}},
                "duplication_check": {"status": "pass", "max_similarity": 0.75, "avg_similarity": 0.75, "num_above_threshold": 0},
                "tag_trust": {"status": "auto_accept", "tag_agreement": 0.5, "confidence": 0.60, "reasoning": ""},
            },
        )
        assert check_routing_coherence([e]) == []

    def test_auto_accept_with_wrong_state_is_error(self):
        e = _make_event(
            annotation_state="human_review",
            agent_decision={
                "decision": "auto_accept",
                "confidence": 0.60,
                "reasoning": "",
                "quality_check": {"passed": True, "reason": "", "metrics": {}},
                "duplication_check": {"status": "pass", "max_similarity": 0.75, "avg_similarity": 0.75, "num_above_threshold": 0},
                "tag_trust": {"status": "auto_accept", "tag_agreement": 0.5, "confidence": 0.60, "reasoning": ""},
            },
        )
        violations = check_routing_coherence([e])
        assert len(violations) == 1
        assert violations[0]["severity"] == "error"
        assert violations[0]["check"] == "routing_coherence"

    def test_send_to_review_with_near_duplicate_is_clean(self):
        e = _make_event(
            annotation_state="near_duplicate",
            agent_decision={
                "decision": "send_to_review",
                "confidence": 0.45,
                "reasoning": "",
                "quality_check": {"passed": True, "reason": "", "metrics": {}},
                "duplication_check": {"status": "near_duplicate", "max_similarity": 0.97, "avg_similarity": 0.97, "num_above_threshold": 1},
                "tag_trust": {"status": "human_review", "tag_agreement": 0.3, "confidence": 0.45, "reasoning": ""},
            },
        )
        assert check_routing_coherence([e]) == []

    def test_auto_failure_tag_with_correct_state_is_clean(self):
        e = _make_event(
            annotation_state="auto_failure_tagged",
            agent_decision={
                "decision": "auto_failure_tag",
                "confidence": 0.80,
                "reasoning": "",
                "quality_check": {"passed": True, "reason": "", "metrics": {}},
                "duplication_check": {"status": "pass", "max_similarity": 0.90, "avg_similarity": 0.90, "num_above_threshold": 0},
                "tag_trust": {"status": "auto_accept", "tag_agreement": 0.5, "confidence": 0.80, "reasoning": ""},
            },
        )
        assert check_routing_coherence([e]) == []

    def test_auto_failure_tag_with_wrong_state_is_error(self):
        e = _make_event(
            annotation_state="human_review",
            agent_decision={
                "decision": "auto_failure_tag",
                "confidence": 0.80,
                "reasoning": "",
                "quality_check": {"passed": True, "reason": "", "metrics": {}},
                "duplication_check": {"status": "pass", "max_similarity": 0.90, "avg_similarity": 0.90, "num_above_threshold": 0},
                "tag_trust": {"status": "auto_accept", "tag_agreement": 0.5, "confidence": 0.80, "reasoning": ""},
            },
        )
        violations = check_routing_coherence([e])
        assert any(v["severity"] == "error" for v in violations)

    def test_missing_decision_is_warning(self):
        e = _make_event()
        e["agent_decision"] = {"confidence": 0.40}  # no decision key
        violations = check_routing_coherence([e])
        assert len(violations) == 1
        assert violations[0]["severity"] == "warning"

    def test_unknown_decision_value_is_error(self):
        e = _make_event()
        e["agent_decision"]["decision"] = "teleport"
        violations = check_routing_coherence([e])
        assert len(violations) == 1
        assert violations[0]["severity"] == "error"

    def test_reviewed_state_accepted_for_auto_accept(self):
        """Post-review 'reviewed' state is valid for any decision."""
        e = _make_event(
            annotation_state="reviewed",
            agent_decision={
                "decision": "auto_accept",
                "confidence": 0.65,
                "reasoning": "",
                "quality_check": {"passed": True, "reason": "", "metrics": {}},
                "duplication_check": {"status": "pass", "max_similarity": 0.75, "avg_similarity": 0.75, "num_above_threshold": 0},
                "tag_trust": {"status": "auto_accept", "tag_agreement": 0.5, "confidence": 0.65, "reasoning": ""},
            },
        )
        assert check_routing_coherence([e]) == []


# ---------------------------------------------------------------------------
# check_confidence_floors
# ---------------------------------------------------------------------------

class TestConfidenceFloors:
    def _auto_accept_event(self, tt_conf: float, tt_status: str = "auto_accept") -> dict:
        e = _make_event(
            annotation_state="auto_accepted",
            agent_decision={
                "decision": "auto_accept",
                "confidence": 0.65,
                "reasoning": "",
                "quality_check": {"passed": True, "reason": "", "metrics": {}},
                "duplication_check": {"status": "pass", "max_similarity": 0.75, "avg_similarity": 0.75, "num_above_threshold": 0},
                "tag_trust": {"status": tt_status, "tag_agreement": 0.5, "confidence": tt_conf, "reasoning": ""},
            },
        )
        return e

    def test_valid_auto_accept_no_violations(self):
        e = self._auto_accept_event(tt_conf=0.60)
        assert check_confidence_floors([e]) == []

    def test_auto_accept_with_low_confidence_is_error(self):
        e = self._auto_accept_event(tt_conf=0.40)
        violations = check_confidence_floors([e])
        assert any(v["check"] == "confidence_floor" and v["severity"] == "error" for v in violations)

    def test_auto_accept_with_wrong_tt_status_is_error(self):
        e = self._auto_accept_event(tt_conf=0.60, tt_status="human_review")
        violations = check_confidence_floors([e])
        assert any(v["severity"] == "error" for v in violations)

    def test_non_auto_accept_decision_is_skipped(self):
        e = _make_event()  # decision="discard"
        assert check_confidence_floors([e]) == []

    def test_at_exact_threshold_no_violation(self):
        e = self._auto_accept_event(tt_conf=0.55)
        assert check_confidence_floors([e]) == []


# ---------------------------------------------------------------------------
# check_impossible_values
# ---------------------------------------------------------------------------

class TestImpossibleValues:
    def test_clean_event_no_violations(self):
        assert check_impossible_values([_make_event()]) == []

    def test_agent_confidence_above_one_is_error(self):
        e = _make_event()
        e["agent_decision"]["confidence"] = 1.5
        violations = check_impossible_values([e])
        assert any("agent_decision.confidence" in v["detail"] for v in violations)

    def test_agent_confidence_negative_is_error(self):
        e = _make_event()
        e["agent_decision"]["confidence"] = -0.1
        violations = check_impossible_values([e])
        assert any(v["severity"] == "error" for v in violations)

    def test_neighbour_sim_slightly_above_one_is_tolerated(self):
        """FAISS floating-point can give 1.001 — allow up to 1.01."""
        e = _make_event()
        e["retrieved_neighbours"][0]["similarity_score"] = 1.005
        violations = check_impossible_values([e])
        assert violations == []

    def test_neighbour_sim_far_above_one_is_error(self):
        e = _make_event()
        e["retrieved_neighbours"][0]["similarity_score"] = 1.5
        violations = check_impossible_values([e])
        assert any(v["severity"] == "error" for v in violations)

    def test_neighbour_sim_negative_is_error(self):
        e = _make_event()
        e["retrieved_neighbours"][0]["similarity_score"] = -0.05
        violations = check_impossible_values([e])
        assert any(v["severity"] == "error" for v in violations)

    def test_severity_above_one_is_error(self):
        e = _make_event(failure_diagnosis={
            "failure_tags": ["OUT_OF_DISTRIBUTION"],
            "evidence_ids": [],
            "contrastive_ids": [],
            "causal_summary": "test summary",
            "severity": 1.2,
            "schema_version": "1.0",
            "route": "rag_diagnosis",
        })
        violations = check_impossible_values([e])
        assert any("failure_diagnosis.severity" in v["detail"] for v in violations)

    def test_clip_confidence_above_one_is_error(self):
        e = _make_event(model_signals={"clip_confidence": 1.1})
        violations = check_impossible_values([e])
        assert any("clip_confidence" in v["detail"] for v in violations)

    def test_fragmentation_index_negative_is_error(self):
        e = _make_event(model_signals={"sam_fragmentation_index": -0.5})
        violations = check_impossible_values([e])
        assert any("sam_fragmentation_index" in v["detail"] for v in violations)

    def test_fragmentation_index_large_positive_is_allowed(self):
        """Fragmentation index is unbounded above — only negative is impossible."""
        e = _make_event(model_signals={"sam_fragmentation_index": 10.0})
        violations = check_impossible_values([e])
        assert all("sam_fragmentation_index" not in v["detail"] for v in violations)

    def test_non_numeric_confidence_is_error(self):
        e = _make_event()
        e["agent_decision"]["confidence"] = "high"
        violations = check_impossible_values([e])
        assert any(v["severity"] == "error" for v in violations)


# ---------------------------------------------------------------------------
# check_failure_path_integrity
# ---------------------------------------------------------------------------

def _make_failure_diag(**overrides) -> dict:
    base = {
        "failure_tags": ["OUT_OF_DISTRIBUTION"],
        "evidence_ids": ["/images/img_001.jpg"],
        "contrastive_ids": [],
        "causal_summary": "CLIP confidence is very low, suggesting the image is far from the training distribution.",
        "severity": 0.65,
        "schema_version": "1.0",
        "route": "rag_diagnosis",
    }
    base.update(overrides)
    return base


class TestFailurePathIntegrity:
    def test_clean_failure_event_no_violations(self):
        e = _make_event(
            failure_diagnosis=_make_failure_diag(),
            model_signals={"clip_confidence": 0.3},
        )
        assert check_failure_path_integrity([e]) == []

    def test_diagnosis_without_signals_is_error(self):
        e = _make_event(failure_diagnosis=_make_failure_diag(), model_signals=None)
        violations = check_failure_path_integrity([e])
        assert any(v["severity"] == "error" and "model_signals" in v["detail"] for v in violations)

    def test_empty_causal_summary_for_rag_is_error(self):
        e = _make_event(
            failure_diagnosis=_make_failure_diag(causal_summary="   ", route="rag_diagnosis"),
            model_signals={"clip_confidence": 0.3},
        )
        violations = check_failure_path_integrity([e])
        assert any("causal_summary" in v["detail"] for v in violations)

    def test_empty_causal_summary_for_novel_is_not_flagged(self):
        """Novel failure may not have a diagnosis yet."""
        e = _make_event(
            failure_diagnosis=_make_failure_diag(
                causal_summary="", route="novel_failure", evidence_ids=[]
            ),
            model_signals={"clip_confidence": 0.3},
        )
        violations = check_failure_path_integrity([e])
        # Only the empty tags check might fire, not causal_summary
        assert not any("causal_summary" in v["detail"] for v in violations)

    def test_empty_failure_tags_is_error(self):
        e = _make_event(
            failure_diagnosis=_make_failure_diag(failure_tags=[]),
            model_signals={"clip_confidence": 0.3},
        )
        violations = check_failure_path_integrity([e])
        assert any("failure_tags" in v["detail"] for v in violations)

    def test_unknown_route_is_error(self):
        e = _make_event(
            failure_diagnosis=_make_failure_diag(route="magic_route"),
            model_signals={"clip_confidence": 0.3},
        )
        violations = check_failure_path_integrity([e])
        assert any("route" in v["detail"] for v in violations)

    def test_empty_evidence_for_known_failure_is_warning(self):
        e = _make_event(
            failure_diagnosis=_make_failure_diag(route="known_failure", evidence_ids=[]),
            model_signals={"clip_confidence": 0.3},
        )
        violations = check_failure_path_integrity([e])
        assert any(v["severity"] == "warning" and "evidence_ids" in v["detail"] for v in violations)

    def test_event_without_diagnosis_is_skipped(self):
        e = _make_event(failure_diagnosis=None)
        assert check_failure_path_integrity([e]) == []


# ---------------------------------------------------------------------------
# check_evidence_file_paths
# ---------------------------------------------------------------------------

class TestEvidenceFilePaths:
    def test_no_image_dir_returns_empty(self):
        e = _make_event(failure_diagnosis=_make_failure_diag())
        assert check_evidence_file_paths([e], image_dir=None) == []

    def test_missing_file_is_warning(self, tmp_path):
        e = _make_event(
            failure_diagnosis=_make_failure_diag(
                evidence_ids=[str(tmp_path / "nonexistent.jpg")]
            ),
        )
        violations = check_evidence_file_paths([e], image_dir=str(tmp_path))
        assert len(violations) == 1
        assert violations[0]["severity"] == "warning"

    def test_existing_file_no_violation(self, tmp_path):
        img = tmp_path / "real.jpg"
        img.write_bytes(b"fake")
        e = _make_event(failure_diagnosis=_make_failure_diag(evidence_ids=[str(img)]))
        assert check_evidence_file_paths([e], image_dir=str(tmp_path)) == []

    def test_non_string_evidence_id_is_error(self, tmp_path):
        e = _make_event(failure_diagnosis=_make_failure_diag(evidence_ids=[123]))
        violations = check_evidence_file_paths([e], image_dir=str(tmp_path))
        assert any(v["severity"] == "error" for v in violations)

    def test_no_diagnosis_is_skipped(self, tmp_path):
        e = _make_event(failure_diagnosis=None)
        assert check_evidence_file_paths([e], image_dir=str(tmp_path)) == []


# ---------------------------------------------------------------------------
# check_missing_neighbours
# ---------------------------------------------------------------------------

class TestMissingNeighbours:
    def test_clean_pair_no_violations(self):
        events = _make_event_pair()
        assert check_missing_neighbours(events) == []

    def test_dangling_evidence_id_is_error(self):
        e = _make_event(
            event_id="evt_solo",
            tag_proposal={
                "proposed_tags": [],
                "evidence_event_ids": ["evt_ghost"],
                "evidence_summary": "",
                "confidence": 0.4,
            },
        )
        violations = check_missing_neighbours([e])
        assert any(v["severity"] == "error" and "evt_ghost" in v["detail"] for v in violations)

    def test_evidence_with_no_neighbours_is_warning(self):
        e = _make_event(
            event_id="evt_solo",
            retrieved_neighbours=[],
            tag_proposal={
                "proposed_tags": [],
                "evidence_event_ids": ["evt_solo"],
                "evidence_summary": "",
                "confidence": 0.4,
            },
        )
        violations = check_missing_neighbours([e])
        assert any(v["severity"] == "warning" for v in violations)

    def test_empty_evidence_ids_no_violation(self):
        e = _make_event()
        e["tag_proposal"]["evidence_event_ids"] = []
        assert check_missing_neighbours([e]) == []


# ---------------------------------------------------------------------------
# run_sanity_checks (integration)
# ---------------------------------------------------------------------------

class TestRunSanityChecks:
    def test_clean_dataset_zero_violations(self):
        events = _make_event_pair()
        result = run_sanity_checks(events)
        assert result["total_violations"] == 0
        assert result["error_count"] == 0
        assert result["warning_count"] == 0

    def test_result_has_required_keys(self):
        result = run_sanity_checks([_make_event()])
        for key in ("total_events", "total_violations", "error_count",
                    "warning_count", "by_check", "all_violations"):
            assert key in result

    def test_by_check_has_all_check_names(self):
        result = run_sanity_checks([_make_event()])
        expected = {
            "routing_coherence", "confidence_floors", "impossible_values",
            "failure_path_integrity", "evidence_file_paths", "missing_neighbours",
        }
        assert set(result["by_check"].keys()) == expected

    def test_counts_are_consistent(self):
        e = _make_event()
        e["agent_decision"]["confidence"] = 1.5  # one impossible value
        result = run_sanity_checks([e])
        total = result["error_count"] + result["warning_count"]
        assert total == result["total_violations"]
        assert len(result["all_violations"]) == result["total_violations"]

    def test_real_events_json_runs_without_crash(self):
        """Smoke-test against the live events.json if it is present."""
        import json, os
        path = os.path.join(os.path.dirname(__file__), "..", "events.json")
        if not os.path.isfile(path):
            pytest.skip("events.json not present")
        events = json.load(open(path))
        result = run_sanity_checks(events)
        assert "total_events" in result
        assert result["total_events"] == len(events)
