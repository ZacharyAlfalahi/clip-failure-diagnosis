""" Regression tests for the routing fixes (Issues A, B, C, D).

Locks in the contract that:
  A. agent_confidence is always the formula output and is never overwritten.
  B. quality-fail / failure-candidate / tag-trust paths are mutually exclusive.
  C. tag_trust is "skipped" on the failure-candidate path.
  D. quality gate has no upper-bound coverage check.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard.agent import (
    compute_agent_confidence,
    run_agent_pipeline,
    run_failure_agent_pipeline,
    run_quality_gate,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_features() -> dict:
    return {
        "object_count": 3,
        "avg_object_area": 0.2,
        "scene_density": 1.0,
        "unique_categories": ["dog"],
    }


@pytest.fixture
def clean_quality_metrics() -> dict:
    return {
        "image_width": 640,
        "image_height": 480,
        "detection_coverage": 0.5,
    }


@pytest.fixture
def neighbours_high_sim() -> list[dict]:
    return [
        {"similarity_score": 0.92, "event_id": f"evt_{i}"} for i in range(5)
    ]


# ---------------------------------------------------------------------------
# Issue D — no upper-bound coverage check
# ---------------------------------------------------------------------------

class TestQualityGateNoUpperBound:

    def test_full_coverage_image_passes(self, clean_features) -> None:
        passed, reason = run_quality_gate(
            quality_metrics={
                "image_width": 640,
                "image_height": 480,
                "detection_coverage": 1.0,
            },
            features=clean_features,
        )
        assert passed is True, f"Coverage 1.0 should pass; got reason={reason}"

    def test_zero_coverage_still_fails(self, clean_features) -> None:
        passed, _ = run_quality_gate(
            quality_metrics={
                "image_width": 640,
                "image_height": 480,
                "detection_coverage": 0.0,
            },
            features=clean_features,
        )
        assert passed is False


# ---------------------------------------------------------------------------
# Issue A — agent_confidence is the formula output, never overwritten
# ---------------------------------------------------------------------------

class TestAgentConfidenceFormula:

    def test_formula_matches_compute_function(
        self, clean_features, clean_quality_metrics, neighbours_high_sim,
    ) -> None:
        """ run_agent_pipeline must return the exact value of
        compute_agent_confidence. Any caller-side override of the
        confidence field is the bug we are guarding against."""
        result = run_agent_pipeline(
            features=clean_features,
            quality_metrics=clean_quality_metrics,
            neighbours=neighbours_high_sim,
            proposed_tags=["FINE_GRAINED_CONFUSION"],
            neighbour_tag_data=[{"proposed_tags": ["FINE_GRAINED_CONFUSION"]}],
        )
        expected = compute_agent_confidence(
            llm_confidence=result["llm_confidence"],
            quality_result=result["quality_check"],
            num_neighbours=len(neighbours_high_sim),
            avg_similarity=result["retrieval_route"]["avg_similarity"],
        )
        assert result["confidence"] == expected
        assert result["confidence"] > 0

    def test_failure_candidate_path_keeps_formula_confidence(
        self, clean_features, clean_quality_metrics, neighbours_high_sim,
    ) -> None:
        """ When tag-trust is skipped, agent_confidence still reflects
        the formula. (The failure agent's top_failure_similarity is a
        separate field — it does not overwrite confidence.)"""
        result = run_agent_pipeline(
            features=clean_features,
            quality_metrics=clean_quality_metrics,
            neighbours=neighbours_high_sim,
            proposed_tags=["FINE_GRAINED_CONFUSION"],
            neighbour_tag_data=[{"proposed_tags": ["FINE_GRAINED_CONFUSION"]}],
            run_tag_trust_stage=False,
        )
        assert result["confidence"] > 0
        assert result["tag_trust"]["status"] == "skipped"


# ---------------------------------------------------------------------------
# Issue C — tag_trust is "skipped" on the failure-candidate path
# ---------------------------------------------------------------------------

class TestTagTrustGating:

    def test_tag_trust_runs_on_default_path(
        self, clean_features, clean_quality_metrics, neighbours_high_sim,
    ) -> None:
        result = run_agent_pipeline(
            features=clean_features,
            quality_metrics=clean_quality_metrics,
            neighbours=neighbours_high_sim,
            proposed_tags=["FINE_GRAINED_CONFUSION"],
            neighbour_tag_data=[{"proposed_tags": ["FINE_GRAINED_CONFUSION"]}],
        )
        assert result["tag_trust"]["status"] in {
            "auto_accept", "human_review", "tag_conflict",
        }

    def test_tag_trust_skipped_on_failure_path(
        self, clean_features, clean_quality_metrics, neighbours_high_sim,
    ) -> None:
        result = run_agent_pipeline(
            features=clean_features,
            quality_metrics=clean_quality_metrics,
            neighbours=neighbours_high_sim,
            proposed_tags=["FINE_GRAINED_CONFUSION"],
            neighbour_tag_data=[{"proposed_tags": ["FINE_GRAINED_CONFUSION"]}],
            run_tag_trust_stage=False,
        )
        assert result["tag_trust"]["status"] == "skipped"


# ---------------------------------------------------------------------------
# Issue B — quality fail short-circuits even on failure-candidate path
# ---------------------------------------------------------------------------

class TestQualityFailShortCircuit:

    def test_quality_fail_returns_discard_on_failure_path(
        self, clean_features, neighbours_high_sim,
    ) -> None:
        """ If the quality gate fails, the failure-candidate path still
        respects the discard. The caller (pipeline_to_dashboard) skips
        the failure agent in this case."""
        result = run_agent_pipeline(
            features=clean_features,
            quality_metrics={
                "image_width": 100,  # below QUALITY_MIN_WIDTH
                "image_height": 100,
                "detection_coverage": 0.5,
            },
            neighbours=neighbours_high_sim,
            proposed_tags=["FINE_GRAINED_CONFUSION"],
            neighbour_tag_data=[{"proposed_tags": ["FINE_GRAINED_CONFUSION"]}],
            run_tag_trust_stage=False,
        )
        assert result["decision"] == "discard"
        assert result["quality_check"]["passed"] is False


# ---------------------------------------------------------------------------
# run_failure_agent_pipeline — ensures top_failure_similarity is exposed
# (so the caller can surface it as a separate field rather than
# overwriting agent confidence with it)
# ---------------------------------------------------------------------------

class TestFailureAgentReturnsSimilarity:

    def test_novel_failure_exposes_similarity(self) -> None:
        result = run_failure_agent_pipeline(
            signals={"clip_confidence": 0.3, "sam_iou_score": 0.4},
            disagreement={"scene_consistency_score": 0.5},
            failure_neighbours=[],
            contrastive_neighbours=[],
            diagnosis_result=None,
        )
        assert "top_failure_similarity" in result
        assert result["route"] == "novel_failure"
