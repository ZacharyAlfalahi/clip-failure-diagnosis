""" Tests for rag_tagger.py failure diagnosis functions."""

import json
import os
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from schemas import (
    CrossModelDisagreement,
    EventSummary,
    FAILURE_TAG_DEFINITIONS,
    FailureModeTag,
    ModelSignals,
    SCHEMA_VERSION,
)
import tagging.rag_tagger as rag_tagger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def query_event() -> EventSummary:
    """ A failure candidate query event with signals and disagreement."""
    return EventSummary(
        image_id=42,
        image_path="images/query.jpg",
        captions=["a blurry photo of something"],
        detected_objects=["object"],
        detection_count=1,
        width=640,
        height=480,
        model_signals=ModelSignals(
            clip_confidence=0.3,
            clip_entropy=4.2,
            clip_neighbourhood_purity=0.35,
            sam_iou_score=0.25,
            sam_stability_score=0.6,
            clip_retrieval_instability=0.7,
            sam_prompt_sensitivity=0.8,
            sam_fragmentation_index=3.5,
        ),
        disagreement=CrossModelDisagreement(
            scene_consistency_score=0.0,
            all_model_consensus=False,
        ),
    )


@pytest.fixture
def failure_neighbours() -> list[dict]:
    return [
        {
            "image_path": "images/fail_1.jpg",
            "tags": ["ZERO_SHOT_CONFUSION"],
            "severity": 0.9,
            "signals": {"clip_confidence": 0.2, "dino_detection_confidence": 0.3},
            "similarity": 0.88,
        },
        {
            "image_path": "images/fail_2.jpg",
            "tags": ["BOUNDARY_AMBIGUITY"],
            "severity": 0.7,
            "signals": {"clip_confidence": 0.4, "sam_iou_score": 0.2},
            "similarity": 0.82,
        },
    ]


@pytest.fixture
def contrastive_neighbours() -> list[dict]:
    return [
        {
            "image_path": "images/succ_1.jpg",
            "signals": {"clip_confidence": 0.9, "dino_detection_confidence": 0.85},
            "similarity": 0.75,
        },
    ]


_SENTINEL = object()


def _valid_llm_json(
    tags=_SENTINEL,
    evidence_ids=_SENTINEL,
    contrastive_ids=_SENTINEL,
    causal_summary=_SENTINEL,
    schema_version=_SENTINEL,
) -> str:
    """ Build a valid LLM JSON response with sensible defaults."""
    return json.dumps({
        "tags": ["ZERO_SHOT_CONFUSION"] if tags is _SENTINEL else tags,
        "evidence_ids": ["images/fail_1.jpg"] if evidence_ids is _SENTINEL else evidence_ids,
        "contrastive_ids": [] if contrastive_ids is _SENTINEL else contrastive_ids,
        "causal_summary": (
            "The image shows low CLIP confidence and high entropy, "
            "consistent with a zero-shot confusion failure on an out-of-distribution input."
        ) if causal_summary is _SENTINEL else causal_summary,
        "schema_version": SCHEMA_VERSION if schema_version is _SENTINEL else schema_version,
    })


# ---------------------------------------------------------------------------
# build_failure_prompt tests
# ---------------------------------------------------------------------------

class TestBuildFailurePrompt:

    def test_contains_all_tag_definitions(self, query_event, failure_neighbours, contrastive_neighbours) -> None:
        prompt = rag_tagger.build_failure_prompt(
            query_event, failure_neighbours, contrastive_neighbours,
        )
        for tag_name in FAILURE_TAG_DEFINITIONS:
            assert tag_name in prompt

    def test_contains_query_signals(self, query_event, failure_neighbours, contrastive_neighbours) -> None:
        prompt = rag_tagger.build_failure_prompt(
            query_event, failure_neighbours, contrastive_neighbours,
        )
        assert "clip_confidence=0.300" in prompt or "confidence=0.300" in prompt
        assert "consensus=False" in prompt

    def test_contains_failure_neighbours(self, query_event, failure_neighbours, contrastive_neighbours) -> None:
        prompt = rag_tagger.build_failure_prompt(
            query_event, failure_neighbours, contrastive_neighbours,
        )
        assert "fail_1.jpg" in prompt
        assert "fail_2.jpg" in prompt
        assert "ZERO_SHOT_CONFUSION" in prompt

    def test_empty_failure_neighbours(self, query_event, contrastive_neighbours) -> None:
        prompt = rag_tagger.build_failure_prompt(query_event, [], contrastive_neighbours)
        assert "novel failure" in prompt

    def test_empty_contrastive(self, query_event, failure_neighbours) -> None:
        prompt = rag_tagger.build_failure_prompt(query_event, failure_neighbours, [])
        assert "success pool below minimum" in prompt

    def test_contrastive_present(self, query_event, failure_neighbours, contrastive_neighbours) -> None:
        prompt = rag_tagger.build_failure_prompt(
            query_event, failure_neighbours, contrastive_neighbours,
        )
        assert "succ_1.jpg" in prompt

    def test_contains_schema_version(self, query_event, failure_neighbours, contrastive_neighbours) -> None:
        prompt = rag_tagger.build_failure_prompt(
            query_event, failure_neighbours, contrastive_neighbours,
        )
        assert SCHEMA_VERSION in prompt


# ---------------------------------------------------------------------------
# validate_failure_output tests
# ---------------------------------------------------------------------------

class TestValidateFailureOutput:

    def test_valid_output(self) -> None:
        raw = _valid_llm_json()
        result = rag_tagger.validate_failure_output(
            raw, {"images/fail_1.jpg"}, set(),
        )
        assert result.tags == ["ZERO_SHOT_CONFUSION"]
        assert result.evidence_ids == ["images/fail_1.jpg"]
        assert result.contrastive_ids == []
        assert result.schema_version == SCHEMA_VERSION
        assert len(result.summary) > 10

    def test_valid_with_contrastive(self) -> None:
        raw = _valid_llm_json(contrastive_ids=["images/succ_1.jpg"])
        result = rag_tagger.validate_failure_output(
            raw, {"images/fail_1.jpg"}, {"images/succ_1.jpg"},
        )
        assert result.contrastive_ids == ["images/succ_1.jpg"]

    def test_invalid_tag_rejected(self) -> None:
        raw = _valid_llm_json(tags=["CROWDED_SCENE"])
        with pytest.raises(ValueError, match="Invalid tags"):
            rag_tagger.validate_failure_output(raw, {"images/fail_1.jpg"}, set())

    def test_empty_tags_rejected(self) -> None:
        raw = _valid_llm_json(tags=[])
        with pytest.raises(ValueError, match="At least one tag"):
            rag_tagger.validate_failure_output(raw, {"images/fail_1.jpg"}, set())

    def test_invalid_evidence_id_rejected(self) -> None:
        raw = _valid_llm_json(evidence_ids=["images/nonexistent.jpg"])
        with pytest.raises(ValueError, match="do not match"):
            rag_tagger.validate_failure_output(raw, {"images/fail_1.jpg"}, set())

    def test_empty_evidence_ids_rejected(self) -> None:
        raw = _valid_llm_json(evidence_ids=[])
        with pytest.raises(ValueError, match="At least one evidence_id"):
            rag_tagger.validate_failure_output(raw, {"images/fail_1.jpg"}, set())

    def test_invalid_contrastive_id_rejected(self) -> None:
        raw = _valid_llm_json(contrastive_ids=["images/bad.jpg"])
        with pytest.raises(ValueError, match="Contrastive IDs"):
            rag_tagger.validate_failure_output(
                raw, {"images/fail_1.jpg"}, {"images/succ_1.jpg"},
            )

    def test_schema_version_mismatch(self) -> None:
        raw = _valid_llm_json(schema_version="9.9")
        with pytest.raises(ValueError, match="schema_version mismatch"):
            rag_tagger.validate_failure_output(raw, {"images/fail_1.jpg"}, set())

    def test_missing_causal_summary(self) -> None:
        data = json.loads(_valid_llm_json())
        del data["causal_summary"]
        with pytest.raises(ValueError, match="Missing required key"):
            rag_tagger.validate_failure_output(
                json.dumps(data), {"images/fail_1.jpg"}, set(),
            )

    def test_short_causal_summary_rejected(self) -> None:
        raw = _valid_llm_json(causal_summary="short")
        with pytest.raises(ValueError, match="causal_summary"):
            rag_tagger.validate_failure_output(raw, {"images/fail_1.jpg"}, set())

    def test_invalid_json_rejected(self) -> None:
        with pytest.raises(ValueError, match="not valid JSON"):
            rag_tagger.validate_failure_output(
                "not json", {"images/fail_1.jpg"}, set(),
            )


# ---------------------------------------------------------------------------
# diagnose_failure tests
# ---------------------------------------------------------------------------

class TestDiagnoseFailure:

    @patch("tagging.rag_tagger.generate")
    def test_success_on_first_attempt(
        self, mock_generate, query_event, failure_neighbours, contrastive_neighbours,
    ) -> None:
        mock_generate.return_value = _valid_llm_json()
        result = rag_tagger.diagnose_failure(
            query_event, failure_neighbours, contrastive_neighbours,
        )
        assert result.tags == ["ZERO_SHOT_CONFUSION"]
        mock_generate.assert_called_once()

    @patch("tagging.rag_tagger.generate")
    def test_retry_on_validation_failure(
        self, mock_generate, query_event, failure_neighbours, contrastive_neighbours,
    ) -> None:
        bad_json = json.dumps({"tags": ["INVALID"], "oops": True})
        good_json = _valid_llm_json()
        mock_generate.side_effect = [bad_json, good_json]

        result = rag_tagger.diagnose_failure(
            query_event, failure_neighbours, contrastive_neighbours, max_retries=2,
        )
        assert result.tags == ["ZERO_SHOT_CONFUSION"]
        assert mock_generate.call_count == 2

    @patch("tagging.rag_tagger.generate")
    def test_all_retries_fail(
        self, mock_generate, query_event, failure_neighbours, contrastive_neighbours,
    ) -> None:
        mock_generate.return_value = "not json"
        with pytest.raises(RuntimeError, match="failed validation"):
            rag_tagger.diagnose_failure(
                query_event, failure_neighbours, contrastive_neighbours, max_retries=2,
            )
