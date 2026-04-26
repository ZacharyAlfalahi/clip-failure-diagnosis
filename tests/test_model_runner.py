""" Tests for model_runner signal extraction module."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from schemas import CrossModelDisagreement, ModelSignals, SignalExtractionResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_faiss_index(dim: int = 512, n_vectors: int = 100):
    """ Create a real FAISS index with random vectors."""
    import faiss
    vectors = np.random.randn(n_vectors, dim).astype(np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(dim)
    index = faiss.IndexIDMap(index)
    ids = np.arange(n_vectors).astype(np.int64)
    index.add_with_ids(vectors, ids)
    return index


def _make_fake_data_dict(n: int = 100) -> dict:
    """ Create a fake data_dict mimicking image_metadata.pkl."""
    labels = ["cat", "dog", "person", "car", "bird"]
    d = {}
    for i in range(n):
        d[i] = {
            "image_path": f"images/{i}.jpg",
            "captions": [f"a photo of item {i}"],
            "detections": [
                {"label": labels[i % len(labels)], "bounding_box": [0, 0, 50, 50]},
            ],
            "metadata": {"width": 640, "height": 480},
        }
    return d


def _make_mock_clip_model(dim: int = 512):
    """ Create a mock CLIP model that returns random embeddings."""
    model = MagicMock()

    def fake_encode(inp, convert_to_numpy=True):
        if isinstance(inp, list):
            return np.random.randn(len(inp), dim).astype(np.float32)
        return np.random.randn(dim).astype(np.float32)

    model.encode = MagicMock(side_effect=fake_encode)
    return model


# ---------------------------------------------------------------------------
# Unit tests: CLIP signals
# ---------------------------------------------------------------------------

class TestExtractClipSignals:
    """ Test CLIP signal extraction with mocked model."""

    def setup_method(self) -> None:
        import inference.model_runner as model_runner
        model_runner._cached_text_embeddings = None

    def test_returns_expected_keys(self, tmp_path: Path) -> None:
        from inference.model_runner import extract_clip_signals, _encode_coco_text_prompts

        img = tmp_path / "test.jpg"
        _create_test_image(img)

        clip_model = _make_mock_clip_model()
        faiss_index = _make_fake_faiss_index()
        data_dict = _make_fake_data_dict()
        text_embs = _encode_coco_text_prompts(clip_model)

        result = extract_clip_signals(str(img), clip_model, faiss_index, data_dict, text_embs)

        assert "clip_confidence" in result
        assert "clip_entropy" in result
        assert "clip_neighbourhood_purity" in result
        assert "_img_embedding" in result
        assert "_clip_top_categories" in result

    def test_values_in_valid_range(self, tmp_path: Path) -> None:
        from inference.model_runner import extract_clip_signals, _encode_coco_text_prompts

        img = tmp_path / "test.jpg"
        _create_test_image(img)

        clip_model = _make_mock_clip_model()
        faiss_index = _make_fake_faiss_index()
        data_dict = _make_fake_data_dict()
        text_embs = _encode_coco_text_prompts(clip_model)

        result = extract_clip_signals(str(img), clip_model, faiss_index, data_dict, text_embs)

        assert 0.0 <= result["clip_confidence"] <= 1.0
        assert result["clip_entropy"] >= 0.0
        assert 0.0 <= result["clip_neighbourhood_purity"] <= 1.0
        assert len(result["_clip_top_categories"]) == 3

    def test_handles_missing_image_gracefully(self) -> None:
        from inference.model_runner import extract_clip_signals, _encode_coco_text_prompts

        clip_model = _make_mock_clip_model()
        text_embs = _encode_coco_text_prompts(clip_model)
        faiss_index = _make_fake_faiss_index()
        data_dict = _make_fake_data_dict()

        result = extract_clip_signals(
            "/nonexistent/image.jpg", clip_model, faiss_index, data_dict, text_embs,
        )
        assert result["clip_confidence"] == 0.0
        assert result["clip_entropy"] == 0.0


# ---------------------------------------------------------------------------
# Unit tests: SAM signals
# ---------------------------------------------------------------------------

class TestExtractSamSignals:

    def test_returns_defaults_when_predictor_is_none(self) -> None:
        from inference.model_runner import extract_sam_signals
        result = extract_sam_signals("dummy.jpg", sam_predictor=None)
        assert result["sam_iou_score"] == 0.0
        assert result["sam_stability_score"] == 0.0
        assert result["_sam_masks"] == []
        assert result["_sam_ious"] == []

    def test_computes_signals_with_mocked_predictor(self, tmp_path: Path) -> None:
        from inference.model_runner import extract_sam_signals

        img = tmp_path / "test.jpg"
        _create_test_image(img, width=640, height=480)

        predictor = MagicMock()
        fake_masks = np.zeros((3, 480, 640), dtype=bool)
        fake_masks[0, 100:200, 100:200] = True
        fake_ious = np.array([0.9, 0.7, 0.5])
        predictor.predict.return_value = (fake_masks, fake_ious, None)

        result = extract_sam_signals(str(img), predictor)
        assert result["sam_iou_score"] == 0.9       # best IoU
        assert result["sam_stability_score"] > 0.0  # std of [0.9, 0.7, 0.5]
        assert len(result["_sam_masks"]) == 1


# ---------------------------------------------------------------------------
# Unit tests: Disagreement matrix
# ---------------------------------------------------------------------------

class TestDisagreementMatrix:

    def test_full_agreement(self) -> None:
        from inference.model_runner import compute_scene_consistency

        result, intermediates = compute_scene_consistency(
            clip_confidence=0.9,
            clip_neighbourhood_purity=0.9,
            sam_mask_count=1,
            sam_boundary_ambiguity=0.1,
            sam_iou_score=0.9,
        )
        assert result.scene_consistency_score == 1.0
        assert result.all_model_consensus is True

    def test_full_disagreement(self) -> None:
        from inference.model_runner import compute_scene_consistency

        result, intermediates = compute_scene_consistency(
            clip_confidence=0.3,
            clip_neighbourhood_purity=0.2,
            sam_mask_count=5,
            sam_boundary_ambiguity=0.8,
            sam_iou_score=0.3,
        )
        assert result.scene_consistency_score < 0.67
        assert result.all_model_consensus is False

    def test_continuous_formula(self) -> None:
        """ scene_consistency_score is a float in [0, 1]."""
        from inference.model_runner import compute_scene_consistency

        result, intermediates = compute_scene_consistency(
            clip_confidence=0.5,
            clip_neighbourhood_purity=0.5,
            sam_mask_count=1,
            sam_boundary_ambiguity=0.3,
            sam_iou_score=0.5,
        )
        assert 0.0 <= result.scene_consistency_score <= 1.0

    def test_no_dino_fields(self) -> None:
        """ Result should have no DINO-related fields."""
        from inference.model_runner import compute_scene_consistency

        result, _ = compute_scene_consistency(
            clip_confidence=0.5,
            clip_neighbourhood_purity=0.5,
            sam_mask_count=1,
            sam_boundary_ambiguity=0.3,
            sam_iou_score=0.5,
        )
        assert not hasattr(result, "clip_dino_category_disagreement")
        assert not hasattr(result, "dino_sam_region_disagreement")

    def test_dino_available_flag_when_missing(self) -> None:
        """ When dino_count is None, dino_available is False and we
        evaluate only 2 checks rather than silently capping the score
        at 2/3 by trivially-passing the DINO fallback (regression for
        Issue E)."""
        from inference.model_runner import compute_scene_consistency

        result, intermediates = compute_scene_consistency(
            clip_confidence=0.3,
            clip_neighbourhood_purity=0.2,
            sam_mask_count=1,
            sam_boundary_ambiguity=0.3,
            sam_iou_score=0.9,
            dino_count=None,
        )
        assert result.dino_available is False
        assert result.checks_evaluated == 2
        assert intermediates["dino_available"] is False

    def test_dino_available_flag_when_present(self) -> None:
        from inference.model_runner import compute_scene_consistency

        result, _ = compute_scene_consistency(
            clip_confidence=0.5,
            clip_neighbourhood_purity=0.5,
            sam_mask_count=2,
            sam_boundary_ambiguity=0.3,
            sam_iou_score=0.5,
            dino_count=3,
        )
        assert result.dino_available is True
        assert result.checks_evaluated == 3


# ---------------------------------------------------------------------------
# Unit tests: Tier 2 signals
# ---------------------------------------------------------------------------

class TestTier2Signals:

    def test_clip_retrieval_instability(self) -> None:
        from inference.model_runner import extract_tier2_signals

        clip_model = _make_mock_clip_model()
        faiss_index = _make_fake_faiss_index()
        img_emb = np.random.randn(1, 512).astype(np.float32)
        result = extract_tier2_signals(
            image_path="dummy.jpg",
            clip_model=clip_model,
            faiss_index=faiss_index,
            img_embedding=img_emb,
            sam_predictor=None,
        )
        assert result["clip_retrieval_instability"] is not None
        assert 0.0 <= result["clip_retrieval_instability"] <= 1.0

    def test_no_sam_prompt_sensitivity_without_predictor(self) -> None:
        from inference.model_runner import extract_tier2_signals

        result = extract_tier2_signals(
            image_path="dummy.jpg",
            clip_model=_make_mock_clip_model(),
            faiss_index=_make_fake_faiss_index(),
            img_embedding=np.random.randn(1, 512).astype(np.float32),
            sam_predictor=None,
        )
        assert result["sam_prompt_sensitivity"] is None


class TestGroundingDinoCompat:

    def test_patch_adds_get_head_mask_and_accepts_device_arg(self) -> None:
        import torch
        from inference.model_runner import _patch_groundingdino_bert_compat

        class FakeBert:
            def __init__(self) -> None:
                self.calls = []

            def get_extended_attention_mask(self, attention_mask, input_shape, dtype=None):
                self.calls.append({
                    "device": str(attention_mask.device),
                    "dtype": dtype,
                    "shape": input_shape,
                })
                return attention_mask

        _patch_groundingdino_bert_compat(FakeBert)

        fake = FakeBert()
        mask = torch.ones((1, 4), device="cpu")
        out = fake.get_extended_attention_mask(mask, (1, 4), torch.device("cpu"))

        assert out is mask
        assert hasattr(FakeBert, "get_head_mask")
        assert fake.calls[0]["device"] == "cpu"
        assert fake.calls[0]["dtype"] is None
        assert FakeBert.get_head_mask(fake, None, 3) == [None, None, None]

    def test_get_model_device_falls_back_to_cpu_for_non_torch_objects(self) -> None:
        from inference.model_runner import _get_model_device

        assert _get_model_device(object()) in {"cpu", "cuda"}


# ---------------------------------------------------------------------------
# Integration: run_signal_extraction
# ---------------------------------------------------------------------------

class TestRunSignalExtraction:

    def setup_method(self) -> None:
        import inference.model_runner as model_runner
        model_runner._cached_text_embeddings = None

    def test_returns_signal_extraction_result(self, tmp_path: Path) -> None:
        from inference.model_runner import run_signal_extraction

        img = tmp_path / "test.jpg"
        _create_test_image(img)

        clip_model = _make_mock_clip_model()
        faiss_index = _make_fake_faiss_index()
        data_dict = _make_fake_data_dict()

        result = run_signal_extraction(
            str(img), clip_model, faiss_index, data_dict,
        )

        assert isinstance(result, SignalExtractionResult)
        assert isinstance(result.signals, ModelSignals)
        assert isinstance(result.disagreement, CrossModelDisagreement)

    def test_sam_fragmentation_index_always_set(self, tmp_path: Path) -> None:
        """ sam_fragmentation_index must be set even for non-failure candidates."""
        from inference.model_runner import run_signal_extraction

        img = tmp_path / "test.jpg"
        _create_test_image(img)

        result = run_signal_extraction(
            str(img),
            clip_model=_make_mock_clip_model(),
            faiss_index=_make_fake_faiss_index(),
            data_dict=_make_fake_data_dict(),
        )
        assert result.signals.sam_fragmentation_index is not None

    def test_no_dino_fields_in_signals(self, tmp_path: Path) -> None:
        """ ModelSignals must have no DINO fields."""
        from inference.model_runner import run_signal_extraction

        img = tmp_path / "test.jpg"
        _create_test_image(img)

        result = run_signal_extraction(
            str(img),
            clip_model=_make_mock_clip_model(),
            faiss_index=_make_fake_faiss_index(),
            data_dict=_make_fake_data_dict(),
        )
        assert result.signals.dino_detection_confidence is None
        assert not hasattr(result.signals, "dino_confidence_spread")

    def test_graceful_degradation_no_sam(self, tmp_path: Path) -> None:
        """ Pipeline should not crash with None SAM."""
        from inference.model_runner import run_signal_extraction

        img = tmp_path / "test.jpg"
        _create_test_image(img)

        result = run_signal_extraction(
            str(img),
            clip_model=_make_mock_clip_model(),
            faiss_index=_make_fake_faiss_index(),
            data_dict=_make_fake_data_dict(),
            sam_predictor=None,
        )
        assert isinstance(result, SignalExtractionResult)
        assert result.signals.sam_iou_score == 0.0

    def test_coco_category_count_used_for_fragmentation(self, tmp_path: Path) -> None:
        """ coco_category_count affects sam_fragmentation_index denominator."""
        from inference.model_runner import run_signal_extraction

        img = tmp_path / "test.jpg"
        _create_test_image(img)

        # Without SAM, mask count = 0 → fragmentation = 0/N = 0.0
        result = run_signal_extraction(
            str(img),
            clip_model=_make_mock_clip_model(),
            faiss_index=_make_fake_faiss_index(),
            data_dict=_make_fake_data_dict(),
            coco_category_count=5,
        )
        assert result.signals.sam_fragmentation_index == 0.0


# ---------------------------------------------------------------------------
# Test image helper
# ---------------------------------------------------------------------------

def _create_test_image(path: Path, width: int = 640, height: int = 480) -> None:
    """ Create a simple test JPEG image."""
    from PIL import Image
    img = Image.new("RGB", (width, height), color=(128, 128, 128))
    img.save(str(path), format="JPEG")
