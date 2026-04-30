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


# ---------------------------------------------------------------------------
# Test image helper
# ---------------------------------------------------------------------------

def _create_test_image(path: Path, width: int = 640, height: int = 480) -> None:
    """ Create a simple test JPEG image."""
    from PIL import Image
    img = Image.new("RGB", (width, height), color=(128, 128, 128))
    img.save(str(path), format="JPEG")
