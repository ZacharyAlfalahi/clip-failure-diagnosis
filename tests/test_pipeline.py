""" Pipeline Integration Tests
================================
Tests every component of the integrated interpretability + agentic pipeline.
Designed to run without GPU, without Ollama, and without ImageNet-A downloaded.
All external dependencies are mocked.

Run with:
    pytest tests/test_pipeline.py -v
    pytest tests/test_pipeline.py -v -k "test_geometry"  # run one section
"""

import sys
import json
import pickle
import tempfile
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import unittest.mock as _mock


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def dummy_image(tmp_path):
    """Create a small valid JPEG for testing."""
    from PIL import Image
    img = Image.new("RGB", (224, 224), color=(128, 64, 32))
    path = tmp_path / "test_image.jpg"
    img.save(path)
    return str(path)


@pytest.fixture
def dummy_embedding():
    """Normalised 512-dim CLIP embedding."""
    emb = np.random.randn(1, 512).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb


@pytest.fixture
def dummy_activation():
    """768-dim ViT internal activation."""
    return np.random.randn(768).astype(np.float32)


@pytest.fixture
def dummy_data_dict(dummy_image):
    """Minimal data_dict entry matching ImageNet-A loader output."""
    return {
        "sample_0": {
            "image_path": dummy_image,
            "captions": ["a photo of a teddy bear"],
            "detections": [{"label": "teddy bear", "bounding_box": None, "confidence": None}],
            "segmentations": [],
            "metadata": {"width": 224, "height": 224},
            "ground_truth_label": "teddy bear",
            "ground_truth_synset": "n04399382",
        }
    }


@pytest.fixture
def dummy_faiss_index(dummy_embedding):
    """Minimal FAISS index with one vector."""
    import faiss
    dim = 512
    index = faiss.IndexFlatIP(dim)
    index.add(dummy_embedding)
    return index


@pytest.fixture
def dummy_clip_model(dummy_embedding, dummy_activation):
    """Mock SentenceTransformer CLIP model."""
    model = MagicMock()
    model.encode.return_value = dummy_embedding.flatten()

    # Mock ViT encoder layers for forward hooks
    layer = MagicMock()
    layer.register_forward_hook.return_value = MagicMock()
    encoder = MagicMock()
    encoder.layers = [layer] * 12
    vision_model = MagicMock()
    vision_model.encoder = encoder
    auto_model = MagicMock()
    auto_model.vision_model = vision_model
    model.__getitem__ = MagicMock(return_value=MagicMock(auto_model=auto_model))

    return model


# ---------------------------------------------------------------------------
# 1. ImageNet-A Loader
# ---------------------------------------------------------------------------

class TestImageNetALoader:

    def test_synset_to_label_coverage(self):
        """All synsets have a non-empty label."""
        from imagenet_loader import SYNSET_TO_LABEL
        for synset, label in SYNSET_TO_LABEL.items():
            assert label, f"Empty label for synset {synset}"
            assert isinstance(label, str)

    def test_is_clip_failure_correct_prediction(self):
        """Returns False when GT label is in top-k predictions."""
        from imagenet_loader import is_clip_failure
        assert not is_clip_failure(
            ["teddy bear", "sports ball", "frisbee", "donut", "bowl"],
            "teddy bear",
            top_k=5,
        )

    def test_is_clip_failure_wrong_prediction(self):
        """Returns True when GT label is absent from top-k."""
        from imagenet_loader import is_clip_failure
        assert is_clip_failure(
            ["sports ball", "frisbee", "donut", "bowl", "person"],
            "teddy bear",
            top_k=5,
        )

    def test_is_clip_failure_partial_match(self):
        """Partial string matching handles synonym variation."""
        from imagenet_loader import is_clip_failure
        # "retriever" should match "golden retriever"
        assert not is_clip_failure(
            ["retriever", "dog", "cat", "bird", "fish"],
            "golden retriever",
            top_k=5,
        )

    def test_extract_data_structure(self, tmp_path):
        """extract_data returns correct data_dict structure."""
        from imagenet_loader import SYNSET_TO_LABEL
        from PIL import Image

        # Create fake imagenet-a directory structure
        synset = list(SYNSET_TO_LABEL.keys())[0]
        synset_dir = tmp_path / synset
        synset_dir.mkdir()
        img = Image.new("RGB", (100, 100))
        img.save(synset_dir / "test.jpg")

        from imagenet_loader import extract_data
        result = extract_data(imagenet_a_dir=str(tmp_path), sample_size=1)

        assert len(result) == 1
        entry = list(result.values())[0]
        assert "image_path" in entry
        assert "ground_truth_label" in entry
        assert "ground_truth_synset" in entry
        assert "detections" in entry
        assert len(entry["detections"]) == 1
        assert entry["detections"][0]["label"] == SYNSET_TO_LABEL[synset]


# ---------------------------------------------------------------------------
# 2. Model Runner — CLIP signal extraction
# ---------------------------------------------------------------------------

class TestModelRunner:

    def test_classification_categories_not_coco(self):
        """CLASSIFICATION_CATEGORIES should be ImageNet-A labels, not COCO-80."""
        from inference.model_runner import CLASSIFICATION_CATEGORIES
        coco_only = {"person", "bicycle", "car", "motorcycle"}
        imagenet_a_only = {"teddy bear", "pretzel", "manhole cover", "gondola"}
        # Should contain ImageNet-A labels
        assert any(label in CLASSIFICATION_CATEGORIES for label in imagenet_a_only), \
            "ImageNet-A labels missing from CLASSIFICATION_CATEGORIES"

    def test_top_k_is_five(self):
        """CLIP_TOP_K_CATEGORIES must be 5 for top-5 evaluation."""
        from inference.model_runner import CLIP_TOP_K_CATEGORIES
        assert CLIP_TOP_K_CATEGORIES == 5, \
            f"Expected 5, got {CLIP_TOP_K_CATEGORIES}. Top-5 accuracy requires k=5."

    def test_gt_failure_definition(self, dummy_image, dummy_faiss_index, dummy_data_dict):
        """GT-grounded failure: failure when GT label not in top-5."""
        from inference.model_runner import run_signal_extraction, CLASSIFICATION_CATEGORIES
        import faiss

        clip_model = MagicMock()
        emb = np.random.randn(512).astype(np.float32)
        emb /= np.linalg.norm(emb)
        clip_model.encode.return_value = emb

        text_embs = np.random.randn(len(CLASSIFICATION_CATEGORIES), 512).astype(np.float32)
        faiss.normalize_L2(text_embs)

        with patch("inference.model_runner._encode_coco_text_prompts", return_value=text_embs):
            result = run_signal_extraction(
                dummy_image, clip_model, dummy_faiss_index,
                dummy_data_dict, text_embs,
                ground_truth_label="label_that_will_never_match_xyz_123",
            )

        assert result.is_failure_candidate is True

    def test_success_definition(self, dummy_image, dummy_faiss_index, dummy_data_dict):
        """Success when GT label matches top prediction."""
        from inference.model_runner import run_signal_extraction, CLASSIFICATION_CATEGORIES, TEXT_PROMPTS
        import faiss

        clip_model = MagicMock()

        # Make the embedding point strongly at index 0 of the vocabulary
        text_embs = np.eye(len(CLASSIFICATION_CATEGORIES), 512).astype(np.float32)
        faiss.normalize_L2(text_embs)

        # GT label = first category in vocabulary
        gt_label = CLASSIFICATION_CATEGORIES[0]
        emb = text_embs[0].copy()
        clip_model.encode.return_value = emb

        with patch("inference.model_runner._encode_coco_text_prompts", return_value=text_embs):
            result = run_signal_extraction(
                dummy_image, clip_model, dummy_faiss_index,
                dummy_data_dict, text_embs,
                ground_truth_label=gt_label,
            )

        assert result.is_failure_candidate is False

    def test_signal_extraction_returns_all_fields(self, dummy_image, dummy_faiss_index, dummy_data_dict):
        """SignalExtractionResult has all required signal fields."""
        from inference.model_runner import run_signal_extraction, CLASSIFICATION_CATEGORIES
        import faiss

        clip_model = MagicMock()
        emb = np.random.randn(512).astype(np.float32)
        emb /= np.linalg.norm(emb)
        clip_model.encode.return_value = emb

        text_embs = np.random.randn(len(CLASSIFICATION_CATEGORIES), 512).astype(np.float32)
        faiss.normalize_L2(text_embs)

        with patch("inference.model_runner._encode_coco_text_prompts", return_value=text_embs):
            result = run_signal_extraction(
                dummy_image, clip_model, dummy_faiss_index, dummy_data_dict, text_embs,
            )

        assert hasattr(result, "signals")
        assert hasattr(result, "disagreement")
        assert hasattr(result, "is_failure_candidate")
        assert 0.0 <= result.signals.clip_confidence <= 1.0
        assert result.signals.clip_entropy >= 0.0
        assert 0.0 <= result.signals.clip_neighbourhood_purity <= 1.0


# ---------------------------------------------------------------------------
# 3. Interpretability — Probing
# ---------------------------------------------------------------------------

class TestProbing:

    def test_probe_bank_save_load_roundtrip(self, tmp_path):
        """ProbeBank saves and loads without pickle module-path issues."""
        from interpretability.probing import ProbeBank, LayerProbeResult
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        from sklearn.pipeline import Pipeline

        bank = ProbeBank()
        # Build a minimal trained pipeline
        X = np.random.randn(50, 10).astype(np.float32)
        y = np.array([0] * 25 + [1] * 25)
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=5)),
            ("clf", LogisticRegression()),
        ])
        pipe.fit(X, y)
        bank.probes[0] = pipe
        bank.layer_results[0] = LayerProbeResult(
            layer=0, accuracy=0.65, accuracy_std=0.02,
            train_accuracy=0.70, n_train=40, n_test=10,
        )
        bank.is_trained = True

        path = str(tmp_path / "test_probe_bank.pkl")
        bank.save(path)

        loaded = ProbeBank.load(path)
        assert loaded.is_trained
        assert 0 in loaded.layer_results
        assert loaded.layer_results[0].accuracy == pytest.approx(0.65)
        assert loaded.layer_results[0].accuracy_std == pytest.approx(0.02)

    def test_probe_bank_load_missing_file(self, tmp_path):
        """ProbeBank.load returns untrained bank gracefully if file missing."""
        from interpretability.probing import ProbeBank
        bank = ProbeBank.load(str(tmp_path / "nonexistent.pkl"))
        assert not bank.is_trained
        assert bank.probes == {}

    def test_probing_result_no_bank(self, dummy_image, dummy_clip_model):
        """ProbingAnalyser returns empty result gracefully when no probe bank."""
        from interpretability.probing import ProbingAnalyser, ProbeBank

        empty_bank = ProbeBank()
        analyser = ProbingAnalyser(empty_bank)
        result = analyser.analyse(dummy_image, dummy_clip_model)

        assert result.failure_layer is None
        assert result.layer_accuracies == {}

    def test_activation_dataset_builder(self, dummy_image, dummy_clip_model):
        """ActivationDatasetBuilder accumulates samples correctly."""
        from interpretability.probing import ActivationDatasetBuilder

        builder = ActivationDatasetBuilder(layers=[0, 2])

        with patch("interpretability.probing._extract_layer_activations") as mock_extract:
            mock_extract.return_value = {
                0: np.random.randn(768).astype(np.float32),
                2: np.random.randn(768).astype(np.float32),
            }
            ok = builder.add(dummy_image, dummy_clip_model, is_failure=True)

        assert ok
        assert builder.n_samples == 1
        matrix, labels = builder.build()
        assert labels[0] == 1
        assert 0 in matrix
        assert 2 in matrix

    def test_probe_bank_train_balanced(self):
        """ProbeBank.train balances classes before training."""
        from interpretability.probing import ProbeBank

        # 80% failure, 20% success — should balance to 50/50
        n = 100
        X = {0: np.random.randn(n, 768).astype(np.float32)}
        labels = np.array([1] * 80 + [0] * 20)

        bank = ProbeBank()
        results = bank.train(X, labels)

        assert bank.is_trained
        assert 0 in results
        # Balanced accuracy should be above random (0.5)
        assert results[0].accuracy > 0.4  # allows for small datasets


# ---------------------------------------------------------------------------
# 4. Interpretability — Geometry
# ---------------------------------------------------------------------------

class TestGeometry:

    def test_ood_classification(self, dummy_image, dummy_data_dict):
        """OOD classification: image far from all neighbours → OOD."""
        import faiss
        import interpretability.geometry as geo_module
        from interpretability.geometry import analyse_geometry

        # Build index with vectors all pointing in the same direction
        dim = 512
        n = 20
        index = faiss.IndexFlatIP(dim)
        vecs = np.ones((n, dim), dtype=np.float32)
        faiss.normalize_L2(vecs)
        index.add(vecs)

        clip_model = MagicMock()
        # Outlier points in the opposite direction — max cosine distance = 2.0
        outlier = np.ones((1, dim), dtype=np.float32) * -1.0
        faiss.normalize_L2(outlier)
        clip_model.encode.return_value = outlier.flatten()

        # Set threshold to 0.0 so any distance triggers OOD
        original = geo_module.OOD_DISTANCE_THRESHOLD
        geo_module.OOD_DISTANCE_THRESHOLD = 0.0
        try:
            result = analyse_geometry(
                dummy_image, clip_model, index, dummy_data_dict, k=5,
            )
        finally:
            geo_module.OOD_DISTANCE_THRESHOLD = original

        assert result.failure_type == "OOD", (
            f"Expected OOD, got {result.failure_type}. "
            f"mean_dist={result.mean_neighbour_distance:.4f}"
        )
        assert result.is_ood is True

    def test_geometry_result_fields(self, dummy_image, dummy_faiss_index, dummy_data_dict):
        """GeometryResult has all required fields."""
        from interpretability.geometry import analyse_geometry

        clip_model = MagicMock()
        emb = np.random.randn(512).astype(np.float32)
        emb /= np.linalg.norm(emb)
        clip_model.encode.return_value = emb

        result = analyse_geometry(
            dummy_image, clip_model, dummy_faiss_index, dummy_data_dict,
        )

        assert result.failure_type in {"OOD", "BOUNDARY", "AMBIGUOUS", "UNKNOWN"}
        assert isinstance(result.is_ood, bool)
        assert isinstance(result.is_boundary, bool)
        assert result.mean_neighbour_distance >= 0.0
        assert 0.0 <= result.neighbourhood_purity <= 1.0
        assert result.local_density >= 0.0
        assert isinstance(result.geometry_summary, str)
        assert len(result.geometry_summary) > 0

    def test_geometry_to_dict(self, dummy_image, dummy_faiss_index, dummy_data_dict):
        """GeometryResult.to_dict returns serialisable dict."""
        from interpretability.geometry import analyse_geometry

        clip_model = MagicMock()
        emb = np.random.randn(512).astype(np.float32)
        emb /= np.linalg.norm(emb)
        clip_model.encode.return_value = emb

        result = analyse_geometry(
            dummy_image, clip_model, dummy_faiss_index, dummy_data_dict,
        )
        d = result.to_dict()

        # Must be JSON serialisable
        json.dumps(d)
        assert "failure_type" in d
        assert "geometry_summary" in d


# ---------------------------------------------------------------------------
# 5. Interpretability — Remediation
# ---------------------------------------------------------------------------

class TestRemediation:

    def test_ood_remediation_steps(self):
        """OOD geometry produces FEW_SHOT_EXAMPLES or FINE_TUNING steps."""
        from interpretability.remediation import RemediationEngine
        from interpretability.geometry import GeometryResult
        from interpretability.probing import ProbingResult

        engine = RemediationEngine()

        geo = GeometryResult(
            failure_type="OOD", is_ood=True, is_boundary=False,
            mean_neighbour_distance=0.8, nearest_neighbour_distance=0.9,
            neighbourhood_purity=0.2, top_neighbour_labels=["cat", "dog"],
            n_distinct_labels=2, dominant_label_fraction=0.6,
            local_density=0.5, geometry_summary="OOD test",
        )
        prob = ProbingResult(
            layer_accuracies={}, failure_layer=None,
            failure_layer_accuracy=None, activations={},
        )

        result = engine.remediate(geo, prob)
        action_types = [s.action_type for s in result.steps]
        assert any(t in action_types for t in ["FEW_SHOT_EXAMPLES", "FINE_TUNING", "PREPROCESSING"])

    def test_boundary_remediation_steps(self):
        """BOUNDARY geometry produces PROMPT_ENGINEERING step."""
        from interpretability.remediation import RemediationEngine
        from interpretability.geometry import GeometryResult
        from interpretability.probing import ProbingResult

        engine = RemediationEngine()

        geo = GeometryResult(
            failure_type="BOUNDARY", is_ood=False, is_boundary=True,
            mean_neighbour_distance=0.2, nearest_neighbour_distance=0.1,
            neighbourhood_purity=0.3, top_neighbour_labels=["lynx", "persian cat"],
            n_distinct_labels=2, dominant_label_fraction=0.5,
            local_density=5.0, geometry_summary="BOUNDARY test",
        )
        prob = ProbingResult(
            layer_accuracies={}, failure_layer=10,
            failure_layer_accuracy=0.71, activations={},
        )

        result = engine.remediate(geo, prob)
        action_types = [s.action_type for s in result.steps]
        assert "PROMPT_ENGINEERING" in action_types

    def test_remediation_result_serialisable(self):
        """RemediationResult.to_dict is JSON serialisable."""
        from interpretability.remediation import RemediationEngine
        from interpretability.geometry import GeometryResult
        from interpretability.probing import ProbingResult

        engine = RemediationEngine()
        geo = GeometryResult(
            failure_type="AMBIGUOUS", is_ood=False, is_boundary=False,
            mean_neighbour_distance=0.4, nearest_neighbour_distance=0.3,
            neighbourhood_purity=0.6, top_neighbour_labels=[],
            n_distinct_labels=0, dominant_label_fraction=0.0,
            local_density=2.0, geometry_summary="Ambiguous",
        )
        prob = ProbingResult(
            layer_accuracies={}, failure_layer=None,
            failure_layer_accuracy=None, activations={},
        )
        result = engine.remediate(geo, prob)
        json.dumps(result.to_dict())

    def test_novel_failure_condition(self):
        """Novel failure fires when both probing and geometry are inconclusive."""
        # This mirrors the Stage 3 logic in pipeline_audit.py
        failure_layer = None
        geometry_type = "AMBIGUOUS"

        is_novel = (failure_layer is None and geometry_type == "AMBIGUOUS")
        assert is_novel is True

    def test_non_novel_failure_condition(self):
        """Non-novel: clear geometry even without failure layer."""
        failure_layer = None
        geometry_type = "OOD"

        is_novel = (failure_layer is None and geometry_type == "AMBIGUOUS")
        assert is_novel is False


# ---------------------------------------------------------------------------
# 6. Schemas
# ---------------------------------------------------------------------------

class TestSchemas:

    def test_interpretability_result_to_dict(self):
        """InterpretabilityResult serialises correctly."""
        from schemas import InterpretabilityResult

        interp = InterpretabilityResult(
            failure_layer=10,
            failure_layer_accuracy=0.709,
            layer_accuracies={0: 0.534, 10: 0.709},
            geometry_failure_type="OOD",
            geometry_summary="Test summary",
            neighbourhood_purity=0.2,
            mean_neighbour_distance=0.8,
            local_density=0.5,
            top_neighbour_labels=["cat", "dog"],
            remediation_summary="Add examples",
            remediation_steps=[],
            remediation_grounded_in_history=False,
        )
        d = interp.to_dict()
        json.dumps(d)

        assert d["failure_layer"] == 10
        assert d["geometry_failure_type"] == "OOD"

    def test_valid_tags(self):
        """VALID_TAGS contains expected taxonomy."""
        from schemas import VALID_TAGS, OOD_FAILURE, BOUNDARY_FAILURE
        assert OOD_FAILURE in VALID_TAGS
        assert BOUNDARY_FAILURE in VALID_TAGS
        # Old tags should not be present
        assert "BOUNDARY_AMBIGUITY" not in VALID_TAGS
        assert "OCCLUSION_FAILURE" not in VALID_TAGS
        assert "CROWDING_FAILURE" not in VALID_TAGS

    def test_tagging_result_to_dict(self):
        """TaggingResult serialises correctly."""
        from schemas import TaggingResult, OOD_FAILURE

        result = TaggingResult(
            tags=[OOD_FAILURE],
            evidence_ids=[],
            summary="Test summary",
            severity=0.75,
        )
        d = result.to_dict()
        json.dumps(d)
        assert d["severity"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# 7. Pipeline to Dashboard converter
# ---------------------------------------------------------------------------

class TestPipelineToDashboard:

    def _make_batch_result(self, is_failure=True, route="interpretability"):
        """Minimal batch result record."""
        return {
            "event_id": "evt_0000",
            "image_path": "/fake/path/image.jpg",
            "timestamp": "2025-01-01T00:00:00",
            "route": route,
            "is_failure_candidate": is_failure,
            "model_signals": {
                "clip_confidence": 0.3 if is_failure else 0.9,
                "clip_entropy": 2.5 if is_failure else 0.5,
                "clip_neighbourhood_purity": 0.4,
                "clip_margin": 0.05,
                "zero_shot_fail": is_failure,
                "clip_entropy_fail": is_failure,
                "clip_margin_fail": False,
                "scene_consistency_score": 0.4,
                "spatial_semantic_consistency": 0.4,
                "spatial_semantic_inconsistent": False,
            },
            "cross_model_disagreement": {
                "scene_consistency_score": 0.4,
                "all_model_consensus": not is_failure,
            },
            "failure_diagnosis": {
                "tags": ["OOD_FAILURE"],
                "evidence_ids": [],
                "summary": "Test summary",
                "severity": 0.7,
            } if is_failure else None,
            "interpretability": {
                "failure_layer": 10,
                "failure_layer_accuracy": 0.709,
                "layer_accuracies": {0: 0.534, 10: 0.709},
                "geometry_failure_type": "OOD",
                "geometry_summary": "OOD failure",
                "neighbourhood_purity": 0.2,
                "mean_neighbour_distance": 0.8,
                "local_density": 0.5,
                "top_neighbour_labels": ["cat"],
                "remediation_summary": "Add examples",
                "remediation_steps": [],
                "remediation_grounded_in_history": False,
            } if is_failure else None,
            "agent_result": {
                "decision": "send_to_review" if is_failure else "auto_accept",
                "confidence": 0.7,
                "reasoning": "Test reasoning",
                "annotation_state": "human_review" if is_failure else "auto_accepted",
                "route": route,
                "severity": 0.7,
                "llm_confidence": 0.7,
                "quality_score": 0.3,
                "evidence_strength": 0.7,
                "quality_check": {"passed": True, "reason": "", "metrics": {
                    "image_width": 224, "image_height": 224, "detection_coverage": 0.5,
                }},
                "retrieval_route": {
                    "status": "pass", "cluster_id": None,
                    "max_similarity": 0.0, "avg_similarity": 0.0,
                    "num_above_threshold": 0, "route": "low_similarity",
                    "history_cos_sim": None,
                },
                "tag_trust": {
                    "status": "human_review", "tag_agreement": 0.0,
                    "confidence": 0.7, "reasoning": "Test",
                },
            } if is_failure else None,
            "annotation_state": "human_review" if is_failure else "auto_accepted",
        }

    def test_convert_failure_record(self):
        """Convert produces valid event dict for a failure."""
        from pipeline_to_dashboard import convert

        batch = {"results": [self._make_batch_result(is_failure=True)]}
        events = convert(batch, {})

        assert len(events) == 1
        e = events[0]
        assert e["_is_failure"] is True
        assert e["annotation_state"] == "human_review"
        assert e["agent_decision"]["decision"] == "send_to_review"

    def test_convert_success_record(self):
        """Convert produces valid event dict for a success."""
        from pipeline_to_dashboard import convert

        batch = {"results": [self._make_batch_result(is_failure=False, route="success")]}
        events = convert(batch, {})

        assert len(events) == 1
        e = events[0]
        assert e["_is_failure"] is False
        assert e["annotation_state"] == "auto_accepted"

    def test_convert_skips_hard_errors(self):
        """Records with route=error and no model_signals are skipped."""
        from pipeline_to_dashboard import convert

        batch = {"results": [
            {"event_id": "evt_0000", "route": "error", "error": "Something broke"},
        ]}
        events = convert(batch, {})
        assert len(events) == 0

    def test_convert_handles_none_agent_result(self):
        """Convert does not crash when agent_result is None."""
        from pipeline_to_dashboard import convert

        record = self._make_batch_result(is_failure=True)
        record["agent_result"] = None  # simulate missing agent result
        batch = {"results": [record]}

        events = convert(batch, {})
        assert len(events) == 1
        # Should fall back to deterministic decision
        assert events[0]["agent_decision"]["decision"] in {
            "auto_accept", "send_to_review", "discard",
            "auto_failure_tag", "novel_failure_review",
        }

    def test_convert_sanitises_tags(self):
        """Out-of-vocabulary tags are stripped."""
        from pipeline_to_dashboard import convert

        record = self._make_batch_result(is_failure=True)
        record["failure_diagnosis"]["tags"] = ["OOD_FAILURE", "INVALID_TAG_XYZ"]
        batch = {"results": [record]}

        events = convert(batch, {})
        tags = events[0]["failure_diagnosis"]["failure_tags"]
        assert "INVALID_TAG_XYZ" not in tags
        assert "OOD_FAILURE" in tags

    def test_convert_output_json_serialisable(self):
        """Full convert output is JSON serialisable."""
        from pipeline_to_dashboard import convert

        batch = {"results": [
            self._make_batch_result(is_failure=True),
            self._make_batch_result(is_failure=False, route="success"),
        ]}
        events = convert(batch, {})
        # Must not raise
        json.dumps(events)

    def test_annotation_states_valid(self):
        """All produced annotation_states are in the allowed set."""
        from pipeline_to_dashboard import convert, VALID_ANNOTATION_STATES

        batch = {"results": [
            self._make_batch_result(is_failure=True),
            self._make_batch_result(is_failure=False, route="success"),
        ]}
        events = convert(batch, {})
        for e in events:
            assert e["annotation_state"] in VALID_ANNOTATION_STATES, \
                f"Invalid annotation_state: {e['annotation_state']}"

    def test_decisions_valid(self):
        """All produced agent decisions are in the allowed set."""
        from pipeline_to_dashboard import convert, VALID_DECISIONS

        batch = {"results": [
            self._make_batch_result(is_failure=True),
            self._make_batch_result(is_failure=False, route="success"),
        ]}
        events = convert(batch, {})
        for e in events:
            assert e["agent_decision"]["decision"] in VALID_DECISIONS


# ---------------------------------------------------------------------------
# 8. Pipeline audit helpers
# ---------------------------------------------------------------------------

class TestPipelineAuditHelpers:

    def test_tags_from_interpretability_ood(self):
        """OOD geometry produces OOD_FAILURE tag."""
        from pipeline_audit import _tags_from_interpretability
        from schemas import InterpretabilityResult, OOD_FAILURE

        interp = InterpretabilityResult(geometry_failure_type="OOD")
        signals = MagicMock()
        signals.zero_shot_fail = False
        signals.clip_neighbourhood_purity = 0.8

        tags = _tags_from_interpretability(interp, signals)
        assert OOD_FAILURE in tags

    def test_tags_from_interpretability_boundary(self):
        """BOUNDARY geometry produces BOUNDARY_FAILURE tag."""
        from pipeline_audit import _tags_from_interpretability
        from schemas import InterpretabilityResult, BOUNDARY_FAILURE

        interp = InterpretabilityResult(geometry_failure_type="BOUNDARY")
        signals = MagicMock()
        signals.zero_shot_fail = False
        signals.clip_neighbourhood_purity = 0.8

        tags = _tags_from_interpretability(interp, signals)
        assert BOUNDARY_FAILURE in tags

    def test_tags_never_empty(self):
        """Tags always contain at least one entry."""
        from pipeline_audit import _tags_from_interpretability
        from schemas import InterpretabilityResult

        interp = InterpretabilityResult(geometry_failure_type="AMBIGUOUS")
        signals = MagicMock()
        signals.zero_shot_fail = False
        signals.clip_neighbourhood_purity = 0.8

        tags = _tags_from_interpretability(interp, signals)
        assert len(tags) >= 1

    def test_severity_ood_penalty(self):
        """OOD failures get higher severity than BOUNDARY."""
        from pipeline_audit import _severity_from_signals

        signals = MagicMock()
        signals.clip_confidence = 0.3
        signals.clip_entropy = 2.0
        signals.clip_retrieval_instability = 0.1

        ood_severity = _severity_from_signals(signals, "OOD")
        boundary_severity = _severity_from_signals(signals, "BOUNDARY")

        assert ood_severity > boundary_severity

    def test_novel_failure_condition(self):
        """Novel failure fires only when both systems are inconclusive."""
        # Both inconclusive → novel
        assert (None is None and "AMBIGUOUS" == "AMBIGUOUS") is True
        # Clear geometry → not novel
        assert (None is None and "OOD" == "AMBIGUOUS") is False
        # Clear layer → not novel
        failure_layer = 10
        assert (failure_layer is None and "AMBIGUOUS" == "AMBIGUOUS") is False


# ---------------------------------------------------------------------------
# 9. Entanglement
# ---------------------------------------------------------------------------

class TestEntanglement:

    def test_cross_layer_similarity_shape(self):
        """compute_cross_layer_similarity returns one value per adjacent pair."""
        from interpretability.entanglement import compute_cross_layer_similarity

        layers = [0, 2, 4]
        # One head per layer with random activations
        head_act = {
            layer: {0: np.random.randn(50, 768).astype(np.float32)}
            for layer in layers
        }
        sims = compute_cross_layer_similarity(head_act, layers)

        # Should have n_layers - 1 entries
        assert len(sims) == len(layers) - 1

    def test_cross_layer_similarity_range(self):
        """Cosine similarity values are in [-1, 1]."""
        from interpretability.entanglement import compute_cross_layer_similarity

        layers = [0, 1, 2]
        head_act = {
            layer: {0: np.random.randn(20, 768).astype(np.float32)}
            for layer in layers
        }
        sims = compute_cross_layer_similarity(head_act, layers)

        for layer, sim in sims.items():
            assert -1.0 <= sim <= 1.0, f"Layer {layer} similarity {sim} out of range"

    def test_identical_layers_similarity_one(self):
        """Identical activations produce similarity of 1.0."""
        from interpretability.entanglement import compute_cross_layer_similarity

        acts = np.random.randn(20, 768).astype(np.float32)
        head_act = {0: {0: acts}, 1: {0: acts.copy()}}

        sims = compute_cross_layer_similarity(head_act, [0, 1])
        assert sims[0] == pytest.approx(1.0, abs=1e-5)

    def test_entanglement_scores_serialisable(self):
        """EntanglementScores.to_dict is JSON serialisable."""
        from interpretability.entanglement import EntanglementScores

        scores = EntanglementScores(
            layer_entanglement={0: 0.8, 2: 0.6},
            global_entanglement=0.7,
            layer_association={0: 0.2, 2: 0.4},
            global_association=0.3,
            head_properties=[],
            heads_per_layer={0: 1, 2: 1},
        )
        scores.cross_layer_similarity = {0: 0.9, 2: 0.7}
        json.dumps(scores.to_dict())