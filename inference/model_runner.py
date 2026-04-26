""" CLIP Signal Extraction
===========================
Extracts confidence signals from CLIP only. SAM and GroundingDINO have
been removed — the interpretability pipeline (probing + geometry) provides
richer, more actionable diagnostics than cross-model signal aggregation.

Signals extracted:
  clip_confidence         — max softmax probability over COCO-80 categories
  clip_entropy            — Shannon entropy of the softmax distribution
  clip_neighbourhood_purity — label purity of k nearest FAISS neighbours
  clip_margin             — gap between top-1 and top-2 softmax probabilities
  clip_retrieval_instability — Jaccard distance under embedding perturbation
                               (Tier 2, failure candidates only)

Failure candidate gate:
  is_failure_candidate = clip_confidence < FAILURE_CONFIDENCE_THRESHOLD
                       OR clip_entropy    > CLIP_HIGH_ENTROPY_THRESHOLD
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Optional

import faiss
import numpy as np
from PIL import Image
from scipy.stats import entropy as shannon_entropy

import config
from schemas import ModelSignals, SignalExtractionResult, CrossModelDisagreement

logger = logging.getLogger(__name__)

COCO_CATEGORIES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
)
COCO_TEXT_PROMPTS: list[str] = [f"a photo of a {c}" for c in COCO_CATEGORIES]

_cached_text_embeddings: Optional[np.ndarray] = None

FAILURE_CONFIDENCE_THRESHOLD: float = getattr(config, "FAILURE_CONFIDENCE_THRESHOLD", 0.50)
CLIP_HIGH_ENTROPY_THRESHOLD: float = getattr(config, "CLIP_HIGH_ENTROPY_THRESHOLD", 2.1)
CLIP_LOW_MARGIN_THRESHOLD: float = getattr(config, "CLIP_LOW_MARGIN_THRESHOLD", 0.02)
CLIP_ZERO_SHOT_FAIL_THRESHOLD: float = getattr(config, "CLIP_ZERO_SHOT_FAIL_THRESHOLD", 0.25)
NEIGHBOURHOOD_PURITY_K: int = getattr(config, "NEIGHBOURHOOD_PURITY_K", 20)
CLIP_TOP_K_CATEGORIES: int = getattr(config, "CLIP_TOP_K_CATEGORIES", 3)
INSTABILITY_K: int = getattr(config, "INSTABILITY_K", 10)
INSTABILITY_NUM_PERTURBATIONS: int = getattr(config, "INSTABILITY_NUM_PERTURBATIONS", 5)
INSTABILITY_NOISE_STD: float = getattr(config, "INSTABILITY_NOISE_STD", 0.02)


def load_clip_model():
    from indexing.faiss_clip_indexer import load_clip_model as _load
    return _load()


def _encode_coco_text_prompts(clip_model) -> np.ndarray:
    global _cached_text_embeddings
    if _cached_text_embeddings is not None:
        return _cached_text_embeddings
    embs = clip_model.encode(COCO_TEXT_PROMPTS, convert_to_numpy=True)
    embs = np.array(embs, dtype=np.float32)
    faiss.normalize_L2(embs)
    _cached_text_embeddings = embs
    return embs


def extract_clip_signals(
    image_path: str,
    clip_model,
    faiss_index,
    data_dict: dict,
    text_embeddings: Optional[np.ndarray] = None,
) -> dict:
    defaults = {
        "clip_confidence": 0.0,
        "clip_entropy": 0.0,
        "clip_neighbourhood_purity": 0.0,
        "clip_margin": 0.0,
        "zero_shot_fail": True,
        "clip_entropy_fail": True,
        "clip_margin_fail": True,
        "_img_embedding": None,
        "_clip_top_categories": [],
    }
    if text_embeddings is None:
        text_embeddings = _encode_coco_text_prompts(clip_model)
    try:
        image = Image.open(image_path).convert("RGB")
        img_emb = clip_model.encode(image, convert_to_numpy=True)
        img_emb = np.array(img_emb, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(img_emb)
        img_emb_flat = img_emb.flatten()

        sims = img_emb_flat @ text_embeddings.T
        exp_sims = np.exp((sims - np.max(sims)) / 0.01)
        probs = exp_sims / exp_sims.sum()

        sorted_probs = np.sort(probs)[::-1]
        clip_confidence = float(sorted_probs[0])
        clip_margin = float(sorted_probs[0] - sorted_probs[1])
        clip_entropy = float(shannon_entropy(probs, base=2))

        top_k_idx = np.argsort(probs)[-CLIP_TOP_K_CATEGORIES:][::-1]
        clip_top_categories = [COCO_CATEGORIES[i] for i in top_k_idx]

        all_items = list(data_dict.values())
        distances, indices = faiss_index.search(img_emb, NEIGHBOURHOOD_PURITY_K)
        labels: list[str] = []
        for idx in indices[0]:
            if idx < 0 or idx >= len(all_items):
                continue
            entry = all_items[int(idx)] or {}
            for det in entry.get("detections", []):
                lbl = det.get("label", "")
                if lbl:
                    labels.append(lbl)

        if labels:
            counts = Counter(labels)
            freq = np.array(list(counts.values()), dtype=float)
            freq /= freq.sum()
            label_entropy = float(shannon_entropy(freq, base=2))
            max_entropy = np.log2(len(counts)) if len(counts) > 1 else 1.0
            normalised = label_entropy / max_entropy if max_entropy > 0 else 0.0
            clip_neighbourhood_purity = 1.0 - normalised
        else:
            clip_neighbourhood_purity = 0.0

        return {
            "clip_confidence": clip_confidence,
            "clip_entropy": clip_entropy,
            "clip_neighbourhood_purity": clip_neighbourhood_purity,
            "clip_margin": clip_margin,
            "zero_shot_fail": clip_confidence < CLIP_ZERO_SHOT_FAIL_THRESHOLD,
            "clip_entropy_fail": clip_entropy > CLIP_HIGH_ENTROPY_THRESHOLD,
            "clip_margin_fail": clip_margin < CLIP_LOW_MARGIN_THRESHOLD,
            "_img_embedding": img_emb,
            "_clip_top_categories": clip_top_categories,
        }
    except Exception as e:
        logger.warning("CLIP signal extraction failed for %s: %s", image_path, e)
        return defaults


def extract_retrieval_instability(
    img_embedding: np.ndarray,
    faiss_index,
) -> Optional[float]:
    try:
        _, orig_indices = faiss_index.search(img_embedding, INSTABILITY_K)
        orig_set = set(orig_indices[0].tolist())
        jaccard_dists: list[float] = []
        for _ in range(INSTABILITY_NUM_PERTURBATIONS):
            noise = np.random.normal(0, INSTABILITY_NOISE_STD, size=img_embedding.shape)
            noisy = (img_embedding + noise).astype(np.float32)
            faiss.normalize_L2(noisy)
            _, indices = faiss_index.search(noisy, INSTABILITY_K)
            perturbed_set = set(indices[0].tolist())
            union = orig_set | perturbed_set
            intersection = orig_set & perturbed_set
            jd = 1.0 - len(intersection) / max(len(union), 1)
            jaccard_dists.append(jd)
        return float(np.mean(jaccard_dists))
    except Exception as e:
        logger.warning("Retrieval instability failed: %s", e)
        return None


def run_signal_extraction(
    image_path: str,
    clip_model,
    faiss_index,
    data_dict: dict,
    text_embeddings: Optional[np.ndarray] = None,
) -> SignalExtractionResult:
    """Extract all CLIP signals for one image. Main pipeline entry point."""
    if text_embeddings is None:
        text_embeddings = _encode_coco_text_prompts(clip_model)

    clip_out = extract_clip_signals(
        image_path, clip_model, faiss_index, data_dict, text_embeddings,
    )

    signals = ModelSignals(
        clip_confidence=clip_out["clip_confidence"],
        clip_entropy=clip_out["clip_entropy"],
        clip_neighbourhood_purity=clip_out["clip_neighbourhood_purity"],
        clip_margin=clip_out["clip_margin"],
        zero_shot_fail=clip_out["zero_shot_fail"],
        clip_entropy_fail=clip_out["clip_entropy_fail"],
        clip_margin_fail=clip_out["clip_margin_fail"],
    )

    is_failure = (
        signals.clip_confidence < FAILURE_CONFIDENCE_THRESHOLD
        or signals.clip_entropy > CLIP_HIGH_ENTROPY_THRESHOLD
    )

    if is_failure and clip_out["_img_embedding"] is not None:
        signals.clip_retrieval_instability = extract_retrieval_instability(
            clip_out["_img_embedding"], faiss_index,
        )

    scene_consistency_score = clip_out["clip_neighbourhood_purity"]
    signals.scene_consistency_score = scene_consistency_score
    signals.spatial_semantic_consistency = scene_consistency_score
    signals.spatial_semantic_inconsistent = scene_consistency_score < getattr(
        config, "SPATIAL_SEMANTIC_THRESHOLD", 0.40
    )

    disagreement = CrossModelDisagreement(
        scene_consistency_score=scene_consistency_score,
        all_model_consensus=not is_failure,
    )

    return SignalExtractionResult(
        signals=signals,
        disagreement=disagreement,
        is_failure_candidate=is_failure,
        img_embedding=clip_out["_img_embedding"],
        clip_top_categories=clip_out["_clip_top_categories"],
    )