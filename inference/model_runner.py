""" Signal extraction from CLIP and SAM.

Extracts Tier 1 and Tier 2 confidence signals per image and computes
the cross-model disagreement matrix. Models are lazily imported so the
pipeline degrades gracefully when SAM is not installed.
"""

import gc
import logging
from collections import Counter
from typing import Optional

import faiss
import numpy as np
from PIL import Image
from scipy.stats import entropy as shannon_entropy

import config
from schemas import (
    CrossModelDisagreement,
    ModelSignals,
    SignalExtractionResult,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# COCO-80 categories for CLIP zero-shot classification
# ---------------------------------------------------------------------------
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

# Module-level cache for CLIP text embeddings (computed once per session)
_cached_text_embeddings: Optional[np.ndarray] = None

# Module-level cache for GroundingDINO model
_cached_dino_model = None


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_dino_model():
    """ Load GroundingDINO model. Returns model or None if unavailable."""
    global _cached_dino_model
    if _cached_dino_model is not None:
        return _cached_dino_model
    try:
        from groundingdino.util.inference import load_model
        model = load_model(config.DINO_CONFIG_PATH, config.DINO_CHECKPOINT_PATH)
        _cached_dino_model = model
        logger.info("GroundingDINO loaded successfully.")
        return model
    except Exception as e:
        logger.warning("Failed to load GroundingDINO: %s", e)
        return None


def load_sam_model():
    """ Load SAM predictor. Returns SamPredictor or None on failure."""
    try:
        from segment_anything import SamPredictor, sam_model_registry
        sam = sam_model_registry[config.SAM_MODEL_TYPE](
            checkpoint=config.SAM_CHECKPOINT,
        )
        predictor = SamPredictor(sam)
        logger.info("SAM loaded successfully.")
        return predictor
    except Exception as e:
        logger.warning("Failed to load SAM: %s", e)
        return None


def _encode_coco_text_prompts(clip_model) -> np.ndarray:
    """ Encode COCO category text prompts once, cache result."""
    global _cached_text_embeddings
    if _cached_text_embeddings is not None:
        return _cached_text_embeddings
    embs = clip_model.encode(COCO_TEXT_PROMPTS, convert_to_numpy=True)
    faiss.normalize_L2(embs)
    _cached_text_embeddings = embs
    return embs


# ---------------------------------------------------------------------------
# Grid point helper
# ---------------------------------------------------------------------------

def _make_grid_points(n_side: int, img_w: int, img_h: int) -> np.ndarray:
    """ Return n_side×n_side uniformly spaced point prompts."""
    xs = np.linspace(img_w / (n_side + 1), img_w * n_side / (n_side + 1), n_side)
    ys = np.linspace(img_h / (n_side + 1), img_h * n_side / (n_side + 1), n_side)
    return np.array([[x, y] for y in ys for x in xs], dtype=float)


# ---------------------------------------------------------------------------
# Tier 1 signal extraction
# ---------------------------------------------------------------------------

def extract_clip_signals(
    image_path: str,
    clip_model,
    faiss_index,
    data_dict: dict,
    text_embeddings: np.ndarray,
) -> dict:
    """ Extract Tier 1 CLIP signals.

    Returns dict with clip_confidence, clip_entropy, clip_neighbourhood_purity,
    plus internal _img_embedding and _clip_top_categories for downstream use.
    """
    defaults = {
        "clip_confidence": 0.0,
        "clip_entropy": 0.0,
        "clip_neighbourhood_purity": 0.0,
        "_img_embedding": None,
        "_clip_top_categories": [],
    }
    try:
        image = Image.open(image_path).convert("RGB")
        img_emb = clip_model.encode(image, convert_to_numpy=True)
        img_emb = img_emb.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(img_emb)
        img_emb_flat = img_emb.flatten()

        # Cosine similarity against COCO text prompts
        sims = img_emb_flat @ text_embeddings.T
        # Temperature-scaled softmax (CLIP's canonical 0.01 temperature from the paper)
        exp_sims = np.exp((sims - np.max(sims)) / 0.01)
        probs = exp_sims / exp_sims.sum()

        clip_confidence = float(np.max(probs))
        clip_entropy = float(shannon_entropy(probs, base=2))

        # Top-K category names for disagreement computation
        top_k_idx = np.argsort(probs)[-config.CLIP_TOP_K_CATEGORIES:][::-1]
        clip_top_categories = [COCO_CATEGORIES[i] for i in top_k_idx]

        # Neighbourhood purity via FAISS
        distances, indices = faiss_index.search(img_emb, config.NEIGHBOURHOOD_PURITY_K)
        labels: list[str] = []
        for idx in indices[0]:
            if idx < 0:
                continue
            entry = data_dict.get(int(idx), {})
            for det in entry.get("detections", []):
                lbl = det.get("label", "")
                if lbl:
                    labels.append(lbl)

        if labels:
            counts = Counter(labels)
            freq = np.array(list(counts.values()), dtype=float)
            freq /= freq.sum()
            label_entropy = float(shannon_entropy(freq, base=2))
            # 1.0 is the mathematical identity for max_entropy when only one label category
            max_entropy = np.log2(len(counts)) if len(counts) > 1 else 1.0
            normalised = label_entropy / max_entropy if max_entropy > 0 else 0.0
            clip_neighbourhood_purity = 1.0 - normalised
        else:
            clip_neighbourhood_purity = 0.0

        return {
            "clip_confidence": clip_confidence,
            "clip_entropy": clip_entropy,
            "clip_neighbourhood_purity": clip_neighbourhood_purity,
            "_img_embedding": img_emb,
            "_clip_top_categories": clip_top_categories,
        }
    except Exception as e:
        logger.warning("CLIP signal extraction failed for %s: %s", image_path, e)
        return defaults


def extract_sam_signals(
    image_path: str,
    sam_predictor,
) -> dict:
    """ Extract Tier 1 SAM signals using a 3×3 deterministic grid.

    Returns dict with sam_iou_score, sam_stability_score,
    plus internal _sam_masks and _sam_ious.
    """
    defaults = {
        "sam_iou_score": 0.0,
        "sam_stability_score": 0.0,
        "_sam_masks": [],
        "_sam_ious": [],
    }
    if sam_predictor is None:
        return defaults
    try:
        image_np = np.array(Image.open(image_path).convert("RGB"))
        img_h, img_w = image_np.shape[:2]
        sam_predictor.set_image(image_np)
        pts = _make_grid_points(3, img_w, img_h)
        labels = np.ones(len(pts), dtype=int)
        masks, iou_preds, _ = sam_predictor.predict(
            point_coords=pts, point_labels=labels, multimask_output=True,
        )
        best_idx = int(np.argmax(iou_preds))
        return {
            "sam_iou_score": float(iou_preds[best_idx]),
            "sam_stability_score": float(np.std(iou_preds)),
            "_sam_masks": [masks[best_idx]],
            "_sam_ious": iou_preds.tolist(),
        }
    except Exception as e:
        logger.warning("SAM extraction failed for %s: %s", image_path, e)
        return defaults


# ---------------------------------------------------------------------------
# Tier 2 signal extraction (failure candidates only)
# ---------------------------------------------------------------------------

def extract_tier2_signals(
    image_path: str,
    clip_model,
    faiss_index,
    img_embedding: np.ndarray,
    sam_predictor,
) -> dict:
    """ Compute Tier 2 signals. Only called when is_failure_candidate=True.

    Returns dict with clip_retrieval_instability and sam_prompt_sensitivity.
    """
    result: dict = {
        "clip_retrieval_instability": None,
        "sam_prompt_sensitivity": None,
    }

    # --- clip_retrieval_instability: original vs each perturbed (Bug 10 fix) ---
    try:
        if img_embedding is not None:
            _, orig_indices = faiss_index.search(img_embedding, config.INSTABILITY_K)
            orig_set = set(orig_indices[0].tolist())

            jaccard_dists: list[float] = []
            for _ in range(config.INSTABILITY_NUM_PERTURBATIONS):
                noise = np.random.normal(0, config.INSTABILITY_NOISE_STD, size=img_embedding.shape)
                noisy = (img_embedding + noise).astype(np.float32)
                faiss.normalize_L2(noisy)
                _, indices = faiss_index.search(noisy, config.INSTABILITY_K)
                perturbed_set = set(indices[0].tolist())
                union = orig_set | perturbed_set
                intersection = orig_set & perturbed_set
                jd = 1.0 - len(intersection) / max(len(union), 1)
                jaccard_dists.append(jd)

            result["clip_retrieval_instability"] = float(np.mean(jaccard_dists))
    except Exception as e:
        logger.warning("clip_retrieval_instability failed for %s: %s", image_path, e)

    # --- sam_prompt_sensitivity: deterministic grids [2, 3, 4] (Bug 11 fix) ---
    try:
        if sam_predictor is not None:
            image_np = np.array(Image.open(image_path).convert("RGB"))
            img_h, img_w = image_np.shape[:2]
            sam_predictor.set_image(image_np)

            grid_iou_sets: list[list[float]] = []
            for n_side in [2, 3, 4]:
                pts = _make_grid_points(n_side, img_w, img_h)
                labels = np.ones(len(pts), dtype=int)
                _, iou_preds, _ = sam_predictor.predict(
                    point_coords=pts, point_labels=labels, multimask_output=True,
                )
                grid_iou_sets.append(iou_preds.tolist())

            # Pairwise IoU comparison across the three grid densities
            pairwise_diffs: list[float] = []
            for i in range(len(grid_iou_sets)):
                for j in range(i + 1, len(grid_iou_sets)):
                    mean_i = float(np.mean(grid_iou_sets[i]))
                    mean_j = float(np.mean(grid_iou_sets[j]))
                    pairwise_diffs.append(abs(mean_i - mean_j))

            if pairwise_diffs:
                result["sam_prompt_sensitivity"] = 1.0 - float(np.mean(pairwise_diffs))
    except Exception as e:
        logger.warning("sam_prompt_sensitivity failed for %s: %s", image_path, e)

    return result


# ---------------------------------------------------------------------------
# GroundingDINO signal extraction
# ---------------------------------------------------------------------------

def extract_dino_signals(
    image_path: str,
    clip_top_categories: list,
    dino_model=None,
) -> dict:
    """ Extract GroundingDINO detection signals.

    Returns dict with dino_detection_confidence, dino_detection_count,
    dino_box_entropy, dino_localization_stability, dino_clip_label_agreement.
    Returns all-zero defaults if DINO is unavailable.
    """
    defaults = {
        "dino_detection_confidence": None,
        "dino_detection_count": None,
        "dino_box_entropy": None,
        "dino_localization_stability": None,
        "dino_clip_label_agreement": None,
    }
    if dino_model is None:
        return defaults
    try:
        from groundingdino.util.inference import load_image, predict

        _, image = load_image(image_path)
        boxes, logits, phrases = predict(
            model=dino_model,
            image=image,
            caption=config.DINO_TEXT_PROMPT,
            box_threshold=config.DINO_BOX_THRESHOLD,
            text_threshold=config.DINO_TEXT_THRESHOLD,
        )

        confidences = logits.cpu().numpy() if hasattr(logits, "cpu") else np.array(logits)
        count = int(len(confidences))
        max_conf = float(np.max(confidences)) if count > 0 else 0.0

        # Entropy over detection confidence distribution
        if count > 0 and confidences.sum() > 0:
            probs = confidences / confidences.sum()
            box_entropy = float(shannon_entropy(probs, base=2))
        else:
            box_entropy = 0.0

        # Localization stability: use std of box areas as an intra-batch proxy
        if count > 1 and len(boxes) > 0:
            boxes_np = boxes.cpu().numpy() if hasattr(boxes, "cpu") else np.array(boxes)
            # boxes are cx, cy, w, h normalised
            areas = boxes_np[:, 2] * boxes_np[:, 3]
            area_range = float(np.max(areas) - np.min(areas))
            stability = float(max(0.0, 1.0 - area_range))
        else:
            stability = 1.0

        # Label agreement: fraction of DINO phrases matching CLIP top-k categories
        if clip_top_categories and phrases:
            clip_cats_lower = [c.lower() for c in clip_top_categories]
            matches = sum(
                1 for p in phrases
                if any(cat in p.lower() or p.lower() in cat for cat in clip_cats_lower)
            )
            agreement = float(matches / len(phrases))
        else:
            agreement = 0.0

        return {
            "dino_detection_confidence": max_conf,
            "dino_detection_count": count,
            "dino_box_entropy": box_entropy,
            "dino_localization_stability": stability,
            "dino_clip_label_agreement": agreement,
        }
    except Exception as e:
        logger.warning("DINO signal extraction failed for %s: %s", image_path, e)
        return defaults


# ---------------------------------------------------------------------------
# Cross-model disagreement
# ---------------------------------------------------------------------------

def compute_disagreement_matrix(
    clip_neighbourhood_purity: float,
    sam_fragmentation_index: Optional[float],
    clip_confidence: float,
    sam_iou_score: float,
) -> CrossModelDisagreement:
    """ Compute cross-model disagreement signals."""

    # clip_sam_boundary_disagreement: continuous formula (Bug 2 fix)
    frag = sam_fragmentation_index if sam_fragmentation_index is not None else 0.0
    clip_sam = (1.0 - clip_neighbourhood_purity) * min(frag / config.FRAGMENTATION_CAP, 1.0)

    # all_model_consensus: use config threshold (Bug 8 fix)
    consensus = (
        clip_confidence > config.CONSENSUS_THRESHOLD
        and sam_iou_score > config.CONSENSUS_THRESHOLD
    )

    return CrossModelDisagreement(
        clip_sam_boundary_disagreement=clip_sam,
        all_model_consensus=consensus,
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_signal_extraction(
    image_path: str,
    clip_model,
    faiss_index,
    data_dict: dict,
    sam_predictor=None,
    text_embeddings: Optional[np.ndarray] = None,
    coco_category_count: int = 0,
    dino_model=None,
) -> SignalExtractionResult:
    """ Orchestrate full signal extraction for one image.

    Models are passed in so the caller controls their lifecycle.
    coco_category_count: ground-truth category count for fragmentation index
    (0 = unknown, treated as 1 to avoid division by zero).
    """
    if text_embeddings is None:
        text_embeddings = _encode_coco_text_prompts(clip_model)

    # --- Tier 1 ---
    clip_out = extract_clip_signals(
        image_path, clip_model, faiss_index, data_dict, text_embeddings,
    )
    sam_out = extract_sam_signals(image_path, sam_predictor)

    signals = ModelSignals(
        clip_confidence=clip_out["clip_confidence"],
        clip_entropy=clip_out["clip_entropy"],
        clip_neighbourhood_purity=clip_out["clip_neighbourhood_purity"],
        sam_iou_score=sam_out["sam_iou_score"],
        sam_stability_score=sam_out["sam_stability_score"],
    )

    # --- sam_fragmentation_index: always computed (Bug 3 fix) ---
    denom = coco_category_count if coco_category_count > 0 else 1
    signals.sam_fragmentation_index = float(len(sam_out["_sam_masks"]) / denom)

    # --- Failure candidate check ---
    is_failure = (
        signals.clip_confidence < config.FAILURE_CONFIDENCE_THRESHOLD
        or signals.sam_iou_score < config.FAILURE_CONFIDENCE_THRESHOLD
    )

    # --- Tier 2 (only for failure candidates) ---
    if is_failure:
        tier2 = extract_tier2_signals(
            image_path=image_path,
            clip_model=clip_model,
            faiss_index=faiss_index,
            img_embedding=clip_out["_img_embedding"],
            sam_predictor=sam_predictor,
        )
        signals.clip_retrieval_instability = tier2["clip_retrieval_instability"]
        signals.sam_prompt_sensitivity = tier2["sam_prompt_sensitivity"]

        dino_out = extract_dino_signals(
            image_path=image_path,
            clip_top_categories=clip_out["_clip_top_categories"],
            dino_model=dino_model,
        )
        signals.dino_detection_confidence = dino_out["dino_detection_confidence"]
        signals.dino_detection_count = dino_out["dino_detection_count"]
        signals.dino_box_entropy = dino_out["dino_box_entropy"]
        signals.dino_localization_stability = dino_out["dino_localization_stability"]
        signals.dino_clip_label_agreement = dino_out["dino_clip_label_agreement"]

    # --- Disagreement matrix ---
    disagreement = compute_disagreement_matrix(
        clip_neighbourhood_purity=signals.clip_neighbourhood_purity,
        sam_fragmentation_index=signals.sam_fragmentation_index,
        clip_confidence=signals.clip_confidence,
        sam_iou_score=signals.sam_iou_score,
    )

    return SignalExtractionResult(
        signals=signals,
        disagreement=disagreement,
        is_failure_candidate=is_failure,
    )


# ---------------------------------------------------------------------------
# Batch processing with memory management
# ---------------------------------------------------------------------------

def run_batch_signal_extraction(
    image_paths: list[str],
    clip_model,
    faiss_index,
    data_dict: dict,
    mode: str = "batch",
) -> list[SignalExtractionResult]:
    """ Run signal extraction over multiple images.

    Args:
        mode: "batch" loads/frees SAM sequentially to save memory.
              "api" keeps models in memory.
    """
    text_embeddings = _encode_coco_text_prompts(clip_model)

    if mode == "api":
        sam_predictor = load_sam_model()
        results = [
            run_signal_extraction(
                path, clip_model, faiss_index, data_dict,
                sam_predictor, text_embeddings,
            )
            for path in image_paths
        ]
        return results

    # --- batch mode: sequential model loading ---
    # Phase 1: CLIP signals (model already loaded)
    clip_outputs: list[dict] = []
    for path in image_paths:
        clip_outputs.append(
            extract_clip_signals(path, clip_model, faiss_index, data_dict, text_embeddings)
        )

    # Phase 2: SAM signals
    sam_predictor = load_sam_model()
    sam_outputs: list[dict] = []
    for path in image_paths:
        sam_outputs.append(extract_sam_signals(path, sam_predictor))

    # Phase 3: Assemble results, compute Tier 2 and disagreement
    results: list[SignalExtractionResult] = []
    for i, path in enumerate(image_paths):
        clip_out = clip_outputs[i]
        sam_out = sam_outputs[i]

        signals = ModelSignals(
            clip_confidence=clip_out["clip_confidence"],
            clip_entropy=clip_out["clip_entropy"],
            clip_neighbourhood_purity=clip_out["clip_neighbourhood_purity"],
            sam_iou_score=sam_out["sam_iou_score"],
            sam_stability_score=sam_out["sam_stability_score"],
        )

        # sam_fragmentation_index always computed
        signals.sam_fragmentation_index = float(len(sam_out["_sam_masks"]))

        is_failure = (
            signals.clip_confidence < config.FAILURE_CONFIDENCE_THRESHOLD
            or signals.sam_iou_score < config.FAILURE_CONFIDENCE_THRESHOLD
        )

        if is_failure:
            tier2 = extract_tier2_signals(
                image_path=path,
                clip_model=clip_model,
                faiss_index=faiss_index,
                img_embedding=clip_out["_img_embedding"],
                sam_predictor=sam_predictor,
            )
            signals.clip_retrieval_instability = tier2["clip_retrieval_instability"]
            signals.sam_prompt_sensitivity = tier2["sam_prompt_sensitivity"]

        disagreement = compute_disagreement_matrix(
            clip_neighbourhood_purity=signals.clip_neighbourhood_purity,
            sam_fragmentation_index=signals.sam_fragmentation_index,
            clip_confidence=signals.clip_confidence,
            sam_iou_score=signals.sam_iou_score,
        )

        results.append(SignalExtractionResult(
            signals=signals,
            disagreement=disagreement,
            is_failure_candidate=is_failure,
        ))

    # Free SAM after batch
    del sam_predictor
    gc.collect()
    _try_cuda_empty_cache()

    return results


def _try_cuda_empty_cache() -> None:
    """ Empty CUDA cache if torch is available."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
