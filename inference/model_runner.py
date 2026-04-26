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
from scipy.ndimage import binary_erosion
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

def _patch_groundingdino_bert_compat(bert_cls) -> None:
    """Patch newer Hugging Face BERT APIs to match GroundingDINO's expectations.

    GroundingDINO's vendored ``bertwarper`` still calls:
    - ``get_head_mask(...)`` on ``BertModel``.
    - ``get_extended_attention_mask(mask, input_shape, device)`` with the old
      positional ``device`` argument.

    Newer transformers removed ``get_head_mask`` and changed the third
    positional argument of ``get_extended_attention_mask`` from ``device`` to
    ``dtype``. Without a shim, that older call path crashes with
    ``to(dtype=torch.device, ...)``.
    """
    try:
        import torch
    except Exception:
        torch = None

    if not hasattr(bert_cls, "get_head_mask"):
        def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            if head_mask is None:
                return [None] * num_hidden_layers
            raise NotImplementedError(
                "BertModel.get_head_mask stub does not support non-None head_mask"
            )

        bert_cls.get_head_mask = get_head_mask

    original_get_extended_attention_mask = getattr(bert_cls, "get_extended_attention_mask", None)
    if (
        original_get_extended_attention_mask is None
        or getattr(original_get_extended_attention_mask, "_groundingdino_compat", False)
    ):
        return

    def get_extended_attention_mask(self, attention_mask, input_shape, device_or_dtype=None):
        dtype = None
        if device_or_dtype is not None:
            is_device = isinstance(device_or_dtype, str)
            if torch is not None:
                is_device = is_device or isinstance(device_or_dtype, torch.device)
            if is_device:
                if torch is not None:
                    target_device = torch.device(device_or_dtype)
                    if attention_mask.device != target_device:
                        attention_mask = attention_mask.to(target_device)
            else:
                dtype = device_or_dtype
        return original_get_extended_attention_mask(self, attention_mask, input_shape, dtype=dtype)

    get_extended_attention_mask._groundingdino_compat = True
    bert_cls.get_extended_attention_mask = get_extended_attention_mask


def _patch_bert_for_groundingdino() -> None:
    """ GroundingDINO's vendored bertwarper calls bert_model.get_head_mask(...),
    which was removed from BertModel in transformers >= 4.42 and is gone
    entirely in 5.x. It also still calls get_extended_attention_mask(...)
    using the older positional ``device`` argument. Idempotent; safe to call
    repeatedly.
    """
    try:
        from transformers import BertModel
    except Exception:
        return
    _patch_groundingdino_bert_compat(BertModel)


def _get_preferred_torch_device() -> str:
    """Return the most appropriate torch device for optional model loading."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _get_model_device(model) -> str:
    """Infer the live device for a torch module, falling back conservatively."""
    try:
        return str(next(model.parameters()).device)
    except Exception:
        return _get_preferred_torch_device()


def load_dino_model():
    """ Load GroundingDINO model. Returns model or None if unavailable."""
    global _cached_dino_model
    if _cached_dino_model is not None:
        return _cached_dino_model
    _patch_bert_for_groundingdino()
    try:
        from groundingdino.util.inference import load_model
        device = _get_preferred_torch_device()
        model = load_model(config.DINO_CONFIG_PATH, config.DINO_CHECKPOINT_PATH, device=device)
        _cached_dino_model = model
        logger.info("GroundingDINO loaded successfully on %s.", device)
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
        "clip_margin": 0.0,
        "zero_shot_fail": False,
        "clip_entropy_fail": False,
        "clip_margin_fail": False,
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

        sorted_probs = np.sort(probs)[::-1]
        clip_confidence = float(sorted_probs[0])
        clip_margin = float(sorted_probs[0] - sorted_probs[1])
        clip_entropy = float(shannon_entropy(probs, base=2))

        # Top-K category names for disagreement computation
        top_k_idx = np.argsort(probs)[-config.CLIP_TOP_K_CATEGORIES:][::-1]
        clip_top_categories = [COCO_CATEGORIES[i] for i in top_k_idx]

        # Neighbourhood purity via FAISS. FAISS returns integer positions;
        # data_dict is keyed by hash strings, not integers, so we materialise a
        # positional list to match the rest of the codebase (retrieval.py,
        # pipeline_tag.py). Without this, every lookup returned {} and purity
        # collapsed to 0.0 for every image.
        all_items = list(data_dict.values())
        distances, indices = faiss_index.search(img_emb, config.NEIGHBOURHOOD_PURITY_K)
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
            "clip_margin": clip_margin,
            "zero_shot_fail": clip_confidence < config.CLIP_ZERO_SHOT_FAIL_THRESHOLD,
            "clip_entropy_fail": clip_entropy > config.CLIP_HIGH_ENTROPY_THRESHOLD,
            "clip_margin_fail": clip_margin < config.CLIP_LOW_MARGIN_THRESHOLD,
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
        "sam_boundary_ambiguity": 0.0,
        "no_mask_fail": True,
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
        no_mask_fail = bool(np.max(iou_preds) == 0.0)

        # Boundary ambiguity: mean boundary-pixel ratio across all 3 masks
        ambiguities = []
        for m in masks:
            eroded = binary_erosion(m)
            boundary = m ^ eroded
            denom = m.sum()
            ambiguities.append(float(boundary.sum() / denom) if denom > 0 else 0.0)
        sam_boundary_ambiguity = float(np.mean(ambiguities))

        return {
            "sam_iou_score": float(iou_preds[best_idx]),
            "sam_stability_score": float(np.std(iou_preds)),
            "sam_boundary_ambiguity": sam_boundary_ambiguity,
            "no_mask_fail": no_mask_fail,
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
        "low_detection_confidence": False,
    }
    if dino_model is None:
        return defaults
    try:
        from groundingdino.util.inference import load_image, predict

        _, image = load_image(image_path)
        dino_device = _get_model_device(dino_model)
        caption = " . ".join(clip_top_categories) if clip_top_categories else config.DINO_TEXT_PROMPT
        boxes, logits, phrases = predict(
            model=dino_model,
            image=image,
            caption=caption,
            box_threshold=config.DINO_BOX_THRESHOLD,
            text_threshold=config.DINO_TEXT_THRESHOLD,
            device=dino_device,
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

        low_detection_confidence = (
            any(float(s) < config.DINO_BOX_THRESHOLD for s in confidences)
            if count > 0 else False
        )

        return {
            "dino_detection_confidence": max_conf,
            "dino_detection_count": count,
            "dino_box_entropy": box_entropy,
            "dino_localization_stability": stability,
            "dino_clip_label_agreement": agreement,
            "low_detection_confidence": low_detection_confidence,
        }
    except Exception as e:
        logger.warning("DINO signal extraction failed for %s: %s", image_path, e)
        return defaults


# ---------------------------------------------------------------------------
# Cross-model scene consistency (replaces compute_disagreement_matrix)
# ---------------------------------------------------------------------------

def compute_scene_consistency(
    clip_confidence: float,
    clip_neighbourhood_purity: float,
    sam_mask_count: int,
    sam_boundary_ambiguity: float,
    sam_iou_score: float,
    dino_count: Optional[int] = None,
) -> tuple[CrossModelDisagreement, dict]:
    """ Compute tri-model scene consistency score.

    Returns (CrossModelDisagreement, intermediates_dict) so callers can
    set all intermediate values onto ModelSignals.
    """
    # Check 1: spatial-semantic coherence
    check1 = clip_neighbourhood_purity >= config.SPATIAL_SEMANTIC_THRESHOLD

    # Check 2: coverage-detection consistency. The primary form uses
    # DINO; with DINO unavailable, the fallback only checks SAM IoU,
    # which passes for most COCO images and silently degenerates the
    # tri-model score into a single-check binary on purity. We surface
    # `dino_available` so this degeneracy is visible downstream rather
    # than silently producing systematic 0.667 scores.
    dino_available = dino_count is not None
    if dino_available and dino_count > 0:
        ratio = sam_mask_count / dino_count
        check2 = ratio <= config.COVERAGE_RATIO_MAX
        coverage_val = ratio
    elif dino_available:
        # DINO ran but found nothing: this is itself a coverage failure.
        check2 = False
        coverage_val = 0.0
    else:
        check2 = sam_iou_score >= config.FAILURE_CONFIDENCE_THRESHOLD
        coverage_val = sam_iou_score

    # Check 3: structure-embedding consistency
    check3 = not (
        clip_confidence > config.FAILURE_CONFIDENCE_THRESHOLD
        and sam_boundary_ambiguity > config.SAM_BOUNDARY_AMBIGUITY_THRESHOLD
    )

    # When DINO is unavailable we evaluate only 2 checks, so normalise
    # over what was actually evaluated. This keeps the score in [0, 1]
    # and prevents a missing model from systematically capping it at 2/3.
    if dino_available:
        evaluated = [check1, check2, check3]
    else:
        evaluated = [check1, check3]
    score = sum(evaluated) / len(evaluated)

    disagreement = CrossModelDisagreement(
        scene_consistency_score=score,
        all_model_consensus=(score == 1.0),
        dino_available=dino_available,
        checks_evaluated=len(evaluated),
    )
    intermediates = {
        "spatial_semantic_consistency": clip_neighbourhood_purity,
        "spatial_semantic_inconsistent": not check1,
        "coverage_detection_consistency": coverage_val,
        "coverage_detection_inconsistent": not check2,
        "structure_embedding_inconsistent": not check3,
        "scene_consistency_score": score,
        "dino_available": dino_available,
        "checks_evaluated": len(evaluated),
    }
    return disagreement, intermediates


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
        clip_margin=clip_out["clip_margin"],
        zero_shot_fail=clip_out["zero_shot_fail"],
        clip_entropy_fail=clip_out["clip_entropy_fail"],
        clip_margin_fail=clip_out["clip_margin_fail"],
        sam_iou_score=sam_out["sam_iou_score"],
        sam_stability_score=sam_out["sam_stability_score"],
        sam_boundary_ambiguity=sam_out["sam_boundary_ambiguity"],
        no_mask_fail=sam_out["no_mask_fail"],
    )

    # --- sam_fragmentation_index: always computed (Bug 3 fix) ---
    denom = coco_category_count if coco_category_count > 0 else 1
    signals.sam_fragmentation_index = float(len(sam_out["_sam_masks"]) / denom)

    # --- Preliminary failure gate for Tier-2 ---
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

    # DINO runs on all images for genuine tri-model scene consistency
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
    signals.low_detection_confidence = dino_out["low_detection_confidence"]

    # --- Scene consistency (after DINO so dino_count is populated) ---
    disagreement, intermediates = compute_scene_consistency(
        clip_confidence=signals.clip_confidence,
        clip_neighbourhood_purity=signals.clip_neighbourhood_purity,
        sam_mask_count=len(sam_out["_sam_masks"]),
        sam_boundary_ambiguity=signals.sam_boundary_ambiguity,
        sam_iou_score=signals.sam_iou_score,
        dino_count=signals.dino_detection_count,
    )
    signals.spatial_semantic_consistency = intermediates["spatial_semantic_consistency"]
    signals.spatial_semantic_inconsistent = intermediates["spatial_semantic_inconsistent"]
    signals.coverage_detection_consistency = intermediates["coverage_detection_consistency"]
    signals.coverage_detection_inconsistent = intermediates["coverage_detection_inconsistent"]
    signals.structure_embedding_inconsistent = intermediates["structure_embedding_inconsistent"]
    signals.scene_consistency_score = intermediates["scene_consistency_score"]

    is_failure_candidate = (
        intermediates["scene_consistency_score"] < config.SCENE_CONSISTENCY_FAIL_THRESHOLD
    )

    return SignalExtractionResult(
        signals=signals,
        disagreement=disagreement,
        is_failure_candidate=is_failure_candidate,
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
    dino_model=None,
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
            clip_margin=clip_out["clip_margin"],
            zero_shot_fail=clip_out["zero_shot_fail"],
            clip_entropy_fail=clip_out["clip_entropy_fail"],
            clip_margin_fail=clip_out["clip_margin_fail"],
            sam_iou_score=sam_out["sam_iou_score"],
            sam_stability_score=sam_out["sam_stability_score"],
            sam_boundary_ambiguity=sam_out["sam_boundary_ambiguity"],
            no_mask_fail=sam_out["no_mask_fail"],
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

        # DINO runs on all images for genuine tri-model scene consistency
        dino_out = extract_dino_signals(
            image_path=path,
            clip_top_categories=clip_out["_clip_top_categories"],
            dino_model=dino_model,
        )
        signals.dino_detection_confidence = dino_out["dino_detection_confidence"]
        signals.dino_detection_count = dino_out["dino_detection_count"]
        signals.dino_box_entropy = dino_out["dino_box_entropy"]
        signals.dino_localization_stability = dino_out["dino_localization_stability"]
        signals.dino_clip_label_agreement = dino_out["dino_clip_label_agreement"]
        signals.low_detection_confidence = dino_out["low_detection_confidence"]

        disagreement, intermediates = compute_scene_consistency(
            clip_confidence=signals.clip_confidence,
            clip_neighbourhood_purity=signals.clip_neighbourhood_purity,
            sam_mask_count=len(sam_out["_sam_masks"]),
            sam_boundary_ambiguity=signals.sam_boundary_ambiguity,
            sam_iou_score=signals.sam_iou_score,
            dino_count=signals.dino_detection_count,
        )
        signals.spatial_semantic_consistency = intermediates["spatial_semantic_consistency"]
        signals.spatial_semantic_inconsistent = intermediates["spatial_semantic_inconsistent"]
        signals.coverage_detection_consistency = intermediates["coverage_detection_consistency"]
        signals.coverage_detection_inconsistent = intermediates["coverage_detection_inconsistent"]
        signals.structure_embedding_inconsistent = intermediates["structure_embedding_inconsistent"]
        signals.scene_consistency_score = intermediates["scene_consistency_score"]

        is_failure_candidate = (
            intermediates["scene_consistency_score"] < config.SCENE_CONSISTENCY_FAIL_THRESHOLD
        )

        results.append(SignalExtractionResult(
            signals=signals,
            disagreement=disagreement,
            is_failure_candidate=is_failure_candidate,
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
