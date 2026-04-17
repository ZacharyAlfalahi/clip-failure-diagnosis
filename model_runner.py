"""
Foundation Model Failure Auditing: Model Inference & Signal Extraction.

Runs CLIP, SAM, and GroundingDINO on a single image and returns a ModelSignals
dataclass containing all confidence signals and three named scene consistency
relationships.

Set the environment variable STUB_MODELS=true to skip real model loading and
return plausible randomly-sampled signals. This lets the rest of the pipeline be
developed and tested without the heavyweight model libraries installed.

Usage
-----
    from model_runner import run_model_signals
    signals = run_model_signals("path/to/image.jpg")          # real mode
    signals = run_model_signals("path/to/image.jpg", stub=True)  # forced stub

Extending image_metadata.pkl
-----------------------------
    import pickle
    with open("image_metadata.pkl", "rb") as f:
        metadata = pickle.load(f)
    signals = run_model_signals(metadata[image_id]["image_path"])
    metadata[image_id]["model_signals"] = signals.to_dict()   # extend, never replace
    with open("image_metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)
"""

from __future__ import annotations

import math
import os
import pickle
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

import config
from schemas import ModelSignals

# ---------------------------------------------------------------------------
# Stub flag — honour environment variable or explicit kwarg
# ---------------------------------------------------------------------------
_ENV_STUB = os.environ.get("STUB_MODELS", "").strip().lower() in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# Lazy model singletons — only loaded when not in stub mode
# ---------------------------------------------------------------------------
_clip_model = None
_sam_predictor = None
_dino_model = None
_dino_processor = None


def _load_clip():
    global _clip_model
    if _clip_model is None:
        from sentence_transformers import SentenceTransformer
        _clip_model = SentenceTransformer(config.MODEL_NAME)
    return _clip_model


def _load_sam():
    global _sam_predictor
    if _sam_predictor is None:
        try:
            from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
            # env var overrides config, so SAM_CHECKPOINT / SAM_MODEL_TYPE / SAM_DEVICE
            # can still be set at runtime without editing config.py
            checkpoint  = os.environ.get("SAM_CHECKPOINT",  config.SAM_CHECKPOINT_PATH)
            model_type  = os.environ.get("SAM_MODEL_TYPE",  config.SAM_MODEL_TYPE)
            device      = os.environ.get("SAM_DEVICE",      config.SAM_DEVICE)

            if not os.path.exists(checkpoint):
                raise FileNotFoundError(
                    f"SAM checkpoint not found: {checkpoint}\n"
                    f"Download it with:\n"
                    f"  wget https://dl.fbaipublicfiles.com/segment_anything/"
                    f"{os.path.basename(checkpoint)}\n"
                    f"Or set SAM_CHECKPOINT_PATH in config.py to the correct path."
                )

            print(f"[SAM] Loading {model_type} from {checkpoint} on {device}")
            sam = sam_model_registry[model_type](checkpoint=checkpoint)
            sam.to(device)
            _sam_predictor = SamAutomaticMaskGenerator(sam)
        except Exception as exc:
            raise RuntimeError(
                f"SAM could not be loaded: {exc}. "
                "Set STUB_MODELS=true to bypass real model loading."
            ) from exc
    return _sam_predictor


def _load_dino():
    global _dino_model, _dino_processor
    if _dino_model is None:
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            checkpoint  = os.environ.get("DINO_CHECKPOINT", config.DINO_CHECKPOINT)
            device      = os.environ.get("DINO_DEVICE",     config.DINO_DEVICE)

            print(f"[GroundingDINO] Loading {checkpoint} on {device}")
            _dino_processor = AutoProcessor.from_pretrained(checkpoint)
            _dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                checkpoint
            ).to(device)
        except Exception as exc:
            raise RuntimeError(
                f"GroundingDINO could not be loaded: {exc}. "
                "Set STUB_MODELS=true to bypass real model loading."
            ) from exc
    return _dino_model, _dino_processor


# ---------------------------------------------------------------------------
# CLIP helpers
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def _compute_clip_signals(image: Image.Image) -> Tuple[float, float, float, bool, np.ndarray, str]:
    model = _load_clip()
    tags: List[str] = config.DINO_PROMPT_PHRASES

    image_emb: np.ndarray = model.encode(image, convert_to_numpy=True)
    text_embs: np.ndarray = model.encode(tags, convert_to_numpy=True)

    image_norm = image_emb / (np.linalg.norm(image_emb) + 1e-8)
    text_norms = text_embs / (np.linalg.norm(text_embs, axis=1, keepdims=True) + 1e-8)
    sims = text_norms @ image_norm
    probs = _softmax(sims)

    sorted_idx = np.argsort(probs)[::-1]
    top1_conf = float(probs[sorted_idx[0]])
    top2_conf = float(probs[sorted_idx[1]])
    top1_label = tags[sorted_idx[0]]

    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    margin = top1_conf - top2_conf
    zero_shot_fail = False  # disabled — see note below
    clip_entropy_fail = entropy > config.CLIP_HIGH_ENTROPY_THRESHOLD
    clip_margin_fail = margin < config.CLIP_LOW_MARGIN_THRESHOLD
    clip_fail = clip_entropy_fail or clip_margin_fail

    return top1_conf, entropy, margin, image_emb, top1_label

# NOTE: zero_shot_fail is intentionally disabled as a failure candidate trigger.
# CLIP top-1 confidence over a narrow 10-phrase label set produces a near-uniform
# softmax (~0.10 per label) regardless of image content, making it an unreliable
# signal. CLIP is retained for spatial_semantic_consistency where it compares
# embeddings relationally rather than as an absolute classifier. This limitation
# is documented in the evaluation chapter.

# ---------------------------------------------------------------------------
# SAM helpers
# ---------------------------------------------------------------------------

def _add_gaussian_noise(image: Image.Image, sigma: float) -> Image.Image:
    arr = np.array(image).astype(np.float32)
    noise = np.random.normal(0, sigma * 255, arr.shape).astype(np.float32)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(intersection / union) if union > 0 else 1.0


def _boundary_ambiguity_ratio(mask: np.ndarray) -> float:
    """Fraction of mask's perimeter pixels that are edge pixels."""
    from PIL import ImageFilter
    pil_mask = Image.fromarray(mask.astype(np.uint8) * 255)
    edges = pil_mask.filter(ImageFilter.FIND_EDGES)
    edge_arr = np.array(edges) > 0
    perimeter = edge_arr.sum()
    total = mask.sum()
    return float(perimeter / total) if total > 0 else 0.0


def _compute_sam_signals(image: Image.Image) -> Tuple[int, float, float, bool]:
    """Returns (mask_count, mean_iou, boundary_ambiguity, no_mask_fail)."""
    predictor = _load_sam()
    img_arr = np.array(image.convert("RGB"))

    masks_clean = predictor.generate(img_arr)

    noisy_image = _add_gaussian_noise(image, config.SAM_NOISE_SIGMA)
    noisy_arr = np.array(noisy_image.convert("RGB"))
    masks_noisy = predictor.generate(noisy_arr)

    n = len(masks_clean)
    if n == 0:
        return 0, 0.0, 0.0, True

    # Pair masks by descending area (best-effort alignment between passes)
    clean_sorted = sorted(masks_clean, key=lambda m: m["area"], reverse=True)
    noisy_sorted = sorted(masks_noisy, key=lambda m: m["area"], reverse=True)
    pairs = min(len(clean_sorted), len(noisy_sorted))

    ious = [
        _mask_iou(clean_sorted[i]["segmentation"], noisy_sorted[i]["segmentation"])
        for i in range(pairs)
    ]
    mean_iou = float(np.mean(ious)) if ious else 0.0

    ambiguous = sum(
        1 for m in clean_sorted
        if _boundary_ambiguity_ratio(m["segmentation"]) > config.SAM_BOUNDARY_EDGE_RATIO
    )
    boundary_ambiguity = ambiguous / n

    return n, mean_iou, boundary_ambiguity, False


# ---------------------------------------------------------------------------
# GroundingDINO helpers
# ---------------------------------------------------------------------------
def _compute_dino_signals(image: Image.Image) -> Tuple[float, bool, int, List[str]]:
    import torch
    model, processor = _load_dino()
    device = next(model.parameters()).device

    combined_prompt = " . ".join(config.DINO_PROMPT_PHRASES)

    inputs = processor(
        images=image, text=combined_prompt, return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        threshold=config.DINO_BOX_THRESHOLD,
        text_threshold=config.DINO_TEXT_THRESHOLD,
        target_sizes=[image.size[::-1]],
    )[0]

    scores = results["scores"].cpu().numpy()
    # use text_labels to avoid FutureWarning
    text_labels = results.get("text_labels", results.get("labels", []))

    dino_max_confidence = float(scores.max()) if len(scores) > 0 else 0.0
    low_detection_confidence = dino_max_confidence < config.DINO_LOW_CONFIDENCE_THRESHOLD
    detection_count = len(scores)  # total boxes, not unique phrases
    detected_labels = list(set(text_labels)) if len(text_labels) > 0 else []

    return dino_max_confidence, low_detection_confidence, detection_count, detected_labels

# ---------------------------------------------------------------------------
# Scene consistency
# ---------------------------------------------------------------------------

def _compute_scene_consistency(
    clip_top1_confidence: float,
    clip_image_emb: np.ndarray,
    top1_label: str,
    sam_mask_count: int,
    sam_mean_iou: float,
    sam_boundary_ambiguity: float,
    dino_detection_count: int,
    detected_dino_labels: List[str],
    stub: bool,
) -> Tuple[float, bool, float, bool, bool, float, bool]:
    """
    Returns:
        spatial_semantic_consistency, spatial_semantic_inconsistent,
        coverage_detection_consistency, coverage_detection_inconsistent,
        structure_embedding_inconsistent,
        scene_consistency_score, is_failure_candidate
    """
    # 1. Spatial-semantic consistency -----------------------------------------
    if stub or not detected_dino_labels:
        # No DINO detections → treat as perfectly consistent (no evidence of conflict)
        spatial_sem = 1.0
    else:
        model = _load_clip()
        top1_emb = model.encode(top1_label, convert_to_numpy=True)
        dino_embs = model.encode(detected_dino_labels, convert_to_numpy=True)
        mean_dino_emb = dino_embs.mean(axis=0)

        top1_norm = top1_emb / (np.linalg.norm(top1_emb) + 1e-8)
        dino_norm = mean_dino_emb / (np.linalg.norm(mean_dino_emb) + 1e-8)
        spatial_sem = float(np.dot(top1_norm, dino_norm))

    spatial_sem_inconsistent = spatial_sem < config.SPATIAL_SEMANTIC_THRESHOLD

    # 2. Coverage-detection consistency ----------------------------------------
    if dino_detection_count == 0:
        # Avoid division by zero; SAM masks with zero DINO detections is worst case
        coverage_ratio = float(sam_mask_count) if sam_mask_count > 0 else 0.0
    else:
        coverage_ratio = sam_mask_count / dino_detection_count

    coverage_inconsistent = coverage_ratio > config.COVERAGE_DETECTION_RATIO_MAX

    # 3. Structure-embedding consistency ----------------------------------------
    # structure_inconsistent = (
    #     clip_top1_confidence > config.CLIP_HIGH_CONFIDENCE_THRESHOLD
    #     and sam_boundary_ambiguity > config.SAM_BOUNDARY_EDGE_RATIO
    # )
    structure_inconsistent = sam_mean_iou < config.SAM_MEAN_IOU_THRESHOLD


    # Scene consistency score: fraction of 3 relationships that are consistent
    consistent_count = sum([
        not spatial_sem_inconsistent,
        not coverage_inconsistent,
        not structure_inconsistent,
    ])
    scene_score = round(consistent_count / 3, 2)  # 0.0, 0.33, 0.67, or 1.0

    return (
        spatial_sem,
        spatial_sem_inconsistent,
        coverage_ratio,
        coverage_inconsistent,
        structure_inconsistent,
        scene_score,
    )


# ---------------------------------------------------------------------------
# Stub signal generator
# ---------------------------------------------------------------------------

def _stub_signals() -> ModelSignals:
    """Return plausible randomly-sampled signals without loading any models."""
    rng = np.random.default_rng()

    # CLIP: top-1 from a Beta distribution skewed toward moderate confidence
    probs_raw = rng.dirichlet(np.ones(10) * 0.8)
    probs_sorted = np.sort(probs_raw)[::-1]
    top1 = float(probs_sorted[0])
    top2 = float(probs_sorted[1])
    entropy = float(-np.sum(probs_raw * np.log(probs_raw + 1e-12)))
    margin = top1 - top2
    zero_shot_fail = top1 < config.CLIP_ZERO_SHOT_FAIL_THRESHOLD

    # SAM
    sam_count = int(rng.integers(2, 30))
    sam_iou = float(np.clip(rng.beta(8, 2), 0.0, 1.0))
    sam_boundary = float(np.clip(rng.beta(2, 5), 0.0, 1.0))
    no_mask_fail = False  # stub always returns some masks

    # DINO
    dino_conf = float(np.clip(rng.beta(4, 3), 0.0, 1.0))
    low_dino = dino_conf < config.DINO_LOW_CONFIDENCE_THRESHOLD
    dino_count = int(rng.integers(1, 15))

    # Scene consistency relationships (stub: independent draws)
    spatial_sem = float(np.clip(rng.beta(5, 2), 0.0, 1.0))
    spatial_sem_bad = spatial_sem < config.SPATIAL_SEMANTIC_THRESHOLD

    coverage_ratio = float(np.clip(rng.exponential(3.0), 0.0, 20.0))
    coverage_bad = coverage_ratio > config.COVERAGE_DETECTION_RATIO_MAX

    structure_bad = (top1 > config.CLIP_HIGH_CONFIDENCE_THRESHOLD) and (
        sam_boundary > config.SAM_BOUNDARY_EDGE_RATIO
    )

    consistent_count = sum([not spatial_sem_bad, not coverage_bad, not structure_bad])
    scene_score = round(consistent_count / 3, 2)

    any_fail = clip_fail or no_mask_fail or low_dino
    is_candidate = scene_score < config.SCENE_CONSISTENCY_FAIL_THRESHOLD or any_fail

    return ModelSignals(
        clip_top1_confidence=top1,
        clip_entropy=entropy,
        clip_margin=margin,
        zero_shot_fail=zero_shot_fail,
        sam_mask_count=sam_count,
        sam_mean_iou=sam_iou,
        sam_boundary_ambiguity=sam_boundary,
        no_mask_fail=no_mask_fail,
        dino_max_confidence=dino_conf,
        low_detection_confidence=low_dino,
        spatial_semantic_consistency=spatial_sem,
        spatial_semantic_inconsistent=spatial_sem_bad,
        coverage_detection_consistency=coverage_ratio,
        coverage_detection_inconsistent=coverage_bad,
        structure_embedding_inconsistent=structure_bad,
        scene_consistency_score=scene_score,
        is_failure_candidate=is_candidate,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_model_signals(
    image_input: "str | Path | Image.Image",
    stub: Optional[bool] = None,
) -> ModelSignals:
    """
    Run foundation model inference on a single image and return ModelSignals.

    Parameters
    ----------
    image_input:
        File path (str or Path) or an already-opened PIL.Image.
    stub:
        If True, skip all real model calls and return plausible random signals.
        If None (default), falls back to the STUB_MODELS environment variable.

    Returns
    -------
    ModelSignals
        All individual signals, consistency fields, and the summary score.
    """
    use_stub = _ENV_STUB if stub is None else stub

    if use_stub:
        return _stub_signals()

    # Load image
    if isinstance(image_input, (str, Path)):
        image = Image.open(image_input).convert("RGB")
    else:
        image = image_input.convert("RGB")

    # --- CLIP ---
    top1_conf, entropy, margin, image_emb, top1_label = (
        _compute_clip_signals(image)
    )
    clip_entropy_fail = entropy > config.CLIP_HIGH_ENTROPY_THRESHOLD
    clip_margin_fail = margin < config.CLIP_LOW_MARGIN_THRESHOLD
    clip_fail = clip_entropy_fail or clip_margin_fail

    # --- SAM ---
    sam_count, sam_iou, sam_boundary, no_mask_fail = _compute_sam_signals(image)

    # --- GroundingDINO ---
    dino_max_conf, low_dino_conf, dino_detection_count, detected_dino_labels = (
        _compute_dino_signals(image)
    )

    # --- Scene consistency ---
    (
        spatial_sem,
        spatial_sem_bad,
        coverage_ratio,
        coverage_bad,
        structure_bad,
        scene_score,
    ) = _compute_scene_consistency(
        clip_top1_confidence=top1_conf,
        clip_image_emb=image_emb,
        top1_label=top1_label,
        sam_mask_count=sam_count,
        sam_mean_iou=sam_iou,
        sam_boundary_ambiguity=sam_boundary,
        dino_detection_count=dino_detection_count,
        detected_dino_labels=detected_dino_labels,
        stub=False,
    )

    any_fail = clip_fail or no_mask_fail or low_dino_conf
    is_candidate = scene_score < config.SCENE_CONSISTENCY_FAIL_THRESHOLD or any_fail

    return ModelSignals(
        clip_top1_confidence=top1_conf,
        clip_entropy=entropy,
        clip_margin=margin,
        zero_shot_fail=False,         
        clip_entropy_fail=clip_entropy_fail,
        clip_margin_fail=clip_margin_fail,
        sam_mask_count=sam_count,
        sam_mean_iou=sam_iou,
        sam_boundary_ambiguity=sam_boundary,
        no_mask_fail=no_mask_fail,
        dino_max_confidence=dino_max_conf,
        low_detection_confidence=low_dino_conf,
        spatial_semantic_consistency=spatial_sem,
        spatial_semantic_inconsistent=spatial_sem_bad,
        coverage_detection_consistency=coverage_ratio,
        coverage_detection_inconsistent=coverage_bad,
        structure_embedding_inconsistent=structure_bad,
        scene_consistency_score=scene_score,
        is_failure_candidate=is_candidate,
    )

def extend_metadata_with_signals(
    metadata_path: str = "image_metadata.pkl",
    stub: Optional[bool] = None,
    overwrite: bool = False,
) -> None:
    """
    Load image_metadata.pkl, run model signals for each entry that does not
    already have a 'model_signals' key, and write the file back in place.

    Existing keys in each record are never touched — only 'model_signals' is added.

    Parameters
    ----------
    metadata_path:
        Path to the pickle file.
    stub:
        Passed through to run_model_signals. Defaults to STUB_MODELS env var.
    overwrite:
        If True, recompute signals even for images that already have them.
    """
    with open(metadata_path, "rb") as f:
        metadata: dict = pickle.load(f)

    updated = 0
    for image_id, record in metadata.items():
        if not overwrite and "model_signals" in record:
            continue

        image_path = record.get("image_path", "")
        if not image_path or not Path(image_path).exists():
            warnings.warn(f"Image path missing or not found for id={image_id}, skipping.")
            continue

        try:
            signals = run_model_signals(image_path, stub=stub)
            record["model_signals"] = signals.to_dict()
            updated += 1
        except Exception as exc:
            warnings.warn(f"Could not compute signals for id={image_id}: {exc}")

    with open(metadata_path, "wb") as f:
        pickle.dump(metadata, f)

    print(f"model_runner: updated model_signals for {updated} images in {metadata_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run foundation model signals on all images in image_metadata.pkl"
    )
    parser.add_argument(
        "--metadata", default="image_metadata.pkl", help="Path to metadata pickle"
    )
    parser.add_argument(
        "--stub", action="store_true", help="Use stub mode (no real models needed)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Recompute even if signals already exist"
    )
    args = parser.parse_args()

    extend_metadata_with_signals(
        metadata_path=args.metadata,
        stub=args.stub or _ENV_STUB,
        overwrite=args.overwrite,
    )
