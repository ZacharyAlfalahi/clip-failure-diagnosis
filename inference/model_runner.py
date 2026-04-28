""" CLIP Signal Extraction
===========================
Extracts confidence signals from CLIP. Uses ImageNet-A for ground-truth
grounded failure definition: failure = GT label not in CLIP top-5.

Falls back to confidence threshold if no ground truth is available
(e.g. when running on unlabelled images).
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

# ImageNet-A labels hardcoded to avoid import path issues
IMAGENET_A_LABELS: tuple[str, ...] = (
    "Windsor tie",
    "abacus",
    "accordion",
    "acorn squash",
    "ambulance",
    "anemone fish",
    "ant",
    "arabian camel",
    "assault rifle",
    "baboon",
    "backpack",
    "bald eagle",
    "banana",
    "barn",
    "barrow",
    "baseball player",
    "basketball",
    "beacon",
    "beaker",
    "bear",
    "bee",
    "bell pepper",
    "bikini",
    "bison",
    "bow",
    "bow tie",
    "box turtle",
    "breastplate",
    "bucket",
    "bullfrog",
    "butternut squash",
    "cabbage butterfly",
    "candle",
    "canoe",
    "castle",
    "cauliflower",
    "cello",
    "centipede",
    "chain",
    "chameleon",
    "chest",
    "chihuahua",
    "chimpanzee",
    "chocolate sauce",
    "cockatoo",
    "cockroach",
    "cornet",
    "crayfish",
    "crocodile",
    "dragonfly",
    "duck",
    "eel",
    "electric guitar",
    "fire truck",
    "flamingo",
    "flatworm",
    "flute",
    "fly",
    "freight car",
    "garbage truck",
    "gazelle",
    "german shepherd",
    "gibbon",
    "golden retriever",
    "goldfinch",
    "gondola",
    "goose",
    "gorilla",
    "granny smith apple",
    "grasshopper",
    "guacamole",
    "guinea pig",
    "hand blower",
    "hay bale",
    "hermit crab",
    "heron",
    "honeycomb",
    "horseshoe crab",
    "hourglass",
    "hummingbird",
    "ibex",
    "impala",
    "indri",
    "iron",
    "jack-o-lantern",
    "jay",
    "jeep",
    "jellyfish",
    "junco",
    "kimono",
    "king snake",
    "koala",
    "ladybug",
    "leafhopper",
    "lemon",
    "limousine",
    "lion",
    "lizard",
    "lobster",
    "lorikeet",
    "lynx",
    "macaque",
    "manhole cover",
    "mantis",
    "maraca",
    "marimba",
    "mashed potato",
    "mask",
    "missile",
    "monarch butterfly",
    "mongoose",
    "mosque",
    "nail",
    "newt",
    "obelisk",
    "oboe",
    "ocean liner",
    "orangutan",
    "organ",
    "ox",
    "oystercatcher",
    "parachute",
    "parking meter",
    "pedestal",
    "pelican",
    "persian cat",
    "pick",
    "pier",
    "pig",
    "pineapple",
    "plunger",
    "polaroid camera",
    "pole",
    "pomegranate",
    "pot",
    "pretzel",
    "printer",
    "projectile",
    "puffer fish",
    "pug",
    "punching bag",
    "ram",
    "rapeseed",
    "red fox",
    "reel",
    "refrigerator",
    "rhinoceros beetle",
    "ring-tailed lemur",
    "robin",
    "rocking chair",
    "rottweiler",
    "scorpion",
    "sea anemone",
    "sea cucumber",
    "sea lion",
    "sewing machine",
    "shoe shop",
    "shovel",
    "silo",
    "ski",
    "ski mask",
    "sleeping bag",
    "snail",
    "spatula",
    "speedboat",
    "stick insect",
    "stingray",
    "strawberry",
    "streetcar",
    "submarine",
    "sulphur butterfly",
    "sunglasses",
    "swab",
    "swing",
    "tank",
    "tarantula",
    "teddy bear",
    "thatched roof",
    "tile roof",
    "tobacco shop",
    "totem pole",
    "toucan",
    "tractor",
    "tricycle",
    "typewriter",
    "vacuum cleaner",
    "vase",
    "volcano",
    "volleyball",
    "vulture",
    "waffle iron",
    "weevil",
    "whistle",
    "wig",
    "window screen",
    "window shade",
    "wok",
    "wooden spoon",
    "wreck",
    "yellow lady slipper",
    "zucchini",
)

# Use ImageNet-A labels for zero-shot classification
CLASSIFICATION_CATEGORIES: tuple[str, ...] = IMAGENET_A_LABELS
TEXT_PROMPTS: list[str] = [f"a photo of a {c}" for c in CLASSIFICATION_CATEGORIES]

_cached_text_embeddings: Optional[np.ndarray] = None

FAILURE_CONFIDENCE_THRESHOLD: float = getattr(config, "FAILURE_CONFIDENCE_THRESHOLD", 0.50)
CLIP_HIGH_ENTROPY_THRESHOLD: float = getattr(config, "CLIP_HIGH_ENTROPY_THRESHOLD", 2.1)
CLIP_LOW_MARGIN_THRESHOLD: float = getattr(config, "CLIP_LOW_MARGIN_THRESHOLD", 0.02)
CLIP_ZERO_SHOT_FAIL_THRESHOLD: float = getattr(config, "CLIP_ZERO_SHOT_FAIL_THRESHOLD", 0.25)
NEIGHBOURHOOD_PURITY_K: int = getattr(config, "NEIGHBOURHOOD_PURITY_K", 20)
CLIP_TOP_K_CATEGORIES: int = getattr(config, "CLIP_TOP_K_CATEGORIES", 5)
INSTABILITY_K: int = getattr(config, "INSTABILITY_K", 10)
INSTABILITY_NUM_PERTURBATIONS: int = getattr(config, "INSTABILITY_NUM_PERTURBATIONS", 5)
INSTABILITY_NOISE_STD: float = getattr(config, "INSTABILITY_NOISE_STD", 0.02)


def load_clip_model():
    from indexing.faiss_clip_indexer import load_clip_model as _load
    return _load()


def _encode_text_prompts(clip_model) -> np.ndarray:
    global _cached_text_embeddings
    if _cached_text_embeddings is not None:
        return _cached_text_embeddings
    embs = clip_model.encode(TEXT_PROMPTS, convert_to_numpy=True)
    embs = np.array(embs, dtype=np.float32)
    faiss.normalize_L2(embs)
    _cached_text_embeddings = embs
    return embs


# Keep old name as alias for compatibility with pipeline_audit imports
def _encode_coco_text_prompts(clip_model) -> np.ndarray:
    return _encode_text_prompts(clip_model)


def _is_failure_gt(
    clip_top_categories: list[str],
    ground_truth_label: str,
    top_k: int = 5,
) -> bool:
    """Ground-truth failure: GT label not in CLIP top-k predictions."""
    gt_lower = ground_truth_label.lower()
    for pred in clip_top_categories[:top_k]:
        if gt_lower in pred.lower() or pred.lower() in gt_lower:
            return False
    return True


def _is_failure_heuristic(
    clip_confidence: float,
    clip_entropy: float,
) -> bool:
    """Fallback heuristic: low confidence OR high entropy."""
    return (
        clip_confidence < FAILURE_CONFIDENCE_THRESHOLD
        or clip_entropy > CLIP_HIGH_ENTROPY_THRESHOLD
    )


def extract_clip_signals(
    image_path: str,
    clip_model,
    faiss_index,
    data_dict: dict,
    text_embeddings: Optional[np.ndarray] = None,
    ground_truth_label: Optional[str] = None,
    gt_caption: Optional[str] = None,
) -> dict:
    """Extract CLIP signals for one image.

    Args:
        ground_truth_label: If provided (ImageNet-A), failure is defined as
            GT label not in top-5. If None, falls back to confidence threshold.
        gt_caption: GT label prompt e.g. "a photo of a goldfinch". When provided,
            FAISS neighbourhood queries use a multimodal (image + text) embedding
            matching the space the index was built in.
    """
    defaults = {
        "clip_confidence": 0.0,
        "clip_entropy": 0.0,
        "clip_neighbourhood_purity": 0.0,
        "clip_margin": 0.0,
        "zero_shot_fail": True,
        "clip_entropy_fail": True,
        "clip_margin_fail": True,
        "is_gt_failure": True,
        "_img_embedding": None,
        "_clip_top_categories": [],
    }
    if text_embeddings is None:
        text_embeddings = _encode_text_prompts(clip_model)

    try:
        image = Image.open(image_path).convert("RGB")
        # Pure image embedding — used for CLIP classification (image vs text prompts)
        img_emb = clip_model.encode(image, convert_to_numpy=True)
        img_emb = np.array(img_emb, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(img_emb)
        img_emb_flat = img_emb.flatten()

        sims = img_emb_flat @ text_embeddings.T
        exp_sims = np.exp((sims - np.max(sims)) / 0.07)  # CLIP standard temperature
        probs = exp_sims / exp_sims.sum()

        sorted_probs = np.sort(probs)[::-1]
        clip_confidence = float(sorted_probs[0])
        clip_margin = float(sorted_probs[0] - sorted_probs[1])
        clip_entropy = float(shannon_entropy(probs, base=2))

        top_k_idx = np.argsort(probs)[-CLIP_TOP_K_CATEGORIES:][::-1]
        clip_top_categories = [CLASSIFICATION_CATEGORIES[i] for i in top_k_idx]

        # Ground-truth failure definition (ImageNet-A)
        if ground_truth_label:
            is_gt_failure = _is_failure_gt(clip_top_categories, ground_truth_label)
        else:
            is_gt_failure = _is_failure_heuristic(clip_confidence, clip_entropy)

        # Multimodal embedding for FAISS queries — matches the index build space
        if gt_caption:
            text_emb = clip_model.encode(gt_caption, convert_to_numpy=True).astype(np.float32)
            faiss_query_emb = (0.7 * img_emb_flat + 0.3 * text_emb.flatten()).astype(np.float32).reshape(1, -1)
            faiss.normalize_L2(faiss_query_emb)
        else:
            faiss_query_emb = img_emb

        # Neighbourhood purity via FAISS — use ImageNet-A ground truth labels
        all_items = list(data_dict.values())
        distances, indices = faiss_index.search(faiss_query_emb, NEIGHBOURHOOD_PURITY_K)
        labels: list[str] = []
        for idx in indices[0]:
            if idx < 0 or idx >= len(all_items):
                continue
            entry = all_items[int(idx)] or {}
            lbl = entry.get("ground_truth_label", "")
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
            "is_gt_failure": is_gt_failure,
            "_img_embedding": img_emb,
            "_clip_top_categories": clip_top_categories,
        }

    except Exception as e:
        logger.warning("CLIP signal extraction failed for %s: %s", image_path, e)
        return defaults


def extract_retrieval_instability(img_embedding, faiss_index) -> Optional[float]:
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
    ground_truth_label: Optional[str] = None,
    gt_caption: Optional[str] = None,
) -> SignalExtractionResult:
    """Extract all CLIP signals for one image. Main pipeline entry point.

    Args:
        ground_truth_label: ImageNet-A GT label. If provided, failure is
            defined as GT not in top-5. Pass None for unlabelled images.
        gt_caption: GT label prompt e.g. "a photo of a goldfinch". Used to
            build multimodal FAISS query embeddings matching the index space.
    """
    if text_embeddings is None:
        text_embeddings = _encode_text_prompts(clip_model)

    clip_out = extract_clip_signals(
        image_path, clip_model, faiss_index, data_dict,
        text_embeddings, ground_truth_label, gt_caption,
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

    # Prefer GT failure label; fall back to heuristic
    is_failure = clip_out["is_gt_failure"]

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