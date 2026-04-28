""" Embedding Geometry Analysis
================================
Characterises where a failure case sits in CLIP's embedding space to
distinguish between two structurally different failure types:

  OOD (Out-of-Distribution): image lies in a sparse region far from any
    known class cluster. Remedy: domain-specific fine-tuning or few-shot
    examples in the sparse region.

  BOUNDARY: image lies in a dense region near the decision boundary between
    two or more classes. Remedy: prompt engineering to increase inter-class
    textual distance, or label-aware retrieval augmentation.

These two types require entirely different remediations, so distinguishing
them is the core value of the geometry stage.

Implementation uses the FAISS index already built by the pipeline — no
new infrastructure needed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import faiss
import numpy as np
from PIL import Image
from scipy.stats import entropy as shannon_entropy

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OOD_DISTANCE_THRESHOLD: float = getattr(config, "OOD_DISTANCE_THRESHOLD", 0.50)
BOUNDARY_DISTANCE_THRESHOLD: float = getattr(config, "BOUNDARY_DISTANCE_THRESHOLD", 0.30)
GEOMETRY_K_NEIGHBOURS: int = getattr(config, "GEOMETRY_K_NEIGHBOURS", 20)
FAILURE_CONFIDENCE_THRESHOLD: float = getattr(config, "FAILURE_CONFIDENCE_THRESHOLD", 0.50)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class GeometryResult:
    """Geometric characterisation of an image in CLIP embedding space."""

    # Core classification
    failure_type: str                        # "OOD", "BOUNDARY", "AMBIGUOUS", or "NONE"
    is_ood: bool
    is_boundary: bool

    # Distance metrics
    mean_neighbour_distance: float           # avg cosine distance to k neighbours
    nearest_neighbour_distance: float        # distance to single nearest neighbour
    neighbourhood_purity: float              # label entropy in k-neighbourhood (0=pure, 1=mixed)

    # Class geometry
    top_neighbour_labels: list[str]          # most common labels in neighbourhood
    n_distinct_labels: int                   # number of distinct labels in neighbourhood
    dominant_label_fraction: float           # fraction of neighbourhood with most common label

    # Density
    local_density: float                     # inverse mean distance — high = dense region

    # Explanation
    geometry_summary: str                    # human-readable summary for dashboard

    def to_dict(self) -> dict:
        return {
            "failure_type": self.failure_type,
            "is_ood": self.is_ood,
            "is_boundary": self.is_boundary,
            "mean_neighbour_distance": round(self.mean_neighbour_distance, 4),
            "nearest_neighbour_distance": round(self.nearest_neighbour_distance, 4),
            "neighbourhood_purity": round(self.neighbourhood_purity, 4),
            "top_neighbour_labels": self.top_neighbour_labels,
            "n_distinct_labels": self.n_distinct_labels,
            "dominant_label_fraction": round(self.dominant_label_fraction, 4),
            "local_density": round(self.local_density, 4),
            "geometry_summary": self.geometry_summary,
        }


# ---------------------------------------------------------------------------
# Core geometry analysis
# ---------------------------------------------------------------------------

def analyse_geometry(
    image_path: str,
    model,
    faiss_index,
    data_dict: dict,
    k: int = GEOMETRY_K_NEIGHBOURS,
    gt_caption: str | None = None,
) -> GeometryResult:
    """Characterise where an image sits in CLIP embedding space.

    Args:
        image_path: Path to the query image.
        model: Loaded SentenceTransformer (CLIP).
        faiss_index: The main FAISS index of dataset embeddings.
        data_dict: Metadata dict keyed by image ID (same as pipeline).
        k: Number of neighbours to retrieve.
        gt_caption: GT label prompt e.g. "a photo of a goldfinch". When
            provided, FAISS query uses multimodal (image + text) embedding
            matching the space the index was built in.

    Returns:
        GeometryResult with failure type, distances, and geometry summary.
    """
    try:
        image = Image.open(image_path).convert("RGB")
        img_emb = model.encode(image, convert_to_numpy=True).astype(np.float32)

        if gt_caption:
            text_emb = model.encode(gt_caption, convert_to_numpy=True).astype(np.float32)
            emb = (0.7 * img_emb + 0.3 * text_emb).astype(np.float32).reshape(1, -1)
        else:
            emb = img_emb.reshape(1, -1)

        faiss.normalize_L2(emb)
    except Exception as e:
        logger.warning("Geometry: failed to embed %s: %s", image_path, e)
        return _empty_result("Embedding failed.")

    # Retrieve k neighbours
    k_actual = min(k, faiss_index.ntotal)
    if k_actual < 2:
        return _empty_result("Index too small for geometry analysis.")

    distances, indices = faiss_index.search(emb, k_actual)
    cos_sims = distances[0]       # IndexFlatIP returns inner products = cosine sims after L2 norm
    cos_distances = 1.0 - cos_sims

    # Collect neighbour labels from ImageNet-A ground truth
    all_items = list(data_dict.values())
    labels: list[str] = []
    for idx in indices[0]:
        if idx < 0 or idx >= len(all_items):
            continue
        entry = all_items[int(idx)] or {}
        lbl = entry.get("ground_truth_label", "")
        if lbl:
            labels.append(lbl)

    # Neighbourhood statistics
    mean_dist = float(np.mean(cos_distances))
    nearest_dist = float(cos_distances[0]) if len(cos_distances) > 0 else 1.0
    local_density = float(1.0 / (mean_dist + 1e-6))

    # Label purity
    if labels:
        from collections import Counter
        counts = Counter(labels)
        total = sum(counts.values())
        freq = np.array(list(counts.values()), dtype=float) / total
        max_entropy = np.log2(len(counts)) if len(counts) > 1 else 1.0
        label_entropy = float(shannon_entropy(freq, base=2))
        neighbourhood_purity = 1.0 - (label_entropy / max_entropy if max_entropy > 0 else 0.0)
        top_labels = [label for label, _ in counts.most_common(5)]
        n_distinct = len(counts)
        dominant_fraction = float(max(freq))
    else:
        neighbourhood_purity = 0.0
        top_labels = []
        n_distinct = 0
        dominant_fraction = 0.0

    # Classify failure type
    is_ood = mean_dist > OOD_DISTANCE_THRESHOLD
    is_boundary = (
        not is_ood
        and neighbourhood_purity < (1.0 - BOUNDARY_DISTANCE_THRESHOLD)
        and n_distinct > 1
    )

    if is_ood:
        failure_type = "OOD"
        summary = (
            f"Image is in a sparse, low-density region of CLIP embedding space "
            f"(mean neighbour distance={mean_dist:.3f}). "
            f"The model has seen few similar images during training. "
            f"Recommendation: add domain-specific examples or fine-tune on similar images."
        )
    elif is_boundary:
        failure_type = "BOUNDARY"
        summary = (
            f"Image sits near a decision boundary between {n_distinct} classes "
            f"({', '.join(top_labels[:3])}). "
            f"Neighbourhood purity={neighbourhood_purity:.3f} — the embedding space "
            f"is ambiguous here. "
            f"Recommendation: refine text prompts to increase inter-class separation."
        )
    else:
        failure_type = "AMBIGUOUS"
        summary = (
            f"Image is in a moderately dense region (density={local_density:.2f}) "
            f"with neighbourhood purity={neighbourhood_purity:.3f}. "
            f"Failure cause is not clearly geometric — check probing results for "
            f"layer-level diagnosis."
        )

    return GeometryResult(
        failure_type=failure_type,
        is_ood=is_ood,
        is_boundary=is_boundary,
        mean_neighbour_distance=mean_dist,
        nearest_neighbour_distance=nearest_dist,
        neighbourhood_purity=neighbourhood_purity,
        top_neighbour_labels=top_labels,
        n_distinct_labels=n_distinct,
        dominant_label_fraction=dominant_fraction,
        local_density=local_density,
        geometry_summary=summary,
    )


def compute_class_centroids(
    data_dict: dict,
    model,
    faiss_index,
) -> dict[str, np.ndarray]:
    """Compute mean embedding centroid per COCO category.

    Used for distance-to-centroid computations. Expensive to compute,
    should be cached. Returns dict of {label: centroid_vector}.

    Note: this requires re-encoding images which is slow on CPU.
    For most project purposes, neighbourhood purity is sufficient without
    explicit centroids — this function is provided for completeness.
    """
    from collections import defaultdict
    label_embeddings: dict[str, list[np.ndarray]] = defaultdict(list)

    all_items = list(data_dict.values())
    for item in all_items:
        image_path = item.get("image_path", "")
        if not image_path:
            continue
        try:
            image = Image.open(image_path).convert("RGB")
            emb = model.encode(image, convert_to_numpy=True).astype(np.float32)
            faiss.normalize_L2(emb.reshape(1, -1))
            lbl = item.get("ground_truth_label", "")
            if lbl:
                label_embeddings[lbl].append(emb.flatten())
        except Exception:
            continue

    centroids: dict[str, np.ndarray] = {}
    for lbl, vecs in label_embeddings.items():
        centroid = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
        norm = np.linalg.norm(centroid)
        centroids[lbl] = centroid / norm if norm > 0 else centroid

    return centroids


def distance_to_nearest_centroid(
    image_path: str,
    model,
    centroids: dict[str, np.ndarray],
) -> tuple[Optional[str], float]:
    """Return the nearest centroid label and cosine distance to it.

    Args:
        image_path: Path to image.
        model: CLIP SentenceTransformer.
        centroids: Dict from compute_class_centroids().

    Returns:
        (nearest_label, cosine_distance) or (None, 1.0) on failure.
    """
    if not centroids:
        return None, 1.0

    try:
        image = Image.open(image_path).convert("RGB")
        emb = model.encode(image, convert_to_numpy=True).astype(np.float32)
        emb_flat = emb / (np.linalg.norm(emb) + 1e-8)

        best_label = None
        best_dist = float("inf")
        for lbl, centroid in centroids.items():
            cos_sim = float(np.dot(emb_flat, centroid))
            dist = 1.0 - cos_sim
            if dist < best_dist:
                best_dist = dist
                best_label = lbl

        return best_label, best_dist
    except Exception as e:
        logger.warning("Centroid distance failed for %s: %s", image_path, e)
        return None, 1.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _empty_result(summary: str) -> GeometryResult:
    return GeometryResult(
        failure_type="UNKNOWN",
        is_ood=False,
        is_boundary=False,
        mean_neighbour_distance=0.0,
        nearest_neighbour_distance=0.0,
        neighbourhood_purity=0.0,
        top_neighbour_labels=[],
        n_distinct_labels=0,
        dominant_label_fraction=0.0,
        local_density=0.0,
        geometry_summary=summary,
    )