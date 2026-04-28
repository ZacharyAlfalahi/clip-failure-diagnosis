"""
Tag History Store
=================
Persistent FAISS index of previously tagged images.

Mirrors the same pattern used in faiss_clip_indexer.py:
  - IndexFlatIP with faiss.normalize_L2 for cosine similarity
  - Image-only embeddings (no text fusion needed)
  - Pickle file for metadata alongside the FAISS index

On each pipeline run:
  1. Embed the query image with CLIP (image only)
  2. Search this index — if cos_sim >= TAG_HISTORY_THRESHOLD, inherit tags
  3. After tagging, add the embedding + result to the store and save
"""

import os
import pickle

import faiss
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

import config


HISTORY_INDEX_PATH = getattr(config, "TAG_HISTORY_PATH", "tag_history.index")
HISTORY_META_PATH  = HISTORY_INDEX_PATH + ".meta"


# ---------------------------------------------------------------------------
# Embed a single image with optional text caption (multimodal fusion)
# ---------------------------------------------------------------------------

def embed_image(image_path: str, model: SentenceTransformer, caption: str | None = None, alpha: float = 0.7) -> np.ndarray:
    """Return a normalised float32 CLIP embedding for one image.

    When a caption is provided, fuses image and text embeddings with the
    same alpha weighting used when building the FAISS index, keeping
    query and index embeddings in the same space.

    Args:
        image_path: Path to the image file.
        model: Loaded SentenceTransformer (CLIP).
        caption: Optional GT label prompt e.g. "a photo of a goldfinch".
                 If None, falls back to image-only embedding.
        alpha: Image embedding weight (default 0.7, matching index build).
    """
    image = Image.open(image_path).convert("RGB")
    image_emb = model.encode(image, convert_to_numpy=True).astype(np.float32)

    if caption:
        text_emb = model.encode(caption, convert_to_numpy=True).astype(np.float32)
        combined = alpha * image_emb + (1 - alpha) * text_emb
    else:
        combined = image_emb

    combined = np.array(combined, dtype=np.float32).reshape(1, -1)
    faiss.normalize_L2(combined)
    return combined  # shape (1, dim)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_history(index_path: str = HISTORY_INDEX_PATH):
    """
    Load the history FAISS index and metadata from disk.
    Returns (index, meta_list) where meta_list is a list of dicts:
        [{"image_path": str, "tags": [...], "evidence_ids": [...], "summary": str}, ...]
    Returns (None, []) if no store exists yet.
    """
    if not os.path.exists(index_path):
        return None, []

    index = faiss.read_index(index_path)

    with open(HISTORY_META_PATH, "rb") as f:
        meta = pickle.load(f)

    print(f"[TagHistory] Loaded {index.ntotal} entries from '{index_path}'")
    return index, meta


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------

def lookup_history(
    emb: np.ndarray,
    index,
    meta: list,
    threshold: float | None = None,
    query_image_path: str | None = None,
) -> dict | None:
    """
    Search the history index for the closest match to `emb`.

    Returns the metadata dict if cos_sim >= threshold, else None.
    `emb` must already be normalised (shape (1, dim)).
    If `query_image_path` is provided, skip self-matches.
    """
    if index is None or index.ntotal == 0:
        return None

    if threshold is None:
        threshold = config.TAG_HISTORY_THRESHOLD

    # Retrieve extra candidates to skip self-matches
    k = min(5, index.ntotal)
    scores, indices = index.search(emb, k=k)

    for i in range(k):
        best_idx = int(indices[0][i])
        cos_sim = float(scores[0][i])

        if best_idx < 0:
            continue

        matched_path = meta[best_idx]["image_path"]

        # Skip self-match
        if query_image_path and os.path.basename(matched_path) == os.path.basename(query_image_path):
            continue

        print(f"[TagHistory] Best history match: cos_sim={cos_sim:.4f} (threshold={threshold}) — '{matched_path}'")

        if cos_sim < threshold:
            return None

        return {**meta[best_idx], "cos_sim": cos_sim}

    return None


# ---------------------------------------------------------------------------
# Add + Save
# ---------------------------------------------------------------------------

def add_to_history(
    emb: np.ndarray,
    image_path: str,
    tags: list,
    evidence_ids: list,
    summary: str,
    index,
    meta: list,
) -> tuple:
    """
    Add one entry to the in-memory index and metadata list.
    `emb` must already be normalised (shape (1, dim)).
    Returns the (possibly newly created) index and updated meta list.
    """
    dim = emb.shape[1]

    if index is None:
        base  = faiss.IndexFlatIP(dim)
        index = faiss.IndexIDMap(base)

    next_id = np.array([index.ntotal], dtype=np.int64)
    index.add_with_ids(emb, next_id)

    meta.append({
        "image_path":   image_path,
        "tags":         list(tags),
        "evidence_ids": list(evidence_ids),
        "summary":      summary,
    })

    print(f"[TagHistory] Added '{image_path}'. Total entries: {index.ntotal}")
    return index, meta


def save_history(index, meta: list, index_path: str = HISTORY_INDEX_PATH) -> None:
    """Write the FAISS index and metadata to disk."""
    faiss.write_index(index, index_path)
    with open(HISTORY_META_PATH, "wb") as f:
        pickle.dump(meta, f)
    print(f"[TagHistory] Saved {index.ntotal} entries to '{index_path}'")