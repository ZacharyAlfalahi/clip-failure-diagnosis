""" Failure History Store
======================
Persistent dual-pool FAISS store for failure auditing.

Maintains two independent FAISS indices:
  - Failure pool: confirmed failure embeddings + metadata (tags, severity, signals)
  - Success pool: embeddings where all_model_consensus=True

Mirrors the IndexFlatIP + pickle pattern from tag_history_store.py.
Contrastive retrieval from the success pool is disabled until the pool
reaches SUCCESS_POOL_MIN entries (safety guard for early batches).
"""

import os
import pickle

import faiss
import numpy as np

import config


FAILURE_INDEX_PATH = getattr(config, "FAILURE_INDEX_PATH", "failure_vector.index")
FAILURE_META_PATH = FAILURE_INDEX_PATH + ".meta"
SUCCESS_INDEX_PATH = getattr(config, "SUCCESS_INDEX_PATH", "success_vector.index")
SUCCESS_META_PATH = SUCCESS_INDEX_PATH + ".meta"


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def _load_pool(index_path: str, meta_path: str):
    """ Load a single FAISS index + pickle metadata from disk.

    Returns (index, meta_list) or (None, []) if files don't exist.
    """
    if not os.path.exists(index_path):
        return None, []

    index = faiss.read_index(index_path)

    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    print(f"[FailureHistory] Loaded {index.ntotal} entries from '{index_path}'")
    return index, meta


def load_failure_history():
    """ Load both failure and success pools from disk.

    Returns (failure_index, failure_meta, success_index, success_meta).
    Each pool returns (None, []) if it doesn't exist yet.
    """
    failure_index, failure_meta = _load_pool(FAILURE_INDEX_PATH, FAILURE_META_PATH)
    success_index, success_meta = _load_pool(SUCCESS_INDEX_PATH, SUCCESS_META_PATH)
    return failure_index, failure_meta, success_index, success_meta


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def _save_pool(index, meta: list, index_path: str, meta_path: str) -> None:
    """ Write a single FAISS index + metadata to disk. Skips if index is None."""
    if index is None:
        return
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"[FailureHistory] Saved {index.ntotal} entries to '{index_path}'")


def save_failure_history(
    failure_index,
    failure_meta: list,
    success_index,
    success_meta: list,
) -> None:
    """ Write both pools to disk."""
    _save_pool(failure_index, failure_meta, FAILURE_INDEX_PATH, FAILURE_META_PATH)
    _save_pool(success_index, success_meta, SUCCESS_INDEX_PATH, SUCCESS_META_PATH)


# ---------------------------------------------------------------------------
# Add
# ---------------------------------------------------------------------------

def _add_entry(emb: np.ndarray, metadata: dict, index, meta: list) -> tuple:
    """ Add one entry to an in-memory pool.

    `emb` must already be L2-normalised, shape (1, dim).
    Creates the index if it doesn't exist yet.
    Returns (index, meta).
    """
    dim = emb.shape[1]

    if index is None:
        base = faiss.IndexFlatIP(dim)
        index = faiss.IndexIDMap(base)

    next_id = np.array([index.ntotal], dtype=np.int64)
    index.add_with_ids(emb, next_id)
    meta.append(metadata)

    return index, meta


def add_failure(
    emb: np.ndarray,
    image_path: str,
    tags: list,
    severity: float,
    signals: dict,
    index,
    meta: list,
) -> tuple:
    """ Add a confirmed failure to the failure pool.

    Args:
        emb: L2-normalised CLIP embedding, shape (1, dim).
        image_path: Path to the image file.
        tags: List of FailureModeTag values.
        severity: Severity score from TaggingResult.
        signals: ModelSignals.to_dict() output.
        index: Current failure FAISS index (or None).
        meta: Current failure metadata list.

    Returns (index, meta).
    """
    entry = {
        "image_path": image_path,
        "tags": list(tags),
        "severity": severity,
        "signals": dict(signals),
    }
    index, meta = _add_entry(emb, entry, index, meta)
    print(f"[FailureHistory] Added failure '{image_path}'. Total failures: {index.ntotal}")
    return index, meta


def add_success(
    emb: np.ndarray,
    image_path: str,
    signals: dict,
    index,
    meta: list,
) -> tuple:
    """ Add a successful image to the success pool.

    Args:
        emb: L2-normalised CLIP embedding, shape (1, dim).
        image_path: Path to the image file.
        signals: ModelSignals.to_dict() output.
        index: Current success FAISS index (or None).
        meta: Current success metadata list.

    Returns (index, meta).
    """
    entry = {
        "image_path": image_path,
        "signals": dict(signals),
    }
    index, meta = _add_entry(emb, entry, index, meta)
    print(f"[FailureHistory] Added success '{image_path}'. Total successes: {index.ntotal}")
    return index, meta


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------

def lookup_similar_failures(
    emb: np.ndarray,
    index,
    meta: list,
    top_k: int = 5,
    query_image_path: str | None = None,
) -> list[dict]:
    """ Search the failure pool for similar past failures.

    Args:
        emb: L2-normalised query embedding, shape (1, dim).
        index: Failure FAISS index.
        meta: Failure metadata list.
        top_k: Number of results to return.
        query_image_path: If provided, skip self-matches on filename.

    Returns list of metadata dicts with added 'similarity' key,
    ordered by descending cosine similarity.
    """
    import os
    if index is None or index.ntotal == 0:
        return []

    # Fetch extra candidates to absorb any self-match slot
    k = min(top_k + 1, index.ntotal)
    scores, indices = index.search(emb, k=k)

    results = []
    for i in range(k):
        idx = int(indices[0][i])
        score = float(scores[0][i])
        if idx < 0:
            continue
        entry = meta[idx]
        # Skip self-match
        if query_image_path and os.path.basename(entry.get("image_path", "")) == os.path.basename(query_image_path):
            continue
        results.append({**entry, "similarity": score})
        if len(results) == top_k:
            break

    return results


def lookup_contrastive_successes(
    emb: np.ndarray,
    index,
    meta: list,
    top_k: int = 5,
    query_image_path: str | None = None,
) -> list[dict]:
    """ Search the success pool for contrastive examples.

    Returns empty list if the success pool has fewer than
    SUCCESS_POOL_MIN entries (contrastive retrieval disabled).

    Args:
        emb: L2-normalised query embedding, shape (1, dim).
        index: Success FAISS index.
        meta: Success metadata list.
        top_k: Number of results to return.
        query_image_path: If provided, skip self-matches on filename.

    Returns list of metadata dicts with added 'similarity' key,
    ordered by descending cosine similarity.
    """
    import os
    pool_min = getattr(config, "SUCCESS_POOL_MIN", 20)

    if index is None or index.ntotal < pool_min:
        return []

    # Fetch extra candidates to absorb any self-match slot
    k = min(top_k + 1, index.ntotal)
    scores, indices = index.search(emb, k=k)

    results = []
    for i in range(k):
        idx = int(indices[0][i])
        score = float(scores[0][i])
        if idx < 0:
            continue
        entry = meta[idx]
        # Skip self-match
        if query_image_path and os.path.basename(entry.get("image_path", "")) == os.path.basename(query_image_path):
            continue
        results.append({**entry, "similarity": score})
        if len(results) == top_k:
            break

    return results