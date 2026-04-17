"""
Image Similarity Search Engine using CLIP + FAISS

Supports:
- Text-to-Image search
- Image-to-Image search

Phase 2 extension: dual failure/success audit indexes with contrastive retrieval.
The existing index is never modified — two new indexes are added alongside it.
"""

import os
import glob
import pickle
import faiss
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

import config


# Limit FAISS to one thread
faiss.omp_set_num_threads(1)


# -----------------------------
# CONFIG
# -----------------------------
index_path = config.INDEX_PATH     # where FAISS index will be saved
top_k = config.TOP_K


# -----------------------------
# Load CLIP Model
# -----------------------------
def load_clip_model():
    print("Loading CLIP model")
    model = SentenceTransformer(config.MODEL_NAME)
    return model



def generate_clip_embeddings(data_dict, model, alpha=0.7):

    """
    Generate multimodal embeddings (image + text) for a set of images.
    Each embedding is a weighted combination of the image and its first caption.

    Parameters:
    data_dict : dict
        Dictionary generated using the coco_downloader.py script 
    model : object
        CLIP-like model with an encode method for images (PIL.Image) and text (str).
    alpha : float, optional (default=0.7)
        Weight for the image embedding. Text embedding weight is (1 - alpha).

    Returns:
    embeddings : np.ndarray
        Array of combined embeddings for all successfully processed images.
    valid_image_paths : list of str
        List of image paths corresponding to generated embeddings.
    """

    print("Generating multimodal (image + text) embeddings...")

    embeddings = []
    valid_image_paths = []

    for item in data_dict.values():
        try:
            image = Image.open(item['image_path']).convert("RGB")
            caption_list = item.get('captions', [])
            if not caption_list:
                print(f"No captions for {item['image_path']}, skipping.")
                continue
            caption = caption_list[0]  # use the first caption

            # Generate embeddings
            image_embedding = model.encode(image)
            text_embedding = model.encode(caption)

            # Weighted fusion
            combined_embedding = alpha * image_embedding + (1 - alpha) * text_embedding

            embeddings.append(combined_embedding)
            valid_image_paths.append(item['image_path'])

        except Exception as e:
            print(f"Error processing {item['image_path']}: {e}")

    return np.array(embeddings), valid_image_paths


# -----------------------------
# Create FAISS Index
# -----------------------------
def create_faiss_index(data_dict, embeddings, output_path):
    """
    Create a FAISS index for embeddings and save it along with image paths.

    Parameters:
    data_dict : dict
        Original data dictionary. Keys are IDs; each value has 'image_path'.
    embeddings : np.ndarray
        Array of embeddings corresponding to the images.
    output_path : str
        File path to save the FAISS index.

    Returns:
    index : faiss.IndexIDMap
        FAISS index object with normalized embeddings.
    """
    print("Creating FAISS index")

    embeddings = np.array(embeddings, dtype=np.float32)
    dimension = embeddings.shape[1]

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)

    # Create index
    index = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIDMap(index)

    ids = np.arange(len(embeddings))
    index.add_with_ids(embeddings, ids)

    # Save index
    faiss.write_index(index, output_path)

    # Save corresponding image paths
    with open(output_path + ".paths", "w") as f:
        for item in data_dict.values():
            f.write(item['image_path'] + "\n")

    print(f"Index saved to {output_path}")
    return index


# -----------------------------
# Load FAISS Index
# -----------------------------
def load_faiss_index(index_path):
    """
    Load a FAISS index and its associated image paths from disk.

    Parameters:
    index_path : str
        File path to the saved FAISS index (without the '.paths' extension).

    Returns:
    index : faiss.Index
        The loaded FAISS index.
    image_paths : list of str
        List of image file paths corresponding to the embeddings in the index.
    """
    print("Loading FAISS index")

    index = faiss.read_index(index_path)

    with open(index_path + ".paths", "r") as f:
        image_paths = [line.strip() for line in f]

    return index, image_paths

# =============================================================================
# Phase 2: Dual Audit Indexes — failure_index and success_index
# =============================================================================
#
# Each entry stores a normalised CLIP embedding alongside a metadata payload:
#   image_id              : str   — original image identifier
#   failure_modes         : list  — list of FailureMode tag strings
#   model_signals         : dict  — ModelSignals.to_dict()
#   scene_consistency_score: float
#   confirmed             : bool  — True once a human has reviewed the entry
#   schema_version        : str   — always config.AUDIT_SCHEMA_VERSION
#
# Metadata is persisted as a parallel pickle file at <index_path>.meta
# so the pattern mirrors the existing .paths sidecar file.
# =============================================================================

def create_audit_index(dimension: int) -> "faiss.IndexIDMap":
    """
    Create an empty FAISS IndexFlatIP (cosine similarity) wrapped in IndexIDMap.

    Parameters
    ----------
    dimension : int
        Embedding dimensionality (must match the CLIP model output).

    Returns
    -------
    faiss.IndexIDMap
        Empty, ready to receive normalised embeddings.
    """
    inner = faiss.IndexFlatIP(dimension)
    return faiss.IndexIDMap(inner)


def add_to_audit_index(
    index: "faiss.IndexIDMap",
    metadata_store: list,
    embedding: np.ndarray,
    payload: dict,
) -> None:
    """
    Add one entry to an audit index.

    The entry ID is assigned as the current total count so IDs stay contiguous
    and can be used directly to index into ``metadata_store``.

    Parameters
    ----------
    index : faiss.IndexIDMap
        The failure or success index to update (mutated in place).
    metadata_store : list
        Parallel list of metadata dicts (mutated in place).
    embedding : np.ndarray
        Raw CLIP embedding — will be L2-normalised here before insertion.
    payload : dict
        Must contain: image_id, failure_modes, model_signals,
        scene_consistency_score, confirmed, schema_version.
    """
    entry_id = index.ntotal
    vec = np.array(embedding, dtype=np.float32).reshape(1, -1)
    faiss.normalize_L2(vec)
    index.add_with_ids(vec, np.array([entry_id], dtype=np.int64))
    metadata_store.append(payload)


def save_audit_index(
    index: "faiss.IndexIDMap",
    metadata_store: list,
    index_path: str,
) -> None:
    """
    Persist an audit index and its metadata store to disk.

    Writes two files:
      - ``index_path``       : the FAISS binary index
      - ``index_path.meta``  : the metadata list pickled

    Parameters
    ----------
    index : faiss.IndexIDMap
    metadata_store : list
    index_path : str
    """
    faiss.write_index(index, index_path)
    with open(index_path + ".meta", "wb") as f:
        pickle.dump(metadata_store, f)
    print(f"Audit index saved: {index_path} ({index.ntotal} entries)")


def load_audit_index(index_path: str) -> "tuple[faiss.IndexIDMap, list]":
    """
    Load an audit index and its metadata store from disk.

    If the index file does not exist, returns an empty index (dimension read
    from config) and an empty metadata list so callers can use the index
    immediately without a separate initialisation step.

    Parameters
    ----------
    index_path : str

    Returns
    -------
    (faiss.IndexIDMap, list)
        The loaded (or freshly created) index and its metadata list.
    """
    if not os.path.exists(index_path):
        # Determine dimension from the CLIP model name — ViT-B/32 → 512
        _dim_map = {"clip-ViT-B-32": 512, "clip-ViT-L-14": 768}
        dim = _dim_map.get(config.MODEL_NAME, 512)
        print(f"Audit index not found at {index_path} — starting empty (dim={dim})")
        return create_audit_index(dim), []

    index = faiss.read_index(index_path)
    meta_path = index_path + ".meta"
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            metadata_store = pickle.load(f)
    else:
        metadata_store = []
    print(f"Audit index loaded: {index_path} ({index.ntotal} entries)")
    return index, metadata_store


def contrastive_retrieval(
    query_embedding: np.ndarray,
    failure_index: "faiss.IndexIDMap",
    failure_meta: list,
    success_index: "faiss.IndexIDMap",
    success_meta: list,
    k: int = None,
) -> dict:
    """
    Retrieve the top-k most similar entries from both audit indexes independently.

    This is the sole retrieval interface used by the Phase 2 RAG tagger.

    Parameters
    ----------
    query_embedding : np.ndarray
        Raw CLIP embedding for the query image (will be normalised here).
    failure_index : faiss.IndexIDMap
    failure_meta : list
    success_index : faiss.IndexIDMap
    success_meta : list
    k : int, optional
        Number of neighbors from each index. Defaults to config.CONTRASTIVE_K.

    Returns
    -------
    dict with keys:
        "failure_neighbors" : list of dicts, each containing
                              {"entry_id", "similarity", "metadata"}
        "success_neighbors" : list of dicts, each containing
                              {"entry_id", "similarity", "metadata"}
    """
    if k is None:
        k = config.CONTRASTIVE_K

    vec = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
    faiss.normalize_L2(vec)

    def _query(index, meta_store):
        if index.ntotal == 0:
            return []
        actual_k = min(k, index.ntotal)
        distances, indices = index.search(vec, actual_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            results.append({
                "entry_id":  int(idx),
                "similarity": float(dist),
                "metadata":  meta_store[idx] if idx < len(meta_store) else {},
            })
        return results

    return {
        "failure_neighbors": _query(failure_index, failure_meta),
        "success_neighbors": _query(success_index, success_meta),
    }


# =============================================================================
# MAIN PIPELINE
# =============================================================================
if __name__ == "__main__":
    # Load whichever dataset was configured — objectnet or coco.
    # Both loaders write image_metadata.pkl in the same format, so the
    # indexer does not need to know which one was used.
    METADATA_PATH = "image_metadata.pkl"

    if not os.path.exists(METADATA_PATH):
        print(f"[Indexer] {METADATA_PATH} not found — running the configured loader first.")
        if config.DATASET == "objectnet":
            import objectnet_loader
            data_dict, _ = objectnet_loader.extract_data()
        else:
            import coco_downloader
            data_dict, _ = coco_downloader.extract_data()
        with open(METADATA_PATH, "wb") as _f:
            pickle.dump(data_dict, _f)
        print(f"[Indexer] Saved {len(data_dict)} records to {METADATA_PATH}")
    else:
        print(f"[Indexer] Loading existing {METADATA_PATH}")
        with open(METADATA_PATH, "rb") as _f:
            data_dict = pickle.load(_f)
        print(f"[Indexer] Loaded {len(data_dict)} records")

    model = load_clip_model()
    embeddings, image_paths = generate_clip_embeddings(data_dict, model)
    index = create_faiss_index(data_dict, embeddings, index_path)
