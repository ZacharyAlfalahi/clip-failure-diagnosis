"""
Batch Image Tagging Pipeline
=============================
Processes an entire folder of images recursively using the same decision
order as pipeline.py:
  1. Tag history store  — inherit from a previously tagged similar image.
  2. Fast path          — inherit from FAISS neighbour labels.
  3. LLM RAG path       — full LLM tagging.

All heavy artefacts (CLIP model, FAISS index, metadata, history store) are
loaded once before the loop. The history store is saved once at the end.

Configuration (add to config.py)
---------------------------------
    IMAGE_FOLDER      = "images/"
    BATCH_OUTPUT_PATH = "batch_results.json"
    IMAGE_EXTENSIONS  = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

Run with:
    python batch_pipeline.py
"""

import json
import pickle
import traceback
from pathlib import Path
from PIL import Image

import config
import llm_client
from faiss_clip_indexer import load_faiss_index, load_clip_model
from schemas import AllowedTag, EventSummary, NeighbourInfo, TaggingResult
from retrieval import retrieve_similar_images
from tag_history_store import (
    embed_image,
    load_history,
    lookup_history,
    add_to_history,
    save_history,
)
from rag_tagger import build_prompt, validate_llm_output

METADATA_PATH     = "image_metadata.pkl"
IMAGE_EXTENSIONS  = getattr(config, "IMAGE_EXTENSIONS", {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"})
IMAGE_FOLDER      = getattr(config, "IMAGE_FOLDER",      "images/")
BATCH_OUTPUT_PATH = getattr(config, "BATCH_OUTPUT_PATH", "batch_results.json")

# helper methods from an earlier version of the pipeline script 

def _tags_from_neighbour(neighbour: NeighbourInfo) -> TaggingResult:
    """
    Reuse tags from the nearest neighbour.
    Returns an empty tag list if none are stored (caller falls back to LLM).
    """
    event = neighbour.event
    print(event)
    existing_tags = getattr(event, "tags", []) or []
    allowed = set(AllowedTag.values())
    valid_tags = [t for t in existing_tags if t in allowed]

    return TaggingResult(
        tags=valid_tags,
        evidence_ids=[event.image_id],
        summary=(
            f"Near-duplicate detected (similarity={neighbour.similarity_score:.4f} "
            f">= {config.THRESHOLD}). Labels inherited from image ID {event.image_id}."
        ),
    )


def _tag_with_llm(
    query_event: EventSummary,
    neighbours: list,
    max_retries: int = 2,
) -> TaggingResult:
    """Call the LLM tagging pipeline with retries."""
    valid_neighbour_ids = {n.event.image_id for n in neighbours}
    prompt = build_prompt(query_event, neighbours)

    last_error = None
    for attempt in range(1, max_retries + 1):
        raw_response = llm_client.generate(
            prompt=prompt,
            model=config.LLM_MODEL_NAME,
            temperature=0.1 * attempt,
        )
        try:
            return validate_llm_output(raw_response, valid_neighbour_ids)
        except ValueError as e:
            last_error = e
            print(f"  Validation failed (attempt {attempt}/{max_retries}): {e}")

    raise RuntimeError(
        f"LLM output failed validation after {max_retries} attempts. "
        f"Last error: {last_error}"
    )


def _build_query_event(
    query_image_path: str,
    retrieved_items: list,
    data_dict: dict,
) -> EventSummary:
    """Return an EventSummary for the query image."""
    all_items = list(data_dict.values())

    for img_data in retrieved_items:
        if img_data.get("image_path") == query_image_path:
            image_id = all_items.index(img_data) if img_data in all_items else -1
            return EventSummary.from_image_data(image_id, img_data)

    # External image not in the dataset — build a minimal EventSummary
    try:
        img = Image.open(query_image_path)
        w, h = img.size
    except Exception:
        w, h = 0, 0

    return EventSummary(
        image_id=-1,
        image_path=query_image_path,
        captions=[],
        detected_objects=[],
        detection_count=0,
        width=w,
        height=h,
    )

# ---------------------------------------------------------------------------
# Image discovery
# ---------------------------------------------------------------------------

def discover_images(folder: str, extensions: set) -> list[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )


# ---------------------------------------------------------------------------
# Single image — uses injected artefacts
# ---------------------------------------------------------------------------

def tag_single_image(
    image_path: str,
    model,
    faiss_index,
    data_dict: dict,
    history_index,
    history_meta: list,
) -> tuple[TaggingResult, str]:
    """
    Tag one image. Returns (result, path_label) where path_label is one of:
    'history', 'fast_path', 'llm'.
    """
    # 1. Embed (image-only)
    emb = embed_image(image_path, model)

    # 2. History check
    history_match = lookup_history(emb, history_index, history_meta)
    if history_match is not None:
        return TaggingResult(
            tags=history_match["tags"],
            evidence_ids=history_match["evidence_ids"],
            summary=(
                f"Historical match (cos_sim={history_match['cos_sim']:.4f}). "
                f"Tags inherited from '{history_match['image_path']}'."
            ),
        ), "history"

    # 3. FAISS neighbour retrieval
    _, retrieved_items, distances = retrieve_similar_images(
        image_path, model, faiss_index, data_dict, top_k=config.TOP_K
    )

    if not retrieved_items:
        raise RuntimeError(f"No similar images found for {image_path}")

    all_items  = list(data_dict.values())
    item_to_id = {id(v): k for k, v in enumerate(all_items)}
    query_event = _build_query_event(image_path, retrieved_items, data_dict)

    neighbours = []
    for img_data, score in zip(retrieved_items, distances):
        image_id = item_to_id.get(id(img_data), -1)
        event    = EventSummary.from_image_data(image_id, img_data)
        neighbours.append(NeighbourInfo(event=event, similarity_score=float(score)))

    top_score = neighbours[0].similarity_score

    # 4. Fast path
    if top_score >= config.THRESHOLD:
        candidate = _tags_from_neighbour(neighbours[0])
        if candidate.tags:
            return candidate, "fast_path"

    # 5. LLM path
    return _tag_with_llm(query_event, neighbours), "llm"


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_batch() -> dict:
    images = discover_images(IMAGE_FOLDER, IMAGE_EXTENSIONS)
    total  = len(images)

    print(f"\n[Batch] Found {total} image(s) in '{IMAGE_FOLDER}'")
    print(f"[Batch] History threshold  : {config.TAG_HISTORY_THRESHOLD}")
    print(f"[Batch] Neighbour threshold: {config.THRESHOLD}")
    print(f"[Batch] Output             : {BATCH_OUTPUT_PATH}\n")

    if total == 0:
        print("[Batch] Nothing to do.")
        return {"summary": {}, "results": []}

    # Load everything once
    print("[Batch] Loading CLIP model...")
    model = load_clip_model()

    print("[Batch] Loading FAISS index...")
    faiss_index, _ = load_faiss_index(config.INDEX_PATH)

    print(f"[Batch] Loading metadata from {METADATA_PATH}...")
    with open(METADATA_PATH, "rb") as f:
        data_dict = pickle.load(f)

    print("[Batch] Loading tag history...")
    history_index, history_meta = load_history()

    # Counters
    succeeded = failed = history_hits = fast_path_hits = llm_hits = 0
    results   = []

    for i, img_path in enumerate(images, start=1):
        path_str = str(img_path)
        print(f"\n[{i}/{total}] {path_str}")

        try:
            result, route = tag_single_image(
                path_str, model, faiss_index, data_dict, history_index, history_meta
            )

            # Update history in memory (save once at the end)
            if result.tags:
                emb = embed_image(path_str, model)
                history_index, history_meta = add_to_history(
                    emb, path_str,
                    result.tags, result.evidence_ids, result.summary,
                    history_index, history_meta,
                )

            if route == "history":
                history_hits += 1
                print(f"  [HISTORY  ] {result.tags}")
            elif route == "fast_path":
                fast_path_hits += 1
                print(f"  [FAST PATH] {result.tags}")
            else:
                llm_hits += 1
                print(f"  [LLM      ] {result.tags}")

            results.append({
                "image_path":  path_str,
                "status":      "ok",
                "route":       route,
                "tags":        result.tags,
                "evidence_ids": result.evidence_ids,
                "summary":     result.summary,
            })
            succeeded += 1

        except Exception:
            print(f"  [ERROR] {traceback.format_exc()}")
            results.append({
                "image_path": path_str,
                "status":     "error",
                "error":      traceback.format_exc(),
            })
            failed += 1

    # Save history once after the whole batch
    if history_index is not None:
        print(f"\n[Batch] Saving history store ({history_index.ntotal} total entries)...")
        save_history(history_index, history_meta)

    summary = {
        "total":        total,
        "succeeded":    succeeded,
        "failed":       failed,
        "history_hits": history_hits,
        "fast_path":    fast_path_hits,
        "llm_path":     llm_hits,
    }

    print("\n=== Batch Summary ===")
    for k, v in summary.items():
        print(f"  {k:<20}: {v}")

    return {"summary": summary, "results": results}


# ---------------------------------------------------------------------------
# Export + entry point
# ---------------------------------------------------------------------------

def export_batch_result(batch: dict) -> None:
    with open(BATCH_OUTPUT_PATH, "w") as f:
        json.dump(batch, f, indent=2)
    print(f"\n[Batch] Results written to '{BATCH_OUTPUT_PATH}'")


if __name__ == "__main__":
    if not llm_client.check_model_available(config.LLM_MODEL_NAME):
        print("WARNING: Ollama is not reachable at localhost:11434.")
        print("(Only required for images that miss both history and fast-path.)\n")

    batch = run_batch()
    export_batch_result(batch)