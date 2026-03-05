"""
Batch Image Tagging Pipeline
=============================
Processes an entire folder of images recursively using the following decision order:

  1. Tag history store  — inherit from a previously tagged similar image.
  2. High-similarity path (>= THRESHOLD) — send to LLM for tagging using
                                           retrieved neighbours as context.
  3. Low-similarity path (< THRESHOLD)  — store image + neighbour similarity
                                           scores only; no tagging performed.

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
from datetime import datetime, timezone
from pathlib import Path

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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _make_event_id(index: int) -> str:
    return f"evt_{index:04d}"


def _neighbour_features(img_data: dict) -> dict:
    """Extract a compact feature dict from a raw metadata entry."""
    return {
        "object_count":       img_data.get("detection_count", 0),
        "avg_object_area":    img_data.get("avg_object_area", None),
        "scene_density":      img_data.get("scene_density", None),
        "unique_categories":  img_data.get("unique_categories", []),
    }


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
        from PIL import Image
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


# ---------------------------------------------------------------------------
# Output record builder
# ---------------------------------------------------------------------------

def _build_record(
    event_id: str,
    image_path: str,
    img_data: dict,
    neighbours: list[NeighbourInfo],
    result: TaggingResult | None,
    route: str,
) -> dict:
    """
    Construct a single output record in the canonical JSON format.

    `result` is None when route == 'low_similarity' (no tagging performed).
    `agent_decision` is intentionally omitted — populated by a separate pipeline.
    """
    # --- features from the query image's own metadata (if available) -------
    features = {
        "object_count":      img_data.get("detection_count", 0),
        "avg_object_area":   img_data.get("avg_object_area", None),
        "scene_density":     img_data.get("scene_density", None),
        "unique_categories": img_data.get("unique_categories", []),
    }

    # --- neighbour summaries -----------------------------------------------
    retrieved_neighbours = [
        {
            "event_id":        _make_event_id(n.event.image_id) if n.event.image_id >= 0 else None,
            "similarity_score": round(float(n.similarity_score), 4),
            "features":        _neighbour_features(
                                   # pull full metadata for the neighbour if possible
                                   {"detection_count": getattr(n.event, "detection_count", 0),
                                    "avg_object_area": getattr(n.event, "avg_object_area", None),
                                    "scene_density":   getattr(n.event, "scene_density", None),
                                    "unique_categories": getattr(n.event, "unique_categories", [])}
                               ),
        }
        for n in neighbours
    ]

    # --- tag proposal (only populated when LLM or history ran) -------------
    if result is not None and result.tags:
        tag_proposal = {
            "proposed_tags":      result.tags,
            "evidence_event_ids": [
                _make_event_id(eid) if isinstance(eid, int) and eid >= 0 else eid
                for eid in (result.evidence_ids or [])
            ],
            "evidence_summary": result.summary,
            "confidence":       None,   # filled downstream by agent_decision
        }
        tags             = []           # confirmed tags remain empty until reviewed
        annotation_state = "pending_review"
    else:
        tag_proposal     = None
        tags             = []
        annotation_state = "human_review"

    # history hits are already confirmed — mark accordingly
    if route == "history":
        tags             = result.tags if result else []
        tag_proposal     = None
        annotation_state = "auto_tagged"

    return {
        "event_id":    event_id,
        "image_path":  image_path,
        # coco_image_id kept null unless your metadata provides it
        "coco_image_id": img_data.get("coco_image_id", None),
        "features":    features,
        "annotation_state": annotation_state,
        "tags":        tags,
        "tag_proposal": tag_proposal,
        "retrieved_neighbours": retrieved_neighbours,
        "provenance": {
            "created_at":   _now_iso(),
            "reviewed_by":  None,
            "reviewed_at":  None,
            "action":       None,
            "original_tags": None,
            "notes":        f"route={route}",
            "history_cos_sim": getattr(result, "history_cos_sim", None) if route == "history" else None,
            "history_source":  getattr(result, "history_image_path", None) if route == "history" else None,
        },
        # agent_decision is populated by a separate downstream pipeline
        "agent_decision": None,
    }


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
) -> tuple[TaggingResult | None, str, list[NeighbourInfo]]:
    """
    Tag one image.

    Returns (result, route, neighbours) where:
      - result    : TaggingResult or None (when route == 'low_similarity')
      - route     : 'history' | 'llm' | 'low_similarity'
      - neighbours: list of NeighbourInfo retrieved from FAISS
    """
    # 1. Embed (image-only)
    emb = embed_image(image_path, model)

    # 2. History check — unchanged
    history_match = lookup_history(emb, history_index, history_meta)
    if history_match is not None:
        cos_sim = history_match["cos_sim"]
        result = TaggingResult(
            tags=history_match["tags"],
            evidence_ids=history_match["evidence_ids"],
            summary=(
                f"Historical match (cos_sim={cos_sim:.4f}). "
                f"Tags inherited from '{history_match['image_path']}'."
            ),
        )
        # Attach cos_sim as extra metadata so convert.py can use it
        result.history_cos_sim = cos_sim
        result.history_image_path = history_match["image_path"]
        return result, "history", []

    # 3. FAISS neighbour retrieval
    _, retrieved_items, distances = retrieve_similar_images(
        image_path, model, faiss_index, data_dict, top_k=config.TOP_K
    )

    if not retrieved_items:
        raise RuntimeError(f"No similar images found for {image_path}")

    all_items  = list(data_dict.values())
    item_to_id = {id(v): k for k, v in enumerate(all_items)}

    neighbours = []
    for img_data, score in zip(retrieved_items, distances):
        image_id = item_to_id.get(id(img_data), -1)
        event    = EventSummary.from_image_data(image_id, img_data)
        neighbours.append(NeighbourInfo(event=event, similarity_score=float(score)))

    top_score = neighbours[0].similarity_score

    # 4. High-similarity → LLM tagging
    if top_score >= config.THRESHOLD:
        query_event = _build_query_event(image_path, retrieved_items, data_dict)
        result = _tag_with_llm(query_event, neighbours)
        return result, "llm", neighbours

    # 5. Low-similarity → store neighbours only, no tagging
    return None, "low_similarity", neighbours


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

    all_items = list(data_dict.values())

    # Counters
    succeeded = failed = history_hits = llm_hits = low_sim_hits = 0
    results   = []

    for i, img_path in enumerate(images, start=1):
        path_str = str(img_path)
        event_id = _make_event_id(i - 1)
        print(f"\n[{i}/{total}] {path_str}  ({event_id})")

        # Best-effort: find this image's own metadata entry
        img_data = next(
            (v for v in all_items if v.get("image_path") == path_str),
            {}
        )

        try:
            result, route, neighbours = tag_single_image(
                path_str, model, faiss_index, data_dict, history_index, history_meta
            )

            # Update history in memory for successfully tagged images
            if result is not None and result.tags:
                emb = embed_image(path_str, model)
                history_index, history_meta = add_to_history(
                    emb, path_str,
                    result.tags, result.evidence_ids, result.summary,
                    history_index, history_meta,
                )

            # Logging
            if route == "history":
                history_hits += 1
                print(f"  [HISTORY     ] {result.tags}")
            elif route == "llm":
                llm_hits += 1
                print(f"  [LLM         ] {result.tags}")
            else:
                low_sim_hits += 1
                top = neighbours[0].similarity_score if neighbours else 0.0
                print(f"  [LOW SIM     ] top_score={top:.4f} — stored neighbours only")

            record = _build_record(
                event_id=event_id,
                image_path=path_str,
                img_data=img_data,
                neighbours=neighbours,
                result=result,
                route=route,
            )
            results.append(record)
            succeeded += 1

        except Exception:
            print(f"  [ERROR] {traceback.format_exc()}")
            results.append({
                "event_id":   event_id,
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
        "total":           total,
        "succeeded":       succeeded,
        "failed":          failed,
        "history_hits":    history_hits,
        "llm_tagged":      llm_hits,
        "low_similarity":  low_sim_hits,
    }

    print("\n=== Batch Summary ===")
    for k, v in summary.items():
        print(f"  {k:<22}: {v}")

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
        print("(Only required for images above the similarity threshold.)\n")

    batch = run_batch()
    export_batch_result(batch)