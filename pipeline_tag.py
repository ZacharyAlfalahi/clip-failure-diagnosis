""" RAG Tagging Pipeline
========================
Processes images using the following decision order:

  1. Tag history store  — inherit from a previously tagged similar image.
  2. High-similarity path (>= THRESHOLD) — send to LLM for tagging using
                                           retrieved neighbours as context.
  3. Low-similarity path (< THRESHOLD)  — store neighbours only; no tagging.

Returns a list of record dicts. File I/O is handled by the coordinator.
"""

import pickle
import traceback
from datetime import datetime, timezone
from pathlib import Path

import config
from indexing.faiss_clip_indexer import load_faiss_index, load_clip_model
from indexing.retrieval import retrieve_similar_images
from schemas import AllowedTag, EventSummary, NeighbourInfo, TaggingResult
from stores.tag_history_store import (
    embed_image,
    load_history,
    lookup_history,
    add_to_history,
    save_history,
)
from tagging.rag_tagger import build_prompt, validate_llm_output
from inference.llm_client import generate as llm_generate

METADATA_PATH = "image_metadata.pkl"
IMAGE_EXTENSIONS = getattr(config, "IMAGE_EXTENSIONS", {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"})
IMAGE_FOLDER = getattr(config, "IMAGE_FOLDER", "images/")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _make_event_id(index: int) -> str:
    return f"evt_{index:04d}"


def _compute_features(img_data: dict) -> dict:
    detections = img_data.get("detections", [])
    object_count = len(detections)
    labels = [d.get("label", "") for d in detections]
    unique_cats = list(set(labels))

    areas = []
    for d in detections:
        bbox = d.get("bounding_box", [0, 0, 0, 0])
        if len(bbox) == 4:
            areas.append(bbox[2] * bbox[3])
    avg_area = sum(areas) / len(areas) if areas else 0.0

    return {
        "object_count": object_count,
        "avg_object_area": round(avg_area, 4),
        "scene_density": round(object_count * avg_area, 4),
        "unique_categories": unique_cats,
    }


def _build_query_event(query_image_path: str, img_data: dict | None) -> EventSummary:
    if img_data:
        return EventSummary.from_image_data(-1, img_data)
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


def _tag_with_llm(query_event: EventSummary, neighbours: list, max_retries: int = 3) -> TaggingResult:
    valid_neighbour_ids = {n.event.image_id for n in neighbours}
    base_prompt = build_prompt(query_event, neighbours)
    allowed = ", ".join(AllowedTag.values())
    model = config.LLM_MODEL_NAME

    last_error = None
    prompt = base_prompt
    for attempt in range(1, max_retries + 1):
        raw_response = llm_generate(
            prompt=prompt,
            model=model,
            temperature=0.05 * attempt,
        )
        try:
            return validate_llm_output(raw_response, valid_neighbour_ids)
        except ValueError as e:
            last_error = e
            print(f"  Validation failed (attempt {attempt}/{max_retries}): {e}")
            # Reinforce vocabulary constraint on each retry
            prompt = (
                f"{base_prompt}\n\n"
                f"IMPORTANT: the previous response was rejected with: {e}. "
                f"The ONLY valid tags are: {allowed}. Do NOT invent new tags."
            )

    raise RuntimeError(
        f"LLM output failed validation after {max_retries} attempts. Last error: {last_error}"
    )


def _build_record(
    event_id: str,
    image_path: str,
    img_data: dict,
    neighbours: list[NeighbourInfo],
    result: TaggingResult | None,
    route: str,
    data_dict: dict | None = None,
) -> dict:
    features = _compute_features(img_data)

    all_items = list((data_dict or {}).values())
    retrieved_neighbours = []
    for n in neighbours:
        n_img_data = {}
        if n.event.image_id >= 0 and n.event.image_id < len(all_items):
            n_img_data = all_items[n.event.image_id]
        retrieved_neighbours.append({
            "event_id": _make_event_id(n.event.image_id) if n.event.image_id >= 0 else None,
            "similarity_score": round(float(n.similarity_score), 4),
            "features": _compute_features(n_img_data),
            "coco_image_id": n_img_data.get("coco_image_id"),
        })

    if result is not None and result.tags:
        tag_proposal = {
            "proposed_tags": result.tags,
            "evidence_event_ids": [
                _make_event_id(eid) if isinstance(eid, int) and eid >= 0 else eid
                for eid in (result.evidence_ids or [])
            ],
            "evidence_summary": result.summary,
            "confidence": round(float(neighbours[0].similarity_score), 4) if neighbours else 0.0,
        }
        tags = []
        annotation_state = "pending"
    else:
        tag_proposal = None
        tags = []
        annotation_state = "human_review"

    if route == "history":
        tags = result.tags if result else []
        tag_proposal = None
        annotation_state = "auto_accepted"

    return {
        "event_id": event_id,
        "image_path": image_path,
        "coco_image_id": img_data.get("coco_image_id", None),
        "features": features,
        "annotation_state": annotation_state,
        "tags": tags,
        "tag_proposal": tag_proposal,
        "retrieved_neighbours": retrieved_neighbours,
        "provenance": {
            "created_at": _now_iso(),
            "reviewed_by": None,
            "reviewed_at": None,
            "action": None,
            "original_tags": None,
            "notes": f"route={route}",
            "history_cos_sim": getattr(result, "history_cos_sim", None) if route == "history" else None,
            "history_source": getattr(result, "history_image_path", None) if route == "history" else None,
        },
        "agent_decision": None,
    }


# ---------------------------------------------------------------------------
# Single image
# ---------------------------------------------------------------------------

def tag_single_image(
    image_path: str,
    model,
    faiss_index,
    data_dict: dict,
    history_index,
    history_meta: list,
    img_data: dict | None = None,
) -> tuple[TaggingResult | None, str, list[NeighbourInfo]]:
    """ Tag one image. Returns (result, route, neighbours)."""
    emb = embed_image(image_path, model)

    history_match = lookup_history(emb, history_index, history_meta, query_image_path=image_path)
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
        result.history_cos_sim = cos_sim
        result.history_image_path = history_match["image_path"]
        return result, "history", []

    _, retrieved_items, distances = retrieve_similar_images(
        image_path, model, faiss_index, data_dict, top_k=config.TOP_K
    )

    if not retrieved_items:
        raise RuntimeError(f"No similar images found for {image_path}")

    all_items = list(data_dict.values())
    item_to_id = {id(v): k for k, v in enumerate(all_items)}

    neighbours = []
    for n_data, score in zip(retrieved_items, distances):
        image_id = item_to_id.get(id(n_data), -1)
        event = EventSummary.from_image_data(image_id, n_data)
        neighbours.append(NeighbourInfo(event=event, similarity_score=float(score)))

    top_score = neighbours[0].similarity_score

    if top_score >= config.THRESHOLD:
        query_event = _build_query_event(image_path, img_data)
        result = _tag_with_llm(query_event, neighbours)
        return result, "llm", neighbours

    return None, "low_similarity", neighbours


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_batch(
    images: list[Path] | None = None,
    model=None,
    faiss_index=None,
    data_dict: dict | None = None,
) -> dict:
    """ Run RAG tagging across all images. Loads its own artefacts when not injected."""
    from indexing.faiss_clip_indexer import load_clip_model as _load_clip, load_faiss_index as _load_faiss

    if images is None:
        root = Path(IMAGE_FOLDER)
        if not root.exists():
            raise FileNotFoundError(f"Image folder not found: {IMAGE_FOLDER}")
        all_paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        query_size = getattr(config, "QUERY_SIZE", len(all_paths))
        images = all_paths[:query_size]

    total = len(images)
    print(f"\n[Tag] Found {total} image(s) (QUERY_SIZE={getattr(config, 'QUERY_SIZE', total)})")

    if total == 0:
        return {"summary": {}, "results": []}

    if model is None:
        print("[Tag] Loading CLIP model...")
        model = _load_clip()
    if faiss_index is None:
        print("[Tag] Loading FAISS index...")
        faiss_index, _ = _load_faiss(config.INDEX_PATH)
    if data_dict is None:
        print(f"[Tag] Loading metadata from {METADATA_PATH}...")
        with open(METADATA_PATH, "rb") as f:
            data_dict = pickle.load(f)

    print("[Tag] Loading tag history...")
    history_index, history_meta = load_history()

    all_items = list(data_dict.values())
    path_to_meta = {v.get("image_path", ""): v for v in all_items}

    succeeded = failed = history_hits = llm_hits = low_sim_hits = 0
    results = []

    for i, img_path in enumerate(images, start=1):
        path_str = str(img_path)
        event_id = _make_event_id(i - 1)
        print(f"\n[Tag {i}/{total}] {path_str}  ({event_id})")

        img_data = path_to_meta.get(path_str, {})

        try:
            result, route, neighbours = tag_single_image(
                path_str, model, faiss_index, data_dict, history_index, history_meta,
                img_data=img_data,
            )

            if result is not None and result.tags:
                emb = embed_image(path_str, model)
                history_index, history_meta = add_to_history(
                    emb, path_str,
                    result.tags, result.evidence_ids, result.summary,
                    history_index, history_meta,
                )

            top = neighbours[0].similarity_score if neighbours else 0.0
            if route == "history":
                history_hits += 1
                print(f"  [HISTORY] {result.tags}")
            elif route == "llm":
                llm_hits += 1
                print(f"  [LLM] top_score={top:.4f} {result.tags}")
            else:
                low_sim_hits += 1
                print(f"  [LOW SIM] top_score={top:.4f}")

            results.append(_build_record(
                event_id=event_id,
                image_path=path_str,
                img_data=img_data,
                neighbours=neighbours,
                result=result,
                route=route,
                data_dict=data_dict,
            ))
            succeeded += 1

        except Exception:
            print(f"  [ERROR] {traceback.format_exc()}")
            results.append({
                "event_id": event_id,
                "image_path": path_str,
                "status": "error",
                "error": traceback.format_exc(),
            })
            failed += 1

    if history_index is not None:
        print(f"\n[Tag] Saving history store ({history_index.ntotal} total entries)...")
        save_history(history_index, history_meta)

    summary = {
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "history_hits": history_hits,
        "llm_tagged": llm_hits,
        "low_similarity": low_sim_hits,
    }

    print("\n=== Tag Batch Summary ===")
    for k, v in summary.items():
        print(f"  {k:<22}: {v}")

    return {"summary": summary, "results": results}
