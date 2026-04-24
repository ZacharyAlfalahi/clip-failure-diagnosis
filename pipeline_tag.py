""" RAG Tagging Pipeline
========================
Processes images using the following decision order:

  1. Tag history store  — inherit from a previously tagged similar image.
  2. No history match   — defer to audit pipeline; no tagging attempted.

The tag pipeline only tags from history. If no history match is found,
the image is left for the audit pipeline to investigate and add to the
failure history, which future tag lookups will draw from.

Returns a list of record dicts. File I/O is handled by the coordinator.
"""

import pickle
import traceback
from datetime import datetime, timezone
from pathlib import Path

import config
from schemas import EventSummary, NeighbourInfo, TaggingResult
from stores.tag_history_store import (
    embed_image,
    load_history,
    lookup_history,
    add_to_history,
    save_history,
)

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


def _build_record(
    event_id: str,
    image_path: str,
    img_data: dict,
    result: TaggingResult | None,
    route: str,
) -> dict:
    features = _compute_features(img_data)

    if route == "history" and result is not None:
        tags = result.tags
        tag_proposal = None
        annotation_state = "auto_accepted"
    else:
        tags = []
        tag_proposal = None
        annotation_state = "human_review"

    return {
        "event_id": event_id,
        "image_path": image_path,
        "coco_image_id": img_data.get("coco_image_id", None),
        "features": features,
        "annotation_state": annotation_state,
        "tags": tags,
        "tag_proposal": tag_proposal,
        "retrieved_neighbours": [],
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
    history_index,
    history_meta: list,
) -> tuple[TaggingResult | None, str]:
    """ Tag one image from history only. Returns (result, route).

    Routes:
      'history'    — history match found above threshold; tags inherited.
      'no_history' — no match found; defer to audit pipeline.
    """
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
        return result, "history"

    return None, "no_history"


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_batch(
    images: list[Path] | None = None,
    model=None,
    faiss_index=None,
    data_dict: dict | None = None,
) -> dict:
    """ Run tag-history tagging across all images.

    faiss_index and data_dict are accepted for API compatibility with the
    coordinator (which loads them once and injects them into both pipelines)
    but are not used by this pipeline.
    """
    from indexing.faiss_clip_indexer import load_clip_model as _load_clip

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

    # Load metadata for feature computation only
    if data_dict is None:
        print(f"[Tag] Loading metadata from {METADATA_PATH}...")
        with open(METADATA_PATH, "rb") as f:
            data_dict = pickle.load(f)

    print("[Tag] Loading tag history...")
    history_index, history_meta = load_history()

    all_items = list(data_dict.values())
    path_to_meta = {str(Path(v.get("image_path", ""))): v for v in all_items}

    succeeded = failed = history_hits = no_history_hits = 0
    results = []

    for i, img_path in enumerate(images, start=1):
        path_str = str(img_path)
        event_id = _make_event_id(i - 1)
        print(f"\n[Tag {i}/{total}] {path_str}  ({event_id})")

        img_data = path_to_meta.get(str(Path(path_str)), {})
        if not img_data:
            print(f"  [WARN] No metadata found for {path_str}")

        try:
            result, route = tag_single_image(
                path_str, model, history_index, history_meta,
            )

            if route == "history":
                history_hits += 1
                print(f"  [HISTORY] cos_sim={result.history_cos_sim:.4f} {result.tags}")

                # Write back into history so the pool grows with confirmed tags
                emb = embed_image(path_str, model)
                history_index, history_meta = add_to_history(
                    emb, path_str,
                    result.tags, result.evidence_ids, result.summary,
                    history_index, history_meta,
                )
            else:
                no_history_hits += 1
                print(f"  [NO HISTORY] deferring to audit pipeline")

            results.append(_build_record(
                event_id=event_id,
                image_path=path_str,
                img_data=img_data,
                result=result,
                route=route,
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
        "no_history": no_history_hits,
    }

    print("\n=== Tag Batch Summary ===")
    for k, v in summary.items():
        print(f"  {k:<22}: {v}")

    return {"summary": summary, "results": results}