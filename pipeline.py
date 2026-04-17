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
from faiss_clip_indexer import (
    load_faiss_index,
    load_clip_model,
    load_audit_index,
    contrastive_retrieval,
)
from model_runner import run_model_signals
from rag_tagger import build_prompt, tag_image_audit, validate_llm_output
from schemas import AllowedTag, EventSummary, NeighbourInfo, TaggingResult
from retrieval import retrieve_similar_images
from tag_history_store import (
    embed_image,
    load_history,
    lookup_history,
    add_to_history,
    save_history,
)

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


def _compute_features(img_data: dict) -> dict:
    """ Compute features from raw metadata (detections list + metadata)."""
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
        "object_count":      object_count,
        "avg_object_area":   round(avg_area, 4),
        "scene_density":     round(object_count * avg_area, 4),
        "unique_categories": unique_cats,
    }


def _build_query_event(
    query_image_path: str,
    img_data: dict | None,
) -> EventSummary:
    """ Return an EventSummary for the query image from its own metadata."""
    if img_data:
        return EventSummary.from_image_data(-1, img_data)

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
    data_dict: dict | None = None,
) -> dict:
    """
    Construct a single output record in the canonical JSON format.

    `result` is None when route == 'low_similarity' (no tagging performed).
    `agent_decision` is intentionally omitted — populated by a separate pipeline.
    """
    # --- features from the query image's own metadata (if available) -------
    features = _compute_features(img_data)

    # --- neighbour summaries -----------------------------------------------
    all_items = list((data_dict or {}).values())
    retrieved_neighbours = []
    for n in neighbours:
        # Look up full metadata for the neighbour to get bounding boxes
        n_img_data = {}
        if n.event.image_id >= 0 and n.event.image_id < len(all_items):
            n_img_data = all_items[n.event.image_id]
        retrieved_neighbours.append({
            "event_id":         _make_event_id(n.event.image_id) if n.event.image_id >= 0 else None,
            "similarity_score": round(float(n.similarity_score), 4),
            "features":         _compute_features(n_img_data),
            "coco_image_id":    n_img_data.get("coco_image_id"),
        })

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
# Phase 3: Failure candidate helpers
# ---------------------------------------------------------------------------

def _compute_severity(signals) -> str:
    """
    Classify the severity of a failure candidate from its ModelSignals.

    Rules (evaluated top-to-bottom; first match wins):
      critical   — >= SEVERITY_CRITICAL_MIN_FLAGS individual failure flags set,
                   OR scene_consistency_score == SEVERITY_CRITICAL_SCORE (0.0)
      moderate   — exactly 1 failure flag set,
                   OR scene_consistency_score == SEVERITY_MODERATE_SCORE (0.33)
      borderline — no failure flags but scene_consistency_score == SEVERITY_BORDERLINE_SCORE (0.67)

    All thresholds are read from config.
    """
    flag_count = sum([
        bool(signals.zero_shot_fail),
        bool(signals.no_mask_fail),
        bool(signals.low_detection_confidence),
    ])
    score = signals.scene_consistency_score

    if flag_count >= config.SEVERITY_CRITICAL_MIN_FLAGS or score == config.SEVERITY_CRITICAL_SCORE:
        return "critical"
    if flag_count == 1 or score == config.SEVERITY_MODERATE_SCORE:
        return "moderate"
    return "borderline"


def _run_audit_path(
    signals_dict: dict,
    model,
    failure_index,
    failure_meta: list,
    success_index,
    success_meta: list,
) -> dict:
    """
    Run contrastive retrieval and the audit RAG tagger for a failure candidate.

    Uses the image's CLIP embedding stored in model_signals (not re-computed here
    because model_runner already produced it) — falls back to a zero vector when
    the embedding is unavailable (e.g. stub mode).

    Returns a dict ready to be stored under the record's 'failure_audit' key.
    """
    import numpy as np

    # Retrieve from both audit indexes using the CLIP image embedding.
    # In stub mode there is no real embedding; we use a zero vector so the
    # retrieval still runs without crashing (scores will be near-zero).
    raw_emb = signals_dict.get("_clip_image_embedding")
    if raw_emb is not None:
        query_emb = np.array(raw_emb, dtype=np.float32)
    else:
        dim = 512  # ViT-B/32 default
        query_emb = np.zeros(dim, dtype=np.float32)

    neighbors = contrastive_retrieval(
        query_emb,
        failure_index, failure_meta,
        success_index, success_meta,
    )

    audit_result = tag_image_audit(
        model_signals=signals_dict,
        failure_neighbors=neighbors["failure_neighbors"],
        success_neighbors=neighbors["success_neighbors"],
    )

    return {
        "failure_neighbors": neighbors["failure_neighbors"],
        "success_neighbors": neighbors["success_neighbors"],
        "audit_result": audit_result.to_dict(),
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
    img_data: dict | None = None,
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

    # 2. History check — skip self-matches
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
    for n_data, score in zip(retrieved_items, distances):
        image_id = item_to_id.get(id(n_data), -1)
        event    = EventSummary.from_image_data(image_id, n_data)
        neighbours.append(NeighbourInfo(event=event, similarity_score=float(score)))

    top_score = neighbours[0].similarity_score

    # 4. High-similarity → LLM tagging
    if top_score >= config.THRESHOLD:
        query_event = _build_query_event(image_path, img_data)
        result = _tag_with_llm(query_event, neighbours)
        return result, "llm", neighbours

    # 5. Low-similarity → store neighbours only, no tagging
    return None, "low_similarity", neighbours


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_batch() -> dict:
    images = discover_images(IMAGE_FOLDER, IMAGE_EXTENSIONS)
    query_size = getattr(config, "QUERY_SIZE", len(images))
    images = images[:query_size]
    total  = len(images)

    print(f"\n[Batch] Found {total} image(s) to process (QUERY_SIZE={query_size})")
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

    # Phase 3: load failure/success audit indexes (start empty if not yet built)
    print("[Batch] Loading audit indexes...")
    failure_index, failure_meta = load_audit_index(config.FAILURE_INDEX_PATH)
    success_index, success_meta = load_audit_index(config.SUCCESS_INDEX_PATH)

    all_items = list(data_dict.values())

    # Pre-index metadata by image path for O(1) lookups
    path_to_meta = {v.get("image_path", ""): v for v in all_items}

    # Counters
    succeeded = failed = history_hits = llm_hits = low_sim_hits = 0
    failure_candidates = 0
    results = []

    for i, img_path in enumerate(images, start=1):
        path_str = str(img_path)
        event_id = _make_event_id(i - 1)
        print(f"\n[{i}/{total}] {path_str}  ({event_id})")

        # Best-effort: find this image's own metadata entry
        img_data = path_to_meta.get(path_str, {})

        try:
            # ------------------------------------------------------------------
            # Phase 3 — Step 0: model signal extraction & failure candidate check
            # This runs first, before any existing routing logic.
            # ------------------------------------------------------------------
            signals = run_model_signals(path_str)
            signals_dict = signals.to_dict()
            is_candidate = signals.is_failure_candidate

            if is_candidate:
                # ---- Failure auditing path ----
                failure_candidates += 1
                severity = _compute_severity(signals)
                print(f"  [FAILURE CANDIDATE] severity={severity}  "
                      f"score={signals.scene_consistency_score}")

                audit_fields = _run_audit_path(
                    signals_dict,
                    model,
                    failure_index, failure_meta,
                    success_index, success_meta,
                )

                # Build a standard record shell (no tag_proposal for audit path)
                record = _build_record(
                    event_id=event_id,
                    image_path=path_str,
                    img_data=img_data,
                    neighbours=[],          # no standard neighbours on this path
                    result=None,
                    route="failure_audit",
                    data_dict=data_dict,
                )
                # Override annotation_state; the agent controller will refine it
                record["annotation_state"] = "failure_candidate"

                # Attach audit payload — consumed by the agent controller
                record["failure_audit"] = {
                    "is_failure_candidate": True,
                    "severity":             severity,
                    "model_signals":        signals_dict,
                    **audit_fields,         # failure_neighbors, success_neighbors, audit_result
                }

            else:
                # ---- Original pipeline path (unchanged) ----
                record_failure_audit = {
                    "is_failure_candidate": False,
                    "severity":             None,
                    "model_signals":        signals_dict,
                    "audit_result":         None,
                }

                result, route, neighbours = tag_single_image(
                    path_str, model, faiss_index, data_dict,
                    history_index, history_meta,
                    img_data=img_data,
                )

                # Update history for successfully tagged images
                if result is not None and result.tags:
                    emb = embed_image(path_str, model)
                    history_index, history_meta = add_to_history(
                        emb, path_str,
                        result.tags, result.evidence_ids, result.summary,
                        history_index, history_meta,
                    )

                # Logging
                top = neighbours[0].similarity_score if neighbours else 0.0
                if route == "history":
                    history_hits += 1
                    print(f"  [HISTORY] {result.tags}")
                elif route == "llm":
                    llm_hits += 1
                    print(f"  [LLM] top_score={top:.4f} {result.tags}")
                else:
                    low_sim_hits += 1
                    print(f"  [LOW SIM] top_score={top:.4f} — stored neighbours only")

                record = _build_record(
                    event_id=event_id,
                    image_path=path_str,
                    img_data=img_data,
                    neighbours=neighbours,
                    result=result,
                    route=route,
                    data_dict=data_dict,
                )
                record["failure_audit"] = record_failure_audit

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
        "total":              total,
        "succeeded":          succeeded,
        "failed":             failed,
        "failure_candidates": failure_candidates,
        "history_hits":       history_hits,
        "llm_tagged":         llm_hits,
        "low_similarity":     low_sim_hits,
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