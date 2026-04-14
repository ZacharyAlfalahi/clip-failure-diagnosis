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
from indexing.faiss_clip_indexer import load_faiss_index, load_clip_model
from schemas import AllowedTag, EventSummary, NeighbourInfo, TaggingResult
from indexing.retrieval import retrieve_similar_images
from stores.tag_history_store import (
    embed_image,
    load_history,
    lookup_history,
    add_to_history,
    save_history,
)
from tagging.rag_tagger import build_prompt, validate_llm_output
from inference.model_runner import run_signal_extraction, load_sam_model, _encode_coco_text_prompts
from stores.failure_history_store import (
    load_failure_history,
    save_failure_history,
    add_failure,
    add_success,
    lookup_similar_failures,
    lookup_contrastive_successes,
)
from tagging.rag_tagger import build_failure_prompt, validate_failure_output, diagnose_failure
from dashboard.agent import run_failure_agent_pipeline
from inference.llm_client import generate as llm_generate, check_model_available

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
        raw_response = llm_generate(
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
            "confidence":       round(float(neighbours[0].similarity_score), 4) if neighbours else 0.0,
        }
        tags             = []           # confirmed tags remain empty until reviewed
        annotation_state = "pending"
    else:
        tag_proposal     = None
        tags             = []
        annotation_state = "human_review"

    # history hits are already confirmed — mark accordingly
    if route == "history":
        tags             = result.tags if result else []
        tag_proposal     = None
        annotation_state = "auto_accepted"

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
# Failure auditing — single image
# ---------------------------------------------------------------------------

def audit_single_image(
    image_path: str,
    model,
    faiss_index,
    data_dict: dict,
    sam_predictor,
    text_embeddings,
    failure_index,
    failure_meta: list,
    success_index,
    success_meta: list,
    img_data: dict | None = None,
) -> tuple:
    """ Run signal extraction and failure auditing on a single image.

    Returns (extraction_result, agent_result, diagnosis_result) where
    agent_result and diagnosis_result are None when the image is not a
    failure candidate.
    """
    coco_labels = {d.get("label", "") for d in (img_data or {}).get("detections", []) if d.get("label")}
    coco_category_count = len(coco_labels)

    extraction_result = run_signal_extraction(
        image_path=image_path,
        clip_model=model,
        faiss_index=faiss_index,
        data_dict=data_dict,
        sam_predictor=sam_predictor,
        text_embeddings=text_embeddings,
        coco_category_count=coco_category_count,
    )

    if extraction_result.is_failure_candidate:
        emb = embed_image(image_path, model)

        failure_neighbours = lookup_similar_failures(emb, failure_index, failure_meta)
        contrastive_neighbours = lookup_contrastive_successes(emb, success_index, success_meta)

        query_event = _build_query_event(image_path, img_data)
        query_event.model_signals = extraction_result.signals
        query_event.disagreement = extraction_result.disagreement

        diagnosis_result = None
        try:
            diagnosis_result = diagnose_failure(
                query_event, failure_neighbours, contrastive_neighbours,
            )
        except Exception as exc:
            print(f"  [WARN] diagnose_failure failed: {exc}")

        agent_result = run_failure_agent_pipeline(
            signals=extraction_result.signals.to_dict(),
            disagreement=extraction_result.disagreement.to_dict(),
            failure_neighbours=failure_neighbours,
            contrastive_neighbours=contrastive_neighbours,
            diagnosis_result=diagnosis_result.to_dict() if diagnosis_result else None,
        )

        return extraction_result, agent_result, diagnosis_result

    # All models agree — not a failure candidate
    if extraction_result.disagreement.all_model_consensus:
        return extraction_result, None, None

    return extraction_result, None, None


# ---------------------------------------------------------------------------
# Audit record builder
# ---------------------------------------------------------------------------

def _build_audit_record(
    event_id: str,
    image_path: str,
    img_data: dict,
    neighbours: list,
    result: TaggingResult | None,
    route: str,
    data_dict: dict | None,
    extraction_result,
    agent_result: dict | None,
    diagnosis_result=None,
) -> dict:
    """ Extend the standard _build_record output with failure-audit fields.

    Adds model_signals, cross_model_disagreement, failure_diagnosis, and
    is_failure_candidate to the base record.
    """
    record = _build_record(
        event_id=event_id,
        image_path=image_path,
        img_data=img_data,
        neighbours=neighbours,
        result=result,
        route=route,
        data_dict=data_dict,
    )

    record["model_signals"] = extraction_result.signals.to_dict()
    record["cross_model_disagreement"] = extraction_result.disagreement.to_dict()
    record["is_failure_candidate"] = extraction_result.is_failure_candidate

    if agent_result or diagnosis_result:
        diag = diagnosis_result.to_dict() if diagnosis_result else {}
        record["failure_diagnosis"] = {
            "failure_tags": diag.get("tags", agent_result.get("failure_tags", []) if agent_result else []),
            "evidence_ids": diag.get("evidence_ids", []),
            "contrastive_ids": diag.get("contrastive_ids", []),
            "causal_summary": diag.get("summary", agent_result.get("causal_summary", "") if agent_result else ""),
            "severity": diag.get("severity", agent_result.get("severity", 0.0) if agent_result else 0.0),
            "schema_version": diag.get("schema_version", ""),
            "route": agent_result.get("route", "") if agent_result else "",
        }
    else:
        record["failure_diagnosis"] = None

    return record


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

    all_items = list(data_dict.values())

    # Pre-index metadata by image path for O(1) lookups
    path_to_meta = {v.get("image_path", ""): v for v in all_items}

    # Counters
    succeeded = failed = history_hits = llm_hits = low_sim_hits = 0
    results   = []

    for i, img_path in enumerate(images, start=1):
        path_str = str(img_path)
        event_id = _make_event_id(i - 1)
        print(f"\n[{i}/{total}] {path_str}  ({event_id})")

        # Best-effort: find this image's own metadata entry
        img_data = path_to_meta.get(path_str, {})

        try:
            result, route, neighbours = tag_single_image(
                path_str, model, faiss_index, data_dict, history_index, history_meta,
                img_data=img_data,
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
# Audit batch runner
# ---------------------------------------------------------------------------

def run_audit_batch() -> dict:
    """ Run failure auditing across all images in IMAGE_FOLDER.

    Parallel to run_batch but adds signal extraction and failure diagnosis.
    Maintains failure and success pools for contrastive retrieval.
    """
    images = discover_images(IMAGE_FOLDER, IMAGE_EXTENSIONS)
    query_size = getattr(config, "QUERY_SIZE", len(images))
    images = images[:query_size]
    total = len(images)

    print(f"\n[AuditBatch] Found {total} image(s) to process (QUERY_SIZE={query_size})")
    print(f"[AuditBatch] Output: {BATCH_OUTPUT_PATH}\n")

    if total == 0:
        print("[AuditBatch] Nothing to do.")
        return {"summary": {}, "results": []}

    # Load shared artefacts
    print("[AuditBatch] Loading CLIP model...")
    model = load_clip_model()

    print("[AuditBatch] Loading FAISS index...")
    faiss_index, _ = load_faiss_index(config.INDEX_PATH)

    print(f"[AuditBatch] Loading metadata from {METADATA_PATH}...")
    with open(METADATA_PATH, "rb") as f:
        data_dict = pickle.load(f)

    print("[AuditBatch] Loading failure history...")
    failure_index, failure_meta, success_index, success_meta = load_failure_history()

    print("[AuditBatch] Loading SAM predictor...")
    sam_predictor = load_sam_model()

    print("[AuditBatch] Encoding COCO text prompts...")
    text_embeddings = _encode_coco_text_prompts(model)

    all_items = list(data_dict.values())
    path_to_meta = {v.get("image_path", ""): v for v in all_items}

    succeeded = failed = failure_candidates = consensus_hits = 0
    results = []

    for i, img_path in enumerate(images, start=1):
        path_str = str(img_path)
        event_id = _make_event_id(i - 1)
        print(f"\n[{i}/{total}] {path_str}  ({event_id})")

        img_data = path_to_meta.get(path_str, {})

        try:
            extraction_result, agent_result, diagnosis_result = audit_single_image(
                image_path=path_str,
                model=model,
                faiss_index=faiss_index,
                data_dict=data_dict,
                sam_predictor=sam_predictor,
                text_embeddings=text_embeddings,
                failure_index=failure_index,
                failure_meta=failure_meta,
                success_index=success_index,
                success_meta=success_meta,
                img_data=img_data,
            )

            emb = embed_image(path_str, model)

            if extraction_result.is_failure_candidate and agent_result is not None:
                failure_candidates += 1
                severity = agent_result.get("severity", 0.0)
                failure_tags = agent_result.get("failure_tags", [])
                failure_index, failure_meta = add_failure(
                    emb, path_str, failure_tags, severity,
                    extraction_result.signals.to_dict(),
                    failure_index, failure_meta,
                )
                route = agent_result.get("route", "failure_audit")
                print(f"  [FAILURE] severity={severity:.2f} tags={failure_tags}")
            elif extraction_result.disagreement.all_model_consensus:
                consensus_hits += 1
                success_index, success_meta = add_success(
                    emb, path_str,
                    extraction_result.signals.to_dict(),
                    success_index, success_meta,
                )
                route = "consensus"
                print(f"  [CONSENSUS] all models agree")
            else:
                route = "audit_inconclusive"
                print(f"  [INCONCLUSIVE] not failure, no consensus")

            record = _build_audit_record(
                event_id=event_id,
                image_path=path_str,
                img_data=img_data,
                neighbours=[],
                result=None,
                route=route,
                data_dict=data_dict,
                extraction_result=extraction_result,
                agent_result=agent_result,
                diagnosis_result=diagnosis_result,
            )
            results.append(record)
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

    # Persist failure/success pools
    print("\n[AuditBatch] Saving failure history...")
    save_failure_history(failure_index, failure_meta, success_index, success_meta)

    # Free heavy models
    del sam_predictor

    summary = {
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "failure_candidates": failure_candidates,
        "consensus_hits": consensus_hits,
    }

    print("\n=== Audit Batch Summary ===")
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
    import argparse

    parser = argparse.ArgumentParser(description="Batch image tagging / auditing pipeline.")
    parser.add_argument(
        "--mode", choices=["tag", "audit"], default="tag",
        help="Pipeline mode: 'tag' (default) runs standard tagging, 'audit' runs failure auditing.",
    )
    args = parser.parse_args()

    if not check_model_available(config.LLM_MODEL_NAME):
        print("WARNING: Ollama is not reachable at localhost:11434.")
        print("(Only required for images above the similarity threshold.)\n")

    if args.mode == "audit":
        batch = run_audit_batch()
    else:
        batch = run_batch()

    export_batch_result(batch)