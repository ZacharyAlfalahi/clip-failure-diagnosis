""" Failure Audit Pipeline
==========================
Runs signal extraction (CLIP, SAM, GroundingDINO) and failure auditing
for each image, maintaining dual failure/success FAISS pools.

Returns a list of record dicts. File I/O is handled by the coordinator.
"""

import pickle
import traceback
from datetime import datetime, timezone
from pathlib import Path

import config
from indexing.faiss_clip_indexer import load_faiss_index, load_clip_model
from schemas import EventSummary, NeighbourInfo, TaggingResult
from stores.tag_history_store import embed_image
from stores.failure_history_store import (
    load_failure_history,
    save_failure_history,
    add_failure,
    add_success,
    lookup_similar_failures,
    lookup_contrastive_successes,
)
from inference.model_runner import (
    run_signal_extraction,
    load_sam_model,
    load_dino_model,
    _encode_coco_text_prompts,
)
from tagging.rag_tagger import diagnose_failure
from dashboard.agent import run_failure_agent_pipeline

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
    failure_neighbours: list | None = None,
    contrastive_neighbours: list | None = None,
) -> dict:
    features = _compute_features(img_data)

    all_items = list((data_dict or {}).values())
    retrieved_neighbours = []
    for n in neighbours:
        n_img_data = {}
        if hasattr(n, "event") and n.event.image_id >= 0 and n.event.image_id < len(all_items):
            n_img_data = all_items[n.event.image_id]
        retrieved_neighbours.append({
            "event_id": _make_event_id(n.event.image_id) if hasattr(n, "event") and n.event.image_id >= 0 else None,
            "similarity_score": round(float(n.similarity_score if hasattr(n, "similarity_score") else 0.0), 4),
            "features": _compute_features(n_img_data),
            "coco_image_id": n_img_data.get("coco_image_id"),
        })

    record = {
        "event_id": event_id,
        "image_path": image_path,
        "coco_image_id": img_data.get("coco_image_id", None),
        "features": features,
        "annotation_state": "human_review",
        "tags": [],
        "tag_proposal": None,
        "retrieved_neighbours": retrieved_neighbours,
        "provenance": {
            "created_at": _now_iso(),
            "reviewed_by": None,
            "reviewed_at": None,
            "action": None,
            "original_tags": None,
            "notes": f"route={route}",
        },
        "agent_decision": None,
    }

    record["model_signals"] = extraction_result.signals.to_dict()
    record["cross_model_disagreement"] = extraction_result.disagreement.to_dict()
    record["is_failure_candidate"] = extraction_result.is_failure_candidate
    # Persist the failure-pool lookups so the dashboard converter can feed them
    # back to run_failure_agent_pipeline. Without this the converter sees an
    # empty pool and always falls through to the Stage 3 novel-failure branch.
    record["failure_neighbours"] = failure_neighbours or []
    record["contrastive_neighbours"] = contrastive_neighbours or []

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
# Single image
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
    dino_model=None,
) -> tuple:
    """ Run signal extraction and failure auditing on one image.

    Returns (extraction_result, agent_result, diagnosis_result, emb,
             failure_neighbours, contrastive_neighbours).
    agent_result, diagnosis_result, and the neighbour lists are empty/None
    when the image is not a failure candidate.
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
        dino_model=dino_model,
    )

    emb = embed_image(image_path, model)

    if extraction_result.is_failure_candidate:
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

        return (
            extraction_result,
            agent_result,
            diagnosis_result,
            emb,
            failure_neighbours,
            contrastive_neighbours,
        )

    return extraction_result, None, None, emb, [], []


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_audit_batch(
    images: list[Path] | None = None,
    model=None,
    faiss_index=None,
    data_dict: dict | None = None,
) -> dict:
    """ Run failure auditing across all images. Loads its own artefacts when not injected."""
    from indexing.faiss_clip_indexer import load_clip_model as _load_clip, load_faiss_index as _load_faiss

    if images is None:
        root = Path(IMAGE_FOLDER)
        if not root.exists():
            raise FileNotFoundError(f"Image folder not found: {IMAGE_FOLDER}")
        all_paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        query_size = getattr(config, "QUERY_SIZE", len(all_paths))
        images = all_paths[:query_size]

    total = len(images)
    print(f"\n[Audit] Found {total} image(s) (QUERY_SIZE={getattr(config, 'QUERY_SIZE', total)})")

    if total == 0:
        return {"summary": {}, "results": []}

    if model is None:
        print("[Audit] Loading CLIP model...")
        model = _load_clip()
    if faiss_index is None:
        print("[Audit] Loading FAISS index...")
        faiss_index, _ = _load_faiss(config.INDEX_PATH)
    if data_dict is None:
        print(f"[Audit] Loading metadata from {METADATA_PATH}...")
        with open(METADATA_PATH, "rb") as f:
            data_dict = pickle.load(f)

    print("[Audit] Loading failure history...")
    failure_index, failure_meta, success_index, success_meta = load_failure_history()

    print("[Audit] Loading SAM predictor...")
    sam_predictor = load_sam_model()

    print("[Audit] Loading GroundingDINO (if available)...")
    dino_model = load_dino_model()

    print("[Audit] Encoding COCO text prompts...")
    text_embeddings = _encode_coco_text_prompts(model)

    all_items = list(data_dict.values())
    path_to_meta = {v.get("image_path", ""): v for v in all_items}

    succeeded = failed = failure_candidates = consensus_hits = 0
    results = []

    for i, img_path in enumerate(images, start=1):
        path_str = str(img_path)
        event_id = _make_event_id(i - 1)
        print(f"\n[Audit {i}/{total}] {path_str}  ({event_id})")

        img_data = path_to_meta.get(path_str, {})

        try:
            (
                extraction_result,
                agent_result,
                diagnosis_result,
                emb,
                failure_neighbours_out,
                contrastive_neighbours_out,
            ) = audit_single_image(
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
                dino_model=dino_model,
            )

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

            results.append(_build_audit_record(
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
                failure_neighbours=failure_neighbours_out,
                contrastive_neighbours=contrastive_neighbours_out,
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

    print("\n[Audit] Saving failure history...")
    save_failure_history(failure_index, failure_meta, success_index, success_meta)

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
