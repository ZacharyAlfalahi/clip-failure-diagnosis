""" Failure Audit Pipeline
==========================
Runs signal extraction (CLIP, SAM, GroundingDINO) and failure auditing
for each image, maintaining dual failure/success FAISS pools.

Decision order:
  1. Signal extraction  — compute model signals and disagreement.
  2. Failure candidate? — if not, check for consensus and store as success.
  3. History lookup     — if similar past failure found, inherit tags directly.
  4. Novel failure      — no history match; LLM diagnoses from signals alone.

Returns a list of record dicts. File I/O is handled by the coordinator.
"""

import pickle
import traceback
from datetime import datetime, timezone
from pathlib import Path

import config
from schemas import EventSummary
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

METADATA_PATH = "image_metadata.pkl"
IMAGE_EXTENSIONS = getattr(config, "IMAGE_EXTENSIONS", {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"})
IMAGE_FOLDER = getattr(config, "IMAGE_FOLDER", "images/")

# Minimum quality gate before writing to failure pool
MIN_FAILURE_SEVERITY = getattr(config, "MIN_FAILURE_SEVERITY", 0.5)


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
    extraction_result,
    route: str,
    tags: list,
    failure_diagnosis: dict | None,
    failure_neighbours: list,
    contrastive_neighbours: list,
) -> dict:
    features = _compute_features(img_data)

    return {
        "event_id": event_id,
        "image_path": image_path,
        "coco_image_id": img_data.get("coco_image_id", None),
        "features": features,
        "annotation_state": "auto_accepted" if route == "history" else "pending" if tags else "human_review",
        "tags": tags,
        "tag_proposal": None,
        "retrieved_neighbours": [],
        "provenance": {
            "created_at": _now_iso(),
            "reviewed_by": None,
            "reviewed_at": None,
            "action": None,
            "original_tags": None,
            "notes": f"route={route}",
        },
        "model_signals": extraction_result.signals.to_dict(),
        "cross_model_disagreement": extraction_result.disagreement.to_dict(),
        "is_failure_candidate": extraction_result.is_failure_candidate,
        "failure_neighbours": failure_neighbours,
        "contrastive_neighbours": contrastive_neighbours,
        "failure_diagnosis": failure_diagnosis,
        "agent_decision": None,
    }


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

    Returns (extraction_result, tags, route, emb,
             failure_neighbours, contrastive_neighbours, failure_diagnosis).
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

    if not extraction_result.is_failure_candidate:
        return extraction_result, [], "not_candidate", emb, [], [], None

    # --- Failure candidate: check history first ---
    failure_neighbours = lookup_similar_failures(emb, failure_index, failure_meta)
    contrastive_neighbours = lookup_contrastive_successes(emb, success_index, success_meta)

    if failure_neighbours:
        # History match — inherit tags directly, no LLM needed
        best = failure_neighbours[0]
        inherited_tags = best.get("tags", [])
        print(f"  [HISTORY] Inherited tags from '{best['image_path']}' "
              f"(similarity={best.get('similarity', 0.0):.4f}): {inherited_tags}")
        return (
            extraction_result,
            inherited_tags,
            "history",
            emb,
            failure_neighbours,
            contrastive_neighbours,
            None,  # no diagnosis needed
        )

    # Novel failure — no history match, call LLM with signals only
    print("  [NOVEL] No history match — calling LLM for novel failure diagnosis.")
    query_event = _build_query_event(image_path, img_data)
    query_event.model_signals = extraction_result.signals
    query_event.disagreement = extraction_result.disagreement

    diagnosis_result = None
    tags = []
    try:
        diagnosis_result = diagnose_failure(
            query_event=query_event,
            failure_neighbours=[],       # empty — novel path
            contrastive_neighbours=[],   # empty — novel path
        )
        tags = diagnosis_result.tags
    except Exception as exc:
        print(f"  [WARN] Novel failure diagnosis failed: {exc}")

    failure_diagnosis = diagnosis_result.to_dict() if diagnosis_result else None

    return (
        extraction_result,
        tags,
        "novel_failure",
        emb,
        [],
        [],
        failure_diagnosis,
    )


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
    path_to_meta = {str(Path(v.get("image_path", ""))): v for v in all_items}

    succeeded = failed = history_hits = novel_hits = consensus_hits = not_candidate = 0
    results = []

    for i, img_path in enumerate(images, start=1):
        path_str = str(img_path)
        event_id = _make_event_id(i - 1)
        print(f"\n[Audit {i}/{total}] {path_str}  ({event_id})")

        img_data = path_to_meta.get(str(Path(path_str)), {})
        if not img_data:
            print(f"  [WARN] No metadata found for {path_str}")

        try:
            (
                extraction_result,
                tags,
                route,
                emb,
                failure_neighbours_out,
                contrastive_neighbours_out,
                failure_diagnosis,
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

            # --- Update pools ---
            if route == "history":
                history_hits += 1
                # Still add to pool to reinforce this failure pattern
                failure_index, failure_meta = add_failure(
                    emb,
                    path_str,
                    tags,
                    failure_neighbours_out[0].get("severity", 0.5),
                    extraction_result.signals.to_dict(),
                    failure_index,
                    failure_meta,
                )
                print(f"  [HISTORY] tags={tags}")

            elif route == "novel_failure":
                novel_hits += 1
                if tags:
                    # Quality gate — only write to pool if LLM produced tags
                    signals = extraction_result.signals.to_dict()
                    failure_index, failure_meta = add_failure(
                        emb,
                        path_str,
                        tags,
                        signals.get("clip_entropy", 0.5),
                        signals,
                        failure_index,
                        failure_meta,
                    )
                    print(f"  [NOVEL] tags={tags} — written to failure pool")
                else:
                    print(f"  [NOVEL] diagnosis failed — not written to pool")

            elif route == "not_candidate":
                not_candidate += 1
                if extraction_result.disagreement.all_model_consensus:
                    consensus_hits += 1
                    success_index, success_meta = add_success(
                        emb, path_str,
                        extraction_result.signals.to_dict(),
                        success_index, success_meta,
                    )
                    print(f"  [CONSENSUS] all models agree — written to success pool")
                else:
                    print(f"  [PASS] not a failure candidate")

            results.append(_build_audit_record(
                event_id=event_id,
                image_path=path_str,
                img_data=img_data,
                extraction_result=extraction_result,
                route=route,
                tags=tags,
                failure_diagnosis=failure_diagnosis,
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
        "history_hits": history_hits,
        "novel_failures": novel_hits,
        "not_candidate": not_candidate,
        "consensus_hits": consensus_hits,
    }

    print("\n=== Audit Batch Summary ===")
    for k, v in summary.items():
        print(f"  {k:<22}: {v}")

    return {"summary": summary, "results": results}