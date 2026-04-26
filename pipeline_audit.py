""" Interpretability Failure Audit Pipeline
==========================================
Replaces the previous tri-model audit pipeline with a CLIP-only
interpretability pipeline. Decision order per image:

  1. CLIP signal extraction  — confidence, entropy, neighbourhood purity
  2. Failure candidate gate  — skip interpretability if not a failure
  3. Probing analysis        — localise failure to a ViT layer
  4. Geometry analysis       — classify failure as OOD or BOUNDARY
  5. Remediation             — generate actionable recommendations
  6. History update          — store failure in RAG tag history
"""

from __future__ import annotations

import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import config
from schemas import (
    InterpretabilityResult, TaggingResult,
    VALID_TAGS, OOD_FAILURE, BOUNDARY_FAILURE,
    ZERO_SHOT_CONFUSION, FINE_GRAINED_CONFUSION,
)
from inference.model_runner import run_signal_extraction, _encode_coco_text_prompts
from interpretability.probing import ProbingAnalyser
from interpretability.geometry import analyse_geometry
from interpretability.remediation import RemediationEngine
from stores.tag_history_store import embed_image, load_history, lookup_history, add_to_history, save_history

METADATA_PATH = "image_metadata.pkl"
IMAGE_EXTENSIONS = getattr(config, "IMAGE_EXTENSIONS", {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"})
IMAGE_FOLDER = getattr(config, "IMAGE_FOLDER", "images/")


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _make_event_id(index: int) -> str:
    return f"evt_{index:04d}"


def _tags_from_interpretability(interp, signals) -> list[str]:
    tags: list[str] = []
    if interp.geometry_failure_type == "OOD":
        tags.append(OOD_FAILURE)
    elif interp.geometry_failure_type == "BOUNDARY":
        tags.append(BOUNDARY_FAILURE)
    if signals.zero_shot_fail:
        tags.append(ZERO_SHOT_CONFUSION)
    if signals.clip_neighbourhood_purity < 0.4 and BOUNDARY_FAILURE not in tags:
        tags.append(FINE_GRAINED_CONFUSION)
    seen: set[str] = set()
    result: list[str] = []
    for t in tags:
        if t not in seen and t in VALID_TAGS:
            seen.add(t); result.append(t)
    return result or [ZERO_SHOT_CONFUSION]


def _severity_from_signals(signals) -> float:
    conf_component = 1.0 - signals.clip_confidence
    entropy_component = min(signals.clip_entropy / 6.32, 1.0)
    instability_component = signals.clip_retrieval_instability or 0.0
    return round(float(0.5 * conf_component + 0.3 * entropy_component + 0.2 * instability_component), 4)


def _build_record(event_id, image_path, img_data, signal_result, interp_result, tagging_result, route) -> dict:
    record: dict = {
        "event_id": event_id,
        "image_path": image_path,
        "timestamp": _now_iso(),
        "route": route,
        "is_failure_candidate": signal_result.is_failure_candidate,
        "model_signals": signal_result.signals.to_dict(),
        "cross_model_disagreement": signal_result.disagreement.to_dict(),
        "failure_diagnosis": tagging_result.to_dict() if tagging_result else None,
        "interpretability": interp_result.to_dict() if interp_result else None,
        "annotation_state": "pending_review" if signal_result.is_failure_candidate else "auto_accepted",
        "agent_decision": "FAILURE" if signal_result.is_failure_candidate else "SUCCESS",
    }
    if img_data:
        record["features"] = {
            "captions": img_data.get("captions", []),
            "detected_objects": list({d["label"] for d in img_data.get("detections", [])}),
        }
    return record


def _find_img_data(image_path: str, data_dict: dict) -> Optional[dict]:
    fname = Path(image_path).name
    for v in data_dict.values():
        if Path(v.get("image_path", "")).name == fname:
            return v
    return None


def run_audit_batch(image_paths: list, clip_model, faiss_index, data_dict: dict) -> dict:
    """Run the interpretability audit pipeline over a batch of images."""
    text_embeddings = _encode_coco_text_prompts(clip_model)
    probe_analyser = ProbingAnalyser.load()
    remediation_engine = RemediationEngine()
    # tag_history_index, tag_history_meta = load_history()

    results = []
    n_failures = n_success = n_errors = 0

    for i, image_path in enumerate(image_paths):
        image_path_str = str(image_path)
        event_id = _make_event_id(i)
        img_data = data_dict.get(image_path_str) or _find_img_data(image_path_str, data_dict)

        try:
            # Pass GT label if available (ImageNet-A) for proper failure definition
            gt_label = img_data.get('ground_truth_label') if img_data else None
            signal_result = run_signal_extraction(
                image_path_str, clip_model, faiss_index, data_dict,
                text_embeddings, ground_truth_label=gt_label,
            )

            if i < 5:
                print(f"GT: {gt_label}")
                print(f"CLIP top-5: {signal_result.clip_top_categories}")
                print(f"Failure: {signal_result.is_failure_candidate}")
                print()

            if not signal_result.is_failure_candidate:
                n_success += 1
                results.append(_build_record(event_id, image_path_str, img_data,
                                             signal_result, None, None, "success"))
                continue

            n_failures += 1

            # # RAG: check tag history for similar past failures
            # emb = embed_image(image_path_str, clip_model)
            # history_match = lookup_history(emb, tag_history_index, tag_history_meta,
            #                                query_image_path=image_path_str)
            # if history_match:
            #     tagging_result = TaggingResult(
            #         tags=history_match["tags"], evidence_ids=history_match.get("evidence_ids", []),
            #         summary=history_match.get("summary", "Inherited from history."),
            #         severity=_severity_from_signals(signal_result.signals),
            #     )
            #     results.append(_build_record(event_id, image_path_str, img_data,
            #                                  signal_result, None, tagging_result, "history"))
            #     continue

            # Full interpretability pipeline
            probing_result = probe_analyser.analyse(image_path_str, clip_model)
            geometry_result = analyse_geometry(image_path_str, clip_model, faiss_index, data_dict)
            remediation_result = remediation_engine.remediate(
                geometry=geometry_result, probing=probing_result,
                image_embedding=(signal_result.img_embedding.flatten()
                                 if signal_result.img_embedding is not None else None),
            )

            interp = InterpretabilityResult(
                failure_layer=probing_result.failure_layer,
                failure_layer_accuracy=probing_result.failure_layer_accuracy,
                layer_accuracies=probing_result.layer_accuracies,
                geometry_failure_type=geometry_result.failure_type,
                geometry_summary=geometry_result.geometry_summary,
                neighbourhood_purity=geometry_result.neighbourhood_purity,
                mean_neighbour_distance=geometry_result.mean_neighbour_distance,
                local_density=geometry_result.local_density,
                top_neighbour_labels=geometry_result.top_neighbour_labels,
                remediation_summary=remediation_result.overall_summary,
                remediation_steps=[s.__dict__ for s in remediation_result.steps],
                remediation_grounded_in_history=remediation_result.remediation_grounded_in_history,
            )

            tags = _tags_from_interpretability(interp, signal_result.signals)
            severity = _severity_from_signals(signal_result.signals)
            tagging_result = TaggingResult(tags=tags, evidence_ids=[],
                                           summary=remediation_result.overall_summary,
                                           severity=severity)

            # tag_history_index, tag_history_meta = add_to_history(
            #     emb=emb, image_path=image_path_str, tags=tags, evidence_ids=[],
            #     summary=remediation_result.overall_summary,
            #     index=tag_history_index, meta=tag_history_meta,
            # )

            results.append(_build_record(event_id, image_path_str, img_data,
                                         signal_result, interp, tagging_result, "interpretability"))

        except Exception as exc:
            n_errors += 1
            print(f"[Audit] Error on {image_path_str}: {exc}")
            traceback.print_exc()
            results.append({"event_id": event_id, "image_path": image_path_str,
                            "timestamp": _now_iso(), "route": "error", "error": str(exc),
                            "is_failure_candidate": False, "annotation_state": "error"})

    # if tag_history_index is not None:
    #     save_history(tag_history_index, tag_history_meta)

    summary = {"total": len(image_paths), "failures": n_failures,
               "successes": n_success, "errors": n_errors}
    print(f"[Audit] Complete — {n_failures} failures, {n_success} successes, {n_errors} errors.")
    return {"results": results, "summary": summary}