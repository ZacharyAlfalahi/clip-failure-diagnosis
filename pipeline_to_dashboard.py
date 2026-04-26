"""
Convert pipeline batch_results.json to dashboard Event schema (events.json).

Uses dashboard.agent.run_agent_pipeline() for all decision logic and
confidence computation. No hardcoded confidence values.
"""

import argparse
import json
import pickle
import re
from pathlib import Path

from dashboard.agent import run_agent_pipeline, run_failure_agent_pipeline
from dashboard.config import CONTROLLED_VOCABULARY


def _sanitise_tags(tags: list[str] | None, origin: str, event_id: str) -> list[str]:
    """ Drop tags outside the controlled vocabulary and log once per event.

    We accept stored batch_results.json that predates the current taxonomy and
    surface the drift so the practitioner sees the LLM misbehaved. New pipeline
    runs use an additional retry at the LLM layer (see tagging/rag_tagger.py).
    """
    if not tags:
        return []
    valid, invalid = [], []
    for t in tags:
        (valid if t in CONTROLLED_VOCABULARY else invalid).append(t)
    if invalid:
        print(f"  [WARN] {event_id} {origin} dropped out-of-vocabulary tags: {invalid}")
    return valid


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_metadata(metadata_path: str) -> dict:
    p = Path(metadata_path)
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    return {}


def extract_coco_id(image_path: str) -> int:
    """ Extract COCO image ID from filename (e.g. 000000000139.jpg -> 139)."""
    match = re.search(r"(\d{12})\.jpg", image_path)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)\.(?:jpg|jpeg|png)", image_path)
    if match:
        return int(match.group(1))
    return 0


def _safe_float(v, default: float = 0.0) -> float:
    """ Return v as float, falling back to default if None or invalid."""
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _clean_features(f: dict) -> dict:
    """ Ensure all float fields are valid floats, not None."""
    return {
        "object_count":      int(f.get("object_count") or 0),
        "avg_object_area":   _safe_float(f.get("avg_object_area")),
        "scene_density":     _safe_float(f.get("scene_density")),
        "unique_categories": f.get("unique_categories") or [],
    }


def _build_metadata_index(metadata: dict) -> dict[str, dict]:
    """ Pre-index metadata by basename for O(1) lookups."""
    import os
    index: dict[str, dict] = {}
    for _key, data in metadata.items():
        path = data.get("image_path", "")
        if path:
            index[os.path.basename(path)] = data
    return index


def _lookup_metadata(image_path: str, meta_index: dict[str, dict]) -> dict | None:
    """ Look up metadata entry by image path basename."""
    import os
    return meta_index.get(os.path.basename(image_path))


def build_features(image_path: str, meta_index: dict) -> dict:
    """ Build features dict from metadata, falling back to zeros."""
    data = _lookup_metadata(image_path, meta_index)
    if data:
        detections = data.get("detections", [])
        labels = [d.get("label", "") for d in detections]
        unique_cats = list(set(labels))
        object_count = len(detections)

        areas = []
        for d in detections:
            bbox = d.get("bounding_box", [0, 0, 0, 0])
            if len(bbox) == 4:
                areas.append(bbox[2] * bbox[3])
        avg_area = sum(areas) / max(len(areas), 1) if areas else 0.05

        return {
            "object_count":      object_count,
            "avg_object_area":   round(avg_area, 4),
            "scene_density":     round(object_count * avg_area, 4),
            "unique_categories": unique_cats,
        }

    return {
        "object_count":      0,
        "avg_object_area":   0.0,
        "scene_density":     0.0,
        "unique_categories": [],
    }


def build_quality_metrics(image_path: str, features: dict, meta_index: dict) -> dict:
    """ Extract real image quality metrics from metadata."""
    width, height = 0, 0

    data = _lookup_metadata(image_path, meta_index)
    if data:
        img_meta = data.get("metadata", {})
        width = img_meta.get("width", 0) or 0
        height = img_meta.get("height", 0) or 0

    # detection_coverage: total bbox area relative to image area
    oc = features.get("object_count", 0)
    avg_area = features.get("avg_object_area", 0.0)
    detection_coverage = round(min(oc * avg_area, 1.0), 4)

    return {
        "image_width": width,
        "image_height": height,
        "detection_coverage": detection_coverage,
    }


# ---------------------------------------------------------------------------
# Main converter
# ---------------------------------------------------------------------------

def convert(batch: dict, metadata: dict) -> list[dict]:
    results = batch.get("results", [])
    events = []

    # Pre-index metadata for O(1) lookups
    meta_index = _build_metadata_index(metadata)

    # Build event_id → coco_image_id map from metadata order
    # (pipeline assigns evt_NNNN based on position in data_dict.values())
    eid_to_coco = {}
    for i, data in enumerate(metadata.values()):
        eid_to_coco[f"evt_{i:04d}"] = data.get("coco_image_id")

    # Pre-build a map of event_id → proposed_tags for neighbour tag lookups
    tag_map = {}
    for r in results:
        eid = r.get("event_id", "")
        tp = r.get("tag_proposal")
        if tp and tp.get("proposed_tags"):
            tag_map[eid] = tp["proposed_tags"]

    for r in results:
        # Skip hard errors
        if "error" in r and "route" not in r:
            continue

        image_path = r.get("image_path", "")
        provenance = r.get("provenance", {})
        neighbours_raw = r.get("retrieved_neighbours", [])
        tag_proposal_raw = r.get("tag_proposal")

        coco_id = r.get("coco_image_id") or extract_coco_id(image_path)
        if coco_id and coco_id > 0:
            display_path = f"http://images.cocodataset.org/train2017/{coco_id:012d}.jpg"
        else:
            display_path = image_path

        # Clean features
        raw_features = r.get("features") or build_features(image_path, meta_index)
        features = _clean_features(raw_features)

        # Build quality metrics from real metadata
        quality_metrics = build_quality_metrics(image_path, features, meta_index)

        # Clean neighbour features and clamp similarity to [0, 1]
        neighbours = []
        for n in neighbours_raw:
            n_eid = n.get("event_id", "")
            n_coco = n.get("coco_image_id") or eid_to_coco.get(n_eid)
            neighbours.append({
                **n,
                "similarity_score": min(float(n.get("similarity_score", 0)), 1.0),
                "features": _clean_features(n.get("features") or {}),
                "coco_image_id": n_coco,
            })

        # Proposed tags (normalised to the controlled vocabulary)
        event_id = r.get("event_id", "")
        proposed = _sanitise_tags(
            (tag_proposal_raw or {}).get("proposed_tags", []),
            origin="tag_proposal",
            event_id=event_id,
        )

        # Build neighbour tag data for tag agreement computation
        neighbour_tag_data = []
        for n in neighbours:
            n_eid = n.get("event_id", "")
            n_tags = tag_map.get(n_eid, [])
            if n_tags:
                neighbour_tag_data.append({"proposed_tags": n_tags})

        # Pull history inheritance signal directly from the pipeline provenance
        history_cos_sim = provenance.get("history_cos_sim")
        history_hit = history_cos_sim is not None

        # Decide the routing path up front so each event takes exactly one:
        #   quality-fail   → discard, no further stages
        #   failure cand   → failure agent (Stage 1 / 2 / 3); no tag trust
        #   otherwise      → tag trust as the decision authority
        # agent_confidence is always the formula output and is never
        # overwritten by any later stage.
        failure_signals = r.get("model_signals")
        failure_diagnosis_raw = r.get("failure_diagnosis")
        is_failure_candidate = bool(r.get("is_failure_candidate")) and bool(failure_signals)

        result = run_agent_pipeline(
            features=features,
            quality_metrics=quality_metrics,
            neighbours=neighbours,
            proposed_tags=proposed,
            neighbour_tag_data=neighbour_tag_data,
            history_hit=history_hit,
            history_cos_sim=float(history_cos_sim) if history_cos_sim is not None else None,
            run_tag_trust_stage=not is_failure_candidate,
        )

        failure_extras = {}
        if is_failure_candidate and result["quality_check"]["passed"]:
            failure_disagree = r.get("cross_model_disagreement", {})
            failure_neighbours_raw = r.get("failure_neighbours", [])
            contrastive_raw = r.get("contrastive_neighbours", [])
            failure_result = run_failure_agent_pipeline(
                signals=failure_signals,
                disagreement=failure_disagree,
                failure_neighbours=failure_neighbours_raw,
                contrastive_neighbours=contrastive_raw,
                diagnosis_result=failure_diagnosis_raw,
            )
            # Failure agent owns decision/state/reasoning on this path. We
            # surface its similarity / severity / route as separate fields
            # rather than overloading agent_confidence.
            result["decision"] = failure_result["decision"]
            result["reasoning"] = failure_result["reasoning"]
            result["annotation_state"] = failure_result["annotation_state"]
            failure_extras = {
                "failure_route": failure_result.get("route"),
                "failure_similarity": failure_result.get("top_failure_similarity", 0.0),
                "failure_severity": failure_result.get("severity"),
                "failure_tags": failure_result.get("failure_tags", []),
            }
        elif is_failure_candidate and not result["quality_check"]["passed"]:
            # Quality gate is a hard precondition; discard takes precedence
            # over the failure agent. Already set by run_agent_pipeline.
            pass

        # tag_proposal is required by the schema
        if tag_proposal_raw is not None:
            tag_proposal = {
                **tag_proposal_raw,
                "confidence": result["llm_confidence"],
            }
        else:
            tag_proposal = {
                "proposed_tags":      [],
                "evidence_event_ids": [],
                "evidence_summary":   "No similar neighbours found — manual annotation required.",
                "confidence":         result["llm_confidence"],
            }

        # Provenance — strip pipeline-internal fields
        clean_provenance = {
            "created_at":    provenance.get("created_at"),
            "reviewed_by":   provenance.get("reviewed_by"),
            "reviewed_at":   provenance.get("reviewed_at"),
            "action":        provenance.get("action"),
            "original_tags": provenance.get("original_tags"),
            "notes":         provenance.get("notes"),
        }

        # Auto-accepted events get their tags confirmed
        tags = _sanitise_tags(r.get("tags") or [], origin="tags", event_id=event_id)
        ann_state = result["annotation_state"]
        if ann_state == "auto_accepted" and not tags:
            tags = proposed

        # Sanitise failure diagnosis tags
        failure_diagnosis_clean = None
        if failure_diagnosis_raw:
            fd_tags = _sanitise_tags(
                failure_diagnosis_raw.get("failure_tags", []),
                origin="failure_diagnosis",
                event_id=event_id,
            )
            failure_diagnosis_clean = {**failure_diagnosis_raw, "failure_tags": fd_tags}

        event = {
            "event_id":      r.get("event_id", ""),
            "image_path":    display_path,
            "coco_image_id": coco_id or 0,
            "features":      features,
            "annotation_state": ann_state,
            "tags":          tags,
            "tag_proposal":  tag_proposal,
            "retrieved_neighbours": neighbours,
            "provenance":    clean_provenance,
            "agent_decision": {
                "decision": result["decision"],
                "confidence": result["confidence"],
                "reasoning": result["reasoning"],
                "llm_confidence": result["llm_confidence"],
                "quality_score": result["quality_score"],
                "evidence_strength": result["evidence_strength"],
                "quality_check": result["quality_check"],
                "retrieval_route": result["retrieval_route"],
                "tag_trust": result["tag_trust"],
                **failure_extras,
            },
            # Failure auditing fields (optional)
            "model_signals": r.get("model_signals"),
            "cross_model_disagreement": r.get("cross_model_disagreement"),
            "failure_diagnosis": failure_diagnosis_clean,
        }
        events.append(event)

    return events


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert pipeline batch_results.json to dashboard events.json."
    )
    parser.add_argument("input", help="Path to batch_results.json")
    parser.add_argument(
        "-o", "--output",
        default="events.json",
        help="Output path for events.json",
    )
    parser.add_argument(
        "--metadata",
        default="image_metadata.pkl",
        help="Path to image_metadata.pkl (optional, enriches features)",
    )
    args = parser.parse_args()

    with open(args.input) as f:
        batch = json.load(f)

    metadata = load_metadata(args.metadata)
    events = convert(batch, metadata)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(events, f, indent=2)

    total = len(batch.get("results", []))
    errors = sum(1 for r in batch.get("results", []) if "error" in r and "route" not in r)
    print(f"Converted {len(events)} events ({total - errors} ok, {errors} errors skipped)")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
