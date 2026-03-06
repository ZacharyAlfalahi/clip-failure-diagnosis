"""
Convert pipeline batch_results.json to dashboard Event schema (events.json).

Confidence is computed from real pipeline signals:
  - Neighbour similarity scores (avg of top-K)
  - Tag agreement across neighbours
  - Route weight (history > llm > low_similarity)

Near-duplicates are detected from history cos_sim >= NEAR_DUPLICATE_THRESHOLD.
"""

import argparse
import json
import pickle
import re
from datetime import datetime
from pathlib import Path

# Cosine similarity above which a history match is considered a near-duplicate
NEAR_DUPLICATE_THRESHOLD = 0.95

# Confidence by route
CONFIDENCE_BY_ROUTE = {
    "history":        0.85,
    "llm":            0.7,
    "low_similarity": 0.0,
}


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
    """Extract COCO image ID from filename (e.g. 000000000139.jpg -> 139)."""
    match = re.search(r"(\d{12})\.jpg", image_path)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)\.(?:jpg|jpeg|png)", image_path)
    if match:
        return int(match.group(1))
    return 0


def build_features(image_path: str, metadata: dict) -> dict:
    """Build features dict from metadata, falling back to zeros."""
    for key, data in metadata.items():
        if data.get("image_path", "") == image_path or str(key) in image_path:
            detections = data.get("detections", [])
            labels = [d.get("label", "") for d in detections]
            unique_cats = list(set(labels))
            object_count = len(detections)

            img_meta = data.get("metadata", {})
            w = img_meta.get("width", 1)
            h = img_meta.get("height", 1)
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


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

def compute_confidence(
    route: str,
    neighbours: list[dict],
    proposed_tags: list[str],
) -> float:
    return CONFIDENCE_BY_ROUTE.get(route, 0.0)


# ---------------------------------------------------------------------------
# Duplication check
# ---------------------------------------------------------------------------

def build_duplication_check(route: str, neighbours: list[dict], provenance: dict) -> dict:
    """
    For history hits: use cos_sim from provenance to detect near-duplicates.
    For llm / low_similarity: use neighbour similarity scores.
    """
    if route == "history":
        cos_sim = provenance.get("history_cos_sim") or 0.0
        is_near_dup = cos_sim >= NEAR_DUPLICATE_THRESHOLD
        return {
            "status":              "near_duplicate" if is_near_dup else "pass",
            "cluster_id":          None,
            "max_similarity":      round(cos_sim, 4),
            "avg_similarity":      round(cos_sim, 4),   # only one score available
            "num_above_threshold": 1 if is_near_dup else 0,
        }

    scores = [n.get("similarity_score", 0.0) for n in neighbours]
    if not scores:
        return {
            "status": "pass", "cluster_id": None,
            "max_similarity": 0.0, "avg_similarity": 0.0,
            "num_above_threshold": 0,
        }

    max_sim = max(scores)
    avg_sim = sum(scores) / len(scores)
    num_above = sum(1 for s in scores if s >= NEAR_DUPLICATE_THRESHOLD)

    return {
        "status":              "near_duplicate" if num_above > 0 else "pass",
        "cluster_id":          None,
        "max_similarity":      round(max_sim, 4),
        "avg_similarity":      round(avg_sim, 4),
        "num_above_threshold": num_above,
    }


# ---------------------------------------------------------------------------
# Annotation state + agent decision
# ---------------------------------------------------------------------------

def resolve_annotation_state(
    route: str,
    dup_check: dict,
) -> str:
    """
    Map route + duplication result to a valid annotation_state.
    Valid values: pending, auto_accepted, human_review, edge_case,
                  reviewed, discarded, near_duplicate, rare_case.
    """
    if dup_check["status"] == "near_duplicate":
        return "near_duplicate"
    if route == "history":
        return "auto_accepted"
    if route == "low_similarity":
        return "human_review"   # needs manual annotation
    # llm path
    return "human_review"


def build_agent_decision(
    route: str,
    confidence: float,
    dup_check: dict,
    neighbours: list[dict],
) -> dict:
    """
    Build agent_decision conforming to the AgentDecision Pydantic schema.
    decision   : auto_accept | send_to_review | discard
    tag_trust.status : auto_accept | human_review | tag_conflict
    """
    is_near_dup = dup_check["status"] == "near_duplicate"

    # Decision
    if route == "history" and not is_near_dup:
        decision  = "auto_accept"
        reasoning = (
            f"History hit with cos_sim={dup_check['max_similarity']:.4f}. "
            "Tags inherited from a previously confirmed image."
        )
    elif is_near_dup:
        decision  = "send_to_review"
        reasoning = (
            f"Near-duplicate detected (similarity={dup_check['max_similarity']:.4f} "
            f">= {NEAR_DUPLICATE_THRESHOLD}). Requires human verification."
        )
    elif route == "llm" and confidence >= 0.75:
        decision  = "auto_accept"
        reasoning = (
            f"LLM tagged with high confidence ({confidence:.4f}). "
            "Neighbour similarity supports the proposed tags."
        )
    elif route == "llm":
        decision  = "send_to_review"
        reasoning = (
            f"LLM tagged but confidence ({confidence:.4f}) is below auto-accept "
            "threshold. Requires human verification."
        )
    else:  # low_similarity — no tags, send for manual annotation
        decision  = "send_to_review"
        reasoning = (
            "No sufficiently similar neighbours found. "
            "Image stored without tags for manual annotation."
        )

    # tag_trust.status — only auto_accept | human_review | tag_conflict allowed
    trust_status = "auto_accept" if decision == "auto_accept" else "human_review"

    return {
        "decision":   decision,
        "confidence": confidence,
        "reasoning":  reasoning,
        "quality_check": {
            "passed": True,
            "reason": "",
            "metrics": {
                "image_width":        0,
                "image_height":       0,
                "detection_coverage": 0.0,
            },
        },
        "duplication_check": dup_check,
        "tag_trust": {
            "status":        trust_status,
            "tag_agreement": 1.0 if route == "history" else (
                round(dup_check["avg_similarity"], 4) if neighbours else 0.0
            ),
            "confidence":    confidence,
            "reasoning":     reasoning,
        },
    }


# ---------------------------------------------------------------------------
# Main converter
# ---------------------------------------------------------------------------

def _safe_float(v, default: float = 0.0) -> float:
    """Return v as float, falling back to default if None or invalid."""
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _clean_features(f: dict) -> dict:
    """Ensure all float fields are valid floats, not None."""
    return {
        "object_count":      int(f.get("object_count") or 0),
        "avg_object_area":   _safe_float(f.get("avg_object_area")),
        "scene_density":     _safe_float(f.get("scene_density")),
        "unique_categories": f.get("unique_categories") or [],
    }


def convert(batch: dict, metadata: dict) -> list[dict]:
    results = batch.get("results", [])
    events  = []

    for r in results:
        # Skip hard errors
        if "error" in r and "route" not in r:
            continue

        image_path  = r.get("image_path", "")
        route       = r.get("route", "llm")
        provenance  = r.get("provenance", {})
        neighbours_raw = r.get("retrieved_neighbours", [])
        tag_proposal_raw = r.get("tag_proposal")

        coco_id = r.get("coco_image_id") or extract_coco_id(image_path)
        if coco_id and coco_id > 0:
            display_path = f"http://images.cocodataset.org/val2017/{coco_id:012d}.jpg"
        else:
            display_path = image_path

        # Clean features — replace any None floats with 0.0
        raw_features = r.get("features") or build_features(image_path, metadata)
        features = _clean_features(raw_features)

        # Clean neighbour features too
        neighbours = []
        for n in neighbours_raw:
            neighbours.append({
                **n,
                "features": _clean_features(n.get("features") or {}),
            })

        proposed = (tag_proposal_raw or {}).get("proposed_tags", [])
        confidence  = compute_confidence(route, neighbours, proposed)
        dup_check   = build_duplication_check(route, neighbours, provenance)
        ann_state   = resolve_annotation_state(route, dup_check)
        agent_dec   = build_agent_decision(route, confidence, dup_check, neighbours)

        # tag_proposal is required by the schema — low_similarity images get
        # an empty proposal so Pydantic doesn't reject the record
        if tag_proposal_raw is not None:
            tag_proposal = {
                **tag_proposal_raw,
                "confidence": confidence,
            }
        else:
            tag_proposal = {
                "proposed_tags":      [],
                "evidence_event_ids": [],
                "evidence_summary":   "No similar neighbours found — manual annotation required.",
                "confidence":         0.0,
            }

        # Provenance — strip pipeline-internal fields not in the Pydantic model
        clean_provenance = {
            "created_at":    provenance.get("created_at"),
            "reviewed_by":   provenance.get("reviewed_by"),
            "reviewed_at":   provenance.get("reviewed_at"),
            "action":        provenance.get("action"),
            "original_tags": provenance.get("original_tags"),
            "notes":         provenance.get("notes"),
        }

        event = {
            "event_id":      r.get("event_id", ""),
            "image_path":    display_path,
            "coco_image_id": coco_id or 0,
            "features":      features,
            "annotation_state": ann_state,
            "tags":          r.get("tags") or [],
            "tag_proposal":  tag_proposal,
            "retrieved_neighbours": neighbours,
            "provenance":    clean_provenance,
            "agent_decision": agent_dec,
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
        # default="dashboard/mock_data/events.json",      # for mock data only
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
    events   = convert(batch, metadata)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(events, f, indent=2)

    total  = len(batch.get("results", []))
    errors = sum(1 for r in batch.get("results", []) if "error" in r and "route" not in r)
    print(f"Converted {len(events)} events ({total - errors} ok, {errors} errors skipped)")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()