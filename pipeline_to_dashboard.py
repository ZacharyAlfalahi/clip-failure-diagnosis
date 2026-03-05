"""Convert pipeline batch_results.json to dashboard Event schema (events.json)."""

import argparse
import json
import pickle
import re
from datetime import datetime
from pathlib import Path


def load_metadata(metadata_path: str) -> dict:
    """Load image_metadata.pkl if available."""
    p = Path(metadata_path)
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    return {}


def extract_coco_id(image_path: str) -> int:
    """Try to extract COCO image ID from filename (e.g. 000000000139.jpg -> 139)."""
    match = re.search(r"(\d{12})\.jpg", image_path)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)\.(?:jpg|jpeg|png)", image_path)
    if match:
        return int(match.group(1))
    return 0


def build_features(image_path: str, metadata: dict) -> dict:
    """Build Features dict from metadata, or sensible defaults."""
    # Try to find this image in metadata
    for key, data in metadata.items():
        if data.get("image_path", "") == image_path or str(key) in image_path:
            detections = data.get("detections", [])
            labels = [d.get("label", "") for d in detections]
            unique_cats = list(set(labels))
            object_count = len(detections)

            # Compute avg object area from bounding boxes if available
            areas = []
            img_meta = data.get("metadata", {})
            w = img_meta.get("width", 1)
            h = img_meta.get("height", 1)
            for d in detections:
                bbox = d.get("bounding_box", [0, 0, 0, 0])
                if len(bbox) == 4:
                    areas.append(bbox[2] * bbox[3])  # relative w*h
            avg_area = sum(areas) / max(len(areas), 1) if areas else 0.05

            return {
                "object_count": object_count,
                "avg_object_area": round(avg_area, 4),
                "scene_density": round(object_count * avg_area, 4),
                "unique_categories": unique_cats,
            }

    # Fallback: no metadata available
    return {
        "object_count": 0,
        "avg_object_area": 0.0,
        "scene_density": 0.0,
        "unique_categories": [],
    }


def route_to_state(route: str, tags: list) -> str:
    """Map pipeline route to dashboard annotation_state."""
    if "NEAR_DUPLICATE" in tags:
        return "near_duplicate"
    if "RARE_COMPOSITION" in tags:
        return "rare_case"
    if route == "history":
        return "auto_accepted"
    if route == "fast_path":
        return "auto_accepted"
    return "human_review"


def route_to_decision(route: str, tags: list) -> dict:
    """Build AgentDecision from pipeline route."""
    state = route_to_state(route, tags)

    if state == "auto_accepted":
        decision = "auto_accept"
        confidence = 0.85
        reasoning = f"Routed via {route} — high similarity match."
    elif state in ("near_duplicate", "rare_case"):
        decision = "send_to_review"
        confidence = 0.50
        reasoning = f"Flagged as {state.replace('_', ' ')} — needs human verification."
    else:
        decision = "send_to_review"
        confidence = 0.60
        reasoning = f"Routed via {route} — LLM tagging, review recommended."

    return {
        "decision": decision,
        "confidence": confidence,
        "reasoning": reasoning,
        "quality_check": {"passed": True, "reason": "", "metrics": {"image_width": 0, "image_height": 0, "detection_coverage": 0.0}},
        "duplication_check": {
            "status": "near_duplicate" if "NEAR_DUPLICATE" in tags else "pass",
            "cluster_id": None,
            "max_similarity": 0.0,
            "avg_similarity": 0.0,
            "num_above_threshold": 0,
        },
        "tag_trust": {
            "status": "auto_accept" if decision == "auto_accept" else "human_review",
            "tag_agreement": 0.0,
            "confidence": confidence,
            "reasoning": reasoning,
        },
    }


def convert(batch: dict, metadata: dict) -> list[dict]:
    """Convert pipeline batch output to dashboard Event list."""
    results = batch.get("results", [])
    events = []

    for i, r in enumerate(results):
        if r.get("status") != "ok":
            continue

        image_path = r["image_path"]
        tags = r.get("tags", [])
        evidence_ids = r.get("evidence_ids", [])
        summary = r.get("summary", "")
        route = r.get("route", "llm")

        coco_id = extract_coco_id(image_path)
        event_id = f"evt_{i:04d}"
        features = build_features(image_path, metadata)
        state = route_to_state(route, tags)

        # Build COCO CDN URL if we have an ID
        if coco_id > 0:
            display_path = f"http://images.cocodataset.org/val2017/{coco_id:012d}.jpg"
        else:
            display_path = image_path

        event = {
            "event_id": event_id,
            "image_path": display_path,
            "coco_image_id": coco_id,
            "features": features,
            "annotation_state": state,
            "tags": tags if state == "auto_accepted" else [],
            "tag_proposal": {
                "proposed_tags": tags,
                "evidence_event_ids": [f"evt_{eid:04d}" if isinstance(eid, int) else str(eid) for eid in evidence_ids],
                "evidence_summary": summary,
                "confidence": 0.85 if route in ("history", "fast_path") else 0.60,
            },
            "retrieved_neighbours": [],
            "provenance": {
                "created_at": datetime.now().isoformat(),
                "reviewed_by": None,
                "reviewed_at": None,
                "action": None,
                "original_tags": None,
                "notes": None,
            },
            "agent_decision": route_to_decision(route, tags),
        }
        events.append(event)

    return events


def main():
    parser = argparse.ArgumentParser(
        description="Convert pipeline batch output to dashboard Event schema."
    )
    parser.add_argument("input", help="Path to pipeline batch_results.json")
    parser.add_argument("-o", "--output", default="dashboard/mock_data/events.json", help="Output path for dashboard events.json")
    parser.add_argument("--metadata", default="image_metadata.pkl", help="Path to image_metadata.pkl (optional, enriches features)")
    args = parser.parse_args()

    with open(args.input) as f:
        batch = json.load(f)

    metadata = load_metadata(args.metadata)

    events = convert(batch, metadata)

    with open(args.output, "w") as f:
        json.dump(events, f, indent=2)

    ok = sum(1 for r in batch.get("results", []) if r.get("status") == "ok")
    err = sum(1 for r in batch.get("results", []) if r.get("status") == "error")
    print(f"Converted {len(events)} events ({ok} ok, {err} errors skipped)")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
