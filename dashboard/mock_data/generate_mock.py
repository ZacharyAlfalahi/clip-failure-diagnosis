"""Generate mock event data from COCO-like annotation statistics.

Produces ~100 events with plausible features, tag proposals,
and simulated retrieval neighbours. Uses real COCO val2017 image IDs
so thumbnails load from the COCO CDN.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

CONTROLLED_VOCABULARY = [
    "CROWDED_SCENE", "SPARSE_SCENE", "NEAR_DUPLICATE",
    "RARE_COMPOSITION", "HIGH_DENSITY", "LOW_DENSITY",
    "SINGLE_DOMINANT_OBJECT", "MULTI_CATEGORY", "UNIFORM_SCALE",
    "MIXED_SCALE", "OCCLUDED_OBJECTS", "SMALL_OBJECTS_DOMINANT",
]

COCO_CATEGORIES = [
    "person", "car", "chair", "dog", "cat", "bicycle", "truck",
    "bird", "boat", "horse", "umbrella", "backpack", "handbag",
    "bottle", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "pizza", "cell phone", "laptop", "book",
    "clock", "vase", "potted plant", "bed", "dining table", "toilet",
    "tv", "microwave", "oven", "toaster", "sink", "refrigerator",
]

# Real COCO val2017 image IDs (these actually exist on the CDN)
COCO_VAL2017_IDS = [
    139, 285, 632, 1268, 1503, 1761, 2006, 2261, 2587, 2685,
    3255, 3553, 4134, 4395, 5037, 5503, 5529, 5802, 6040, 6723,
    6818, 7088, 7278, 7386, 7816, 8021, 8277, 8532, 8690, 8844,
    9400, 9448, 9590, 9769, 9891, 10092, 10583, 10764, 10977, 11122,
    11615, 11760, 11813, 12062, 12120, 12670, 13004, 13177, 13291, 13348,
    13597, 13923, 14038, 14439, 14831, 15272, 15335, 15497, 15660, 15956,
    16228, 16439, 16502, 16958, 17178, 17379, 17436, 17627, 17714, 17899,
    18150, 18380, 18519, 18737, 18833, 19109, 19221, 19432, 19786, 19924,
    20247, 20553, 20571, 20830, 21167, 21503, 21619, 21903, 22371, 22396,
    22479, 22623, 22935, 23034, 23126, 23230, 23781, 24021, 24242, 24419,
]

NUM_EVENTS = 100
OUTPUT_PATH = Path(__file__).parent / "events.json"


def generate_features() -> dict:
    object_count = random.choices(
        range(1, 30),
        weights=[10 if i < 5 else 5 if i < 10 else 2 for i in range(29)],
        k=1,
    )[0]
    num_categories = min(object_count, random.randint(1, min(8, object_count)))
    categories = random.sample(COCO_CATEGORIES, k=num_categories)
    avg_area = random.uniform(0.01, 0.4)
    scene_density = object_count * avg_area

    return {
        "object_count": object_count,
        "avg_object_area": round(avg_area, 4),
        "scene_density": round(scene_density, 4),
        "unique_categories": categories,
    }


def propose_tags(features: dict) -> list[str]:
    tags = []
    oc = features["object_count"]
    area = features["avg_object_area"]
    cats = features["unique_categories"]
    density = features["scene_density"]

    if oc > 10:
        tags.append("CROWDED_SCENE")
    elif oc <= 3:
        tags.append("SPARSE_SCENE")

    if density > 2.0:
        tags.append("HIGH_DENSITY")
    elif density < 0.3:
        tags.append("LOW_DENSITY")

    if oc == 1:
        tags.append("SINGLE_DOMINANT_OBJECT")

    if len(cats) >= 4:
        tags.append("MULTI_CATEGORY")

    if area < 0.05:
        tags.append("SMALL_OBJECTS_DOMINANT")

    if oc > 1:
        if area > 0.2:
            tags.append("UNIFORM_SCALE")
        elif area < 0.08 and oc > 5:
            tags.append("MIXED_SCALE")

    if random.random() < 0.08:
        tags.append("RARE_COMPOSITION")
    if random.random() < 0.06:
        tags.append("OCCLUDED_OBJECTS")
    if random.random() < 0.05:
        tags.append("NEAR_DUPLICATE")

    return list(set(tags)) or ["SPARSE_SCENE"]


AUTO_ACCEPT_THRESHOLD = 0.80
HUMAN_REVIEW_THRESHOLD = 0.50
EDGE_CASE_THRESHOLD = 0.30


def _generate_agent_decision(state: str, confidence: float) -> dict:
    """ Generate a fabricated agent decision based on routing state and confidence."""
    if state == "auto_accepted":
        decision = "auto_accept"
        reasoning = (
            f"High confidence ({confidence:.2f}) in tag proposal. "
            "All proposed tags align with retrieved evidence and known patterns."
        )
    elif state == "discarded":
        decision = "discard"
        reasoning = (
            f"Very low confidence ({confidence:.2f}). "
            "Image features do not match any established annotation patterns. "
            "Suggest removal from annotation pipeline."
        )
    else:
        decision = "send_to_review"
        reasoning = (
            f"Confidence ({confidence:.2f}) below auto-accept threshold. "
            "Tag proposal requires human verification against retrieved evidence."
        )
    return {
        "reasoning": reasoning,
        "decision": decision,
        "confidence": round(confidence, 3),
    }


def generate_events() -> list[dict]:
    events = []

    for i, coco_id in enumerate(COCO_VAL2017_IDS[:NUM_EVENTS]):
        event_id = f"evt_{i:04d}"
        features = generate_features()
        tags = propose_tags(features)

        # Generate agent confidence, then route deterministically via thresholds
        confidence = round(random.uniform(0.05, 0.98), 3)

        if confidence >= AUTO_ACCEPT_THRESHOLD:
            state = "auto_accepted"
        elif confidence >= HUMAN_REVIEW_THRESHOLD:
            state = "human_review"
        elif confidence >= EDGE_CASE_THRESHOLD:
            state = "edge_case"
        else:
            state = "discarded"

        agent_decision = _generate_agent_decision(state, confidence)

        event = {
            "event_id": event_id,
            "image_path": f"http://images.cocodataset.org/val2017/{coco_id:012d}.jpg",
            "coco_image_id": coco_id,
            "features": features,
            "annotation_state": state,
            "tags": tags if state == "auto_accepted" else [],
            "tag_proposal": {
                "proposed_tags": tags,
                "evidence_event_ids": [],
                "evidence_summary": f"Based on {features['object_count']} objects across {len(features['unique_categories'])} categories.",
                "confidence": confidence,
            },
            "retrieved_neighbours": [],
            "provenance": {
                "created_at": f"2026-02-{random.randint(10, 16):02d}T{random.randint(8, 22):02d}:{random.randint(0, 59):02d}:00",
                "reviewed_by": None,
                "reviewed_at": None,
                "action": None,
                "original_tags": None,
                "notes": None,
            },
            "agent_decision": agent_decision,
        }
        events.append(event)

    # Backfill neighbours
    for event in events:
        oc = event["features"]["object_count"]
        candidates = [
            e for e in events
            if e["event_id"] != event["event_id"]
            and abs(e["features"]["object_count"] - oc) <= 3
        ]
        neighbours = random.sample(candidates, k=min(3, len(candidates)))
        event["retrieved_neighbours"] = [
            {
                "event_id": n["event_id"],
                "similarity_score": round(random.uniform(0.65, 0.95), 3),
                "features": n["features"],
            }
            for n in neighbours
        ]
        event["tag_proposal"]["evidence_event_ids"] = [
            n["event_id"] for n in neighbours
        ]

    return events


def main():
    random.seed(42)
    events = generate_events()
    OUTPUT_PATH.write_text(json.dumps(events, indent=2))

    states = {}
    for e in events:
        s = e["annotation_state"]
        states[s] = states.get(s, 0) + 1

    print(f"Generated {len(events)} events -> {OUTPUT_PATH}")
    for state, count in sorted(states.items()):
        print(f"  {state}: {count}")


if __name__ == "__main__":
    main()
