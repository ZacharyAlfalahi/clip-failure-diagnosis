""" Generate mock event data with 3-stage agent pipeline routing.

Produces ~100 events with plausible features, tag proposals,
retrieval neighbours, and structured agent decisions. Uses real
COCO val2017 image IDs so thumbnails load from the COCO CDN.

Pipeline stages:
  1. Quality Gate — checks resolution + detection coverage
  2. Duplication Check — flags near-duplicates and rare cases
  3. Tag Trust — evaluates LLM confidence + tag agreement
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from dashboard.config import (
    DUPLICATE_THRESHOLD,
    QUALITY_MAX_COVERAGE,
    QUALITY_MIN_COVERAGE,
    QUALITY_MIN_HEIGHT,
    QUALITY_MIN_WIDTH,
    RARE_THRESHOLD,
    TAG_AGREEMENT_HIGH,
    TAG_AGREEMENT_LOW,
    TAG_CONFIDENCE_HIGH,
    TAG_CONFIDENCE_LOW,
)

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

# Typical COCO val2017 resolutions
TYPICAL_WIDTHS = [640, 480, 500, 375, 612, 426, 640, 480]
TYPICAL_HEIGHTS = [480, 640, 375, 500, 612, 640, 427, 360]

NUM_EVENTS = 100
OUTPUT_PATH = Path(__file__).parent / "events.json"

# Duplicate cluster definitions: indices of events that will be near-duplicates
DUPLICATE_CLUSTERS = [
    [3, 4, 5],
    [20, 21],
    [45, 46, 47],
    [78, 79],
]


def generate_features():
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


def generate_image_quality(features, force_fail=False):
    """ Generate image quality metrics for Stage 1."""
    if force_fail:
        width = random.choice([120, 150, 160, 180])
        height = random.choice([90, 100, 130, 140])
    else:
        idx = random.randint(0, len(TYPICAL_WIDTHS) - 1)
        width = TYPICAL_WIDTHS[idx]
        height = TYPICAL_HEIGHTS[idx]

    # Realistic coverage: objects overlap, so total coverage << sum of individual areas
    raw = features["object_count"] * features["avg_object_area"]
    detection_coverage = round(min(raw * 0.15, 0.85), 4)

    return {
        "image_width": width,
        "image_height": height,
        "detection_coverage": detection_coverage,
    }


def run_quality_gate(quality_metrics, features):
    """ Stage 1: Check image quality. Returns (passed, reason)."""
    w = quality_metrics["image_width"]
    h = quality_metrics["image_height"]
    cov = quality_metrics["detection_coverage"]
    oc = features["object_count"]

    if w < QUALITY_MIN_WIDTH or h < QUALITY_MIN_HEIGHT:
        return False, f"Resolution too low ({w}x{h}), minimum is {QUALITY_MIN_WIDTH}x{QUALITY_MIN_HEIGHT}"
    if oc == 0:
        return False, "No objects detected in image"
    if cov < QUALITY_MIN_COVERAGE:
        return False, f"Detection coverage too low ({cov:.4f}), minimum is {QUALITY_MIN_COVERAGE}"
    if cov > QUALITY_MAX_COVERAGE:
        return False, f"Detection coverage anomalously high ({cov:.4f}), maximum is {QUALITY_MAX_COVERAGE}"
    return True, ""


def run_duplication_check(event_idx, neighbours):
    """ Stage 2: Check for near-duplicates and rare cases."""
    cluster_map = {}
    for cluster_idx, members in enumerate(DUPLICATE_CLUSTERS):
        for m in members:
            cluster_map[m] = f"cluster_{cluster_idx:02d}"

    if not neighbours:
        return {
            "status": "rare_case",
            "cluster_id": None,
            "max_similarity": 0.0,
            "avg_similarity": 0.0,
            "num_above_threshold": 0,
        }

    similarities = [n["similarity_score"] for n in neighbours]
    max_sim = max(similarities)
    avg_sim = sum(similarities) / len(similarities)
    num_above = sum(1 for s in similarities if s >= DUPLICATE_THRESHOLD)

    if event_idx in cluster_map:
        return {
            "status": "near_duplicate",
            "cluster_id": cluster_map[event_idx],
            "max_similarity": round(max_sim, 3),
            "avg_similarity": round(avg_sim, 3),
            "num_above_threshold": num_above,
        }

    if max_sim < RARE_THRESHOLD and len(neighbours) < 2:
        return {
            "status": "rare_case",
            "cluster_id": None,
            "max_similarity": round(max_sim, 3),
            "avg_similarity": round(avg_sim, 3),
            "num_above_threshold": 0,
        }

    return {
        "status": "pass",
        "cluster_id": None,
        "max_similarity": round(max_sim, 3),
        "avg_similarity": round(avg_sim, 3),
        "num_above_threshold": num_above,
    }


def compute_tag_agreement(event_tags, neighbour_events):
    """ Compute Jaccard similarity between proposed tags and neighbour consensus."""
    if not neighbour_events:
        return 0.0
    neighbour_tags = set()
    for n in neighbour_events:
        for t in n.get("proposed_tags", []):
            neighbour_tags.add(t)
    event_set = set(event_tags)
    if not event_set and not neighbour_tags:
        return 1.0
    if not event_set or not neighbour_tags:
        return 0.0
    intersection = event_set & neighbour_tags
    union = event_set | neighbour_tags
    return round(len(intersection) / len(union), 3)


def run_tag_trust(confidence, tag_agreement):
    """ Stage 3: Evaluate tag trust based on confidence and agreement."""
    if confidence >= TAG_CONFIDENCE_HIGH and tag_agreement >= TAG_AGREEMENT_HIGH:
        status = "auto_accept"
        reasoning = (
            f"High confidence ({confidence:.2f}) with strong tag agreement ({tag_agreement:.2f}). "
            "Proposed tags align with retrieved evidence."
        )
    elif confidence < TAG_CONFIDENCE_LOW or tag_agreement < TAG_AGREEMENT_LOW:
        status = "tag_conflict"
        reasons = []
        if confidence < TAG_CONFIDENCE_LOW:
            reasons.append(f"low confidence ({confidence:.2f})")
        if tag_agreement < TAG_AGREEMENT_LOW:
            reasons.append(f"low tag agreement ({tag_agreement:.2f})")
        reasoning = (
            f"Tag conflict detected: {', '.join(reasons)}. "
            "Proposed tags may not match established patterns."
        )
    else:
        status = "human_review"
        if confidence >= TAG_CONFIDENCE_HIGH and tag_agreement < TAG_AGREEMENT_HIGH:
            reasoning = (
                f"High confidence ({confidence:.2f}) but insufficient tag agreement ({tag_agreement:.2f}). "
                "Proposed tags may diverge from neighbour consensus. Requires human verification."
            )
        elif confidence < TAG_CONFIDENCE_HIGH and tag_agreement >= TAG_AGREEMENT_HIGH:
            reasoning = (
                f"Good tag agreement ({tag_agreement:.2f}) but moderate confidence ({confidence:.2f}). "
                "Tags are consistent with neighbours but model certainty is limited. Requires human verification."
            )
        else:
            reasoning = (
                f"Confidence ({confidence:.2f}) and tag agreement ({tag_agreement:.2f}) are within review range. "
                "Neither metric is strong enough for auto-acceptance. Requires human verification."
            )
    return {
        "status": status,
        "tag_agreement": tag_agreement,
        "confidence": round(confidence, 3),
        "reasoning": reasoning,
    }


def propose_tags(features):
    tags = []
    oc = features["object_count"]
    area = features["avg_object_area"]
    density = features["scene_density"]
    cats = features["unique_categories"]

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

    return list(set(tags)) or ["SPARSE_SCENE"]


def derive_final_decision(quality_result, duplication_result, tag_trust_result):
    """ Derive the final agent decision from the 3 pipeline stages."""
    if not quality_result["passed"]:
        return "discard", quality_result["reason"]

    if duplication_result["status"] == "near_duplicate":
        return "send_to_review", (
            f"Near-duplicate detected (max similarity: {duplication_result['max_similarity']:.2f}). "
            f"Part of {duplication_result['cluster_id']}. Human review required to decide which to keep."
        )

    if duplication_result["status"] == "rare_case":
        return "send_to_review", (
            f"Rare case — few similar images found (max similarity: {duplication_result['max_similarity']:.2f}). "
            "Human review required to assess value."
        )

    if tag_trust_result["status"] == "auto_accept":
        return "auto_accept", tag_trust_result["reasoning"]

    if tag_trust_result["status"] == "tag_conflict":
        return "send_to_review", tag_trust_result["reasoning"]

    return "send_to_review", tag_trust_result["reasoning"]


def derive_annotation_state(quality_result, duplication_result, tag_trust_result):
    """ Map pipeline results to annotation state."""
    if not quality_result["passed"]:
        return "human_review"
    if duplication_result["status"] == "near_duplicate":
        return "near_duplicate"
    if duplication_result["status"] == "rare_case":
        return "rare_case"
    if tag_trust_result["status"] == "auto_accept":
        return "auto_accepted"
    return "human_review"


def generate_events():
    events = []

    # Build cluster membership set for fast lookup
    cluster_members = set()
    for members in DUPLICATE_CLUSTERS:
        cluster_members.update(members)

    # Indices that will fail quality gate (~5%)
    quality_fail_indices = set(random.sample(range(NUM_EVENTS), k=5))

    for i, coco_id in enumerate(COCO_VAL2017_IDS[:NUM_EVENTS]):
        event_id = f"evt_{i:04d}"
        features = generate_features()
        tags = propose_tags(features)
        confidence = round(random.uniform(0.05, 0.98), 3)

        force_quality_fail = i in quality_fail_indices
        quality_metrics = generate_image_quality(features, force_fail=force_quality_fail)

        event = {
            "event_id": event_id,
            "image_path": f"http://images.cocodataset.org/val2017/{coco_id:012d}.jpg",
            "coco_image_id": coco_id,
            "features": features,
            "tags": [],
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
            "_index": i,
            "_quality_metrics": quality_metrics,
            "_confidence": confidence,
        }
        events.append(event)

    # Backfill neighbours with cluster-aware similarity scores
    for event in events:
        idx = event["_index"]
        oc = event["features"]["object_count"]

        # Find which cluster this event belongs to (if any)
        event_cluster = None
        for members in DUPLICATE_CLUSTERS:
            if idx in members:
                event_cluster = members
                break

        neighbours = []
        if event_cluster:
            # Cluster members get high similarity to each other
            for member_idx in event_cluster:
                if member_idx != idx and member_idx < len(events):
                    neighbours.append({
                        "event_id": events[member_idx]["event_id"],
                        "similarity_score": round(random.uniform(0.96, 0.99), 3),
                        "features": events[member_idx]["features"],
                    })
            # Add one non-cluster neighbour with lower similarity
            candidates = [
                e for e in events
                if e["_index"] not in (event_cluster + [idx])
                and abs(e["features"]["object_count"] - oc) <= 3
            ]
            if candidates:
                n = random.choice(candidates)
                neighbours.append({
                    "event_id": n["event_id"],
                    "similarity_score": round(random.uniform(0.50, 0.80), 3),
                    "features": n["features"],
                })
        else:
            # Normal neighbour selection — vary similarity and count
            candidates = [
                e for e in events
                if e["event_id"] != event["event_id"]
                and abs(e["features"]["object_count"] - oc) <= 3
            ]

            # ~5% of events get sparse/distant neighbours (rare case candidates)
            if random.random() < 0.05 and candidates:
                n = random.choice(candidates)
                neighbours.append({
                    "event_id": n["event_id"],
                    "similarity_score": round(random.uniform(0.15, 0.35), 3),
                    "features": n["features"],
                })
            else:
                # Some events get high-agreement neighbours (auto_accept candidates)
                high_agreement = random.random() < 0.20
                num_neighbours = random.randint(2, 4)
                sample_neighbours = random.sample(candidates, k=min(num_neighbours, len(candidates)))
                for n in sample_neighbours:
                    if high_agreement:
                        sim = round(random.uniform(0.70, 0.92), 3)
                    else:
                        sim = round(random.uniform(0.45, 0.88), 3)
                    neighbours.append({
                        "event_id": n["event_id"],
                        "similarity_score": sim,
                        "features": n["features"],
                    })

        event["retrieved_neighbours"] = neighbours
        event["tag_proposal"]["evidence_event_ids"] = [n["event_id"] for n in neighbours]

    # Run the 3-stage pipeline for each event
    for event in events:
        idx = event["_index"]
        features = event["features"]
        quality_metrics = event["_quality_metrics"]
        confidence = event["_confidence"]

        # Stage 1: Quality Gate
        passed, reason = run_quality_gate(quality_metrics, features)
        quality_result = {
            "passed": passed,
            "reason": reason,
            "metrics": quality_metrics,
        }

        # Stage 2: Duplication Check
        duplication_result = run_duplication_check(idx, event["retrieved_neighbours"])

        # Stage 3: Tag Trust
        neighbour_tag_data = []
        for n in event["retrieved_neighbours"]:
            n_event = next((e for e in events if e["event_id"] == n["event_id"]), None)
            if n_event:
                neighbour_tag_data.append({"proposed_tags": n_event["tag_proposal"]["proposed_tags"]})
        tag_agreement = compute_tag_agreement(event["tag_proposal"]["proposed_tags"], neighbour_tag_data)
        tag_trust_result = run_tag_trust(confidence, tag_agreement)

        # Derive final decision
        decision, reasoning = derive_final_decision(quality_result, duplication_result, tag_trust_result)
        state = derive_annotation_state(quality_result, duplication_result, tag_trust_result)

        # Compute overall confidence from stage outputs
        if not passed:
            overall_confidence = 0.1
        elif duplication_result["status"] != "pass":
            overall_confidence = round(1.0 - duplication_result["max_similarity"], 3)
        else:
            overall_confidence = confidence

        event["annotation_state"] = state
        if state == "auto_accepted":
            event["tags"] = event["tag_proposal"]["proposed_tags"]

        event["agent_decision"] = {
            "decision": decision,
            "confidence": overall_confidence,
            "reasoning": reasoning,
            "quality_check": quality_result,
            "duplication_check": duplication_result,
            "tag_trust": tag_trust_result,
        }

        # Clean up temporary keys
        del event["_index"]
        del event["_quality_metrics"]
        del event["_confidence"]

    return events


def main():
    random.seed(42)
    events = generate_events()
    OUTPUT_PATH.write_text(json.dumps(events, indent=2))

    states = {}
    for e in events:
        s = e["annotation_state"]
        states[s] = states.get(s, 0) + 1

    decisions = {}
    for e in events:
        d = e["agent_decision"]["decision"]
        decisions[d] = decisions.get(d, 0) + 1

    print(f"Generated {len(events)} events -> {OUTPUT_PATH}")
    print("\nAnnotation states:")
    for state, count in sorted(states.items()):
        print(f"  {state}: {count}")
    print("\nAgent decisions:")
    for decision, count in sorted(decisions.items()):
        print(f"  {decision}: {count}")

    # Show duplicate clusters
    print("\nDuplicate clusters:")
    for e in events:
        cid = e["agent_decision"]["duplication_check"].get("cluster_id")
        if cid:
            print(f"  {e['event_id']} -> {cid}")


if __name__ == "__main__":
    main()
