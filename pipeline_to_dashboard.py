"""
Convert pipeline batch_results.json to dashboard Event schema.

Integrated pipeline v3.0 — combines interpretability signals with
agentic routing decisions from dashboard/agent.py.

Decision source priority:
  1. agent_result (from run_failure_agent_pipeline) — used when present
  2. Fallback deterministic derivation — used for success cases and errors
"""

import json
import os
import pickle
from pathlib import Path


def load_metadata(metadata_path: str) -> dict:
    p = Path(metadata_path)
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    return {}


def _build_metadata_index(metadata: dict) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for data in metadata.values():
        path = data.get("image_path", "")
        if path:
            index[os.path.basename(path)] = data
    return index


def _lookup_metadata(image_path: str, meta_index: dict) -> dict | None:
    return meta_index.get(os.path.basename(image_path))


def _safe_float(v, default: float = 0.0) -> float:
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


VALID_ANNOTATION_STATES = {
    "pending", "auto_accepted", "human_review", "edge_case",
    "reviewed", "discarded", "auto_failure_tagged",
    "novel_failure", "failure_confirmed",
}
VALID_DECISIONS = {
    "auto_accept", "send_to_review", "discard",
    "auto_failure_tag", "novel_failure_review",
}
VALID_RETRIEVAL_ROUTES = {"history", "llm", "low_similarity"}
VALID_TAG_TRUST_STATUSES = {"auto_accept", "human_review", "tag_conflict"}

try:
    from dashboard.config import CONTROLLED_VOCABULARY
except ImportError:
    CONTROLLED_VOCABULARY = [
        "ZERO_SHOT_CONFUSION", "FINE_GRAINED_CONFUSION", "SCALE_MISMATCH",
        "LOW_TEXTURE_REGION", "LIGHTING_EXTREME", "OOD_FAILURE", "BOUNDARY_FAILURE",
    ]


def _sanitise_tags(tags: list) -> list:
    return [t for t in (tags or []) if t in CONTROLLED_VOCABULARY]


def build_features(image_path: str, meta_index: dict) -> dict:
    data = _lookup_metadata(image_path, meta_index)
    unique_cats = []
    if data:
        detections = data.get("detections", [])
        unique_cats = list({d.get("label", "") for d in detections if d.get("label")})
    return {
        "object_count": len(unique_cats),
        "avg_object_area": 0.0,
        "scene_density": 0.0,
        "unique_categories": unique_cats,
    }


def build_quality_metrics(image_path: str, meta_index: dict) -> dict:
    data = _lookup_metadata(image_path, meta_index)
    width, height = 0, 0
    if data:
        img_meta = data.get("metadata", {})
        width = img_meta.get("width", 0) or 0
        height = img_meta.get("height", 0) or 0
    return {"image_width": width, "image_height": height, "detection_coverage": 0.0}


def _build_agent_decision(result: dict) -> dict:
    """Build AgentDecision-compatible dict from agent_result or fallback."""

    agent = result.get("agent_result") or {}
    is_failure = bool(result.get("is_failure_candidate", False))
    signals = result.get("model_signals", {}) or {}
    clip_conf = _safe_float(signals.get("clip_confidence"), 0.5)

    # Decision fields — prefer agent result
    decision = agent.get("decision", "auto_accept" if not is_failure else "send_to_review")
    if decision not in VALID_DECISIONS:
        decision = "send_to_review" if is_failure else "auto_accept"

    confidence = _safe_float(agent.get("confidence"), round(1.0 - clip_conf, 4))
    reasoning = agent.get("reasoning", "")
    llm_confidence = _safe_float(agent.get("llm_confidence"), confidence)
    quality_score = _safe_float(agent.get("quality_score"), round(clip_conf, 4))
    evidence_strength = _safe_float(agent.get("evidence_strength"), confidence)

    # Annotation state — prefer agent result
    annotation_state = result.get("annotation_state", "")
    if annotation_state not in VALID_ANNOTATION_STATES:
        annotation_state = "auto_accepted" if not is_failure else "human_review"

    # Nested objects — use agent result structure if available
    raw_quality = agent.get("quality_check", {})
    if isinstance(raw_quality, dict) and "passed" in raw_quality:
        quality_check = {
            "passed": bool(raw_quality.get("passed", True)),
            "reason": raw_quality.get("reason", ""),
            "metrics": {
                "image_width": int(raw_quality.get("metrics", {}).get("image_width", 0)),
                "image_height": int(raw_quality.get("metrics", {}).get("image_height", 0)),
                "detection_coverage": _safe_float(raw_quality.get("metrics", {}).get("detection_coverage", 0.0)),
            }
        }
    else:
        quality_check = {"passed": True, "reason": "", "metrics": {
            "image_width": 0, "image_height": 0, "detection_coverage": 0.0,
        }}

    raw_route = agent.get("retrieval_route", {})
    if isinstance(raw_route, dict):
        route_val = raw_route.get("route", result.get("route", "low_similarity"))
    else:
        route_val = result.get("route", "low_similarity")
    if route_val not in VALID_RETRIEVAL_ROUTES:
        route_val = "low_similarity"

    retrieval_route = {
        "status": "pass",
        "cluster_id": None,
        "max_similarity": _safe_float(raw_route.get("max_similarity") if isinstance(raw_route, dict) else None),
        "avg_similarity": _safe_float(raw_route.get("avg_similarity") if isinstance(raw_route, dict) else None),
        "num_above_threshold": int(raw_route.get("num_above_threshold", 0) if isinstance(raw_route, dict) else 0),
        "route": route_val,
        "history_cos_sim": raw_route.get("history_cos_sim") if isinstance(raw_route, dict) else None,
    }

    raw_trust = agent.get("tag_trust", {})
    if isinstance(raw_trust, dict):
        trust_status = raw_trust.get("status", "human_review")
        if trust_status not in VALID_TAG_TRUST_STATUSES:
            trust_status = "human_review"
        tag_trust = {
            "status": trust_status,
            "tag_agreement": _safe_float(raw_trust.get("tag_agreement")),
            "confidence": _safe_float(raw_trust.get("confidence"), confidence),
            "reasoning": raw_trust.get("reasoning", reasoning),
        }
    else:
        tag_trust = {
            "status": "human_review" if is_failure else "auto_accept",
            "tag_agreement": 0.0,
            "confidence": confidence,
            "reasoning": reasoning,
        }

    return {
        "annotation_state": annotation_state,
        "agent_decision": {
            "decision": decision,
            "confidence": min(max(confidence, 0.0), 1.0),
            "reasoning": reasoning,
            "llm_confidence": min(max(llm_confidence, 0.0), 1.0),
            "quality_score": min(max(quality_score, 0.0), 1.0),
            "evidence_strength": min(max(evidence_strength, 0.0), 1.0),
            "quality_check": quality_check,
            "retrieval_route": retrieval_route,
            "tag_trust": tag_trust,
        },
    }


def _build_tag_proposal(result: dict) -> dict:
    """Build TagProposal from failure_diagnosis or interpretability."""
    diagnosis = result.get("failure_diagnosis") or {}
    tags = _sanitise_tags(diagnosis.get("tags", []))

    # Prefer LLM causal summary, fall back to remediation summary
    causal_summary = diagnosis.get("causal_summary", "")
    interp = result.get("interpretability") or {}
    remediation_steps = interp.get("remediation_steps", [])

    if causal_summary:
        evidence_summary = causal_summary
    elif remediation_steps:
        step_strs = [
            f"{s.get('priority', i+1)}. {s.get('description', '')}"
            for i, s in enumerate(remediation_steps[:3])
        ]
        evidence_summary = "Recommended actions: " + " | ".join(step_strs)
    else:
        evidence_summary = diagnosis.get("summary", "No remediation available.")

    return {
        "proposed_tags": tags,
        "evidence_event_ids": [str(e) for e in diagnosis.get("evidence_ids", [])],
        "evidence_summary": evidence_summary[:500],
        "confidence": 0.9 if tags else 0.5,
    }


def _build_failure_diagnosis(result: dict) -> dict | None:
    diagnosis = result.get("failure_diagnosis")
    if not diagnosis:
        return None
    tags = _sanitise_tags(diagnosis.get("tags", []))

    # Merge agent severity if available
    agent = result.get("agent_result") or {}
    severity = _safe_float(
        agent.get("severity") or diagnosis.get("severity"), 0.0
    )

    return {
        "failure_tags": tags,
        "evidence_ids": diagnosis.get("evidence_ids", []),
        "contrastive_ids": diagnosis.get("contrastive_ids", []),
        "causal_summary": diagnosis.get(
            "causal_summary",
            diagnosis.get("summary", "")
        ),
        "severity": min(float(severity), 1.0),
        "schema_version": "2.0",
        "route": result.get("route", "interpretability"),
    }


def convert(batch: dict, metadata: dict) -> list[dict]:
    """Convert batch_results.json to dashboard event dicts."""
    results = batch.get("results", [])
    meta_index = _build_metadata_index(metadata)
    events = []

    for r in results:
        if r.get("route") == "error" and "model_signals" not in r:
            continue

        image_path = r.get("image_path", "")
        event_id = r.get("event_id", "")

        features = build_features(image_path, meta_index)
        quality_metrics = build_quality_metrics(image_path, meta_index)
        decision_block = _build_agent_decision(r)
        tag_proposal = _build_tag_proposal(r)
        failure_diagnosis = _build_failure_diagnosis(r)

        raw_signals = r.get("model_signals") or {}
        model_signals = {
            "clip_confidence": _safe_float(raw_signals.get("clip_confidence")),
            "clip_entropy": _safe_float(raw_signals.get("clip_entropy")),
            "clip_neighbourhood_purity": _safe_float(raw_signals.get("clip_neighbourhood_purity")),
            "clip_margin": _safe_float(raw_signals.get("clip_margin")),
            "zero_shot_fail": bool(raw_signals.get("zero_shot_fail", False)),
            "clip_entropy_fail": bool(raw_signals.get("clip_entropy_fail", False)),
            "clip_margin_fail": bool(raw_signals.get("clip_margin_fail", False)),
            "sam_iou_score": 0.0,
            "sam_stability_score": 0.0,
            "sam_boundary_ambiguity": 0.0,
            "no_mask_fail": False,
            "low_detection_confidence": False,
            "spatial_semantic_consistency": _safe_float(raw_signals.get("spatial_semantic_consistency")),
            "spatial_semantic_inconsistent": bool(raw_signals.get("spatial_semantic_inconsistent", False)),
            "coverage_detection_consistency": 0.0,
            "coverage_detection_inconsistent": False,
            "structure_embedding_inconsistent": False,
            "scene_consistency_score": _safe_float(raw_signals.get("scene_consistency_score")),
            "clip_retrieval_instability": raw_signals.get("clip_retrieval_instability"),
        } if raw_signals else None

        event = {
            "event_id": event_id,
            "image_path": image_path,
            "coco_image_id": 0,
            "features": features,
            "annotation_state": decision_block["annotation_state"],
            "tags": tag_proposal["proposed_tags"],
            "tag_proposal": tag_proposal,
            "retrieved_neighbours": [],
            "provenance": {
                "created_at": r.get("timestamp", ""),
                "reviewed_by": None,
                "reviewed_at": None,
                "action": None,
                "original_tags": [],
                "notes": None,
            },
            "agent_decision": decision_block["agent_decision"],
            "model_signals": model_signals,
            "cross_model_disagreement": r.get("cross_model_disagreement"),
            "failure_diagnosis": failure_diagnosis,
            "_interpretability": r.get("interpretability"),
            "_agent_route": (r.get("agent_result") or {}).get("route", r.get("route", "")),
            "_agent_severity": _safe_float((r.get("agent_result") or {}).get("severity")),
            "_is_failure": bool(r.get("is_failure_candidate", False)),
            "_ground_truth_label": (
                (r.get("features") or {}).get("ground_truth_label", "")
                or _safe_float(None) and ""
            ),
        }
        events.append(event)

    n_failures = sum(1 for e in events if e.get("_is_failure"))
    print(f"[Converter] {len(events)} events — {n_failures} failures, {len(events)-n_failures} successes.")
    return events


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", default="batch_results.json")
    parser.add_argument("-o", "--output", default="events.json")
    parser.add_argument("--metadata", default="image_metadata.pkl")
    args = parser.parse_args()

    with open(args.input) as f:
        batch = json.load(f)

    metadata = load_metadata(args.metadata)
    events = convert(batch, metadata)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(events, f, indent=2)
    print(f"[Converter] Written to '{args.output}'.")