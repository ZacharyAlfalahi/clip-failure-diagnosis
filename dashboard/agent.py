""" Agent decision module — 3-stage pipeline routing with confidence computation.

Pipeline stages:
  1. Quality Gate — checks resolution + detection coverage
  2. Duplication Check — flags near-duplicates and rare cases
  3. Tag Trust — evaluates LLM confidence + tag agreement
"""

from __future__ import annotations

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

# ---- Weights for confidence computation ----
# LLM confidence = weighted combination of retrieval similarity and tag agreement
LLM_W_SIMILARITY = 0.6
LLM_W_TAG_AGREEMENT = 0.4

# Agent confidence = weighted combination of LLM confidence, quality score,
# and evidence strength. Duplication status only affects routing, not confidence.
AGENT_W_LLM_CONFIDENCE = 0.55
AGENT_W_QUALITY_SCORE = 0.20
AGENT_W_EVIDENCE_STRENGTH = 0.25


# ---------------------------------------------------------------------------
# Confidence computation
# ---------------------------------------------------------------------------

def compute_llm_confidence(avg_similarity: float, tag_agreement: float) -> float:
    """ Compute LLM confidence as weighted average of retrieval similarity and tag agreement.

    In the real pipeline, this replaces the random confidence value.
    Both inputs are in [0, 1].
    """
    raw = LLM_W_SIMILARITY * avg_similarity + LLM_W_TAG_AGREEMENT * tag_agreement
    return round(max(0.0, min(1.0, raw)), 4)


def compute_quality_score(quality_result: dict) -> float:
    """ Normalised quality score from Stage 1 output.

    1.0 if passed, otherwise scaled by how close metrics are to thresholds.
    """
    if quality_result["passed"]:
        return 1.0
    metrics = quality_result.get("metrics", {})
    w = metrics.get("image_width", 0)
    h = metrics.get("image_height", 0)
    w_ratio = min(w / max(QUALITY_MIN_WIDTH, 1), 1.0)
    h_ratio = min(h / max(QUALITY_MIN_HEIGHT, 1), 1.0)
    return round((w_ratio + h_ratio) / 2, 4)


def compute_evidence_strength(num_neighbours: int, avg_similarity: float) -> float:
    """ Signal strength from retrieval evidence.

    More neighbours with higher similarity = stronger evidence base.
    """
    count_signal = min(num_neighbours / 5.0, 1.0)
    return round(0.5 * count_signal + 0.5 * avg_similarity, 4)


def compute_agent_confidence(
    llm_confidence: float,
    quality_result: dict,
    num_neighbours: int,
    avg_similarity: float,
) -> float:
    """ Compute the agent's overall confidence from pipeline signals.

    Weighted combination of:
    - LLM confidence (similarity + tag agreement)
    - Quality score (resolution adequacy)
    - Evidence strength (retrieval quality)

    Duplication status intentionally excluded — it only affects routing,
    not confidence. Including it would double-penalise rare images.
    """
    q_score = compute_quality_score(quality_result)
    e_strength = compute_evidence_strength(num_neighbours, avg_similarity)

    raw = (
        AGENT_W_LLM_CONFIDENCE * llm_confidence
        + AGENT_W_QUALITY_SCORE * q_score
        + AGENT_W_EVIDENCE_STRENGTH * e_strength
    )
    return round(max(0.0, min(1.0, raw)), 4)


# ---------------------------------------------------------------------------
# Stage 1: Quality Gate
# ---------------------------------------------------------------------------

def run_quality_gate(quality_metrics: dict, features: dict) -> tuple[bool, str]:
    """ Check image quality. Returns (passed, reason)."""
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


# ---------------------------------------------------------------------------
# Stage 2: Duplication Check
# ---------------------------------------------------------------------------

def run_duplication_check(
    neighbours: list[dict],
    cluster_id: str | None = None,
) -> dict:
    """ Check for near-duplicates and rare cases.

    Args:
        neighbours: list of neighbour dicts with 'similarity_score' key
        cluster_id: if this event belongs to a known duplicate cluster
    """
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

    if num_above > 0 or cluster_id is not None:
        # Auto-generate a cluster label from the closest neighbour if none given
        if cluster_id is None and num_above > 0:
            best = max(neighbours, key=lambda n: n["similarity_score"])
            cluster_id = f"dup_{best.get('event_id', 'unknown')}"
        return {
            "status": "near_duplicate",
            "cluster_id": cluster_id,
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


# ---------------------------------------------------------------------------
# Tag Agreement
# ---------------------------------------------------------------------------

def compute_tag_agreement(event_tags: list[str], neighbour_tag_sets: list[dict]) -> float:
    """ Compute Jaccard similarity between proposed tags and neighbour consensus."""
    if not neighbour_tag_sets:
        return 0.0
    neighbour_tags = set()
    for n in neighbour_tag_sets:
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


# ---------------------------------------------------------------------------
# Stage 3: Tag Trust
# ---------------------------------------------------------------------------

def run_tag_trust(confidence: float, tag_agreement: float) -> dict:
    """ Evaluate tag trust based on LLM confidence and tag agreement."""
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


# ---------------------------------------------------------------------------
# Final decision derivation
# ---------------------------------------------------------------------------

def derive_final_decision(
    quality_result: dict,
    duplication_result: dict,
    tag_trust_result: dict,
) -> tuple[str, str]:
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


def derive_annotation_state(
    quality_result: dict,
    duplication_result: dict,
    tag_trust_result: dict,
) -> str:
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


# ---------------------------------------------------------------------------
# Full pipeline runner
# ---------------------------------------------------------------------------

def run_agent_pipeline(
    features: dict,
    quality_metrics: dict,
    neighbours: list[dict],
    proposed_tags: list[str],
    neighbour_tag_data: list[dict],
    cluster_id: str | None = None,
) -> dict:
    """ Run the complete 3-stage agent pipeline and return the full decision dict.

    This is the single entry point for both mock and real pipelines.
    """
    # Stage 1: Quality Gate
    passed, reason = run_quality_gate(quality_metrics, features)
    quality_result = {
        "passed": passed,
        "reason": reason,
        "metrics": quality_metrics,
    }

    # Stage 2: Duplication Check
    duplication_result = run_duplication_check(neighbours, cluster_id)

    # Stage 3: Tag Trust (with derived LLM confidence)
    avg_sim = duplication_result["avg_similarity"]
    tag_agreement = compute_tag_agreement(proposed_tags, neighbour_tag_data)
    llm_confidence = compute_llm_confidence(avg_sim, tag_agreement)
    tag_trust_result = run_tag_trust(llm_confidence, tag_agreement)

    # Final decision
    decision, reasoning = derive_final_decision(quality_result, duplication_result, tag_trust_result)
    state = derive_annotation_state(quality_result, duplication_result, tag_trust_result)

    # Agent confidence
    agent_confidence = compute_agent_confidence(
        llm_confidence=llm_confidence,
        quality_result=quality_result,
        num_neighbours=len(neighbours),
        avg_similarity=avg_sim,
    )

    return {
        "decision": decision,
        "confidence": agent_confidence,
        "reasoning": reasoning,
        "quality_check": quality_result,
        "duplication_check": duplication_result,
        "tag_trust": tag_trust_result,
        "annotation_state": state,
        "llm_confidence": llm_confidence,
    }
