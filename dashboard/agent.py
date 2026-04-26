""" Agent decision module — 3-stage pipeline routing with confidence computation.

Pipeline stages:
  1. Quality Gate — checks resolution + detection coverage
  2. Retrieval Route — classifies the RAG outcome (history / llm / low_similarity)
  3. Tag Trust — evaluates LLM confidence + tag agreement
"""

from __future__ import annotations

from dashboard.config import (
    AGENT_W_EVIDENCE_STRENGTH,
    AGENT_W_LLM_CONFIDENCE,
    AGENT_W_QUALITY_SCORE,
    LLM_W_SIMILARITY,
    LLM_W_TAG_AGREEMENT,
    QUALITY_MIN_COVERAGE,
    QUALITY_MIN_HEIGHT,
    QUALITY_MIN_WIDTH,
    SEV_W_CONFIDENCE_GAP,
    SEV_W_FREQUENCY,
    SEV_W_IMPACT,
    TAG_AGREEMENT_HIGH,
    TAG_AGREEMENT_LOW,
    TAG_CONFIDENCE_HIGH,
    TAG_CONFIDENCE_LOW,
)
import config as root_config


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
    return True, ""


# ---------------------------------------------------------------------------
# Stage 2: Retrieval Route
# ---------------------------------------------------------------------------

def run_retrieval_route(
    neighbours: list[dict],
    history_hit: bool = False,
    history_cos_sim: float | None = None,
) -> dict:
    """ Classify the RAG retrieval outcome into one of three routes that
    mirror the real pipeline:

      - "history":        tags inherited from tag_history.pkl (cos_sim >= TAG_HISTORY_THRESHOLD)
      - "llm":            top retrieval similarity >= THRESHOLD, sent to LLM
      - "low_similarity": no neighbour above THRESHOLD; no tagging

    Returns a shape compatible with the existing `duplication_check` field
    in the dashboard event schema so persisted events keep loading.
    """
    if not neighbours:
        return {
            "status": "pass",
            "cluster_id": None,
            "max_similarity": 0.0,
            "avg_similarity": 0.0,
            "num_above_threshold": 0,
            "route": "low_similarity",
            "history_cos_sim": history_cos_sim,
        }

    similarities = [n["similarity_score"] for n in neighbours]
    max_sim = max(similarities)
    avg_sim = sum(similarities) / len(similarities)
    num_above = sum(1 for s in similarities if s >= root_config.THRESHOLD)

    if history_hit and history_cos_sim is not None and history_cos_sim >= root_config.TAG_HISTORY_THRESHOLD:
        route = "history"
    elif max_sim >= root_config.THRESHOLD:
        route = "llm"
    else:
        route = "low_similarity"

    return {
        "status": "pass",
        "cluster_id": None,
        "max_similarity": round(max_sim, 3),
        "avg_similarity": round(avg_sim, 3),
        "num_above_threshold": num_above,
        "route": route,
        "history_cos_sim": history_cos_sim,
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
    retrieval_result: dict,
    tag_trust_result: dict,
) -> tuple[str, str]:
    """ Derive the final agent decision from the 3 pipeline stages."""
    if not quality_result["passed"]:
        return "discard", quality_result["reason"]

    if retrieval_result.get("route") == "low_similarity":
        return "send_to_review", (
            f"Low retrieval similarity (max={retrieval_result['max_similarity']:.2f} < "
            f"THRESHOLD={root_config.THRESHOLD}). No confident RAG evidence — human review required."
        )

    if tag_trust_result["status"] == "auto_accept":
        return "auto_accept", tag_trust_result["reasoning"]

    if tag_trust_result["status"] == "tag_conflict":
        return "send_to_review", tag_trust_result["reasoning"]

    return "send_to_review", tag_trust_result["reasoning"]


def derive_annotation_state(
    quality_result: dict,
    retrieval_result: dict,
    tag_trust_result: dict,
) -> str:
    """ Map pipeline results to annotation state."""
    if not quality_result["passed"]:
        return "human_review"
    if retrieval_result.get("route") == "low_similarity":
        return "human_review"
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
    history_hit: bool = False,
    history_cos_sim: float | None = None,
    run_tag_trust_stage: bool = True,
) -> dict:
    """ Run the agent pipeline and return the decision dict.

    `run_tag_trust_stage`: when False, Tag Trust is skipped and the caller
    is expected to set the decision/state (e.g. via run_failure_agent_pipeline
    for failure candidates). agent_confidence is always computed from the
    formula and never overridden.
    """
    # Stage 1: Quality Gate
    passed, reason = run_quality_gate(quality_metrics, features)
    quality_result = {
        "passed": passed,
        "reason": reason,
        "metrics": quality_metrics,
    }

    # Stage 2: Retrieval Route
    retrieval_result = run_retrieval_route(
        neighbours,
        history_hit=history_hit,
        history_cos_sim=history_cos_sim,
    )

    # Tag agreement and LLM confidence are inputs to the formula, so always
    # computed regardless of whether the Tag Trust stage runs.
    avg_sim = retrieval_result["avg_similarity"]
    tag_agreement = compute_tag_agreement(proposed_tags, neighbour_tag_data)
    llm_confidence = compute_llm_confidence(avg_sim, tag_agreement)

    if run_tag_trust_stage:
        tag_trust_result = run_tag_trust(llm_confidence, tag_agreement)
        decision, reasoning = derive_final_decision(quality_result, retrieval_result, tag_trust_result)
        state = derive_annotation_state(quality_result, retrieval_result, tag_trust_result)
    else:
        # Failure-candidate path: the failure agent is the decision authority.
        # We still respect a quality-gate failure (it is a hard precondition),
        # but otherwise the caller will populate decision/state.
        tag_trust_result = {
            "status": "skipped",
            "tag_agreement": tag_agreement,
            "confidence": round(llm_confidence, 3),
            "reasoning": "Tag Trust skipped: image is a failure candidate; routed via failure agent.",
        }
        if not quality_result["passed"]:
            decision, reasoning = "discard", quality_result["reason"]
            state = "human_review"
        else:
            decision, reasoning, state = None, None, None

    # Agent confidence is the formula output and stays authoritative on every
    # path. Callers that override should override decision/reasoning/state,
    # not confidence.
    agent_confidence = compute_agent_confidence(
        llm_confidence=llm_confidence,
        quality_result=quality_result,
        num_neighbours=len(neighbours),
        avg_similarity=avg_sim,
    )

    q_score = compute_quality_score(quality_result)
    e_strength = compute_evidence_strength(len(neighbours), avg_sim)

    return {
        "decision": decision,
        "confidence": agent_confidence,
        "reasoning": reasoning,
        "quality_check": quality_result,
        "retrieval_route": retrieval_result,
        "tag_trust": tag_trust_result,
        "annotation_state": state,
        "llm_confidence": llm_confidence,
        "tag_agreement": tag_agreement,
        "quality_score": q_score,
        "evidence_strength": e_strength,
    }


# ---------------------------------------------------------------------------
# Failure auditing pipeline
# ---------------------------------------------------------------------------

def compute_failure_severity(
    signals: dict,
    failure_neighbour_count: int,
    max_failure_pool_size: int = 100,
) -> float:
    """ Compute severity score for a failure candidate.

    severity = failure_frequency × confidence_gap × impact_proxy
    All components normalised to [0, 1].
    DINO low label agreement amplifies severity when available.
    """
    # failure_frequency: how many similar failures already exist
    frequency = min(failure_neighbour_count / max(max_failure_pool_size, 1), 1.0)

    # confidence_gap: how far the weakest model is below the threshold
    threshold = 0.50
    clip_gap = max(0, threshold - signals.get("clip_confidence", 0.0)) / threshold
    sam_gap = max(0, threshold - signals.get("sam_iou_score", 0.0)) / threshold

    # DINO: low detection confidence widens the gap
    dino_conf = signals.get("dino_detection_confidence")
    dino_gap = max(0, threshold - dino_conf) / threshold if dino_conf is not None else 0.0

    confidence_gap = max(clip_gap, sam_gap, dino_gap)

    # impact_proxy: disagreement strength, amplified by low DINO label agreement
    disagree = signals.get("disagreement", {})
    impact = 1.0 - disagree.get("scene_consistency_score", 1.0)
    dino_agreement = signals.get("dino_clip_label_agreement")
    if dino_agreement is not None:
        # Low label agreement (0.0) increases impact; full agreement (1.0) adds nothing
        impact = min(1.0, impact + (1.0 - dino_agreement) * 0.2)

    raw = (
        SEV_W_FREQUENCY * frequency
        + SEV_W_CONFIDENCE_GAP * confidence_gap
        + SEV_W_IMPACT * impact
    )
    return round(max(0.0, min(1.0, raw)), 4)


def run_failure_agent_pipeline(
    signals: dict,
    disagreement: dict,
    failure_neighbours: list[dict],
    contrastive_neighbours: list[dict],
    diagnosis_result: dict | None = None,
    known_failure_threshold: float = 0.85,
    novelty_threshold: float = 0.35,
    tag_confidence_high: float | None = None,
    tag_confidence_low: float | None = None,
) -> dict:
    """ Run the 3-stage failure auditing pipeline.

    Stages:
      1. Known Failure Cluster — auto-tag if top neighbour > known_failure_threshold
      2. RAG Failure Diagnosis — route by LLM confidence
      3. Novel Failure Pool — no close neighbours → human review

    Severity > 0.7 always escalates to human review.

    Args:
        signals: ModelSignals.to_dict() output.
        disagreement: CrossModelDisagreement.to_dict() output.
        failure_neighbours: From failure_history_store.lookup_similar_failures().
        contrastive_neighbours: From failure_history_store.lookup_contrastive_successes().
        diagnosis_result: TaggingResult.to_dict() from rag_tagger.diagnose_failure().
        known_failure_threshold: FAISS sim for auto-tag in Stage 1.
        novelty_threshold: Below this → novel failure pool.
        tag_confidence_high: Override for TAG_CONFIDENCE_HIGH.
        tag_confidence_low: Override for TAG_CONFIDENCE_LOW.
    """
    if tag_confidence_high is None:
        tag_confidence_high = TAG_CONFIDENCE_HIGH
    if tag_confidence_low is None:
        tag_confidence_low = TAG_CONFIDENCE_LOW

    combined_signals = {**signals, "disagreement": disagreement}
    severity = compute_failure_severity(
        combined_signals,
        failure_neighbour_count=len(failure_neighbours),
    )

    # --- Stage 1: Known Failure Cluster ---
    top_sim = 0.0
    top_neighbour = None
    if failure_neighbours:
        top_neighbour = failure_neighbours[0]
        top_sim = top_neighbour.get("similarity", 0.0)

    if top_sim >= known_failure_threshold and top_neighbour is not None:
        matched_tags = top_neighbour.get("tags", [])
        decision = "auto_failure_tag"
        annotation_state = "auto_failure_tagged"
        reasoning = (
            f"Known failure cluster match (similarity={top_sim:.3f}). "
            f"Auto-tagged with {matched_tags} from nearest confirmed failure."
        )

        # Severity escalation overrides auto-tag
        if severity > root_config.SEVERITY_ESCALATION_THRESHOLD:
            decision = "send_to_review"
            annotation_state = "human_review"
            reasoning += f" Escalated to human review due to high severity ({severity:.2f})."

        return {
            "decision": decision,
            "confidence": round(top_sim, 4),
            "reasoning": reasoning,
            "annotation_state": annotation_state,
            "route": "known_failure",
            "severity": severity,
            "failure_tags": matched_tags,
            "top_failure_similarity": round(top_sim, 4),
        }

    # --- Stage 2: RAG Failure Diagnosis ---
    if diagnosis_result is not None and top_sim >= novelty_threshold:
        diag_tags = diagnosis_result.get("tags", [])
        diag_confidence = min(top_sim, 0.99)  # proxy from retrieval similarity

        if diag_confidence >= tag_confidence_high:
            decision = "auto_failure_tag"
            annotation_state = "auto_failure_tagged"
            reasoning = (
                f"RAG diagnosis confident (sim={diag_confidence:.3f}). "
                f"Failure tags: {diag_tags}."
            )
        elif diag_confidence < tag_confidence_low:
            decision = "send_to_review"
            annotation_state = "human_review"
            reasoning = (
                f"RAG diagnosis low confidence (sim={diag_confidence:.3f}). "
                f"Proposed failure tags: {diag_tags}. Human review required."
            )
        else:
            decision = "send_to_review"
            annotation_state = "human_review"
            reasoning = (
                f"RAG diagnosis moderate confidence (sim={diag_confidence:.3f}). "
                f"Proposed failure tags: {diag_tags}. Human review required."
            )

        # Severity escalation
        if severity > root_config.SEVERITY_ESCALATION_THRESHOLD:
            decision = "send_to_review"
            annotation_state = "human_review"
            reasoning += f" Escalated due to high severity ({severity:.2f})."

        return {
            "decision": decision,
            "confidence": round(diag_confidence, 4),
            "reasoning": reasoning,
            "annotation_state": annotation_state,
            "route": "rag_diagnosis",
            "severity": severity,
            "failure_tags": diag_tags,
            "top_failure_similarity": round(top_sim, 4),
        }

    # --- Stage 3: Novel Failure Pool ---
    decision = "novel_failure_review"
    annotation_state = "novel_failure"
    reasoning = (
        f"No close failure neighbours (max_sim={top_sim:.3f}, "
        f"threshold={novelty_threshold}). Routed to novel failure pool for human review."
    )
    failure_tags = diagnosis_result.get("tags", []) if diagnosis_result else []

    return {
        "decision": decision,
        "confidence": round(top_sim, 4),
        "reasoning": reasoning,
        "annotation_state": annotation_state,
        "route": "novel_failure",
        "severity": severity,
        "failure_tags": failure_tags,
        "top_failure_similarity": round(top_sim, 4),
    }
