"""
RAG Tagging Module: retrieval -> LLM tagging -> validation.

Phase 1 functions are preserved for backward compatibility but the
original annotation path (AllowedTag vocabulary) is no longer called
for non-candidate images. Non-candidates are recorded as 'no_failure_detected'
without any LLM call.

Phase 2 (audit path) implements dual-evidence failure auditing via
contrastive_retrieval from faiss_clip_indexer.py.
"""

import json
import logging

from schemas import AuditResult, EventSummary, FailureMode, NeighbourInfo, TaggingResult
import config
import llm_client

logger = logging.getLogger(__name__)


# =============================================================================
# Phase 1: Original annotation path — DEPRECATED, kept for import compatibility
# only. No longer called by pipeline.py for any image.
# =============================================================================

def build_prompt(query_event, neighbours):
    """DEPRECATED — original annotation prompt builder. Not called by pipeline."""
    failure_modes_str = ", ".join(config.FAILURE_MODES)
    query_block = query_event.to_prompt_block()

    neighbour_lines = []
    for n in neighbours:
        score_str = f"(similarity={n.similarity_score:.4f})"
        neighbour_lines.append(f"  {score_str} {n.event.to_prompt_block()}")
    neighbours_block = "\n".join(neighbour_lines) if neighbour_lines else "  (none)"

    return f"""Your job is to assign structured failure mode tags to a query image.

## Allowed Tags (you MUST only use tags from this list):
{failure_modes_str}

## Query Image:
{query_block}

## Retrieved Similar Images:
{neighbours_block}

Respond with ONLY a JSON object with keys: tags, evidence_ids, summary."""


def validate_llm_output(raw_text, valid_neighbour_ids):
    """DEPRECATED — validates original annotation output. Not called by pipeline."""
    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM output is not valid JSON: {e}")

    for key in ("tags", "evidence_ids", "summary"):
        if key not in data:
            raise ValueError(f"Missing required key: '{key}'")

    allowed = set(config.FAILURE_MODES)
    invalid_tags = [t for t in data["tags"] if t not in allowed]
    if invalid_tags:
        raise ValueError(
            f"Invalid tags not in controlled vocabulary: {invalid_tags}. "
            f"Allowed: {sorted(allowed)}"
        )
    if len(data["tags"]) == 0:
        raise ValueError("At least one tag is required.")

    invalid_ids = [
        eid for eid in data["evidence_ids"]
        if eid not in valid_neighbour_ids
    ]
    if invalid_ids:
        raise ValueError(
            f"Evidence IDs {invalid_ids} do not match any retrieved neighbour. "
            f"Valid IDs: {sorted(valid_neighbour_ids)}"
        )
    if len(data["evidence_ids"]) == 0:
        raise ValueError("At least one evidence_id is required.")

    summary = data.get("summary", "")
    if not isinstance(summary, str) or len(summary.strip()) < 10:
        raise ValueError("Summary must be a string of at least 10 characters.")

    return TaggingResult(
        tags=data["tags"],
        evidence_ids=data["evidence_ids"],
        summary=summary.strip(),
    )


def tag_image(query_image_path, top_k=5, model=config.LLM_MODEL_NAME, max_retries=2):
    """DEPRECATED — original end-to-end tagger. Not called by pipeline."""
    from retrieval import retrieve_similar_images
    raw_results = retrieve_similar_images(query_image_path, top_k=top_k)
    if not raw_results:
        raise RuntimeError(f"No similar images found for {query_image_path}")
    query_event = _build_query_event(query_image_path, raw_results)
    neighbours = []
    for image_id, score, img_data in raw_results:
        event = EventSummary.from_image_data(image_id, img_data)
        neighbours.append(NeighbourInfo(event=event, similarity_score=score))
    valid_neighbour_ids = {n.event.image_id for n in neighbours}
    prompt = build_prompt(query_event, neighbours)
    last_error = None
    for attempt in range(1, max_retries + 1):
        raw_response = llm_client.generate(
            prompt=prompt,
            model=model,
            temperature=0.1 * attempt,
        )
        try:
            return validate_llm_output(raw_response, valid_neighbour_ids)
        except ValueError as e:
            last_error = e
    raise RuntimeError(
        f"LLM output failed validation after {max_retries} attempts. "
        f"Last error: {last_error}"
    )


def _build_query_event(query_image_path, raw_results):
    for image_id, _, img_data in raw_results:
        if img_data.get("image_path") == query_image_path:
            return EventSummary.from_image_data(image_id, img_data)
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


def export_result(result, query_image_path, output_path):
    data = {
        "query_image": query_image_path,
        "result": result.to_dict(),
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Result exported to {output_path}")


# =============================================================================
# Phase 2: Failure Audit RAG Tagger — active path for new pipeline 
# =============================================================================

_AUDIT_PROMPT_TEMPLATE = """\
You are a foundation-model failure analyst. Your task is to identify which \
consistency relationship broke in the model ensemble and explain causally why, \
using the evidence provided below.

## SECTION 1 — Query Image Model Signals
{signals_block}

## SECTION 2 — Top-5 Confirmed Failure Neighbors
These are the most similar images that have KNOWN foundation-model failures. \
Use them as positive evidence for failure patterns.

{failure_block}

## SECTION 3 — Top-5 Confirmed Success Neighbors
These are the most similar images where the model ensemble succeeded. \
Use them as CONTRASTIVE (negative) evidence — what made those images succeed \
while the query image may have failed?

{success_block}

## SECTION 4 — Task
Based on the model signals and the contrastive evidence above:
1. Identify which of the three consistency relationships broke:
   spatial_semantic, coverage_detection, structure_embedding, or none.
2. Identify which foundation model is primarily responsible:
   clip, sam, dino, or all.
3. Assign one or more failure mode tags from the allowed vocabulary.
4. Write a causal explanation of at least two sentences.

Allowed failure mode tags (use ONLY these):
{failure_modes}

You MUST respond with ONLY a JSON object matching this schema exactly:
{{
  "failure_modes": ["<tag from vocabulary above>"],
  "primary_consistency_failure": "spatial_semantic | coverage_detection | structure_embedding | none",
  "primary_model": "clip | sam | dino | all",
  "causal_explanation": "<minimum 2 sentences explaining the root cause>",
  "evidence_ids": ["<image_id strings from the neighbors above>"],
  "confidence": <float between 0.0 and 1.0>,
  "schema_version": "v2"
}}

No other text. No markdown fences. Valid JSON only."""


def _format_signals_block(model_signals: dict) -> str:
    lines = [
        f"  clip_top1_confidence         : {model_signals.get('clip_top1_confidence', 'n/a')}",
        f"  clip_entropy                 : {model_signals.get('clip_entropy', 'n/a')}",
        f"  clip_margin                  : {model_signals.get('clip_margin', 'n/a')}",
        f"  zero_shot_fail               : {model_signals.get('zero_shot_fail', 'n/a')}",
        f"  sam_mask_count               : {model_signals.get('sam_mask_count', 'n/a')}",
        f"  sam_mean_iou                 : {model_signals.get('sam_mean_iou', 'n/a')}",
        f"  sam_boundary_ambiguity       : {model_signals.get('sam_boundary_ambiguity', 'n/a')}",
        f"  no_mask_fail                 : {model_signals.get('no_mask_fail', 'n/a')}",
        f"  dino_max_confidence          : {model_signals.get('dino_max_confidence', 'n/a')}",
        f"  low_detection_confidence     : {model_signals.get('low_detection_confidence', 'n/a')}",
        "",
        "  --- Scene Consistency Relationships ---",
        f"  spatial_semantic_consistency     : {model_signals.get('spatial_semantic_consistency', 'n/a')}",
        f"  spatial_semantic_inconsistent    : {model_signals.get('spatial_semantic_inconsistent', 'n/a')}",
        f"  coverage_detection_consistency   : {model_signals.get('coverage_detection_consistency', 'n/a')}",
        f"  coverage_detection_inconsistent  : {model_signals.get('coverage_detection_inconsistent', 'n/a')}",
        f"  structure_embedding_inconsistent : {model_signals.get('structure_embedding_inconsistent', 'n/a')}",
        f"  scene_consistency_score          : {model_signals.get('scene_consistency_score', 'n/a')}",
    ]
    return "\n".join(lines)


def _format_neighbor_block(neighbors: list, label: str) -> str:
    if not neighbors:
        return f"  (no {label} neighbors available)"
    lines = []
    for i, n in enumerate(neighbors, 1):
        meta = n.get("metadata", {})
        sim = n.get("similarity", 0.0)
        image_id = meta.get("image_id", f"entry_{n.get('entry_id', i)}")
        failure_modes = meta.get("failure_modes", [])
        score = meta.get("scene_consistency_score", "n/a")
        lines.append(
            f"  [{i}] image_id={image_id}  similarity={sim:.4f}  "
            f"scene_consistency={score}  failure_modes={failure_modes}"
        )
    return "\n".join(lines)


def build_audit_prompt(
    model_signals: dict,
    failure_neighbors: list,
    success_neighbors: list,
) -> str:
    return _AUDIT_PROMPT_TEMPLATE.format(
        signals_block=_format_signals_block(model_signals),
        failure_block=_format_neighbor_block(failure_neighbors, "failure"),
        success_block=_format_neighbor_block(success_neighbors, "success"),
        failure_modes=", ".join(config.FAILURE_MODES),
    )


def _collect_valid_evidence_ids(failure_neighbors: list, success_neighbors: list) -> set:
    ids = set()
    for n in failure_neighbors + success_neighbors:
        meta = n.get("metadata", {})
        image_id = meta.get("image_id")
        if image_id is not None:
            ids.add(str(image_id))
        ids.add(f"entry_{n.get('entry_id', '')}")
    return ids


def validate_audit_output(raw_text: str, valid_evidence_ids: set) -> AuditResult:
    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as e:
        raise ValueError(f"Output is not valid JSON: {e}. Fix the JSON syntax and try again.")

    required_keys = {
        "failure_modes", "primary_consistency_failure", "primary_model",
        "causal_explanation", "evidence_ids", "confidence", "schema_version",
    }
    missing = required_keys - set(data.keys())
    if missing:
        raise ValueError(
            f"Missing required keys: {sorted(missing)}. "
            f"All of {sorted(required_keys)} must be present."
        )

    allowed_modes = set(config.FAILURE_MODES)
    if not isinstance(data["failure_modes"], list) or len(data["failure_modes"]) == 0:
        raise ValueError("'failure_modes' must be a non-empty list.")
    invalid_modes = [m for m in data["failure_modes"] if m not in allowed_modes]
    if invalid_modes:
        raise ValueError(
            f"Invalid failure_modes: {invalid_modes}. "
            f"Allowed values: {sorted(allowed_modes)}"
        )

    valid_cf = {"spatial_semantic", "coverage_detection", "structure_embedding", "none"}
    if data["primary_consistency_failure"] not in valid_cf:
        raise ValueError(
            f"'primary_consistency_failure' must be one of {sorted(valid_cf)}, "
            f"got '{data['primary_consistency_failure']}'."
        )

    valid_pm = {"clip", "sam", "dino", "all"}
    if data["primary_model"] not in valid_pm:
        raise ValueError(
            f"'primary_model' must be one of {sorted(valid_pm)}, "
            f"got '{data['primary_model']}'."
        )

    explanation = data.get("causal_explanation", "")
    if not isinstance(explanation, str) or len(explanation.strip()) < 20:
        raise ValueError("'causal_explanation' must be a non-empty string.")
    sentence_endings = sum(explanation.count(c) for c in ".!?")
    if sentence_endings < 2:
        raise ValueError(
            "'causal_explanation' must contain at least 2 sentences "
            "(end each sentence with '.', '!' or '?')."
        )

    if not isinstance(data["evidence_ids"], list):
        raise ValueError("'evidence_ids' must be a list of image ID strings.")
    if valid_evidence_ids:
        invalid_eids = [
            eid for eid in data["evidence_ids"]
            if str(eid) not in valid_evidence_ids
        ]
        if invalid_eids:
            raise ValueError(
                f"'evidence_ids' contains IDs not found in retrieved neighbors: {invalid_eids}. "
                f"Valid IDs: {sorted(valid_evidence_ids)}"
            )

    try:
        confidence = float(data["confidence"])
    except (TypeError, ValueError):
        raise ValueError("'confidence' must be a float between 0.0 and 1.0.")
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"'confidence' must be between 0.0 and 1.0, got {confidence}.")

    if data["schema_version"] != config.AUDIT_SCHEMA_VERSION:
        raise ValueError(
            f"'schema_version' must be '{config.AUDIT_SCHEMA_VERSION}', "
            f"got '{data['schema_version']}'."
        )

    return AuditResult(
        failure_modes=data["failure_modes"],
        primary_consistency_failure=data["primary_consistency_failure"],
        primary_model=data["primary_model"],
        causal_explanation=explanation.strip(),
        evidence_ids=[str(eid) for eid in data["evidence_ids"]],
        confidence=confidence,
        schema_version=data["schema_version"],
    )


def tag_image_audit(
    model_signals: dict,
    failure_neighbors: list,
    success_neighbors: list,
    llm_model: str = None,
    max_retries: int = None,
) -> AuditResult:
    if llm_model is None:
        llm_model = config.LLM_MODEL_NAME
    if max_retries is None:
        max_retries = config.RAG_AUDIT_MAX_RETRIES

    valid_evidence_ids = _collect_valid_evidence_ids(failure_neighbors, success_neighbors)
    initial_prompt = build_audit_prompt(model_signals, failure_neighbors, success_neighbors)

    prompt = initial_prompt
    last_raw = ""
    last_error = None

    for attempt in range(1, max_retries + 1):
        raw_response = llm_client.generate(
            prompt=prompt,
            model=llm_model,
            temperature=0.05 * attempt,
        )
        last_raw = raw_response

        try:
            return validate_audit_output(raw_response, valid_evidence_ids)
        except ValueError as err:
            last_error = err
            logger.warning(
                "Audit validation failed (attempt %d/%d): %s", attempt, max_retries, err
            )
            if attempt < max_retries:
                prompt = (
                    f"{initial_prompt}\n\n"
                    f"## Correction Required (attempt {attempt} failed)\n"
                    f"Your previous response was invalid for this reason:\n"
                    f"  {err}\n\n"
                    f"Previous response:\n{raw_response}\n\n"
                    f"Fix ONLY the issue described above and return valid JSON."
                )

    logger.error(
        "Audit RAG tagger failed after %d attempts. Last error: %s\nLast raw output:\n%s",
        max_retries, last_error, last_raw,
    )
    return AuditResult(
        failure_modes=[],
        primary_consistency_failure="none",
        primary_model="all",
        causal_explanation="RAG tagger failed to produce a valid response after all retries.",
        evidence_ids=[],
        confidence=0.0,
        schema_version=config.AUDIT_SCHEMA_VERSION,
        rag_failed=True,
        raw_llm_output=last_raw,
    )