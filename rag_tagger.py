"""
RAG Tagging Module: retrieval -> LLM tagging -> validation.

Phase 1 functions (build_prompt, validate_llm_output, tag_image, export_result)
are preserved unchanged for backward compatibility with the existing pipeline.

Phase 2 additions (below the existing code) implement dual-evidence failure
auditing via contrastive_retrieval from faiss_clip_indexer.py.
"""

import json
import logging

from schemas import AllowedTag, AuditResult, EventSummary, FailureMode, NeighbourInfo, TaggingResult
import config
import llm_client

logger = logging.getLogger(__name__)


PROMPT_TEMPLATE = """\
Your job is to assign structured tags to a query image based on its metadata and visually similar retrieved neighbours.

## Allowed Tags (you MUST only use tags from this list):
{allowed_tags}

## Tag Definitions:
- CROWDED_SCENE: Many objects detected (typically >10), busy composition
- SPARSE_SCENE: Few objects detected (typically <5), minimal composition
- NEAR_DUPLICATE: Query image is highly similar to one or more neighbours (similarity > 0.95)
- RARE_COMPOSITION: Query image has unusual object combinations or low similarity to all neighbours
- OUTDOOR_SCENE: Scene appears to be outdoors based on captions and objects
- INDOOR_SCENE: Scene appears to be indoors based on captions and objects
- VEHICLE_DOMINANT: Vehicles (e.g., car, truck, bus, motorcycle) are the primary subjects
- PERSON_DOMINANT: People are the primary subjects
- ANIMAL_DOMINANT: Animals (e.g., dog, cat, bird, horse, wildlife) are the primary subjects
- FOOD_DOMINANT: Food items (e.g., meals, fruit, dishes, ingredients) are the primary subjects

## Query Image:
{query_event_block}

## Retrieved Similar Images:
{neighbours_block}

## Task:
Analyze the query image and its neighbours. Produce a JSON object with exactly these fields:
1. "tags": array of tags from the allowed list that apply to the query image. At least one tag required.
2. "evidence_ids": array of integer image IDs from the retrieved neighbours that support your tagging decision. At least one ID required.
3. "summary": a short (1-3 sentence) evidence-based explanation of why you assigned these tags.

Respond with ONLY the JSON object. No other text."""


def build_prompt(query_event, neighbours):
    """ Build the full prompt string from a query event and its neighbours."""
    allowed_tags_str = ", ".join(AllowedTag.values())
    query_block = query_event.to_prompt_block()

    neighbour_lines = []
    for n in neighbours:
        score_str = f"(similarity={n.similarity_score:.4f})"
        neighbour_lines.append(f"  {score_str} {n.event.to_prompt_block()}")
    neighbours_block = "\n".join(neighbour_lines) if neighbour_lines else "  (none)"

    return PROMPT_TEMPLATE.format(
        allowed_tags=allowed_tags_str,
        query_event_block=query_block,
        neighbours_block=neighbours_block,
    )


def validate_llm_output(raw_text, valid_neighbour_ids):
    """
    Parse and validate the LLM's JSON output.

    Raises ValueError with a specific reason if validation fails.
    """
    # 1. Parse JSON
    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM output is not valid JSON: {e}")

    # 2. Check required keys
    for key in ("tags", "evidence_ids", "summary"):
        if key not in data:
            raise ValueError(f"Missing required key: '{key}'")

    # 3. Validate tags are from controlled vocabulary
    allowed = set(AllowedTag.values())
    invalid_tags = [t for t in data["tags"] if t not in allowed]
    if invalid_tags:
        raise ValueError(
            f"Invalid tags not in controlled vocabulary: {invalid_tags}. "
            f"Allowed: {sorted(allowed)}"
        )
    if len(data["tags"]) == 0:
        raise ValueError("At least one tag is required.")

    # 4. Validate evidence_ids reference actual neighbours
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

    # 5. Validate summary
    summary = data.get("summary", "")
    if not isinstance(summary, str) or len(summary.strip()) < 10:
        raise ValueError("Summary must be a string of at least 10 characters.")

    return TaggingResult(
        tags=data["tags"],
        evidence_ids=data["evidence_ids"],
        summary=summary.strip(),
    )


def tag_image(query_image_path, top_k=5, model=config.LLM_MODEL_NAME, max_retries=2):
    """
    End-to-end RAG tagging pipeline for a single query image.

    1. Retrieve similar images from FAISS
    2. Build structured prompt
    3. Call LLM via Ollama
    4. Validate and return result
    """
    # Lazy import to avoid loading heavy FAISS/CLIP modules at import time
    from retrieval import retrieve_similar_images

    # Step 1: Retrieve neighbours
    raw_results = retrieve_similar_images(query_image_path, top_k=top_k)

    if not raw_results:
        raise RuntimeError(f"No similar images found for {query_image_path}")

    # Build structured representations
    query_event = _build_query_event(query_image_path, raw_results)

    neighbours = []
    for image_id, score, img_data in raw_results:
        event = EventSummary.from_image_data(image_id, img_data)
        neighbours.append(NeighbourInfo(event=event, similarity_score=score))

    valid_neighbour_ids = {n.event.image_id for n in neighbours}

    # Step 2: Build prompt
    prompt = build_prompt(query_event, neighbours)

    # Step 3 & 4: Call LLM with retries on validation failure
    last_error = None
    for attempt in range(1, max_retries + 1):
        raw_response = llm_client.generate(
            prompt=prompt,
            model=model,
            temperature=0.1 * attempt,
        )

        try:
            result = validate_llm_output(raw_response, valid_neighbour_ids)
            return result
        except ValueError as e:
            last_error = e
            print(f"Validation failed (attempt {attempt}/{max_retries}): {e}")

    raise RuntimeError(
        f"LLM output failed validation after {max_retries} attempts. "
        f"Last error: {last_error}"
    )


def _build_query_event(query_image_path, raw_results):
    """
    Build an EventSummary for the query image.

    If the query image is in the dataset, use its full metadata.
    Otherwise, construct a minimal EventSummary from the image path.
    """
    for image_id, _, img_data in raw_results:
        if img_data.get("image_path") == query_image_path:
            return EventSummary.from_image_data(image_id, img_data)

    # Fallback for external query images not in the dataset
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
    """ Export a TaggingResult to a JSON file."""
    data = {
        "query_image": query_image_path,
        "result": result.to_dict(),
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Result exported to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Tagging Module")
    parser.add_argument("image", help="Path to query image")
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Number of neighbours to retrieve",
    )
    parser.add_argument("--model", default="llama3.2", help="Ollama model name")
    parser.add_argument("--output", default=None, help="Path to export JSON result")
    args = parser.parse_args()

    if not llm_client.check_model_available(args.model):
        print("WARNING: Ollama is not reachable at localhost:11434.")
        print("Install and start Ollama: https://ollama.com")

    result = tag_image(args.image, top_k=args.top_k, model=args.model)

    print("\n=== RAG Tagging Result ===")
    print(f"Tags: {result.tags}")
    print(f"Evidence IDs: {result.evidence_ids}")
    print(f"Summary: {result.summary}")

    if args.output:
        export_result(result, args.image, args.output)


# =============================================================================
# Phase 2: Failure Audit RAG Tagger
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
  "primary_model": "all",
  "causal_explanation": "<minimum 2 sentences explaining the root cause>",
  "evidence_ids": ["<image_id strings from the neighbors above>"],
  "confidence": <float between 0.0 and 1.0>,
  "schema_version": "v2"
}}

No other text. No markdown fences. Valid JSON only."""


def _format_signals_block(model_signals: dict) -> str:
    """Format a ModelSignals dict into a readable prompt section."""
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
    """Format a list of audit-index neighbor dicts into a prompt section."""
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
    """
    Build the four-section dual-evidence audit prompt.

    Parameters
    ----------
    model_signals : dict
        ModelSignals.to_dict() for the query image.
    failure_neighbors : list
        Output of contrastive_retrieval()["failure_neighbors"].
    success_neighbors : list
        Output of contrastive_retrieval()["success_neighbors"].

    Returns
    -------
    str
        Fully-formatted prompt ready to send to the LLM.
    """
    return _AUDIT_PROMPT_TEMPLATE.format(
        signals_block=_format_signals_block(model_signals),
        failure_block=_format_neighbor_block(failure_neighbors, "failure"),
        success_block=_format_neighbor_block(success_neighbors, "success"),
        failure_modes=", ".join(FailureMode.values()),
    )


def _collect_valid_evidence_ids(failure_neighbors: list, success_neighbors: list) -> set:
    """Return the set of image_id strings the LLM may cite as evidence."""
    ids = set()
    for n in failure_neighbors + success_neighbors:
        meta = n.get("metadata", {})
        image_id = meta.get("image_id")
        if image_id is not None:
            ids.add(str(image_id))
        # Also allow citing by entry_id string as a fallback
        ids.add(f"entry_{n.get('entry_id', '')}")
    return ids


def validate_audit_output(raw_text: str, valid_evidence_ids: set) -> AuditResult:
    """
    Parse and validate the LLM's JSON output against the audit schema.

    Raises ValueError with a specific, actionable message on any violation
    so the retry loop can pass it back to the LLM for self-correction.

    Parameters
    ----------
    raw_text : str
        Raw string returned by the LLM.
    valid_evidence_ids : set
        Set of image_id strings from the retrieved neighbors.

    Returns
    -------
    AuditResult
    """
    # 1. Parse JSON
    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as e:
        raise ValueError(f"Output is not valid JSON: {e}. Fix the JSON syntax and try again.")

    # 2. Required keys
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

    # 3. failure_modes — must be non-empty list from vocabulary
    allowed_modes = set(FailureMode.values())
    if not isinstance(data["failure_modes"], list) or len(data["failure_modes"]) == 0:
        raise ValueError("'failure_modes' must be a non-empty list.")
    invalid_modes = [m for m in data["failure_modes"] if m not in allowed_modes]
    if invalid_modes:
        raise ValueError(
            f"Invalid failure_modes: {invalid_modes}. "
            f"Allowed values: {sorted(allowed_modes)}"
        )

    # 4. primary_consistency_failure
    valid_cf = {"spatial_semantic", "coverage_detection", "structure_embedding", "none"}
    if data["primary_consistency_failure"] not in valid_cf:
        raise ValueError(
            f"'primary_consistency_failure' must be one of {sorted(valid_cf)}, "
            f"got '{data['primary_consistency_failure']}'."
        )

    # 5. primary_model
    valid_pm = {"clip", "sam", "dino", "all"}
    if data["primary_model"] not in valid_pm:
        raise ValueError(
            f"'primary_model' must be one of {sorted(valid_pm)}, "
            f"got '{data['primary_model']}'."
        )

    # 6. causal_explanation — minimum 2 sentences (rough check)
    explanation = data.get("causal_explanation", "")
    if not isinstance(explanation, str) or len(explanation.strip()) < 20:
        raise ValueError("'causal_explanation' must be a non-empty string.")
    sentence_endings = sum(explanation.count(c) for c in ".!?")
    if sentence_endings < 2:
        raise ValueError(
            "'causal_explanation' must contain at least 2 sentences "
            "(end each sentence with '.', '!' or '?')."
        )

    # 7. evidence_ids — must reference valid neighbor image_ids (warn but allow empty)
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

    # 8. confidence — float in [0, 1]
    try:
        confidence = float(data["confidence"])
    except (TypeError, ValueError):
        raise ValueError("'confidence' must be a float between 0.0 and 1.0.")
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"'confidence' must be between 0.0 and 1.0, got {confidence}.")

    # 9. schema_version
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
    """
    Run the failure-audit RAG tagger for one image.

    Builds a four-section dual-evidence prompt, calls the LLM, validates the
    response, and retries up to ``max_retries`` times on validation failure,
    passing the validation error back so the LLM can self-correct.

    After all retries are exhausted the raw output is logged and an AuditResult
    with rag_failed=True is returned so the caller can route to human review.

    Parameters
    ----------
    model_signals : dict
        ModelSignals.to_dict() for the query image.
    failure_neighbors : list
        contrastive_retrieval()["failure_neighbors"].
    success_neighbors : list
        contrastive_retrieval()["success_neighbors"].
    llm_model : str, optional
        Ollama model name. Defaults to config.LLM_MODEL_NAME.
    max_retries : int, optional
        Maximum attempts. Defaults to config.RAG_AUDIT_MAX_RETRIES.

    Returns
    -------
    AuditResult
        rag_failed=False on success, True on exhausted retries.
    """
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
            temperature=0.05 * attempt,   # small ramp to escape local minima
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
                # Build a self-correction retry prompt
                prompt = (
                    f"{initial_prompt}\n\n"
                    f"## Correction Required (attempt {attempt} failed)\n"
                    f"Your previous response was invalid for this reason:\n"
                    f"  {err}\n\n"
                    f"Previous response:\n{raw_response}\n\n"
                    f"Fix ONLY the issue described above and return valid JSON."
                )

    # All retries exhausted — log and return failure sentinel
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
