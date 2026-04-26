""" RAG Tagging Module: retrieval -> LLM tagging -> validation.

Contains both the original scene-tagging pipeline (tag_image) and the
failure diagnosis pipeline (diagnose_failure). Uses CLIP and SAM signals.
"""

import json

from schemas import (
    AllowedTag,
    EventSummary,
    FAILURE_TAG_DEFINITIONS,
    FailureModeTag,
    NeighbourInfo,
    SCHEMA_VERSION,
    TaggingResult,
)
from inference.llm_client import generate, check_model_available


PROMPT_TEMPLATE = """\
Your job is to assign structured tags to a query image based on its metadata and visually similar retrieved neighbours.

## Allowed Tags (you MUST only use tags from this list):
{allowed_tags}

## Tag Definitions (use the signal patterns below to assign the correct tag):
- ZERO_SHOT_CONFUSION: All three models (CLIP, SAM, DINO) fail simultaneously. CLIP confidence is very low and entropy very high — the image is unrecognised across the board. Not the same as FINE_GRAINED_CONFUSION, which is a CLIP-only neighbourhood confusion while other models remain functional.
- BOUNDARY_AMBIGUITY: SAM-specific failure. Mask boundary pixels are disproportionately high and/or mask stability score is low. CLIP and DINO may be normal. Not the same as OCCLUSION_FAILURE, which involves objects blocking each other rather than inherently ambiguous edges.
- FINE_GRAINED_CONFUSION: CLIP-specific failure. Neighbourhood purity is low — embedding sits in a region shared by similar subclasses — but CLIP confidence is not in zero-shot territory. SAM and DINO may be normal. Not the same as ZERO_SHOT_CONFUSION: the model recognises something is present but cannot discriminate between similar subcategories.
- OCCLUSION_FAILURE: SAM-specific structural failure. Mask fragmentation index is high because part of the object is hidden by another object. Not the same as BOUNDARY_AMBIGUITY: occlusion causes disconnected mask pieces, not just high boundary ratios on a continuous mask.
- SCALE_MISMATCH: Both CLIP and SAM degrade because the object is at an extreme scale — very small or very large relative to the image. Scale is the cause, not texture or lighting.
- LOW_TEXTURE_REGION: All three models degrade uniformly with no single model markedly worse. Scene contains smooth, featureless, or uniform surfaces. Distinct from LIGHTING_EXTREME: in LOW_TEXTURE, DINO also struggles; in LIGHTING_EXTREME, DINO can still detect objects.
- LIGHTING_EXTREME: CLIP and SAM degrade from extreme over- or under-exposure; DINO can still localise objects. Bright blown-out or near-black regions are the distinguishing visual cue.
- CROWDING_FAILURE: DINO-specific failure. Detection count is very high — scene is densely packed with objects. Individual CLIP and SAM signals may be acceptable.

## Disambiguation (apply these rules when two tags seem to fit):
- ZERO_SHOT vs FINE_GRAINED: ZERO_SHOT = all models fail; FINE_GRAINED = only CLIP neighbourhood purity is poor while other signals are acceptable
- OCCLUSION vs SCALE_MISMATCH: OCCLUSION = mask fragmentation from hidden objects; SCALE = uniform signal drop caused by object size extremes
- LOW_TEXTURE vs LIGHTING_EXTREME: LOW_TEXTURE = DINO also poor, surfaces are smooth/uniform; LIGHTING_EXTREME = DINO still works, exposure is the issue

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


# ---------------------------------------------------------------------------
# Failure diagnosis prompt and functions
# ---------------------------------------------------------------------------

FAILURE_DIAGNOSIS_PROMPT = """\
You are a foundation model failure analyst. Your task is to diagnose why \
foundation models (CLIP, SAM, GroundingDINO) failed on a query image by \
analysing their confidence signals, cross-model disagreement, similar \
confirmed failures, and contrastive successes.

## Failure Mode Tags (you MUST only use tags from this list):
{tag_definitions_block}

## Query Image:
{query_event_block}

## Similar Confirmed Failures:
{failure_neighbours_block}

## Contrastive Successes:
{contrastive_block}

## Disambiguation (apply these rules when two tags seem to fit):
- ZERO_SHOT vs FINE_GRAINED: ZERO_SHOT = all models fail simultaneously; FINE_GRAINED = only CLIP neighbourhood purity is poor while other signals remain acceptable
- OCCLUSION vs SCALE_MISMATCH: OCCLUSION = mask fragmentation from objects blocking each other; SCALE = uniform signal drop caused by object size extremes
- LOW_TEXTURE vs LIGHTING_EXTREME: LOW_TEXTURE = DINO also struggles, surfaces are smooth/uniform; LIGHTING_EXTREME = DINO still detects objects, extreme exposure is the issue
- BOUNDARY_AMBIGUITY vs OCCLUSION: BOUNDARY = ambiguous or low-contrast edges on a continuous mask; OCCLUSION = disconnected mask fragments caused by a hidden object

## Task:
Reason step-by-step:
1. Which model signals are anomalous and why?
2. Which failure mode tags match the signal pattern?
3. How do the similar confirmed failures support your diagnosis?
4. What do the contrastive successes reveal about why this image failed \
while similar images succeeded?

Then produce a JSON object with exactly these fields:
- "tags": array of failure mode tags from the allowed list. At least one required.
- "evidence_ids": array of image paths from the Similar Confirmed Failures \
that support your diagnosis. At least one required.
- "contrastive_ids": array of image paths from the Contrastive Successes \
that informed your reasoning. May be empty if no contrastive data is available.
- "causal_summary": a 2-4 sentence causal explanation of the failure, \
referencing specific signals and comparisons.
- "schema_version": "{schema_version}"

Respond with ONLY the JSON object. No other text."""


def _build_tag_definitions_block() -> str:
    """ Format FAILURE_TAG_DEFINITIONS for prompt inclusion."""
    lines = []
    for tag_name, info in FAILURE_TAG_DEFINITIONS.items():
        lines.append(
            f"- {tag_name} [class={info['class']}, "
            f"models={', '.join(info['models'])}]: {info['definition']}"
        )
    return "\n".join(lines)


def _format_failure_neighbour(entry: dict) -> str:
    """ Format a single failure neighbour dict for the prompt."""
    sim = entry.get("similarity", 0.0)
    path = entry.get("image_path", "unknown")
    tags = entry.get("tags", [])
    severity = entry.get("severity", 0.0)
    signals = entry.get("signals", {})
    sig_parts = [f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                 for k, v in signals.items()]
    return (
        f"  (similarity={sim:.4f}) {path} | "
        f"tags: {tags} | severity: {severity:.2f} | "
        f"signals: {', '.join(sig_parts)}"
    )


def _format_contrastive_neighbour(entry: dict) -> str:
    """ Format a single contrastive success dict for the prompt."""
    sim = entry.get("similarity", 0.0)
    path = entry.get("image_path", "unknown")
    signals = entry.get("signals", {})
    sig_parts = [f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                 for k, v in signals.items()]
    return f"  (similarity={sim:.4f}) {path} | signals: {', '.join(sig_parts)}"


def build_failure_prompt(
    query_event: EventSummary,
    failure_neighbours: list[dict],
    contrastive_neighbours: list[dict],
) -> str:
    """ Build the failure diagnosis prompt.

    Args:
        query_event: EventSummary with model_signals and disagreement attached.
        failure_neighbours: From failure_history_store.lookup_similar_failures().
        contrastive_neighbours: From failure_history_store.lookup_contrastive_successes().
    """
    tag_definitions_block = _build_tag_definitions_block()
    query_event_block = query_event.to_prompt_block()

    if failure_neighbours:
        failure_lines = [_format_failure_neighbour(n) for n in failure_neighbours]
        failure_neighbours_block = "\n".join(failure_lines)
    else:
        failure_neighbours_block = "  (none — this may be a novel failure)"

    if contrastive_neighbours:
        contrastive_lines = [_format_contrastive_neighbour(n) for n in contrastive_neighbours]
        contrastive_block = "\n".join(contrastive_lines)
    else:
        contrastive_block = "  (not yet available — success pool below minimum)"

    return FAILURE_DIAGNOSIS_PROMPT.format(
        tag_definitions_block=tag_definitions_block,
        query_event_block=query_event_block,
        failure_neighbours_block=failure_neighbours_block,
        contrastive_block=contrastive_block,
        schema_version=SCHEMA_VERSION,
    )


def validate_failure_output(
    raw_text: str,
    valid_failure_ids: set,
    valid_contrastive_ids: set,
) -> TaggingResult:
    """ Parse and validate the failure diagnosis LLM output.

    Args:
        raw_text: Raw JSON string from LLM.
        valid_failure_ids: Set of image_path strings from failure neighbours.
        valid_contrastive_ids: Set of image_path strings from contrastive neighbours.

    Raises ValueError with a specific reason if validation fails.
    """
    # 1. Parse JSON
    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM output is not valid JSON: {e}")

    # 2. Check required keys
    for key in ("tags", "evidence_ids", "contrastive_ids", "causal_summary", "schema_version"):
        if key not in data:
            raise ValueError(f"Missing required key: '{key}'")

    # 3. Validate tags against FailureModeTag
    allowed = set(FailureModeTag.values())
    invalid_tags = [t for t in data["tags"] if t not in allowed]
    if invalid_tags:
        raise ValueError(
            f"Invalid tags not in controlled vocabulary: {invalid_tags}. "
            f"Allowed: {sorted(allowed)}"
        )
    if len(data["tags"]) == 0:
        raise ValueError("At least one tag is required.")

    # 4. Validate evidence_ids reference failure neighbours
    if not isinstance(data["evidence_ids"], list) or len(data["evidence_ids"]) == 0:
        raise ValueError("At least one evidence_id is required.")
    invalid_eids = [eid for eid in data["evidence_ids"] if eid not in valid_failure_ids]
    if invalid_eids:
        raise ValueError(
            f"Evidence IDs {invalid_eids} do not match any failure neighbour. "
            f"Valid: {sorted(valid_failure_ids)}"
        )

    # 5. Validate contrastive_ids (empty list is OK)
    if not isinstance(data["contrastive_ids"], list):
        raise ValueError("contrastive_ids must be a list.")
    if data["contrastive_ids"]:
        invalid_cids = [cid for cid in data["contrastive_ids"]
                        if cid not in valid_contrastive_ids]
        if invalid_cids:
            raise ValueError(
                f"Contrastive IDs {invalid_cids} do not match any contrastive neighbour. "
                f"Valid: {sorted(valid_contrastive_ids)}"
            )

    # 6. Validate schema_version
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version mismatch: got '{data['schema_version']}', "
            f"expected '{SCHEMA_VERSION}'"
        )

    # 7. Validate causal_summary
    causal_summary = data.get("causal_summary", "")
    if not isinstance(causal_summary, str) or len(causal_summary.strip()) < 10:
        raise ValueError("causal_summary must be a string of at least 10 characters.")

    return TaggingResult(
        tags=data["tags"],
        evidence_ids=data["evidence_ids"],
        summary=causal_summary.strip(),
        contrastive_ids=data["contrastive_ids"],
        schema_version=data["schema_version"],
    )


def diagnose_failure(
    query_event: EventSummary,
    failure_neighbours: list[dict],
    contrastive_neighbours: list[dict],
    model: str | None = None,
    max_retries: int = 2,
) -> TaggingResult:
    """ Run the failure diagnosis pipeline.

    Builds a failure diagnosis prompt, calls the LLM, validates output.
    Retries on validation failure with increasing temperature.

    Args:
        query_event: EventSummary with model_signals and disagreement.
        failure_neighbours: From failure_history_store.lookup_similar_failures().
        contrastive_neighbours: From failure_history_store.lookup_contrastive_successes().
        model: Ollama model name (defaults to config.LLM_MODEL_NAME).
        max_retries: Number of LLM call attempts.
    """
    import config as _config
    if model is None:
        model = _config.LLM_MODEL_NAME
    base_prompt = build_failure_prompt(query_event, failure_neighbours, contrastive_neighbours)
    allowed = ", ".join(FailureModeTag.values())

    valid_failure_ids = {n["image_path"] for n in failure_neighbours}
    valid_contrastive_ids = {n["image_path"] for n in contrastive_neighbours}

    last_error = None
    prompt = base_prompt
    # Use at least 3 attempts so vocabulary drift gets an extra regeneration
    attempts = max(max_retries, 3)
    for attempt in range(1, attempts + 1):
        raw_response = generate(
            prompt=prompt,
            model=model,
            temperature=0.05 * attempt,
        )

        try:
            result = validate_failure_output(
                raw_response, valid_failure_ids, valid_contrastive_ids,
            )
            return result
        except ValueError as e:
            last_error = e
            print(f"Validation failed (attempt {attempt}/{attempts}): {e}")
            # Regenerate with a stricter vocabulary reminder
            prompt = (
                f"{base_prompt}\n\n"
                f"IMPORTANT: the previous response was rejected with: {e}. "
                f"The ONLY valid tags are: {allowed}. Do NOT invent new tags."
            )

    raise RuntimeError(
        f"Failure diagnosis failed validation after {attempts} attempts. "
        f"Last error: {last_error}"
    )


# ---------------------------------------------------------------------------
# Original scene-tagging validation (kept for backward compatibility)
# ---------------------------------------------------------------------------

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


def tag_image(query_image_path, top_k=5, llm_model=None, max_retries=2):
    """ End-to-end RAG tagging pipeline for a single query image.

    Loads CLIP model, FAISS index, and metadata from disk, then runs:
    1. Retrieve similar images via FAISS
    2. Build structured prompt
    3. Call Ollama LLM
    4. Validate and return result
    """
    import pickle
    import config as _config
    if llm_model is None:
        llm_model = _config.LLM_MODEL_NAME
    from indexing.faiss_clip_indexer import load_clip_model, load_faiss_index
    from indexing.retrieval import retrieve_similar_images

    clip_model = load_clip_model()
    faiss_index, _ = load_faiss_index(_config.INDEX_PATH)

    with open("image_metadata.pkl", "rb") as f:
        data_dict = pickle.load(f)

    _, retrieved_items, distances = retrieve_similar_images(
        query_image_path, clip_model, faiss_index, data_dict, top_k=top_k,
    )

    if not retrieved_items:
        raise RuntimeError(f"No similar images found for {query_image_path}")

    all_items = list(data_dict.values())
    item_to_id = {id(v): k for k, v in enumerate(all_items)}

    neighbours = []
    for n_data, score in zip(retrieved_items, distances):
        image_id = item_to_id.get(id(n_data), -1)
        event = EventSummary.from_image_data(image_id, n_data)
        neighbours.append(NeighbourInfo(event=event, similarity_score=float(score)))

    query_event = _build_query_event(query_image_path, [(n.event.image_id, n.similarity_score, {}) for n in neighbours])
    valid_neighbour_ids = {n.event.image_id for n in neighbours}
    prompt = build_prompt(query_event, neighbours)

    last_error = None
    for attempt in range(1, max_retries + 1):
        raw_response = generate(
            prompt=prompt,
            model=llm_model,
            temperature=0.1 * attempt,
        )
        try:
            return validate_llm_output(raw_response, valid_neighbour_ids)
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
    parser.add_argument("--model", default=None, help="Ollama model name (defaults to config.LLM_MODEL_NAME)")
    parser.add_argument("--output", default=None, help="Path to export JSON result")
    args = parser.parse_args()

    if not check_model_available(args.model):
        print("WARNING: Ollama is not reachable at http://localhost:11434. Run 'ollama serve' and 'ollama pull llama3.2'.")

    result = tag_image(args.image, top_k=args.top_k, llm_model=args.model)

    print("\n=== RAG Tagging Result ===")
    print(f"Tags: {result.tags}")
    print(f"Evidence IDs: {result.evidence_ids}")
    print(f"Summary: {result.summary}")

    if args.output:
        export_result(result, args.image, args.output)
