""" RAG Tagging Module: retrieval -> LLM tagging -> validation.

Updated for CLIP-only interpretability pipeline (v2.0).
Uses updated failure taxonomy (OOD_FAILURE, BOUNDARY_FAILURE) and
fuzzy evidence ID normalisation to handle LLM space→underscore conversion.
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


FAILURE_DIAGNOSIS_PROMPT = """\
You are a foundation model failure analyst. Diagnose why CLIP failed on a \
query image by analysing confidence signals, representation geometry, \
layer-wise failure localisation, similar confirmed failures, and contrastive successes.

## Failure Mode Tags (ONLY use tags from this list):
{tag_definitions_block}

## Query Image:
{query_event_block}

## Similar Confirmed Failures:
{failure_neighbours_block}

## Contrastive Successes:
{contrastive_block}

## Disambiguation:
- OOD_FAILURE vs BOUNDARY_FAILURE: OOD = sparse region far from any cluster; BOUNDARY = dense region between two class clusters
- ZERO_SHOT vs FINE_GRAINED: ZERO_SHOT = very low confidence, image unrecognised; FINE_GRAINED = moderate confidence but mixed neighbourhood
- LOW_TEXTURE vs LIGHTING_EXTREME: LOW_TEXTURE = featureless surfaces; LIGHTING_EXTREME = extreme exposure

## Task:
Produce a JSON object with exactly these fields:
- "tags": array of failure mode tags. At least one required.
- "evidence_ids": array of image paths from Similar Confirmed Failures. \
Copy EXACT paths including spaces. If no Similar Confirmed Failures are listed above, use [].
- "contrastive_ids": array of image paths from Contrastive Successes. May be empty.
- "causal_summary": 2-4 sentence causal explanation referencing specific signals.
- "schema_version": "{schema_version}"

Respond with ONLY the JSON object. No other text."""


def _build_tag_definitions_block() -> str:
    lines = []
    for tag_name, info in FAILURE_TAG_DEFINITIONS.items():
        lines.append(
            f"- {tag_name} [class={info['class']}, "
            f"models={', '.join(info['models'])}]: {info['definition']}"
        )
    return "\n".join(lines)


def _format_failure_neighbour(entry: dict) -> str:
    sim = entry.get("similarity", 0.0)
    path = entry.get("image_path", "unknown")
    tags = entry.get("tags", [])
    severity = entry.get("severity", 0.0)
    signals = entry.get("signals", {})
    sig_parts = [f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                 for k, v in list(signals.items())[:6]]
    return (
        f"  (similarity={sim:.4f}) {path} | "
        f"tags: {tags} | severity: {severity:.2f} | "
        f"signals: {', '.join(sig_parts)}"
    )


def _format_contrastive_neighbour(entry: dict) -> str:
    sim = entry.get("similarity", 0.0)
    path = entry.get("image_path", "unknown")
    signals = entry.get("signals", {})
    sig_parts = [f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                 for k, v in list(signals.items())[:6]]
    return f"  (similarity={sim:.4f}) {path} | signals: {', '.join(sig_parts)}"


def build_failure_prompt(
    query_event: EventSummary,
    failure_neighbours: list[dict],
    contrastive_neighbours: list[dict],
) -> str:
    tag_definitions_block = _build_tag_definitions_block()
    query_event_block = query_event.to_prompt_block()

    if failure_neighbours:
        failure_neighbours_block = "\n".join(
            _format_failure_neighbour(n) for n in failure_neighbours
        )
    else:
        failure_neighbours_block = "  (none — this may be a novel failure)"

    if contrastive_neighbours:
        contrastive_block = "\n".join(
            _format_contrastive_neighbour(n) for n in contrastive_neighbours
        )
    else:
        contrastive_block = "  (not yet available — success pool below minimum)"

    return FAILURE_DIAGNOSIS_PROMPT.format(
        tag_definitions_block=tag_definitions_block,
        query_event_block=query_event_block,
        failure_neighbours_block=failure_neighbours_block,
        contrastive_block=contrastive_block,
        schema_version=SCHEMA_VERSION,
    )


def _norm(path: str) -> str:
    """Normalise path for fuzzy matching.
    Handles LLM variations: spaces dropped, underscores collapsed,
    e.g. goose_goose matches goose _ goose matches goose goose.
    """
    import re
    # Remove all spaces and underscores then lowercase
    return re.sub(r"[_ ]+", "", path).lower()


def validate_failure_output(
    raw_text: str,
    valid_failure_ids: set,
    valid_contrastive_ids: set,
) -> TaggingResult:
    """Parse and validate failure diagnosis LLM output with fuzzy ID matching."""
    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM output is not valid JSON: {e}")

    for key in ("tags", "evidence_ids", "contrastive_ids", "causal_summary", "schema_version"):
        if key not in data:
            raise ValueError(f"Missing required key: '{key}'")

    allowed = set(FailureModeTag.values())
    invalid_tags = [t for t in data["tags"] if t not in allowed]
    if invalid_tags:
        raise ValueError(
            f"Invalid tags: {invalid_tags}. Allowed: {sorted(allowed)}"
        )
    if len(data["tags"]) == 0:
        raise ValueError("At least one tag is required.")

    # Fuzzy evidence ID matching — remap normalised LLM paths to canonical paths
    norm_failure_map = {_norm(p): p for p in valid_failure_ids}
    norm_contrastive_map = {_norm(p): p for p in valid_contrastive_ids}

    if not isinstance(data["evidence_ids"], list):
        raise ValueError("evidence_ids must be a list.")

    # When no failure neighbours exist yet (empty history pool),
    # evidence_ids must be empty — nothing to cite.
    if not valid_failure_ids:
        data["evidence_ids"] = []
    else:
        if len(data["evidence_ids"]) == 0:
            raise ValueError("At least one evidence_id is required.")
        remapped_eids, invalid_eids = [], []
        for eid in data["evidence_ids"]:
            canonical = norm_failure_map.get(_norm(str(eid)))
            if canonical:
                remapped_eids.append(canonical)
            else:
                invalid_eids.append(eid)
        if invalid_eids:
            raise ValueError(
                f"Evidence IDs {invalid_eids} do not match any failure neighbour. "
                f"Valid: {sorted(valid_failure_ids)}"
            )
        data["evidence_ids"] = remapped_eids

    if not isinstance(data["contrastive_ids"], list):
        raise ValueError("contrastive_ids must be a list.")
    if data["contrastive_ids"]:
        remapped_cids, invalid_cids = [], []
        for cid in data["contrastive_ids"]:
            canonical = norm_contrastive_map.get(_norm(str(cid)))
            if canonical:
                remapped_cids.append(canonical)
            else:
                invalid_cids.append(cid)
        if invalid_cids:
            raise ValueError(
                f"Contrastive IDs {invalid_cids} do not match any contrastive neighbour. "
                f"Valid: {sorted(valid_contrastive_ids)}"
            )
        data["contrastive_ids"] = remapped_cids

    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version mismatch: got '{data['schema_version']}', "
            f"expected '{SCHEMA_VERSION}'"
        )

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
    max_retries: int = 3,
) -> TaggingResult:
    """Run the failure diagnosis pipeline with LLM."""
    import config as _config
    if model is None:
        model = _config.LLM_MODEL_NAME

    base_prompt = build_failure_prompt(query_event, failure_neighbours, contrastive_neighbours)
    allowed = ", ".join(FailureModeTag.values())
    valid_failure_ids = {n["image_path"] for n in failure_neighbours}
    valid_contrastive_ids = {n["image_path"] for n in contrastive_neighbours}

    last_error = None
    prompt = base_prompt
    for attempt in range(1, max_retries + 1):
        raw_response = generate(prompt=prompt, model=model, temperature=0.05 * attempt)
        try:
            return validate_failure_output(raw_response, valid_failure_ids, valid_contrastive_ids)
        except ValueError as e:
            last_error = e
            print(f"Validation failed (attempt {attempt}/{max_retries}): {e}")
            prompt = (
                f"{base_prompt}\n\n"
                f"IMPORTANT: previous response rejected: {e}. "
                f"ONLY valid tags: {allowed}. "
                f"For evidence_ids, copy EXACT image paths from 'Similar Confirmed Failures' — "
                f"preserve spaces exactly as shown."
            )

    raise RuntimeError(
        f"Failure diagnosis failed after {max_retries} attempts. Last error: {last_error}"
    )


# ---------------------------------------------------------------------------
# Original scene-tagging (kept for backward compatibility)
# ---------------------------------------------------------------------------

def validate_llm_output(raw_text, valid_neighbour_ids):
    """Parse and validate scene tagging LLM output."""
    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM output is not valid JSON: {e}")

    for key in ("tags", "evidence_ids", "summary"):
        if key not in data:
            raise ValueError(f"Missing required key: '{key}'")

    allowed = set(AllowedTag.values())
    invalid_tags = [t for t in data["tags"] if t not in allowed]
    if invalid_tags:
        raise ValueError(f"Invalid tags: {invalid_tags}. Allowed: {sorted(allowed)}")
    if len(data["tags"]) == 0:
        raise ValueError("At least one tag is required.")

    norm_map = {_norm(str(p)): p for p in valid_neighbour_ids}
    remapped, invalid_ids = [], []
    for eid in data["evidence_ids"]:
        canonical = norm_map.get(_norm(str(eid)))
        if canonical is not None:
            remapped.append(canonical)
        else:
            invalid_ids.append(eid)
    if invalid_ids:
        raise ValueError(
            f"Evidence IDs {invalid_ids} do not match any retrieved neighbour. "
            f"Valid IDs: {sorted(valid_neighbour_ids)}"
        )
    if len(remapped) == 0:
        raise ValueError("At least one evidence_id is required.")
    data["evidence_ids"] = remapped

    summary = data.get("summary", "")
    if not isinstance(summary, str) or len(summary.strip()) < 10:
        raise ValueError("Summary must be at least 10 characters.")

    return TaggingResult(tags=data["tags"], evidence_ids=data["evidence_ids"], summary=summary.strip())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    if not check_model_available(args.model):
        print("WARNING: Ollama not reachable. Run 'ollama serve' and 'ollama pull llama3.2'.")