""" RAG Tagger — Novel Failure Diagnosis
=========================================
The LLM is only called when no similar failure exists in history.
It receives the image's raw model signals and assigns failure mode tags.

When history has a match, tags are inherited directly in pipeline_audit.py
without calling this module at all.
"""

import json

from schemas import (
    EventSummary,
    FAILURE_TAG_DEFINITIONS,
    FailureModeTag,
    SCHEMA_VERSION,
    TaggingResult,
)
from inference.llm_client import generate


NOVEL_FAILURE_PROMPT = """\
You are a foundation model failure analyst. No similar past failures exist \
for this image yet, so you must diagnose it from its raw model signals alone.

## Allowed Failure Mode Tags — you MUST use ONLY these exact strings:
{allowed_tags}

## Tag Definitions:
{tag_definitions_block}

## Query Image Signals:
{query_event_block}

## Task:
Based solely on the model signals above, reason step-by-step:
1. Which signals are anomalous (low confidence, high entropy, mask instability, \
model disagreement)?
2. Which failure mode tags best explain the signal pattern?

Then produce a JSON object with exactly these fields:
- "tags": array of tags chosen ONLY from the allowed list above. At least one required.
- "evidence_ids": empty array [] — no confirmed failures available yet.
- "contrastive_ids": empty array [] — no contrastive data available yet.
- "causal_summary": a 2-4 sentence explanation of the likely failure cause \
based on the signals alone.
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


def build_novel_failure_prompt(query_event: EventSummary) -> str:
    """ Build the novel failure prompt from image signals alone."""
    return NOVEL_FAILURE_PROMPT.format(
        allowed_tags=", ".join(FailureModeTag.values()),
        tag_definitions_block=_build_tag_definitions_block(),
        query_event_block=query_event.to_prompt_block(),
        schema_version=SCHEMA_VERSION,
    )


def validate_novel_failure_output(raw_text: str) -> TaggingResult:
    """ Parse and validate LLM output for the novel failure path.

    evidence_ids and contrastive_ids must be empty lists — the LLM has
    nothing to cite on a cold start.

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

    # 3. Validate tags against FailureModeTag vocabulary
    allowed = set(FailureModeTag.values())
    invalid_tags = [t for t in data["tags"] if t not in allowed]
    if invalid_tags:
        raise ValueError(
            f"Invalid tags: {invalid_tags}. "
            f"Allowed: {sorted(allowed)}"
        )
    if len(data["tags"]) == 0:
        raise ValueError("At least one tag is required.")

    # 4. evidence_ids must be empty — nothing to cite on novel path
    if not isinstance(data["evidence_ids"], list):
        raise ValueError("evidence_ids must be a list.")
    if len(data["evidence_ids"]) != 0:
        raise ValueError(
            "evidence_ids must be an empty list [] on the novel failure path — "
            "no confirmed failures exist yet to cite."
        )

    # 5. contrastive_ids must be empty
    if not isinstance(data["contrastive_ids"], list):
        raise ValueError("contrastive_ids must be a list.")
    if len(data["contrastive_ids"]) != 0:
        raise ValueError(
            "contrastive_ids must be an empty list [] on the novel failure path."
        )

    # 6. schema_version
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version mismatch: got '{data['schema_version']}', "
            f"expected '{SCHEMA_VERSION}'"
        )

    # 7. causal_summary
    causal_summary = data.get("causal_summary", "")
    if not isinstance(causal_summary, str) or len(causal_summary.strip()) < 10:
        raise ValueError("causal_summary must be a non-empty string.")

    return TaggingResult(
        tags=data["tags"],
        evidence_ids=[],
        summary=causal_summary.strip(),
        contrastive_ids=[],
        schema_version=data["schema_version"],
    )


def diagnose_failure(
    query_event: EventSummary,
    failure_neighbours: list,
    contrastive_neighbours: list,
    model: str | None = None,
    max_retries: int = 3,
) -> TaggingResult:
    """ Diagnose a novel failure from image signals alone.

    failure_neighbours and contrastive_neighbours are accepted for API
    compatibility but must be empty — if history exists, tags should be
    inherited directly in pipeline_audit.py without calling this function.

    Args:
        query_event: EventSummary with model_signals and disagreement attached.
        failure_neighbours: Must be empty list.
        contrastive_neighbours: Must be empty list.
        model: Groq model name (defaults to config.LLM_MODEL_NAME).
        max_retries: Number of LLM call attempts.
    """
    import config as _config
    if model is None:
        model = _config.LLM_MODEL_NAME

    if failure_neighbours:
        raise ValueError(
            "diagnose_failure called with non-empty failure_neighbours. "
            "Inherit tags directly from history instead of calling the LLM."
        )

    allowed = ", ".join(FailureModeTag.values())
    base_prompt = build_novel_failure_prompt(query_event)

    last_error = None
    prompt = base_prompt
    for attempt in range(1, max_retries + 1):
        raw_response = generate(
            prompt=prompt,
            model=model,
            temperature=0.05 * attempt,
        )
        try:
            return validate_novel_failure_output(raw_response)
        except ValueError as e:
            last_error = e
            print(f"  Validation failed (attempt {attempt}/{max_retries}): {e}")
            prompt = (
                f"{base_prompt}\n\n"
                f"IMPORTANT: the previous response was rejected with: {e}. "
                f"The ONLY valid tags are: {allowed}. "
                f"evidence_ids and contrastive_ids MUST be empty lists []."
            )

    raise RuntimeError(
        f"Novel failure diagnosis failed after {max_retries} attempts. "
        f"Last error: {last_error}"
    )