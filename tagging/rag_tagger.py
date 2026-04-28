""" RAG Tagging Module (v5.0)

Tags are fully rule-based — assigned by geometry and interpretability signals
in pipeline_audit.py. The LLM does one thing only: writes a brief explanation
based on the tags and signal values, with NO mention of GT class or predictions.
This makes the explanation safe to inherit by similar failures in Stage 1.

Stage 1 inheritance: tags AND explanation are inherited verbatim from history
when cos_sim >= threshold. No LLM call needed.
"""

import json
import re

from schemas import (
    AllowedTag,
    EventSummary,
    SCHEMA_VERSION,
    TaggingResult,
)
from inference.llm_client import generate, check_model_available


EXPLANATION_PROMPT = """\
A CLIP vision model failed to classify an image. Write 2-3 concise lines \
explaining why, based only on the failure tags and signal values. \
Do NOT mention the GT class name or CLIP predictions — the explanation \
must be reusable for similar failures.

Failure tags: {tags}
Geometry: {geometry_type}
Neighbourhood purity: {purity:.3f}
Mean neighbour distance: {mean_dist:.3f}
Local density: {local_density:.2f}
Failure layer: {failure_layer}
Distinct neighbour classes: {n_distinct}

Explain what the tags and scores together indicate about this failure type. \
Reference the specific values. Be concise and precise.

Output JSON only:
{{"explanation": "<2-3 lines>"}}"""


def _norm(path: str) -> str:
    return re.sub(r"[_ ]+", "", path).lower()


def generate_explanation(
    tags: list[str],
    geometry_type: str,
    purity: float,
    mean_dist: float,
    local_density: float,
    failure_layer,
    n_distinct: int,
    model: str | None = None,
    max_retries: int = 2,
) -> str:
    """Generate a brief signal-based explanation, safe to inherit."""
    import config as _config
    if model is None:
        model = _config.LLM_MODEL_NAME

    failure_layer_str = str(failure_layer) if failure_layer is not None else "not localised"

    prompt = EXPLANATION_PROMPT.format(
        tags=", ".join(tags),
        geometry_type=geometry_type,
        purity=purity,
        mean_dist=mean_dist,
        local_density=local_density,
        failure_layer=failure_layer_str,
        n_distinct=n_distinct,
    )

    for attempt in range(1, max_retries + 1):
        raw = generate(prompt=prompt, model=model, temperature=0.05 * attempt)
        try:
            data = json.loads(raw.strip())
            explanation = data.get("explanation", "").strip()
            if len(explanation) >= 20:
                return explanation
        except (json.JSONDecodeError, KeyError):
            continue

    # Fallback — construct from values directly
    return (
        f"{geometry_type} failure with {len(tags)} tag(s): {', '.join(tags)}. "
        f"Neighbourhood purity={purity:.3f}, mean_dist={mean_dist:.3f}, "
        f"failure_layer={failure_layer_str}."
    )


def diagnose_failure(
    query_event: EventSummary,
    failure_neighbours: list[dict],
    contrastive_neighbours: list[dict],
    model: str | None = None,
    max_retries: int = 2,
    geometry_type: str = "AMBIGUOUS",
    primary_tag: str = "OOD_FAILURE",
    rule_based_tags: list[str] | None = None,
) -> TaggingResult:
    """Generate signal-based explanation for rule-determined tags.

    Tags come in via rule_based_tags — fully determined before this call.
    LLM writes a brief explanation referencing tags and signal values only.
    No GT label, no CLIP predictions — explanation is safe to inherit.
    """
    tags = list(rule_based_tags) if rule_based_tags else [primary_tag]

    # Extract signals from query_event
    purity = 0.0
    mean_dist = 0.0
    local_density = 0.0
    failure_layer = None
    n_distinct = 0

    if query_event.interpretability is not None:
        interp = query_event.interpretability
        purity = interp.neighbourhood_purity
        mean_dist = interp.mean_neighbour_distance
        local_density = interp.local_density
        failure_layer = interp.failure_layer
        n_distinct = getattr(interp, "n_distinct_labels", 0)

    explanation = generate_explanation(
        tags=tags,
        geometry_type=geometry_type,
        purity=purity,
        mean_dist=mean_dist,
        local_density=local_density,
        failure_layer=failure_layer,
        n_distinct=n_distinct,
        model=model,
        max_retries=max_retries,
    )

    # Evidence IDs from failure neighbours
    evidence_ids = [n["image_path"] for n in failure_neighbours[:3]]

    return TaggingResult(
        tags=tags,
        evidence_ids=evidence_ids,
        summary=explanation,
        schema_version=SCHEMA_VERSION,
    )


# ---------------------------------------------------------------------------
# Legacy compatibility
# ---------------------------------------------------------------------------

def validate_llm_output(raw_text, valid_neighbour_ids):
    """Original scene-tagging validator — kept for backward compatibility."""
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

    norm_map = {_norm(str(p)): p for p in valid_neighbour_ids}
    remapped = []
    for eid in data["evidence_ids"]:
        canonical = norm_map.get(_norm(str(eid)))
        if canonical is not None:
            remapped.append(canonical)
    data["evidence_ids"] = remapped

    summary = data.get("summary", "")
    if not isinstance(summary, str) or len(summary.strip()) < 10:
        raise ValueError("Summary must be at least 10 characters.")

    return TaggingResult(
        tags=data["tags"],
        evidence_ids=data["evidence_ids"],
        summary=summary.strip(),
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    if not check_model_available(args.model):
        print("WARNING: Ollama not reachable.")