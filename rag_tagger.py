""" RAG Tagging Module: retrieval -> LLM tagging -> validation."""

import json

from schemas import AllowedTag, EventSummary, NeighbourInfo, TaggingResult
import llm_client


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


def tag_image(query_image_path, top_k=5, model="llama3.2", max_retries=2):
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
