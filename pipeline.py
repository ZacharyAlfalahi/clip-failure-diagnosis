"""
Image Tagging Pipeline
======================
Combines CLIP+FAISS similarity search with RAG-based LLM tagging.

Loads pre-built artefacts from disk:
  - config.INDEX_PATH          (FAISS vector index)
  - image_metadata.pkl        (data_dict of image metadata)

Strategy:
- If the top neighbour similarity >= config.THRESHOLD  fast path (inherit labels).
- Otherwise                                            LLM RAG tagging path.

Run with:
    python pipeline.py
"""

import json
import pickle

from PIL import Image

import config
import llm_client
from retrieval import retrieve_similar_images
from faiss_clip_indexer import load_faiss_index, load_clip_model
from schemas import AllowedTag, EventSummary, NeighbourInfo, TaggingResult
from rag_tagger import build_prompt, validate_llm_output

METADATA_PATH = "image_metadata.pkl"


# Fast path: inherit labels from the nearest neighbour
def _tags_from_neighbour(neighbour: NeighbourInfo) -> TaggingResult:
    """
    Reuse tags from the nearest neighbour.
    Returns an empty tag list if none are stored (caller falls back to LLM).
    """
    event = neighbour.event
    existing_tags = getattr(event, "tags", []) or []
    allowed = set(AllowedTag.values())
    valid_tags = [t for t in existing_tags if t in allowed]

    return TaggingResult(
        tags=valid_tags,
        evidence_ids=[event.image_id],
        summary=(
            f"Near-duplicate detected (similarity={neighbour.similarity_score:.4f} "
            f">= {config.THRESHOLD}). Labels inherited from image ID {event.image_id}."
        ),
    )


# LLM path: full RAG tagging
def _tag_with_llm(
    query_event: EventSummary,
    neighbours: list,
    max_retries: int = 2,
) -> TaggingResult:
    """Call the LLM tagging pipeline with retries."""
    valid_neighbour_ids = {n.event.image_id for n in neighbours}
    prompt = build_prompt(query_event, neighbours)

    last_error = None
    for attempt in range(1, max_retries + 1):
        raw_response = llm_client.generate(
            prompt=prompt,
            model=config.LLM_MODEL_NAME,
            temperature=0.1 * attempt,
        )
        try:
            return validate_llm_output(raw_response, valid_neighbour_ids)
        except ValueError as e:
            last_error = e
            print(f"  Validation failed (attempt {attempt}/{max_retries}): {e}")

    raise RuntimeError(
        f"LLM output failed validation after {max_retries} attempts. "
        f"Last error: {last_error}"
    )


# Query event builder
def _build_query_event(
    query_image_path: str,
    retrieved_items: list,
    data_dict: dict,
) -> EventSummary:
    """Return an EventSummary for the query image."""
    all_items = list(data_dict.values())

    for img_data in retrieved_items:
        if img_data.get("image_path") == query_image_path:
            image_id = all_items.index(img_data) if img_data in all_items else -1
            return EventSummary.from_image_data(image_id, img_data)

    # External image not in the dataset — build a minimal EventSummary
    try:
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


# Main pipeline
def run_pipeline() -> TaggingResult:
    """
    End-to-end tagging pipeline using settings from config.py.

    1. Load CLIP model, FAISS index, and metadata from disk.
    2. Retrieve top-k similar images.
    3. If top similarity >= config.THRESHOLD  →  fast path (inherit labels).
    4. Otherwise                              →  LLM RAG tagging path.
    """
    print(f"\n[Pipeline] Query image : {config.QUERY_IMAGE_PATH}")
    print(f"[Pipeline] Top-k       : {config.TOP_K}")
    print(f"[Pipeline] Threshold   : {config.THRESHOLD}")
    print(f"[Pipeline] LLM model   : {config.LLM_MODEL_NAME}")

    # Load persisted artefacts
    print("\n[Pipeline] Loading CLIP model...")
    model = load_clip_model()

    print("[Pipeline] Loading FAISS index from disk...")
    index, _ = load_faiss_index(config.INDEX_PATH)

    print(f"[Pipeline] Loading image metadata from {METADATA_PATH}...")
    with open(METADATA_PATH, "rb") as f:
        data_dict = pickle.load(f)

    # Retrieve neighbours
    query_input, retrieved_items, distances = retrieve_similar_images(
        config.QUERY_IMAGE_PATH, model, index, data_dict, top_k=config.TOP_K
    )

    if not retrieved_items:
        raise RuntimeError(f"No similar images found for {config.QUERY_IMAGE_PATH}")

    # Assign stable integer IDs by position in data_dict
    all_items = list(data_dict.values())
    item_to_id = {id(v): k for k, v in enumerate(all_items)}

    query_event = _build_query_event(config.QUERY_IMAGE_PATH, retrieved_items, data_dict)

    neighbours = []
    for img_data, score in zip(retrieved_items, distances):
        image_id = item_to_id.get(id(img_data), -1)
        event = EventSummary.from_image_data(image_id, img_data)
        neighbours.append(NeighbourInfo(event=event, similarity_score=float(score)))

    # Decide which path to take
    top_neighbour = neighbours[0]
    top_score = top_neighbour.similarity_score

    print(f"\n[Pipeline] Top neighbour similarity: {top_score:.4f}")

    if top_score >= config.THRESHOLD:
        print("[Pipeline] HIGH similarity → fast path: inheriting existing labels.")
        result = _tags_from_neighbour(top_neighbour)
        if result.tags:
            return result
        print("[Pipeline] No stored tags on neighbour → falling back to LLM path.")

    # LLM RAG tagging
    print("[Pipeline] LOW similarity → LLM RAG tagging path.")
    return _tag_with_llm(query_event, neighbours)



def export_result(result: TaggingResult) -> None:
    """Write a TaggingResult to config.TAGS_OUTPUT_PATH."""
    data = {
        "query_image": config.QUERY_IMAGE_PATH,
        "result": result.to_dict(),
    }
    with open(config.TAGS_OUTPUT_PATH, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[Pipeline] Result exported to {config.TAGS_OUTPUT_PATH}")


if __name__ == "__main__":
    if not llm_client.check_model_available(config.LLM_MODEL_NAME):
        print("WARNING: Ollama is not reachable at localhost:11434.")
        print("Install and start Ollama: https://ollama.com")
        print("(Only required if similarity falls below the threshold.)\n")

    result = run_pipeline()

    print("\n=== Tagging Result ===")
    print(f"Tags         : {result.tags}")
    print(f"Evidence IDs : {result.evidence_ids}")
    print(f"Summary      : {result.summary}")

    export_result(result)