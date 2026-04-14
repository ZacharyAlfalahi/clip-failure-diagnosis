""" FastAPI endpoint for online failure diagnosis.

Provides a POST /diagnose endpoint that accepts an image upload and
returns full failure diagnosis JSON. Models are loaded once at startup.

Run with: uvicorn api:app --host 0.0.0.0 --port 8000
"""

import io
import os
import tempfile
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

import config
from schemas import SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Global model state (loaded once at startup)
# ---------------------------------------------------------------------------
_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """ Load all models at startup, free on shutdown."""
    from indexing.faiss_clip_indexer import load_clip_model, load_faiss_index
    from inference.model_runner import (
        _encode_coco_text_prompts,
        load_sam_model,
        run_signal_extraction,
    )
    from stores.failure_history_store import (
        load_failure_history,
        lookup_contrastive_successes,
        lookup_similar_failures,
    )
    from stores.tag_history_store import embed_image

    import pickle

    print("[API] Loading models...")
    clip_model = load_clip_model()
    faiss_index, _ = load_faiss_index(config.INDEX_PATH)

    metadata_path = "image_metadata.pkl"
    if os.path.exists(metadata_path):
        with open(metadata_path, "rb") as f:
            data_dict = pickle.load(f)
    else:
        data_dict = {}

    text_embeddings = _encode_coco_text_prompts(clip_model)
    sam_predictor = load_sam_model()
    failure_index, failure_meta, success_index, success_meta = load_failure_history()

    _state["clip_model"] = clip_model
    _state["faiss_index"] = faiss_index
    _state["data_dict"] = data_dict
    _state["text_embeddings"] = text_embeddings
    _state["sam_predictor"] = sam_predictor
    _state["failure_index"] = failure_index
    _state["failure_meta"] = failure_meta
    _state["success_index"] = success_index
    _state["success_meta"] = success_meta
    _state["embed_image"] = embed_image
    _state["run_signal_extraction"] = run_signal_extraction
    _state["lookup_similar_failures"] = lookup_similar_failures
    _state["lookup_contrastive_successes"] = lookup_contrastive_successes

    print("[API] All models loaded. Ready to serve.")
    yield

    # Cleanup
    _state.clear()
    print("[API] Shutdown complete.")


app = FastAPI(
    title="Failure Auditing API",
    version=SCHEMA_VERSION,
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    """ Health check endpoint."""
    models_loaded = all(
        k in _state
        for k in ("clip_model", "faiss_index", "sam_predictor")
    )
    return {"status": "ok" if models_loaded else "loading", "schema_version": SCHEMA_VERSION}


@app.post("/diagnose")
async def diagnose(
    image: UploadFile = File(...),
    tier2: bool = Query(default=False, description="Force Tier 2 signal extraction"),
):
    """ Diagnose foundation model failures for an uploaded image.

    Returns full signal extraction result with optional failure diagnosis.
    """
    # Save uploaded image to temp file
    contents = await image.read()
    suffix = os.path.splitext(image.filename or "image.jpg")[1] or ".jpg"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        # Validate image
        try:
            img = Image.open(tmp_path)
            img.verify()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={"error": "Invalid image file."},
            )

        # Run signal extraction
        extraction = _state["run_signal_extraction"](
            image_path=tmp_path,
            clip_model=_state["clip_model"],
            faiss_index=_state["faiss_index"],
            data_dict=_state["data_dict"],
            sam_predictor=_state["sam_predictor"],
            text_embeddings=_state["text_embeddings"],
            coco_category_count=0,
        )

        result = extraction.to_dict()

        # If failure candidate, look up similar failures
        if extraction.is_failure_candidate:
            import faiss as faiss_lib

            emb = _state["embed_image"](tmp_path, _state["clip_model"])
            failure_neighbours = _state["lookup_similar_failures"](
                emb, _state["failure_index"], _state["failure_meta"],
            )
            contrastive_neighbours = _state["lookup_contrastive_successes"](
                emb, _state["success_index"], _state["success_meta"],
            )
            result["failure_neighbours"] = failure_neighbours
            result["contrastive_neighbours"] = contrastive_neighbours

            # Run failure agent pipeline
            from dashboard.agent import run_failure_agent_pipeline

            agent_result = run_failure_agent_pipeline(
                signals=extraction.signals.to_dict(),
                disagreement=extraction.disagreement.to_dict(),
                failure_neighbours=failure_neighbours,
                contrastive_neighbours=contrastive_neighbours,
            )
            result["agent_decision"] = agent_result

        return result

    finally:
        os.unlink(tmp_path)
