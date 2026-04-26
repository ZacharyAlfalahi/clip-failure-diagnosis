""" Pipeline Coordinator
========================
Runs the RAG tagging pipeline and failure audit pipeline concurrently,
merges their outputs by image path, and writes batch_results.json.

Usage:
    python pipeline.py
"""

import json
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import config


class _NumpyJSONEncoder(json.JSONEncoder):
    """ Coerce numpy scalars / arrays to plain Python types. Needed because
    signal extraction leaks numpy.bool_, numpy.float32 etc. into the records
    (e.g. derived-flag fields in ModelSignals, DINO low_detection_confidence).
    """

    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
from indexing.faiss_clip_indexer import load_clip_model, load_faiss_index
from inference.llm_client import check_model_available
from pipeline_tag import run_batch, IMAGE_EXTENSIONS, IMAGE_FOLDER, METADATA_PATH
from pipeline_audit import run_audit_batch

BATCH_OUTPUT_PATH = getattr(config, "BATCH_OUTPUT_PATH", "batch_results.json")


def _discover_images(folder: str, extensions: set) -> list[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions)


def _merge_results(tag_records: list[dict], audit_records: list[dict]) -> list[dict]:
    """ Merge tag and audit records for the same images by image_path.

    Audit fields (model_signals, failure_diagnosis, cross_model_disagreement,
    is_failure_candidate) are grafted onto the tag record. The tag record's
    structural fields (features, tag_proposal, retrieved_neighbours, provenance)
    are preserved as the authoritative base.
    """
    audit_by_path = {r["image_path"]: r for r in audit_records}

    merged = []
    for tag_rec in tag_records:
        path = tag_rec["image_path"]
        audit_rec = audit_by_path.get(path)
        if audit_rec:
            tag_rec = dict(tag_rec)
            tag_rec["model_signals"] = audit_rec.get("model_signals")
            tag_rec["cross_model_disagreement"] = audit_rec.get("cross_model_disagreement")
            tag_rec["failure_diagnosis"] = audit_rec.get("failure_diagnosis")
            tag_rec["is_failure_candidate"] = audit_rec.get("is_failure_candidate", False)
        merged.append(tag_rec)

    # Append any audit records for images not covered by the tag pipeline
    tag_paths = {r["image_path"] for r in tag_records}
    for audit_rec in audit_records:
        if audit_rec["image_path"] not in tag_paths:
            merged.append(audit_rec)

    return merged


def main() -> None:
    if not check_model_available():
        print("WARNING: Ollama not reachable at http://localhost:11434.")
        print("         LLM tagging will fail. Run 'ollama serve' and 'ollama pull llama3.2'.\n")

    # Discover images once
    all_images = _discover_images(IMAGE_FOLDER, IMAGE_EXTENSIONS)
    query_size = getattr(config, "QUERY_SIZE", len(all_images))
    images = all_images[:query_size]
    total = len(images)

    print(f"[Pipeline] {total} image(s) queued for processing.")
    print(f"[Pipeline] Running tag + audit pipelines concurrently...\n")

    # Load shared artefacts once (avoids double-loading CLIP)
    print("[Pipeline] Loading shared artefacts (CLIP, FAISS, metadata)...")
    model = load_clip_model()
    faiss_index, _ = load_faiss_index(config.INDEX_PATH)
    with open(METADATA_PATH, "rb") as f:
        data_dict = pickle.load(f)

    tag_result: dict = {}
    audit_result: dict = {}

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(run_batch, images, model, faiss_index, data_dict): "tag",
            executor.submit(run_audit_batch, images, model, faiss_index, data_dict): "audit",
        }
        for future in as_completed(futures):
            label = futures[future]
            try:
                result = future.result()
                if label == "tag":
                    tag_result = result
                else:
                    audit_result = result
                print(f"\n[Pipeline] {label.capitalize()} pipeline complete.")
            except Exception as exc:
                print(f"\n[Pipeline] {label.capitalize()} pipeline raised an error: {exc}")

    # Merge and write output
    tag_records = tag_result.get("results", [])
    audit_records = audit_result.get("results", [])
    merged_records = _merge_results(tag_records, audit_records)

    output = {
        "summary": {
            "tag": tag_result.get("summary", {}),
            "audit": audit_result.get("summary", {}),
            "total_merged": len(merged_records),
        },
        "results": merged_records,
    }

    with open(BATCH_OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2, cls=_NumpyJSONEncoder)

    print(f"\n[Pipeline] Results written to '{BATCH_OUTPUT_PATH}' ({len(merged_records)} records).")


if __name__ == "__main__":
    main()
