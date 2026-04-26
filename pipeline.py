""" Pipeline Coordinator
========================
Runs the CLIP interpretability pipeline over ImageNet-A images and
writes batch_results.json.

Usage:
    # Step 1 — download data and build FAISS index
    python imagenet_a_loader.py
    python indexing/faiss_clip_indexer.py

    # Step 2 — run interpretability pipeline
    python pipeline.py

    # Step 3 — build probe bank and entanglement scores
    python -m interpretability.probing --batch batch_results.json
"""

import json
import pickle
from pathlib import Path

import config
from indexing.faiss_clip_indexer import load_clip_model, load_faiss_index
from pipeline_audit import run_audit_batch

BATCH_OUTPUT_PATH = getattr(config, "BATCH_OUTPUT_PATH", "batch_results.json")
IMAGE_FOLDER = getattr(config, "IMAGE_FOLDER", "images/")
IMAGE_EXTENSIONS = getattr(config, "IMAGE_EXTENSIONS", {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"})
METADATA_PATH = "image_metadata.pkl"


def _discover_images(folder: str, extensions: set) -> list[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(
            f"Image folder not found: {folder}\n"
            "Run: python imagenet_a_loader.py"
        )
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions)


def main() -> None:
    # Load metadata — prefer ImageNet-A loader, fall back to COCO
    if not Path(METADATA_PATH).exists():
        print("[Pipeline] image_metadata.pkl not found. Running ImageNet-A loader...")
        from imagenet_loader import extract_data
        import os, shutil
        image_data = extract_data()
        os.makedirs(IMAGE_FOLDER, exist_ok=True)
        for data in image_data.values():
            src = data["image_path"]
            dst = os.path.join(IMAGE_FOLDER, os.path.basename(src))
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
            data["image_path"] = dst
        with open(METADATA_PATH, "wb") as f:
            pickle.dump(image_data, f)
        print(f"[Pipeline] Metadata saved ({len(image_data)} images).")

    all_images = _discover_images(IMAGE_FOLDER, IMAGE_EXTENSIONS)
    query_size = getattr(config, "QUERY_SIZE", len(all_images))
    images = all_images[:query_size]
    total = len(images)

    print(f"[Pipeline] {total} image(s) queued (ImageNet-A).")
    print("[Pipeline] Loading shared artefacts (CLIP, FAISS, metadata)...")

    clip_model = load_clip_model()
    faiss_index, _ = load_faiss_index(config.INDEX_PATH)
    with open(METADATA_PATH, "rb") as f:
        data_dict = pickle.load(f)

    print("[Pipeline] Running interpretability audit pipeline...")
    result = run_audit_batch(images, clip_model, faiss_index, data_dict)

    output = {
        "summary": result.get("summary", {}),
        "results": result.get("results", []),
    }

    class _Encoder(json.JSONEncoder):
        def default(self, obj):
            import numpy as np
            if isinstance(obj, np.bool_): return bool(obj)
            if isinstance(obj, np.integer): return int(obj)
            if isinstance(obj, np.floating): return float(obj)
            if isinstance(obj, np.ndarray): return obj.tolist()
            return super().default(obj)

    with open(BATCH_OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2, cls=_Encoder)

    n = len(output["results"])
    summary = output["summary"]
    print(f"\n[Pipeline] Done. {n} records written to '{BATCH_OUTPUT_PATH}'.")
    print(f"  Failures: {summary.get('failures', '?')} / {summary.get('total', '?')} "
          f"({summary.get('failures', 0) / max(summary.get('total', 1), 1) * 100:.1f}%)")
    print()
    print("Next — build probe bank:")
    print(f"  python -m interpretability.probing --batch {BATCH_OUTPUT_PATH}")


if __name__ == "__main__":
    main()