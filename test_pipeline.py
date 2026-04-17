#!/usr/bin/env python3
"""
test_failure_pipeline.py
========================
Standalone end-to-end test for the failure auditing path.

Injects a forced failure candidate into the pipeline without running
real model inference, then verifies:
  1. Failure candidate is correctly identified
  2. Contrastive retrieval runs without error
  3. RAG tagger produces a valid AuditResult
  4. Agent routing assigns the correct disposition (skipped for now)
  5. History lookup finds neighbors on second run

Usage
-----
    python test_pipeline.py
    python test_pipeline.py --runs 2   # run twice to test history lookup
"""

import argparse
import json
import pickle
import traceback
from pathlib import Path

import numpy as np

import config
from schemas import ModelSignals, AuditResult


# ---------------------------------------------------------------------------
# Forced failure candidate — all signals set to trigger every failure path
# ---------------------------------------------------------------------------

FORCED_SIGNALS = ModelSignals(
    clip_top1_confidence=0.11,
    clip_entropy=2.25,              # above CLIP_HIGH_ENTROPY_THRESHOLD
    clip_margin=0.01,               # below CLIP_LOW_MARGIN_THRESHOLD
    zero_shot_fail=False,           # disabled globally
    clip_entropy_fail=True,
    clip_margin_fail=True,
    sam_mask_count=85,
    sam_mean_iou=0.45,              # below SAM_MEAN_IOU_THRESHOLD
    sam_boundary_ambiguity=0.72,
    no_mask_fail=False,
    dino_max_confidence=0.28,
    low_detection_confidence=True,
    spatial_semantic_consistency=0.3,
    spatial_semantic_inconsistent=True,
    coverage_detection_consistency=12.0,
    coverage_detection_inconsistent=True,
    structure_embedding_inconsistent=True,
    scene_consistency_score=0.0,
    is_failure_candidate=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def _pass(msg: str) -> None:
    print(f"  [PASS] {msg}")


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def _pick_test_image() -> str:
    """Return the path of the first image in IMAGE_FOLDER."""
    folder = Path(config.IMAGE_FOLDER)
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in extensions:
            return str(p)
    raise FileNotFoundError(
        f"No images found in {config.IMAGE_FOLDER}. "
        "Run coco_downloader.py first."
    )


def _make_fake_embedding(dim: int = 512) -> np.ndarray:
    """Return a normalised random embedding to simulate a CLIP image vector."""
    rng = np.random.default_rng(seed=42)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


# ---------------------------------------------------------------------------
# Test stages
# ---------------------------------------------------------------------------

def test_signals() -> bool:
    _section("Stage 1 — Forced ModelSignals sanity check")
    passed = True

    checks = [
        ("is_failure_candidate", FORCED_SIGNALS.is_failure_candidate, True),
        ("scene_consistency_score", FORCED_SIGNALS.scene_consistency_score, 0.0),
        ("clip_entropy_fail", FORCED_SIGNALS.clip_entropy_fail, True),
        ("clip_margin_fail", FORCED_SIGNALS.clip_margin_fail, True),
        ("low_detection_confidence", FORCED_SIGNALS.low_detection_confidence, True),
        ("spatial_semantic_inconsistent", FORCED_SIGNALS.spatial_semantic_inconsistent, True),
        ("coverage_detection_inconsistent", FORCED_SIGNALS.coverage_detection_inconsistent, True),
        ("structure_embedding_inconsistent", FORCED_SIGNALS.structure_embedding_inconsistent, True),
    ]

    for name, actual, expected in checks:
        if actual == expected:
            _pass(f"{name} = {actual}")
        else:
            _fail(f"{name}: expected {expected}, got {actual}")
            passed = False

    return passed


def test_severity() -> bool:
    _section("Stage 2 — Severity computation")
    from pipeline import _compute_severity

    severity = _compute_severity(FORCED_SIGNALS)
    print(f"  severity = {severity}")

    if severity == "critical":
        _pass("severity correctly identified as critical")
        return True
    else:
        _fail(f"expected 'critical', got '{severity}'")
        return False


def test_contrastive_retrieval() -> tuple[bool, dict]:
    _section("Stage 3 — Contrastive retrieval")
    from faiss_clip_indexer import load_audit_index, contrastive_retrieval

    failure_index, failure_meta = load_audit_index(config.FAILURE_INDEX_PATH)
    success_index, success_meta = load_audit_index(config.SUCCESS_INDEX_PATH)

    print(f"  failure_index entries : {failure_index.ntotal if failure_index else 0}")
    print(f"  success_index entries : {success_index.ntotal if success_index else 0}")

    query_emb = _make_fake_embedding()

    neighbors = contrastive_retrieval(
        query_emb,
        failure_index, failure_meta,
        success_index, success_meta,
    )

    fn = neighbors.get("failure_neighbors", [])
    sn = neighbors.get("success_neighbors", [])

    print(f"  failure_neighbors returned : {len(fn)}")
    print(f"  success_neighbors returned : {len(sn)}")

    _pass("contrastive_retrieval completed without error")
    return True, neighbors


def test_rag_tagger(neighbors: dict) -> tuple[bool, AuditResult]:
    _section("Stage 4 — RAG tagger (audit path)")
    from rag_tagger import tag_image_audit

    signals_dict = FORCED_SIGNALS.to_dict()
    signals_dict["_clip_image_embedding"] = _make_fake_embedding().tolist()

    print(f"  calling tag_image_audit with model={config.LLM_MODEL_NAME}")

    try:
        result = tag_image_audit(
            model_signals=signals_dict,
            failure_neighbors=neighbors.get("failure_neighbors", []),
            success_neighbors=neighbors.get("success_neighbors", []),
        )
    except Exception as e:
        _fail(f"tag_image_audit raised: {e}")
        traceback.print_exc()
        return False, None

    print(f"  rag_failed            : {result.rag_failed}")
    print(f"  failure_modes         : {result.failure_modes}")
    print(f"  primary_consistency   : {result.primary_consistency_failure}")
    print(f"  primary_model         : {result.primary_model}")
    print(f"  confidence            : {result.confidence}")
    print(f"  schema_version        : {result.schema_version}")
    print(f"  causal_explanation    : {result.causal_explanation[:120]}...")

    if result.rag_failed:
        _fail("RAG tagger exhausted all retries — check LLM connection and prompt")
        return False, result

    if not result.failure_modes:
        _fail("No failure modes returned")
        return False, result

    if result.schema_version != config.AUDIT_SCHEMA_VERSION:
        _fail(f"schema_version mismatch: {result.schema_version}")
        return False, result

    _pass("RAG tagger returned valid AuditResult")
    return True, result

def persist_to_failure_index(audit_result: AuditResult) -> None:
    _section("Stage 4b — Persisting to failure index")
    from faiss_clip_indexer import load_audit_index, save_audit_index
    import numpy as np

    failure_index, failure_meta = load_audit_index(config.FAILURE_INDEX_PATH)
    success_index, success_meta = load_audit_index(config.SUCCESS_INDEX_PATH)

    emb = _make_fake_embedding()

    # IndexIDMap requires explicit integer IDs
    new_id = np.array([len(failure_meta)], dtype=np.int64)
    failure_index.add_with_ids(emb.reshape(1, -1), new_id)

    failure_meta.append({
        "image_id": "test_forced_candidate",
        "failure_modes": audit_result.failure_modes if audit_result else ["CROWDING_FAILURE"],
        "scene_consistency_score": 0.0,
        "confirmed": True,
    })

    save_audit_index(failure_index, failure_meta, config.FAILURE_INDEX_PATH)
    print(f"  failure_index entries after persist: {failure_index.ntotal}")
    _pass("persisted forced candidate to failure index")
  
def test_history_lookup(run_number: int, audit_result: AuditResult) -> bool:
    _section(f"Stage 6 — Failure index history lookup (run {run_number})")
    from faiss_clip_indexer import load_audit_index, contrastive_retrieval

    failure_index, failure_meta = load_audit_index(config.FAILURE_INDEX_PATH)
    print(f"  failure_index entries before lookup: {failure_index.ntotal if failure_index else 0}")

    if run_number == 1:
        print("  First run — failure index may be empty, neighbors expected to be empty")
        _pass("skipping neighbor assertion on first run")
        return True
    else:
        query_emb = _make_fake_embedding()
        success_index, success_meta = load_audit_index(config.SUCCESS_INDEX_PATH)
        neighbors = contrastive_retrieval(
            query_emb,
            failure_index, failure_meta,
            success_index, success_meta,
        )
        fn = neighbors.get("failure_neighbors", [])
        print(f"  failure_neighbors found: {len(fn)}")
        if len(fn) > 0:
            _pass(f"history lookup found {len(fn)} failure neighbor(s) from previous run")
            return True
        else:
            _fail(
                "No failure neighbors found on run 2 — "
                "failure index may not be persisting between runs"
            )
            return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_test(run_number: int) -> bool:
    print(f"\n{'#'*60}")
    print(f" Failure Pipeline Test  —  Run {run_number}")
    print(f"{'#'*60}")

    results = {}

    # Stage 1
    results["signals"] = test_signals()

    # Stage 2
    results["severity"] = test_severity()

    # Stage 3
    retrieval_ok, neighbors = test_contrastive_retrieval()
    results["retrieval"] = retrieval_ok

    # Stage 4
    rag_ok, audit_result = test_rag_tagger(neighbors)
    results["rag_tagger"] = rag_ok

    if rag_ok and audit_result is not None:
        persist_to_failure_index(audit_result)
    elif not rag_ok:
        # persist anyway with dummy failure mode so history test can still run
        persist_to_failure_index(None)


    # Stage 6
    results["history_lookup"] = test_history_lookup(run_number, audit_result)

    # Summary
    _section("Test Summary")
    all_passed = True
    for stage, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {stage}")
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("  ALL STAGES PASSED")
    else:
        print("  SOME STAGES FAILED — see above for details")

    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Standalone end-to-end test for the failure auditing path"
    )
    parser.add_argument(
        "--runs", type=int, default=1,
        help="Number of times to run the test (use 2 to verify history lookup)"
    )
    args = parser.parse_args()

    overall = True
    for run_num in range(1, args.runs + 1):
        passed = run_test(run_num)
        overall = overall and passed

    exit(0 if overall else 1)