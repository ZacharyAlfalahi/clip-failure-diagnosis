""" Tests for failure_history_store.py."""

import os
import sys

import faiss
import numpy as np
import pytest

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import stores.failure_history_store as fhs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DIM = 512


def _random_emb() -> np.ndarray:
    """ Return a normalised random embedding of shape (1, DIM)."""
    emb = np.random.randn(1, DIM).astype(np.float32)
    faiss.normalize_L2(emb)
    return emb


def _similar_emb(base: np.ndarray, noise: float = 0.05) -> np.ndarray:
    """ Return a normalised embedding close to `base`."""
    noisy = base + np.random.randn(*base.shape).astype(np.float32) * noise
    faiss.normalize_L2(noisy)
    return noisy


def _fake_signals() -> dict:
    return {"clip_confidence": 0.8, "dino_detection_confidence": 0.7}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestEmptyPool:
    """ Lookups on empty / None pools return empty lists."""

    def test_failure_lookup_none_index(self) -> None:
        assert fhs.lookup_similar_failures(_random_emb(), None, []) == []

    def test_failure_lookup_empty_index(self) -> None:
        base = faiss.IndexFlatIP(DIM)
        index = faiss.IndexIDMap(base)
        assert fhs.lookup_similar_failures(_random_emb(), index, []) == []

    def test_contrastive_lookup_none_index(self) -> None:
        assert fhs.lookup_contrastive_successes(_random_emb(), None, []) == []


class TestAddAndLookup:
    """ Add entries then retrieve them."""

    def test_add_failure_creates_index(self) -> None:
        emb = _random_emb()
        index, meta = fhs.add_failure(
            emb, "img1.jpg", ["ZERO_SHOT_CONFUSION"], 0.9, _fake_signals(), None, [],
        )
        assert index is not None
        assert index.ntotal == 1
        assert len(meta) == 1
        assert meta[0]["image_path"] == "img1.jpg"

    def test_add_success_creates_index(self) -> None:
        emb = _random_emb()
        index, meta = fhs.add_success(emb, "img2.jpg", _fake_signals(), None, [])
        assert index is not None
        assert index.ntotal == 1
        assert meta[0]["image_path"] == "img2.jpg"

    def test_lookup_failure_returns_match(self) -> None:
        emb = _random_emb()
        index, meta = fhs.add_failure(
            emb, "img1.jpg", ["BOUNDARY_AMBIGUITY"], 0.5, _fake_signals(), None, [],
        )
        results = fhs.lookup_similar_failures(emb, index, meta, top_k=1)
        assert len(results) == 1
        assert results[0]["image_path"] == "img1.jpg"
        assert results[0]["similarity"] > 0.99  # self-match

    def test_multiple_failures_ordered_by_similarity(self) -> None:
        base = _random_emb()
        close = _similar_emb(base, noise=0.01)
        far = _random_emb()  # unrelated

        index, meta = fhs.add_failure(
            far, "far.jpg", ["SCALE_MISMATCH"], 0.3, _fake_signals(), None, [],
        )
        index, meta = fhs.add_failure(
            close, "close.jpg", ["SCALE_MISMATCH"], 0.7, _fake_signals(), index, meta,
        )

        results = fhs.lookup_similar_failures(base, index, meta, top_k=2)
        assert len(results) == 2
        # Close embedding should rank first
        assert results[0]["image_path"] == "close.jpg"
        assert results[0]["similarity"] >= results[1]["similarity"]


class TestContrastiveGuard:
    """ Contrastive retrieval disabled when success pool < SUCCESS_POOL_MIN."""

    def test_below_threshold_returns_empty(self) -> None:
        index = None
        meta = []
        for i in range(19):
            emb = _random_emb()
            index, meta = fhs.add_success(emb, f"img_{i}.jpg", _fake_signals(), index, meta)

        assert index.ntotal == 19
        results = fhs.lookup_contrastive_successes(_random_emb(), index, meta)
        assert results == []

    def test_at_threshold_returns_results(self) -> None:
        base = _random_emb()
        index = None
        meta = []
        for i in range(20):
            emb = _similar_emb(base, noise=0.1)
            index, meta = fhs.add_success(emb, f"img_{i}.jpg", _fake_signals(), index, meta)

        assert index.ntotal == 20
        results = fhs.lookup_contrastive_successes(base, index, meta, top_k=3)
        assert len(results) == 3
        assert all("similarity" in r for r in results)


class TestSaveAndLoad:
    """ Round-trip: save to disk, reload, verify data."""

    def test_failure_round_trip(self, tmp_path, monkeypatch) -> None:
        fail_path = str(tmp_path / "fail.index")
        succ_path = str(tmp_path / "succ.index")

        monkeypatch.setattr(fhs, "FAILURE_INDEX_PATH", fail_path)
        monkeypatch.setattr(fhs, "FAILURE_META_PATH", fail_path + ".meta")
        monkeypatch.setattr(fhs, "SUCCESS_INDEX_PATH", succ_path)
        monkeypatch.setattr(fhs, "SUCCESS_META_PATH", succ_path + ".meta")

        emb = _random_emb()
        fi, fm = fhs.add_failure(
            emb, "fail.jpg", ["OCCLUSION_FAILURE"], 0.6, _fake_signals(), None, [],
        )
        si, sm = fhs.add_success(_random_emb(), "succ.jpg", _fake_signals(), None, [])

        fhs.save_failure_history(fi, fm, si, sm)

        fi2, fm2, si2, sm2 = fhs.load_failure_history()

        assert fi2.ntotal == 1
        assert si2.ntotal == 1
        assert fm2[0]["image_path"] == "fail.jpg"
        assert fm2[0]["tags"] == ["OCCLUSION_FAILURE"]
        assert sm2[0]["image_path"] == "succ.jpg"

        # Lookup still works after reload
        results = fhs.lookup_similar_failures(emb, fi2, fm2, top_k=1)
        assert len(results) == 1
        assert results[0]["similarity"] > 0.99

    def test_save_skips_none_index(self, tmp_path, monkeypatch) -> None:
        fail_path = str(tmp_path / "fail.index")
        succ_path = str(tmp_path / "succ.index")

        monkeypatch.setattr(fhs, "FAILURE_INDEX_PATH", fail_path)
        monkeypatch.setattr(fhs, "FAILURE_META_PATH", fail_path + ".meta")
        monkeypatch.setattr(fhs, "SUCCESS_INDEX_PATH", succ_path)
        monkeypatch.setattr(fhs, "SUCCESS_META_PATH", succ_path + ".meta")

        # Save with both pools as None — no files should be created
        fhs.save_failure_history(None, [], None, [])

        assert not os.path.exists(fail_path)
        assert not os.path.exists(succ_path)

    def test_load_nonexistent_returns_none(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(fhs, "FAILURE_INDEX_PATH", str(tmp_path / "nope.index"))
        monkeypatch.setattr(fhs, "FAILURE_META_PATH", str(tmp_path / "nope.index.meta"))
        monkeypatch.setattr(fhs, "SUCCESS_INDEX_PATH", str(tmp_path / "nope2.index"))
        monkeypatch.setattr(fhs, "SUCCESS_META_PATH", str(tmp_path / "nope2.index.meta"))

        fi, fm, si, sm = fhs.load_failure_history()
        assert fi is None
        assert fm == []
        assert si is None
        assert sm == []
