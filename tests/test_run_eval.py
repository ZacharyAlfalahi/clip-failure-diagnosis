"""Tests for evaluation/run_eval.py — Layer F."""

from __future__ import annotations

import csv
import json
import os

import pytest

from evaluation.run_eval import (
    _ensure_dir,
    _flatten_metrics,
    _write_csv,
    _write_json,
    _write_markdown,
    run_evaluation,
)
from evaluation.learning_curve import SIMULATION_DISCLAIMER


# ---------------------------------------------------------------------------
# Minimal fixture dataset
# ---------------------------------------------------------------------------

def _make_event(event_id: str, agent_decision: str = "discard",
                confidence: float = 0.40,
                tag_conf: float = 0.45,
                neighbour_sim: float = 0.75) -> dict:
    return {
        "event_id": event_id,
        "annotation_state": "human_review",
        "tags": [],
        "features": {"object_count": 0, "avg_object_area": 0.0,
                     "scene_density": 0.0, "unique_categories": []},
        "tag_proposal": {
            "proposed_tags": [],
            "evidence_event_ids": [],
            "evidence_summary": "",
            "confidence": tag_conf,
        },
        "retrieved_neighbours": [
            {"event_id": "ext_001", "similarity_score": neighbour_sim, "features": {}}
        ],
        "provenance": {"created_at": "2026-01-01T00:00:00", "notes": "route=llm"},
        "agent_decision": {
            "decision": agent_decision,
            "confidence": confidence,
            "reasoning": "",
            "quality_check": {"passed": False, "reason": "test", "metrics": {}},
            "duplication_check": {"status": "pass", "max_similarity": neighbour_sim,
                                  "avg_similarity": neighbour_sim, "num_above_threshold": 0},
            "tag_trust": {"status": "tag_conflict", "tag_agreement": 0.0,
                          "confidence": tag_conf, "reasoning": ""},
        },
        "model_signals": None,
        "cross_model_disagreement": None,
        "failure_diagnosis": None,
    }


def _minimal_events() -> list[dict]:
    return [_make_event(f"e{i}") for i in range(5)]


def _make_results(events: list[dict] | None = None) -> dict:
    """Build a minimal all_results dict as run_evaluation() would produce."""
    from evaluation.descriptive import compute_descriptive_stats
    from evaluation.extended_harness import run_sanity_checks
    from evaluation.routing_baseline import run_routing_comparison
    from evaluation.learning_curve import compute_learning_curve
    from evaluation.kappa import compute_human_agent_kappa
    from dashboard.evaluation.harness import validate_dataset

    evs = events or _minimal_events()
    return {
        "metadata": {
            "generated_at": "2026-01-01T00:00:00+00:00",
            "events_path": "events.json",
            "actions_path": "review_actions.json",
            "image_dir": None,
        },
        "descriptive":        compute_descriptive_stats(evs),
        "sanity":             run_sanity_checks(evs),
        "schema_validation":  validate_dataset(evs),
        "routing_comparison": run_routing_comparison(evs),
        "learning_curve":     compute_learning_curve(evs),
        "kappa":              compute_human_agent_kappa(evs, []),
        "_raw_events":        evs,
    }


# ---------------------------------------------------------------------------
# _ensure_dir
# ---------------------------------------------------------------------------

class TestEnsureDir:
    def test_creates_new_directory(self, tmp_path):
        new_dir = str(tmp_path / "new" / "nested")
        _ensure_dir(new_dir)
        assert os.path.isdir(new_dir)

    def test_existing_directory_no_error(self, tmp_path):
        _ensure_dir(str(tmp_path))  # already exists — should not raise


# ---------------------------------------------------------------------------
# _write_json
# ---------------------------------------------------------------------------

class TestWriteJson:
    def test_produces_valid_json_file(self, tmp_path):
        data = {"key": "value", "n": 42}
        path = str(tmp_path / "out.json")
        _write_json(data, path)
        loaded = json.load(open(path))
        assert loaded == data

    def test_handles_none_values(self, tmp_path):
        data = {"kappa": None, "rate": 0.5}
        path = str(tmp_path / "out.json")
        _write_json(data, path)
        loaded = json.load(open(path))
        assert loaded["kappa"] is None


# ---------------------------------------------------------------------------
# _write_csv
# ---------------------------------------------------------------------------

class TestWriteCsv:
    def test_produces_csv_with_header(self, tmp_path):
        results = _make_results()
        path = str(tmp_path / "summary.csv")
        _write_csv(results, path)
        rows = list(csv.reader(open(path)))
        assert rows[0] == ["metric", "value"]
        assert len(rows) > 1

    def test_total_events_row_is_present(self, tmp_path):
        results = _make_results()
        path = str(tmp_path / "summary.csv")
        _write_csv(results, path)
        rows = {row[0]: row[1] for row in csv.reader(open(path)) if row}
        assert "total_events" in rows
        assert rows["total_events"] == "5"

    def test_all_expected_keys_present(self, tmp_path):
        results = _make_results()
        path = str(tmp_path / "summary.csv")
        _write_csv(results, path)
        keys = {row[0] for row in csv.reader(open(path)) if row}
        for expected in ("total_events", "agent_workload_reduction",
                         "baseline_workload_reduction", "delta_workload",
                         "human_agent_kappa", "retrieval_quality_slope",
                         "sanity_error_count", "schema_invalid_rate"):
            assert expected in keys, f"Missing key: {expected}"


# ---------------------------------------------------------------------------
# _write_markdown
# ---------------------------------------------------------------------------

class TestWriteMarkdown:
    def test_produces_markdown_file(self, tmp_path):
        results = _make_results()
        path = str(tmp_path / "report.md")
        _write_markdown(results, path, results["metadata"])
        assert os.path.isfile(path)
        content = open(path, encoding="utf-8").read()
        assert len(content) > 500

    def test_contains_all_section_headers(self, tmp_path):
        results = _make_results()
        path = str(tmp_path / "report.md")
        _write_markdown(results, path, results["metadata"])
        content = open(path, encoding="utf-8").read()
        for heading in (
            "## Evaluation Methodology",
            "## A. Descriptive Statistics",
            "## B. Sanity and Consistency Checks",
            "## C. Baseline Comparison",
            "## D. Learning Curve",
            "## E. Cohen",
            "## Limitations",
        ):
            assert heading in content, f"Missing heading: {heading}"

    def test_methodology_paragraph_is_present(self, tmp_path):
        results = _make_results()
        path = str(tmp_path / "report.md")
        _write_markdown(results, path, results["metadata"])
        content = open(path, encoding="utf-8").read()
        # Key phrases from the dissertation paragraph
        assert "Layer A" in content
        assert "Layer B" in content
        assert "Layer C" in content
        assert "Layer D" in content
        assert "Layer E" in content
        assert "Cohen" in content
        assert "Landis" in content

    def test_simulation_disclaimer_is_prominent(self, tmp_path):
        results = _make_results()
        path = str(tmp_path / "report.md")
        _write_markdown(results, path, results["metadata"])
        content = open(path, encoding="utf-8").read()
        assert "SIMULATION LIMITATION" in content
        assert "single batch" in content.lower()

    def test_limitations_section_present(self, tmp_path):
        results = _make_results()
        path = str(tmp_path / "report.md")
        _write_markdown(results, path, results["metadata"])
        content = open(path, encoding="utf-8").read()
        assert "## Limitations" in content

    def test_tables_use_pipe_syntax(self, tmp_path):
        results = _make_results()
        path = str(tmp_path / "report.md")
        _write_markdown(results, path, results["metadata"])
        content = open(path, encoding="utf-8").read()
        pipe_rows = [l for l in content.splitlines() if l.startswith("|")]
        assert len(pipe_rows) > 10, "Expected at least 10 table rows"

    def test_kappa_no_labels_section_notes_requirement(self, tmp_path):
        results = _make_results()
        path = str(tmp_path / "report.md")
        _write_markdown(results, path, results["metadata"])
        content = open(path, encoding="utf-8").read()
        # When no labels: should contain the "no_labels" status or the message
        assert "no_labels" in content or "No review actions" in content


# ---------------------------------------------------------------------------
# _flatten_metrics
# ---------------------------------------------------------------------------

class TestFlattenMetrics:
    def test_returns_list_of_tuples(self):
        results = _make_results()
        rows = _flatten_metrics(results)
        assert isinstance(rows, list)
        assert all(isinstance(r, tuple) and len(r) == 2 for r in rows)

    def test_total_events_matches_input(self):
        events = _minimal_events()
        results = _make_results(events)
        flat = dict(_flatten_metrics(results))
        assert flat["total_events"] == len(events)

    def test_no_duplicate_keys(self):
        results = _make_results()
        rows = _flatten_metrics(results)
        keys = [r[0] for r in rows]
        assert len(keys) == len(set(keys))


# ---------------------------------------------------------------------------
# run_evaluation (integration)
# ---------------------------------------------------------------------------

class TestRunEvaluation:
    def test_missing_events_file_returns_1(self, tmp_path):
        result = run_evaluation(
            events_path=str(tmp_path / "nonexistent.json"),
            actions_path=str(tmp_path / "actions.json"),
            output_dir=str(tmp_path / "out"),
            image_dir=None,
        )
        assert result == 1

    def test_successful_run_returns_0(self, tmp_path):
        events_path = str(tmp_path / "events.json")
        json.dump(_minimal_events(), open(events_path, "w"))
        result = run_evaluation(
            events_path=events_path,
            actions_path=str(tmp_path / "no_actions.json"),  # absent file
            output_dir=str(tmp_path / "out"),
            image_dir=None,
        )
        assert result == 0

    def test_creates_all_output_files(self, tmp_path):
        events_path = str(tmp_path / "events.json")
        json.dump(_minimal_events(), open(events_path, "w"))
        out_dir = str(tmp_path / "out")
        run_evaluation(
            events_path=events_path,
            actions_path=str(tmp_path / "no_actions.json"),
            output_dir=out_dir,
            image_dir=None,
        )
        assert os.path.isfile(os.path.join(out_dir, "evaluation_report.json"))
        assert os.path.isfile(os.path.join(out_dir, "evaluation_summary.csv"))
        assert os.path.isfile(os.path.join(out_dir, "evaluation_report.md"))

    def test_json_output_has_expected_top_level_keys(self, tmp_path):
        events_path = str(tmp_path / "events.json")
        json.dump(_minimal_events(), open(events_path, "w"))
        out_dir = str(tmp_path / "out")
        run_evaluation(
            events_path=events_path,
            actions_path=str(tmp_path / "no_actions.json"),
            output_dir=out_dir,
            image_dir=None,
        )
        data = json.load(open(os.path.join(out_dir, "evaluation_report.json")))
        for key in ("metadata", "descriptive", "sanity", "schema_validation",
                    "routing_comparison", "learning_curve", "kappa"):
            assert key in data

    def test_raw_events_not_in_json_output(self, tmp_path):
        """_raw_events is an internal key and must not appear in the JSON file."""
        events_path = str(tmp_path / "events.json")
        json.dump(_minimal_events(), open(events_path, "w"))
        out_dir = str(tmp_path / "out")
        run_evaluation(
            events_path=events_path,
            actions_path=str(tmp_path / "no_actions.json"),
            output_dir=out_dir,
            image_dir=None,
        )
        data = json.load(open(os.path.join(out_dir, "evaluation_report.json")))
        assert "_raw_events" not in data

    def test_review_actions_loaded_when_present(self, tmp_path):
        events_path = str(tmp_path / "events.json")
        events = _minimal_events()
        json.dump(events, open(events_path, "w"))

        actions_path = str(tmp_path / "actions.json")
        actions = [{
            "event_id": "e0",
            "reviewer": "tester",
            "action": "approved",
            "original_tags": [],
            "final_tags": [],
            "notes": None,
            "timestamp": "2026-01-01T00:01:00",
        }]
        json.dump(actions, open(actions_path, "w"))

        out_dir = str(tmp_path / "out")
        run_evaluation(
            events_path=events_path,
            actions_path=actions_path,
            output_dir=out_dir,
            image_dir=None,
        )
        data = json.load(open(os.path.join(out_dir, "evaluation_report.json")))
        assert data["kappa"]["n_actions_loaded"] == 1
        assert data["kappa"]["n_paired"] == 1

    def test_real_events_json_end_to_end(self, tmp_path):
        """Smoke test against the live events.json if present."""
        events_path = os.path.join(os.path.dirname(__file__), "..", "events.json")
        if not os.path.isfile(events_path):
            pytest.skip("events.json not present")
        result = run_evaluation(
            events_path=events_path,
            actions_path=os.path.join(os.path.dirname(__file__), "..", "review_actions.json"),
            output_dir=str(tmp_path / "out"),
            image_dir=None,
        )
        assert result == 0
        # All three output files must exist
        for fn in ("evaluation_report.json", "evaluation_summary.csv", "evaluation_report.md"):
            assert os.path.isfile(os.path.join(str(tmp_path / "out"), fn))
