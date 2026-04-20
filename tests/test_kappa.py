"""Tests for evaluation/kappa.py — Layer E."""

from __future__ import annotations

import json
import os
import pytest

from evaluation.kappa import (
    HUMAN_ACTION_TO_CATEGORY,
    compute_human_agent_kappa,
    load_review_actions,
    map_human_action,
    pair_decisions,
)
from evaluation.routing_baseline import ROUTING_CATEGORIES


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_event(event_id: str, agent_decision: str) -> dict:
    return {
        "event_id": event_id,
        "annotation_state": "human_review",
        "tag_proposal": {"proposed_tags": [], "evidence_event_ids": [],
                         "evidence_summary": "", "confidence": 0.40},
        "agent_decision": {"decision": agent_decision, "confidence": 0.40},
    }


def _make_action(event_id: str, action: str, reviewer: str = "tester",
                 timestamp: str = "2026-01-01T00:00:00") -> dict:
    return {
        "event_id": event_id,
        "reviewer": reviewer,
        "action": action,
        "original_tags": [],
        "final_tags": [],
        "notes": None,
        "timestamp": timestamp,
    }


# ---------------------------------------------------------------------------
# map_human_action
# ---------------------------------------------------------------------------

class TestMapHumanAction:
    def test_approved_maps_to_auto_accept(self):
        assert map_human_action("approved") == "auto_accept"

    def test_modified_maps_to_send_to_review(self):
        assert map_human_action("modified") == "send_to_review"

    def test_discarded_maps_to_discard(self):
        assert map_human_action("discarded") == "discard"

    def test_none_returns_none(self):
        assert map_human_action(None) is None

    def test_unknown_string_returns_none(self):
        assert map_human_action("teleport") is None

    def test_all_known_actions_map_to_valid_categories(self):
        for action in HUMAN_ACTION_TO_CATEGORY:
            assert map_human_action(action) in ROUTING_CATEGORIES


# ---------------------------------------------------------------------------
# load_review_actions
# ---------------------------------------------------------------------------

class TestLoadReviewActions:
    def test_missing_file_returns_empty_list(self, tmp_path):
        result = load_review_actions(str(tmp_path / "nonexistent.json"))
        assert result == []

    def test_valid_json_list_is_loaded(self, tmp_path):
        path = tmp_path / "actions.json"
        data = [_make_action("e1", "approved")]
        path.write_text(json.dumps(data), encoding="utf-8")
        assert load_review_actions(str(path)) == data

    def test_empty_json_array_returns_empty_list(self, tmp_path):
        path = tmp_path / "actions.json"
        path.write_text("[]", encoding="utf-8")
        assert load_review_actions(str(path)) == []

    def test_malformed_json_returns_empty_list(self, tmp_path):
        path = tmp_path / "actions.json"
        path.write_text("not json {{{", encoding="utf-8")
        assert load_review_actions(str(path)) == []

    def test_json_object_instead_of_array_returns_empty_list(self, tmp_path):
        path = tmp_path / "actions.json"
        path.write_text('{"key": "value"}', encoding="utf-8")
        assert load_review_actions(str(path)) == []


# ---------------------------------------------------------------------------
# pair_decisions
# ---------------------------------------------------------------------------

class TestPairDecisions:
    def test_perfect_pairing(self):
        events = [
            _make_event("e1", "auto_accept"),
            _make_event("e2", "discard"),
        ]
        actions = [
            _make_action("e1", "approved"),
            _make_action("e2", "discarded"),
        ]
        agent_cats, human_cats, records = pair_decisions(events, actions)
        assert len(agent_cats) == 2
        assert len(human_cats) == 2
        assert len(records) == 2

    def test_agent_category_is_normalised(self):
        events = [_make_event("e1", "auto_failure_tag")]
        actions = [_make_action("e1", "approved")]
        agent_cats, _, _ = pair_decisions(events, actions)
        assert agent_cats[0] == "auto_accept"

    def test_human_category_is_mapped(self):
        events = [_make_event("e1", "discard")]
        actions = [_make_action("e1", "modified")]
        _, human_cats, _ = pair_decisions(events, actions)
        assert human_cats[0] == "send_to_review"

    def test_action_with_missing_event_is_skipped(self):
        events = [_make_event("e1", "discard")]
        actions = [_make_action("ghost_event", "approved")]
        agent_cats, human_cats, records = pair_decisions(events, actions)
        assert len(records) == 0

    def test_unknown_human_action_is_skipped(self):
        events = [_make_event("e1", "discard")]
        actions = [_make_action("e1", "teleport")]
        agent_cats, human_cats, records = pair_decisions(events, actions)
        assert len(records) == 0

    def test_latest_action_wins_on_duplicate_event_id(self):
        events = [_make_event("e1", "auto_accept")]
        actions = [
            _make_action("e1", "discarded", timestamp="2026-01-01T00:00:00"),
            _make_action("e1", "approved",  timestamp="2026-01-02T00:00:00"),  # later
        ]
        agent_cats, human_cats, records = pair_decisions(events, actions)
        # Only one record; should use the later action (approved)
        assert len(records) == 1
        assert records[0]["human_action"] == "approved"
        assert records[0]["human_category"] == "auto_accept"

    def test_agree_flag_is_set_correctly(self):
        events = [
            _make_event("agree", "auto_accept"),
            _make_event("disagree", "discard"),
        ]
        actions = [
            _make_action("agree",    "approved"),   # auto_accept == auto_accept -> True
            _make_action("disagree", "approved"),   # discard != auto_accept -> False
        ]
        _, _, records = pair_decisions(events, actions)
        rec = {r["event_id"]: r for r in records}
        assert rec["agree"]["agree"] is True
        assert rec["disagree"]["agree"] is False

    def test_empty_events_and_actions_returns_empty(self):
        agent_cats, human_cats, records = pair_decisions([], [])
        assert agent_cats == []
        assert human_cats == []
        assert records == []

    def test_novel_failure_review_maps_correctly(self):
        events = [_make_event("e1", "novel_failure_review")]
        actions = [_make_action("e1", "modified")]
        agent_cats, human_cats, records = pair_decisions(events, actions)
        assert agent_cats[0] == "send_to_review"
        assert human_cats[0] == "send_to_review"
        assert records[0]["agree"] is True


# ---------------------------------------------------------------------------
# compute_human_agent_kappa
# ---------------------------------------------------------------------------

class TestComputeHumanAgentKappa:
    def test_empty_actions_returns_no_labels_status(self):
        events = [_make_event("e1", "discard")]
        result = compute_human_agent_kappa(events, [])
        assert result["status"] == "no_labels"
        assert result["kappa"] is None
        assert result["n_paired"] == 0
        assert "review" in result["message"].lower()

    def test_result_has_required_keys(self):
        events = [_make_event("e1", "auto_accept")]
        actions = [_make_action("e1", "approved")]
        result = compute_human_agent_kappa(events, actions)
        for key in (
            "kappa", "n_paired", "n_actions_loaded", "n_skipped",
            "agreement_rate", "confusion_matrix", "interpretation",
            "p_observed", "p_expected", "per_pair", "skipped",
            "category_breakdown", "category_mapping", "status", "message",
        ):
            assert key in result

    def test_perfect_agreement_kappa_is_one(self):
        events = [
            _make_event("e1", "auto_accept"),
            _make_event("e2", "send_to_review"),
            _make_event("e3", "discard"),
        ]
        actions = [
            _make_action("e1", "approved"),
            _make_action("e2", "modified"),
            _make_action("e3", "discarded"),
        ]
        result = compute_human_agent_kappa(events, actions)
        assert result["status"] == "computed"
        assert result["kappa"] == 1.0
        assert result["agreement_rate"] == 1.0
        assert result["n_paired"] == 3

    def test_zero_agreement_kappa(self):
        # Agent always says auto_accept; human always says discard
        events  = [_make_event(f"e{i}", "auto_accept") for i in range(5)]
        actions = [_make_action(f"e{i}", "discarded") for i in range(5)]
        result = compute_human_agent_kappa(events, actions)
        assert result["agreement_rate"] == 0.0
        # Kappa should be 0 or negative (no agreement beyond chance)
        assert result["kappa"] is not None
        assert result["kappa"] <= 0.0

    def test_n_paired_counts_correct(self):
        events = [
            _make_event("e1", "discard"),
            _make_event("e2", "discard"),
            _make_event("e3", "discard"),  # no matching action
        ]
        actions = [
            _make_action("e1", "discarded"),
            _make_action("e2", "approved"),
        ]
        result = compute_human_agent_kappa(events, actions)
        assert result["n_paired"] == 2
        assert result["n_actions_loaded"] == 2

    def test_confusion_matrix_structure(self):
        events = [_make_event("e1", "auto_accept")]
        actions = [_make_action("e1", "approved")]
        result = compute_human_agent_kappa(events, actions)
        cm = result["confusion_matrix"]
        for row in ROUTING_CATEGORIES:
            assert row in cm
            for col in ROUTING_CATEGORIES:
                assert col in cm[row]

    def test_confusion_matrix_counts_sum_to_n_paired(self):
        events = [
            _make_event("e1", "auto_accept"),
            _make_event("e2", "discard"),
        ]
        actions = [
            _make_action("e1", "modified"),   # disagree
            _make_action("e2", "discarded"),  # agree
        ]
        result = compute_human_agent_kappa(events, actions)
        total = sum(
            result["confusion_matrix"][r][c]
            for r in ROUTING_CATEGORIES
            for c in ROUTING_CATEGORIES
        )
        assert total == result["n_paired"]

    def test_category_breakdown_present_for_all_categories(self):
        events = [_make_event("e1", "auto_accept")]
        actions = [_make_action("e1", "approved")]
        result = compute_human_agent_kappa(events, actions)
        for cat in ROUTING_CATEGORIES:
            assert cat in result["category_breakdown"]

    def test_category_breakdown_precision_recall(self):
        # Agent: auto_accept for e1; human: approved (auto_accept) -> TP for auto_accept
        events = [_make_event("e1", "auto_accept")]
        actions = [_make_action("e1", "approved")]
        result = compute_human_agent_kappa(events, actions)
        aa = result["category_breakdown"]["auto_accept"]
        assert aa["true_positive_count"] == 1
        assert aa["precision"] == 1.0
        assert aa["recall"] == 1.0

    def test_auto_failure_tag_treated_as_auto_accept(self):
        events = [_make_event("e1", "auto_failure_tag")]
        actions = [_make_action("e1", "approved")]
        result = compute_human_agent_kappa(events, actions)
        assert result["agreement_rate"] == 1.0
        record = result["per_pair"][0]
        assert record["agent_category"] == "auto_accept"

    def test_action_referencing_unknown_event_is_in_skipped(self):
        events = [_make_event("e1", "discard")]
        actions = [
            _make_action("e1", "discarded"),
            _make_action("ghost", "approved"),  # unknown event
        ]
        result = compute_human_agent_kappa(events, actions)
        assert result["n_paired"] == 1
        # ghost action should be in skipped
        skipped_ids = [s["event_id"] for s in result["skipped"]]
        assert "ghost" in skipped_ids

    def test_no_labels_result_has_empty_confusion_matrix_zeros(self):
        result = compute_human_agent_kappa([], [])
        cm = result["confusion_matrix"]
        for row in ROUTING_CATEGORIES:
            for col in ROUTING_CATEGORIES:
                assert cm[row][col] == 0

    def test_category_mapping_is_present_in_all_results(self):
        # Both no-labels and computed results should have category_mapping
        no_label = compute_human_agent_kappa([], [])
        assert "agent_to_category" in no_label["category_mapping"]
        assert "human_to_category" in no_label["category_mapping"]

        events = [_make_event("e1", "discard")]
        actions = [_make_action("e1", "discarded")]
        computed = compute_human_agent_kappa(events, actions)
        assert "agent_to_category" in computed["category_mapping"]

    def test_kappa_with_only_one_category_gives_defined_or_flagged_result(self):
        # All agent say discard, all human say discarded -> perfect agreement
        # but all mass on one category -> p_e approaches 1 -> kappa = 1
        events  = [_make_event(f"e{i}", "discard") for i in range(4)]
        actions = [_make_action(f"e{i}", "discarded") for i in range(4)]
        result = compute_human_agent_kappa(events, actions)
        # Either kappa=1.0 (our edge case handling) or status=insufficient_data
        assert result["kappa"] in (1.0, None)

    def test_mock_review_actions_file_produces_valid_result(self):
        """Smoke test using the actual mock data shipped with the repo."""
        mock_path = os.path.join(
            os.path.dirname(__file__), "..", "dashboard", "mock_data", "review_actions.json"
        )
        events_path = os.path.join(os.path.dirname(__file__), "..", "events.json")
        if not os.path.isfile(mock_path) or not os.path.isfile(events_path):
            pytest.skip("mock or events file not present")

        actions = load_review_actions(mock_path)
        events = json.load(open(events_path))
        result = compute_human_agent_kappa(events, actions)

        assert result["n_actions_loaded"] == len(actions)
        assert result["status"] in ("computed", "no_labels", "insufficient_data")
        # Confusion matrix rows and columns are always present
        for row in ROUTING_CATEGORIES:
            assert row in result["confusion_matrix"]
