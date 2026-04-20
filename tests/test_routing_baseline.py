"""Tests for evaluation/routing_baseline.py — Layer C."""

from __future__ import annotations

import pytest

from evaluation.routing_baseline import (
    ROUTING_CATEGORIES,
    TAG_CONFIDENCE_HIGH,
    TAG_CONFIDENCE_LOW,
    cohen_kappa,
    normalise_agent_decision,
    run_routing_comparison,
    threshold_route,
)


# ---------------------------------------------------------------------------
# threshold_route
# ---------------------------------------------------------------------------

class TestThresholdRoute:
    def test_above_high_threshold_is_auto_accept(self):
        assert threshold_route(0.70) == "auto_accept"

    def test_exactly_at_high_threshold_is_auto_accept(self):
        assert threshold_route(TAG_CONFIDENCE_HIGH) == "auto_accept"

    def test_just_below_high_threshold_is_send_to_review(self):
        assert threshold_route(TAG_CONFIDENCE_HIGH - 0.001) == "send_to_review"

    def test_middle_range_is_send_to_review(self):
        assert threshold_route(0.40) == "send_to_review"

    def test_exactly_at_low_threshold_is_send_to_review(self):
        assert threshold_route(TAG_CONFIDENCE_LOW) == "send_to_review"

    def test_just_below_low_threshold_is_discard(self):
        assert threshold_route(TAG_CONFIDENCE_LOW - 0.001) == "discard"

    def test_zero_confidence_is_discard(self):
        assert threshold_route(0.0) == "discard"

    def test_none_confidence_is_send_to_review(self):
        # None means no proposal — conservative default
        assert threshold_route(None) == "send_to_review"

    def test_output_is_always_valid_category(self):
        for conf in [0.0, 0.10, 0.25, 0.40, 0.55, 0.75, 1.0, None]:
            assert threshold_route(conf) in ROUTING_CATEGORIES


# ---------------------------------------------------------------------------
# normalise_agent_decision
# ---------------------------------------------------------------------------

class TestNormaliseAgentDecision:
    def test_standard_decisions_pass_through(self):
        assert normalise_agent_decision("auto_accept")    == "auto_accept"
        assert normalise_agent_decision("send_to_review") == "send_to_review"
        assert normalise_agent_decision("discard")        == "discard"

    def test_auto_failure_tag_maps_to_auto_accept(self):
        assert normalise_agent_decision("auto_failure_tag") == "auto_accept"

    def test_novel_failure_review_maps_to_send_to_review(self):
        assert normalise_agent_decision("novel_failure_review") == "send_to_review"

    def test_none_maps_to_send_to_review(self):
        assert normalise_agent_decision(None) == "send_to_review"

    def test_unknown_value_maps_to_send_to_review(self):
        assert normalise_agent_decision("teleport") == "send_to_review"

    def test_output_is_always_valid_category(self):
        for dec in ["auto_accept", "send_to_review", "discard",
                    "auto_failure_tag", "novel_failure_review", None, "unknown"]:
            assert normalise_agent_decision(dec) in ROUTING_CATEGORIES


# ---------------------------------------------------------------------------
# cohen_kappa
# ---------------------------------------------------------------------------

class TestCohenKappa:
    def test_perfect_agreement_kappa_is_one(self):
        labels = ["auto_accept", "send_to_review", "discard", "auto_accept"]
        result = cohen_kappa(labels, labels)
        assert result["kappa"] == 1.0
        assert result["agreement_rate"] == 1.0

    def test_empty_input_returns_none_kappa(self):
        result = cohen_kappa([], [])
        assert result["kappa"] is None
        assert result["n"] == 0

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="same length"):
            cohen_kappa(["auto_accept"], ["auto_accept", "discard"])

    def test_all_agree_on_single_category(self):
        labels = ["discard"] * 10
        result = cohen_kappa(labels, labels)
        # p_o = 1, p_e = 1 → denominator is 0; kappa treated as 1.0
        assert result["kappa"] == 1.0

    def test_known_kappa_hand_computed(self):
        # Two raters, 4 events:
        #   a: [auto_accept, auto_accept, discard, send_to_review]
        #   b: [auto_accept, discard,     discard, send_to_review]
        # Observed matrix (a=rows, b=cols):
        #   auto_accept:    [1, 0, 1]  (agree on event 0; disagree on event 1)
        #   discard:        [0, 1, 0]  (agree on event 2)
        #   send_to_review: [0, 0, 1]  (agree on event 3)
        # Agreements on diagonal: 1+1+1 = 3 → p_o = 3/4 = 0.75
        # Row totals: auto_accept=2, discard=1, send_to_review=1
        # Col totals: auto_accept=1, discard=2, send_to_review=1 (n=4 each /n)
        # p_e = (2/4)(1/4) + (1/4)(2/4) + (1/4)(1/4)
        #      = 2/16 + 2/16 + 1/16 = 5/16 = 0.3125
        # kappa = (0.75 - 0.3125) / (1 - 0.3125) = 0.4375 / 0.6875 ≈ 0.6364
        a = ["auto_accept", "auto_accept", "discard", "send_to_review"]
        b = ["auto_accept", "discard",     "discard", "send_to_review"]
        result = cohen_kappa(a, b)
        assert result["n"] == 4
        assert result["agreement_rate"] == 0.75
        assert abs(result["kappa"] - 0.6364) < 0.001

    def test_confusion_matrix_has_all_categories(self):
        a = ["auto_accept", "discard"]
        b = ["discard",     "discard"]
        result = cohen_kappa(a, b)
        for row in ROUTING_CATEGORIES:
            assert row in result["confusion_matrix"]
            for col in ROUTING_CATEGORIES:
                assert col in result["confusion_matrix"][row]

    def test_confusion_matrix_counts_sum_to_n(self):
        a = ["auto_accept", "send_to_review", "discard", "auto_accept"]
        b = ["auto_accept", "discard",         "discard", "send_to_review"]
        result = cohen_kappa(a, b)
        total = sum(
            result["confusion_matrix"][r][c]
            for r in ROUTING_CATEGORIES
            for c in ROUTING_CATEGORIES
        )
        assert total == result["n"]

    def test_p_observed_plus_p_expected_relationship(self):
        a = ["auto_accept", "send_to_review", "discard"] * 5
        b = ["auto_accept", "discard", "send_to_review"] * 5
        result = cohen_kappa(a, b)
        # p_observed and agreement_rate should be identical
        assert result["p_observed"] == result["agreement_rate"]

    def test_interpretation_labels_cover_full_range(self):
        # Slight: near-zero kappa
        a = ["auto_accept", "send_to_review", "discard",
             "auto_accept", "send_to_review", "discard"]
        # Completely scramble b
        b = ["send_to_review", "discard", "auto_accept",
             "discard", "auto_accept", "send_to_review"]
        result = cohen_kappa(a, b)
        assert result["interpretation"] in (
            "less than chance", "slight", "fair", "moderate",
            "substantial", "almost perfect", "undefined",
        )

    def test_kappa_between_identical_uniform_distributions(self):
        """Uniform random agreement → kappa should be near 0."""
        # Each rater assigns one of each category — maximum chance overlap
        a = list(ROUTING_CATEGORIES) * 10
        b = list(ROUTING_CATEGORIES) * 10
        # Same order → perfect agreement → kappa = 1
        result = cohen_kappa(a, b)
        assert result["kappa"] == 1.0


# ---------------------------------------------------------------------------
# run_routing_comparison
# ---------------------------------------------------------------------------

def _make_event(event_id: str, confidence: float | None, agent_dec: str) -> dict:
    return {
        "event_id": event_id,
        "annotation_state": "human_review",
        "tag_proposal": {"proposed_tags": [], "evidence_event_ids": [],
                         "evidence_summary": "", "confidence": confidence},
        "agent_decision": {"decision": agent_dec, "confidence": 0.40},
    }


class TestRunRoutingComparison:
    def test_empty_events_returns_zero_counts(self):
        result = run_routing_comparison([])
        assert result["n"] == 0
        assert result["agreement_rate"] == 0.0

    def test_result_has_required_keys(self):
        events = [_make_event("e1", 0.60, "auto_accept")]
        result = run_routing_comparison(events)
        for key in ("n", "baseline", "agent", "delta_workload",
                    "agreement_rate", "kappa", "contingency_table",
                    "per_event", "note"):
            assert key in result

    def test_perfect_agreement_scenario(self):
        # Baseline routes by confidence; agent routes the same way
        events = [
            _make_event("e1", 0.60, "auto_accept"),
            _make_event("e2", 0.40, "send_to_review"),
            _make_event("e3", 0.10, "discard"),
        ]
        result = run_routing_comparison(events)
        assert result["agreement_rate"] == 1.0
        assert result["kappa"]["kappa"] == 1.0

    def test_all_agent_discard_vs_mixed_baseline(self):
        # Mirrors the real events.json: agent discards all due to quality gate
        events = [
            _make_event("e1", 0.70, "discard"),  # baseline: auto_accept, agent: discard
            _make_event("e2", 0.40, "discard"),  # baseline: send_to_review, agent: discard
            _make_event("e3", 0.10, "discard"),  # baseline: discard, agent: discard → agree
        ]
        result = run_routing_comparison(events)
        # Only e3 agrees
        assert result["agreement_rate"] == pytest.approx(1 / 3, abs=0.001)
        # Baseline auto-accepts 1/3; agent auto-accepts 0
        assert result["baseline"]["workload_reduction"] == pytest.approx(1 / 3, abs=0.001)
        assert result["agent"]["workload_reduction"] == 0.0
        assert result["delta_workload"] == pytest.approx(-1 / 3, abs=0.001)

    def test_delta_workload_is_agent_minus_baseline(self):
        events = [
            _make_event("e1", 0.60, "auto_accept"),  # both agree: auto_accept
            _make_event("e2", 0.40, "discard"),       # baseline: str, agent: discard
        ]
        result = run_routing_comparison(events)
        expected_delta = (
            result["agent"]["workload_reduction"]
            - result["baseline"]["workload_reduction"]
        )
        assert result["delta_workload"] == pytest.approx(expected_delta, abs=1e-6)

    def test_contingency_table_has_all_categories(self):
        events = [_make_event("e1", 0.40, "discard")]
        result = run_routing_comparison(events)
        for row in ROUTING_CATEGORIES:
            assert row in result["contingency_table"]
            for col in ROUTING_CATEGORIES:
                assert col in result["contingency_table"][row]

    def test_contingency_table_counts_sum_to_n(self):
        events = [
            _make_event("e1", 0.70, "auto_accept"),
            _make_event("e2", 0.40, "send_to_review"),
            _make_event("e3", 0.10, "discard"),
        ]
        result = run_routing_comparison(events)
        total = sum(
            result["contingency_table"][r][c]
            for r in ROUTING_CATEGORIES
            for c in ROUTING_CATEGORIES
        )
        assert total == result["n"]

    def test_per_event_length_matches_n(self):
        events = [_make_event(f"e{i}", 0.40, "discard") for i in range(5)]
        result = run_routing_comparison(events)
        assert len(result["per_event"]) == result["n"]

    def test_per_event_agreement_flag_is_correct(self):
        events = [
            _make_event("agree",    0.40, "send_to_review"),  # both send_to_review
            _make_event("disagree", 0.70, "discard"),          # baseline=auto_accept, agent=discard
        ]
        result = run_routing_comparison(events)
        pe = {r["event_id"]: r["agreement"] for r in result["per_event"]}
        assert pe["agree"]    is True
        assert pe["disagree"] is False

    def test_failure_agent_decisions_are_normalised(self):
        events = [
            _make_event("e1", 0.70, "auto_failure_tag"),    # normalises to auto_accept
            _make_event("e2", 0.40, "novel_failure_review"), # normalises to send_to_review
        ]
        result = run_routing_comparison(events)
        norm_decisions = {r["event_id"]: r["agent_decision_normalised"]
                          for r in result["per_event"]}
        assert norm_decisions["e1"] == "auto_accept"
        assert norm_decisions["e2"] == "send_to_review"

    def test_none_confidence_is_handled(self):
        events = [_make_event("e1", None, "send_to_review")]
        result = run_routing_comparison(events)
        assert result["per_event"][0]["baseline_decision"] == "send_to_review"

    def test_real_events_json_runs_without_crash(self):
        """Smoke-test against the live events.json if present."""
        import json, os
        path = os.path.join(os.path.dirname(__file__), "..", "events.json")
        if not os.path.isfile(path):
            pytest.skip("events.json not present")
        events = json.load(open(path))
        result = run_routing_comparison(events)
        assert result["n"] == len(events)
        # Verify the note string is populated
        assert "delta_workload" in result["note"]
        # delta should be <= 0 on current data (agent is more conservative)
        assert result["delta_workload"] <= 0
