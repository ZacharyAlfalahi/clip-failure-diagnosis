"""
Layer F — Evaluation CLI runner and report generator.

Runs all five evaluation layers against events.json and review_actions.json,
then writes three output artefacts to evaluation_output/:

    evaluation_report.json   — full nested results from all layers
    evaluation_summary.csv   — flat key-value table of headline metrics
    evaluation_report.md     — dissertation-ready markdown report with tables
    plots/                   — matplotlib figures (PNG, 150 dpi)
        route_distribution.png
        confidence_histogram.png
        learning_curve.png

Usage
-----
    python -m evaluation.run_eval
    python -m evaluation.run_eval --events events.json --actions review_actions.json
    python -m evaluation.run_eval --output-dir my_results --image-dir images/
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
# Evaluation layer imports
# ---------------------------------------------------------------------------
from evaluation.confidence_calibration import compute_confidence_calibration
from evaluation.descriptive import compute_descriptive_stats
from evaluation.extended_harness import run_sanity_checks
from evaluation.failure_coverage import compute_failure_coverage
from evaluation.kappa import compute_human_agent_kappa, load_review_actions
from evaluation.learning_curve import SIMULATION_DISCLAIMER, compute_learning_curve
from evaluation.ood_baseline import run_ood_comparison
from evaluation.routing_baseline import run_routing_comparison
from evaluation.signal_discrimination import compute_signal_discrimination
from evaluation.tag_signal_traceability import compute_tag_signal_traceability
from evaluation.retrieval_precision import compute_retrieval_precision

# Existing schema-level harness (no Streamlit dependency)
from dashboard.evaluation.harness import validate_dataset


# ---------------------------------------------------------------------------
# Dissertation methodology paragraph
# ---------------------------------------------------------------------------

_METHODOLOGY = """\
The evaluation harness is structured in five independent layers, each
contributing a distinct dimension of evidence about the failure-auditing
pipeline.

**Layer A — Descriptive statistics.**
The first layer characterises the full output distribution of the pipeline:
failure candidate rate (proportion of events reaching the failure-auditing
path), diagnosis coverage (proportion of failure candidates with a completed
causal summary), routing decision proportions, confidence distributions for
both the agent's composite score and the raw LLM-proposal confidence,
neighbour-similarity histograms split into five FAISS cosine-similarity
bands, quality-gate pass/fail breakdown with failure reasons, duplication and
tag-trust stage distributions, and per-tag frequency counts for both proposed
scene tags and failure-mode tags.  All statistics are computed directly from
the JSON output of the pipeline and require no ground-truth labels.

**Layer B — Sanity and consistency checks.**
The second layer validates pipeline output against six classes of constraint.
Schema conformance is checked with the Pydantic Event validator.
Routing coherence verifies that each event's agent_decision.decision is
consistent with its annotation_state, using the exact decision-to-state
mapping derived from the agent implementation, while tolerating valid
post-review state transitions.  Confidence floors check that auto-accepted
events satisfy the acceptance threshold (tau_high = 0.55) at the tag-trust
stage.  Impossible values detect out-of-range confidences, severities, and
similarity scores, with a tolerance of 1.01 for FAISS floating-point
imprecision.  Failure-path integrity checks require model_signals to be
present for events with a failure_diagnosis, enforce non-empty causal
summaries on rag_diagnosis-route events, and verify that evidence citations
reference known image paths.  Missing-neighbour checks detect dangling
evidence event IDs.

**Layer C — Baseline comparison.**
The third layer introduces a confidence-threshold-only routing baseline.
The baseline applies the same thresholds as the full agent (tau_high = 0.55
for auto-accept, tau_low = 0.25 for the send-to-review boundary) but to the
raw tag_proposal.confidence alone, bypassing the quality gate, duplication
check, and tag-trust stages.  Both routing strategies are reduced to the same
three-category vocabulary (auto_accept / send_to_review / discard) to permit
direct comparison.  Agreement between the two systems is quantified via
raw agreement rate, Cohen's kappa, and a 3x3 routing contingency table.
The workload-reduction delta (agent minus baseline) isolates the contribution
of the additional agent stages beyond raw confidence thresholding.

**Layer D — Learning curve.**
The fourth layer estimates whether retrieval quality improves as the failure
library grows.  Events are ordered by their provenance.created_at timestamp
and two running-mean curves are evaluated at configurable checkpoints: the
retrieval quality curve (mean top-1 FAISS cosine similarity for events
processed up to checkpoint k) and the library-growth curve (mean maximum
similarity to events already present in the library at position k).
A linear slope over the checkpoints is reported as a summary statistic;
a positive slope indicates improving retrieval.

> **Simulation limitation.**  Both curves are computed on a single batch
> of events processed with a FAISS index that was built once on the full
> corpus before any events were processed.  Retrieved-neighbour similarity
> scores are therefore fixed and independent of arrival order; treating the
> processing timestamp as a proxy for library growth produces a running mean
> of a static distribution rather than a genuine improvement signal.  A flat
> or near-zero slope is the expected baseline result under these conditions.
> A real learning curve requires multiple incremental pipeline runs in which
> the failure library index is rebuilt between batches.  The metric
> infrastructure will produce meaningful results once that data is available.

**Layer E — Cohen's kappa.**
The fifth layer computes Cohen's kappa between the agent's automatic routing
decisions and human reviewer labels collected via the dashboard.  The agent's
five-decision vocabulary (auto_accept, send_to_review, discard,
auto_failure_tag, novel_failure_review) and the reviewer's three actions
(approved, modified, discarded) are mapped to a shared three-category
routing space before kappa is computed: auto_accept and auto_failure_tag
map to auto_accept (the agent handled the event automatically and the human
agreed); send_to_review and novel_failure_review map to send_to_review (the
review was necessary); discard maps to discard.  Kappa is interpreted using
the Landis and Koch (1977) scale: values below 0.20 are slight, 0.20-0.40
fair, 0.40-0.60 moderate, 0.60-0.80 substantial, and above 0.80 almost
perfect.  When no review actions have been collected, the layer returns a
structured null result with an explanatory message; the full computation
activates automatically once reviews are submitted through the dashboard.
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _write_json(data: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def _flatten_metrics(results: dict) -> list[tuple[str, Any]]:
    """Extract headline metrics as a flat list of (key, value) pairs for CSV."""
    d  = results["descriptive"]
    rc = results["routing_comparison"]
    lc = results["learning_curve"]
    kp = results["kappa"]
    sc = results["sanity"]
    sv = results["schema_validation"]
    oo = results["ood_baseline"]
    fc = results["failure_coverage"]
    sd = results["signal_discrimination"]
    cc = results["confidence_calibration"]
    tt = results["tag_traceability"]
    rp = results["retrieval_precision"]

    rows: list[tuple[str, Any]] = [
        # Dataset
        ("total_events", d["total_events"]),
        # Failure path
        ("failure_candidates", d["failure_candidate_stats"]["failure_candidates"]),
        ("failure_candidate_rate", d["failure_candidate_stats"]["failure_candidate_rate"]),
        ("diagnosis_coverage", d["failure_candidate_stats"]["diagnosis_coverage"]),
        # Confidence
        ("agent_confidence_mean",
         d["confidence_distributions"]["agent_confidence"]["summary"]["mean"]),
        ("agent_confidence_std",
         d["confidence_distributions"]["agent_confidence"]["summary"]["std"]),
        ("tag_proposal_confidence_mean",
         d["confidence_distributions"]["tag_proposal_confidence"]["summary"]["mean"]),
        # Similarity
        ("top_neighbour_sim_mean",
         d["neighbour_similarity"]["top_sim_per_event"]["summary"]["mean"]),
        # Quality gate
        ("quality_gate_pass_rate", d["quality_gate"]["pass_rate"]),
        # Agent routing (from descriptive)
        ("auto_accept_count",
         d["route_distribution"]["agent_decision"].get("auto_accept", {}).get("count", 0)),
        ("send_to_review_count",
         d["route_distribution"]["agent_decision"].get("send_to_review", {}).get("count", 0)),
        ("discard_count",
         d["route_distribution"]["agent_decision"].get("discard", {}).get("count", 0)),
        # Baseline comparison (Layer C)
        ("agent_workload_reduction", rc["agent"]["workload_reduction"]),
        ("baseline_workload_reduction", rc["baseline"]["workload_reduction"]),
        ("delta_workload", rc["delta_workload"]),
        ("baseline_vs_agent_agreement_rate", rc["agreement_rate"]),
        ("baseline_vs_agent_kappa", rc["kappa"]["kappa"]),
        ("baseline_vs_agent_kappa_interpretation", rc["kappa"]["interpretation"]),
        # Learning curve (Layer D)
        ("retrieval_quality_slope", lc["retrieval_quality_slope"]),
        ("library_growth_slope", lc["library_growth_slope"]),
        ("learning_curve_failure_candidates", lc["failure_candidates"]),
        # Kappa (Layer E)
        ("human_agent_kappa", kp["kappa"]),
        ("human_agent_kappa_interpretation", kp["interpretation"]),
        ("human_agent_n_paired", kp["n_paired"]),
        ("human_agent_kappa_status", kp["status"]),
        # Sanity (Layer B)
        ("sanity_error_count", sc["error_count"]),
        ("sanity_warning_count", sc["warning_count"]),
        ("sanity_total_violations", sc["total_violations"]),
        # Schema validation (existing harness)
        ("schema_valid_count", sv["valid"]),
        ("schema_invalid_count", sv["invalid"]),
        ("schema_invalid_rate", sv["invalid_rate"]),
        # OOD baseline (Layer F)
        ("ood_threshold", oo["ood_threshold"]),
        ("ood_flag_rate", oo["flag_rate"]),
        ("ood_vs_agent_agreement_rate", oo["agreement_rate"]),
        ("ood_vs_agent_kappa", oo["kappa"]["kappa"]),
        ("ood_vs_agent_kappa_interpretation", oo["kappa"]["interpretation"]),
        # Failure coverage (Layer G)
        ("failure_taxonomy_size", fc["n_taxonomy_tags"]),
        ("failure_tags_absent", fc["n_absent"]),
        ("failure_coverage_rate", fc["coverage_rate"]),
        ("failure_always_copresent_pairs", len(fc["always_co_occurring_pairs"])),
        ("failure_unique_combinations", fc["n_unique_combinations"]),
        # Signal discrimination (Layer H)
        ("signal_n_failure", sd["n_failure"]),
        ("signal_n_nonfailure", sd["n_nonfailure"]),
        ("signal_n_significant", sd["n_significant"]),
        ("signal_bonferroni_alpha", sd["bonferroni_alpha"]),
        ("signal_top1_by_effect",
         sd["ranked_by_effect"][0]["signal"] if sd["ranked_by_effect"] else None),
        ("signal_top1_r_rb",
         sd["ranked_by_effect"][0]["rank_biserial_r"] if sd["ranked_by_effect"] else None),
        # Confidence calibration (Layer I)
        ("conf_mean",               cc["overall"]["mean"]),
        ("conf_std",                cc["overall"]["std"]),
        ("conf_variance",           cc["overall"]["variance"]),
        ("conf_dominant_value",     cc["dominant_value"]),
        ("conf_dominant_fraction",  cc["dominant_value_fraction"]),
        ("conf_variance_flag",      cc["variance_flag"]),
        ("conf_variance_severity",  cc["variance_flag_severity"]),
        ("conf_overall_failure_rate", cc["overall_failure_rate"]),
        # Tag signal traceability (Layer J)
        ("tag_n_tagged",              tt["n_tagged"]),
        ("tag_n_untagged",            tt["n_untagged"]),
        ("tag_tags_always_co_occur",  tt["collinearity"]["always_co_occurring"]),
        ("tag_n_significant",         tt["n_significant"]),
        ("tag_top1_signal",
         tt["ranked_by_effect"][0]["signal"] if tt["ranked_by_effect"] else None),
        ("tag_top1_r_rb",
         tt["ranked_by_effect"][0]["rank_biserial_r"] if tt["ranked_by_effect"] else None),
        ("tag_clip_confidence_direction",
         (tt["results"].get("clip_confidence") or {}).get("direction")),
        # COCO retrieval precision (Layer K)
        ("retrieval_n_valid",              rp.get("n_valid")),
        ("retrieval_self_match_rate_at_1", rp.get("self_match_analysis", {}).get("self_match_rate_at_1")),
        ("retrieval_contamination_flag",   rp.get("self_match_analysis", {}).get("contamination_flag")),
        ("retrieval_raw_p_at_1",           (rp.get("raw_precision", {}).get("p_at_1") or {}).get("mean")),
        ("retrieval_raw_p_at_3",           (rp.get("raw_precision", {}).get("p_at_3") or {}).get("mean")),
        ("retrieval_dedup_p_at_1",         (rp.get("dedup_precision", {}).get("p_at_1") or {}).get("mean")),
        ("retrieval_dedup_p_at_3",         (rp.get("dedup_precision", {}).get("p_at_3") or {}).get("mean")),
    ]
    return rows


def _write_csv(results: dict, path: str) -> None:
    rows = _flatten_metrics(results)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render a GitHub-flavoured markdown table."""
    def _cell(v: Any) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    sep = "| " + " | ".join("---" for _ in headers) + " |"
    header_row = "| " + " | ".join(headers) + " |"
    data_rows = ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join([header_row, sep] + data_rows)


def _write_markdown(results: dict, path: str, run_metadata: dict) -> None:
    d   = results["descriptive"]
    sc  = results["sanity"]
    rc  = results["routing_comparison"]
    lc  = results["learning_curve"]
    kp  = results["kappa"]
    sv  = results["schema_validation"]

    lines: list[str] = []

    def ln(s: str = "") -> None:
        lines.append(s)

    # ── Title ──────────────────────────────────────────────────────────────
    ln("# Foundation Model Failure Auditing Pipeline — Evaluation Report")
    ln()
    ln(f"Generated: {run_metadata['generated_at']}  ")
    ln(f"Events file: `{run_metadata['events_path']}`  ")
    ln(f"Actions file: `{run_metadata['actions_path']}`  ")
    ln(f"Total events: **{d['total_events']}**")
    ln()

    # ── Methodology ────────────────────────────────────────────────────────
    ln("---")
    ln()
    ln("## Evaluation Methodology")
    ln()
    ln(_METHODOLOGY)
    ln()

    # ── A. Descriptive Statistics ───────────────────────────────────────────
    ln("---")
    ln()
    ln("## A. Descriptive Statistics")
    ln()

    # Route distribution
    ln("### Routing Decision Distribution")
    ln()
    ad = d["route_distribution"]["agent_decision"]
    n  = d["total_events"]
    ln(_md_table(
        ["Decision", "Count", "Proportion"],
        [[dec, info["count"], f"{info['pct']:.1%}"]
         for dec, info in sorted(ad.items(), key=lambda x: -x[1]["count"])]
    ))
    ln()

    # Failure path
    ln("### Failure Candidate Statistics")
    ln()
    fc = d["failure_candidate_stats"]
    ln(_md_table(
        ["Metric", "Value"],
        [
            ["Total events",            fc["total_events"]],
            ["Failure candidates",      fc["failure_candidates"]],
            ["Failure candidate rate",  fc["failure_candidate_rate"]],
            ["Diagnosis coverage",      fc["diagnosis_coverage"]],
        ]
    ))
    if fc.get("note"):
        ln()
        ln(f"> **Note:** {fc['note']}")
    ln()

    # Confidence distributions
    ln("### Confidence Distributions")
    ln()
    ac_s = d["confidence_distributions"]["agent_confidence"]["summary"]
    tp_s = d["confidence_distributions"]["tag_proposal_confidence"]["summary"]
    ln(_md_table(
        ["Signal", "n", "Mean", "Std", "Min", "Median", "Max"],
        [
            ["Agent confidence",        ac_s["n"], ac_s["mean"], ac_s["std"], ac_s["min"], ac_s["median"], ac_s["max"]],
            ["Tag-proposal confidence", tp_s["n"], tp_s["mean"], tp_s["std"], tp_s["min"], tp_s["median"], tp_s["max"]],
        ]
    ))
    ln()
    ln("Confidence histogram (agent):")
    ln()
    ac_h = d["confidence_distributions"]["agent_confidence"]["histogram"]
    ln(_md_table(
        ["Bin", "Count"],
        [[b, c] for b, c in ac_h.items()]
    ))
    ln()

    # Neighbour similarity
    ln("### Neighbour Similarity Distribution")
    ln()
    ns = d["neighbour_similarity"]
    ln("**Top-1 similarity per event** (highest score among retrieved neighbours):")
    ln()
    top_s = ns["top_sim_per_event"]["summary"]
    ln(_md_table(
        ["n", "Mean", "Std", "Min", "p25", "Median", "p75", "Max"],
        [[top_s["n"], top_s["mean"], top_s["std"],
          top_s["min"], top_s["p25"], top_s["median"], top_s["p75"], top_s["max"]]]
    ))
    ln()
    ln("Similarity histogram (all neighbours):")
    ln()
    all_h = ns["all_neighbour_sims"]["histogram"]
    ln(_md_table(
        ["Band", "Count"],
        [[b, c] for b, c in all_h.items()]
    ))
    ln()

    # Quality gate
    ln("### Quality Gate")
    ln()
    qg = d["quality_gate"]
    ln(_md_table(
        ["Metric", "Value"],
        [
            ["Total checked",  qg["total_checked"]],
            ["Passed",         qg["passed"]],
            ["Failed",         qg["failed"]],
            ["Pass rate",      qg["pass_rate"]],
        ]
    ))
    if qg["failure_reasons"]:
        ln()
        ln("Failure reasons:")
        ln()
        ln(_md_table(
            ["Reason", "Count"],
            [[r, c] for r, c in qg["failure_reasons"].items()]
        ))
    ln()

    # Proposed tag frequency
    ln("### Proposed Scene Tag Frequency")
    ln()
    ptf = d["failure_mode_frequency"]["proposed_scene_tags"]
    if ptf:
        ln(_md_table(
            ["Tag", "Count"],
            [[t, c] for t, c in ptf.items()]
        ))
    else:
        ln("*No proposed tags found.*")
    if d["failure_mode_frequency"].get("note"):
        ln()
        ln(f"> **Note:** {d['failure_mode_frequency']['note']}")
    ln()

    # Schema validation
    ln("### Schema Validation (existing harness)")
    ln()
    ln(_md_table(
        ["Total", "Valid", "Invalid", "Invalid rate"],
        [[sv["total"], sv["valid"], sv["invalid"], sv["invalid_rate"]]]
    ))
    ln()
    # Summarise check type counts from reports
    from collections import Counter
    check_counts: Counter = Counter(
        err["check"]
        for r in sv.get("reports", [])
        for err in r.get("errors", [])
    )
    if check_counts:
        ln("Failure breakdown by check type:")
        ln()
        ln(_md_table(
            ["Check", "Events affected"],
            [[ch, cnt] for ch, cnt in check_counts.most_common()]
        ))
    ln()

    # ── B. Sanity Checks ────────────────────────────────────────────────────
    ln("---")
    ln()
    ln("## B. Sanity and Consistency Checks")
    ln()
    ln(_md_table(
        ["Check", "Errors", "Warnings"],
        [
            [name, info["error_count"], info["warning_count"]]
            for name, info in sc["by_check"].items()
        ]
    ))
    ln()
    ln(_md_table(
        ["Metric", "Value"],
        [
            ["Total events checked",  sc["total_events"]],
            ["Total violations",      sc["total_violations"]],
            ["Errors",               sc["error_count"]],
            ["Warnings",             sc["warning_count"]],
        ]
    ))
    if sc["total_violations"] == 0:
        ln()
        ln("> All sanity checks passed with zero violations.")
    else:
        ln()
        # Contextual note for the expected evidence-grounding finding
        missing_nb = sc["by_check"].get("missing_neighbours", {})
        if missing_nb.get("error_count", 0) > 0:
            ln("> **Expected finding:** `missing_neighbours` violations occur because "
               "`tag_proposal.evidence_event_ids` references events from the full "
               "1,000-image FAISS corpus while `events.json` contains only the "
               "100-event processed batch. This is a data-scope mismatch, not a "
               "pipeline logic error.")
            ln()
        ln("**Violation details (first 20):**")
        ln()
        for v in sc["all_violations"][:20]:  # cap at 20 to keep report readable
            ln(f"- `{v['event_id']}` [{v['severity'].upper()}] {v['check']}: {v['detail']}")
        if len(sc["all_violations"]) > 20:
            ln(f"- *(and {len(sc['all_violations']) - 20} more — see evaluation_report.json)*")
    ln()

    # ── C. Baseline Comparison ──────────────────────────────────────────────
    ln("---")
    ln()
    ln("## C. Baseline Comparison")
    ln()
    ln("Threshold-only baseline routes by raw `tag_proposal.confidence` alone, "
       "using the same thresholds as the agent "
       "(tau_high = 0.55, tau_low = 0.25) but without quality gate, "
       "duplication check, or tag-trust stages.")
    ln()

    ln("### Routing Decision Comparison")
    ln()
    b_counts = rc["baseline"]["decision_counts"]
    a_counts = rc["agent"]["decision_counts"]
    ln(_md_table(
        ["Decision", "Baseline count", "Agent count"],
        [
            [cat,
             b_counts.get(cat, 0),
             a_counts.get(cat, 0)]
            for cat in ("auto_accept", "send_to_review", "discard")
        ]
    ))
    ln()

    ln("### Summary Metrics")
    ln()
    kappa_rc = rc["kappa"]
    ln(_md_table(
        ["Metric", "Value"],
        [
            ["Baseline workload reduction",   rc["baseline"]["workload_reduction"]],
            ["Agent workload reduction",       rc["agent"]["workload_reduction"]],
            ["Delta workload (agent - baseline)", rc["delta_workload"]],
            ["Agreement rate",                rc["agreement_rate"]],
            ["Cohen's kappa (baseline vs agent)", kappa_rc["kappa"]],
            ["Kappa interpretation",           kappa_rc["interpretation"]],
            ["p_observed",                    kappa_rc["p_observed"]],
            ["p_expected",                    kappa_rc["p_expected"]],
        ]
    ))
    ln()
    ln(f"> {rc['note']}")
    ln()

    ln("### Routing Contingency Table")
    ln("Rows = baseline decision, Columns = agent decision (normalised).")
    ln()
    ct = rc["contingency_table"]
    cats = ["auto_accept", "send_to_review", "discard"]
    ln(_md_table(
        ["Baseline \\ Agent"] + cats,
        [[row] + [ct[row][col] for col in cats] for row in cats]
    ))
    ln()

    # ── D. Learning Curve ───────────────────────────────────────────────────
    ln("---")
    ln()
    ln("## D. Learning Curve")
    ln()
    ln("> **SIMULATION LIMITATION**")
    ln(">")
    for sentence in SIMULATION_DISCLAIMER.split(". "):
        sentence = sentence.strip()
        if sentence:
            ln(f"> {sentence}.")
    ln()
    ln(f"Stream: {lc['stream_label']} ({lc['events_used']} events).  ")
    ln(f"Failure candidates: {lc['failure_candidates']}.  ")
    ln(f"Retrieval quality slope: {lc['retrieval_quality_slope']} "
       f"({'flat' if lc['retrieval_quality_slope'] is not None and abs(lc['retrieval_quality_slope']) < 0.001 else 'non-flat'}).  ")
    ln(f"Library growth slope: {lc['library_growth_slope']}.")
    ln()

    ln("### Retrieval Quality Curve")
    ln("Running mean of top-1 FAISS cosine similarity at each checkpoint.")
    ln()
    rqc = lc["retrieval_quality_curve"]
    if rqc:
        ln(_md_table(
            ["k (pool size)", "Mean top-1 sim", "n with data", "n total"],
            [[pt["k"], pt["mean_max_sim"], pt["n_with_data"], pt["n_total"]]
             for pt in rqc]
        ))
    else:
        ln("*No data.*")
    ln()

    ln("### Library Growth Curve")
    ln("Running mean of max similarity to events already in the library at position k.")
    ln()
    lgc = lc["library_growth_curve"]
    if lgc:
        ln(_md_table(
            ["k (pool size)", "Mean in-library sim", "n with data", "n total"],
            [[pt["k"], pt["mean_max_sim"], pt["n_with_data"], pt["n_total"]]
             for pt in lgc]
        ))
    else:
        ln("*No data.*")
    ln()

    # ── E. Cohen's Kappa ────────────────────────────────────────────────────
    ln("---")
    ln()
    ln("## E. Cohen's Kappa — Human Labels vs Agent")
    ln()
    ln(f"**Status:** {kp['status']}  ")
    ln(f"**Message:** {kp['message']}")
    ln()

    ln("### Summary")
    ln()
    ln(_md_table(
        ["Metric", "Value"],
        [
            ["Cohen's kappa",           kp["kappa"]],
            ["Interpretation",          kp["interpretation"]],
            ["Agreement rate",          kp["agreement_rate"]],
            ["p_observed",              kp["p_observed"]],
            ["p_expected",              kp["p_expected"]],
            ["n paired",                kp["n_paired"]],
            ["n actions loaded",        kp["n_actions_loaded"]],
            ["n skipped",               kp["n_skipped"]],
        ]
    ))
    ln()

    if kp["n_paired"] > 0:
        ln("### Confusion Matrix")
        ln("Rows = agent category, Columns = human category.")
        ln()
        cm = kp["confusion_matrix"]
        ln(_md_table(
            ["Agent \\ Human"] + cats,
            [[row] + [cm[row].get(col, 0) for col in cats] for row in cats]
        ))
        ln()

        ln("### Per-Category Precision and Recall")
        ln()
        cb = kp["category_breakdown"]
        ln(_md_table(
            ["Category", "Agent predicted", "Human assigned", "True positives", "Precision", "Recall"],
            [
                [cat,
                 cb[cat]["agent_predicted_count"],
                 cb[cat]["human_assigned_count"],
                 cb[cat]["true_positive_count"],
                 cb[cat]["precision"],
                 cb[cat]["recall"]]
                for cat in cats
            ]
        ))
        ln()
    else:
        ln("> No paired events — confusion matrix and per-category breakdown will appear")
        ln("> once reviews are submitted via the dashboard.")
        ln()

    ln("### Category Mapping")
    ln()
    ln("| Agent decision | Mapped category |")
    ln("| --- | --- |")
    for k_val, v_val in kp["category_mapping"]["agent_to_category"].items():
        ln(f"| {k_val} | {v_val} |")
    ln()
    ln("| Human action | Mapped category |")
    ln("| --- | --- |")
    for k_val, v_val in kp["category_mapping"]["human_to_category"].items():
        ln(f"| {k_val} | {v_val} |")
    ln()

    # ── F. OOD Baseline ─────────────────────────────────────────────────────
    oo  = results["ood_baseline"]
    ln("---")
    ln()
    ln("## F. OOD Baseline Comparison")
    ln()
    ln("The OOD baseline flags events whose `model_signals.clip_confidence` falls "
       "below the cohort mean, routing flagged events to `send_to_review` and the "
       "rest to `auto_accept`.  It has no quality gate, duplication check, or "
       "tag-trust stage.")
    ln()
    ln("### OOD Threshold")
    ln()
    ln(_md_table(
        ["Metric", "Value"],
        [
            ["Events analysed",          oo["n"]],
            ["Events with model_signals", oo["n_with_signals"]],
            ["OOD threshold (mean clip_confidence)", oo["ood_threshold"]],
            ["Events flagged as OOD",    oo["n_flagged"]],
            ["Flag rate",                oo["flag_rate"]],
        ]
    ))
    ln()
    ln("### Routing Comparison")
    ln()
    oo_r = oo["ood_routing"]
    ag_r = oo["agent_routing"]
    ln(_md_table(
        ["Decision", "OOD baseline", "Agent (normalised)"],
        [
            [cat, oo_r.get(cat, 0), ag_r.get(cat, 0)]
            for cat in ("auto_accept", "send_to_review", "discard")
        ]
    ))
    ln()
    ln("### Agreement Metrics")
    ln()
    oo_kappa = oo["kappa"]
    ln(_md_table(
        ["Metric", "Value"],
        [
            ["Agreement rate",           oo["agreement_rate"]],
            ["Cohen's kappa",            oo_kappa["kappa"]],
            ["Kappa interpretation",     oo_kappa["interpretation"]],
            ["p_observed",               oo_kappa["p_observed"]],
            ["p_expected",               oo_kappa["p_expected"]],
        ]
    ))
    ln()
    ln("### OOD × Agent Contingency Table")
    ln("Rows = OOD baseline decision, Columns = agent decision (normalised).")
    ln()
    ct_oo = oo["contingency_table"]
    ln(_md_table(
        ["OOD \\ Agent"] + cats,
        [[row] + [ct_oo.get(row, {}).get(col, 0) for col in cats] for row in cats]
    ))
    ln()
    ln(f"> {oo['note']}")
    ln()

    # ── G. Failure Coverage ──────────────────────────────────────────────────
    fc  = results["failure_coverage"]
    ln("---")
    ln()
    ln("## G. Failure Mode Coverage Analysis")
    ln()
    ln(f"Taxonomy size: **{fc['n_taxonomy_tags']} tags**.  "
       f"Events with at least one failure tag: **{fc['n_covered']} / {fc['n_events']} "
       f"({fc['coverage_rate']:.1%})**.  "
       f"Absent tags: **{fc['n_absent']}**.")
    ln()

    ln("### Per-Tag Frequency")
    ln()
    ln(_md_table(
        ["Tag", "Count", "Fraction of events", "Present"],
        [
            [tag, info["count"], f"{info['fraction']:.1%}", "yes" if info["present"] else "**NO**"]
            for tag, info in fc["per_tag"].items()
        ]
    ))
    ln()

    if fc["absent_tags"]:
        ln("### Absent Tags")
        ln()
        ln(f"The following {fc['n_absent']} tag(s) have zero occurrences in this batch:")
        ln()
        for t in fc["absent_tags"]:
            ln(f"- `{t}`")
        ln()

    if fc["always_co_occurring_pairs"]:
        ln("### Always-Co-Occurring Pairs")
        ln()
        ln("These tag pairs are never seen independently — one implies the other in "
           "every tagged event.  Per-tag signal analysis is infeasible without "
           "events where the tags appear separately.")
        ln()
        ln(_md_table(
            ["Tag A", "Tag B", "Co-occurrence count"],
            [[p["tag_a"], p["tag_b"], p["count"]]
             for p in fc["always_co_occurring_pairs"]]
        ))
        for p in fc["always_co_occurring_pairs"]:
            ln()
            ln(f"> {p['note']}")
        ln()

    ln("### Combination Distribution")
    ln()
    if fc["combination_distribution"]:
        ln(_md_table(
            ["Tags", "Count", "Fraction"],
            [
                [", ".join(c["tags"]) if c["tags"] else "(none)", c["count"], c["fraction"]]
                for c in fc["combination_distribution"]
            ]
        ))
    else:
        ln("*No tagged events.*")
    ln()
    ln(f"Unique tag combinations (excluding empty): **{fc['n_unique_combinations']}**  ")
    ln(f"Maximum possible combinations from {fc['n_taxonomy_tags']} tags: "
       f"**{2 ** fc['n_taxonomy_tags'] - 1}**")
    ln()

    if fc["out_of_vocabulary"]:
        ln("### Out-of-Vocabulary Tags")
        ln()
        ln("The following tags were found in events but are not in the defined taxonomy:")
        ln()
        for t in fc["out_of_vocabulary"]:
            ln(f"- `{t}`")
        ln()

    ln(f"> {fc['note']}")
    ln()

    # ── H. Signal Discrimination ─────────────────────────────────────────────
    sd  = results["signal_discrimination"]
    ln("---")
    ln()
    ln("## H. Signal Discrimination Analysis")
    ln()
    ln("Mann-Whitney U test for each of the 21 `model_signals` fields, comparing "
       f"**{sd['failure_group']}** (n={sd['n_failure']}) vs all other routing outcomes "
       f"combined (n={sd['n_nonfailure']}).  "
       f"Bonferroni-corrected α = {sd['bonferroni_alpha']:.5f} "
       f"({len(sd['significant_signals'])} signal(s) significant).")
    ln()
    ln(f"> **Power caveat.** {sd['power_note']}")
    ln()

    ln("### Results Ranked by Effect Size")
    ln()
    ln("Rank-biserial r: +1 = failure group always higher, −1 = always lower.  "
       "Significance column uses Bonferroni-corrected p < 0.05.")
    ln()
    if sd["ranked_by_effect"]:
        ln(_md_table(
            ["Signal", "r_rb", "Effect size", "Direction",
             "p (raw)", "p (corrected)", "Significant"],
            [
                [
                    r["signal"],
                    r["rank_biserial_r"],
                    r["effect_size_label"],
                    r["direction"],
                    (f"{sd['results'][r['signal']]['p_value_raw']:.5f}"
                     if sd['results'][r['signal']]['p_value_raw'] is not None else "—"),
                    (f"{r['p_value_corrected']:.5f}"
                     if r['p_value_corrected'] is not None else "—"),
                    "**YES**" if r["significant_corrected"] else "no",
                ]
                for r in sd["ranked_by_effect"]
            ]
        ))
    else:
        ln("*No results computable.*")
    ln()

    ln("### Per-Signal Summary Statistics")
    ln()
    ln(_md_table(
        ["Signal", "Failure mean", "Failure std", "Non-failure mean", "Non-failure std"],
        [
            [
                sig,
                (info["failure_stats"]["mean"] if info["failure_stats"]["mean"] is not None else "—"),
                (info["failure_stats"]["std"]  if info["failure_stats"]["std"]  is not None else "—"),
                (info["nonfailure_stats"]["mean"] if info["nonfailure_stats"]["mean"] is not None else "—"),
                (info["nonfailure_stats"]["std"]  if info["nonfailure_stats"]["std"]  is not None else "—"),
            ]
            for sig, info in sd["results"].items()
        ]
    ))
    ln()

    if sd["significant_signals"]:
        ln("### Significantly Discriminating Signals")
        ln()
        ln(f"The following {sd['n_significant']} signal(s) pass Bonferroni correction:")
        ln()
        for sig in sd["significant_signals"]:
            info = sd["results"][sig]
            ln(f"- **`{sig}`** — r_rb = {info['rank_biserial_r']}, "
               f"p_corrected = {info['p_value_corrected']:.5f}, "
               f"direction: {info['direction']}")
    else:
        ln("### Significantly Discriminating Signals")
        ln()
        ln("*No signals pass Bonferroni-corrected significance.  "
           "See the power caveat above.*")
    ln()
    ln(f"> {sd['note']}")
    ln()

    # ── I. Confidence Calibration ────────────────────────────────────────────
    cc  = results["confidence_calibration"]
    ln("---")
    ln()
    ln("## I. Confidence Calibration Analysis")
    ln()

    # Variance flag banner
    if cc["variance_flag"]:
        ln(f"> **FLAG [{cc['variance_flag_severity'].upper()}]** "
           f"{cc['variance_flag_reason']}")
        ln()

    ln("### Overall Confidence Statistics")
    ln()
    ov = cc["overall"]
    ln(_md_table(
        ["Metric", "Value"],
        [
            ["n events with confidence",   cc["n_with_confidence"]],
            ["n missing confidence",       cc["n_missing_confidence"]],
            ["Mean",                       ov["mean"]],
            ["Std",                        ov["std"]],
            ["Variance",                   ov["variance"]],
            ["Min",                        ov["min"]],
            ["p25",                        ov["p25"]],
            ["Median",                     ov["median"]],
            ["p75",                        ov["p75"]],
            ["Max",                        ov["max"]],
            ["Dominant value",             cc["dominant_value"]],
            ["Dominant value fraction",    cc["dominant_value_fraction"]],
        ]
    ))
    ln()

    ln("### Confidence Statistics by Routing Decision")
    ln()
    ln(_md_table(
        ["Decision", "n", "Mean", "Std", "Min", "Median", "Max"],
        [
            [dec,
             info["n"], info["mean"], info["std"],
             info["min"], info["median"], info["max"]]
            for dec, info in sorted(cc["by_decision"].items())
        ]
    ))
    ln()

    ln("### Calibration Table")
    ln()
    ln(f"Overall failure routing rate (base rate): **{cc['overall_failure_rate']:.1%}**")
    ln()
    ln(_md_table(
        ["Bin", "n events", "n failure-routed", "Failure rate"],
        [
            [b["bin_label"], b["n_events"], b["n_failure_routed"],
             f"{b['failure_rate']:.1%}" if b["failure_rate"] is not None else "—"]
            for b in cc["calibration_bins"]
        ]
    ))
    ln()
    ln(f"> **Bin method note:** {cc['bin_note']}")
    ln()
    ln("Calibration plot: `evaluation_output/plots/confidence_calibration.png`")
    ln()
    ln(f"> {cc['note']}")
    ln()

    # ── J. Tag Signal Traceability ───────────────────────────────────────────
    tt  = results["tag_traceability"]
    coll = tt["collinearity"]
    ln("---")
    ln()
    ln("## J. Failure Tag Signal Traceability")
    ln()
    ln(f"Groups: tagged (n={tt['n_tagged']}) vs untagged (n={tt['n_untagged']}).  "
       f"Bonferroni-corrected α = {tt['bonferroni_alpha']:.5f}.")
    ln()

    # Collinearity finding — prominent box
    ln("### Pipeline Finding: Tag Collinearity")
    ln()
    if coll["always_co_occurring"]:
        ln("> **FINDING — NOT A LIMITATION.**  " + coll["pipeline_finding"])
    else:
        ln(f"> Tags appear independently — per-tag analysis is feasible.  "
           f"{coll['pipeline_finding']}")
    ln()
    ln(_md_table(
        ["Tag combination", "Count"],
        [
            ["Both FINE_GRAINED_CONFUSION + LOW_TEXTURE_REGION", coll["n_both_tags"]],
            ["FINE_GRAINED_CONFUSION only",                       coll["n_fine_grained_only"]],
            ["LOW_TEXTURE_REGION only",                           coll["n_low_texture_only"]],
            ["Neither (untagged)",                                coll["n_untagged"]],
        ]
    ))
    ln()
    ln(f"> {tt['power_note']}")
    ln()

    # Hypothesis assessment
    ln("### Hypothesis Assessment")
    ln()
    ln("Outcome codes: **confirmed** = significant + correct direction; "
       "**direction_only** = correct direction, not significant (power limited); "
       "**reversed** = direction opposite to hypothesis; **absent** = |r_rb| < 0.10.")
    ln()
    for tag, assessment in tt["hypothesis_assessment"].items():
        ln(f"#### {tag}")
        ln()
        ln(_md_table(
            ["Signal", "Expected direction", "Observed r_rb", "Observed direction",
             "p (corrected)", "Outcome"],
            [
                [
                    sig,
                    info["expected_direction"],
                    info["observed_r_rb"],
                    info["observed_direction"],
                    (f"{info['p_value_corrected']:.5f}"
                     if info["p_value_corrected"] is not None else "—"),
                    f"**{info['outcome']}**",
                ]
                for sig, info in assessment["hypothesised_signals"].items()
            ]
        ))
        ln()
        ln(f"Summary: {assessment['summary']}")
        ln()

    # Full ranked table
    ln("### All Signals Ranked by Effect Size")
    ln()
    if tt["ranked_by_effect"]:
        ln(_md_table(
            ["Rank", "Signal", "r_rb", "Effect", "Direction",
             "p (raw)", "p (corr)", "Sig?", "Hypothesis outcome"],
            [
                [
                    i + 1,
                    r["signal"],
                    r["rank_biserial_r"],
                    r["effect_size_label"],
                    r["direction"],
                    (f"{r['p_value_raw']:.5f}"  if r["p_value_raw"]  is not None else "—"),
                    (f"{r['p_value_corrected']:.5f}" if r["p_value_corrected"] is not None else "—"),
                    "**YES**" if r["significant_corrected"] else "no",
                    r["hypothesis_outcome"],
                ]
                for i, r in enumerate(tt["ranked_by_effect"])
            ]
        ))
    else:
        ln("*No results computable.*")
    ln()

    if tt["significant_signals"]:
        ln("### Significantly Discriminating Signals")
        ln()
        for sig in tt["significant_signals"]:
            info = tt["results"][sig]
            ln(f"- **`{sig}`** r_rb={info['rank_biserial_r']}, "
               f"p_corrected={info['p_value_corrected']:.5f}, "
               f"direction={info['direction']}")
        ln()
    else:
        ln("### Significantly Discriminating Signals")
        ln()
        ln("*No signals pass Bonferroni-corrected significance.*")
        ln()

    ln(f"> {tt['note']}")
    ln()

    # ── K. COCO Retrieval Precision ──────────────────────────────────────────
    rp  = results["retrieval_precision"]
    ln("---")
    ln()
    ln("## K. COCO Retrieval Precision")
    ln()

    if rp.get("error"):
        ln(f"> **ERROR:** {rp['error']}")
        ln()
    else:
        sm = rp["self_match_analysis"]

        # Contamination flag banner
        if sm["contamination_flag"]:
            ln(f"> **FLAG [INDEX CONTAMINATION]** {sm['contamination_note']}")
            ln()

        # Exclusions
        ln("### Coverage")
        ln()
        ln(_md_table(
            ["Category", "Count"],
            [
                ["Total events",                                rp["n_total"]],
                ["Excluded — zero retrieved neighbours",        rp["n_excluded_no_neighbours"]],
                ["Excluded — coco_image_id not in metadata",    rp["n_excluded_no_metadata"]],
                ["Excluded — no labelled detections (no dominant category)",
                                                               rp["n_excluded_no_dominant"]],
                ["**Included in precision computation**",       rp["n_valid"]],
            ]
        ))
        ln()
        ln(f"Dominant category method: *{rp['dominant_category_method']}*")
        ln()

        # Self-match
        ln("### Self-Match Analysis")
        ln()
        ln(_md_table(
            ["Metric", "Value"],
            [
                ["Events with valid dominant category + neighbours", sm["n_valid_for_self"]],
                ["Self-match at rank 1 (top-1 coco_image_id == query)", sm["n_self_match_at_1"]],
                ["Self-match rate at P@1",                           sm["self_match_rate_at_1"]],
                ["Contamination flag",                               "**YES**" if sm["contamination_flag"] else "no"],
            ]
        ))
        ln()

        # Raw precision
        ln("### Raw Precision (including self-matches)")
        ln()
        raw = rp["raw_precision"]
        ln(_md_table(
            ["k", "Mean P@k", "Std", "n events", "n perfect"],
            [
                [k,
                 raw[f"p_at_{k}"]["mean"],
                 raw[f"p_at_{k}"]["std"],
                 raw[f"p_at_{k}"]["n"],
                 raw[f"p_at_{k}"]["n_perfect"]]
                for k in (1, 3, 5)
            ]
        ))
        ln()

        # Dedup precision
        ln("### Deduplicated Precision (excluding same-coco_image_id neighbours)")
        ln()
        ded = rp["dedup_precision"]
        ln(_md_table(
            ["k", "Mean P@k", "Std", "n events", "n perfect"],
            [
                [k,
                 ded[f"p_at_{k}"]["mean"],
                 ded[f"p_at_{k}"]["std"],
                 ded[f"p_at_{k}"]["n"],
                 ded[f"p_at_{k}"]["n_perfect"]]
                for k in (1, 3, 5)
            ]
        ))
        ln()
        for note_str in rp.get("dedup_equality_note", []):
            ln(f"> {note_str}")
        if rp.get("dedup_equality_note"):
            ln()

        ln(f"> {rp['note']}")
        ln()

    # ── Limitations ─────────────────────────────────────────────────────────
    ln("---")
    ln()
    ln("## Limitations")
    ln()
    ln("1. **Tag-mode pipeline run.** The current `events.json` was produced by "
       "`pipeline.py --mode tag`, which populates scene-tagging fields but leaves "
       "`model_signals`, `cross_model_disagreement`, and `failure_diagnosis` empty. "
       "Layers A (signal summaries, severity distribution) and E (kappa) are therefore "
       "operating on partial data. Re-run with `--mode audit` to populate failure-path fields.")
    ln()
    ln("2. **Vocabulary mismatch.** The existing schema harness flags "
       f"{sv['invalid']} events as invalid because `tag_proposal.proposed_tags` "
       "contains scene-tagging vocabulary (`CROWDED_SCENE`, `OUTDOOR_SCENE`, etc.) "
       "while the current `CONTROLLED_VOCABULARY` expects failure-mode tags only. "
       "This reflects a pipeline version change, not a logic error.")
    ln()
    ln("3. **No human labels yet.** `review_actions.json` does not exist at the "
       "project root. Cohen's kappa (Layer E) returns `kappa=null` until reviewers "
       "submit decisions through the dashboard.")
    ln()
    ln("4. **Learning curve is a simulation.** See the prominent disclaimer in "
       "Section D above. The flat slope on this dataset is the expected result "
       "and does not indicate a problem with the metric implementation.")
    ln()
    ln("5. **Quality gate fires on all events.** All 100 events in the current "
       "dataset have `image_width=0, image_height=0` because feature extraction "
       "did not populate dimension metadata from the COCO pickle. "
       "This causes the quality gate to discard every event and suppresses "
       "workload-reduction statistics. Re-running `pipeline_to_dashboard.py` "
       "after verifying that `image_metadata.pkl` is populated should resolve this.")
    ln()
    missing_nb_count = sc["by_check"].get("missing_neighbours", {}).get("error_count", 0)
    if missing_nb_count > 0:
        ln(f"6. **Evidence grounding violations ({missing_nb_count} errors) are expected "
           "data-scope artefacts.** The sanity checker correctly flags `tag_proposal."
           "evidence_event_ids` entries that do not appear in the current 100-event "
           "batch. These IDs reference images from the full 1,000-image FAISS index "
           "used at retrieval time. No pipeline fix is required; the check would pass "
           "if the full FAISS corpus were included in `events.json`.")
        ln()

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _write_plots(results: dict, plot_dir: str) -> list[str]:
    """Generate evaluation plots. Returns list of written file paths."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print("  [plots] matplotlib not available — skipping plots.", file=sys.stderr)
        return []

    _ensure_dir(plot_dir)
    written = []

    # ── Plot 1: Route distribution ─────────────────────────────────────────
    ad = results["descriptive"]["route_distribution"]["agent_decision"]
    labels = [d for d in ad]
    counts = [ad[d]["count"] for d in labels]

    fig, ax = plt.subplots(figsize=(7, max(3, len(labels) * 0.6 + 1)))
    bars = ax.barh(labels, counts, color="#1F4E79", edgecolor="white")
    ax.set_xlabel("Number of events")
    ax.set_title("Agent Routing Decision Distribution")
    ax.bar_label(bars, padding=3)
    ax.set_xlim(0, max(counts) * 1.15 if counts else 10)
    ax.invert_yaxis()
    fig.tight_layout()
    p = os.path.join(plot_dir, "route_distribution.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # ── Plot 2: Confidence histogram ───────────────────────────────────────
    agent_confs = [
        e["agent_decision"]["confidence"]
        for e in results["_raw_events"]
        if e.get("agent_decision") and e["agent_decision"].get("confidence") is not None
    ]
    tag_confs = [
        e["tag_proposal"]["confidence"]
        for e in results["_raw_events"]
        if e.get("tag_proposal") and e["tag_proposal"].get("confidence") is not None
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)

    for ax, vals, label, colour in [
        (axes[0], agent_confs,  "Agent confidence",        "#1F4E79"),
        (axes[1], tag_confs,    "Tag-proposal confidence", "#16A34A"),
    ]:
        ax.hist(vals, bins=20, color=colour, alpha=0.85, edgecolor="white")
        ax.axvline(0.55, color="#DC2626", linewidth=1.2, linestyle="--",
                   label="tau_high = 0.55")
        ax.axvline(0.25, color="#D97706", linewidth=1.2, linestyle=":",
                   label="tau_low = 0.25")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Events")
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    fig.suptitle("Confidence Distributions", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = os.path.join(plot_dir, "confidence_histogram.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # ── Plot 3: Learning curve ─────────────────────────────────────────────
    lc = results["learning_curve"]
    rqc = [(pt["k"], pt["mean_max_sim"]) for pt in lc["retrieval_quality_curve"]
           if pt["mean_max_sim"] is not None]
    lgc = [(pt["k"], pt["mean_max_sim"]) for pt in lc["library_growth_curve"]
           if pt["mean_max_sim"] is not None]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if rqc:
        xs, ys = zip(*rqc)
        ax.plot(xs, ys, marker="o", linewidth=1.8, color="#1F4E79",
                label="Retrieval quality (top-1 FAISS sim)")
    if lgc:
        xs2, ys2 = zip(*lgc)
        ax.plot(xs2, ys2, marker="s", linewidth=1.8, linestyle="--",
                color="#16A34A", label="Library-growth (in-library sim)")

    ax.set_xlabel("Events processed (k)")
    ax.set_ylabel("Mean max cosine similarity")
    ax.set_title("Learning Curve (Simulation)")
    ax.legend()

    slope_text = (
        f"Retrieval quality slope: {lc['retrieval_quality_slope']}"
        if lc["retrieval_quality_slope"] is not None else ""
    )
    if slope_text:
        ax.text(0.02, 0.04, slope_text, transform=ax.transAxes, fontsize=7,
                color="grey", verticalalignment="bottom")

    fig.text(0.5, -0.04,
             "NOTE: Single-batch simulation — flat slope is expected (see report).",
             ha="center", fontsize=7, color="#DC2626", style="italic")
    fig.tight_layout()
    p = os.path.join(plot_dir, "learning_curve.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(p)

    # ── Plot 4: Confidence calibration ────────────────────────────────────────
    cc = results.get("confidence_calibration", {})
    cal_bins = cc.get("calibration_bins", [])
    if cal_bins:
        labels        = [b["bin_label"]        for b in cal_bins]
        n_events      = [b["n_events"]          for b in cal_bins]
        failure_rates = [b["failure_rate"] if b["failure_rate"] is not None else 0.0
                         for b in cal_bins]
        base_rate     = cc.get("overall_failure_rate", 0.0)

        fig, axes = plt.subplots(2, 1, figsize=(10, 8),
                                 gridspec_kw={"height_ratios": [1, 1.6]})

        # ── Top panel: confidence histogram split by decision ────────────────
        ax_hist = axes[0]
        decision_colors = {
            "novel_failure_review": "#DC2626",
            "send_to_review":       "#D97706",
            "discard":              "#6B7280",
            "auto_accept":          "#16A34A",
        }
        by_dec = cc.get("by_decision", {})
        for dec, color in decision_colors.items():
            vals = []
            for e in results.get("_raw_events", []):
                ad = e.get("agent_decision") or {}
                if ad.get("decision") == dec and ad.get("confidence") is not None:
                    vals.append(ad["confidence"])
            if vals:
                ax_hist.hist(vals, bins=20, alpha=0.75, color=color,
                             edgecolor="white", label=dec)
        ax_hist.set_xlabel("agent_decision.confidence")
        ax_hist.set_ylabel("Events")
        ax_hist.set_title("Confidence Distribution by Routing Decision")
        ax_hist.legend(fontsize=8)
        ax_hist.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

        # Flag annotation
        flag_sev = cc.get("variance_flag_severity", "none")
        if flag_sev != "none":
            dom_val  = cc.get("dominant_value", 0.0)
            dom_frac = cc.get("dominant_value_fraction", 0.0)
            ax_hist.text(
                0.98, 0.97,
                f"FLAG: {flag_sev}\n{dom_frac:.0%} of events at conf={dom_val:.3f}",
                transform=ax_hist.transAxes, fontsize=7, color="#DC2626",
                ha="right", va="top",
                bbox={"boxstyle": "round,pad=0.3", "fc": "#FEF2F2", "ec": "#DC2626"},
            )

        # ── Bottom panel: calibration bar chart ──────────────────────────────
        ax_cal = axes[1]
        x      = range(len(labels))
        bars   = ax_cal.bar(x, failure_rates, color="#1F4E79", edgecolor="white", alpha=0.85)

        # Reference line: overall failure routing rate
        ax_cal.axhline(base_rate, color="#DC2626", linewidth=1.5, linestyle="--",
                       label=f"Base rate = {base_rate:.2f}")

        # Annotate each bar with event count
        for i, (bar, n_ev) in enumerate(zip(bars, n_events)):
            if n_ev > 0:
                ax_cal.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.02,
                            f"n={n_ev}", ha="center", va="bottom", fontsize=7)

        ax_cal.set_xticks(list(x))
        ax_cal.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax_cal.set_xlabel("Confidence bin (equal-width, width=0.10)")
        ax_cal.set_ylabel("Fraction routed to novel_failure_review")
        ax_cal.set_title("Calibration Plot: Confidence Bin vs Failure Routing Rate")
        ax_cal.set_ylim(0, 1.12)
        ax_cal.legend(fontsize=8)
        ax_cal.yaxis.set_major_locator(mticker.MaxNLocator(5))

        bin_note = cc.get("bin_note", "")
        if bin_note:
            fig.text(0.5, -0.01, f"Note: {bin_note}",
                     ha="center", fontsize=6.5, color="#6B7280",
                     style="italic", wrap=True)

        fig.suptitle("Confidence Calibration Analysis (Layer I)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        p = os.path.join(plot_dir, "confidence_calibration.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(p)

    return written


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_evaluation(
    events_path: str,
    actions_path: str,
    output_dir: str,
    image_dir: str | None,
) -> int:
    """Run all evaluation layers and write output files. Returns exit code."""

    # ── Load data ──────────────────────────────────────────────────────────
    if not os.path.isfile(events_path):
        print(f"ERROR: events file not found: {events_path}", file=sys.stderr)
        return 1

    print(f"Loading events from {events_path} ...")
    events = json.load(open(events_path, encoding="utf-8"))
    print(f"  {len(events)} events loaded.")

    print(f"Loading review actions from {actions_path} ...")
    actions = load_review_actions(actions_path)
    print(f"  {len(actions)} review action(s) loaded.")

    # ── Run layers ─────────────────────────────────────────────────────────
    print("Running Layer A — descriptive statistics ...")
    descriptive = compute_descriptive_stats(events)

    print("Running Layer B — sanity checks ...")
    sanity = run_sanity_checks(events, image_dir=image_dir)

    print("Running schema validation (existing harness) ...")
    schema_validation = validate_dataset(events)

    print("Running Layer C — routing baseline comparison ...")
    routing_comparison = run_routing_comparison(events)

    print("Running Layer D — learning curve ...")
    learning_curve = compute_learning_curve(events)

    print("Running Layer E — Cohen's kappa ...")
    kappa = compute_human_agent_kappa(events, actions)

    print("Running Layer F — OOD baseline comparison ...")
    ood_baseline = run_ood_comparison(events)

    print("Running Layer G — failure mode coverage ...")
    failure_coverage = compute_failure_coverage(events)

    print("Running Layer H — signal discrimination ...")
    signal_discrimination = compute_signal_discrimination(events)

    print("Running Layer I — confidence calibration ...")
    confidence_calibration = compute_confidence_calibration(events)

    print("Running Layer J — tag signal traceability ...")
    tag_traceability = compute_tag_signal_traceability(events)

    print("Running Layer K — COCO retrieval precision ...")
    retrieval_precision = compute_retrieval_precision(events)

    # ── Assemble results ───────────────────────────────────────────────────
    run_metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "events_path": events_path,
        "actions_path": actions_path,
        "image_dir": image_dir,
    }

    all_results: dict[str, Any] = {
        "metadata":          run_metadata,
        "descriptive":       descriptive,
        "sanity":            sanity,
        "schema_validation": schema_validation,
        "routing_comparison": routing_comparison,
        "learning_curve":    learning_curve,
        "kappa":             kappa,
        "ood_baseline":          ood_baseline,
        "failure_coverage":      failure_coverage,
        "signal_discrimination":  signal_discrimination,
        "confidence_calibration": confidence_calibration,
        "tag_traceability":       tag_traceability,
        "retrieval_precision":    retrieval_precision,
        # Private key: raw events for plot generation; excluded from JSON dump
        "_raw_events":       events,
    }

    # ── Write outputs ──────────────────────────────────────────────────────
    _ensure_dir(output_dir)

    # JSON — exclude _raw_events
    json_results = {k: v for k, v in all_results.items() if not k.startswith("_")}
    json_path = os.path.join(output_dir, "evaluation_report.json")
    print(f"Writing {json_path} ...")
    _write_json(json_results, json_path)

    # CSV
    csv_path = os.path.join(output_dir, "evaluation_summary.csv")
    print(f"Writing {csv_path} ...")
    _write_csv(all_results, csv_path)

    # Markdown
    md_path = os.path.join(output_dir, "evaluation_report.md")
    print(f"Writing {md_path} ...")
    _write_markdown(all_results, md_path, run_metadata)

    # Plots
    plot_dir = os.path.join(output_dir, "plots")
    print(f"Generating plots in {plot_dir}/ ...")
    written_plots = _write_plots(all_results, plot_dir)
    for p in written_plots:
        print(f"  {p}")

    # ── Summary ────────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("Evaluation complete.")
    print(f"  Events:      {len(events)}")
    print(f"  Sanity:      {sanity['error_count']} errors, {sanity['warning_count']} warnings")
    print(f"  Schema:      {schema_validation['valid']} valid, {schema_validation['invalid']} invalid")
    print(f"  Routing:     agent workload={routing_comparison['agent']['workload_reduction']:.0%}, "
          f"baseline={routing_comparison['baseline']['workload_reduction']:.0%}, "
          f"delta={routing_comparison['delta_workload']:+.0%}")
    print(f"  Kappa:       {kappa['kappa']} ({kappa['interpretation']}) "
          f"from {kappa['n_paired']} pair(s)")
    print(f"  LC slope:    {learning_curve['retrieval_quality_slope']}")
    print(f"  OOD kappa:   {ood_baseline['kappa']['kappa']} "
          f"({ood_baseline['kappa']['interpretation']}), "
          f"flag rate={ood_baseline['flag_rate']:.0%}")
    print(f"  Coverage:    {failure_coverage['n_covered']}/{failure_coverage['n_events']} events tagged, "
          f"{failure_coverage['n_absent']}/{failure_coverage['n_taxonomy_tags']} tags absent, "
          f"{len(failure_coverage['always_co_occurring_pairs'])} always-copresent pair(s)")
    _top = signal_discrimination["ranked_by_effect"]
    print(f"  Signals:     {signal_discrimination['n_significant']}/{signal_discrimination['n_signals_tested']} significant "
          f"(Bonferroni a={signal_discrimination['bonferroni_alpha']:.5f})"
          + (f", top effect: {_top[0]['signal']} r={_top[0]['rank_biserial_r']}" if _top else ""))
    print(f"  Calibration: variance={confidence_calibration['overall']['variance']}, "
          f"flag={confidence_calibration['variance_flag_severity']}, "
          f"dominant={confidence_calibration['dominant_value_fraction']:.0%} at "
          f"conf={confidence_calibration['dominant_value']}")
    _tt_top = tag_traceability["ranked_by_effect"]
    print(f"  Traceability:{tag_traceability['n_significant']}/{tag_traceability['n_signals_tested']} significant, "
          f"tags always co-occur={tag_traceability['collinearity']['always_co_occurring']}"
          + (f", top: {_tt_top[0]['signal']} r={_tt_top[0]['rank_biserial_r']}" if _tt_top else ""))
    _rp = retrieval_precision
    if "error" not in _rp:
        print(f"  Retrieval:   n_valid={_rp['n_valid']}, "
              f"self_match@1={_rp['self_match_analysis']['self_match_rate_at_1']:.0%} "
              f"({'CONTAMINATED' if _rp['self_match_analysis']['contamination_flag'] else 'ok'}), "
              f"raw_P@1={(_rp['raw_precision']['p_at_1']['mean'] or 0):.3f}, "
              f"dedup_P@1={(_rp['dedup_precision']['p_at_1']['mean'] or 0):.3f}")
    print(f"  Output dir:  {output_dir}/")
    print("=" * 60)

    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full evaluation harness for the failure-auditing pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--events",
        default="events.json",
        help="Path to events.json produced by pipeline_to_dashboard.py",
    )
    parser.add_argument(
        "--actions",
        default="review_actions.json",
        help="Path to review_actions.json (created by the dashboard); "
             "may not exist yet",
    )
    parser.add_argument(
        "--output-dir",
        default="evaluation_output",
        help="Directory to write evaluation_report.json, .csv, .md, and plots/",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Optional: root directory for resolving failure evidence file paths "
             "(enables the evidence-file-path sanity check)",
    )
    args = parser.parse_args()
    sys.exit(run_evaluation(
        events_path=args.events,
        actions_path=args.actions,
        output_dir=args.output_dir,
        image_dir=args.image_dir,
    ))


if __name__ == "__main__":
    main()
