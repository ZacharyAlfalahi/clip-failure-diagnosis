# Foundation Model Failure Auditing Pipeline — Evaluation Report

Generated: 2026-04-26T00:53:34.383459+00:00  
Events file: `events.json`  
Actions file: `review_actions.json`  
Total events: **100**

---

## Evaluation Methodology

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


---

## A. Descriptive Statistics

### Routing Decision Distribution

| Decision | Count | Proportion |
| --- | --- | --- |
| novel_failure_review | 86 | 86.0% |
| send_to_review | 7 | 7.0% |
| discard | 5 | 5.0% |
| auto_accept | 2 | 2.0% |

### Failure Candidate Statistics

| Metric | Value |
| --- | --- |
| Total events | 100 |
| Failure candidates | 86 |
| Failure candidate rate | 0.8600 |
| Diagnosis coverage | 0.0930 |

### Confidence Distributions

| Signal | n | Mean | Std | Min | Median | Max |
| --- | --- | --- | --- | --- | --- | --- |
| Agent confidence | 100 | 0.0763 | 0.2085 | 0.0000 | 0.0000 | 0.8599 |
| Tag-proposal confidence | 100 | 0.5048 | 0.2233 | 0.0000 | 0.4947 | 0.9184 |

Confidence histogram (agent):

| Bin | Count |
| --- | --- |
| low (0.0–0.25) | 89 |
| medium (0.25–0.55) | 1 |
| high (0.55–1.0) | 10 |

### Neighbour Similarity Distribution

**Top-1 similarity per event** (highest score among retrieved neighbours):

| n | Mean | Std | Min | p25 | Median | p75 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 89 | 0.9459 | 0.0552 | 0.6502 | 0.9556 | 0.9612 | 0.9657 | 0.9758 |

Similarity histogram (all neighbours):

| Band | Count |
| --- | --- |
| <0.35 rare | 0 |
| 0.35–0.70 low | 51 |
| 0.70–0.80 medium | 99 |
| 0.80–0.96 high | 67 |
| ≥0.96 near-duplicate | 50 |

### Quality Gate

| Metric | Value |
| --- | --- |
| Total checked | 100 |
| Passed | 70 |
| Failed | 30 |
| Pass rate | 0.7000 |

Failure reasons:

| Reason | Count |
| --- | --- |
| Detection coverage anomalously high (1.0000), maximum is 0.95 | 17 |
| Resolution too low (0x0), minimum is 200x200 | 9 |
| No objects detected in image | 1 |
| Detection coverage too low (0.0077), minimum is 0.01 | 1 |
| Detection coverage anomalously high (0.9558), maximum is 0.95 | 1 |
| Detection coverage too low (0.0036), minimum is 0.01 | 1 |

### Proposed Scene Tag Frequency

| Tag | Count |
| --- | --- |
| FINE_GRAINED_CONFUSION | 82 |
| LOW_TEXTURE_REGION | 30 |
| CROWDING_FAILURE | 19 |
| SCALE_MISMATCH | 9 |
| ZERO_SHOT_CONFUSION | 6 |
| BOUNDARY_AMBIGUITY | 4 |

### Schema Validation (existing harness)

| Total | Valid | Invalid | Invalid rate |
| --- | --- | --- | --- |
| 100 | 3 | 97 | 0.9700 |

Failure breakdown by check type:

| Check | Events affected |
| --- | --- |
| evidence_grounding | 87 |
| agent_decision | 86 |

---

## B. Sanity and Consistency Checks

| Check | Errors | Warnings |
| --- | --- | --- |
| routing_coherence | 0 | 0 |
| confidence_floors | 0 | 0 |
| impossible_values | 3 | 0 |
| failure_path_integrity | 66 | 13 |
| evidence_file_paths | 0 | 0 |
| missing_neighbours | 171 | 0 |

| Metric | Value |
| --- | --- |
| Total events checked | 100 |
| Total violations | 253 |
| Errors | 240 |
| Warnings | 13 |

> **Expected finding:** `missing_neighbours` violations occur because `tag_proposal.evidence_event_ids` references events from the full 1,000-image FAISS corpus while `events.json` contains only the 100-event processed batch. This is a data-scope mismatch, not a pipeline logic error.

**Violation details (first 20):**

- `evt_0005` [ERROR] impossible_value: model_signals.sam_iou_score=1.0104330778121948 outside [0, 1.01].
- `evt_0009` [ERROR] impossible_value: model_signals.sam_iou_score=1.013671875 outside [0, 1.01].
- `evt_0068` [ERROR] impossible_value: model_signals.sam_iou_score=1.0102653503417969 outside [0, 1.01].
- `evt_0004` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0005` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0006` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0009` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0010` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0011` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0012` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0014` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0015` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0017` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0018` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0019` [WARNING] failure_path_integrity: failure_diagnosis.route='known_failure' but evidence_ids is empty. Known-failure and RAG-diagnosis routes should cite at least one evidence image.
- `evt_0020` [ERROR] failure_path_integrity: failure_diagnosis.failure_tags is empty (route='novel_failure'). At least one failure mode tag must be assigned.
- `evt_0021` [ERROR] failure_path_integrity: failure_diagnosis.failure_tags is empty (route='novel_failure'). At least one failure mode tag must be assigned.
- `evt_0023` [ERROR] failure_path_integrity: failure_diagnosis.failure_tags is empty (route='novel_failure'). At least one failure mode tag must be assigned.
- `evt_0024` [ERROR] failure_path_integrity: failure_diagnosis.failure_tags is empty (route='novel_failure'). At least one failure mode tag must be assigned.
- `evt_0026` [ERROR] failure_path_integrity: failure_diagnosis.failure_tags is empty (route='novel_failure'). At least one failure mode tag must be assigned.
- *(and 233 more — see evaluation_report.json)*

---

## C. Baseline Comparison

Threshold-only baseline routes by raw `tag_proposal.confidence` alone, using the same thresholds as the agent (tau_high = 0.55, tau_low = 0.25) but without quality gate, duplication check, or tag-trust stages.

### Routing Decision Comparison

| Decision | Baseline count | Agent count |
| --- | --- | --- |
| auto_accept | 29 | 2 |
| send_to_review | 60 | 93 |
| discard | 11 | 5 |

### Summary Metrics

| Metric | Value |
| --- | --- |
| Baseline workload reduction | 0.2900 |
| Agent workload reduction | 0.0200 |
| Delta workload (agent - baseline) | -0.2700 |
| Agreement rate | 0.6100 |
| Cohen's kappa (baseline vs agent) | 0.0945 |
| Kappa interpretation | slight |
| p_observed | 0.6100 |
| p_expected | 0.5693 |

> delta_workload = agent_workload_reduction - baseline_workload_reduction. A negative value means the agent sends more events to human review than the threshold-only baseline (the agent is more conservative).

### Routing Contingency Table
Rows = baseline decision, Columns = agent decision (normalised).

| Baseline \ Agent | auto_accept | send_to_review | discard |
| --- | --- | --- | --- |
| auto_accept | 2 | 27 | 0 |
| send_to_review | 0 | 57 | 3 |
| discard | 0 | 9 | 2 |

---

## D. Learning Curve

> **SIMULATION LIMITATION**
>
> SIMULATION LIMITATION: This learning curve is computed by ordering a single batch of events by their provenance.created_at timestamp and treating arrival order as a proxy for failure-library growth.
> The FAISS index was built once on the full corpus before any events were processed, so retrieved-neighbour similarity scores are fixed and do not genuinely reflect index growth.
> A flat or noisy curve is therefore expected on single-batch data.
> A real learning curve requires multiple incremental pipeline runs in which the failure library index is rebuilt between batches.
> This infrastructure will produce meaningful results once that data is available..

Stream: all events (100 events).  
Failure candidates: 86.  
Retrieval quality slope: -0.000202 (flat).  
Library growth slope: 0.000516.

### Retrieval Quality Curve
Running mean of top-1 FAISS cosine similarity at each checkpoint.

| k (pool size) | Mean top-1 sim | n with data | n total |
| --- | --- | --- | --- |
| 1 | 0.9622 | 1 | 1 |
| 5 | 0.9650 | 4 | 5 |
| 10 | 0.9630 | 8 | 10 |
| 20 | 0.9525 | 17 | 20 |
| 30 | 0.9386 | 27 | 30 |
| 50 | 0.9413 | 46 | 50 |
| 75 | 0.9443 | 68 | 75 |
| 100 | 0.9459 | 89 | 100 |

### Library Growth Curve
Running mean of max similarity to events already in the library at position k.

| k (pool size) | Mean in-library sim | n with data | n total |
| --- | --- | --- | --- |
| 1 | — | 0 | 1 |
| 5 | — | 0 | 5 |
| 10 | — | 0 | 10 |
| 20 | 0.7688 | 1 | 20 |
| 30 | 0.7535 | 3 | 30 |
| 50 | 0.7909 | 6 | 50 |
| 75 | 0.7982 | 14 | 75 |
| 100 | 0.7990 | 20 | 100 |

---

## E. Cohen's Kappa — Human Labels vs Agent

**Status:** no_labels  
**Message:** No review actions found. Submit reviews via the dashboard to populate review_actions.json, then re-run the evaluation to compute kappa.

### Summary

| Metric | Value |
| --- | --- |
| Cohen's kappa | — |
| Interpretation | no data |
| Agreement rate | — |
| p_observed | — |
| p_expected | — |
| n paired | 0 |
| n actions loaded | 0 |
| n skipped | 0 |

> No paired events — confusion matrix and per-category breakdown will appear
> once reviews are submitted via the dashboard.

### Category Mapping

| Agent decision | Mapped category |
| --- | --- |
| auto_accept | auto_accept |
| auto_failure_tag | auto_accept |
| send_to_review | send_to_review |
| novel_failure_review | send_to_review |
| discard | discard |

| Human action | Mapped category |
| --- | --- |
| approved | auto_accept |
| modified | send_to_review |
| discarded | discard |

---

## F. OOD Baseline Comparison

The OOD baseline flags events whose `model_signals.clip_confidence` falls below the cohort mean, routing flagged events to `send_to_review` and the rest to `auto_accept`.  It has no quality gate, duplication check, or tag-trust stage.

### OOD Threshold

| Metric | Value |
| --- | --- |
| Events analysed | 100 |
| Events with model_signals | 100 |
| OOD threshold (mean clip_confidence) | 0.7002 |
| Events flagged as OOD | 40 |
| Flag rate | 0.4000 |

### Routing Comparison

| Decision | OOD baseline | Agent (normalised) |
| --- | --- | --- |
| auto_accept | 60 | 2 |
| send_to_review | 40 | 93 |
| discard | 0 | 5 |

### Agreement Metrics

| Metric | Value |
| --- | --- |
| Agreement rate | 0.4000 |
| Cohen's kappa | 0.0260 |
| Kappa interpretation | slight |
| p_observed | 0.4000 |
| p_expected | 0.3840 |

### OOD × Agent Contingency Table
Rows = OOD baseline decision, Columns = agent decision (normalised).

| OOD \ Agent | auto_accept | send_to_review | discard |
| --- | --- | --- | --- |
| auto_accept | 2 | 55 | 3 |
| send_to_review | 0 | 38 | 2 |
| discard | 0 | 0 | 0 |

> The OOD baseline flags ~50% of events by construction (threshold = cohort mean). Low kappa vs the agent indicates the agent's additional stages (quality gate, duplication check, tag-trust) contribute routing signal beyond raw CLIP confidence alone.

---

## G. Failure Mode Coverage Analysis

Taxonomy size: **8 tags**.  Events with at least one failure tag: **20 / 100 (20.0%)**.  Absent tags: **6**.

### Per-Tag Frequency

| Tag | Count | Fraction of events | Present |
| --- | --- | --- | --- |
| ZERO_SHOT_CONFUSION | 0 | 0.0% | **NO** |
| BOUNDARY_AMBIGUITY | 0 | 0.0% | **NO** |
| FINE_GRAINED_CONFUSION | 20 | 20.0% | yes |
| OCCLUSION_FAILURE | 0 | 0.0% | **NO** |
| SCALE_MISMATCH | 0 | 0.0% | **NO** |
| LOW_TEXTURE_REGION | 20 | 20.0% | yes |
| LIGHTING_EXTREME | 0 | 0.0% | **NO** |
| CROWDING_FAILURE | 0 | 0.0% | **NO** |

### Absent Tags

The following 6 tag(s) have zero occurrences in this batch:

- `ZERO_SHOT_CONFUSION`
- `BOUNDARY_AMBIGUITY`
- `OCCLUSION_FAILURE`
- `SCALE_MISMATCH`
- `LIGHTING_EXTREME`
- `CROWDING_FAILURE`

### Always-Co-Occurring Pairs

These tag pairs are never seen independently — one implies the other in every tagged event.  Per-tag signal analysis is infeasible without events where the tags appear separately.

| Tag A | Tag B | Co-occurrence count |
| --- | --- | --- |
| FINE_GRAINED_CONFUSION | LOW_TEXTURE_REGION | 20 |

> These two tags appear together in all 20 tagged event(s) and are never seen independently. They cannot be evaluated as separate failure signals in this dataset.

### Combination Distribution

| Tags | Count | Fraction |
| --- | --- | --- |
| FINE_GRAINED_CONFUSION, LOW_TEXTURE_REGION | 20 | 0.2000 |

Unique tag combinations (excluding empty): **1**  
Maximum possible combinations from 8 tags: **255**

> 6 of 8 taxonomy tags are absent from this batch. 1 tag pair(s) always co-occur, making per-tag signal analysis infeasible without larger or more diverse failure data. 

---

## H. Signal Discrimination Analysis

Mann-Whitney U test for each of the 21 `model_signals` fields, comparing **novel_failure_review** (n=86) vs all other routing outcomes combined (n=14).  Bonferroni-corrected α = 0.00238 (4 signal(s) significant).

> **Power caveat.** Class imbalance: failure group n=86, non-failure group n=14. Bonferroni-corrected α = 0.05/21 ≈ 0.00238. Approximate minimum detectable |r_rb| at 80% power under these conditions is ≈ 0.67 (large effect). Signals with medium effect sizes (|r_rb| 0.30–0.60) are likely real but will not reach corrected significance at n₂=14. Results should be interpreted alongside effect size, not p-value alone.

### Results Ranked by Effect Size

Rank-biserial r: +1 = failure group always higher, −1 = always lower.  Significance column uses Bonferroni-corrected p < 0.05.

| Signal | r_rb | Effect size | Direction | p (raw) | p (corrected) | Significant |
| --- | --- | --- | --- | --- | --- | --- |
| clip_neighbourhood_purity | -1.0000 | large | lower_in_failure | 0.00000 | 0.00000 | **YES** |
| scene_consistency_score | -1.0000 | large | lower_in_failure | 0.00000 | 0.00000 | **YES** |
| spatial_semantic_consistency | -1.0000 | large | lower_in_failure | 0.00000 | 0.00000 | **YES** |
| spatial_semantic_inconsistent | 1.0000 | large | higher_in_failure | 0.00000 | 0.00000 | **YES** |
| sam_prompt_sensitivity | -0.2885 | small | lower_in_failure | 0.39110 | 1.00000 | no |
| clip_entropy | -0.2010 | small | lower_in_failure | 0.23130 | 1.00000 | no |
| clip_margin | 0.1977 | small | higher_in_failure | 0.23913 | 1.00000 | no |
| sam_stability_score | -0.1960 | small | lower_in_failure | 0.24312 | 1.00000 | no |
| clip_confidence | 0.1761 | small | higher_in_failure | 0.29463 | 1.00000 | no |
| clip_retrieval_instability | 0.1731 | small | higher_in_failure | 0.60361 | 1.00000 | no |
| coverage_detection_consistency | -0.0963 | negligible | lower_in_failure | 0.56787 | 1.00000 | no |
| sam_iou_score | -0.0963 | negligible | lower_in_failure | 0.56787 | 1.00000 | no |
| sam_fragmentation_index | 0.0640 | negligible | higher_in_failure | 0.69581 | 1.00000 | no |
| zero_shot_fail | -0.0615 | negligible | lower_in_failure | 0.46450 | 1.00000 | no |
| clip_margin_fail | 0.0581 | negligible | higher_in_failure | 0.36397 | 1.00000 | no |
| clip_entropy_fail | -0.0316 | negligible | lower_in_failure | 0.82148 | 1.00000 | no |
| sam_boundary_ambiguity | -0.0133 | negligible | no_difference | 0.94061 | 1.00000 | no |
| coverage_detection_inconsistent | 0.0000 | negligible | no_difference | 1.00000 | 1.00000 | no |
| low_detection_confidence | 0.0000 | negligible | no_difference | 1.00000 | 1.00000 | no |
| no_mask_fail | 0.0000 | negligible | no_difference | 1.00000 | 1.00000 | no |
| structure_embedding_inconsistent | 0.0000 | negligible | no_difference | 1.00000 | 1.00000 | no |

### Per-Signal Summary Statistics

| Signal | Failure mean | Failure std | Non-failure mean | Non-failure std |
| --- | --- | --- | --- | --- |
| clip_confidence | 0.7099 | 0.2748 | 0.6407 | 0.2597 |
| clip_entropy | 1.6427 | 1.4599 | 1.9908 | 1.3292 |
| clip_margin | 0.6111 | 0.3508 | 0.5044 | 0.3389 |
| clip_neighbourhood_purity | 0.2296 | 0.0871 | 0.4358 | 0.0271 |
| clip_retrieval_instability | 0.2284 | 0.0999 | 0.1990 | 0.0769 |
| coverage_detection_consistency | 0.9352 | 0.0654 | 0.9446 | 0.0626 |
| sam_boundary_ambiguity | 0.1060 | 0.0624 | 0.1231 | 0.0961 |
| sam_fragmentation_index | 0.5886 | 0.3391 | 0.5179 | 0.2694 |
| sam_iou_score | 0.9352 | 0.0654 | 0.9446 | 0.0626 |
| sam_prompt_sensitivity | 0.9405 | 0.0283 | 0.9568 | 0.0092 |
| sam_stability_score | 0.0854 | 0.0496 | 0.1044 | 0.0612 |
| scene_consistency_score | 0.6667 | 0.0000 | 1.0000 | 0.0000 |
| spatial_semantic_consistency | 0.2296 | 0.0871 | 0.4358 | 0.0271 |
| clip_entropy_fail | 0.3256 | 0.4686 | 0.3571 | 0.4792 |
| clip_margin_fail | 0.0581 | 0.2340 | 0.0000 | 0.0000 |
| coverage_detection_inconsistent | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| low_detection_confidence | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| no_mask_fail | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| spatial_semantic_inconsistent | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| structure_embedding_inconsistent | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| zero_shot_fail | 0.0814 | 0.2734 | 0.1429 | 0.3499 |

### Significantly Discriminating Signals

The following 4 signal(s) pass Bonferroni correction:

- **`clip_neighbourhood_purity`** — r_rb = -1.0, p_corrected = 0.00000, direction: lower_in_failure
- **`scene_consistency_score`** — r_rb = -1.0, p_corrected = 0.00000, direction: lower_in_failure
- **`spatial_semantic_consistency`** — r_rb = -1.0, p_corrected = 0.00000, direction: lower_in_failure
- **`spatial_semantic_inconsistent`** — r_rb = 1.0, p_corrected = 0.00000, direction: higher_in_failure

> 4 of 21 signals pass Bonferroni-corrected significance (α=0.05, per-test threshold p<0.00238). 2 additional signal(s) show |r_rb| ≥ 0.20 but do not reach corrected significance — likely real effects masked by the n₂=14 non-failure group size.

---

## I. Confidence Calibration Analysis

> **FLAG [DEGENERATE]** 87.0% of events share confidence = 0.0000. The confidence formula collapses to a constant for the dominant routing class (novel_failure_review), making it insensitive to input difficulty within that group. The formula is not functioning as a graded measure of certainty.

### Overall Confidence Statistics

| Metric | Value |
| --- | --- |
| n events with confidence | 100 |
| n missing confidence | 0 |
| Mean | 0.0763 |
| Std | 0.2085 |
| Variance | 0.0435 |
| Min | 0.0000 |
| p25 | 0.0000 |
| Median | 0.0000 |
| p75 | 0.0000 |
| Max | 0.8599 |
| Dominant value | 0.0000 |
| Dominant value fraction | 0.8700 |

### Confidence Statistics by Routing Decision

| Decision | n | Mean | Std | Min | Median | Max |
| --- | --- | --- | --- | --- | --- | --- |
| auto_accept | 2 | 0.8037 | 0.0561 | 0.7476 | 0.8037 | 0.8599 |
| discard | 5 | 0.3856 | 0.2506 | 0.0000 | 0.4554 | 0.6463 |
| novel_failure_review | 86 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| send_to_review | 7 | 0.5848 | 0.1596 | 0.2000 | 0.6422 | 0.7118 |

### Calibration Table

Overall failure routing rate (base rate): **86.0%**

| Bin | n events | n failure-routed | Failure rate |
| --- | --- | --- | --- |
| [0.0, 0.1) | 87 | 86 | 98.9% |
| [0.1, 0.2) | 0 | 0 | — |
| [0.2, 0.3) | 2 | 0 | 0.0% |
| [0.3, 0.4) | 0 | 0 | — |
| [0.4, 0.5) | 1 | 0 | 0.0% |
| [0.5, 0.6) | 0 | 0 | — |
| [0.6, 0.7) | 7 | 0 | 0.0% |
| [0.7, 0.8) | 2 | 0 | 0.0% |
| [0.8, 0.9) | 1 | 0 | 0.0% |
| [0.9, 1.0] | 0 | 0 | — |

> **Bin method note:** Equal-width bins (width = 0.10) are used instead of quantile-based deciles because 87% of events share a single confidence value (0.0000), causing p10–p80 to all collapse to 0.0000. Quantile deciles would place 87 events in one bin and distribute the remaining 13 unevenly across nine bins, making the plot uninterpretable.

Calibration plot: `evaluation_output/plots/confidence_calibration.png`

> Variance flag: degenerate. 87.0% of events share confidence = 0.0000. The confidence formula collapses to a constant for the dominant routing class (novel_failure_review), making it insensitive to input difficulty within that group. The formula is not functioning as a graded measure of certainty. 4 of 10 calibration bins are empty due to the concentration of 87 events at confidence = 0.0000. A well-calibrated confidence score should show declining failure_rate as confidence increases; the current distribution does not permit this assessment for the dominant routing class.

---

## J. Failure Tag Signal Traceability

Groups: tagged (n=20) vs untagged (n=80).  Bonferroni-corrected α = 0.00238.

### Pipeline Finding: Tag Collinearity

> **FINDING — NOT A LIMITATION.**  FINE_GRAINED_CONFUSION and LOW_TEXTURE_REGION always co-occur: 20 event(s) carry both tags, 0 carry FINE_GRAINED_CONFUSION alone, 0 carry LOW_TEXTURE_REGION alone. This is a finding about the tagger, not a data quality issue: the tag-assignment logic treats both failure modes as a single joint pattern. Per-tag signal traceability is therefore architecturally impossible on this dataset. All analyses below compare the joint-pattern group (both tags present) against the untagged group.

| Tag combination | Count |
| --- | --- |
| Both FINE_GRAINED_CONFUSION + LOW_TEXTURE_REGION | 20 |
| FINE_GRAINED_CONFUSION only | 0 |
| LOW_TEXTURE_REGION only | 0 |
| Neither (untagged) | 80 |

> Tagged group n=20, untagged group n=80. Bonferroni-corrected α = 0.05/21 ≈ 0.00238. Approximate minimum detectable |r_rb| at 80% power under these conditions is ≈ 0.56 (medium-large effect). Signals with |r_rb| in the range 0.20–0.56 may be real but will not reach corrected significance at n₁=20, n₂=80.

### Hypothesis Assessment

Outcome codes: **confirmed** = significant + correct direction; **direction_only** = correct direction, not significant (power limited); **reversed** = direction opposite to hypothesis; **absent** = |r_rb| < 0.10.

#### FINE_GRAINED_CONFUSION

| Signal | Expected direction | Observed r_rb | Observed direction | p (corrected) | Outcome |
| --- | --- | --- | --- | --- | --- |
| clip_neighbourhood_purity | lower_in_tagged | -0.1375 | lower_in_tagged | 1.00000 | **direction_only** |
| clip_retrieval_instability | higher_in_tagged | 0.5556 | higher_in_tagged | 0.84665 | **direction_only** |

Summary: 0 confirmed, 2 direction-only (effect present, power limited), 0 reversed, 0 absent.

#### LOW_TEXTURE_REGION

| Signal | Expected direction | Observed r_rb | Observed direction | p (corrected) | Outcome |
| --- | --- | --- | --- | --- | --- |
| sam_fragmentation_index | higher_in_tagged | 0.1469 | higher_in_tagged | 1.00000 | **direction_only** |
| clip_confidence | lower_in_tagged | 0.0813 | higher_in_tagged | 1.00000 | **absent** |

Summary: 0 confirmed, 1 direction-only (effect present, power limited), 0 reversed, 1 absent.

### All Signals Ranked by Effect Size

| Rank | Signal | r_rb | Effect | Direction | p (raw) | p (corr) | Sig? | Hypothesis outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | clip_retrieval_instability | 0.5556 | large | higher_in_tagged | 0.04032 | 0.84665 | no | direction_only |
| 2 | sam_stability_score | 0.1950 | small | higher_in_tagged | 0.18025 | 1.00000 | no | not_hypothesised |
| 3 | scene_consistency_score | -0.1750 | small | lower_in_tagged | 0.04549 | 0.95531 | no | not_hypothesised |
| 4 | spatial_semantic_inconsistent | 0.1750 | small | higher_in_tagged | 0.04549 | 0.95531 | no | not_hypothesised |
| 5 | sam_fragmentation_index | 0.1469 | small | higher_in_tagged | 0.29635 | 1.00000 | no | direction_only |
| 6 | clip_neighbourhood_purity | -0.1375 | small | lower_in_tagged | 0.34538 | 1.00000 | no | direction_only |
| 7 | spatial_semantic_consistency | -0.1375 | small | lower_in_tagged | 0.34538 | 1.00000 | no | not_hypothesised |
| 8 | clip_entropy | -0.1312 | small | lower_in_tagged | 0.36785 | 1.00000 | no | not_hypothesised |
| 9 | zero_shot_fail | -0.1125 | small | lower_in_tagged | 0.11974 | 1.00000 | no | not_hypothesised |
| 10 | clip_entropy_fail | -0.1000 | small | lower_in_tagged | 0.40028 | 1.00000 | no | not_hypothesised |
| 11 | clip_confidence | 0.0813 | negligible | higher_in_tagged | 0.57834 | 1.00000 | no | absent |
| 12 | sam_boundary_ambiguity | 0.0775 | negligible | higher_in_tagged | 0.59614 | 1.00000 | no | not_hypothesised |
| 13 | coverage_detection_consistency | -0.0537 | negligible | lower_in_tagged | 0.71419 | 1.00000 | no | not_hypothesised |
| 14 | sam_iou_score | -0.0537 | negligible | lower_in_tagged | 0.71419 | 1.00000 | no | not_hypothesised |
| 15 | sam_prompt_sensitivity | 0.0417 | negligible | higher_in_tagged | 0.89956 | 1.00000 | no | not_hypothesised |
| 16 | clip_margin | 0.0312 | negligible | higher_in_tagged | 0.83279 | 1.00000 | no | not_hypothesised |
| 17 | clip_margin_fail | 0.0000 | negligible | no_difference | 1.00000 | 1.00000 | no | not_hypothesised |
| 18 | coverage_detection_inconsistent | 0.0000 | negligible | no_difference | 1.00000 | 1.00000 | no | not_hypothesised |
| 19 | low_detection_confidence | 0.0000 | negligible | no_difference | 1.00000 | 1.00000 | no | not_hypothesised |
| 20 | no_mask_fail | 0.0000 | negligible | no_difference | 1.00000 | 1.00000 | no | not_hypothesised |
| 21 | structure_embedding_inconsistent | 0.0000 | negligible | no_difference | 1.00000 | 1.00000 | no | not_hypothesised |

### Significantly Discriminating Signals

*No signals pass Bonferroni-corrected significance.*

> 0 of 21 signals pass Bonferroni-corrected significance (p_corrected < 0.05, per-test threshold p_raw < 0.00238). Because both tags always co-occur, these results reflect the joint FINE_GRAINED_CONFUSION + LOW_TEXTURE_REGION pattern, not either tag in isolation. 1 signal(s) show |r_rb| >= 0.20 but do not reach corrected significance — likely real effects masked by the n₁=20 tagged group size and strict Bonferroni threshold.

---

## K. COCO Retrieval Precision

> **FLAG [INDEX CONTAMINATION]** Self-match rate at P@1 = 100.0%: all top-1 retrieved neighbours are the same COCO image as the query. Raw P@1 measures identity retrieval, not semantic relevance. This occurs because the 100 query events were drawn from the same 1,000-image FAISS corpus, placing every query directly inside the index. Dedup precision (excluding same-coco_image_id neighbours) is the meaningful metric.

### Coverage

| Category | Count |
| --- | --- |
| Total events | 100 |
| Excluded — zero retrieved neighbours | 11 |
| Excluded — coco_image_id not in metadata | 7 |
| Excluded — no labelled detections (no dominant category) | 1 |
| **Included in precision computation** | 81 |

Dominant category method: *COCO label with the largest total bounding-box area (sum of w×h per label across all detections); detection confidence is unavailable (all None in this dataset)*

### Self-Match Analysis

| Metric | Value |
| --- | --- |
| Events with valid dominant category + neighbours | 81 |
| Self-match at rank 1 (top-1 coco_image_id == query) | 81 |
| Self-match rate at P@1 | 1.0000 |
| Contamination flag | **YES** |

### Raw Precision (including self-matches)

| k | Mean P@k | Std | n events | n perfect |
| --- | --- | --- | --- | --- |
| 1 | 1.0000 | 0.0000 | 81 | 81 |
| 3 | 0.7366 | 0.2758 | 81 | 38 |
| 5 | 0.7366 | 0.2758 | 81 | 38 |

### Deduplicated Precision (excluding same-coco_image_id neighbours)

| k | Mean P@k | Std | n events | n perfect |
| --- | --- | --- | --- | --- |
| 1 | 0.5802 | 0.4935 | 81 | 47 |
| 3 | 0.6049 | 0.4136 | 81 | 38 |
| 5 | 0.6049 | 0.4136 | 81 | 38 |

> Raw P@3 = Raw P@5 = 0.7366: all valid events have exactly 3 retrieved neighbours, so the top-3 and top-5 subsets are identical.
> Dedup P@3 = Dedup P@5 = 0.6049: after removing the self-matching neighbour (always rank 1), at most 2 non-self neighbours remain per event, making the top-3 and top-5 dedup subsets identical.

> 81 events included in precision computation (11 excluded for zero neighbours, 7 for missing metadata, 1 for no labelled detections). Self-match rate at P@1 = 100.0%: all top-1 retrieved neighbours are the same COCO image as the query. Raw P@1 measures identity retrieval, not semantic relevance. This occurs because the 100 query events were drawn from the same 1,000-image FAISS corpus, placing every query directly inside the index. Dedup precision (excluding same-coco_image_id neighbours) is the meaningful metric. Dedup P@1 = 0.5802 (47/81 events retrieve a category-matching image as their nearest non-self neighbour).

---

## Limitations

1. **Tag-mode pipeline run.** The current `events.json` was produced by `pipeline.py --mode tag`, which populates scene-tagging fields but leaves `model_signals`, `cross_model_disagreement`, and `failure_diagnosis` empty. Layers A (signal summaries, severity distribution) and E (kappa) are therefore operating on partial data. Re-run with `--mode audit` to populate failure-path fields.

2. **Vocabulary mismatch.** The existing schema harness flags 97 events as invalid because `tag_proposal.proposed_tags` contains scene-tagging vocabulary (`CROWDED_SCENE`, `OUTDOOR_SCENE`, etc.) while the current `CONTROLLED_VOCABULARY` expects failure-mode tags only. This reflects a pipeline version change, not a logic error.

3. **No human labels yet.** `review_actions.json` does not exist at the project root. Cohen's kappa (Layer E) returns `kappa=null` until reviewers submit decisions through the dashboard.

4. **Learning curve is a simulation.** See the prominent disclaimer in Section D above. The flat slope on this dataset is the expected result and does not indicate a problem with the metric implementation.

5. **Quality gate fires on all events.** All 100 events in the current dataset have `image_width=0, image_height=0` because feature extraction did not populate dimension metadata from the COCO pickle. This causes the quality gate to discard every event and suppresses workload-reduction statistics. Re-running `pipeline_to_dashboard.py` after verifying that `image_metadata.pkl` is populated should resolve this.

6. **Evidence grounding violations (171 errors) are expected data-scope artefacts.** The sanity checker correctly flags `tag_proposal.evidence_event_ids` entries that do not appear in the current 100-event batch. These IDs reference images from the full 1,000-image FAISS index used at retrieval time. No pipeline fix is required; the check would pass if the full FAISS corpus were included in `events.json`.
