# Evaluation Report
---
## 1. Probe Quality
| Layer | Probe Acc | ±Std | Baseline Acc | ±Std | Δ above baseline |
|------:|----------:|-----:|-------------:|-----:|-----------------:|
| 0 | 0.527 | 0.035 | 0.503 | 0.033 | +0.024 |
| 1 | 0.581 | 0.015 | 0.481 | 0.027 | +0.100 |
| 2 | 0.597 | 0.023 | 0.498 | 0.018 | +0.099 |
| 3 | 0.573 | 0.009 | 0.512 | 0.030 | +0.061 |
| 4 | 0.579 | 0.024 | 0.518 | 0.032 | +0.061 |
| 5 | 0.577 | 0.035 | 0.529 | 0.039 | +0.048 |
| 6 | 0.582 | 0.050 | 0.505 | 0.032 | +0.076 |
| 7 | 0.588 | 0.019 | 0.525 | 0.023 | +0.063 |
| 8 | 0.605 | 0.037 | 0.491 | 0.045 | +0.114 |
| 9 | 0.629 | 0.028 | 0.496 | 0.024 | +0.133 |
| 10 | 0.648 | 0.047 | 0.491 | 0.035 | +0.158 |
| 11 | 0.672 | 0.038 | 0.480 | 0.047 | +0.192 |

**Failure layer by geometry type:**

| Type | n | Mean layer | Std |
|------|---|-----------|-----|
| OOD | 150 | 8.41 | 3.05 |
| BOUNDARY | 320 | 7.59 | 4.03 |
| AMBIGUOUS | 0 | — | — |

**Console output:**

```
=== PROBE QUALITY EVALUATION ===
 Layer   Probe Acc     ±Std   Baseline Acc     ±Std   Δ above baseline
------------------------------------------------------------------------
     0       0.527    0.035          0.503    0.033             +0.024
     1       0.581    0.015          0.481    0.027             +0.100
     2       0.597    0.023          0.498    0.018             +0.099
     3       0.573    0.009          0.512    0.030             +0.061
     4       0.579    0.024          0.518    0.032             +0.061
     5       0.577    0.035          0.529    0.039             +0.048
     6       0.582    0.050          0.505    0.031             +0.076
     7       0.588    0.019          0.525    0.023             +0.063
     8       0.605    0.037          0.491    0.045             +0.114
     9       0.629    0.028          0.496    0.024             +0.133
    10       0.648    0.047          0.491    0.035             +0.157
    11       0.672    0.038          0.480    0.047             +0.192
         OOD failures (n= 150): mean failure_layer = 8.41 ± 3.05    median = 10.0
    BOUNDARY failures (n= 320): mean failure_layer = 7.59 ± 4.03    median = 10.0
Mann-Whitney U (OOD vs BOUNDARY failure_layer): U=25254.0, p=0.3456
  → No statistically significant difference (p≥0.05)
```


---
## 2. Geometry Evaluation
| Signal | OOD | BOUNDARY | AMBIGUOUS |
|--------|-----|----------|----------|
| Neighbourhood Purity | 0.029 ± 0.027 | 0.050 ± 0.037 | — |
| Mean Neighbour Distance | 0.397 ± 0.042 | 0.267 ± 0.048 | — |
| CLIP Confidence | 0.399 ± 0.249 | 0.370 ± 0.226 | — |
| CLIP Entropy | 3.742 ± 1.524 | 3.731 ± 1.342 | — |

**Statistical separation (OOD vs BOUNDARY, Mann-Whitney U):**

| Signal | p-value | Significant? |
|--------|--------:|-------------:|
| Neighbourhood Purity | 0.0000 | YES |
| Mean Neighbour Distance | 0.0000 | YES |
| CLIP Confidence | 0.3488 | no |
| CLIP Entropy | 0.6205 | no |

**Console output:**

```
589 failures out of 1000 total records.
=== GEOMETRY SIGNAL PROFILES (failures only) ===
Signal                        OOD (n=154)             BOUNDARY (n=435)        AMBIGUOUS (n=0)         
------------------------------------------------------------------------------------------------------
neighbourhood_purity          0.029 ± 0.027           0.050 ± 0.037           —                       
mean_neighbour_distance       0.397 ± 0.042           0.267 ± 0.048           —                       
local_density                 2.547 ± 0.242           3.871 ± 0.721           —                       
clip_confidence               0.399 ± 0.249           0.370 ± 0.226           —                       
clip_entropy                  3.742 ± 1.524           3.731 ± 1.342           —                       
Key findings:
  • OOD has higher mean_neighbour_distance (0.397 vs 0.267)
  • BOUNDARY has lower neighbourhood_purity (0.050 vs 0.029)
=== STATISTICAL SEPARATION: OOD vs BOUNDARY ===
Signal                             U-stat    p-value   Significant?
------------------------------------------------------------------
neighbourhood_purity              19011.5     0.0000   yes (p<0.05)
mean_neighbour_distance           66990.0     0.0000   yes (p<0.05)
clip_confidence                   35196.0     0.3488             no
clip_entropy                      34394.0     0.6205             no
=== CLASS DISTRIBUTION BY FAILURE TYPE (top 10) ===
  OOD (154 failures):
    shovel                       5
    pineapple                    4
    class 3291819                4
    tobacco shop                 4
    class 7697537                4
    chocolate sauce              3
    class 3355925                3
    teddy bear                   3
    streetcar                    3
    class 3444034                3
  BOUNDARY (435 failures):
    class 7734744               16
    class 2356798               15
    lobster                     15
    class 2346627               13
    flatworm                    12
    pelican                     11
    horseshoe crab               9
    class 2445715                9
    heron                        8
    lizard                       8
Classes appearing in both OOD and BOUNDARY: 57 (35.4% of union)
Exclusively OOD: 25 classes
Exclusively BOUNDARY: 79 classes
```


---
## 3. Failure Mode Distribution
- **Total images**: 1000
- **Failures**: 589 (58.9%)
- **Successes**: 411

| Metric | All images | Failures only | Successes only |
|--------|-----------|---------------|----------------|
| Mean CLIP confidence | 0.424 ± 0.240 | 0.378 ± 0.233 | 0.491 ± 0.236 |
| Mean CLIP entropy | 3.361 ± 1.430 | 3.734 ± 1.391 | 2.826 ± 1.311 |
| Mean neighbourhood purity | 0.056 ± 0.045 | 0.044 ± 0.036 | 0.073 ± 0.051 |
| % OOD failures | — | 26.1% | — |
| % BOUNDARY failures | — | 73.9% | — |
| Most common failure class | — | class 7734744 (n=17) | — |
| Least common failure class | — | class 2317335 (n=1) | — |

**Console output:**

```
=== FAILURE MODE DISTRIBUTION ANALYSIS ===
Dataset: 1000 images  |  589 failures (58.9%)  |  411 successes
Metric                          All images                Failures only             Successes only            
--------------------------------------------------------------------------------------------------------------
Mean CLIP confidence            0.424 ± 0.240             0.378 ± 0.233             0.491 ± 0.236             
Mean CLIP entropy               3.361 ± 1.430             3.734 ± 1.391             2.826 ± 1.311             
Mean neighbourhood purity       0.056 ± 0.045             0.044 ± 0.036             0.073 ± 0.051             
% OOD failures                  —                         26.1%                     —                         
% BOUNDARY failures             —                         73.9%                     —                         
% AMBIGUOUS failures            —                         0.0%                      —                         
Most common failure class       —                         class 7734744 (n=17)      —                         
Least common failure class      —                         class 2317335 (n=1)       —                         
  CLIP correctly shows low confidence on failures (mean = 0.378). Calibration appears adequate.
  Confidence gap (success − failure): +0.113
Top 10 failure classes:
  class 7734744               17
  class 2356798               15
  lobster                     15
  class 2346627               13
  flatworm                    12
  pelican                     11
  horseshoe crab               9
  class 2445715                9
  pineapple                    8
  grasshopper                  8
```


---
## 4. Threshold Sensitivity
**OOD threshold sweep (BOUNDARY fixed at 0.30):**

| OOD threshold | % OOD | % BOUNDARY | % AMBIGUOUS |
|:-------------:|------:|-----------:|------------:|
| 0.30 | 48.9% | 51.1% | 0.0% |
| 0.35 ◄ | 26.1% | 73.9% | 0.0% |
| 0.40 | 9.3% | 90.7% | 0.0% |
| 0.45 | 3.7% | 96.3% | 0.0% |
| 0.50 | 0.8% | 99.2% | 0.0% |
| 0.55 | 0.0% | 100.0% | 0.0% |
| 0.60 | 0.0% | 100.0% | 0.0% |
| 0.65 | 0.0% | 100.0% | 0.0% |
| 0.70 | 0.0% | 100.0% | 0.0% |

**BOUNDARY threshold sweep (OOD fixed at 0.35):**

| BD threshold | Purity cutoff | % OOD | % BOUNDARY | % AMBIGUOUS |
|:------------:|:-------------:|------:|-----------:|------------:|
| 0.10 | 0.90 | 26.1% | 73.9% | 0.0% |
| 0.15 | 0.85 | 26.1% | 73.9% | 0.0% |
| 0.20 | 0.80 | 26.1% | 73.9% | 0.0% |
| 0.25 | 0.75 | 26.1% | 73.9% | 0.0% |
| 0.30 ◄ | 0.70 | 26.1% | 73.9% | 0.0% |
| 0.35 | 0.65 | 26.1% | 73.9% | 0.0% |
| 0.40 | 0.60 | 26.1% | 73.9% | 0.0% |
| 0.45 | 0.55 | 26.1% | 73.9% | 0.0% |
| 0.50 | 0.50 | 26.1% | 73.9% | 0.0% |

**Console output:**

```
589 failures with geometry signals.
Current thresholds from config: OOD=0.35, BOUNDARY=0.3
=== OOD THRESHOLD SENSITIVITY (BOUNDARY threshold fixed at 0.30) ===
  OOD threshold    % OOD   % BOUNDARY   % AMBIGUOUS   n OOD  n BOUNDARY
----------------------------------------------------------------------
          0.300    48.9%        51.1%          0.0%     288         301
          0.350    26.1%        73.9%          0.0%     154         435 <- current
          0.400     9.3%        90.7%          0.0%      55         534
          0.450     3.7%        96.3%          0.0%      22         567
          0.500     0.8%        99.2%          0.0%       5         584
          0.550     0.0%       100.0%          0.0%       0         589
          0.600     0.0%       100.0%          0.0%       0         589
          0.650     0.0%       100.0%          0.0%       0         589
          0.700     0.0%       100.0%          0.0%       0         589
=== BOUNDARY PURITY THRESHOLD SENSITIVITY (OOD threshold fixed at 0.35) ===
  BD threshold  Purity cutoff    % OOD   % BOUNDARY   % AMBIGUOUS
---------------------------------------------------------------
         0.100          0.900    26.1%        73.9%          0.0%
         0.150          0.850    26.1%        73.9%          0.0%
         0.200          0.800    26.1%        73.9%          0.0%
         0.250          0.750    26.1%        73.9%          0.0%
         0.300          0.700    26.1%        73.9%          0.0% <- current
         0.350          0.650    26.1%        73.9%          0.0%
         0.400          0.600    26.1%        73.9%          0.0%
         0.450          0.550    26.1%        73.9%          0.0%
         0.500          0.500    26.1%        73.9%          0.0%
OOD % range across sweep: 0.0% — 48.9% (at threshold 0.30: 48.9%, at 0.70: 0.0%)
  → HIGH sensitivity: the OOD/BOUNDARY split changes substantially across the range.
    Threshold choice significantly affects downstream remediation recommendations.
```


---
## 5. Agent Pipeline Evaluation
**Layer A — Descriptive:** 1000 records, 58.9% failure candidates.

| Decision | Count | % |
|---------|------:|---:|
| send_to_review | 416 | 41.6% |
| null | 411 | 41.1% |
| auto_failure_tag | 172 | 17.2% |
| novel_failure_review | 1 | 0.1% |

**Failure diagnosis severity** (n=589, failures only): mean=0.5696, median=0.6089, min=0.0519, max=0.9545. High (≥0.7): 155, Medium (0.4–0.7): 330, Low (<0.4): 104.

**Failure layer distribution** (failures only):

| Layer | Count |
|------:|------:|
| 0 | 44 |
| 2 | 37 |
| 4 | 27 |
| 6 | 42 |
| 8 | 60 |
| 10 | 84 |
| 11 | 176 |
| None (inconclusive) | 119 |

**Signal missingness** (all records):

| Signal | Present | Missing | Present rate |
|--------|--------:|--------:|-------------:|
| clip_confidence | 1000 | 0 | 100% |
| clip_entropy | 1000 | 0 | 100% |
| clip_neighbourhood_purity | 1000 | 0 | 100% |
| clip_margin | 1000 | 0 | 100% |
| failure_layer | 470 | 530 | 47% |
| mean_neighbour_distance | 589 | 411 | 59% |
| neighbourhood_purity | 589 | 411 | 59% |
| local_density | 589 | 411 | 59% |

**Failure rate by class** (sorted by failure rate, top 10):

| Class | Total | Failures | Failure rate |
|-------|------:|---------:|-------------:|
| class 7734744 | 17 | 17 | 100% |
| class 2356798 | 15 | 15 | 100% |
| lobster | 15 | 15 | 100% |
| class 2346627 | 13 | 13 | 100% |
| horseshoe crab | 9 | 9 | 100% |
| class 2445715 | 9 | 9 | 100% |
| pineapple | 8 | 8 | 100% |
| class 3291819 | 8 | 8 | 100% |
| class 2325366 | 8 | 8 | 100% |
| class 2281787 | 7 | 7 | 100% |

**Layer C — Routing Baseline:** Agent workload reduction=17.2%, baseline=57.2%, delta=-0.400. Routing kappa=0.2683 (fair).

**Layer F — OOD Baseline:** Threshold=0.4243, flag rate=59.0%. OOD vs agent kappa=-0.0432 (less than chance).

**Layer G — Failure Tag Coverage:** 589/589 failure candidates tagged.

| Tag | Count | % | Assignment |
|-----|------:|--:|------------|
| OOD_FAILURE | 154 | 26.2% | rule_based |
| BOUNDARY_FAILURE | 435 | 73.9% | rule_based |
| ZERO_SHOT_CONFUSION | 221 | 37.5% | rule_based |
| FINE_GRAINED_CONFUSION | 154 | 26.2% | rule_based |
| SCALE_MISMATCH | 0 | 0.0% | llm_only |
| LOW_TEXTURE_REGION | 0 | 0.0% | llm_only |
| LIGHTING_EXTREME | 0 | 0.0% | llm_only |

Absent tags: SCALE_MISMATCH, LOW_TEXTURE_REGION, LIGHTING_EXTREME

Always co-occurring pairs: (OOD_FAILURE + FINE_GRAINED_CONFUSION)

**Geometry types (interpretability):**

| Type | Count | % |
|------|------:|--:|
| OOD | 154 | 26.2% |
| BOUNDARY | 435 | 73.9% |
| AMBIGUOUS | 0 | 0.0% |

**LLM faithfulness:** 0/589 failure records overridden (0.0% override rate).

**Layer H — Signal Discrimination:** 0/8 signals significant.

| Signal | |r_rb| | Effect | Significant? |
|--------|------:|--------|-------------:|
| clip_entropy | 0.726 | large | no |
| clip_margin | 0.469 | medium | no |
| clip_confidence | 0.377 | medium | no |
| mean_neighbour_distance | 0.354 | medium | no |
| local_density | 0.354 | medium | no |

**Layer I — Calibration:** Variance flag=low_variance, dominant value fraction=0.5%.

**Layer J — Tag Signal Traceability:** Tag-level: 4 confirmed, 0 direction-only. Geo-level: 0 confirmed, 0 direction-only. LLM-only tags (no testable hypothesis): LIGHTING_EXTREME, LOW_TEXTURE_REGION, SCALE_MISMATCH.

**Layer K — Retrieval Quality:** 589 records with retrieval data. Mean max_similarity=0.7331.

**Layer B — Sanity:** PASS — 0 errors, 0 warnings.

**Layer E — Human-Agent Kappa:** no_labels — No review actions loaded. Populate review_actions.json via the dashboard, then re-run with --reviews review_actions.json.


**Console output:**

```
====================================
  Layer A — Descriptive Statistics
====================================
===========================
  Layer B — Sanity Checks
===========================
  Sanity: PASS (0 errors, 0 warnings)
==============================
  Layer C — Routing Baseline
==============================
  Workload reduction — agent: 17.2%, baseline: 57.2%, delta: -0.400
  Routing kappa: 0.2683 (fair)
========================================
  Layer D — Learning Curve (simulated)
========================================
  Retrieval slope: None (flat)
===============================
  Layer E — Human-Agent Kappa
===============================
  Status: no_labels | kappa=None | n_paired=0
==========================
  Layer F — OOD Baseline
==========================
  OOD threshold: 0.4243 | flag rate: 59.0%
  OOD vs agent kappa: -0.0432 (less than chance)
==================================
  Layer G — Failure Tag Coverage
==================================
  Tagged: 589/589 failure candidates
  OOD_FAILURE: 154 (26.2%)
  BOUNDARY_FAILURE: 435 (73.9%)
  ZERO_SHOT_CONFUSION: 221 (37.5%)
  FINE_GRAINED_CONFUSION: 154 (26.2%)
  SCALE_MISMATCH: 0 (0.0%) (llm-only)
  LOW_TEXTURE_REGION: 0 (0.0%) (llm-only)
  LIGHTING_EXTREME: 0 (0.0%) (llm-only)
  Absent: ['SCALE_MISMATCH', 'LOW_TEXTURE_REGION', 'LIGHTING_EXTREME']
  Always co-occurring pairs: [('OOD_FAILURE', 'FINE_GRAINED_CONFUSION')]
===================================
  Layer H — Signal Discrimination
===================================
  Significant signals: 0/8
  Top signal: clip_entropy (r=-0.7257, large)
====================================
  Layer I — Confidence Calibration
====================================
  Variance flag: low_variance (dominant=0.5%)
=====================================
  Layer J — Tag Signal Traceability
=====================================
  Tag-level: 4 confirmed, 0 direction-only, 1 reversed, 0 absent
  Geo-level: 0 confirmed, 0 direction-only, 2 reversed, 2 absent
  LLM-only tags (no testable hypothesis): ['LIGHTING_EXTREME', 'LOW_TEXTURE_REGION', 'SCALE_MISMATCH']
===============================
  Layer K — Retrieval Quality
===============================
  Records with retrieval data: 589/1000
  Mean max_similarity: 0.7331
[Agent Eval] All layers complete. Outputs in 'evaluation_outputs/'
```


---
## 6. Performance Evaluation
_performance_eval_results.json not found. Run `python -m evaluation.performance_eval` to generate._

---
## Figures

![Layer-wise probe accuracy vs random Gaussian baseline](plots/probe_accuracy_curve.png)

*Layer-wise probe accuracy vs random Gaussian baseline*

![Failure layer distribution by geometry type](plots/failure_layer_by_type.png)

*Failure layer distribution by geometry type*

![Signal distributions by geometry type](plots/geometry_signal_profiles.png)

*Signal distributions by geometry type*

![Class distribution: OOD vs BOUNDARY failures](plots/geometry_class_distribution.png)

*Class distribution: OOD vs BOUNDARY failures*

![CLIP confidence and entropy: failures vs successes](plots/distribution_confidence_entropy.png)

*CLIP confidence and entropy: failures vs successes*

![Most common failure classes](plots/distribution_failure_classes.png)

*Most common failure classes*

![OOD threshold sensitivity sweep](plots/sensitivity_ood_threshold.png)

*OOD threshold sensitivity sweep*

![BOUNDARY threshold sensitivity sweep](plots/sensitivity_boundary_threshold.png)

*BOUNDARY threshold sensitivity sweep*

![2D sensitivity heatmap (both thresholds)](plots/sensitivity_2d_heatmap.png)

*2D sensitivity heatmap (both thresholds)*

