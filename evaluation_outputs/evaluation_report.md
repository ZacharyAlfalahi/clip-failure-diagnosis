# Evaluation Report
---
## 1. Probe Quality
| Layer | Probe Acc | ±Std | Baseline Acc | ±Std | Δ above baseline |
|------:|----------:|-----:|-------------:|-----:|-----------------:|
| 0 | 0.549 | 0.024 | 0.490 | 0.016 | +0.059 |
| 1 | 0.552 | 0.031 | 0.502 | 0.028 | +0.051 |
| 2 | 0.575 | 0.018 | 0.512 | 0.035 | +0.063 |
| 3 | 0.592 | 0.027 | 0.531 | 0.037 | +0.061 |
| 4 | 0.570 | 0.032 | 0.486 | 0.023 | +0.084 |
| 5 | 0.569 | 0.027 | 0.520 | 0.036 | +0.049 |
| 6 | 0.586 | 0.029 | 0.534 | 0.025 | +0.052 |
| 7 | 0.584 | 0.024 | 0.516 | 0.024 | +0.067 |
| 8 | 0.594 | 0.032 | 0.506 | 0.027 | +0.088 |
| 9 | 0.615 | 0.019 | 0.529 | 0.007 | +0.086 |
| 10 | 0.643 | 0.024 | 0.494 | 0.023 | +0.149 |
| 11 | 0.655 | 0.039 | 0.487 | 0.037 | +0.168 |

**Failure layer by geometry type:**

| Type | n | Mean layer | Std |
|------|---|-----------|-----|
| OOD | 22 | 7.73 | 3.80 |
| BOUNDARY | 434 | 6.63 | 3.88 |
| AMBIGUOUS | 0 | — | — |

**Console output:**

```
=== PROBE QUALITY EVALUATION ===
 Layer   Probe Acc     ±Std   Baseline Acc     ±Std   Δ above baseline
------------------------------------------------------------------------
     0       0.549    0.024          0.490    0.016             +0.059
     1       0.552    0.031          0.502    0.028             +0.051
     2       0.575    0.018          0.512    0.035             +0.063
     3       0.592    0.027          0.531    0.037             +0.061
     4       0.570    0.032          0.486    0.023             +0.084
     5       0.569    0.027          0.520    0.036             +0.049
     6       0.586    0.029          0.534    0.025             +0.052
     7       0.584    0.024          0.516    0.024             +0.067
     8       0.594    0.032          0.506    0.027             +0.088
     9       0.615    0.019          0.529    0.008             +0.086
    10       0.643    0.024          0.494    0.023             +0.149
    11       0.655    0.039          0.487    0.037             +0.168
         OOD failures (n=  22): mean failure_layer = 7.73 ± 3.80    median = 9.0
    BOUNDARY failures (n= 434): mean failure_layer = 6.63 ± 3.88    median = 8.0
Mann-Whitney U (OOD vs BOUNDARY failure_layer): U=5591.0, p=0.1713
  → No statistically significant difference (p≥0.05)
```


---
## 2. Geometry Evaluation
| Signal | OOD | BOUNDARY | AMBIGUOUS |
|--------|-----|----------|----------|
| Neighbourhood Purity | 0.037 ± 0.020 | 0.081 ± 0.061 | — |
| Mean Neighbour Distance | 0.372 ± 0.019 | 0.240 ± 0.055 | — |
| CLIP Confidence | 0.014 ± 0.003 | 0.014 ± 0.004 | — |
| CLIP Entropy | 7.562 ± 0.024 | 7.555 ± 0.035 | — |

**Statistical separation (OOD vs BOUNDARY, Mann-Whitney U):**

| Signal | p-value | Significant? |
|--------|--------:|-------------:|
| Neighbourhood Purity | 0.0000 | YES |
| Mean Neighbour Distance | 0.0000 | YES |
| CLIP Confidence | 0.8639 | no |
| CLIP Entropy | 0.6192 | no |

**Console output:**

```
478 failures out of 1000 total records.
=== GEOMETRY SIGNAL PROFILES (failures only) ===
Signal                        OOD (n=22)              BOUNDARY (n=456)        AMBIGUOUS (n=0)         
------------------------------------------------------------------------------------------------------
neighbourhood_purity          0.037 ± 0.020           0.081 ± 0.061           —                       
mean_neighbour_distance       0.372 ± 0.019           0.240 ± 0.055           —                       
local_density                 2.693 ± 0.129           4.396 ± 1.067           —                       
clip_confidence               0.014 ± 0.003           0.014 ± 0.004           —                       
clip_entropy                  7.562 ± 0.024           7.555 ± 0.035           —                       
Key findings:
  • OOD has higher mean_neighbour_distance (0.372 vs 0.240)
  • BOUNDARY has lower neighbourhood_purity (0.081 vs 0.037)
  • OOD has lower CLIP confidence (0.014 vs 0.014)
=== STATISTICAL SEPARATION: OOD vs BOUNDARY ===
Signal                             U-stat    p-value   Significant?
------------------------------------------------------------------
neighbourhood_purity               2348.5     0.0000   yes (p<0.05)
mean_neighbour_distance           10032.0     0.0000   yes (p<0.05)
clip_confidence                    4907.0     0.8639             no
clip_entropy                       5331.0     0.6192             no
=== CLASS DISTRIBUTION BY FAILURE TYPE (top 10) ===
  OOD (22 failures):
    teddy bear                   2
    spatula                      2
    thatched roof                2
    window shade                 2
    castle                       1
    limousine                    1
    Windsor tie                  1
    king snake                   1
    wooden spoon                 1
    wig                          1
  BOUNDARY (456 failures):
    lobster                     14
    horseshoe crab              12
    pelican                     10
    sea anemone                 10
    limousine                   10
    crayfish                    10
    sleeping bag                 9
    chameleon                    9
    ant                          8
    snail                        8
Classes appearing in both OOD and BOUNDARY: 16 (13.7% of union)
Exclusively OOD: 2 classes
Exclusively BOUNDARY: 99 classes
```


---
## 3. Failure Mode Distribution
- **Total images**: 1000
- **Failures**: 478 (47.8%)
- **Successes**: 522

| Metric | All images | Failures only | Successes only |
|--------|-----------|---------------|----------------|
| Mean CLIP confidence | 0.015 ± 0.005 | 0.014 ± 0.004 | 0.017 ± 0.005 |
| Mean CLIP entropy | 7.547 ± 0.035 | 7.556 ± 0.034 | 7.539 ± 0.034 |
| Mean neighbourhood purity | 0.293 ± 0.252 | 0.242 ± 0.218 | 0.339 ± 0.271 |
| % OOD failures | — | 4.6% | — |
| % BOUNDARY failures | — | 95.4% | — |
| Most common failure class | — | lobster (n=14) | — |
| Least common failure class | — | flamingo (n=1) | — |

**Console output:**

```
=== FAILURE MODE DISTRIBUTION ANALYSIS ===
Dataset: 1000 images  |  478 failures (47.8%)  |  522 successes
Metric                          All images                Failures only             Successes only            
--------------------------------------------------------------------------------------------------------------
Mean CLIP confidence            0.015 ± 0.005             0.014 ± 0.004             0.017 ± 0.005             
Mean CLIP entropy               7.547 ± 0.035             7.556 ± 0.034             7.539 ± 0.034             
Mean neighbourhood purity       0.293 ± 0.252             0.242 ± 0.218             0.339 ± 0.271             
% OOD failures                  —                         4.6%                      —                         
% BOUNDARY failures             —                         95.4%                     —                         
% AMBIGUOUS failures            —                         0.0%                      —                         
Most common failure class       —                         lobster (n=14)            —                         
Least common failure class      —                         flamingo (n=1)            —                         
  CLIP correctly shows low confidence on failures (mean = 0.014). Calibration appears adequate.
  Confidence gap (success − failure): +0.003
Top 10 failure classes:
  lobster                     14
  horseshoe crab              12
  limousine                   11
  pelican                     10
  sea anemone                 10
  crayfish                    10
  sleeping bag                 9
  king snake                   9
  chameleon                    9
  ant                          8
```


---
## 4. Threshold Sensitivity
**OOD threshold sweep (BOUNDARY fixed at 0.30):**

| OOD threshold | % OOD | % BOUNDARY | % AMBIGUOUS |
|:-------------:|------:|-----------:|------------:|
| 0.30 | 19.0% | 81.0% | 0.0% |
| 0.35 ◄ | 4.6% | 95.4% | 0.0% |
| 0.40 | 0.2% | 99.8% | 0.0% |
| 0.45 | 0.0% | 100.0% | 0.0% |
| 0.50 | 0.0% | 100.0% | 0.0% |
| 0.55 | 0.0% | 100.0% | 0.0% |
| 0.60 | 0.0% | 100.0% | 0.0% |
| 0.65 | 0.0% | 100.0% | 0.0% |
| 0.70 | 0.0% | 100.0% | 0.0% |

**BOUNDARY threshold sweep (OOD fixed at 0.35):**

| BD threshold | Purity cutoff | % OOD | % BOUNDARY | % AMBIGUOUS |
|:------------:|:-------------:|------:|-----------:|------------:|
| 0.10 | 0.90 | 4.6% | 95.4% | 0.0% |
| 0.15 | 0.85 | 4.6% | 95.4% | 0.0% |
| 0.20 | 0.80 | 4.6% | 95.4% | 0.0% |
| 0.25 | 0.75 | 4.6% | 95.4% | 0.0% |
| 0.30 ◄ | 0.70 | 4.6% | 95.4% | 0.0% |
| 0.35 | 0.65 | 4.6% | 95.4% | 0.0% |
| 0.40 | 0.60 | 4.6% | 95.4% | 0.0% |
| 0.45 | 0.55 | 4.6% | 95.4% | 0.0% |
| 0.50 | 0.50 | 4.6% | 95.4% | 0.0% |

**Console output:**

```
478 failures with geometry signals.
Current thresholds from config: OOD=0.35, BOUNDARY=0.3
=== OOD THRESHOLD SENSITIVITY (BOUNDARY threshold fixed at 0.30) ===
  OOD threshold    % OOD   % BOUNDARY   % AMBIGUOUS   n OOD  n BOUNDARY
----------------------------------------------------------------------
          0.300    19.0%        81.0%          0.0%      91         387
          0.350     4.6%        95.4%          0.0%      22         456 <- current
          0.400     0.2%        99.8%          0.0%       1         477
          0.450     0.0%       100.0%          0.0%       0         478
          0.500     0.0%       100.0%          0.0%       0         478
          0.550     0.0%       100.0%          0.0%       0         478
          0.600     0.0%       100.0%          0.0%       0         478
          0.650     0.0%       100.0%          0.0%       0         478
          0.700     0.0%       100.0%          0.0%       0         478
=== BOUNDARY PURITY THRESHOLD SENSITIVITY (OOD threshold fixed at 0.35) ===
  BD threshold  Purity cutoff    % OOD   % BOUNDARY   % AMBIGUOUS
---------------------------------------------------------------
         0.100          0.900     4.6%        95.4%          0.0%
         0.150          0.850     4.6%        95.4%          0.0%
         0.200          0.800     4.6%        95.4%          0.0%
         0.250          0.750     4.6%        95.4%          0.0%
         0.300          0.700     4.6%        95.4%          0.0% <- current
         0.350          0.650     4.6%        95.4%          0.0%
         0.400          0.600     4.6%        95.4%          0.0%
         0.450          0.550     4.6%        95.4%          0.0%
         0.500          0.500     4.6%        95.4%          0.0%
OOD % range across sweep: 0.0% — 19.0% (at threshold 0.30: 19.0%, at 0.70: 0.0%)
  → MODERATE sensitivity: threshold choice has meaningful but not extreme effect.
```


---
## 5. Agent Pipeline Evaluation
**Layer A — Descriptive:** 1000 records, 47.8% failure candidates.

| Decision | Count | % |
|---------|------:|---:|
| null | 522 | 52.2% |
| auto_failure_tag | 442 | 44.2% |
| send_to_review | 35 | 3.5% |
| novel_failure_review | 1 | 0.1% |

**Failure diagnosis severity** (n=478, failures only): mean=0.8527, median=0.8498, min=0.7905, max=0.9882. High (≥0.7): 478, Medium (0.4–0.7): 0, Low (<0.4): 0.

**Failure layer distribution** (failures only):

| Layer | Count |
|------:|------:|
| 0 | 34 |
| 1 | 38 |
| 2 | 16 |
| 3 | 46 |
| 4 | 25 |
| 5 | 17 |
| 6 | 19 |
| 7 | 21 |
| 8 | 47 |
| 9 | 27 |
| 10 | 53 |
| 11 | 113 |
| None (inconclusive) | 22 |

**Signal missingness** (all records):

| Signal | Present | Missing | Present rate |
|--------|--------:|--------:|-------------:|
| clip_confidence | 1000 | 0 | 100% |
| clip_entropy | 1000 | 0 | 100% |
| clip_neighbourhood_purity | 1000 | 0 | 100% |
| clip_margin | 1000 | 0 | 100% |
| failure_layer | 456 | 544 | 46% |
| mean_neighbour_distance | 478 | 522 | 48% |
| neighbourhood_purity | 478 | 522 | 48% |
| local_density | 478 | 522 | 48% |

**Failure rate by class** (sorted by failure rate, top 10):

| Class | Total | Failures | Failure rate |
|-------|------:|---------:|-------------:|
| lobster | 14 | 14 | 100% |
| horseshoe crab | 12 | 12 | 100% |
| limousine | 11 | 11 | 100% |
| sleeping bag | 9 | 9 | 100% |
| wooden spoon | 7 | 7 | 100% |
| Windsor tie | 7 | 7 | 100% |
| bucket | 7 | 7 | 100% |
| streetcar | 6 | 6 | 100% |
| pineapple | 5 | 5 | 100% |
| ski | 5 | 5 | 100% |

**Layer C — Routing Baseline:** Agent workload reduction=44.2%, baseline=47.5%, delta=-0.033. Routing kappa=0.9317 (almost perfect).

**Layer F — OOD Baseline:** Threshold=0.0154, flag rate=58.5%. OOD vs agent kappa=-0.2507 (less than chance).

**Layer G — Failure Tag Coverage:** 478/478 failure candidates tagged.

| Tag | Count | % | Assignment |
|-----|------:|--:|------------|
| OOD_FAILURE | 22 | 4.6% | rule_based |
| BOUNDARY_FAILURE | 456 | 95.4% | rule_based |
| ZERO_SHOT_CONFUSION | 111 | 23.2% | rule_based |
| FINE_GRAINED_CONFUSION | 234 | 48.9% | rule_based |
| SCALE_MISMATCH | 62 | 13.0% | rule_based |
| LOW_TEXTURE_REGION | 66 | 13.8% | rule_based |
| LIGHTING_EXTREME | 64 | 13.4% | rule_based |

**Geometry types (interpretability):**

| Type | Count | % |
|------|------:|--:|
| OOD | 22 | 4.6% |
| BOUNDARY | 456 | 95.4% |
| AMBIGUOUS | 0 | 0.0% |

**LLM faithfulness:** 158/478 failure records overridden (33.1% override rate). Tags added by LLM: {'LIGHTING_EXTREME': 12, 'FINE_GRAINED_CONFUSION': 11, 'LOW_TEXTURE_REGION': 8, 'ZERO_SHOT_CONFUSION': 3}. Tags removed by LLM: {'ZERO_SHOT_CONFUSION': 131, 'LIGHTING_EXTREME': 6, 'LOW_TEXTURE_REGION': 4, 'FINE_GRAINED_CONFUSION': 1}.

**Layer H — Signal Discrimination:** 0/8 signals significant.

| Signal | |r_rb| | Effect | Significant? |
|--------|------:|--------|-------------:|
| clip_neighbourhood_purity | 0.960 | large | no |
| mean_neighbour_distance | 0.794 | large | no |
| local_density | 0.794 | large | no |
| neighbourhood_purity | 0.761 | large | no |
| failure_layer | 0.754 | large | no |

**Layer I — Calibration:** Variance flag=low_variance, dominant value fraction=0.6%.

**Layer J — Tag Signal Traceability:** Tag-level: 5 confirmed, 0 direction-only. Geo-level: 0 confirmed, 0 direction-only. LLM-only tags (no testable hypothesis): .

**Layer K — Retrieval Quality:** 435 records with retrieval data. Mean max_similarity=0.7466.

**Layer B — Sanity:** PASS — 0 errors, 43 warnings.

**Layer E — Human-Agent Kappa:** no_labels — No review actions loaded. Populate review_actions.json via the dashboard, then re-run with --reviews review_actions.json.


**Console output:**

```
====================================
  Layer A — Descriptive Statistics
====================================
===========================
  Layer B — Sanity Checks
===========================
  Sanity: PASS (0 errors, 43 warnings)
==============================
  Layer C — Routing Baseline
==============================
  Workload reduction — agent: 44.2%, baseline: 47.5%, delta: -0.033
  Routing kappa: 0.9317 (almost perfect)
========================================
  Layer D — Learning Curve (simulated)
========================================
  Retrieval slope: -3e-06 (flat)
===============================
  Layer E — Human-Agent Kappa
===============================
  Status: no_labels | kappa=None | n_paired=0
==========================
  Layer F — OOD Baseline
==========================
  OOD threshold: 0.0154 | flag rate: 58.5%
  OOD vs agent kappa: -0.2507 (less than chance)
==================================
  Layer G — Failure Tag Coverage
==================================
  Tagged: 478/478 failure candidates
  OOD_FAILURE: 22 (4.6%)
  BOUNDARY_FAILURE: 456 (95.4%)
  ZERO_SHOT_CONFUSION: 111 (23.2%)
  FINE_GRAINED_CONFUSION: 234 (48.9%)
  SCALE_MISMATCH: 62 (13.0%)
  LOW_TEXTURE_REGION: 66 (13.8%)
  LIGHTING_EXTREME: 64 (13.4%)
===================================
  Layer H — Signal Discrimination
===================================
  Significant signals: 0/8
  Top signal: clip_neighbourhood_purity (r=-0.96, large)
====================================
  Layer I — Confidence Calibration
====================================
  Variance flag: low_variance (dominant=0.6%)
=====================================
  Layer J — Tag Signal Traceability
=====================================
  Tag-level: 5 confirmed, 0 direction-only, 1 reversed, 0 absent
  Geo-level: 0 confirmed, 0 direction-only, 2 reversed, 2 absent
  LLM-only tags (no testable hypothesis): []
===============================
  Layer K — Retrieval Quality
===============================
  Records with retrieval data: 435/1000
  Mean max_similarity: 0.7466
[Agent Eval] All layers complete. Outputs in 'evaluation_outputs/'
```


---
## 6. Performance Evaluation
- **Images processed**: 1000
- **Wall time**: 19.5 min (1172.0 s)
- **Throughput**: 3071.7 images / hour
- **Paused gaps excluded**: 0 (gaps ≥ 60 s treated as pipeline pauses)

**Per-image latency (seconds):**

| Stat | Value |
|------|------:|
| mean | 1.173 |
| median | 0.0 |
| std | 1.322 |
| min | 0.0 |
| p25 | 0.0 |
| p75 | 2.0 |
| p95 | 3.0 |
| p99 | 4.0 |
| max | 4.0 |

**Latency by routing path:**

| Route | n | Mean (s) | Median (s) | p95 (s) |
|-------|--:|---------:|-----------:|--------:|
| Stage 2 (LLM) | 434 | 1.279 | 1.0 | 3.0 |
| Stage 3 (novel) | 1 | 2.0 | 2.0 | 2.0 |
| Success path | 521 | 1.092 | 0.0 | 3.0 |
| other (tag_history) | 43 | 1.07 | 0.0 | 3.0 |


**Console output:**

```
=== LATENCY SUMMARY (999 valid gaps) ===
  Wall time          : 19.5 min (1172 s)
  Images processed   : 1000
  Throughput         : 3071.7 images / hour
  Paused gaps skipped: 0
  Per-image latency (s):
    mean   1.17   median 0.00   std 1.32
    p25  0.00   p75  2.00   p95 3.00   p99 4.00
  Route                          n    mean   median     p95
  --------------------------  -----  ------  -------  ------
  Stage 2 (LLM)                434    1.28     1.00    3.00
  Stage 3 (novel)                1    2.00     2.00    2.00
  Success path                 521    1.09     0.00    3.00
  other (tag_history)           43    1.07     0.00    3.00
```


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

![Latency histogram](plots/latency_histogram.png)

*Latency histogram*

![Latency by route](plots/latency_by_route.png)

*Latency by route*

![Cumulative latency](plots/latency_cumulative.png)

*Cumulative latency*

