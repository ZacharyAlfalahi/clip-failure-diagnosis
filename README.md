# Probing, Representation Interpretability, and Agentic Failure Diagnosis for Vision Foundation Models

A system for detecting, diagnosing, and explaining CLIP misclassification failures. Combines two complementary layers: **representation-level interpretability** that explains *why* CLIP fails on individual images, and an **agentic routing pipeline** that decides *what to do* about each failure.

Evaluated on ImageNet-A (Hendrycks et al., 2021) — natural adversarial images specifically designed to expose systematic failures in vision models including CLIP.

---

## How It Works

Every image passes through two layers sequentially.

**Layer 1 — Interpretability (every image)**

1. **Failure detection** — CLIP classifies zero-shot against 200 ImageNet-A categories. GT label absent from top-5 → failure.
2. **Layer localisation** — Linear probes on CLIP's internal ViT activations identify the layer with the strongest failure signal.
3. **Geometry classification** — FAISS neighbourhood analysis classifies the failure as OOD (sparse embedding region) or BOUNDARY (between two class clusters).
4. **Remediation** — Deterministic rules map (failure layer, geometry type) → prioritised remediation steps.
5. **Entanglement correlation** — Cross-layer representational similarity correlated with probe accuracy, extending Madasu et al. (2024).

**Layer 2 — Agentic routing (failures only)**

- **Stage 1 (Known failure)** — FAISS similarity search over failure history. High similarity → auto-tag and inherit remediation.
- **Stage 2 (RAG diagnosis)** — Local LLM (Ollama) called with failure history context and interpretability signals to produce a causal diagnosis. Falls back to rule-based tags if Ollama is not running.
- **Stage 3 (Novel failure)** — Fires only when *both* probing and geometry are inconclusive (`failure_layer=None` AND `geometry=AMBIGUOUS`). Routes to human review — the system has hit its diagnostic limit.

---

## Key Results

| Metric | Value |
|--------|-------|
| CLIP failure rate on ImageNet-A | ~59% |
| Best probe layer (balanced accuracy) | Layer 11 — 0.709 ± 0.019 |
| Worst probe layer (balanced accuracy) | Layer 0 — 0.534 ± 0.031 ≈ random |
| Entanglement–probing correlation | r = −0.61, p = 0.047 |
| Probe evaluation method | 5-fold cross-validated balanced accuracy |
| Geometry split | ~74% BOUNDARY, ~26% OOD |

### What the layer analysis tells practitioners

Layer-wise probing shows early layers (Layer 0: balanced accuracy = 0.534 ≈ random) 
carry no failure signal, adversarial images are indistinguishable from correctly 
classified images at the patch/feature level. Failure signal accumulates progressively, 
peaking at Layer 11 (0.709).

**Practical implication:** Model failures on adversarial images are a high-level semantic 
problem, not a low-level feature extraction problem. Preprocessing fixes (contrast 
enhancement, normalisation, resizing) will not help. The appropriate interventions are:

- **BOUNDARY failures (74%)** — prompt engineering to increase inter-class separation, 
  or label-aware retrieval augmentation
- **OOD failures (26%)** — domain-specific fine-tuning or few-shot examples in the 
  sparse embedding region

### What the entanglement correlation tells practitioners

A statistically significant negative correlation (r = −0.61, p = 0.047, n = 12 layers) 
between cross-layer representational similarity and probe accuracy shows that layers 
doing redundant processing produce weaker failure localisation signal. This extends 
Madasu et al. (2024) from model-level head analysis to instance-level failure diagnosis, 
and suggests that more specialised (less entangled) layer representations would make 
failures easier to detect and explain.

---

## Failure Mode Taxonomy

| Tag | Class | Trigger |
|-----|-------|---------|
| `OOD_FAILURE` | Distribution | Mean neighbour distance > 0.35 |
| `BOUNDARY_FAILURE` | Semantic | Neighbourhood purity < 0.70, multiple labels |
| `ZERO_SHOT_CONFUSION` | Distribution | CLIP confidence below zero-shot threshold |
| `FINE_GRAINED_CONFUSION` | Semantic | Low neighbourhood purity, no clear boundary |
| `SCALE_MISMATCH` | Structural | Confidence degrades with extreme object scale |
| `LOW_TEXTURE_REGION` | Surface | Low-texture surfaces reduce confidence |
| `LIGHTING_EXTREME` | Environmental | Extreme exposure degrades feature extraction |

---

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo>
cd swegp
pip install -r requirements.txt
```

No GPU required. All components run on CPU.

> **Always run pipeline commands via `python -m` to use the project virtualenv:**
> ```bash
> python -m pytest tests/test_pipeline.py -v
> python -m interpretability.probing --batch batch_results.json
> ```

### 2. Install Ollama (optional but recommended)

Ollama enables Stage 2 LLM diagnosis. Without it the pipeline falls back to rule-based tags from Layer 1.

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh
```

```bash
# Windows
irm https://ollama.com/install.ps1 | iex
```

Once installed, add Ollama path to project path if working in a venv.
```bash
$env:PATH += ";$env:LOCALAPPDATA\Programs\Ollama"
```

```bash
ollama pull llama3.2
ollama serve   # start the server (leave running in a separate terminal)
```

The pipeline detects automatically whether Ollama is running. No config change needed.

> **Runtime note:** With Ollama enabled, each failure triggers one LLM call (~10s per image on CPU). For 1000 images (~590 failures) expect ~2-3 hours. To reduce runtime, set `LLM_SAMPLE_RATE = 0.2` in `config.py` to call the LLM on 20% of failures only.

### 3. Download ImageNet-A (~1.3 GB)

Download in your browser:
```
https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar
```

Save to your project root and extract:

```bash
tar -xf imagenet-a.tar
```

Creates `imagenet-a/` with subfolders per synset (e.g. `n01498041/`).

> **Alternative sources:** Hugging Face (`flax-sentence-embeddings/imagenet-a`) or Kaggle (`imagenet-a hendrycks`)

---

## Running the Pipeline

All commands from the project root (`swegp/`).

### Step 1 — Prepare the dataset

```bash
python imagenet_loader.py
```

Reads `imagenet-a/`, samples `SAMPLE_SIZE` images, builds `image_metadata.pkl` with ground-truth labels, copies images to `images/`.

| Config variable | Default | Description |
|----------------|---------|-------------|
| `SAMPLE_SIZE` | `1000` | Images to sample |
| `IMAGE_FOLDER` | `images/` | Where images are copied |

---

### Step 2 — Build FAISS index

```bash
python -m indexing.faiss_clip_indexer
```

Generates CLIP embeddings and builds a FAISS flat inner-product index. Saves `vector.index`.

---

### Step 3 — Run the pipeline

> **Before each fresh run, clear the history stores to avoid accumulation across runs:**
> ```bash
> rm -f tag_history.pkl tag_history.pkl.meta
> rm -f failure_vector.index failure_vector.index.meta
> rm -f success_vector.index success_vector.index.meta
> ```

```bash
python pipeline.py
```

Runs the full integrated pipeline — Layer 1 (interpretability) + Layer 2 (agentic routing) — for every image. Writes `batch_results.json`.

```
[Pipeline] Done. 1000 records written to 'batch_results.json'.
  Failures: 589 / 1000 (58.9%)
```

| Config variable | Default | Description |
|----------------|---------|-------------|
| `QUERY_SIZE` | `1000` | Images to process |
| `OOD_DISTANCE_THRESHOLD` | `0.35` | Mean distance above which → OOD |
| `BOUNDARY_DISTANCE_THRESHOLD` | `0.30` | Purity below which → BOUNDARY |
| `GEOMETRY_K_NEIGHBOURS` | `20` | Neighbours for geometry classification |

---

### Step 4 — Build probe bank and entanglement scores

```bash
python -m interpretability.probing --batch batch_results.json
```

**Probe bank** — trains 5-fold cross-validated logistic regression probes (StandardScaler → PCA(50) → LogisticRegression(C=0.01)) on balanced samples at each ViT layer. Saves `probe_bank.pkl`.

**Entanglement** — computes cross-layer cosine similarity and correlates with probe accuracy. Saves `entanglement_scores.json`.

```
[Probing] Dataset: 589 failures, 411 successes. Total: 1000.
Layer  0: test_acc=0.534 ± 0.031
...
Layer 11: test_acc=0.709 ± 0.019
[Entanglement] Probing correlation: Negative correlation (r=-0.61, p=0.047)
```

> **Rebuild:** `rm probe_bank.pkl` then re-run. Re-run `pipeline.py` afterwards so the new probes are used for layer localisation.

| Config variable | Default | Description |
|----------------|---------|-------------|
| `PROBE_LAYERS` | `[0..11]` | ViT layers to probe |
| `PROBE_MIN_SAMPLES` | `20` | Minimum samples per probe |
| `ENTANGLEMENT_MAX_IMAGES` | `200` | Images for activation extraction |

---

### Step 5 — Inspect pipeline results (optional)

```bash
python inspect_results.py
```

Prints a quick summary of `batch_results.json` — agentic routing breakdown, geometry split, failure layer distribution, tag frequencies, severity distribution, and a sample failure record. Useful for verifying the pipeline is working correctly before converting to dashboard format.

---

### Step 6 — Convert to dashboard format

```bash
python pipeline_to_dashboard.py batch_results.json -o events.json --metadata image_metadata.pkl
```

Converts `batch_results.json` to the Pydantic-validated Event schema. Reads agent routing decisions from the batch records — no additional LLM calls.

---

### Step 7 — Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501`.

---

## Running Tests

```bash
python -m pytest tests/test_pipeline.py -v
```

Tests cover all pipeline components without requiring ImageNet-A downloaded or Ollama running.

| Class | What it tests |
|-------|---------------|
| `TestImageNetALoader` | Synset labels, failure definition, partial string matching, data_dict structure |
| `TestModelRunner` | ImageNet-A vocabulary (not COCO), top-k=5, GT failure definition both directions |
| `TestProbing` | Pickle roundtrip, graceful degradation, activation builder, class balancing |
| `TestGeometry` | OOD classification, result fields, JSON serialisability |
| `TestRemediation` | OOD/BOUNDARY action types, novel failure condition, serialisability |
| `TestSchemas` | New taxonomy correct, old tags absent |
| `TestPipelineToDashboard` | Failure/success conversion, None agent_result, tag sanitisation, valid states |
| `TestPipelineAuditHelpers` | Tag derivation rules, OOD severity penalty, novel failure logic |
| `TestEntanglement` | Cross-layer similarity shape/range, identical layer similarity=1.0 |

---

## Dashboard Views

| Tab | What It Shows |
|-----|---------------|
| **Overview** | Plain-English summary: failure rate, layer accuracy chart with interpretation, failure type breakdown |
| **Failure Review** | Every misclassified image — GT vs CLIP prediction, failure type, layer localisation, remediation steps, agent routing decision |
| **Failure Library** | Failures grouped by tag with severity distribution |
| **Analytics** | Signal distributions, layer probe accuracy chart, entanglement panel (r=−0.61, p=0.047) |
| **Audit Log** | Reviewer actions, exportable CSV |

---

## Generated Files

| Step | File(s) | Description |
|------|---------|-------------|
| `imagenet_loader.py` | `image_metadata.pkl`, `images/` | GT-labelled metadata + images |
| `faiss_clip_indexer.py` | `vector.index` | CLIP embedding index |
| `pipeline.py` | `batch_results.json` | Full pipeline output |
| `pipeline.py` | `tag_history.pkl`, `failure_vector.index`, `success_vector.index` | History stores |
| `interpretability/probing.py` | `probe_bank.pkl` | Trained layer probes |
| `interpretability/probing.py` | `entanglement_scores.json` | Entanglement + correlation |
| `inspect_results.py` | _(terminal output)_ | Pipeline result summary |
| `pipeline_to_dashboard.py` | `events.json` | Dashboard-ready records |
| `evaluation/run_all.py` | `evaluation_outputs/*.json`, `*.png`, `evaluation_report.md` | Evaluation results, plots, and consolidated report |

---

## Evaluation

```bash
python -m evaluation.run_all
```

After human review via the dashboard, pass `--reviews review_actions.json` to enable Layer E (human-agent kappa) evaluation. `review_actions.json` is exported from the dashboard audit log.

```bash
python -m evaluation.run_all --batch batch_results.json --reviews review_actions.json
```

All outputs go to `evaluation_outputs/` — JSON result files per layer, PNG plots, and a consolidated `evaluation_report.md`. Every module is also runnable standalone (e.g. `python -m evaluation.agent_eval`).

### Interpretability evaluation

| Module | What it evaluates |
|--------|------------------|
| `probe_eval.py` | Layer-wise probe accuracy curve with 5-fold CV error bars; random Gaussian baseline confirming probes learn from CLIP activations not label imbalance; failure-layer distribution stratified by OOD vs BOUNDARY |
| `geometry_eval.py` | Signal profiles (neighbourhood purity, neighbour distance, CLIP confidence, entropy) per geometry type; Mann-Whitney U separation tests between OOD and BOUNDARY; class distribution by failure type |
| `distribution_eval.py` | Descriptive statistics over all images split by failure/success: confidence, entropy, neighbourhood purity, and most/least common failure classes |
| `sensitivity_eval.py` | OOD threshold sweep (0.30 → 0.70) and BOUNDARY purity threshold sweep; 2D heatmap of OOD% as a function of both thresholds simultaneously; current config thresholds marked in all plots |

### Agentic pipeline evaluation (`agent_eval.py`)

Reads `batch_results.json` without re-running the model. Eleven layers:

| Layer | Name | What it evaluates |
|-------|------|------------------|
| A | Descriptive statistics | Route and decision distribution; agent confidence; signal summaries by decision; failure diagnosis severity (mean/median + High/Medium/Low buckets); failure layer distribution; per-signal missingness rate; failure rate by ImageNet-A class |
| B | Sanity checks | Routing coherence (decision ↔ annotation state), bounded confidence and severity values, CLIP signal ranges |
| C | Routing baseline | Threshold-only routing vs full agent on normalised decisions; Cohen's kappa; workload reduction delta |
| D | Learning curve | Simulated retrieval quality and library growth over batch order (single-batch caveat noted) |
| E | Human-agent agreement | Cohen's kappa between agent decisions and `review_actions.json`; requires human review file |
| F | OOD baseline | CLIP confidence flag (below cohort mean → review) vs full agent; kappa comparison |
| G | Failure tag coverage | Per-tag counts and routing distributions across all 7 taxonomy tags; co-occurrence matrix; LLM faithfulness — override rate comparing rule-based tag assignment to final `failure_diagnosis.tags`; geometry type sub-section (OOD / BOUNDARY / AMBIGUOUS) |
| H | Signal discrimination | Mann-Whitney U with Bonferroni correction on 8 signals (4 CLIP + 4 interpretability) against novel-failure routing; rank-biserial effect sizes |
| I | Confidence calibration | Confidence distribution across 10 equal-width bins; dominance flag (≥80% share one value); low-variance flag |
| J | Tag signal traceability | Directional hypothesis tests linking signals to tags (e.g. high `mean_neighbour_distance` → OOD_FAILURE); separate tag-level and geometry-level sections; LLM-only tags flagged as non-testable |
| K | Retrieval quality | `top_failure_similarity` distribution by route (rag_diagnosis vs novel_failure); Mann-Whitney test of known vs novel similarity separation |

---

## Project Structure

```
swegp/
├── config.py                        # Central config
├── schemas.py                       # Data models + failure taxonomy (v2.0)
├── imagenet_loader.py               # ImageNet-A dataset sampling + metadata builder
├── inspect_results.py               # Quick pipeline result summary script
├── pipeline.py                      # Pipeline coordinator
├── pipeline_audit.py                # Per-image: Layer 1 + Layer 2
├── pipeline_to_dashboard.py         # batch_results.json → events.json
├── requirements.txt
│
├── indexing/
│   ├── faiss_clip_indexer.py        # CLIP embeddings + FAISS index
│   └── retrieval.py                 # Similarity search
│
├── inference/
│   ├── model_runner.py              # CLIP signal extraction (GT-grounded)
│   └── llm_client.py                # Ollama OpenAI-compatible client
│
├── interpretability/
│   ├── probing.py                   # Layer-wise probing + CV probe bank
│   ├── geometry.py                  # OOD vs BOUNDARY classification
│   ├── remediation.py               # Rule-based remediation + RAG history
│   └── entanglement.py              # Cross-layer similarity + correlation
│
├── tagging/
│   └── rag_tagger.py                # LLM-grounded failure diagnosis (Stage 2)
│
├── stores/
│   ├── tag_history_store.py         # Fast repeat-failure lookup
│   └── failure_history_store.py     # Dual FAISS pools: failure + success
│
├── dashboard/
│   ├── app.py                       # Streamlit entry point (5 tabs)
│   ├── agent.py                     # 3-stage agentic routing logic
│   ├── components/
│   │   ├── overview.py              # Plain-English landing page
│   │   ├── probing_view.py          # Layer probe accuracy chart
│   │   ├── entanglement_view.py     # Entanglement + correlation panel
│   │   ├── analytics.py             # Analytics tab
│   │   ├── detail_page.py           # Single event detail
│   │   ├── grid_view.py             # Failure review queue
│   │   ├── failure_library.py       # Failures by tag
│   │   └── audit_log.py             # Reviewer action log
│   ├── data/
│   │   ├── schemas.py               # Pydantic Event schema
│   │   └── store.py                 # EventStore persistence
│   └── evaluation/                  # Metrics, baselines, comparison harness
│
├── evaluation/
│   ├── probe_eval.py                # Layer probe accuracy + random baseline (Layer 1 interpretability)
│   ├── geometry_eval.py             # Signal profiles per geometry type + class distribution
│   ├── distribution_eval.py         # Descriptive statistics: failures vs successes
│   ├── sensitivity_eval.py          # OOD/BOUNDARY threshold sensitivity sweeps
│   ├── agent_eval.py                # Agentic pipeline evaluation (Layers A–K)
│   └── run_all.py                   # Full evaluation runner (interpretability + agent pipeline)
│
└── tests/
    ├── test_pipeline.py             # Full pipeline component tests
    ├── test_evaluation.py           # Dashboard evaluation metrics
    └── test_failure_history_store.py
```

---

## Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `SAMPLE_SIZE` | `1000` | Images loaded from ImageNet-A |
| `QUERY_SIZE` | `1000` | Images processed per run |
| `MODEL_NAME` | `clip-ViT-B-32` | CLIP model variant |
| `FAILURE_CONFIDENCE_THRESHOLD` | `0.50` | Heuristic fallback confidence gate |
| `CLIP_HIGH_ENTROPY_THRESHOLD` | `2.1` | Entropy above → failure candidate |
| `PROBE_LAYERS` | `[0..11]` | ViT layers to probe |
| `OOD_DISTANCE_THRESHOLD` | `0.35` | Mean neighbour distance → OOD |
| `BOUNDARY_DISTANCE_THRESHOLD` | `0.30` | Neighbourhood purity → BOUNDARY |
| `GEOMETRY_K_NEIGHBOURS` | `20` | K for neighbourhood analysis |
| `EARLY_LAYER_THRESHOLD` | `3` | Layers 0–3 = low-level features |
| `LATE_LAYER_THRESHOLD` | `9` | Layers 9+ = semantic features |
| `ENTANGLEMENT_MAX_IMAGES` | `200` | Images for activation extraction |
| `KNOWN_FAILURE_THRESHOLD` | `0.85` | Agent Stage 1 similarity cutoff |
| `LLM_MODEL_NAME` | `llama3.2` | Ollama model for Stage 2 diagnosis |
| `IMAGE_FOLDER` | `images/` | Source images directory |
| `BATCH_OUTPUT_PATH` | `batch_results.json` | Pipeline output path |

---

## References

**Dataset**: Hendrycks et al. (2021). *Natural Adversarial Examples*. CVPR 2021. [arXiv:1907.07174](https://arxiv.org/abs/1907.07174)

**Entanglement**: Madasu et al. (2024). *Quantifying and Enabling the Interpretability of CLIP-like Models*. [arXiv:2409.06579](https://arxiv.org/abs/2409.06579)

**CLIP**: Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021.