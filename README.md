# CLIP Failure Analysis: Representation Interpretability Pipeline

A system for detecting, diagnosing, and explaining CLIP misclassification failures using layer-wise representation analysis. The system identifies *why* CLIP fails on individual images, localises the failure to a specific internal layer, classifies the failure geometry, and recommends concrete remediations — without requiring an LLM or manual inspection.

Evaluated on ImageNet-A (Hendrycks et al., 2021) — a dataset of natural adversarial images specifically designed to expose systematic failures in vision models including CLIP.

---

## How It Works

For each image the pipeline:

1. **Detects failure** — CLIP classifies the image zero-shot against 200 ImageNet-A categories. If the ground-truth label is absent from CLIP's top-5 predictions, the image is a failure.
2. **Localises failure** — Layer-wise linear probes (trained on CLIP's internal ViT activations) identify the earliest layer where failure signal becomes detectable.
3. **Classifies failure geometry** — FAISS neighbourhood analysis determines whether the failure is OOD (image is in a sparse embedding region) or BOUNDARY (image sits between two class clusters).
4. **Recommends remediation** — Deterministic rules map (failure layer, geometry type) → prioritised remediation steps.
5. **Computes entanglement correlation** — Cross-layer representational similarity is correlated with probe accuracy, extending Madasu et al. (2024) to instance-level failure localisation.

---

## Key Results

| Metric | Value |
|--------|-------|
| CLIP failure rate on ImageNet-A | ~59% |
| Best probe layer (balanced accuracy) | Layer 10 — 0.709 |
| Worst probe layer (balanced accuracy) | Layer 0 — 0.534 ≈ random |
| Entanglement–probing correlation | r = −0.61, p = 0.047 |
| Probe evaluation method | 5-fold cross-validated balanced accuracy |

---

## Failure Mode Taxonomy

| Tag | Class | Trigger |
|-----|-------|---------|
| `OOD_FAILURE` | Distribution | Image in sparse CLIP embedding region (mean neighbour distance > 0.50) |
| `BOUNDARY_FAILURE` | Semantic | Image near decision boundary (neighbourhood purity < 0.70) |
| `ZERO_SHOT_CONFUSION` | Distribution | CLIP confidence below zero-shot threshold |
| `FINE_GRAINED_CONFUSION` | Semantic | Low neighbourhood purity without clear boundary |
| `SCALE_MISMATCH` | Structural | Confidence degrades with extreme object scale |
| `LOW_TEXTURE_REGION` | Surface | Low-texture surfaces reduce CLIP confidence |
| `LIGHTING_EXTREME` | Environmental | Extreme exposure degrades feature extraction |

---

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo>
cd swegp
pip install -r requirements.txt
```

No GPU required. All components run on CPU. CLIP inference is the bottleneck — expect ~1-2 seconds per image on CPU.

### 2. Download ImageNet-A (~1.3 GB)

Download the tar file directly in your browser:

```
https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar
```

Save it to your project root, then extract:

```bash
tar -xf imagenet-a.tar
```

This creates an `imagenet-a/` folder containing subfolders named by synset ID (e.g. `n01498041/`, `n02085620/`), each containing images.

> **Alternative sources** if the Berkeley URL is slow:
> - Hugging Face: `https://huggingface.co/datasets/flax-sentence-embeddings/imagenet-a`
> - Kaggle: search "imagenet-a hendrycks"

---

## Running the Pipeline

All commands should be run from the project root (`swegp/`).

### Step 1 — Prepare the dataset

```bash
python imagenet_loader.py
```

Reads the extracted `imagenet-a/` folder, samples up to `SAMPLE_SIZE` images (default 1000), builds `image_metadata.pkl` with ground-truth labels, and copies images to `images/`.

**Config options** (`config.py`):

| Variable | Default | Description |
|----------|---------|-------------|
| `SAMPLE_SIZE` | `1000` | Images to load from ImageNet-A |
| `IMAGE_FOLDER` | `images/` | Where images are copied to |

---

### Step 2 — Build FAISS index

```bash
python -m indexing.faiss_clip_indexer
```

Generates CLIP embeddings for all images in `image_metadata.pkl` and builds a FAISS flat inner-product index. Saves `vector.index` and `vector.index.paths`.

---

### Step 3 — Run the interpretability pipeline

```bash
python pipeline.py
```

For each image:
- Extracts CLIP signals (confidence, entropy, neighbourhood purity)
- Applies ground-truth failure definition (GT label not in CLIP top-5)
- Runs geometry analysis (OOD vs BOUNDARY classification)
- Generates remediation recommendations

Writes `batch_results.json`. At the end prints a summary:

```
[Pipeline] Done. 1000 records written to 'batch_results.json'.
  Failures: 589 / 1000 (58.9%)
```

**Config options** (`config.py`):

| Variable | Default | Description |
|----------|---------|-------------|
| `QUERY_SIZE` | `1000` | Images to process per run |
| `OOD_DISTANCE_THRESHOLD` | `0.50` | Mean neighbour distance above which → OOD |
| `BOUNDARY_DISTANCE_THRESHOLD` | `0.30` | Neighbourhood purity below which → BOUNDARY |
| `GEOMETRY_K_NEIGHBOURS` | `20` | Neighbours used for geometry classification |

---

### Step 4 — Build probe bank and run entanglement analysis

```bash
python -m interpretability.probing --batch batch_results.json
```

This single command does two things:

**Probe bank** — trains 5-fold cross-validated logistic regression probes on CLIP's internal layer activations for each ViT layer (0–11). Uses PCA (50 components) for dimensionality reduction and balanced class sampling. Saves `probe_bank.pkl`.

**Entanglement analysis** — computes cross-layer representational similarity (cosine similarity between adjacent layer mean activations) and correlates with probe accuracy, extending Madasu et al. (2024). Saves `entanglement_scores.json`.

Expected output:

```
[Probing] Dataset: 589 failures, 411 successes. Total: 1000.
Layer  0: test_acc=0.534 ± 0.031
Layer  2: test_acc=0.631 ± 0.024
...
Layer 10: test_acc=0.709 ± 0.019
[Entanglement] Probing correlation: Negative correlation (r=-0.61, p=0.047)
[Probing] Entanglement scores saved to 'entanglement_scores.json'.
```

> **If you need to rebuild**: `rm probe_bank.pkl` then re-run the command above.

**Config options** (`config.py`):

| Variable | Default | Description |
|----------|---------|-------------|
| `PROBE_LAYERS` | `[0..11]` | Which ViT layers to probe |
| `PROBE_MIN_SAMPLES` | `20` | Minimum samples to train a probe |
| `ENTANGLEMENT_MAX_IMAGES` | `200` | Images sampled for activation extraction |

---

### Step 5 — Convert to dashboard format

```bash
python pipeline_to_dashboard.py batch_results.json -o events.json --metadata image_metadata.pkl
```

Converts `batch_results.json` into the Pydantic-validated Event schema the dashboard expects. All decision logic is deterministic — no LLM calls at this stage.

---

### Step 6 — Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501`. The dashboard loads `batch_results.json` and `events.json` automatically.

Images are rendered directly from the local filesystem via base64 encoding — no static serving configuration needed. Make sure `images/` exists in your project root.

---

## Dashboard Views

| Tab | What It Shows |
|-----|---------------|
| **Overview** | Plain-English summary: failure rate, key findings, layer accuracy chart, failure type breakdown |
| **Failure Review** | Browsable queue of all misclassified images — what CLIP predicted vs. ground truth, failure type, remediation steps |
| **Failure Library** | Failures grouped by tag type with severity distribution |
| **Analytics** | Failure mode breakdown, CLIP signal distributions, layer-wise probe accuracy chart, entanglement panel |
| **Audit Log** | Reviewer action log, exportable as CSV |


---

## Evaluation

```bash
python -m evaluation.run_all
```

Outputs go to `evaluation_outputs/` (PNG plots, JSON results, `evaluation_report.md`). Four modules, each runnable standalone:

- **`Probe quality evaluation`** — layer accuracy curve with 5-fold CV error bars, random Gaussian baseline to confirm probes learn from real CLIP signal, and failure-layer distribution stratified by OOD vs BOUNDARY.
- **`Geometry evaluation`** — signal profiles (neighbourhood purity, neighbour distance, CLIP confidence) per geometry type with Mann-Whitney U separation tests, and class distribution by failure type.
- **`Failure mode distribution analysis`** — descriptive statistics over all 1 000 images split by failure/success: confidence, entropy, neighbourhood purity, and failure class frequencies.
- **`Threshold sensitivity analysis`** — OOD threshold sweep (0.30 → 0.70) and BOUNDARY purity threshold sweep showing how the OOD/BOUNDARY split responds to threshold choice.

---

## Project Structure

```
swegp/
├── config.py                        # Central config (thresholds, paths, model names)
├── schemas.py                       # Data models and failure mode taxonomy (v2.0)
├── imagenet_a_loader.py             # Downloads ImageNet-A, builds image_metadata.pkl
├── pipeline.py                      # Coordinator: runs interpretability pipeline
├── pipeline_audit.py                # Per-image: signals → geometry → remediation
├── pipeline_to_dashboard.py         # Converts batch_results.json → events.json
├── requirements.txt
│
├── indexing/
│   ├── faiss_clip_indexer.py        # CLIP embeddings + FAISS index creation
│   └── retrieval.py                 # Image-to-image similarity search
│
├── inference/
│   └── model_runner.py              # CLIP signal extraction (GT-grounded failure)
│
├── interpretability/
│   ├── probing.py                   # Layer-wise probing + probe bank training
│   ├── geometry.py                  # OOD vs BOUNDARY geometry classification
│   ├── remediation.py               # Rule-based remediation + RAG history
│   └── entanglement.py              # Cross-layer similarity + probing correlation
│
├── stores/
│   ├── tag_history_store.py         # Cache of previously seen failure embeddings
│   └── failure_history_store.py     # Dual FAISS pools: failure + success
│
├── dashboard/
│   ├── app.py                       # Streamlit entry point (5 tabs)
│   ├── components/
│   │   ├── overview.py              # Plain-English landing page
│   │   ├── probing_view.py          # Layer probe accuracy chart
│   │   ├── entanglement_view.py     # Entanglement scores + correlation panel
│   │   ├── analytics.py             # Analytics tab
│   │   ├── detail_page.py           # Single event detail view
│   │   ├── grid_view.py             # Event grid / failure review queue
│   │   ├── failure_library.py       # Failures grouped by tag
│   │   └── audit_log.py             # Reviewer action log
│   ├── data/
│   │   ├── schemas.py               # Pydantic Event schema
│   │   └── store.py                 # EventStore persistence
│   └── evaluation/                  # Metrics, baselines, comparison harness
│
└── tests/
    ├── test_evaluation.py
    └── test_failure_history_store.py
```

---

## Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `SAMPLE_SIZE` | `1000` | Images loaded from ImageNet-A |
| `QUERY_SIZE` | `1000` | Images processed per pipeline run |
| `MODEL_NAME` | `clip-ViT-B-32` | CLIP model variant |
| `FAILURE_CONFIDENCE_THRESHOLD` | `0.50` | Heuristic fallback (GT label used when available) |
| `CLIP_HIGH_ENTROPY_THRESHOLD` | `2.1` | Entropy above this → failure candidate |
| `PROBE_LAYERS` | `[0..11]` | ViT layers to probe |
| `OOD_DISTANCE_THRESHOLD` | `0.50` | Mean neighbour distance → OOD |
| `BOUNDARY_DISTANCE_THRESHOLD` | `0.30` | Neighbourhood purity threshold → BOUNDARY |
| `GEOMETRY_K_NEIGHBOURS` | `20` | K for neighbourhood analysis |
| `EARLY_LAYER_THRESHOLD` | `3` | Layers 0–3 considered early (low-level) |
| `LATE_LAYER_THRESHOLD` | `9` | Layers 9+ considered late (semantic) |
| `ENTANGLEMENT_MAX_IMAGES` | `200` | Images for activation extraction |
| `IMAGE_FOLDER` | `images/` | Source images directory |
| `BATCH_OUTPUT_PATH` | `batch_results.json` | Pipeline output path |

---

## References

**Dataset**: Hendrycks et al. (2021). *Natural Adversarial Examples*. CVPR 2021. [arXiv:1907.07174](https://arxiv.org/abs/1907.07174)

**Entanglement analysis**: Madasu et al. (2024). *Quantifying and Enabling the Interpretability of CLIP-like Models*. [arXiv:2409.06579](https://arxiv.org/abs/2409.06579)

**CLIP**: Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021.