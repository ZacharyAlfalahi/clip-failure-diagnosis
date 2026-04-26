# Foundation Model Failure Auditing Pipeline

An agent-orchestrated retrieval-augmented pipeline for systematically detecting, diagnosing, and cataloguing failure modes in foundation vision models (CLIP, SAM, GroundingDINO). The system turns black-box model behaviour into structured, actionable intelligence that practitioners can use to improve model performance, reduce risk, and meet regulatory requirements.

---

## How It Works

For each image, the pipeline:

1. **Extracts model signals** — CLIP confidence, entropy, neighbourhood purity; SAM IoU, stability, and fragmentation index; GroundingDINO detection confidence, count, box entropy, localization stability, and CLIP label agreement; plus cross-model disagreement scores
2. **Splits images** — high-confidence images go into the success pool for benchmarking and contrastive retrieval; low-confidence or inconsistent images enter the failure pipeline
3. **Runs a 3-stage failure agent**:
   - **Stage 1 (Known Failure)** — vector-index lookup against confirmed past failures; auto-tags if similarity exceeds threshold
   - **Stage 2 (RAG Diagnosis)** — retrieves similar failures and contrastive successes, calls a local Ollama LLM to produce a structured causal explanation
   - **Stage 3 (Novel Failure)** — no close neighbours → routes to human experts for inspection and potential taxonomy expansion
4. **Records a traceable decision path** — routing logic, thresholds triggered, retrieved evidence, and a confidence score
5. **Surfaces results in a Streamlit dashboard** — triage queue, detail inspection, failure library, analytics (including DINO signal breakdowns), and audit log

Human reviewers approve, edit, or reject diagnoses. Confirmed failures are added back to the failure pool so the system learns over time.

---

## Failure Mode Taxonomy

| Tag | Class | Models | Trigger |
|---|---|---|---|
| `ZERO_SHOT_CONFUSION` | Distribution | CLIP, DINO | Low confidence + high entropy across all models |
| `BOUNDARY_AMBIGUITY` | Boundary | SAM | High boundary pixel ratio; ambiguous or low-contrast edges |
| `FINE_GRAINED_CONFUSION` | Semantic | CLIP | Embedding in low-purity neighbourhood of similar subcategories |
| `OCCLUSION_FAILURE` | Structural | SAM | Mask fragmentation caused by object occlusion |
| `SCALE_MISMATCH` | Structural | CLIP, SAM | Performance degradation on very small or very large objects |
| `LOW_TEXTURE_REGION` | Surface | CLIP, SAM, DINO | Low-texture surfaces reduce all model confidence |
| `LIGHTING_EXTREME` | Environmental | CLIP, SAM | Extreme over/under-exposure degrades feature extraction |
| `CROWDING_FAILURE` | Structural | DINO | Dense scenes exceed DINO detection capacity |

GroundingDINO signals now drive `CROWDING_FAILURE` and contribute to `ZERO_SHOT_CONFUSION` and `LOW_TEXTURE_REGION` tagging decisions.

---

## Setup

### 0. Activate the virtual environment

All commands below assume the project's virtual environment is active. From the project root:

```bash
source .venv/bin/activate
```

### 1. Install dependencies

```bash
bash install.sh
```

This installs `requirements.txt` first, then installs `segment-anything` and `groundingdino` from source with `--no-build-isolation` (required because their `setup.py` calls pip internally). Ensure `git` is available.

**Verify the install**. The pipeline degrades silently if SAM or GroundingDINO fail to import, so confirm both are reachable from the active venv before running anything:

```bash
python -c "from segment_anything import sam_model_registry; print('SAM ok')"
python -c "from groundingdino.util.inference import load_model; print('DINO ok')"
```

If either import fails, re-run `bash install.sh` (or, manually, the line that installs that package with `--no-build-isolation`).

### 2. Install and run Ollama

Install Ollama (Linux):

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Start the daemon and pull the default model:

```bash
ollama serve            # leave running in a separate shell
ollama pull llama3.2
```

The pipeline talks to Ollama at `http://localhost:11434/v1` via its OpenAI-compatible API and requires no API key. The default model is `llama3.2`.

### 3. Download the SAM checkpoint

```bash
curl -L -o sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

### 4. Download the GroundingDINO checkpoint

```bash
curl -L -o groundingdino_swint_ogc.pth https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
```

---

## Running the Pipeline

All commands should be run from the project root (`swegp/`).

```bash
# 1. Download 1000 COCO images and extract metadata
python coco_downloader.py

# 2. Generate CLIP embeddings and build FAISS index
python -m indexing.faiss_clip_indexer

# 3. Run both pipelines concurrently (tag + audit) and write batch_results.json
python pipeline.py

# 4. Convert pipeline output to dashboard schema
python pipeline_to_dashboard.py batch_results.json -o events.json --metadata image_metadata.pkl

# 5. Launch the human review dashboard
streamlit run dashboard/app.py        # opens at http://localhost:8501
```

`pipeline.py` runs the RAG tagging pipeline and the failure audit pipeline simultaneously using a thread pool, merges their outputs by image path, and overwrites `batch_results.json` with a single unified result set. There is no `--mode` flag.

### Optional: Online Diagnosis API

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
# POST /diagnose   — upload an image for real-time failure diagnosis
# GET  /health     — check model load status
```

---

## Generated Files

| Step | File(s) | Description |
|------|---------|-------------|
| `coco_downloader.py` | `image_metadata.pkl`, `images/` | Metadata dict + downloaded images |
| `faiss_clip_indexer` | `vector.index`, `vector.index.paths` | FAISS index + image path mapping |
| `pipeline.py` | `batch_results.json` | Merged tagging + audit results |
| `pipeline.py` (audit) | `failure_vector.index`, `success_vector.index` | Failure and success FAISS pools |
| `pipeline_to_dashboard.py` | `events.json` | Dashboard-ready event records |
| Dashboard (reviews) | `review_actions.json` | Persistent reviewer action log |

---

## Project Structure

```
swegp/
├── config.py                    # Central config (thresholds, paths, model names)
├── schemas.py                   # Data models and failure mode taxonomy
├── coco_downloader.py           # Downloads COCO-2017 dataset via FiftyOne
├── pipeline.py                  # Coordinator: runs tag + audit concurrently
├── pipeline_tag.py              # RAG tagging pipeline (CLIP + FAISS + Ollama LLM)
├── pipeline_audit.py            # Failure audit pipeline (CLIP + SAM + DINO + Ollama LLM)
├── pipeline_to_dashboard.py     # Converts batch_results.json → events.json
├── api.py                       # FastAPI server for online diagnosis
│
├── indexing/
│   ├── faiss_clip_indexer.py    # CLIP embeddings + FAISS index creation
│   └── retrieval.py             # Image-to-image similarity search
│
├── inference/
│   ├── llm_client.py            # Ollama LLM interface (OpenAI-compatible)
│   └── model_runner.py          # Signal extraction: CLIP, SAM, GroundingDINO
│
├── stores/
│   ├── tag_history_store.py     # Cache of previously tagged images
│   └── failure_history_store.py # Dual FAISS pools: failure + success
│
├── tagging/
│   └── rag_tagger.py            # RAG pipeline: prompt → LLM → validation
│
├── dashboard/
│   ├── app.py                   # Streamlit entry point (6 views)
│   ├── agent.py                 # 3-stage agent pipeline + failure routing
│   ├── components/              # UI widgets (grid, detail, analytics, library, audit)
│   ├── data/                    # Event schema (Pydantic) and EventStore persistence
│   └── evaluation/              # Metrics, baselines, comparison harness
│
└── tests/                       # pytest suite
    ├── test_model_runner.py
    ├── test_rag_tagger.py
    ├── test_failure_history_store.py
    └── test_evaluation.py
```

---

## Configuration

Key settings in [`config.py`](config.py):

| Variable | Default | Description |
|----------|---------|-------------|
| `SAMPLE_SIZE` | `1000` | Images to download and index |
| `QUERY_SIZE` | `100` | Images to process per pipeline run |
| `MODEL_NAME` | `clip-ViT-B-32` | CLIP model variant |
| `TOP_K` | `3` | Neighbours retrieved per query |
| `THRESHOLD` | `0.70` | Min similarity to trigger LLM tagging |
| `TAG_HISTORY_THRESHOLD` | `0.80` | Min similarity to reuse a cached tag |
| `LLM_MODEL_NAME` | `llama3.2` | Ollama model name |
| `FAILURE_CONFIDENCE_THRESHOLD` | `0.50` | Score below this → failure candidate |
| `KNOWN_FAILURE_THRESHOLD` | `0.85` | FAISS sim for auto-tag in Stage 1 |
| `SEVERITY_ESCALATION_THRESHOLD` | `0.70` | Severity above this escalates to human review |
| `SAM_CHECKPOINT` | `sam_vit_h_4b8939.pth` | SAM model checkpoint path |
| `DINO_CHECKPOINT_PATH` | `groundingdino_swint_ogc.pth` | GroundingDINO checkpoint path |
| `DINO_BOX_THRESHOLD` | `0.3` | Detection confidence threshold |
| `DINO_TEXT_THRESHOLD` | `0.25` | Text-grounding confidence threshold |
| `IMAGE_FOLDER` | `images/` | Source images directory |
| `BATCH_OUTPUT_PATH` | `batch_results.json` | Pipeline output path |

---

## Pipeline Decision Flow

### Concurrent execution (`python pipeline.py`)

`pipeline.py` loads shared artefacts (CLIP model, FAISS index, metadata) once, then runs the tagging and audit pipelines in parallel via `ThreadPoolExecutor`. Results are merged by image path into a single `batch_results.json`.

### Tagging pipeline (`pipeline_tag.py`)

For each image:

1. **History check** — if a previously-tagged similar image exists (similarity ≥ `TAG_HISTORY_THRESHOLD`), inherit its tags
2. **FAISS retrieval** — fetch top-K nearest neighbours
3. **LLM tagging** — if top neighbour similarity ≥ `THRESHOLD`, call Ollama with retrieved context to propose tags
4. **Low similarity** — store neighbours only; flag for human review

### Failure audit pipeline (`pipeline_audit.py`)

For each image:

1. **Signal extraction** — CLIP + SAM Tier 1 signals always; Tier 2 (including DINO) computed only for failure candidates
2. **Failure candidate check** — `clip_confidence < 0.50` OR `sam_iou_score < 0.50`
3. **Stage 1 (Known Failure)** — vector-index lookup; auto-tag if top failure similarity ≥ `KNOWN_FAILURE_THRESHOLD`
4. **Stage 2 (RAG Diagnosis)** — retrieve similar failures + contrastive successes; Ollama LLM produces causal diagnosis including DINO signal analysis
5. **Stage 3 (Novel Failure)** — no close neighbours → human review queue
6. **Severity escalation** — DINO low detection confidence and label agreement amplify severity; if severity > `SEVERITY_ESCALATION_THRESHOLD`, always routes to human review
