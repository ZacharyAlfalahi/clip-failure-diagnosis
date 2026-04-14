# Agent-Orchestrated RAG Annotation for Vision Datasets

Retrieval-augmented tagging system for COCO vision dataset images. Retrieves similar historical images via CLIP embeddings + FAISS, then uses an LLM to propose schema-constrained failure mode tags with evidence.

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
pip install -r dashboard/requirements.txt
```

### 2. Install Ollama

Linux/macOS:
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Windows:
```bash
irm https://ollama.com/install.ps1 | iex
```

### 3. Pull the LLM model

```bash
ollama pull llama3.2
ollama serve   # keep running in a separate terminal
```

---

## Running the Pipeline

Run all commands from the project root (`swegp/`):

```bash
# 1. Download 1000 COCO images and extract metadata
python coco_downloader.py

# 2. Generate CLIP embeddings and build FAISS index
python -m indexing.faiss_clip_indexer

# 3. Run batch tagging pipeline (processes up to QUERY_SIZE images)
python pipeline.py

# 4. Convert pipeline output to dashboard schema
python pipeline_to_dashboard.py batch_results.json -o events.json --metadata image_metadata.pkl

# 5. Launch the human review dashboard
streamlit run dashboard/app.py        # opens at http://localhost:8501
```

### Optional: Online Diagnosis API

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
# POST /diagnose with an image file for real-time failure diagnosis
```

---

## Generated Files

| Step | File(s) | Description |
|------|---------|-------------|
| `coco_downloader.py` | `image_metadata.pkl`, `images/` | Metadata dict + downloaded images |
| `faiss_clip_indexer` | `vector.index`, `vector.index.paths` | FAISS index + image path mapping |
| `pipeline.py` | `batch_results.json`, `tag_history.pkl` | Raw tagging results + history cache |
| `pipeline_to_dashboard.py` | `events.json` | Dashboard-ready event records |

---

## Project Structure

```
swegp/
├── config.py                    # Central config (thresholds, paths, model names)
├── schemas.py                   # Data models and failure mode tag vocabulary
├── coco_downloader.py           # Downloads COCO-2017 dataset via FiftyOne
├── pipeline.py                  # Main batch tagging and failure audit pipeline
├── pipeline_to_dashboard.py     # Converts batch_results.json → events.json
├── api.py                       # FastAPI server for online diagnosis
│
├── indexing/
│   ├── faiss_clip_indexer.py    # CLIP embeddings + FAISS index creation
│   └── retrieval.py             # Image-to-image similarity search
│
├── inference/
│   ├── llm_client.py            # Ollama LLM interface
│   └── model_runner.py          # Signal extraction (CLIP, SAM, entropy, disagreement)
│
├── stores/
│   ├── tag_history_store.py     # Cache of previously tagged images
│   └── failure_history_store.py # Failure/success pools for contrastive auditing
│
├── tagging/
│   └── rag_tagger.py            # RAG pipeline: retrieval → prompt → LLM → validation
│
├── dashboard/
│   ├── app.py                   # Streamlit entry point
│   ├── agent.py                 # Decision routing and confidence logic
│   ├── components/              # UI widgets (sidebar, analytics, failure library)
│   ├── data/                    # Event schema and persistence
│   └── evaluation/              # Metrics and baselines
│
└── tests/                       # pytest suite
```

---

## Configuration

Key settings in [`config.py`](config.py):

| Variable | Default | Description |
|----------|---------|-------------|
| `SAMPLE_SIZE` | 1000 | Images to download and index |
| `QUERY_SIZE` | 100 | Images to process per pipeline run |
| `MODEL_NAME` | `clip-ViT-B-32` | CLIP model variant |
| `TOP_K` | 3 | Neighbours retrieved per query |
| `THRESHOLD` | 0.70 | Min similarity to trigger LLM tagging |
| `TAG_HISTORY_THRESHOLD` | 0.80 | Min similarity to reuse a cached tag |
| `LLM_MODEL_NAME` | `llama3.2` | Ollama model |

---

## Failure Mode Tag Vocabulary

`OUT_OF_DISTRIBUTION`, `BOUNDARY_FAILURE`, `FINE_GRAINED_CONFUSION`, `OCCLUSION_FAILURE`, `SCALE_FAILURE`, `MULTI_MODEL_DISAGREEMENT`

---

## Pipeline Decision Flow

For each image:

1. **History check** — if a similar previously-tagged image exists (similarity ≥ `TAG_HISTORY_THRESHOLD`), inherit its tags
2. **FAISS retrieval** — fetch top-`K` nearest neighbours from the vector index
3. **LLM tagging** — if top neighbour similarity ≥ `THRESHOLD`, call Ollama to propose tags with evidence
4. **Low similarity** — store neighbours only; flag for human review
