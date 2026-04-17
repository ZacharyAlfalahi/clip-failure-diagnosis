# TRACES: Towards Retrieval-Augmented Contrastive Explanation of Scene Failures

Retrieval-augmented failure auditing system for vision foundation models (CLIP, SAM, GroundingDINO) on COCO images. Detects, diagnoses, and catalogues where large vision models fail using contrastive RAG and scene consistency analysis.

## Architecture

```
Image -> CLIP + SAM + GroundingDINO -> Scene Consistency Score -> Failure Candidate?
  └─ Yes -> Contrastive RAG (failure vs success neighbors) -> AuditResult -> Failure Library
  └─ No  -> Recorded as no_failure_detected, no LLM call
```

---

## Hardware Requirements

The pipeline runs three heavyweight vision models simultaneously. A GPU is strongly recommended. The current setup is designed for lab GPU machines (tested on CUDA 13.0). CPU-only is possible using `STUB_MODELS=true` for development but real inference requires a GPU.

---

## Setup

### 1. Create a virtual environment

```bash
cd swegp
python -m venv venv
source venv/bin/activate
```

### 2. Install base requirements

```bash
pip install -r requirements.txt
pip install -r dashboard/requirements.txt
```

### 3. Install PyTorch with CUDA support

Check your CUDA version first:
```bash
nvidia-smi
```

Then install the matching torchvision build (replace `cu130` with your version, e.g. `cu118`, `cu121`):
```bash
pip install torchvision --index-url https://download.pytorch.org/whl/cu130
```

### 4. Install Segment Anything Model (SAM)

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

Optional SAM dependencies (recommended):
```bash
pip install opencv-python pycocotools matplotlib onnxruntime onnx
```

### 5. Install GroundingDINO

GroundingDINO is loaded via HuggingFace Transformers. No manual compilation required. Weights are downloaded automatically on first run. No extra installation step needed.

### 6. Set up Groq API key

The pipeline uses Groq to run the RAG tagger LLM at high speed for free.

1. Sign up at [console.groq.com](https://console.groq.com)
2. Generate an API key
3. Export it in your shell (add to `~/.bashrc` to make it permanent):

```bash
export GROQ_API_KEY=your_key_here
```

---

## Running the Pipeline

### First time setup (run once)

```bash
python coco_downloader.py           # download COCO images and build image_metadata.pkl
python faiss_clip_indexer.py        # build FAISS vector index
python model_runner.py --overwrite  # compute model signals and write to metadata
                                    # use --overwrite when running the new pipeline
                                    # for the first time so metadata is fully updated
```

### Running the pipeline

```bash
python pipeline.py                  # run failure auditing on all images
```

### Subsequent runs (after first setup)

```bash
python model_runner.py              # update signals for new images only (no --overwrite)
python pipeline.py
```

> **Note:** Use `config.py` to control how many images to process. `QUERY_SIZE` is currently set to 5 for testing. Increase this for full runs.

---

## Development Mode (no GPU required)

Use stub mode to run the full pipeline with randomly sampled signals. No real model inference is performed. Useful for testing pipeline logic and the dashboard without a GPU:

```bash
STUB_MODELS=true python model_runner.py --stub  # populate metadata with stub signals
STUB_MODELS=true python pipeline.py             # run pipeline with stub signals
```

---

## Testing

Run the standalone end-to-end test to verify the failure auditing path works correctly without running real model inference. Tests all 6 stages: signal validation, severity computation, contrastive retrieval, RAG tagger, agent routing, and history lookup.

```bash
python test_pipeline.py           # single run — tests stages 1 to 5
python test_pipeline.py --runs 2  # two runs — also verifies failure index history lookup
```

---

## Files

| File | Description |
|------|-------------|
| `config.py` | All thresholds, paths, and model settings |
| `coco_downloader.py` | Downloads COCO 2017 images and builds `image_metadata.pkl` |
| `faiss_clip_indexer.py` | Generates CLIP embeddings and builds FAISS indexes (main, failure, success) |
| `model_runner.py` | Runs CLIP, SAM, and GroundingDINO on each image, computes scene consistency score |
| `pipeline.py` | Batch runner that routes images to failure audit or no_failure_detected path |
| `rag_tagger.py` | Dual-evidence RAG tagger using contrastive failure and success neighbors |
| `schemas.py` | Dataclasses: `ModelSignals`, `AuditResult`, `EventSummary`, `FailureMode` |
| `llm_client.py` | Groq API client (OpenAI-compatible) |
| `retrieval.py` | FAISS similarity search helpers |
| `test_pipeline.py` | Standalone end-to-end test for the failure auditing path |
| `dashboard/app.py` | Streamlit dashboard (not yet updated for TRACES) |
| `sam_vit_b_01ec64.pth` | SAM checkpoint (downloaded manually, not in repo) |

---

## Failure Mode Vocabulary

The RAG tagger assigns one or more of these tags to each failure candidate:

| Tag | Description |
|-----|-------------|
| `CROWDING_FAILURE` | Scene too dense for reliable detection |
| `SCALE_MISMATCH` | Objects too small for model resolution |
| `OCCLUSION_FAILURE` | Partially visible objects confuse detection |
| `LOW_TEXTURE_REGION` | Blurry or low-frequency content |
| `BOUNDARY_AMBIGUITY` | Overlapping regions cause SAM fragmentation |
| `FINE_GRAINED_CONFUSION` | Taxonomically similar categories |
| `DISTRIBUTION_SHIFT` | Scene type underrepresented in training |
| `ZERO_SHOT_CONFUSION` | Model uncertain between top labels |
| `NOVEL_CATEGORY` | Object class outside training vocabulary |
| `LIGHTING_EXTREME` | Overexposed, underexposed, or flat lighting |

---

## Configuration

Key settings in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `QUERY_SIZE` | `5` | Number of images to process per batch |
| `SCENE_CONSISTENCY_FAIL_THRESHOLD` | `0.99` | Score below which image is a failure candidate |
| `CLIP_HIGH_ENTROPY_THRESHOLD` | `2.1` | CLIP entropy above which clip_entropy_fail triggers |
| `CLIP_LOW_MARGIN_THRESHOLD` | `0.02` | CLIP margin below which clip_margin_fail triggers |
| `SAM_MEAN_IOU_THRESHOLD` | `0.65` | SAM self-consistency below which structure check fails |
| `COVERAGE_DETECTION_RATIO_MAX` | `10` | Max SAM to DINO ratio before coverage check fails |
| `DINO_LOW_CONFIDENCE_THRESHOLD` | `0.3` | DINO confidence below which low_detection_confidence triggers |
| `LLM_MODEL_NAME` | `llama-3.3-70b-versatile` | Groq model used for RAG tagger |

---

## TODO

### 1. Dashboard / Frontend

The dashboard (`dashboard/app.py`) has not been updated to reflect the TRACES pipeline changes. It still displays the original annotation system UI. 

### 2. Evaluation - Finding Difficult Cases

The current test set is 5 random COCO images, most of which the models handle without difficulty. To properly evaluate TRACES the pipeline needs to be run on images that genuinely stress foundation models. Three strategies are planned:

**Strategy 1: Filter COCO for known hard cases**

Rather than sampling COCO randomly, filter `image_metadata.pkl` for images that are structurally difficult: scenes with more than 15 detected objects (crowding), images containing bounding boxes smaller than 1% of the image area (scale mismatch), and images with more than 6 unique object categories (semantic complexity). These are documented failure conditions for CLIP, SAM, and GroundingDINO and should produce a much higher failure candidate rate than random sampling.

**Strategy 2: Image augmentations that break models**

Apply targeted augmentations to existing COCO images to synthetically induce known failure modes. Gaussian blur (`radius=4`) induces `LOW_TEXTURE_REGION` and `BOUNDARY_AMBIGUITY`. Extreme brightness reduction (`factor=0.15`) induces `LIGHTING_EXTREME`. Heavy noise induces `DISTRIBUTION_SHIFT`. Edge cropping removes context that DINO relies on for detection. This approach has the academic advantage that the ground truth failure cause is known, allowing direct validation of whether TRACES causal explanations match the actual cause.

**Strategy 3: Out-of-distribution images**

Add a small set of images from domains CLIP, SAM, and GroundingDINO were not trained on. Good candidates include medical images (X-rays, ultrasounds) where SAM boundary detection breaks on soft tissue, satellite and aerial imagery where unusual viewpoints defeat DINO, abstract art and textures where CLIP has no semantic anchor, and night photography where all three models degrade significantly. Even 50 to 100 OOD images alongside the COCO set would provide a strong in-distribution vs out-of-distribution comparison for the evaluation chapter.
