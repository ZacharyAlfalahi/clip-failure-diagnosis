# How To Run Everything

## Setup

1. Download requirements

```bash
cd swegp
pip install -r requirements.txt
pip install -r dashboard/requirements.txt
```

2. Download and install Ollama from the official website (https://ollama.com/download) or using terminal:

Linux/MacOS:
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Windows:
```bash
irm https://ollama.com/install.ps1 | iex
```

Once installed, add Ollama path to project path if working in a venv.

3. Download llama3.2

```bash
ollama pull llama3.2
```

## Running the pipeline and dashboard

Run from the project root directory (swegp):

```bash
python coco_downloader.py
python faiss_clip_indexer.py
python coco_downloader_test.py
python pipeline.py
python pipeline_to_dashboard.py batch_results.json -o events.json
streamlit run dashboard/app.py             # launches on localhost:8501
```


# Agent-Orchestrated RAG Annotation for Vision Datasets

Retrieval-augmented tagging system for COCO vision dataset images. Retrieves similar historical images via CLIP embeddings + FAISS, then uses an LLM to propose schema-constrained tags with evidence.

## Design Architecture

Query image -> CLIP embedding -> FAISS top-k retrieval -> LLM prompt -> Validated JSON tags


## Files

- `coco_downloader.py`: Downloads 500 COCO images with detections, segmentations, captions
- `faiss_clip_indexer.py`: Generates CLIP embeddings and builds FAISS vector index 
- `retrieval.py`: Retrieves top-k similar images from FAISS index 
- `schemas.py`: Data classes (`EventSummary`, `TaggingResult`) and `AllowedTag` vocabulary
- `llm_client.py`: OpenAI API client with JSON mode
- `rag_tagger.py`: Core pipeline: retrieval -> prompt building -> LLM call -> validation 
- `.env`: API keys

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:
```
OPENAI_API_KEY=your-key-here
```

## Data Pipeline (run once)

```bash
# Download COCO images
python coco_downloader.py 
# Generate CLIP embeddings + FAISS index       
python faiss_clip_indexer.py     
```

This produces `image_data.pkl`, `image_metadata.pkl`, and `image_faiss_index.bin`.

## Usage

```bash
python rag_tagger.py image.jpg --top-k 5 --model gpt-4o-mini --output result.json
```

Output:
```
Tags: ['CROWDED_SCENE', 'VEHICLE_DOMINANT']
Evidence IDs: [12345, 67890]
Summary: The scene contains many vehicles in a busy urban setting.
```

## Allowed Tag Vocabulary

`CROWDED_SCENE`, `SPARSE_SCENE`, `NEAR_DUPLICATE`, `RARE_COMPOSITION`, `OUTDOOR_SCENE`, `INDOOR_SCENE`, `VEHICLE_DOMINANT`, `PERSON_DOMINANT`

Note: Need to confirm tags with team

## Requirements from Parts (a) - (c)

1. Need 3 data files: `image_data.pkl`, `image_metadata.pkl`, and `image_faiss_index.bin`.
2. Need retrieval.py file with function `retrieve_similar_images`.

---

# CLIP + FAISS Image Retrieval Pipeline

The system on this branch:

1. Downloads the COCO dataset (via FiftyOne)
2. Generates CLIP image embeddings
3. Builds a FAISS vector index
4. Retrieves and visualizes top-K similar images

## Project Structure

### `config.py`

Central configuration file.

Defines shared variables such as:

* Dataset size
* Model name
* Index paths
* Top-K retrieval count


### `coco_downloader.py`

Uses the FiftyOne library to download the COCO 2017 dataset locally.

* Downloads into the local `fiftyone/` directory.
* Extracts image metadata.
* Creates:

  ```
  image_metadata.pkl
  ```

**You do NOT need to run this manually.**

It is automatically called inside `faiss_clip_indexer.py`.

### `faiss_clip_indexer.py`

Core indexing script.

Responsibilities:

* Loads images from COCO
* Generates CLIP embeddings
* Builds a FAISS index
* Saves:

```
vector.index
vector.index.paths
```

Output files:

* `vector.index` → Serialized FAISS index
* `vector.index.paths` → Mapping from vector position → image path

This script prepares everything required for retrieval.


### `retrieval.py`

Runs similarity search and visualization.

* Loads `vector.index`
* Embeds the query image
* Calls `retrieve_similar_images`
* Visualizes top-K results

This is the inference / demo script.


## How to Run (First Time Setup)

### Step 1 — Build the Index

```bash
python faiss_clip_indexer.py
```


---

### Step 2 — Run Retrieval

```bash
python retrieval.py
```


## Generated Files

After running the indexer, you should see:

```
vector.index
vector.index.paths
image_metadata.pkl
```

These files are required for retrieval.


## TODOS:

* If you would like to download a larger dataset size, change SAMPLE_SIZE in the config file. 
* The requirements need to be fixed. 
* Better directory structure (to be discussed).

