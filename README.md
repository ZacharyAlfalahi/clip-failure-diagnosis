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
- `.env`: API keys (gitignored)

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

