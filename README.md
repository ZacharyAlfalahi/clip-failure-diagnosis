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

