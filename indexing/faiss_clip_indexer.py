"""
Image Similarity Search Engine using CLIP + FAISS

Supports:
- Text-to-Image search
- Image-to-Image search
"""

import os
import glob
import faiss
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

import config


# Limit FAISS to one thread
faiss.omp_set_num_threads(1)


# -----------------------------
# CONFIG
# -----------------------------
index_path = config.INDEX_PATH     # where FAISS index will be saved
top_k = config.TOP_K


# -----------------------------
# Load CLIP Model
# -----------------------------
def load_clip_model():
    print("Loading CLIP model")
    model = SentenceTransformer(config.MODEL_NAME)
    return model



def generate_clip_embeddings(data_dict, model, alpha=0.7):

    """
    Generate multimodal embeddings (image + text) for a set of images.
    Each embedding is a weighted combination of the image and its first caption.

    Parameters:
    data_dict : dict
        Dictionary generated using the coco_downloader.py script 
    model : object
        CLIP-like model with an encode method for images (PIL.Image) and text (str).
    alpha : float, optional (default=0.7)
        Weight for the image embedding. Text embedding weight is (1 - alpha).

    Returns:
    embeddings : np.ndarray
        Array of combined embeddings for all successfully processed images.
    valid_image_paths : list of str
        List of image paths corresponding to generated embeddings.
    """

    print("Generating multimodal (image + text) embeddings...")

    embeddings = []
    valid_image_paths = []

    for item in data_dict.values():
        try:
            image = Image.open(item['image_path']).convert("RGB")
            caption_list = item.get('captions', [])
            if not caption_list:
                print(f"No captions for {item['image_path']}, skipping.")
                continue
            caption = caption_list[0]  # use the first caption

            # Generate embeddings
            image_embedding = model.encode(image)
            text_embedding = model.encode(caption)

            # Weighted fusion
            combined_embedding = alpha * image_embedding + (1 - alpha) * text_embedding

            embeddings.append(combined_embedding)
            valid_image_paths.append(item['image_path'])

        except Exception as e:
            print(f"Error processing {item['image_path']}: {e}")

    return np.array(embeddings), valid_image_paths


# -----------------------------
# Create FAISS Index
# -----------------------------
def create_faiss_index(data_dict, embeddings, output_path):
    """
    Create a FAISS index for embeddings and save it along with image paths.

    Parameters:
    data_dict : dict
        Original data dictionary. Keys are IDs; each value has 'image_path'.
    embeddings : np.ndarray
        Array of embeddings corresponding to the images.
    output_path : str
        File path to save the FAISS index.

    Returns:
    index : faiss.IndexIDMap
        FAISS index object with normalized embeddings.
    """
    print("Creating FAISS index")

    embeddings = np.array(embeddings, dtype=np.float32)
    dimension = embeddings.shape[1]

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)

    # Create index
    index = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIDMap(index)

    ids = np.arange(len(embeddings))
    index.add_with_ids(embeddings, ids)

    # Save index
    faiss.write_index(index, output_path)

    # Save corresponding image paths
    with open(output_path + ".paths", "w") as f:
        for item in data_dict.values():
            f.write(item['image_path'] + "\n")

    print(f"Index saved to {output_path}")
    return index


# -----------------------------
# Load FAISS Index
# -----------------------------
def load_faiss_index(index_path):
    """
    Load a FAISS index and its associated image paths from disk.

    Parameters:
    index_path : str
        File path to the saved FAISS index (without the '.paths' extension).

    Returns:
    index : faiss.Index
        The loaded FAISS index.
    image_paths : list of str
        List of image file paths corresponding to the embeddings in the index.
    """
    print("Loading FAISS index")

    index = faiss.read_index(index_path)

    with open(index_path + ".paths", "r") as f:
        image_paths = [line.strip() for line in f]

    return index, image_paths

# -----------------------------
# MAIN PIPELINE
# -----------------------------
if __name__ == "__main__":
    import pickle
    from imagenet_loader import extract_data

    # Load metadata if already built, otherwise build it
    if os.path.exists("image_metadata.pkl"):
        with open("image_metadata.pkl", "rb") as f:
            data_dict = pickle.load(f)
    else:
        data_dict = extract_data()
        with open("image_metadata.pkl", "wb") as f:
            pickle.dump(data_dict, f)

    model = load_clip_model()
    embeddings, image_paths = generate_clip_embeddings(data_dict, model)
    index = create_faiss_index(data_dict, embeddings, index_path)
    print("[Indexer] Ready. Run: python pipeline.py")