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
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer


# -----------------------------
# CONFIG
# -----------------------------
IMAGES_PATH = "./images"          # path to your image dataset
INDEX_PATH = "./vector.index"     # where FAISS index will be saved
TOP_K = 5


# -----------------------------
# STEP 1 — Load CLIP Model
# -----------------------------
def load_clip_model():
    print("Loading CLIP model...")
    model = SentenceTransformer("clip-ViT-B-32")
    return model


# -----------------------------
# STEP 2 — Generate Embeddings
# -----------------------------
def generate_clip_embeddings(images_path, model):
    print("Generating image embeddings...")
    
    image_paths = glob.glob(
        os.path.join(images_path, "**/*.jpg"),
        recursive=True
    )

    embeddings = []

    for img_path in image_paths:
        try:
            image = Image.open(img_path).convert("RGB")
            embedding = model.encode(image)
            embeddings.append(embedding)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

    return np.array(embeddings), image_paths


# -----------------------------
# STEP 3 — Create FAISS Index
# -----------------------------
def create_faiss_index(embeddings, image_paths, output_path):
    print("Creating FAISS index...")

    dimension = embeddings.shape[1]

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(dimension)  # Inner product (cosine if normalized)
    index = faiss.IndexIDMap(index)

    ids = np.arange(len(embeddings))
    index.add_with_ids(embeddings.astype(np.float32), ids)

    # Save index
    faiss.write_index(index, output_path)

    # Save image paths
    with open(output_path + ".paths", "w") as f:
        for path in image_paths:
            f.write(path + "\n")

    print(f"Index saved to {output_path}")
    return index


# -----------------------------
# STEP 4 — Load FAISS Index
# -----------------------------
def load_faiss_index(index_path):
    print("Loading FAISS index...")

    index = faiss.read_index(index_path)

    with open(index_path + ".paths", "r") as f:
        image_paths = [line.strip() for line in f]

    return index, image_paths


# -----------------------------
# STEP 5 — Retrieve Images
# -----------------------------
def retrieve_similar_images(query, model, index, image_paths, top_k=3):

    # Check if query is image
    if isinstance(query, str) and query.lower().endswith(
        (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff")
    ):
        query_input = Image.open(query).convert("RGB")
    else:
        query_input = query  # text query

    query_embedding = model.encode(query_input)
    query_embedding = np.array(query_embedding).astype(np.float32).reshape(1, -1)

    # Normalize for cosine similarity
    faiss.normalize_L2(query_embedding)

    distances, indices = index.search(query_embedding, top_k)

    retrieved_images = [image_paths[int(idx)] for idx in indices[0]]

    return query_input, retrieved_images, distances[0]


# -----------------------------
# STEP 6 — Visualize Results
# -----------------------------
def visualize_results(query, retrieved_images):

    plt.figure(figsize=(15, 5))

    # Show query
    plt.subplot(1, len(retrieved_images) + 1, 1)

    if isinstance(query, Image.Image):
        plt.imshow(query)
        plt.title("Query Image")
    else:
        plt.text(0.5, 0.5, query, fontsize=15, ha="center")
        plt.title("Query Text")

    plt.axis("off")

    # Show retrieved images
    for i, img_path in enumerate(retrieved_images):
        plt.subplot(1, len(retrieved_images) + 1, i + 2)
        img = Image.open(img_path)
        plt.imshow(img)
        plt.title(f"Match {i+1}")
        plt.axis("off")

    plt.show()


# -----------------------------
# MAIN PIPELINE
# -----------------------------
if __name__ == "__main__":

    model = load_clip_model()

    # Create index if it doesn't exist
    if not os.path.exists(INDEX_PATH):
        embeddings, image_paths = generate_clip_embeddings(IMAGES_PATH, model)
        index = create_faiss_index(embeddings, image_paths, INDEX_PATH)
    else:
        index, image_paths = load_faiss_index(INDEX_PATH)

    # -------------------------
    # Example 1 — Text Query
    # -------------------------
    text_query = "a dog playing in the park"
    query, results, scores = retrieve_similar_images(
        text_query, model, index, image_paths, TOP_K
    )

    print("Text query results:")
    for r, s in zip(results, scores):
        print(f"{r} | score: {s:.4f}")

    visualize_results(query, results)

    # -------------------------
    # Example 2 — Image Query
    # -------------------------
    # image_query = "./images/sample.jpg"
    # query, results, scores = retrieve_similar_images(
    #     image_query, model, index, image_paths, TOP_K
    # )
    # visualize_results(query, results)
