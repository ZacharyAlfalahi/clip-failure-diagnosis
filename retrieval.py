from sentence_transformers import SentenceTransformer
from PIL import Image
import numpy as np
import pickle
import faiss
import matplotlib.pyplot as plt
import os
import faiss 

import config 

# Limit FAISS to one thread
faiss.omp_set_num_threads(1)

# Load the same model used for creating embeddings
model = SentenceTransformer(config.MODEL_NAME)
index_path = config.INDEX_PATH

# Load the FAISS index
index = faiss.read_index(index_path)
print(f'Loaded FAISS index with {index.ntotal} vectors')

# Load image metadata (mapping from index position to image_id and data)
with open('./image_metadata.pkl', 'rb') as f:
    image_metadata = pickle.load(f)

print(f'Loaded metadata for {len(image_metadata)} images')


def get_image_embedding(image_path):
    """
    Generate CLIP embedding for an input image
    
    Args:
        image_path: Path to the query image
        
    Returns:
        numpy array of the embedding
    """
    try:
        # Load and encode the image
        image = Image.open(image_path).convert('RGB')
        embedding = model.encode(image, convert_to_numpy=True)
        return embedding
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None
# -----------------------------
# Retrieve Images
# -----------------------------
def retrieve_similar_images(query, model, index, data_dict, top_k=3):
    """
    Retrieve top-k images similar to a query (image or text) using a FAISS index.

    Parameters:    
    query : str or PIL.Image
        Query image path, PIL.Image, or text string.
    model : object
        CLIP-like model with an `encode` method.
    index : faiss.IndexIDMap
        FAISS index containing image embeddings.
    data_dict : dict
        Original data dictionary. Keys are IDs; each value has 'image_path'.
    top_k : int, optional
        Number of similar images to retrieve (default is 3).

    Returns:
    query_input : PIL.Image or str
        The input used for the query (image or text).
    retrieved_items : list of dict
        List of dictionaries corresponding to the top-k retrieved images.
    distances : list of float
        Similarity scores of the top-k retrieved images.
    """
    # Load query if it's an image path
    if isinstance(query, str) and query.lower().endswith(
        (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff")
    ):
        query_input = Image.open(query).convert("RGB")
    else:
        query_input = query  # text query

    # Generate embedding
    query_embedding = model.encode(query_input)
    query_embedding = np.array(query_embedding).astype(np.float32).reshape(1, -1)
    
    # Normalize for cosine similarity 
    faiss.normalize_L2(query_embedding)

    # Search in FAISS
    distances, indices = index.search(query_embedding, top_k)

    # Retrieve items from the original dictionary
    all_items = list(data_dict.values())
    retrieved_items = [all_items[int(idx)] for idx in indices[0]]

    return query_input, retrieved_items, distances[0]

# -----------------------------
# Visualize Results
# -----------------------------
def visualize_results(query, retrieved_images):
    """
    Visualize a query (image or text) alongside retrieved images.

    Displays the query on the left and the retrieved images in a row to the right.

    Parameters:
    query : PIL.Image.Image or str
        The query to visualize. Can be an image or a text string.
    retrieved_images : list of str
        List of file paths to the retrieved images to display.

    Returns:    
        None
        The function displays a matplotlib figure and does not return anything.
    """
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


def display_results(results, query_image_path):
    """Display the retrieval results and the associated metadata in the terminal
        Note: this function is not being used currently but might be helpful in the future.
    """
    print("\n" + "="*80)
    print(f"Query Image: {query_image_path}")
    print(f"Top {len(results)} Similar Images:")
    print("="*80 + "\n")
    
    for rank, (image_id, similarity, img_data) in enumerate(results, 1):
        print(f"Rank {rank}:")
        print(f"  Image ID: {image_id}")
        print(f"  Similarity Score: {similarity:.4f}")
        print(f"  Image Path: {img_data.get('image_path', 'N/A')}")
        
        # Display captions if available
        captions = img_data.get('captions', [])
        if captions:
            print(f"  Caption:")
            print(f"{captions[0]}") # Show the first caption
        
        # Display detection info
        detections = img_data.get('detections', [])
        if detections:
            labels = [d['label'] for d in detections]
            unique_labels = list(set(labels))
            print(f"  Detected Objects ({len(detections)} total): {', '.join(unique_labels[:10])}")
        
        # Display metadata
        metadata = img_data.get('metadata', {})
        if metadata:
            print(f"  Image Size: {metadata.get('width')}x{metadata.get('height')}")
        
        print("-" * 80)

def save_results_to_file(results, query_image_path, output_file='retrieval_results.txt'):
    """Save retrieval results to a text file"""
    with open(output_file, 'w') as f:
        f.write(f"Image Retrieval Results\n")
        f.write(f"Query Image: {query_image_path}\n")
        f.write(f"Top {len(results)} Similar Images\n")
        f.write("="*80 + "\n\n")
        
        for rank, (image_id, similarity, img_data) in enumerate(results, 1):
            f.write(f"Rank {rank}:\n")
            f.write(f"  Image ID: {image_id}\n")
            f.write(f"  Similarity Score: {similarity:.4f}\n")
            f.write(f"  Image Path: {img_data.get('image_path', 'N/A')}\n")
            
            captions = img_data.get('captions', [])
            if captions:
                f.write(f"  Captions:\n")
                for i, caption in enumerate(captions, 1):
                    f.write(f"    {i}. {caption}\n")
            
            detections = img_data.get('detections', [])
            if detections:
                labels = [d['label'] for d in detections]
                unique_labels = list(set(labels))
                f.write(f"  Detected Objects: {', '.join(unique_labels)}\n")
            
            metadata = img_data.get('metadata', {})
            if metadata:
                f.write(f"  Image Size: {metadata.get('width')}x{metadata.get('height')}\n")
            
            f.write("-" * 80 + "\n")
    
    print(f"\nResults saved to {output_file}")

# Main execution
if __name__ == "__main__":
    # Get query image path from user
    query_image_path = config.QUERY_IMAGE_PATH
    
    # Get number of similar images to retrieve
    top_k = config.TOP_K
    
    # Retrieve similar images
    print("\nSearching for similar images...")
    query, results, scores = retrieve_similar_images(
        query_image_path, model, index, image_metadata, top_k=top_k)
    
    print(f"scores: {scores}") # scores for all matches in the terminal 
    
    result_paths = [item['image_path'] for item in results]
    visualize_results(query, result_paths)
