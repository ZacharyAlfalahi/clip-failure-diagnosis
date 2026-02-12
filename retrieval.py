from sentence_transformers import SentenceTransformer
from PIL import Image
import numpy as np
import pickle
import faiss

# Load the same model used for creating embeddings
model = SentenceTransformer("clip-ViT-B-32")

# Load the FAISS index
index = faiss.read_index('image_faiss_index.bin')
print(f'Loaded FAISS index with {index.ntotal} vectors')

# Load image metadata (mapping from index position to image_id and data)
with open('image_metadata.pkl', 'rb') as f:
    image_metadata = pickle.load(f)
    print(f'Loaded metadata for {len(image_metadata)} images')

# Load the full image_data dictionary
with open('image_data.pkl', 'rb') as f:
    image_data = pickle.load(f)
    print(f'Loaded full data for {len(image_data)} images')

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

def retrieve_similar_images(query_image_path, top_k=5):
    """
    Retrieve top-k most similar images from the FAISS vector database
    
    Args:
        query_image_path: Path to the query image
        top_k: Number of similar images to retrieve
        
    Returns:
        List of tuples: (image_id, similarity_score, image_data)
    """
    # Generate embedding for query image
    print(f"Generating embedding for query image: {query_image_path}")
    query_embedding = get_image_embedding(query_image_path)
    
    if query_embedding is None:
        return []
    
    # Normalize the query embedding (CLIP embeddings should be normalized for cosine similarity)
    query_embedding = query_embedding.reshape(1, -1).astype('float32')
    faiss.normalize_L2(query_embedding)
    
    # Search in FAISS index
    # Returns distances and indices of top-k nearest neighbors
    distances, indices = index.search(query_embedding, top_k)
    
    # Convert distances to similarity scores
    # FAISS with normalized vectors returns L2 distances
    # Cosine similarity = 1 - (L2_distance^2 / 2)
    similarities = 1 - (distances[0] ** 2) / 2
    
    # Get top-k results with full image data
    top_k_results = []
    for idx, similarity in zip(indices[0], similarities):
        if idx < len(image_metadata):
            image_id = image_metadata[idx]['image_id']
            img_data = image_data.get(image_id, {})
            top_k_results.append((image_id, float(similarity), img_data))
    
    return top_k_results

def display_results(results, query_image_path):
    """Display the retrieval results"""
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
            print(f"  Captions:")
            for i, caption in enumerate(captions[:3], 1):  # Show max 3 captions
                print(f"    {i}. {caption}")
        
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

def visualize_results(results, query_image_path):
    """
    Optional: Display query image and top results side by side
    Requires matplotlib
    """
    try:
        import matplotlib.pyplot as plt
        
        num_results = min(len(results), 6)  # Show query + top 5
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        # Display query image
        query_img = Image.open(query_image_path)
        axes[0].imshow(query_img)
        axes[0].set_title("Query Image")
        axes[0].axis('off')
        
        # Display top results
        for i, (image_id, similarity, img_data) in enumerate(results[:5], 1):
            img_path = img_data.get('image_path')
            if img_path:
                img = Image.open(img_path)
                axes[i].imshow(img)
                axes[i].set_title(f"Rank {i}\nSimilarity: {similarity:.3f}")
                axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('retrieval_visualization.png', dpi=150, bbox_inches='tight')
        print("Visualization saved to 'retrieval_visualization.png'")
        plt.show()
        
    except ImportError:
        print("matplotlib not available. Skipping visualization.")
    except Exception as e:
        print(f"Error creating visualization: {e}")

# Main execution
if __name__ == "__main__":
    # Get query image path from user
    query_image_path = input("Enter the path to your query image: ").strip()
    
    # Get number of similar images to retrieve
    try:
        top_k = int(input("How many similar images would you like to retrieve? (default: 5): ").strip() or 5)
    except ValueError:
        top_k = 5
    
    # Retrieve similar images
    print("\nSearching for similar images...")
    results = retrieve_similar_images(query_image_path, top_k=top_k)
    
    if not results:
        print("No results found. Please check your query image path and vector database.")
    else:
        # Display results
        display_results(results, query_image_path)
        
        # Optionally save results to file
        save_choice = input("\nWould you like to save these results to a file? (y/n): ").strip().lower()
        if save_choice == 'y':
            save_results_to_file(results, query_image_path)
        
        # Optionally visualize results
        viz_choice = input("\nWould you like to visualize the results? (y/n): ").strip().lower()
        if viz_choice == 'y':
            visualize_results(results, query_image_path)