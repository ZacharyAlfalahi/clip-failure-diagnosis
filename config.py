# Config for coco downloader
SAMPLE_SIZE = 1000  # images downloaded/indexed for retrieval
QUERY_SIZE = 100    # images actually processed through pipeline
MODEL_NAME = "clip-ViT-B-32"

# Config for clip embeddings and faiss indexing

INDEX_PATH = "./vector.index"     # where FAISS index will be saved
TOP_K = 3

# for retrieval 
QUERY_IMAGE_PATH = "./images/" #sample image path for testing 

# similarity threshold 
THRESHOLD = 0.70
LLM_MODEL_NAME = "llama3.2"
TAGS_OUTPUT_PATH = "tags.json"

# Historical retrieval 
TAG_HISTORY_PATH = "tag_history.pkl"   # where the store is persisted
TAG_HISTORY_THRESHOLD = 0.80  