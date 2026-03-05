# Config for coco downloader 
SAMPLE_SIZE = 10 # TODO: Change sample size to download more images (set to 10 for testing)
MODEL_NAME = "clip-ViT-B-32"

# Config for clip embeddings and faiss indexing

INDEX_PATH = "./vector.index"     # where FAISS index will be saved
TOP_K = 5

# for retrieval 
QUERY_IMAGE_PATH = "./images/sample.jpg" #sample image path for testing 