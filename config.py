# ---------------------------------------------------------------------------
# Dataset selection — set DATASET to switch between loaders
# ---------------------------------------------------------------------------
# "coco"      → use coco_downloader.py  (requires FiftyOne + internet)
# "objectnet" → use objectnet_loader.py (requires local ObjectNet download)
DATASET = "coco"

# ObjectNet local installation root (unused when DATASET = "coco").
# Expected structure: <OBJECTNET_PATH>/images/<class_name>/*.png
# Download from: https://objectnet.dev  (free, requires registration)
OBJECTNET_PATH = "./objectnet-1.0"

# Config for coco downloader
SAMPLE_SIZE = 5  # images indexed for retrieval
QUERY_SIZE =  5   # images processed through the batch pipeline
MODEL_NAME = "clip-ViT-B-32"

# Config for clip embeddings and faiss indexing

INDEX_PATH = "./vector.index"     # where FAISS index will be saved
TOP_K = 3

# Folder that pipeline.py discovers images from.
IMAGE_FOLDER = "./images"

# for retrieval
QUERY_IMAGE_PATH = "./images/" #sample image path for testing

# similarity threshold
THRESHOLD = 0.70
LLM_MODEL_NAME = "llama-3.1-8b-instant"
TAGS_OUTPUT_PATH = "tags.json"

# Historical retrieval
TAG_HISTORY_PATH = "tag_history.pkl"   # where the store is persisted
TAG_HISTORY_THRESHOLD = 0.80

# ---------------------------------------------------------------------------
# Phase 1: Foundation Model Failure Auditing — thresholds & configuration
# ---------------------------------------------------------------------------

# CLIP signal thresholds
CLIP_ZERO_SHOT_FAIL_THRESHOLD = 0.25   # top-1 confidence below this → zero_shot_fail
CLIP_EMBEDDING_ALPHA = 0.7             # image weight in multimodal fusion (existing)

# SAM model configuration
# Checkpoint download instructions are in the project README.
# Supported model types: "vit_b" (375 MB, fast), "vit_l" (1.2 GB), "vit_h" (2.5 GB, best)
SAM_CHECKPOINT_PATH = "./sam_vit_b_01ec64.pth"
SAM_MODEL_TYPE      = "vit_b"
# Device for SAM and GroundingDINO: "cpu" | "mps" (Apple Silicon) | "cuda"
SAM_DEVICE          = "cuda"
SAM_MEAN_IOU_THRESHOLD = 0.65

# GroundingDINO model configuration (loaded via HuggingFace transformers)
# Weights (~340 MB) are downloaded automatically from HuggingFace on first use.
DINO_CHECKPOINT = "IDEA-Research/grounding-dino-tiny"
DINO_DEVICE     = "cuda"

# SAM signal thresholds
SAM_NOISE_SIGMA = 0.01                 # Gaussian noise σ for self-consistency pass
SAM_BOUNDARY_EDGE_RATIO = 0.40        # edge pixel fraction above this → boundary ambiguous

# GroundingDINO signal thresholds
DINO_LOW_CONFIDENCE_THRESHOLD = 0.30  # max box confidence below this → low_detection_confidence
DINO_BOX_THRESHOLD = 0.25             # minimum box score passed to DINO inference
DINO_TEXT_THRESHOLD = 0.20            # minimum text score passed to DINO inference

# 10 prompt phrases used for GroundingDINO
# Each phrase is an object-grounded prompt fed to GroundingDINO
# to probe for specific failure modes. They are chosen to be
# detectable visual entities (objects, textures, relations),
# NOT abstract scene descriptors like "crowded scene".
DINO_PROMPT_PHRASES = [
    "person",                        # CROWDING_FAILURE — detects human presence/density
    "small object",                  # SCALE_MISMATCH — tests DINO on small instance detection
    "partially visible object",      # OCCLUSION_FAILURE — truncated or occluded entities
    "blurry object",                 # LOW_TEXTURE_REGION — low frequency visual content
    "overlapping objects",           # BOUNDARY_AMBIGUITY — region boundary confusion
    "animal",                        # FINE_GRAINED_CONFUSION — taxonomic ambiguity
    "vehicle",                       # DISTRIBUTION_SHIFT — object class coverage
    "text or signage",               # ZERO_SHOT_CONFUSION — symbol vs object boundary
    "food item",                     # NOVEL_CATEGORY — fine-grained out-of-vocab entities
    "background texture or pattern", # LIGHTING_EXTREME — textureless or flat regions
]

FAILURE_MODES = [
    "CROWDING_FAILURE",
    "SCALE_MISMATCH",
    "OCCLUSION_FAILURE",
    "LOW_TEXTURE_REGION",
    "BOUNDARY_AMBIGUITY",
    "FINE_GRAINED_CONFUSION",
    "DISTRIBUTION_SHIFT",
    "ZERO_SHOT_CONFUSION",
    "NOVEL_CATEGORY",
    "LIGHTING_EXTREME",
]

# Scene consistency thresholds
SPATIAL_SEMANTIC_THRESHOLD = 0.40     # cosine similarity below this → spatial_semantic_inconsistent
COVERAGE_DETECTION_RATIO_MAX = 10      # SAM/DINO ratio above this → coverage_detection_inconsistent
CLIP_HIGH_CONFIDENCE_THRESHOLD = 0.70 # used in structure_embedding_consistency check

CLIP_HIGH_ENTROPY_THRESHOLD = 2.1
CLIP_LOW_MARGIN_THRESHOLD = 0.02

# Failure candidate gate
SCENE_CONSISTENCY_FAIL_THRESHOLD = 0.67  # score below this → is_failure_candidate

# ---------------------------------------------------------------------------
# Phase 2: Dual FAISS audit indexes & RAG tagger
# ---------------------------------------------------------------------------

# Paths for the two audit indexes (alongside the existing vector.index)
FAILURE_INDEX_PATH = "./failure.index"
SUCCESS_INDEX_PATH = "./success.index"

# Schema version tag written into every audit record and LLM response
AUDIT_SCHEMA_VERSION = "v2"

# Maximum LLM retry attempts before routing to human review with rag_failed=True
RAG_AUDIT_MAX_RETRIES = 3

# Number of neighbors to retrieve from each audit index for contrastive prompting
CONTRASTIVE_K = 5

# ---------------------------------------------------------------------------
# Phase 3: Severity classification & agent controller routing
# ---------------------------------------------------------------------------

# Severity thresholds — individual flag counts and scene_consistency_score values
# (score values are structural: the only possible outputs are 0.0, 0.33, 0.67, 1.0)
SEVERITY_CRITICAL_MIN_FLAGS = 2      # >= this many individual failure flags → critical
SEVERITY_CRITICAL_SCORE     = 0.0   # scene_consistency_score == this → critical
SEVERITY_MODERATE_SCORE     = 0.33  # score == this (and not already critical) → moderate
SEVERITY_BORDERLINE_SCORE   = 0.67  # score == this with no flags → borderline

# Agent routing confidence gates for failure candidates
AUDIT_AUTO_ACCEPT_CONFIDENCE = 0.85  # strictly above → auto_accept (if all modes known)
AUDIT_REVIEW_CONFIDENCE_MIN  = 0.60  # [this, auto_accept] inclusive → pending_review

# Persistent storage for confirmed failure patterns and novel pool
FAILURE_LIBRARY_PATH  = "./failure_library.json"
NOVEL_POOL_PATH       = "./novel_pool.json"

# Near-match tolerance: library entry qualifies as a match if its
# scene_consistency_score is within this distance of the candidate's score
NOVEL_SCORE_TOLERANCE = 0.10