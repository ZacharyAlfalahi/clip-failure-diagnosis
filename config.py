# Config for coco downloader
SAMPLE_SIZE = 1000  # images downloaded/indexed for retrieval
QUERY_SIZE = 100    # images actually processed through pipeline
MODEL_NAME = "clip-ViT-B-32"

# Pipeline I/O
IMAGE_FOLDER = "images/"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
BATCH_OUTPUT_PATH = "batch_results.json"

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

# ---------------------------------------------------------------------------
# Failure auditing thresholds
# ---------------------------------------------------------------------------
FAILURE_CONFIDENCE_THRESHOLD = 0.50   # model score below this → failure candidate
KNOWN_FAILURE_THRESHOLD = 0.85        # FAISS sim for auto-tag in Stage 1
NOVELTY_THRESHOLD = 0.35              # below this → novel failure pool
SUCCESS_POOL_MIN = 20                 # min successes before contrastive retrieval
FAILURE_INDEX_PATH = "failure_vector.index"
SUCCESS_INDEX_PATH = "success_vector.index"
CONSENSUS_THRESHOLD = 0.70            # all models must exceed this for consensus
SEVERITY_ESCALATION_THRESHOLD = 0.70  # severity above this escalates to human review

# ---------------------------------------------------------------------------
# SAM config
# ---------------------------------------------------------------------------
SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"
SAM_MODEL_TYPE = "vit_h"

# ---------------------------------------------------------------------------
# GroundingDINO config
# ---------------------------------------------------------------------------
# The config file ships inside the installed package; resolve from there so
# `bash install.sh` is sufficient and no extra checkout/copy is needed.
def _resolve_dino_config_path() -> str:
    try:
        import os
        import groundingdino
        candidate = os.path.join(
            os.path.dirname(groundingdino.__file__),
            "config",
            "GroundingDINO_SwinT_OGC.py",
        )
        if os.path.exists(candidate):
            return candidate
    except Exception:
        pass
    return "groundingdino/config/GroundingDINO_SwinT_OGC.py"


DINO_CONFIG_PATH = _resolve_dino_config_path()
DINO_CHECKPOINT_PATH = "groundingdino_swint_ogc.pth"
DINO_BOX_THRESHOLD = 0.3
DINO_TEXT_THRESHOLD = 0.25
DINO_TEXT_PROMPT = "object"

# ---------------------------------------------------------------------------
# Signal extraction parameters
# ---------------------------------------------------------------------------
NEIGHBOURHOOD_PURITY_K = 20
CLIP_TOP_K_CATEGORIES = 3
INSTABILITY_NUM_PERTURBATIONS = 5
INSTABILITY_NOISE_STD = 0.02
INSTABILITY_K = 10
FRAGMENTATION_CAP = 5.0

# ---------------------------------------------------------------------------
# Signal extraction thresholds (Tier 1 derived booleans)
# ---------------------------------------------------------------------------
CLIP_ZERO_SHOT_FAIL_THRESHOLD = 0.25
CLIP_HIGH_ENTROPY_THRESHOLD = 2.1
CLIP_LOW_MARGIN_THRESHOLD = 0.02
SAM_BOUNDARY_AMBIGUITY_THRESHOLD = 0.40
SAM_NO_MASK_THRESHOLD = 0          # sam_mask_count == 0
SPATIAL_SEMANTIC_THRESHOLD = 0.15  # clip_neighbourhood_purity below → inconsistent; calibrated to ~p25 of observed distribution (mean 0.24, max 0.42)
COVERAGE_RATIO_MAX = 10            # sam_mask_count / dino_count ratio above → inconsistent
SCENE_CONSISTENCY_FAIL_THRESHOLD = 0.67  # score < this → failure candidate
DINO_CROWDING_COUNT_THRESHOLD = 15      # DINO detection count above → CROWDING_FAILURE
