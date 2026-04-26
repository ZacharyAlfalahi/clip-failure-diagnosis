# Config for coco downloader
SAMPLE_SIZE = 1000  # images downloaded/indexed for retrieval
QUERY_SIZE = 1000    # images actually processed through pipeline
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
LLM_MODEL_NAME = "llama-3.3-70b-versatile"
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
DINO_CONFIG_PATH = "groundingdino/config/GroundingDINO_SwinT_OGC.py"
DINO_CHECKPOINT_PATH = "groundingdino_swint_ogc.pth"
DINO_BOX_THRESHOLD = 0.3
DINO_TEXT_THRESHOLD = 0.25
DINO_TEXT_PROMPT = "object"

# ---------------------------------------------------------------------------
# Signal extraction parameters
# ---------------------------------------------------------------------------
NEIGHBOURHOOD_PURITY_K = 20
CLIP_TOP_K_CATEGORIES = 5  # top-5 for ImageNet-A GT failure definition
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
SPATIAL_SEMANTIC_THRESHOLD = 0.40  # clip_neighbourhood_purity below → inconsistent
COVERAGE_RATIO_MAX = 10            # sam_mask_count / dino_count ratio above → inconsistent
SCENE_CONSISTENCY_FAIL_THRESHOLD = 0.67  # score < this → failure candidate
DINO_CROWDING_COUNT_THRESHOLD = 15      # DINO detection count above → CROWDING_FAILURE

# ---------------------------------------------------------------------------
# Interpretability config (added for CLIP representation analysis)
# ---------------------------------------------------------------------------
PROBE_LAYERS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
PROBE_TEST_SIZE = 0.2
PROBE_MIN_SAMPLES = 20
PROBE_BANK_PATH = "probe_bank.pkl"
REMEDIATION_HISTORY_PATH = "remediation_history.pkl"
REMEDIATION_HISTORY_THRESHOLD = 0.80
EARLY_LAYER_THRESHOLD = 3     # layers 0-3 = early (low-level features)
LATE_LAYER_THRESHOLD = 9      # layers 9+ = late (high-level semantics)
OOD_DISTANCE_THRESHOLD = 0.50
BOUNDARY_DISTANCE_THRESHOLD = 0.30
GEOMETRY_K_NEIGHBOURS = 20

# Entanglement analysis (Madasu et al. 2024 inspired)
TEXTSPAN_TOP_K = 5
ASSOCIATION_MIN_MATCH = 3
ENTANGLEMENT_MAX_IMAGES = 200

# Agent routing
THRESHOLD = 0.70
TAG_HISTORY_THRESHOLD = 0.80
SEVERITY_ESCALATION_THRESHOLD = 0.70
KNOWN_FAILURE_THRESHOLD = 0.85
SUCCESS_POOL_MIN = 20
LLM_MODEL_NAME = "llama3.2"

# Agent weights
AGENT_W_LLM_CONFIDENCE = 0.5
AGENT_W_QUALITY_SCORE = 0.2
AGENT_W_EVIDENCE_STRENGTH = 0.3
LLM_W_SIMILARITY = 0.6
LLM_W_TAG_AGREEMENT = 0.4
SEV_W_FREQUENCY = 0.3
SEV_W_CONFIDENCE_GAP = 0.4
SEV_W_IMPACT = 0.3

# Tag trust thresholds
TAG_CONFIDENCE_HIGH = 0.75
TAG_CONFIDENCE_LOW = 0.40
TAG_AGREEMENT_HIGH = 0.60
TAG_AGREEMENT_LOW = 0.25

# Quality gate
QUALITY_MIN_WIDTH = 100
QUALITY_MIN_HEIGHT = 100
QUALITY_MIN_COVERAGE = 0.01

# Failure/success pool paths
FAILURE_INDEX_PATH = "failure_vector.index"
SUCCESS_INDEX_PATH = "success_vector.index"