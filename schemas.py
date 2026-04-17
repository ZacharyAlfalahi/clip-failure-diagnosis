""" Data schemas for the RAG Tagging Module."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class AllowedTag(str, Enum):
    """ Controlled vocabulary of dataset-level tags."""
    
    CROWDED_SCENE = "CROWDED_SCENE"
    SPARSE_SCENE = "SPARSE_SCENE"
    NEAR_DUPLICATE = "NEAR_DUPLICATE"
    RARE_COMPOSITION = "RARE_COMPOSITION"
    OUTDOOR_SCENE = "OUTDOOR_SCENE"
    INDOOR_SCENE = "INDOOR_SCENE"
    VEHICLE_DOMINANT = "VEHICLE_DOMINANT"
    PERSON_DOMINANT = "PERSON_DOMINANT"
    ANIMAL_DOMINANT = "ANIMAL_DOMINANT"
    FOOD_DOMINANT = "FOOD_DOMINANT"

    @classmethod
    def values(cls):
        return [t.value for t in cls]


@dataclass
class EventSummary:
    """ Flattened representation of an image event for prompt construction."""

    image_id: int
    image_path: str
    captions: list[str]
    detected_objects: list[str]
    detection_count: int
    width: int
    height: int

    @classmethod
    def from_image_data(cls, image_id, data):
        """ Build from the image_data dict returned by retrieval.py."""
        detections = data.get("detections", [])
        labels = [d["label"] for d in detections]
        metadata = data.get("metadata", {})
        return cls(
            image_id=image_id,
            image_path=data.get("image_path", ""),
            captions=data.get("captions", []),
            detected_objects=list(set(labels)),
            detection_count=len(detections),
            width=metadata.get("width", 0),
            height=metadata.get("height", 0),
        )

    def to_prompt_block(self):
        """ Format as a single-line text block for inclusion in the LLM prompt."""
        caps = "; ".join(self.captions[:3]) if self.captions else "none"
        objs = ", ".join(self.detected_objects[:15]) if self.detected_objects else "none"
        return (
            f"[ID={self.image_id}] "
            f"Captions: {caps} | "
            f"Objects ({self.detection_count}): {objs} | "
            f"Size: {self.width}x{self.height}"
        )


@dataclass
class NeighbourInfo:
    """ A retrieved neighbour event with its similarity score."""

    event: EventSummary
    similarity_score: float


@dataclass
class TaggingResult:
    """ Validated output of the RAG tagging pipeline."""

    tags: list[str]
    evidence_ids: list[int]
    summary: str

    def to_dict(self):
        """ Convert to a plain dictionary for JSON serialisation."""
        return {
            "tags": self.tags,
            "evidence_ids": self.evidence_ids,
            "summary": self.summary,
        }


class FailureMode(str, Enum):
    """Controlled vocabulary for foundation-model failure audit tags."""

    BOUNDARY_AMBIGUITY    = "BOUNDARY_AMBIGUITY"
    LOW_TEXTURE_REGION    = "LOW_TEXTURE_REGION"
    ZERO_SHOT_CONFUSION   = "ZERO_SHOT_CONFUSION"
    OCCLUSION_FAILURE     = "OCCLUSION_FAILURE"
    DISTRIBUTION_SHIFT    = "DISTRIBUTION_SHIFT"
    SCALE_MISMATCH        = "SCALE_MISMATCH"
    LIGHTING_EXTREME      = "LIGHTING_EXTREME"
    FINE_GRAINED_CONFUSION = "FINE_GRAINED_CONFUSION"
    CROWDING_FAILURE      = "CROWDING_FAILURE"
    NOVEL_CATEGORY        = "NOVEL_CATEGORY"

    @classmethod
    def values(cls):
        return [m.value for m in cls]


# Valid literals for AuditResult fields
_CONSISTENCY_FAILURES = frozenset(
    {"spatial_semantic", "coverage_detection", "structure_embedding", "none"}
)
_PRIMARY_MODELS = frozenset({"clip", "sam", "dino", "all"})


@dataclass
class AuditResult:
    """
    Structured output of the failure-audit RAG tagger (Phase 2).

    Matches the LLM JSON schema exactly:
      failure_modes, primary_consistency_failure, primary_model,
      causal_explanation, evidence_ids, confidence, schema_version.

    rag_failed=True signals that all LLM retries were exhausted; in that case
    raw_llm_output holds the last raw response for logging.
    """

    failure_modes: list
                 # list[str] from FailureMode vocabulary
    primary_consistency_failure: str
                 # "spatial_semantic" | "coverage_detection" | "structure_embedding" | "none"
    primary_model: str
                 # "clip" | "sam" | "dino" | "all"
    causal_explanation: str
                 # minimum 2 sentences
    evidence_ids: list
                 # list[str] — image IDs from failure/success neighbor records
    confidence: float
                 # 0.0 – 1.0
    schema_version: str
                 # must be "v2"
    rag_failed: bool = False
                 # True when all retries exhausted
    raw_llm_output: Optional[str] = None
                 # last raw LLM output, populated only when rag_failed=True

    def to_dict(self) -> dict:
        return {
            "failure_modes":               self.failure_modes,
            "primary_consistency_failure": self.primary_consistency_failure,
            "primary_model":               self.primary_model,
            "causal_explanation":          self.causal_explanation,
            "evidence_ids":                self.evidence_ids,
            "confidence":                  self.confidence,
            "schema_version":              self.schema_version,
            "rag_failed":                  self.rag_failed,
        }


@dataclass
class ModelSignals:
    """
    Structured confidence signals produced by model_runner.py for a single image.

    Covers CLIP, SAM, and GroundingDINO individual signals plus three named
    cross-model scene consistency relationships and a scalar summary score.
    """

    # ------------------------------------------------------------------
    # CLIP signals (4)
    # ------------------------------------------------------------------
    clip_top1_confidence: float       # softmax top-1 score over tag vocabulary
    clip_entropy: float               # entropy over full label distribution (nats)
    clip_margin: float                # top-1 minus top-2 softmax score
    zero_shot_fail: bool              # True if clip_top1_confidence < threshold

    # ------------------------------------------------------------------
    # SAM signals (4)
    # ------------------------------------------------------------------
    sam_mask_count: int               # number of masks produced by SAM
    sam_mean_iou: float               # mean IoU across two noisy forward passes
    sam_boundary_ambiguity: float     # fraction of masks with ambiguous edges
    no_mask_fail: bool                # True if sam_mask_count == 0

    # ------------------------------------------------------------------
    # GroundingDINO signals (2)
    # ------------------------------------------------------------------
    dino_max_confidence: float        # max box confidence across all DINO prompts
    low_detection_confidence: bool    # True if dino_max_confidence < threshold

    # ------------------------------------------------------------------
    # Scene consistency relationships (3 named, each with a boolean flag)
    # ------------------------------------------------------------------
    spatial_semantic_consistency: float        # cosine sim: CLIP(top-1 label) vs mean CLIP(DINO categories)
    spatial_semantic_inconsistent: bool        # True if spatial_semantic_consistency < threshold

    coverage_detection_consistency: float     # ratio: sam_mask_count / dino_detection_count
    coverage_detection_inconsistent: bool     # True if ratio > max threshold

    structure_embedding_inconsistent: bool    # True if CLIP confident but SAM boundary fragmented

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    scene_consistency_score: float    # fraction of 3 relationships that are consistent (0, 0.33, 0.67, 1.0)
    is_failure_candidate: bool        # True if score < threshold OR any individual fail flag set

    def to_dict(self) -> dict:
        """Serialise to a plain dict for embedding into image_metadata.pkl."""
        return {
            "clip_top1_confidence": self.clip_top1_confidence,
            "clip_entropy": self.clip_entropy,
            "clip_margin": self.clip_margin,
            "zero_shot_fail": self.zero_shot_fail,
            "sam_mask_count": self.sam_mask_count,
            "sam_mean_iou": self.sam_mean_iou,
            "sam_boundary_ambiguity": self.sam_boundary_ambiguity,
            "no_mask_fail": self.no_mask_fail,
            "dino_max_confidence": self.dino_max_confidence,
            "low_detection_confidence": self.low_detection_confidence,
            "spatial_semantic_consistency": self.spatial_semantic_consistency,
            "spatial_semantic_inconsistent": self.spatial_semantic_inconsistent,
            "coverage_detection_consistency": self.coverage_detection_consistency,
            "coverage_detection_inconsistent": self.coverage_detection_inconsistent,
            "structure_embedding_inconsistent": self.structure_embedding_inconsistent,
            "scene_consistency_score": self.scene_consistency_score,
            "is_failure_candidate": self.is_failure_candidate,
        }
