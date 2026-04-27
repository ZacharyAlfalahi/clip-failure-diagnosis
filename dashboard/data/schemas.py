""" Pydantic models for Event, TagProposal, ReviewAction, and failure auditing."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator

from dashboard.config import CONTROLLED_VOCABULARY


class Features(BaseModel):
    object_count: int
    avg_object_area: float
    scene_density: float
    unique_categories: list[str]
    # ImageNet-A fields
    ground_truth_label: Optional[str] = None
    clip_top_predictions: Optional[list[str]] = None


class TagProposal(BaseModel):
    proposed_tags: list[str]
    evidence_event_ids: list[str]
    evidence_summary: str
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("proposed_tags")
    @classmethod
    def tags_in_vocabulary(cls, v: list[str]) -> list[str]:
        # Drop tags outside the controlled vocabulary. The LLM occasionally
        # invents labels (e.g. MULTI_MODEL_DISAGREEMENT); dropping them keeps
        # the dashboard usable without silently corrupting data — the ingestion
        # layer is the right place to normalise.
        return [t for t in v if t in CONTROLLED_VOCABULARY]


class RetrievedNeighbour(BaseModel):
    event_id: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    features: Features
    coco_image_id: Optional[int] = None

    @field_validator("similarity_score", mode="before")
    @classmethod
    def clamp_similarity(cls, v: float) -> float:
        """ FAISS cosine similarity can exceed 1.0 due to floating point."""
        return min(float(v), 1.0)


# ---- Pipeline stage models ----

class ImageQuality(BaseModel):
    """ Stage 1: Image quality metrics derivable from COCO + CLIP."""
    image_width: int = 0
    image_height: int = 0
    detection_coverage: float = 0.0


class QualityResult(BaseModel):
    """ Stage 1 output."""
    passed: bool = True
    reason: str = ""
    metrics: ImageQuality = Field(default_factory=ImageQuality)


class RetrievalRouteResult(BaseModel):
    """ Stage 2 output — classifies the RAG retrieval outcome."""
    status: str = "pass"
    cluster_id: Optional[str] = None
    max_similarity: float = 0.0
    avg_similarity: float = 0.0
    num_above_threshold: int = 0
    route: str = "low_similarity"
    history_cos_sim: Optional[float] = None

    @field_validator("route")
    @classmethod
    def valid_route(cls, v: str) -> str:
        allowed = {"history", "llm", "low_similarity"}
        if v not in allowed:
            raise ValueError(f"Invalid retrieval route: {v}. Must be one of {allowed}")
        return v


class TagTrustResult(BaseModel):
    """ Stage 3 output."""
    status: str = "human_review"
    tag_agreement: float = 0.0
    confidence: float = 0.5
    reasoning: str = ""

    @field_validator("status")
    @classmethod
    def valid_status(cls, v: str) -> str:
        allowed = {"auto_accept", "human_review", "tag_conflict"}
        if v not in allowed:
            raise ValueError(f"Invalid tag trust status: {v}. Must be one of {allowed}")
        return v


class AgentDecision(BaseModel):
    """ 3-stage pipeline decision for an event."""
    decision: str = "send_to_review"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reasoning: str = ""
    llm_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    quality_check: QualityResult = Field(default_factory=QualityResult)
    retrieval_route: RetrievalRouteResult = Field(default_factory=RetrievalRouteResult)
    tag_trust: TagTrustResult = Field(default_factory=TagTrustResult)

    @field_validator("decision")
    @classmethod
    def valid_decision(cls, v: str) -> str:
        allowed = {
            "auto_accept", "send_to_review", "discard",
            "auto_failure_tag", "novel_failure_review",
        }
        if v not in allowed:
            raise ValueError(f"Invalid decision: {v}. Must be one of {allowed}")
        return v


class Provenance(BaseModel):
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None
    action: Optional[str] = None
    original_tags: Optional[list[str]] = None
    notes: Optional[str] = None

    @field_validator("action")
    @classmethod
    def valid_action(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ("approved", "modified", "discarded"):
            raise ValueError(f"Invalid action: {v}")
        return v


# ---------------------------------------------------------------------------
# Failure auditing pydantic models
# ---------------------------------------------------------------------------

class ModelSignalsModel(BaseModel):
    """ Model confidence signals from CLIP, SAM, and GroundingDINO."""

    # Tier 1 — CLIP
    clip_confidence: float = 0.0
    clip_entropy: float = 0.0
    clip_neighbourhood_purity: float = 0.0
    clip_margin: float = 0.0
    zero_shot_fail: bool = False
    clip_entropy_fail: bool = False
    clip_margin_fail: bool = False

    # Tier 1 — SAM
    sam_iou_score: float = 0.0
    sam_stability_score: float = 0.0
    sam_boundary_ambiguity: float = 0.0
    no_mask_fail: bool = False

    # Tier 1 — GroundingDINO
    low_detection_confidence: bool = False

    # Cross-model consistency
    spatial_semantic_consistency: float = 0.0
    spatial_semantic_inconsistent: bool = False
    coverage_detection_consistency: float = 0.0
    coverage_detection_inconsistent: bool = False
    structure_embedding_inconsistent: bool = False
    scene_consistency_score: float = 0.0

    # Tier 2 — CLIP/SAM (only for failure candidates)
    clip_retrieval_instability: Optional[float] = None
    sam_prompt_sensitivity: Optional[float] = None
    sam_fragmentation_index: Optional[float] = None

    # Tier 2 — GroundingDINO (only for failure candidates)
    dino_detection_confidence: Optional[float] = None
    dino_detection_count: Optional[int] = None
    dino_box_entropy: Optional[float] = None
    dino_localization_stability: Optional[float] = None
    dino_clip_label_agreement: Optional[float] = None


class CrossModelDisagreementModel(BaseModel):
    """ Tri-model scene consistency matrix."""

    scene_consistency_score: float = 0.0
    all_model_consensus: bool = False


class FailureDiagnosis(BaseModel):
    """ LLM failure diagnosis output."""

    failure_tags: list[str] = Field(default_factory=list)
    evidence_ids: list = Field(default_factory=list)
    contrastive_ids: list = Field(default_factory=list)
    causal_summary: str = ""
    severity: float = Field(default=0.0, ge=0.0, le=1.0)
    schema_version: str = "1.0"
    route: str = ""

    @field_validator("failure_tags")
    @classmethod
    def tags_in_vocabulary(cls, v: list[str]) -> list[str]:
        invalid = [t for t in v if t not in CONTROLLED_VOCABULARY]
        if invalid:
            raise ValueError(f"Failure tags not in controlled vocabulary: {invalid}")
        return v


class Event(BaseModel):
    event_id: str
    image_path: str
    coco_image_id: int
    features: Features
    annotation_state: str = "pending"
    tags: list[str] = Field(default_factory=list)
    tag_proposal: TagProposal
    retrieved_neighbours: list[RetrievedNeighbour] = Field(default_factory=list)
    provenance: Provenance = Field(default_factory=Provenance)
    agent_decision: AgentDecision = Field(default_factory=AgentDecision)

    # Failure auditing fields (optional for backward compatibility)
    model_signals: Optional[ModelSignalsModel] = None
    cross_model_disagreement: Optional[CrossModelDisagreementModel] = None
    failure_diagnosis: Optional[FailureDiagnosis] = None

    # Interpretability pipeline output (Layer 1)
    interp_data: Optional[dict] = None
    is_failure: Optional[bool] = None
    agent_route: Optional[str] = None
    agent_severity: Optional[float] = None
    ground_truth_label_display: Optional[str] = None

    model_config = {"populate_by_name": True, "extra": "allow"}

    @field_validator("annotation_state")
    @classmethod
    def valid_state(cls, v: str) -> str:
        valid = {
            "pending", "auto_accepted", "human_review", "edge_case",
            "reviewed", "discarded",
            "auto_failure_tagged", "novel_failure", "failure_confirmed",
        }
        if v not in valid:
            raise ValueError(f"Invalid annotation_state: {v}")
        return v


class ReviewAction(BaseModel):
    """ Logged when a reviewer takes action on an event."""
    event_id: str
    reviewer: str
    action: str
    original_tags: list[str]
    final_tags: list[str]
    notes: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

    @field_validator("action")
    @classmethod
    def valid_action(cls, v: str) -> str:
        if v not in ("approved", "modified", "discarded"):
            raise ValueError(f"Invalid action: {v}")
        return v