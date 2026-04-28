""" Data schemas for the CLIP Interpretability Failure Analysis Pipeline. v2.0 """

from dataclasses import dataclass, field
from typing import Optional

SCHEMA_VERSION = "2.0"

ZERO_SHOT_CONFUSION = "ZERO_SHOT_CONFUSION"
FINE_GRAINED_CONFUSION = "FINE_GRAINED_CONFUSION"
SCALE_MISMATCH = "SCALE_MISMATCH"
LOW_TEXTURE_REGION = "LOW_TEXTURE_REGION"
LIGHTING_EXTREME = "LIGHTING_EXTREME"
OOD_FAILURE = "OOD_FAILURE"
BOUNDARY_FAILURE = "BOUNDARY_FAILURE"

VALID_TAGS: list[str] = [
    ZERO_SHOT_CONFUSION, FINE_GRAINED_CONFUSION, SCALE_MISMATCH,
    LOW_TEXTURE_REGION, LIGHTING_EXTREME, OOD_FAILURE, BOUNDARY_FAILURE,
]

class FailureModeTag:
    @classmethod
    def values(cls) -> list[str]:
        return VALID_TAGS

AllowedTag = FailureModeTag

FAILURE_TAG_DEFINITIONS: dict[str, dict] = {
    ZERO_SHOT_CONFUSION: {"class": "Distribution", "models": ["CLIP"],
        "definition": "Image falls outside training distribution; CLIP shows low confidence and high entropy."},
    FINE_GRAINED_CONFUSION: {"class": "Semantic", "models": ["CLIP"],
        "definition": "CLIP embedding sits in a low-purity neighbourhood shared by multiple fine-grained classes."},
    SCALE_MISMATCH: {"class": "Structural", "models": ["CLIP"],
        "definition": "Confidence drops with extreme object scales relative to image size."},
    LOW_TEXTURE_REGION: {"class": "Surface", "models": ["CLIP"],
        "definition": "Low-texture surfaces reduce CLIP confidence because visual features are absent."},
    LIGHTING_EXTREME: {"class": "Environmental", "models": ["CLIP"],
        "definition": "Extreme over- or under-exposure degrades CLIP feature extraction."},
    OOD_FAILURE: {"class": "Distribution", "models": ["CLIP"],
        "definition": "Image lies in a sparse, low-density region of CLIP embedding space. Geometry confirms OOD."},
    BOUNDARY_FAILURE: {"class": "Semantic", "models": ["CLIP"],
        "definition": "Image sits near decision boundary between classes. Geometry shows low neighbourhood purity."},
}


@dataclass
class ModelSignals:
    clip_confidence: float = 0.0
    clip_entropy: float = 0.0
    clip_neighbourhood_purity: float = 0.0
    clip_margin: float = 0.0
    zero_shot_fail: bool = False
    clip_entropy_fail: bool = False
    clip_margin_fail: bool = False
    scene_consistency_score: float = 0.0
    spatial_semantic_consistency: float = 0.0
    spatial_semantic_inconsistent: bool = False
    clip_retrieval_instability: Optional[float] = None
    # Legacy fields kept as None for dashboard compatibility
    sam_iou_score: Optional[float] = None
    sam_stability_score: Optional[float] = None
    sam_boundary_ambiguity: Optional[float] = None
    no_mask_fail: Optional[bool] = None
    low_detection_confidence: Optional[bool] = None
    coverage_detection_consistency: Optional[float] = None
    coverage_detection_inconsistent: Optional[bool] = None
    structure_embedding_inconsistent: Optional[bool] = None
    sam_fragmentation_index: Optional[float] = None
    sam_prompt_sensitivity: Optional[float] = None
    dino_detection_confidence: Optional[float] = None
    dino_detection_count: Optional[int] = None
    dino_box_entropy: Optional[float] = None
    dino_localization_stability: Optional[float] = None
    dino_clip_label_agreement: Optional[float] = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class CrossModelDisagreement:
    scene_consistency_score: float = 0.0
    all_model_consensus: bool = False

    def to_dict(self) -> dict:
        return {"scene_consistency_score": self.scene_consistency_score,
                "all_model_consensus": self.all_model_consensus}


@dataclass
class SignalExtractionResult:
    signals: ModelSignals
    disagreement: CrossModelDisagreement
    is_failure_candidate: bool = False
    img_embedding: Optional[object] = None
    clip_top_categories: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"signals": self.signals.to_dict(),
                "disagreement": self.disagreement.to_dict(),
                "is_failure_candidate": self.is_failure_candidate}


@dataclass
class InterpretabilityResult:
    failure_layer: Optional[int] = None
    failure_layer_accuracy: Optional[float] = None
    layer_accuracies: dict = field(default_factory=dict)
    geometry_failure_type: str = "UNKNOWN"
    geometry_summary: str = ""
    neighbourhood_purity: float = 0.0
    mean_neighbour_distance: float = 0.0
    local_density: float = 0.0
    top_neighbour_labels: list = field(default_factory=list)
    n_distinct_labels: int = 0
    remediation_summary: str = ""
    remediation_steps: list = field(default_factory=list)
    remediation_grounded_in_history: bool = False

    def to_dict(self) -> dict:
        return {
            "failure_layer": self.failure_layer,
            "failure_layer_accuracy": self.failure_layer_accuracy,
            "layer_accuracies": self.layer_accuracies,
            "geometry_failure_type": self.geometry_failure_type,
            "geometry_summary": self.geometry_summary,
            "neighbourhood_purity": round(self.neighbourhood_purity, 4),
            "mean_neighbour_distance": round(self.mean_neighbour_distance, 4),
            "local_density": round(self.local_density, 4),
            "top_neighbour_labels": self.top_neighbour_labels,
            "n_distinct_labels": self.n_distinct_labels,
            "remediation_summary": self.remediation_summary,
            "remediation_steps": self.remediation_steps,
            "remediation_grounded_in_history": self.remediation_grounded_in_history,
        }


@dataclass
class AuditResult:
    image_path: str
    signal_extraction: SignalExtractionResult
    interpretability: Optional[InterpretabilityResult] = None
    tagging_result: Optional["TaggingResult"] = None

    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "signal_extraction": self.signal_extraction.to_dict(),
            "interpretability": self.interpretability.to_dict() if self.interpretability else None,
            "tagging_result": self.tagging_result.to_dict() if self.tagging_result else None,
        }


@dataclass
class EventSummary:
    image_id: int
    image_path: str
    captions: list
    detected_objects: list
    detection_count: int
    width: int
    height: int
    model_signals: Optional[ModelSignals] = None
    disagreement: Optional[CrossModelDisagreement] = None
    interpretability: Optional[InterpretabilityResult] = None

    @classmethod
    def from_image_data(cls, image_id: int, data: dict) -> "EventSummary":
        detections = data.get("detections", [])
        labels = [d["label"] for d in detections]
        metadata = data.get("metadata", {})
        return cls(
            image_id=image_id, image_path=data.get("image_path", ""),
            captions=data.get("captions", []),
            detected_objects=list(set(labels)),
            detection_count=len(detections),
            width=metadata.get("width", 0), height=metadata.get("height", 0),
        )

    def to_prompt_block(self) -> str:
        # Extract GT label from caption ("a photo of a X" -> "X")
        gt_label = "unknown"
        if self.captions:
            cap = self.captions[0]
            if cap.startswith("a photo of a "):
                gt_label = cap[len("a photo of a "):]

        parts = [f"GT class: {gt_label}"]

        # Top CLIP predictions — what did the model actually think it saw?
        if hasattr(self, "_clip_top_categories") and self._clip_top_categories:
            top_preds = ", ".join(self._clip_top_categories[:5])
            parts.append(f"CLIP top-5 predictions: {top_preds}")

        # Geometry summary — already captured in primary tag, but useful for context
        if self.interpretability is not None:
            i = self.interpretability
            parts.append(f"Geometry: {i.geometry_failure_type}")
            if i.top_neighbour_labels:
                parts.append(f"Neighbour classes: {', '.join(i.top_neighbour_labels[:5])}")

        return " | ".join(parts)


@dataclass
class NeighbourInfo:
    event: EventSummary
    similarity_score: float


@dataclass
class TaggingResult:
    tags: list
    evidence_ids: list
    summary: str
    contrastive_ids: list = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
    severity: float = 0.0

    def to_dict(self) -> dict:
        return {"tags": self.tags, "evidence_ids": self.evidence_ids,
                "summary": self.summary, "contrastive_ids": self.contrastive_ids,
                "schema_version": self.schema_version, "severity": self.severity}