""" Data schemas for the Failure Auditing Pipeline."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Schema version — recorded on every diagnosis for audit traceability
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "1.0"


# ---------------------------------------------------------------------------
# Failure mode taxonomy
# ---------------------------------------------------------------------------

class FailureModeTag(str, Enum):
    """ Controlled vocabulary of failure mode tags.

    Design principle: every tag must be diagnosable from model signal data
    alone without subjective interpretation. Eight tags, zero overlap.
    """

    ZERO_SHOT_CONFUSION = "ZERO_SHOT_CONFUSION"
    BOUNDARY_AMBIGUITY = "BOUNDARY_AMBIGUITY"
    FINE_GRAINED_CONFUSION = "FINE_GRAINED_CONFUSION"
    OCCLUSION_FAILURE = "OCCLUSION_FAILURE"
    SCALE_MISMATCH = "SCALE_MISMATCH"
    LOW_TEXTURE_REGION = "LOW_TEXTURE_REGION"
    LIGHTING_EXTREME = "LIGHTING_EXTREME"
    CROWDING_FAILURE = "CROWDING_FAILURE"

    @classmethod
    def values(cls) -> list[str]:
        return [t.value for t in cls]


# Backward compatibility alias
AllowedTag = FailureModeTag


# Tag metadata for prompt construction and dashboard display
FAILURE_TAG_DEFINITIONS: dict[str, dict] = {
    "ZERO_SHOT_CONFUSION": {
        "class": "Distribution",
        "models": ["CLIP", "SAM", "DINO"],
        "definition": (
            "All three models (CLIP, SAM, DINO) simultaneously fail — CLIP "
            "confidence is very low and entropy very high, indicating the image "
            "is unrecognised across the board. Distinct from FINE_GRAINED_CONFUSION: "
            "ZERO_SHOT means all models fail together, not just CLIP neighbourhood "
            "purity being low while other signals remain acceptable."
        ),
    },
    "BOUNDARY_AMBIGUITY": {
        "class": "Boundary",
        "models": ["SAM"],
        "definition": (
            "SAM-specific failure: mask boundary pixels are disproportionately "
            "high relative to mask area and/or mask stability score is low. CLIP "
            "and DINO signals may be entirely normal. Distinct from "
            "OCCLUSION_FAILURE: this tag is about inherently ambiguous or "
            "low-contrast edges, not objects being hidden by other objects."
        ),
    },
    "FINE_GRAINED_CONFUSION": {
        "class": "Semantic",
        "models": ["CLIP"],
        "definition": (
            "CLIP-specific failure: neighbourhood purity is low — the embedding "
            "sits in a region shared by multiple fine-grained subclasses — but "
            "CLIP confidence is not in zero-shot territory. SAM and DINO may "
            "perform normally. Distinct from ZERO_SHOT_CONFUSION: the model "
            "recognises that something is present but cannot discriminate between "
            "visually similar subcategories."
        ),
    },
    "OCCLUSION_FAILURE": {
        "class": "Structural",
        "models": ["SAM"],
        "definition": (
            "SAM-specific structural failure: mask fragmentation index is high "
            "because part of the object is hidden by another object, causing SAM "
            "to produce disconnected mask pieces. Distinct from BOUNDARY_AMBIGUITY: "
            "the cause is objects blocking each other, not inherently ambiguous "
            "edges; fragmentation (not boundary ratio) is the primary signal."
        ),
    },
    "SCALE_MISMATCH": {
        "class": "Structural",
        "models": ["CLIP", "SAM"],
        "definition": (
            "Both CLIP and SAM degrade because the object occupies an extreme "
            "fraction of the image — either very small (fine patch detail lost) "
            "or very large (exceeds model receptive field). The scale of the "
            "object relative to the image, not texture or lighting, is the "
            "primary cause of the confidence drop."
        ),
    },
    "LOW_TEXTURE_REGION": {
        "class": "Surface",
        "models": ["CLIP", "SAM", "DINO"],
        "definition": (
            "All three models degrade uniformly with no single model "
            "markedly worse than the others. The scene contains smooth, "
            "featureless, or uniform surfaces (walls, sky, plain backgrounds) "
            "where visual features are simply absent. Distinct from "
            "LIGHTING_EXTREME: LOW_TEXTURE is a surface property — DINO also "
            "struggles; in LIGHTING_EXTREME, DINO can still localise objects "
            "because it uses bounding boxes rather than pixel features."
        ),
    },
    "LIGHTING_EXTREME": {
        "class": "Environmental",
        "models": ["CLIP", "SAM"],
        "definition": (
            "CLIP and SAM degrade due to extreme over- or under-exposure, but "
            "GroundingDINO can still localise objects because it relies on "
            "bounding-box regression rather than pixel feature extraction. The "
            "scene has visibly blown-out or near-black regions. Distinct from "
            "LOW_TEXTURE_REGION: DINO still works in LIGHTING_EXTREME; in "
            "LOW_TEXTURE all three models are equally poor."
        ),
    },
    "CROWDING_FAILURE": {
        "class": "Structural",
        "models": ["DINO"],
        "definition": (
            "DINO-specific failure: detection count is very high, indicating the "
            "scene is dense with objects and GroundingDINO is overwhelmed. "
            "Individual CLIP and SAM signals for any single object may still be "
            "acceptable. The defining signal is a high dino_detection_count."
        ),
    },
}


# ---------------------------------------------------------------------------
# Model confidence signals
# ---------------------------------------------------------------------------

@dataclass
class ModelSignals:
    """ Extracted confidence signals from CLIP, SAM, and GroundingDINO.

    Tier 1 fields are always populated. Tier 2 fields (Optional) are only
    computed for failure candidates to keep runtime under budget.
    """

    # Tier 1 — CLIP
    clip_confidence: float = 0.0
    clip_entropy: float = 0.0
    clip_neighbourhood_purity: float = 0.0

    # Tier 1 — SAM
    sam_iou_score: float = 0.0
    sam_stability_score: float = 0.0

    # Tier 1 — CLIP (derived booleans)
    clip_margin: float = 0.0
    zero_shot_fail: bool = False
    clip_entropy_fail: bool = False
    clip_margin_fail: bool = False

    # Tier 1 — SAM (derived)
    sam_boundary_ambiguity: float = 0.0
    no_mask_fail: bool = False

    # Tier 1 — GroundingDINO (set inside Tier-2 block when DINO runs)
    low_detection_confidence: bool = False

    # Cross-model consistency
    spatial_semantic_consistency: float = 0.0
    spatial_semantic_inconsistent: bool = False
    coverage_detection_consistency: float = 0.0
    coverage_detection_inconsistent: bool = False
    structure_embedding_inconsistent: bool = False
    scene_consistency_score: float = 0.0

    # Tier 2 — CLIP (only for failure candidates)
    clip_retrieval_instability: Optional[float] = None

    # Tier 2 — SAM (only for failure candidates)
    sam_prompt_sensitivity: Optional[float] = None
    sam_fragmentation_index: Optional[float] = None

    # Tier 2 — GroundingDINO (only for failure candidates)
    dino_detection_confidence: Optional[float] = None
    dino_detection_count: Optional[int] = None
    dino_box_entropy: Optional[float] = None
    dino_localization_stability: Optional[float] = None
    dino_clip_label_agreement: Optional[float] = None

    def to_dict(self) -> dict:
        """ Convert to dict, omitting None Tier 2 fields."""
        d = {}
        for k, v in self.__dict__.items():
            if v is not None:
                d[k] = v
        return d


@dataclass
class CrossModelDisagreement:
    """ Tri-model scene consistency matrix (CLIP, SAM, DINO)."""

    scene_consistency_score: float = 0.0
    all_model_consensus: bool = False
    dino_available: bool = False
    checks_evaluated: int = 2

    def to_dict(self) -> dict:
        return {
            "scene_consistency_score": self.scene_consistency_score,
            "all_model_consensus": self.all_model_consensus,
            "dino_available": self.dino_available,
            "checks_evaluated": self.checks_evaluated,
        }


@dataclass
class SignalExtractionResult:
    """ Complete output of model_runner signal extraction."""

    signals: ModelSignals
    disagreement: CrossModelDisagreement
    is_failure_candidate: bool = False

    def to_dict(self) -> dict:
        return {
            "signals": self.signals.to_dict(),
            "disagreement": self.disagreement.to_dict(),
            "is_failure_candidate": self.is_failure_candidate,
        }


@dataclass
class AuditResult:
    """ Full audit record for a single image."""

    image_path: str
    signal_extraction: SignalExtractionResult
    tagging_result: Optional["TaggingResult"] = None
    agent_diagnosis: Optional["TaggingResult"] = None

    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "signal_extraction": self.signal_extraction.to_dict(),
            "tagging_result": self.tagging_result.to_dict() if self.tagging_result else None,
            "agent_diagnosis": self.agent_diagnosis.to_dict() if self.agent_diagnosis else None,
        }


# ---------------------------------------------------------------------------
# Event summary (extended with optional model signals for prompt construction)
# ---------------------------------------------------------------------------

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
    model_signals: Optional[ModelSignals] = None
    disagreement: Optional[CrossModelDisagreement] = None

    @classmethod
    def from_image_data(cls, image_id: int, data: dict) -> "EventSummary":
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

    def to_prompt_block(self) -> str:
        """ Format as a text block for inclusion in the LLM prompt.

        Includes model signals and disagreement matrix when available.
        """
        caps = "; ".join(self.captions[:3]) if self.captions else "none"
        objs = ", ".join(self.detected_objects[:15]) if self.detected_objects else "none"
        parts = [
            f"[ID={self.image_id}]",
            f"Captions: {caps}",
            f"Objects ({self.detection_count}): {objs}",
            f"Size: {self.width}x{self.height}",
        ]

        if self.model_signals is not None:
            s = self.model_signals
            parts.append(
                f"CLIP: confidence={s.clip_confidence:.3f}, "
                f"entropy={s.clip_entropy:.3f}, "
                f"neighbourhood_purity={s.clip_neighbourhood_purity:.3f}"
            )
            parts.append(
                f"SAM: iou={s.sam_iou_score:.3f}, "
                f"stability={s.sam_stability_score:.3f}"
            )
            # Tier 2 signals (only if computed)
            tier2 = []
            if s.clip_retrieval_instability is not None:
                tier2.append(f"retrieval_instability={s.clip_retrieval_instability:.3f}")
            if s.sam_prompt_sensitivity is not None:
                tier2.append(f"prompt_sensitivity={s.sam_prompt_sensitivity:.3f}")
            if s.sam_fragmentation_index is not None:
                tier2.append(f"fragmentation={s.sam_fragmentation_index:.3f}")
            if tier2:
                parts.append(f"Tier2: {', '.join(tier2)}")

            # DINO signals (Tier 2, only if computed)
            dino = []
            if s.dino_detection_confidence is not None:
                dino.append(f"det_conf={s.dino_detection_confidence:.3f}")
            if s.dino_detection_count is not None:
                dino.append(f"det_count={s.dino_detection_count}")
            if s.dino_box_entropy is not None:
                dino.append(f"box_entropy={s.dino_box_entropy:.3f}")
            if s.dino_localization_stability is not None:
                dino.append(f"loc_stability={s.dino_localization_stability:.3f}")
            if s.dino_clip_label_agreement is not None:
                dino.append(f"label_agreement={s.dino_clip_label_agreement:.3f}")
            if dino:
                parts.append(f"DINO: {', '.join(dino)}")

        if self.disagreement is not None:
            d = self.disagreement
            parts.append(
                f"Disagreement: scene_consistency={d.scene_consistency_score:.3f}, "
                f"consensus={d.all_model_consensus}"
            )

        return " | ".join(parts)


# ---------------------------------------------------------------------------
# Retrieval neighbour
# ---------------------------------------------------------------------------

@dataclass
class NeighbourInfo:
    """ A retrieved neighbour event with its similarity score."""

    event: EventSummary
    similarity_score: float


# ---------------------------------------------------------------------------
# Tagging / diagnosis result
# ---------------------------------------------------------------------------

@dataclass
class TaggingResult:
    """ Validated output of the failure diagnosis pipeline.

    Backward-compatible: contrastive_ids, schema_version, and severity
    default to empty/zero so existing code that constructs TaggingResult
    with only (tags, evidence_ids, summary) continues to work.
    """

    tags: list[str]
    evidence_ids: list[int]
    summary: str
    contrastive_ids: list[int] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
    severity: float = 0.0

    def to_dict(self) -> dict:
        """ Convert to a plain dictionary for JSON serialisation."""
        return {
            "tags": self.tags,
            "evidence_ids": self.evidence_ids,
            "summary": self.summary,
            "contrastive_ids": self.contrastive_ids,
            "schema_version": self.schema_version,
            "severity": self.severity,
        }
