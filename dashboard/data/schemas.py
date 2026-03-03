""" Pydantic models for Event, TagProposal, ReviewAction."""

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


class TagProposal(BaseModel):
    proposed_tags: list[str]
    evidence_event_ids: list[str]
    evidence_summary: str
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("proposed_tags")
    @classmethod
    def tags_in_vocabulary(cls, v: list[str]) -> list[str]:
        invalid = [t for t in v if t not in CONTROLLED_VOCABULARY]
        if invalid:
            raise ValueError(f"Tags not in controlled vocabulary: {invalid}")
        return v


class RetrievedNeighbour(BaseModel):
    event_id: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    features: Features


class AgentDecision(BaseModel):
    """ The agent's triage decision for this event."""

    reasoning: str = ""
    decision: str = "send_to_review"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("decision")
    @classmethod
    def valid_decision(cls, v: str) -> str:
        allowed = {"auto_accept", "send_to_review", "discard"}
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
        if v is not None and v not in ("approved", "modified", "rejected", "discarded"):
            raise ValueError(f"Invalid action: {v}")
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

    @field_validator("annotation_state")
    @classmethod
    def valid_state(cls, v: str) -> str:
        valid = {"pending", "auto_accepted", "human_review", "edge_case", "reviewed", "discarded"}
        if v not in valid:
            raise ValueError(f"Invalid annotation_state: {v}")
        return v


class ReviewAction(BaseModel):
    """ Logged when a reviewer takes action on an event."""

    event_id: str
    reviewer: str
    action: str  # approved | modified | rejected | discarded
    original_tags: list[str]
    final_tags: list[str]
    notes: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

    @field_validator("action")
    @classmethod
    def valid_action(cls, v: str) -> str:
        if v not in ("approved", "modified", "rejected", "discarded"):
            raise ValueError(f"Invalid action: {v}")
        return v
