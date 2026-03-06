""" Data schemas for the RAG Tagging Module."""

from dataclasses import dataclass
from enum import Enum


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
    avg_object_area: float = 0.0  
    scene_density: float = 0.0

    @classmethod
    def from_image_data(cls, image_id, data):
        """ Build from the image_data dict returned by retrieval.py."""
        detections = data.get("detections", [])
        labels = [d["label"] for d in detections]
        metadata = data.get("metadata", {})

        areas = [d["bounding_box"][2] * d["bounding_box"][3] for d in detections if "bounding_box" in d]
        avg_object_area = round(sum(areas) / len(areas), 4) if areas else 0.0
        scene_density = round(len(detections) * avg_object_area, 4)

        return cls(
            image_id=image_id,
            image_path=data.get("image_path", ""),
            captions=data.get("captions", []),
            detected_objects=list(set(labels)),
            detection_count=len(detections),
            width=metadata.get("width", 0),
            height=metadata.get("height", 0),
            avg_object_area=avg_object_area,
            scene_density=scene_density,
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
