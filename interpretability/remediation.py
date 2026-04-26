""" Rule-Based Remediation Engine
===================================
Maps failure characterisation (probing + geometry) to concrete,
actionable remediation recommendations.

Design: deterministic rules, no LLM. Each recommendation is traceable
to a specific signal — either a probe failure layer or a geometry type.
This satisfies the EU AI Act evidentiary requirement without needing an
external API call.

RAG integration: the FAISS failure history index is queried to find
similar past failures and whether their applied remediations succeeded.
When history exists, recommendations are grounded in empirical outcomes
from prior runs. On first run (cold start), recommendations fall back to
the rule table alone.

Remediation types:
  PROMPT_ENGINEERING   — refine text prompts to separate confused classes
  FEW_SHOT_EXAMPLES    — add representative images to the retrieval pool
  PREPROCESSING        — apply image preprocessing (contrast, crop, etc.)
  FINE_TUNING          — domain-specific fine-tuning required
  DATA_AUGMENTATION    — augment training set in the failure region
  HUMAN_REVIEW         — failure is ambiguous; escalate to human reviewer
"""

from __future__ import annotations

import logging
import os
import pickle
from dataclasses import dataclass, field
from typing import Optional

import faiss
import numpy as np

import config
from interpretability.geometry import GeometryResult
from interpretability.probing import ProbingResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REMEDIATION_HISTORY_PATH: str = getattr(config, "REMEDIATION_HISTORY_PATH", "remediation_history.pkl")
REMEDIATION_HISTORY_THRESHOLD: float = getattr(config, "REMEDIATION_HISTORY_THRESHOLD", 0.80)
EARLY_LAYER_THRESHOLD: int = getattr(config, "EARLY_LAYER_THRESHOLD", 4)   # layers 0-3 = early
LATE_LAYER_THRESHOLD: int = getattr(config, "LATE_LAYER_THRESHOLD", 9)     # layers 10+ = late


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RemediationStep:
    """A single concrete remediation action."""
    action_type: str                    # one of the types above
    priority: int                       # 1 = highest
    description: str                    # human-readable action
    rationale: str                      # why this action — traceable to signal
    estimated_effort: str               # "low" | "medium" | "high"


@dataclass
class RemediationResult:
    """Full remediation output for one failure case."""
    steps: list[RemediationStep]
    failure_type: str                   # from geometry
    failure_layer: Optional[int]        # from probing
    overall_summary: str
    retrieved_similar_cases: list[dict] = field(default_factory=list)
    remediation_grounded_in_history: bool = False

    def to_dict(self) -> dict:
        return {
            "failure_type": self.failure_type,
            "failure_layer": self.failure_layer,
            "overall_summary": self.overall_summary,
            "remediation_grounded_in_history": self.remediation_grounded_in_history,
            "retrieved_similar_cases": self.retrieved_similar_cases,
            "steps": [
                {
                    "action_type": s.action_type,
                    "priority": s.priority,
                    "description": s.description,
                    "rationale": s.rationale,
                    "estimated_effort": s.estimated_effort,
                }
                for s in self.steps
            ],
        }


# ---------------------------------------------------------------------------
# Rule table
# ---------------------------------------------------------------------------

def _rules_for_ood(failure_layer: Optional[int]) -> list[RemediationStep]:
    """Rules for OOD failures — image is far from any known cluster."""
    steps = [
        RemediationStep(
            action_type="FEW_SHOT_EXAMPLES",
            priority=1,
            description="Add 10-20 representative images from this domain to the FAISS retrieval index.",
            rationale="OOD geometry indicates the image is in a low-density region with no similar training examples nearby.",
            estimated_effort="medium",
        ),
        RemediationStep(
            action_type="FINE_TUNING",
            priority=2,
            description="Fine-tune CLIP on domain-specific data if OOD failures are systematic across a category.",
            rationale="Persistent OOD failures in a region indicate the model has not seen this distribution during pre-training.",
            estimated_effort="high",
        ),
    ]

    if failure_layer is not None and failure_layer <= EARLY_LAYER_THRESHOLD:
        steps.insert(0, RemediationStep(
            action_type="PREPROCESSING",
            priority=1,
            description="Apply image normalisation (contrast stretching, CLAHE) before encoding.",
            rationale=(
                f"Failure localised to early layer {failure_layer}, suggesting the input signal "
                "itself is problematic (lighting, contrast) rather than high-level semantics."
            ),
            estimated_effort="low",
        ))

    return steps


def _rules_for_boundary(
    top_labels: list[str],
    failure_layer: Optional[int],
) -> list[RemediationStep]:
    """Rules for BOUNDARY failures — image sits between class clusters."""
    label_str = ", ".join(top_labels[:3]) if top_labels else "multiple classes"
    steps = [
        RemediationStep(
            action_type="PROMPT_ENGINEERING",
            priority=1,
            description=(
                f"Refine text prompts to increase separation between confused classes: {label_str}. "
                "Use more distinctive descriptors (e.g. 'a close-up photo of a X' vs 'a photo of a X')."
            ),
            rationale=(
                "Boundary geometry indicates the image embedding sits between class clusters. "
                "More discriminative prompts shift the effective decision boundary."
            ),
            estimated_effort="low",
        ),
        RemediationStep(
            action_type="DATA_AUGMENTATION",
            priority=2,
            description=f"Add hard-negative examples near the {label_str} boundary to the retrieval pool.",
            rationale="Boundary cases benefit from explicit contrastive examples in the neighbourhood.",
            estimated_effort="medium",
        ),
    ]

    if failure_layer is not None and failure_layer >= LATE_LAYER_THRESHOLD:
        steps.insert(1, RemediationStep(
            action_type="FEW_SHOT_EXAMPLES",
            priority=2,
            description="Add prototypical examples of the target class to anchor the embedding neighbourhood.",
            rationale=(
                f"Failure localised to late layer {failure_layer} — high-level semantic representation "
                "is ambiguous. Prototype anchoring can shift the neighbourhood composition."
            ),
            estimated_effort="medium",
        ))

    return steps


def _rules_for_ambiguous(failure_layer: Optional[int]) -> list[RemediationStep]:
    """Rules when geometry is ambiguous — fall back to layer signal."""
    if failure_layer is None:
        return [
            RemediationStep(
                action_type="HUMAN_REVIEW",
                priority=1,
                description="Failure cause is not clearly geometric and probing did not localise a failure layer. Manual inspection recommended.",
                rationale="Neither OOD nor boundary geometry detected. No layer localisation available.",
                estimated_effort="low",
            )
        ]

    if failure_layer <= EARLY_LAYER_THRESHOLD:
        return [
            RemediationStep(
                action_type="PREPROCESSING",
                priority=1,
                description="Apply input preprocessing — contrast normalisation, denoising, or resolution upscaling.",
                rationale=f"Failure localised to early layer {failure_layer}, suggesting low-level signal degradation.",
                estimated_effort="low",
            ),
            RemediationStep(
                action_type="HUMAN_REVIEW",
                priority=2,
                description="Inspect the image for low-level quality issues (blur, noise, unusual colour space).",
                rationale="Early-layer failures often indicate input quality issues not visible in aggregate metrics.",
                estimated_effort="low",
            ),
        ]
    else:
        return [
            RemediationStep(
                action_type="PROMPT_ENGINEERING",
                priority=1,
                description="Try more specific or compositional text prompts for this image category.",
                rationale=f"Failure localised to mid/late layer {failure_layer} — semantic representation is breaking down.",
                estimated_effort="low",
            ),
            RemediationStep(
                action_type="FEW_SHOT_EXAMPLES",
                priority=2,
                description="Add similar examples to the retrieval pool to improve neighbourhood composition.",
                rationale="Mid/late layer failures benefit from better retrieval context.",
                estimated_effort="medium",
            ),
        ]


# ---------------------------------------------------------------------------
# History-grounded remediation via FAISS
# ---------------------------------------------------------------------------

class RemediationHistory:
    """Persistent FAISS index of past failure embeddings + remediation outcomes.

    This is the RAG component — retrieves similar past failures and their
    successful remediations to ground new recommendations in empirical evidence.
    """

    def __init__(self):
        self.index = None
        self.meta: list[dict] = []

    def load(self, path: str = REMEDIATION_HISTORY_PATH) -> "RemediationHistory":
        meta_path = path + ".meta"
        if not os.path.exists(path):
            logger.info("[RemediationHistory] No history at '%s'. Starting fresh.", path)
            return self
        self.index = faiss.read_index(path)
        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)
        logger.info("[RemediationHistory] Loaded %d entries.", self.index.ntotal)
        return self

    def save(self, path: str = REMEDIATION_HISTORY_PATH) -> None:
        if self.index is None:
            return
        meta_path = path + ".meta"
        faiss.write_index(self.index, path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.meta, f)
        logger.info("[RemediationHistory] Saved %d entries to '%s'.", self.index.ntotal, path)

    def add(
        self,
        embedding: np.ndarray,
        image_path: str,
        failure_type: str,
        failure_layer: Optional[int],
        remediation_applied: str,
        outcome_score: float,            # 0.0 = no improvement, 1.0 = fully resolved
    ) -> None:
        """Store a remediation outcome in the history index."""
        emb = embedding.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(emb)
        dim = emb.shape[1]

        if self.index is None:
            base = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIDMap(base)

        next_id = np.array([self.index.ntotal], dtype=np.int64)
        self.index.add_with_ids(emb, next_id)
        self.meta.append({
            "image_path": image_path,
            "failure_type": failure_type,
            "failure_layer": failure_layer,
            "remediation_applied": remediation_applied,
            "outcome_score": outcome_score,
        })

    def retrieve_similar(
        self,
        embedding: np.ndarray,
        k: int = 3,
        threshold: float = REMEDIATION_HISTORY_THRESHOLD,
    ) -> list[dict]:
        """Retrieve similar past failures with their remediation outcomes.

        Returns list of metadata dicts enriched with similarity score.
        Empty list if index is empty or no matches above threshold.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        emb = embedding.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(emb)
        k_actual = min(k, self.index.ntotal)
        scores, indices = self.index.search(emb, k_actual)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or float(score) < threshold:
                continue
            entry = dict(self.meta[int(idx)])
            entry["similarity"] = float(score)
            results.append(entry)

        return results


# ---------------------------------------------------------------------------
# Main remediation engine
# ---------------------------------------------------------------------------

class RemediationEngine:
    """Combines rule-based remediation with RAG history grounding."""

    def __init__(self, history: Optional[RemediationHistory] = None):
        self.history = history or RemediationHistory().load()

    def remediate(
        self,
        geometry: GeometryResult,
        probing: ProbingResult,
        image_embedding: Optional[np.ndarray] = None,
    ) -> RemediationResult:
        """Generate remediation recommendations for a failure case.

        Combines rule-based recommendations from geometry/probing signals
        with RAG retrieval from failure history when an embedding is available.

        Args:
            geometry: Output of geometry.analyse_geometry().
            probing: Output of probing.ProbingAnalyser.analyse().
            image_embedding: CLIP embedding for history retrieval (optional).

        Returns:
            RemediationResult with prioritised steps and overall summary.
        """
        failure_layer = probing.failure_layer
        failure_type = geometry.failure_type

        # --- Rule-based steps ---
        if geometry.is_ood:
            steps = _rules_for_ood(failure_layer)
        elif geometry.is_boundary:
            steps = _rules_for_boundary(geometry.top_neighbour_labels, failure_layer)
        else:
            steps = _rules_for_ambiguous(failure_layer)

        # --- RAG history retrieval ---
        similar_cases: list[dict] = []
        grounded = False

        if image_embedding is not None:
            similar_cases = self.history.retrieve_similar(image_embedding)
            if similar_cases:
                grounded = True
                # Promote any historically successful remediations to priority 1
                successful = [c for c in similar_cases if c.get("outcome_score", 0) >= 0.7]
                if successful:
                    best = successful[0]
                    steps.insert(0, RemediationStep(
                        action_type=best.get("remediation_applied", "HUMAN_REVIEW"),
                        priority=1,
                        description=(
                            f"Historically effective for similar failures "
                            f"(similarity={best['similarity']:.2f}, outcome={best['outcome_score']:.2f}): "
                            f"apply the same remediation as case '{os.path.basename(best['image_path'])}'."
                        ),
                        rationale="Retrieved from failure history — empirically validated remediation.",
                        estimated_effort="low",
                    ))

        # --- Re-number priorities ---
        for i, step in enumerate(steps, start=1):
            step.priority = i

        # --- Summary ---
        layer_str = f"layer {failure_layer}" if failure_layer is not None else "unlocalisable layer"
        summary = (
            f"Failure type: {failure_type}. "
            f"Representation breaks down at {layer_str}. "
            f"{len(steps)} remediation step(s) recommended. "
            f"{'Grounded in ' + str(len(similar_cases)) + ' similar historical case(s).' if grounded else 'Cold-start: rule-based only.'}"
        )

        return RemediationResult(
            steps=steps,
            failure_type=failure_type,
            failure_layer=failure_layer,
            overall_summary=summary,
            retrieved_similar_cases=similar_cases,
            remediation_grounded_in_history=grounded,
        )