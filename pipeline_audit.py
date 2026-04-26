""" Integrated Failure Audit Pipeline
=======================================
Combines representation-level interpretability (Layer 1) with agentic
routing (Layer 2) for a complete failure analysis pipeline.

Decision order per image:

  SUCCESS PATH:
    1. CLIP signal extraction (GT-grounded failure definition)
    2. Add to success pool → done

  FAILURE PATH:
    1. CLIP signal extraction
    2. Interpretability — probing (layer localisation) + geometry (OOD/BOUNDARY)
    3. Remediation — rule-based recommendations from interpretability signals
    4. Agent routing — 3-stage pipeline using enriched signals:
         Stage 1: Known failure cluster (FAISS similarity >= threshold → auto-tag)
         Stage 2: RAG diagnosis (Ollama LLM with failure history context)
         Stage 3: Novel failure (no close neighbours → human review)
    5. Store failure embedding in history pools

Layer 1 (interpretability) enriches the signals that Layer 2 (agent) routes on.
The agent makes the final annotation decision; interpretability explains why.
"""

from __future__ import annotations

import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import config
from schemas import (
    EventSummary, InterpretabilityResult, TaggingResult,
    VALID_TAGS, OOD_FAILURE, BOUNDARY_FAILURE,
    ZERO_SHOT_CONFUSION, FINE_GRAINED_CONFUSION,
)
from inference.model_runner import run_signal_extraction, _encode_coco_text_prompts
from interpretability.probing import ProbingAnalyser
from interpretability.geometry import analyse_geometry
from interpretability.remediation import RemediationEngine
from stores.tag_history_store import embed_image, load_history, lookup_history, add_to_history, save_history
from stores.failure_history_store import (
    load_failure_history, save_failure_history,
    add_failure, add_success,
    lookup_similar_failures, lookup_contrastive_successes,
)
from dashboard.agent import run_failure_agent_pipeline

# LLM diagnosis — optional, requires Ollama running locally
try:
    from tagging.rag_tagger import diagnose_failure as _llm_diagnose
    from inference.llm_client import check_model_available
    _LLM_AVAILABLE = None  # evaluated lazily on first run
except ImportError:
    _llm_diagnose = None
    check_model_available = None
    _LLM_AVAILABLE = False

METADATA_PATH = "image_metadata.pkl"
IMAGE_EXTENSIONS = getattr(config, "IMAGE_EXTENSIONS", {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"})
IMAGE_FOLDER = getattr(config, "IMAGE_FOLDER", "images/")


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _make_event_id(index: int) -> str:
    return f"evt_{index:04d}"


def _llm_is_available() -> bool:
    """Check once per batch whether Ollama is reachable."""
    global _LLM_AVAILABLE
    if _LLM_AVAILABLE is None and check_model_available is not None:
        _LLM_AVAILABLE = check_model_available()
        status = "available" if _LLM_AVAILABLE else "not reachable — falling back to rule-based remediation"
        print(f"[Audit] Ollama LLM: {status}")
    return bool(_LLM_AVAILABLE)


def _tags_from_interpretability(interp: InterpretabilityResult, signals) -> list[str]:
    """Derive failure mode tags from interpretability signals (rule-based fallback)."""
    tags: list[str] = []
    if interp.geometry_failure_type == "OOD":
        tags.append(OOD_FAILURE)
    elif interp.geometry_failure_type == "BOUNDARY":
        tags.append(BOUNDARY_FAILURE)
    if signals.zero_shot_fail:
        tags.append(ZERO_SHOT_CONFUSION)
    if signals.clip_neighbourhood_purity < 0.4 and BOUNDARY_FAILURE not in tags:
        tags.append(FINE_GRAINED_CONFUSION)
    seen: set[str] = set()
    result: list[str] = []
    for t in tags:
        if t not in seen and t in VALID_TAGS:
            seen.add(t)
            result.append(t)
    return result or [ZERO_SHOT_CONFUSION]


def _severity_from_signals(signals, geometry_type: str = "UNKNOWN") -> float:
    """Compute failure severity incorporating interpretability signals."""
    conf_component = 1.0 - signals.clip_confidence
    entropy_component = min(signals.clip_entropy / 6.32, 1.0)
    instability_component = signals.clip_retrieval_instability or 0.0
    base = 0.5 * conf_component + 0.3 * entropy_component + 0.2 * instability_component
    # OOD failures are higher severity — image is genuinely unlike training data
    if geometry_type == "OOD":
        base = min(1.0, base + 0.1)
    return round(float(base), 4)


def _build_query_event(image_path: str, img_data: Optional[dict], signals, interp: Optional[InterpretabilityResult]) -> EventSummary:
    """Build EventSummary for LLM prompt construction."""
    summary = EventSummary.from_image_data(-1, img_data) if img_data else EventSummary(
        image_id=-1, image_path=image_path, captions=[], detected_objects=[],
        detection_count=0, width=0, height=0,
    )
    summary.model_signals = signals
    summary.interpretability = interp
    return summary


def _build_record(
    event_id: str,
    image_path: str,
    img_data: Optional[dict],
    signal_result,
    interp_result: Optional[InterpretabilityResult],
    tagging_result: Optional[TaggingResult],
    agent_result: Optional[dict],
    route: str,
) -> dict:
    record: dict = {
        "event_id": event_id,
        "image_path": image_path,
        "timestamp": _now_iso(),
        "route": route,
        "is_failure_candidate": signal_result.is_failure_candidate,
        "model_signals": signal_result.signals.to_dict(),
        "cross_model_disagreement": signal_result.disagreement.to_dict(),
        "failure_diagnosis": tagging_result.to_dict() if tagging_result else None,
        "interpretability": interp_result.to_dict() if interp_result else None,
        "agent_result": agent_result,
        "annotation_state": (
            agent_result.get("annotation_state", "human_review")
            if agent_result else
            ("auto_accepted" if not signal_result.is_failure_candidate else "human_review")
        ),
    }
    if img_data:
        record["features"] = {
            "captions": img_data.get("captions", []),
            "detected_objects": list({d["label"] for d in img_data.get("detections", [])}),
            "ground_truth_label": img_data.get("ground_truth_label", ""),
        }
    return record


def _find_img_data(image_path: str, data_dict: dict) -> Optional[dict]:
    fname = Path(image_path).name
    for v in data_dict.values():
        if Path(v.get("image_path", "")).name == fname:
            return v
    return None


def run_audit_batch(image_paths: list, clip_model, faiss_index, data_dict: dict) -> dict:
    """Run the integrated interpretability + agentic audit pipeline."""

    # Load shared components once
    text_embeddings = _encode_coco_text_prompts(clip_model)
    probe_analyser = ProbingAnalyser.load()
    remediation_engine = RemediationEngine()

    # Tag history (fast lookup for repeat failures)
    tag_history_index, tag_history_meta = load_history()

    # Failure/success dual pool (agent institutional memory)
    failure_index, failure_meta, success_index, success_meta = load_failure_history()

    results = []
    n_failures = n_success = n_errors = 0

    for i, image_path in enumerate(image_paths):
        image_path_str = str(image_path)
        event_id = _make_event_id(i)
        img_data = data_dict.get(image_path_str) or _find_img_data(image_path_str, data_dict)

        try:
            # ----------------------------------------------------------------
            # Stage 0: CLIP signal extraction (GT-grounded failure definition)
            # ----------------------------------------------------------------
            gt_label = img_data.get("ground_truth_label") if img_data else None
            signal_result = run_signal_extraction(
                image_path_str, clip_model, faiss_index, data_dict,
                text_embeddings, ground_truth_label=gt_label,
            )

            emb = embed_image(image_path_str, clip_model)

            # ----------------------------------------------------------------
            # SUCCESS PATH
            # ----------------------------------------------------------------
            if not signal_result.is_failure_candidate:
                n_success += 1
                success_index, success_meta = add_success(
                    emb=emb,
                    image_path=image_path_str,
                    signals=signal_result.signals.to_dict(),
                    index=success_index,
                    meta=success_meta,
                )
                results.append(_build_record(
                    event_id, image_path_str, img_data,
                    signal_result, None, None, None, "success",
                ))
                continue

            n_failures += 1

            # ----------------------------------------------------------------
            # FAILURE PATH — Layer 1: Interpretability
            # ----------------------------------------------------------------
            probing_result = probe_analyser.analyse(image_path_str, clip_model)
            geometry_result = analyse_geometry(
                image_path_str, clip_model, faiss_index, data_dict,
            )
            remediation_result = remediation_engine.remediate(
                geometry=geometry_result,
                probing=probing_result,
                image_embedding=(
                    signal_result.img_embedding.flatten()
                    if signal_result.img_embedding is not None else None
                ),
            )

            interp = InterpretabilityResult(
                failure_layer=probing_result.failure_layer,
                failure_layer_accuracy=probing_result.failure_layer_accuracy,
                layer_accuracies=probing_result.layer_accuracies,
                geometry_failure_type=geometry_result.failure_type,
                geometry_summary=geometry_result.geometry_summary,
                neighbourhood_purity=geometry_result.neighbourhood_purity,
                mean_neighbour_distance=geometry_result.mean_neighbour_distance,
                local_density=geometry_result.local_density,
                top_neighbour_labels=geometry_result.top_neighbour_labels,
                remediation_summary=remediation_result.overall_summary,
                remediation_steps=[s.__dict__ for s in remediation_result.steps],
                remediation_grounded_in_history=remediation_result.remediation_grounded_in_history,
            )

            # Enrich signals with interpretability outputs for agent routing
            enriched_signals = {
                **signal_result.signals.to_dict(),
                "geometry_failure_type": geometry_result.failure_type,
                "failure_layer": probing_result.failure_layer,
                "neighbourhood_purity": geometry_result.neighbourhood_purity,
            }
            severity = _severity_from_signals(signal_result.signals, geometry_result.failure_type)

            # ----------------------------------------------------------------
            # FAILURE PATH — Layer 2: Agentic routing
            # ----------------------------------------------------------------

            # Retrieve similar past failures + contrastive successes
            failure_neighbours = lookup_similar_failures(emb, failure_index, failure_meta)
            contrastive_neighbours = lookup_contrastive_successes(emb, success_index, success_meta)

            # LLM diagnosis (Stage 2 of agent) — optional, requires Ollama
            llm_diagnosis: Optional[TaggingResult] = None
            if _llm_is_available() and _llm_diagnose is not None:
                try:
                    query_event = _build_query_event(
                        image_path_str, img_data, signal_result.signals, interp,
                    )
                    llm_diagnosis = _llm_diagnose(
                        query_event=query_event,
                        failure_neighbours=failure_neighbours,
                        contrastive_neighbours=contrastive_neighbours,
                    )
                except Exception as e:
                    print(f"[Audit] LLM diagnosis failed for {image_path_str}: {e}")

            # Check whether interpretability produced a clean signal.
            # If both probing and geometry are inconclusive, this is a
            # genuinely novel failure — the system has hit its diagnostic
            # limit, not just an unseen image.
            is_interpretability_ambiguous = (
                probing_result.failure_layer is None
                and geometry_result.failure_type == "AMBIGUOUS"
            )

            if is_interpretability_ambiguous:
                # Stage 3: Novel failure — bypass agent routing entirely.
                # The agent's novelty_threshold check would just fire on
                # similarity, but that's not the same as being unexplained.
                # This fires specifically when the system cannot diagnose it.
                agent_result = {
                    "decision": "novel_failure_review",
                    "confidence": 0.0,
                    "reasoning": (
                        "Failure is unexplained by the interpretability framework — "
                        "layer probing was inconclusive (no failure layer detected) "
                        "and embedding geometry is ambiguous (neither OOD nor BOUNDARY). "
                        "Human review required to expand the failure taxonomy."
                    ),
                    "annotation_state": "novel_failure",
                    "route": "novel_failure",
                    "severity": severity,
                    "quality_check": {"passed": True, "reason": "", "metrics": {}},
                    "retrieval_route": {"status": "pass", "cluster_id": None,
                                       "max_similarity": 0.0, "avg_similarity": 0.0,
                                       "num_above_threshold": 0, "route": "low_similarity",
                                       "history_cos_sim": None},
                    "tag_trust": {"status": "human_review", "tag_agreement": 0.0,
                                  "confidence": 0.0, "reasoning": "Interpretability ambiguous."},
                    "llm_confidence": 0.0,
                    "quality_score": 0.0,
                    "evidence_strength": 0.0,
                }
                tags = [ZERO_SHOT_CONFUSION]  # safest default tag
                summary = agent_result["reasoning"]
            else:
                # Stages 1 & 2: Run agent pipeline with enriched signals
                diagnosis_dict = llm_diagnosis.to_dict() if llm_diagnosis else None
                agent_result = run_failure_agent_pipeline(
                    signals=enriched_signals,
                    disagreement=signal_result.disagreement.to_dict(),
                    failure_neighbours=failure_neighbours,
                    contrastive_neighbours=contrastive_neighbours,
                    diagnosis_result=diagnosis_dict,
                )

                # Override agent novel_failure_review only when LLM was NOT available.
                # When Ollama is running, the agent's Stage 2 LLM diagnosis has already
                # produced a causal tag — trust its routing decision.
                # When Ollama is down, the agent had no LLM to work with so its
                # novel_failure_review is based on similarity alone (unreliable on
                # early runs with sparse history). In that case, fall back to
                # interpretability-grounded send_to_review instead of human review.
                if (
                    agent_result.get("decision") == "novel_failure_review"
                    and not _llm_is_available()
                ):
                    agent_result["decision"] = "send_to_review"
                    agent_result["annotation_state"] = "human_review"
                    agent_result["route"] = "interpretability"
                    agent_result["reasoning"] = (
                        f"LLM unavailable. No similar past failures found but failure "
                        f"is diagnosable — geometry={geometry_result.failure_type}, "
                        f"failure_layer={probing_result.failure_layer}. "
                        f"{remediation_result.overall_summary}"
                    )

                # Derive final tags — prefer LLM diagnosis, fall back to interpretability rules
                if llm_diagnosis and llm_diagnosis.tags:
                    tags = llm_diagnosis.tags
                    summary = llm_diagnosis.summary if hasattr(llm_diagnosis, "summary") else remediation_result.overall_summary
                else:
                    tags = _tags_from_interpretability(interp, signal_result.signals)
                    summary = remediation_result.overall_summary

            tagging_result = TaggingResult(
                tags=tags,
                evidence_ids=[n.get("image_path", "") for n in failure_neighbours[:3]],
                summary=summary,
                severity=severity,
            )

            # Update failure history pool
            failure_index, failure_meta = add_failure(
                emb=emb,
                image_path=image_path_str,
                tags=tags,
                severity=severity,
                signals=enriched_signals,
                index=failure_index,
                meta=failure_meta,
            )

            # Update tag history for fast repeat lookup
            tag_history_index, tag_history_meta = add_to_history(
                emb=emb,
                image_path=image_path_str,
                tags=tags,
                evidence_ids=tagging_result.evidence_ids,
                summary=summary,
                index=tag_history_index,
                meta=tag_history_meta,
            )

            results.append(_build_record(
                event_id, image_path_str, img_data,
                signal_result, interp, tagging_result, agent_result,
                agent_result.get("route", "interpretability"),
            ))

        except Exception as exc:
            n_errors += 1
            print(f"[Audit] Error on {image_path_str}: {exc}")
            traceback.print_exc()
            results.append({
                "event_id": event_id,
                "image_path": image_path_str,
                "timestamp": _now_iso(),
                "route": "error",
                "error": str(exc),
                "is_failure_candidate": False,
                "annotation_state": "error",
            })

    # Persist both stores
    if tag_history_index is not None:
        save_history(tag_history_index, tag_history_meta)
    save_failure_history(failure_index, failure_meta, success_index, success_meta)

    summary = {
        "total": len(image_paths),
        "failures": n_failures,
        "successes": n_success,
        "errors": n_errors,
    }
    print(f"[Audit] Complete — {n_failures} failures, {n_success} successes, {n_errors} errors.")
    return {"results": results, "summary": summary}