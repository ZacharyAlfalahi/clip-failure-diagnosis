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
    SCALE_MISMATCH, LOW_TEXTURE_REGION, LIGHTING_EXTREME,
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


def _tags_from_interpretability(
    interp: InterpretabilityResult,
    signals,
    cohort_mean_confidence: float = 0.0,
    cohort_mean_entropy: float = 0.0,
) -> list[str]:
    """Assign failure tags from interpretability signals.

    Calibrated against actual ImageNet-A signal distributions (n=478 failures):
      geometry: 95.4% BOUNDARY / 4.6% OOD
      confidence: p25=0.0113, median=0.0129, p75=0.0160
      purity: p25=0.041, median=0.068, p75=0.102
      mean_dist: p25=0.195, median=0.248, p75=0.290
      margin: p25=0.0005, median=0.0012, p75=0.0027
      layer: 0-3 early (27.9%), 4-7 mid (17.2%), 8-11 late (50%)

    Tag logic:
      BOUNDARY_FAILURE       — geometry=BOUNDARY (95% of failures)
      OOD_FAILURE            — geometry=OOD (5% of failures)
      FINE_GRAINED_CONFUSION — BOUNDARY + purity < median (0.068)
                               ~50% of BOUNDARY failures = ~12% overall
      ZERO_SHOT_CONFUSION    — confidence < median (0.0129)
                               bottom 50% of confidence distribution
      LOW_TEXTURE_REGION     — layer 2-3 (12.9% of failures)
      SCALE_MISMATCH         — layer 4-7 + mean_dist > p25 (0.195)
                               ~17% × ~75% = ~13% of failures
      LIGHTING_EXTREME       — layer 0-1 + margin < p75 (0.0027)
                               ~15% × ~75% = ~11% of failures
    """
    early_layer_threshold = getattr(config, "EARLY_LAYER_THRESHOLD", 3)

    tags: list[str] = []
    geo = interp.geometry_failure_type
    layer = interp.failure_layer
    purity = interp.neighbourhood_purity
    mean_dist = interp.mean_neighbour_distance

    # --- Primary structural tag (geometry) ---
    if geo == "OOD":
        tags.append(OOD_FAILURE)
    elif geo == "BOUNDARY":
        tags.append(BOUNDARY_FAILURE)

    # --- FINE_GRAINED_CONFUSION ---
    # Purity below median (0.068) — bottom half of BOUNDARY failures.
    # Low purity = genuinely mixed neighbourhood with many competing classes.
    if geo == "BOUNDARY" and purity < 0.068:
        tags.append(FINE_GRAINED_CONFUSION)

    # --- ZERO_SHOT_CONFUSION ---
    # Confidence below median (0.0129) — bottom half of confidence distribution.
    # On run 2, use cohort mean for relative discrimination.
    if cohort_mean_confidence > 0:
        if signals.clip_confidence < cohort_mean_confidence * 0.80:
            tags.append(ZERO_SHOT_CONFUSION)
    else:
        if signals.clip_confidence < 0.0129:
            tags.append(ZERO_SHOT_CONFUSION)

    # --- Layer-dependent visual tags ---
    # Applied regardless of geometry since 95% of failures are BOUNDARY.
    # Each layer range maps to a distinct visual failure mode.
    if layer is not None:
        if layer <= 1:
            # Layers 0-1 (15%): input-level failure.
            # Near-zero margin (< p75=0.0027) = flat CLIP distribution
            # consistent with degraded input signal (lighting/exposure).
            if signals.clip_margin < 0.0027:
                tags.append(LIGHTING_EXTREME)

        elif layer <= early_layer_threshold:
            # Layers 2-3 (13%): low-level texture/edge processing.
            # Failure here = insufficient surface features for CLIP to work with.
            tags.append(LOW_TEXTURE_REGION)

        elif layer <= 7:
            # Layers 4-7 (17%): mid-level shape/object processing.
            # Failure here with mean_dist > p25 (0.195) = unusual object
            # presentation, consistent with scale/framing issues.
            if mean_dist > 0.195:
                tags.append(SCALE_MISMATCH)

        # Layers 8-11 (50%): late semantic failure.
        # Captured by BOUNDARY_FAILURE + FINE_GRAINED_CONFUSION already.

    # --- No probe bank fallback ---
    else:
        if signals.clip_margin < 0.0005:
            tags.append(LIGHTING_EXTREME)

    # Deduplicate preserving order, filter to valid tags
    seen: set[str] = set()
    result: list[str] = []
    for t in tags:
        if t not in seen and t in VALID_TAGS:
            seen.add(t)
            result.append(t)

    return result or [OOD_FAILURE]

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


def _build_query_event(image_path: str, img_data: Optional[dict], signals, interp: Optional[InterpretabilityResult], clip_top_categories: list | None = None) -> EventSummary:
    """Build EventSummary for LLM prompt construction."""
    summary = EventSummary.from_image_data(-1, img_data) if img_data else EventSummary(
        image_id=-1, image_path=image_path, captions=[], detected_objects=[],
        detection_count=0, width=0, height=0,
    )
    summary.model_signals = signals
    summary.interpretability = interp
    summary._clip_top_categories = clip_top_categories or []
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
        meta_fname = Path(v.get("image_path", "")).name
        if meta_fname == fname:
            return v
    # Print mismatch info on first miss to help diagnose path issues
    sample_paths = [v.get("image_path", "") for v in list(data_dict.values())[:2]]
    print(f"  [WARN] img_data lookup miss for '{fname}'. Metadata path samples: {sample_paths}")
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

    # Cohort stats — accumulated during the run for ZERO_SHOT_CONFUSION rule.
    # On run 1 these stay 0.0 and absolute thresholds are used as fallback.
    # On run 2+ they reflect the actual batch distribution.
    cohort_confidence_sum = 0.0
    cohort_entropy_sum = 0.0
    cohort_failure_count = 0
    cohort_mean_confidence = 0.0
    cohort_mean_entropy = 0.0

    for i, image_path in enumerate(image_paths):
        image_path_str = str(image_path)
        event_id = _make_event_id(i)
        img_data = data_dict.get(image_path_str) or _find_img_data(image_path_str, data_dict)
        gt_label_display = (img_data.get("ground_truth_label") if img_data else None) or "unknown"
        print(f"\n[{i+1}/{len(image_paths)}] {event_id} | gt={gt_label_display} | {Path(image_path_str).name}")

        try:
            # ----------------------------------------------------------------
            # Stage 0: CLIP signal extraction (GT-grounded failure definition)
            # ----------------------------------------------------------------
            gt_label = img_data.get("ground_truth_label") if img_data else None
            gt_caption = img_data.get("captions", [None])[0] if img_data else None
            signal_result = run_signal_extraction(
                image_path_str, clip_model, faiss_index, data_dict,
                text_embeddings, ground_truth_label=gt_label, gt_caption=gt_caption,
            )

            emb = embed_image(image_path_str, clip_model, caption=gt_caption)

            # ----------------------------------------------------------------
            # SUCCESS PATH
            # ----------------------------------------------------------------
            if not signal_result.is_failure_candidate:
                n_success += 1
                print(f"  [CLIP] ✓ SUCCESS — GT in top-5 | conf={signal_result.signals.clip_confidence:.3f}")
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
            print(f"  [CLIP] ✗ FAILURE — GT not in top-5 | conf={signal_result.signals.clip_confidence:.3f} | entropy={signal_result.signals.clip_entropy:.3f}")

            # Accumulate cohort stats for ZERO_SHOT_CONFUSION relative threshold
            cohort_confidence_sum += signal_result.signals.clip_confidence
            cohort_entropy_sum += signal_result.signals.clip_entropy
            cohort_failure_count += 1
            cohort_mean_confidence = cohort_confidence_sum / cohort_failure_count
            cohort_mean_entropy = cohort_entropy_sum / cohort_failure_count

            # ----------------------------------------------------------------
            # FAILURE PATH — Layer 1: Interpretability
            # ----------------------------------------------------------------
            probing_result = probe_analyser.analyse(image_path_str, clip_model)
            geometry_result = analyse_geometry(
                image_path_str, clip_model, faiss_index, data_dict, gt_caption=gt_caption,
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
                n_distinct_labels=geometry_result.n_distinct_labels,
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
                "mean_neighbour_distance": geometry_result.mean_neighbour_distance,
                "local_density": geometry_result.local_density,
            }
            print(f"  [Layer 1] geometry={geometry_result.failure_type} | failure_layer={probing_result.failure_layer} | purity={geometry_result.neighbourhood_purity:.3f} | mean_dist={geometry_result.mean_neighbour_distance:.3f}")
            severity = _severity_from_signals(signal_result.signals, geometry_result.failure_type)

            # ----------------------------------------------------------------
            # FAILURE PATH — Layer 2: Agentic routing
            # Three stages in strict order:
            #   Stage 1: Tag history lookup  — fast, no LLM, inherit if high sim
            #   Stage 2: LLM RAG diagnosis   — uses failure history as context
            #   Stage 3: Novel failure        — interpretability inconclusive
            # ----------------------------------------------------------------

            # Retrieve failure neighbours and contrastive successes for Stage 2 RAG context
            failure_neighbours = lookup_similar_failures(emb, failure_index, failure_meta, query_image_path=image_path_str)
            contrastive_neighbours = lookup_contrastive_successes(emb, success_index, success_meta, query_image_path=image_path_str)

            llm_diagnosis: Optional[TaggingResult] = None
            agent_result: Optional[dict] = None
            known_failure_threshold = getattr(config, "KNOWN_FAILURE_THRESHOLD", 0.85)

            # Determine primary tag from geometry — deterministic
            from schemas import OOD_FAILURE, BOUNDARY_FAILURE
            if geometry_result.failure_type == "OOD":
                primary_tag = OOD_FAILURE
            elif geometry_result.failure_type == "BOUNDARY":
                primary_tag = BOUNDARY_FAILURE
            else:
                primary_tag = OOD_FAILURE  # safe default for AMBIGUOUS

            # ----------------------------------------------------------------
            # Stage 1: Tag history — skip LLM entirely if we have seen a very
            # similar failure before and already know its tags.
            # Uses tag_history_store (fast lookup, written after every failure).
            # ----------------------------------------------------------------
            history_match = lookup_history(
                emb, tag_history_index, tag_history_meta,
                threshold=known_failure_threshold,
                query_image_path=image_path_str,
            )

            if history_match is not None:
                cos_sim = history_match["cos_sim"]
                inherited_tags = history_match["tags"]
                print(f"  [Stage 1] ✓ Tag history hit (sim={cos_sim:.4f} ≥ {known_failure_threshold}) — inheriting tags: {inherited_tags}")
                tags = inherited_tags
                # Inherit the original explanation verbatim — it's tag/signal-based
                # not image-specific, so valid to inherit for similar failures
                inherited_summary = history_match.get("summary", "")
                summary = (
                    inherited_summary if inherited_summary
                    else f"Similar to known failure cluster (cos_sim={cos_sim:.3f}). Tags: {inherited_tags}."
                )
                tag_source = "tag_history"
                agent_result = {
                    "decision": "auto_failure_tag",
                    "confidence": cos_sim,
                    "reasoning": summary,
                    "annotation_state": "auto_accepted",
                    "route": "tag_history",
                    "severity": severity,
                    "quality_check": {"passed": True, "reason": "", "metrics": {}},
                    "retrieval_route": {"status": "pass", "cluster_id": None,
                                       "max_similarity": cos_sim, "avg_similarity": cos_sim,
                                       "num_above_threshold": 1, "route": "high_similarity",
                                       "history_cos_sim": cos_sim},
                    "tag_trust": {"status": "auto_accepted", "tag_agreement": 1.0,
                                  "confidence": cos_sim, "reasoning": "Inherited from tag history."},
                    "llm_confidence": cos_sim, "quality_score": cos_sim, "evidence_strength": cos_sim,
                }

            # ----------------------------------------------------------------
            # Stage 3: Novel failure — check before LLM since there's no point
            # calling the LLM if interpretability has nothing to offer.
            # Fires when BOTH probing and geometry are inconclusive.
            # ----------------------------------------------------------------
            elif probing_result.failure_layer is None and geometry_result.failure_type == "AMBIGUOUS":
                print(f"  [Stage 3] NOVEL FAILURE — probing inconclusive + geometry=AMBIGUOUS → human review")
                tags = [primary_tag]  # geometry-derived primary tag even for ambiguous cases
                summary = (
                    "Failure is unexplained by the interpretability framework — "
                    "layer probing was inconclusive and embedding geometry is ambiguous. "
                    "Human review required to expand the failure taxonomy."
                )
                tag_source = "novel_failure"
                agent_result = {
                    "decision": "novel_failure_review",
                    "confidence": 0.0,
                    "reasoning": summary,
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
                    "llm_confidence": 0.0, "quality_score": 0.0, "evidence_strength": 0.0,
                }

            # ----------------------------------------------------------------
            # Stage 2: LLM RAG diagnosis — interpretability has signal, use
            # ----------------------------------------------------------------
            # Stage 2: Rule-based tags + LLM explanation
            # Tags fully determined by interpretability signals.
            # LLM writes explanation based on tags and scores only — no GT
            # label or predictions — so explanation is safe to inherit.
            # ----------------------------------------------------------------
            else:
                tags = _tags_from_interpretability(
                    interp, signal_result.signals,
                    cohort_mean_confidence=cohort_mean_confidence,
                    cohort_mean_entropy=cohort_mean_entropy,
                )
                tag_source = "rule-based"

                if _llm_is_available() and _llm_diagnose is not None:
                    print(f"  [Stage 2] LLM generating explanation...")
                    try:
                        query_event = _build_query_event(
                            image_path_str, img_data, signal_result.signals, interp,
                            clip_top_categories=signal_result.clip_top_categories,
                        )
                        llm_diagnosis = _llm_diagnose(
                            query_event=query_event,
                            failure_neighbours=failure_neighbours,
                            contrastive_neighbours=contrastive_neighbours,
                            geometry_type=geometry_result.failure_type,
                            primary_tag=primary_tag,
                            rule_based_tags=tags,
                        )
                        summary = llm_diagnosis.summary
                        tag_source = "rule-based+llm-explanation"
                        print(f"  [LLM] ✓ Explanation: {summary[:100]}...")
                    except Exception as e:
                        print(f"  [LLM] ✗ Explanation failed: {e}")
                        summary = remediation_result.overall_summary
                else:
                    print(f"  [Stage 2] Ollama not available — rule-based summary")
                    summary = remediation_result.overall_summary

                # Agent routing decision
                print(f"  [Agent] Running routing pipeline...")
                diagnosis_dict = llm_diagnosis.to_dict() if llm_diagnosis else None
                agent_result = run_failure_agent_pipeline(
                    signals=enriched_signals,
                    disagreement=signal_result.disagreement.to_dict(),
                    failure_neighbours=failure_neighbours,
                    contrastive_neighbours=contrastive_neighbours,
                    diagnosis_result=diagnosis_dict,
                )
                if agent_result.get("decision") == "novel_failure_review" and not _llm_is_available():
                    agent_result["decision"] = "send_to_review"
                    agent_result["annotation_state"] = "human_review"
                    agent_result["route"] = "interpretability"
                    agent_result["reasoning"] = (
                        f"LLM unavailable. Failure diagnosable — "
                        f"geometry={geometry_result.failure_type}, "
                        f"failure_layer={probing_result.failure_layer}. "
                        f"{remediation_result.overall_summary}"
                    )
                print(f"  [Agent] ✓ decision={agent_result.get('decision')} | route={agent_result.get('route')} | confidence={agent_result.get('confidence', 0):.2f}")

            print(f"  [Tags] Source={tag_source} | tags={tags} | geometry={geometry_result.failure_type} | layer={probing_result.failure_layer}")

            # Use LLM evidence_ids when available; fall back to top failure neighbours
            if llm_diagnosis and llm_diagnosis.evidence_ids:
                final_evidence_ids = llm_diagnosis.evidence_ids
            else:
                final_evidence_ids = [n.get("image_path", "") for n in failure_neighbours[:3]]

            tagging_result = TaggingResult(
                tags=tags,
                evidence_ids=final_evidence_ids,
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