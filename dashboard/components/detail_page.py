""" Full event detail page — tailored for ML/QA practitioners.

Sections:
    1. Header + image
    2. Tagging stage trace (Quality → Retrieval Route → Tag Trust)
    3. Failure audit trace (Known Check → RAG Diagnosis → Novel Pool) — conditional
    4. Proposed tags + LLM summary
    5. Confidence decomposition
    6. Tier-1 model signals
    7. Tier-2 brittleness — conditional
    8. Tri-model consensus
    9. Retrieved neighbours (evidence)
   10. Contrastive successes — conditional
   11. Agent decision + human review
   12. Change history
"""

from __future__ import annotations

import streamlit as st

import config as root_config
from dashboard.components.change_history import render_change_history
from dashboard.components.event_viewer import render_tag_pills
from dashboard.components.evidence_panel import render_evidence_panel
from dashboard.components.tag_review import render_tag_review
from dashboard.config import (
    AGENT_DECISION_STYLES,
    ANNOTATION_STATE_STYLES,
    Colors,
    ROUTE_STYLES,
    Typography,
    coco_image_url,
)


def render_detail_page(store) -> None:
    event_id = st.session_state.get("selected_event_id")
    if not event_id:
        st.session_state.current_view = "grid"
        st.rerun()
        return

    event = store.get_event(event_id)
    if not event:
        st.warning(f"Event {event_id} not found.")
        if st.button("Back to queue"):
            st.session_state.current_view = "grid"
            st.rerun()
        return

    if st.button("Back to queue", key="back_to_grid"):
        st.session_state.current_view = "grid"
        st.rerun()

    _render_header(event)
    _render_image(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    _render_tagging_stage_trace(event)

    if event.failure_diagnosis is not None or event.model_signals is not None:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        _render_failure_stage_trace(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    _render_tags_and_summary(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    _render_confidence_decomposition(event)

    if event.model_signals is not None:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        _render_tier1_signals(event)

        if _has_tier2(event.model_signals):
            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            _render_tier2_brittleness(event)

    if event.cross_model_disagreement is not None:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        _render_consensus(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    render_evidence_panel(event, store)

    if event.failure_diagnosis is not None and event.failure_diagnosis.contrastive_ids:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        _render_contrastive_successes(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    _render_decision_and_review(event, store)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    render_change_history(event, store)


# ---------------------------------------------------------------------------
# Header + image
# ---------------------------------------------------------------------------

def _render_header(event) -> None:
    state_color, state_dim, state_label = ANNOTATION_STATE_STYLES.get(
        event.annotation_state, (Colors.text_tertiary(), "rgba(0,0,0,0.04)", event.annotation_state)
    )
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:20px;">'
        f'<div>'
        f'<span style="font-family:{Typography.HEADING_FAMILY};font-size:28px;font-weight:600;'
        f'color:{Colors.text_primary()};letter-spacing:-0.02em;">{event.event_id}</span>'
        f'<span style="font-size:13px;color:{Colors.text_tertiary()};margin-left:12px;">COCO {event.coco_image_id}</span>'
        f'</div>'
        f'<span class="agent-badge" style="background:{state_dim};color:{state_color};">{state_label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_image(event) -> None:
    img_url = event.image_path if event.image_path.startswith("http") else coco_image_url(event.coco_image_id)
    st.markdown(
        f'<div class="image-container" style="max-height:500px;">'
        f'<img src="{img_url}" style="width:100%;max-height:500px;object-fit:contain;display:block;"'
        f' onerror="this.parentElement.innerHTML=\'<div style=padding:40px;text-align:center;color:{Colors.text_tertiary()}>Image unavailable</div>\'">'
        f'</div>',
        unsafe_allow_html=True,
    )


def _section_header(title: str) -> None:
    st.markdown(
        f'<div style="margin-bottom:12px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;'
        f'letter-spacing:0.06em;font-weight:500;">{title}</span></div>',
        unsafe_allow_html=True,
    )


def _stage_card(title: str, status_color: str, status_label: str, body: str, gate: str | None = None) -> str:
    gate_html = (
        f'<div style="font-size:11px;color:{Colors.text_faint()};margin-top:6px;font-family:{Typography.MONO_FAMILY};">'
        f'gate: {gate}</div>' if gate else ''
    )
    return (
        f'<div class="event-card" style="border-left:3px solid {status_color};margin-bottom:10px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
        f'<span style="font-size:13px;font-weight:500;color:{Colors.text_primary()};">{title}</span>'
        f'<span class="agent-badge" style="background:{status_color};color:#fff;font-size:10px;">{status_label}</span>'
        f'</div>'
        f'<div style="font-size:12px;color:{Colors.text_secondary()};">{body}</div>'
        f'{gate_html}'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Stage traces
# ---------------------------------------------------------------------------

def _render_tagging_stage_trace(event) -> None:
    _section_header("Tagging pipeline trace")
    agent = event.agent_decision

    qc = agent.quality_check
    q_color = Colors.SUCCESS if qc.passed else Colors.DANGER
    q_label = "PASS" if qc.passed else "FAIL"
    metrics = qc.metrics
    q_body = (
        f'{metrics.image_width}x{metrics.image_height} &middot; coverage {metrics.detection_coverage:.3f}'
        f'<br/><span style="color:{Colors.text_tertiary()};">{qc.reason or "All quality checks passed."}</span>'
    )

    route = agent.retrieval_route
    r_color, _, r_label = ROUTE_STYLES.get(route.route, (Colors.text_tertiary(), "", route.route))
    history_chip = ""
    if route.route == "history" and route.history_cos_sim is not None:
        history_chip = (
            f' &middot; <span style="color:{Colors.SUCCESS};font-weight:600;">'
            f'history cos_sim {route.history_cos_sim:.3f}</span>'
        )
    r_body = (
        f'max sim {route.max_similarity:.2f} &middot; avg sim {route.avg_similarity:.2f} &middot; '
        f'{route.num_above_threshold} above threshold{history_chip}'
    )
    r_gate = f"THRESHOLD={root_config.THRESHOLD}, TAG_HISTORY_THRESHOLD={root_config.TAG_HISTORY_THRESHOLD}"

    tt = agent.tag_trust
    if tt.status == "auto_accept":
        t_color, t_label = Colors.SUCCESS, "AUTO ACCEPT"
    elif tt.status == "tag_conflict":
        t_color, t_label = Colors.DANGER, "TAG CONFLICT"
    elif tt.status == "skipped":
        t_color, t_label = Colors.text_tertiary(), "NOT APPLICABLE"
    else:
        t_color, t_label = Colors.WARNING, "HUMAN REVIEW"
    t_body = (
        f'confidence {tt.confidence:.2f} &middot; tag agreement {tt.tag_agreement:.2f}'
        f'<br/><span style="color:{Colors.text_tertiary()};">{tt.reasoning}</span>'
    )

    html = (
        _stage_card("Stage 1 — Quality Gate", q_color, q_label, q_body)
        + _stage_card("Stage 2 — Retrieval Route", r_color, r_label.upper(), r_body, gate=r_gate)
        + _stage_card("Stage 3 — Tag Trust", t_color, t_label, t_body)
    )
    st.markdown(html, unsafe_allow_html=True)


def _render_failure_stage_trace(event) -> None:
    _section_header("Failure audit trace")
    diag = event.failure_diagnosis
    route = diag.route if diag else ""
    severity = diag.severity if diag else 0.0

    if route == "known_failure":
        k_color, k_label = Colors.DANGER, "MATCH"
        k_body = f'Matched a confirmed failure in the FAISS failure pool (threshold {root_config.KNOWN_FAILURE_THRESHOLD}).'
    elif not route:
        k_color, k_label = Colors.SUCCESS, "NOT CHECKED"
        k_body = "No failure audit ran (event passed consensus)."
    else:
        k_color, k_label = Colors.text_tertiary(), "NO MATCH"
        k_body = f'No confirmed-failure match above {root_config.KNOWN_FAILURE_THRESHOLD}.'

    if route == "rag_diagnosis":
        r_color, r_label = Colors.ACCENT, "DIAGNOSED"
        tags = ", ".join(diag.failure_tags) if diag and diag.failure_tags else "(no tags)"
        r_body = f'LLM failure diagnosis: {tags}'
    elif not route:
        r_color, r_label = Colors.text_tertiary(), "SKIPPED"
        r_body = "No RAG diagnosis required."
    else:
        r_color, r_label = Colors.text_tertiary(), "SKIPPED"
        r_body = "Did not route through RAG diagnosis."

    if route == "novel_failure":
        n_color, n_label = "#7C3AED", "NOVEL"
        n_body = (
            f'Similarity to known failures below novelty cutoff '
            f'({root_config.NOVELTY_THRESHOLD}). Routed to novel failure pool.'
        )
    else:
        n_color, n_label = Colors.text_tertiary(), "N/A"
        n_body = "Not routed to novel failure pool."

    severity_color = Colors.DANGER if severity > 0.7 else (Colors.WARNING if severity > 0.3 else Colors.text_tertiary())
    severity_html = (
        f'<div style="margin-bottom:12px;font-size:12px;">'
        f'<span style="color:{Colors.text_tertiary()};">Severity:</span> '
        f'<span style="font-family:{Typography.MONO_FAMILY};color:{severity_color};font-weight:600;">{severity:.2f}</span> '
        f'<span style="color:{Colors.text_faint()};">(escalates at {root_config.SEVERITY_ESCALATION_THRESHOLD})</span>'
        f'</div>'
    )
    st.markdown(severity_html, unsafe_allow_html=True)

    html = (
        _stage_card("Known Check", k_color, k_label, k_body,
                    gate=f"KNOWN_FAILURE_THRESHOLD={root_config.KNOWN_FAILURE_THRESHOLD}")
        + _stage_card("RAG Diagnosis", r_color, r_label, r_body)
        + _stage_card("Novel Pool", n_color, n_label, n_body,
                      gate=f"NOVELTY_THRESHOLD={root_config.NOVELTY_THRESHOLD}")
    )
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tags + confidence decomposition
# ---------------------------------------------------------------------------

def _render_tags_and_summary(event) -> None:
    _section_header("LLM summary & proposed tags")
    st.markdown(
        f'<div style="font-size:13px;color:{Colors.text_secondary()};line-height:1.6;margin-bottom:12px;font-style:italic;">'
        f'{event.tag_proposal.evidence_summary}</div>',
        unsafe_allow_html=True,
    )
    render_tag_pills(event.tag_proposal.proposed_tags)

    if event.failure_diagnosis is not None and event.failure_diagnosis.causal_summary:
        st.markdown(
            f'<div style="margin-top:16px;font-size:11px;color:{Colors.text_tertiary()};'
            f'text-transform:uppercase;letter-spacing:0.06em;">Failure causal summary</div>'
            f'<div style="font-size:13px;color:{Colors.text_secondary()};line-height:1.6;margin-top:4px;">'
            f'{event.failure_diagnosis.causal_summary}</div>',
            unsafe_allow_html=True,
        )


def _render_confidence_decomposition(event) -> None:
    _section_header("Confidence decomposition")
    agent = event.agent_decision
    parts = [
        ("LLM confidence", agent.llm_confidence or event.tag_proposal.confidence, Colors.ACCENT),
        ("Quality score", agent.quality_score, Colors.SUCCESS),
        ("Evidence strength", agent.evidence_strength, Colors.text_primary()),
        ("Final agent confidence", agent.confidence, Colors.ACCENT),
    ]
    rows = ""
    for label, value, color in parts:
        val = float(value or 0.0)
        pct = max(0.0, min(1.0, val)) * 100
        rows += (
            f'<div style="margin-bottom:10px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">'
            f'<span style="font-size:12px;color:{Colors.text_secondary()};">{label}</span>'
            f'<span style="font-family:{Typography.MONO_FAMILY};font-size:12px;color:{color};font-weight:600;">{val:.2f}</span>'
            f'</div>'
            f'<div class="confidence-bar"><div class="confidence-fill" style="width:{pct}%;background:{color};"></div></div>'
            f'</div>'
        )
    st.markdown(rows, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model signals
# ---------------------------------------------------------------------------

def _render_tier1_signals(event) -> None:
    _section_header("Tier-1 model signals")
    s = event.model_signals

    rows = [
        ("CLIP confidence", s.clip_confidence, root_config.CLIP_ZERO_SHOT_FAIL_THRESHOLD, "below"),
        ("CLIP entropy", s.clip_entropy, root_config.CLIP_HIGH_ENTROPY_THRESHOLD, "above"),
        ("CLIP margin", s.clip_margin, root_config.CLIP_LOW_MARGIN_THRESHOLD, "below"),
        ("SAM IoU", s.sam_iou_score, 0.5, "below"),
        ("SAM stability", s.sam_stability_score, 0.7, "below"),
        ("SAM boundary ambiguity", s.sam_boundary_ambiguity, root_config.SAM_BOUNDARY_AMBIGUITY_THRESHOLD, "above"),
    ]

    html = '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;">'
    for label, value, threshold, direction in rows:
        fail = (value < threshold) if direction == "below" else (value > threshold)
        color = Colors.DANGER if fail else Colors.text_primary()
        html += (
            f'<div class="metric-card" style="padding:14px 16px;">'
            f'<div style="font-family:{Typography.MONO_FAMILY};font-size:18px;color:{color};font-weight:600;">{value:.3f}</div>'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.04em;margin-top:4px;">{label}</div>'
            f'<div style="font-size:10px;color:{Colors.text_faint()};margin-top:2px;">gate: {direction} {threshold}</div>'
            f'</div>'
        )
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def _has_tier2(signals) -> bool:
    return any(
        v is not None for v in (
            signals.clip_retrieval_instability,
            signals.sam_prompt_sensitivity,
            signals.sam_fragmentation_index,
            signals.dino_detection_confidence,
            signals.dino_localization_stability,
        )
    )


def _render_tier2_brittleness(event) -> None:
    _section_header("Tier-2 model brittleness")
    s = event.model_signals

    entries: list[tuple[str, float, str]] = []
    if s.clip_retrieval_instability is not None:
        entries.append(("CLIP retrieval instability", s.clip_retrieval_instability,
                        "How much CLIP top-k changes under input perturbation. Higher = more brittle."))
    if s.sam_prompt_sensitivity is not None:
        entries.append(("SAM prompt sensitivity", s.sam_prompt_sensitivity,
                        "Mask drift under prompt perturbation. Higher = less stable masks."))
    if s.sam_fragmentation_index is not None:
        entries.append(("SAM fragmentation index", s.sam_fragmentation_index,
                        "Mask fragmentation. Higher = more fragmented / occlusion."))
    if s.dino_detection_confidence is not None:
        entries.append(("DINO detection confidence", s.dino_detection_confidence,
                        "Avg detection confidence from GroundingDINO."))
    if s.dino_detection_count is not None:
        entries.append(("DINO detection count", float(s.dino_detection_count),
                        f"Total detections (crowding gate at {root_config.DINO_CROWDING_COUNT_THRESHOLD})."))
    if s.dino_localization_stability is not None:
        entries.append(("DINO localization stability", s.dino_localization_stability,
                        "Bounding-box stability under perturbation."))
    if s.dino_clip_label_agreement is not None:
        entries.append(("DINO ↔ CLIP label agreement", s.dino_clip_label_agreement,
                        "How well DINO labels agree with CLIP top class."))

    html = '<div style="display:grid;grid-template-columns:repeat(2,1fr);gap:12px;">'
    for label, value, tooltip in entries:
        html += (
            f'<div class="metric-card" style="padding:14px 16px;">'
            f'<div style="font-family:{Typography.MONO_FAMILY};font-size:18px;color:{Colors.text_primary()};font-weight:600;">{value:.3f}</div>'
            f'<div style="font-size:11px;color:{Colors.text_secondary()};margin-top:4px;font-weight:500;">{label}</div>'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-top:4px;line-height:1.4;">{tooltip}</div>'
            f'</div>'
        )
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def _render_consensus(event) -> None:
    _section_header("Tri-model consensus")
    d = event.cross_model_disagreement
    consensus_color = Colors.SUCCESS if d.all_model_consensus else Colors.DANGER
    consensus_label = "CONSENSUS" if d.all_model_consensus else "DISAGREEMENT"
    st.markdown(
        f'<div class="event-card" style="border-left:3px solid {consensus_color};">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
        f'<span style="font-size:13px;font-weight:500;color:{Colors.text_primary()};">CLIP &middot; SAM &middot; DINO</span>'
        f'<span class="agent-badge" style="background:{consensus_color};color:#fff;font-size:10px;">{consensus_label}</span>'
        f'</div>'
        f'<div style="font-size:12px;color:{Colors.text_secondary()};">'
        f'Scene consistency score: '
        f'<span style="font-family:{Typography.MONO_FAMILY};color:{consensus_color};font-weight:600;">{d.scene_consistency_score:.3f}</span> '
        f'<span style="color:{Colors.text_faint()};">(consensus gate {root_config.CONSENSUS_THRESHOLD})</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_contrastive_successes(event) -> None:
    _section_header("Contrastive successes — similar images that passed")
    ids = event.failure_diagnosis.contrastive_ids or []
    if not ids:
        return
    st.markdown(
        f'<div style="font-size:12px;color:{Colors.text_tertiary()};margin-bottom:12px;">'
        f'{len(ids)} success neighbour(s) retrieved from the success FAISS pool. '
        f'These are images the pipeline passed despite being visually similar — useful for understanding '
        f'what separates a pass from a failure.</div>',
        unsafe_allow_html=True,
    )
    chips_html = '<div style="display:flex;flex-wrap:wrap;gap:6px;">'
    for cid in ids[:20]:
        chips_html += (
            f'<span style="display:inline-block;padding:4px 10px;border-radius:6px;'
            f'background:{Colors.SUCCESS_DIM};color:{Colors.SUCCESS};'
            f'font-family:{Typography.MONO_FAMILY};font-size:11px;">#{cid}</span>'
        )
    chips_html += '</div>'
    st.markdown(chips_html, unsafe_allow_html=True)


def _render_decision_and_review(event, store) -> None:
    col_decision, col_review = st.columns([1, 1], gap="large")
    with col_decision:
        _section_header("Agent decision")
        agent = event.agent_decision
        color, dim, label = AGENT_DECISION_STYLES.get(
            agent.decision, (Colors.WARNING, Colors.WARNING_DIM, agent.decision)
        )
        st.markdown(
            f'<div class="event-card" style="border-left:3px solid {color};">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">'
            f'<span class="agent-badge" style="background:{dim};color:{color};">{label}</span>'
            f'<span style="font-family:{Typography.MONO_FAMILY};font-size:13px;color:{color};">{agent.confidence:.0%}</span>'
            f'</div>'
            f'<div style="font-size:13px;color:{Colors.text_secondary()};line-height:1.6;">{agent.reasoning}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_review:
        if event.annotation_state not in ("reviewed", "discarded"):
            reviewer = st.session_state.get("reviewer_name", "Zach")
            render_tag_review(event, store, reviewer)
        else:
            _render_decision_metadata(event)


def _render_decision_metadata(event) -> None:
    _section_header("Review decision")
    prov = event.provenance
    action_color = {
        "approved": Colors.SUCCESS,
        "modified": Colors.WARNING,
        "discarded": Colors.DANGER,
    }.get(prov.action, Colors.text_tertiary())
    if event.tags:
        tags_html = " ".join(f'<span class="tag-pill tag-pill-success">{t}</span>' for t in event.tags)
    else:
        tags_html = f'<span style="font-size:12px;color:{Colors.text_tertiary()};font-style:italic;">No tags</span>'
    st.markdown(
        f'<div class="event-card">'
        f'<div style="margin-bottom:8px;">'
        f'<span style="font-size:12px;color:{action_color};text-transform:uppercase;font-weight:500;">{prov.action or "N/A"}</span>'
        f'<span style="font-size:12px;color:{Colors.text_tertiary()};margin-left:8px;">by {prov.reviewed_by or "unknown"}</span>'
        f'</div>'
        f'<div style="font-size:11px;color:{Colors.text_faint()};margin-bottom:12px;">{prov.reviewed_at or ""}</div>'
        f'<div style="margin-bottom:8px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.04em;">Final tags</span>'
        f'</div>'
        f'<div>{tags_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if prov.notes:
        st.markdown(
            f'<div style="font-size:12px;color:{Colors.text_tertiary()};font-style:italic;margin-top:8px;">{prov.notes}</div>',
            unsafe_allow_html=True,
        )
