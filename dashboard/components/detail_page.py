""" Full event detail page. interpretability + agentic pipeline.

Sections:
    1. Header (event ID, annotation state)
    2. Image
    3. Interpretability. layer localisation + geometry + remediation
    4. Failure audit trace (Known / RAG / Novel)
    5. LLM causal summary + tags
    6. CLIP confidence signals
    7. Agent decision + human review
    8. Change history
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
    local_image_url,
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

    if st.button("← Back to queue", key="back_to_grid"):
        st.session_state.current_view = "grid"
        st.rerun()

    _render_header(event)

    col_img, col_interp = st.columns([1, 1], gap="large")
    with col_img:
        _render_image(event)
    with col_interp:
        _render_interpretability(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    _render_failure_stage_trace(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    _render_tags_and_summary(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    _render_clip_signals(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    _render_decision_and_review(event, store)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    render_change_history(event, store)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

def _render_header(event) -> None:
    state_color, state_dim, state_label = ANNOTATION_STATE_STYLES.get(
        event.annotation_state,
        (Colors.text_tertiary(), "rgba(0,0,0,0.04)", event.annotation_state),
    )
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">'
        f'<span style="font-family:{Typography.HEADING_FAMILY};font-size:24px;font-weight:600;'
        f'color:{Colors.text_primary()};letter-spacing:-0.02em;">{event.event_id}</span>'
        f'<span class="agent-badge" style="background:{state_dim};color:{state_color};">{state_label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------

def _render_image(event) -> None:
    img_url = local_image_url(event.image_path) or coco_image_url(event.coco_image_id)
    st.markdown(
        f'<div class="image-container" style="max-height:420px;border-radius:8px;overflow:hidden;">'
        f'<img src="{img_url}" style="width:100%;max-height:420px;object-fit:contain;display:block;"'
        f' onerror="this.parentElement.innerHTML=\'<div style=padding:40px;text-align:center;'
        f'color:{Colors.text_tertiary()}>Image unavailable</div>\'">'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Interpretability
# ---------------------------------------------------------------------------

def _section_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-top:2px;">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div style="margin-bottom:12px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;'
        f'letter-spacing:0.06em;font-weight:500;">{title}</span>'
        f'{sub_html}</div>',
        unsafe_allow_html=True,
    )


def _render_interpretability(event) -> None:
    interp = getattr(event, "interp_data", None)

    if not interp:
        st.markdown(
            f'<div style="padding:20px;color:{Colors.text_tertiary()};font-size:12px;">'
            f'No interpretability data. This image was correctly classified or the probe bank '
            f'has not been trained yet.</div>',
            unsafe_allow_html=True,
        )
        return

    geo_type = interp.get("geometry_failure_type", "UNKNOWN")
    failure_layer = interp.get("failure_layer")
    purity = interp.get("neighbourhood_purity", 0.0)
    top_labels = interp.get("top_neighbour_labels", [])
    geo_summary = interp.get("geometry_summary", "")
    remediation_steps = interp.get("remediation_steps", [])

    geo_colours = {
        "OOD":      ("#f59e0b", "#fef3c7"),
        "BOUNDARY": ("#3b82f6", "#dbeafe"),
        "AMBIGUOUS":("#6b7280", "#f3f4f6"),
        "UNKNOWN":  ("#6b7280", "#f3f4f6"),
    }
    text_col, bg_col = geo_colours.get(geo_type, ("#6b7280", "#f3f4f6"))

    _section_header("Representation Interpretability", "Layer-wise probing · Embedding geometry")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div style="padding:12px;border-radius:6px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-bottom:4px;">Failure Type</div>'
            f'<span style="display:inline-block;padding:3px 10px;border-radius:12px;'
            f'background:{bg_col};color:{text_col};font-size:12px;font-weight:600;">{geo_type}</span>'
            f'</div>', unsafe_allow_html=True,
        )
    with c2:
        layer_str = f"Layer {failure_layer}" if failure_layer is not None else "Inconclusive"
        layer_color = Colors.ACCENT if failure_layer is not None else Colors.text_tertiary()
        st.markdown(
            f'<div style="padding:12px;border-radius:6px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-bottom:4px;">Failure Layer</div>'
            f'<div style="font-size:18px;font-weight:700;color:{layer_color};">{layer_str}</div>'
            f'</div>', unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div style="padding:12px;border-radius:6px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-bottom:4px;">Neighbourhood Purity</div>'
            f'<div style="font-size:18px;font-weight:700;color:{Colors.text_primary()};">{purity:.2f}</div>'
            f'</div>', unsafe_allow_html=True,
        )

    if geo_summary:
        import re
        clean = re.sub(r'class \d+,?\s*', '', geo_summary)
        clean = re.sub(r'\bn0\d{5,}\b,?\s*', '', clean)
        clean = re.sub(r'\(\s*,\s*\)', '', clean)
        clean = re.sub(r',\s*\)', ')', clean)
        clean = re.sub(r'\(\s*\)', '', clean)
        clean = re.sub(r'  +', ' ', clean).strip()
        st.markdown(
            f'<div style="margin-top:10px;padding:10px 14px;border-radius:6px;'
            f'background:#f8f9fa;border-left:3px solid {text_col};'
            f'font-size:12px;color:{Colors.text_secondary()};line-height:1.6;">'
            f'{clean}</div>', unsafe_allow_html=True,
        )

    if top_labels:
        import re
        clean_labels = [
            l for l in top_labels[:5]
            if not re.match(r'^(class \d+|n0\d{5,})$', l.strip())
        ]
        if clean_labels:
            st.markdown(
                f'<div style="margin-top:8px;font-size:11px;color:{Colors.text_tertiary()};">'
                f'Nearest neighbours: <b>{", ".join(clean_labels)}</b></div>',
                unsafe_allow_html=True,
            )

    _render_why_this_matters(geo_type, failure_layer, top_labels)

    if remediation_steps:
        st.markdown(
            f'<div style="margin-top:14px;font-size:11px;font-weight:600;'
            f'color:{Colors.text_secondary()};margin-bottom:8px;text-transform:uppercase;'
            f'letter-spacing:0.06em;">Recommended Actions</div>',
            unsafe_allow_html=True,
        )
        effort_colors = {"low": "#16a34a", "medium": "#d97706", "high": "#dc2626"}
        for step in sorted(remediation_steps, key=lambda s: s.get("priority", 99))[:3]:
            action = step.get("action_type", "")
            desc = step.get("description", "")
            effort = step.get("estimated_effort", "medium")
            effort_color = effort_colors.get(effort, "#6b7280")
            st.markdown(
                f'<div style="margin-bottom:8px;padding:10px 12px;border-radius:6px;'
                f'border-left:3px solid {Colors.ACCENT};background:#f8f7ff;">'
                f'<div style="font-size:11px;font-weight:600;color:{Colors.text_primary()};margin-bottom:3px;">'
                f'{action}</div>'
                f'<div style="font-size:11px;color:{Colors.text_secondary()};margin-bottom:3px;">{desc}</div>'
                f'<span style="font-size:10px;color:{effort_color};">effort: {effort}</span>'
                f'</div>', unsafe_allow_html=True,
            )


def _render_why_this_matters(geo_type, failure_layer, top_labels):
    if geo_type == "OOD":
        if failure_layer is not None and failure_layer <= 3:
            headline = "This image looks unlike anything in CLIP's training data, even at the pixel level."
            action = "Start with image preprocessing. Then collect domain-specific training examples to fill this gap in the embedding space."
        else:
            headline = "This image lies in a sparse region of CLIP's embedding space. The model has no reference for it."
            action = "Preprocessing will not help. The fix is domain-specific fine-tuning or adding few-shot examples from this visual domain."
    elif geo_type == "BOUNDARY":
        confused_str = f" (between {' and '.join(top_labels[:2])})" if len(top_labels) >= 2 else ""
        if failure_layer is not None and failure_layer >= 9:
            headline = f"CLIP understands the image but cannot decide between similar categories{confused_str}."
            action = "Try more discriminative text prompts. Describe visual properties that separate the confused categories rather than just their names."
        else:
            headline = f"CLIP is confused between visually similar categories{confused_str}."
            action = "Refine your text prompts to increase separation. Adding contrastive examples often resolves this quickly."
    elif geo_type == "AMBIGUOUS":
        headline = "The interpretability pipeline could not diagnose this failure. It may be a novel pattern."
        action = "This failure warrants human review. If you see a pattern across similar images, consider expanding the failure taxonomy."
    else:
        return

    layer_note = ""
    if failure_layer is not None:
        if failure_layer <= 3:
            layer_note = f" Failure detected at layer {failure_layer}: low-level feature extraction problem."
        elif failure_layer >= 9:
            layer_note = f" Failure detected at layer {failure_layer}: high-level semantic problem. Preprocessing will not fix this."
        else:
            layer_note = f" Failure detected at layer {failure_layer}: mid-network representation breakdown."

    st.markdown(
        f'<div style="margin-top:14px;padding:12px 16px;border-radius:8px;'
        f'background:linear-gradient(135deg, #fefce8 0%, #fef9c3 100%);'
        f'border-left:4px solid #eab308;">'
        f'<div style="font-size:11px;font-weight:700;color:#854d0e;text-transform:uppercase;'
        f'letter-spacing:0.06em;margin-bottom:6px;">Why this matters</div>'
        f'<div style="font-size:12px;color:#713f12;font-weight:600;margin-bottom:4px;">{headline}</div>'
        f'<div style="font-size:12px;color:#92400e;line-height:1.6;">{action}{layer_note}</div>'
        f'</div>', unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Failure audit trace
# ---------------------------------------------------------------------------

def _stage_card(title, status_color, status_label, body, gate=None):
    gate_html = (
        f'<div style="font-size:11px;color:{Colors.text_faint()};margin-top:6px;'
        f'font-family:{Typography.MONO_FAMILY};">gate: {gate}</div>' if gate else ""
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


def _render_failure_stage_trace(event) -> None:
    _section_header("Agentic Routing Trace", "Known failure · RAG diagnosis · Novel failure")
    diag = event.failure_diagnosis
    route = diag.route if diag else ""
    severity = diag.severity if diag else 0.0

    if route == "known_failure":
        k_color, k_label = Colors.DANGER, "MATCH"
        k_body = f"Matched a confirmed failure in the FAISS failure pool (threshold {getattr(root_config, 'KNOWN_FAILURE_THRESHOLD', 0.85)})."
    elif not route:
        k_color, k_label = Colors.SUCCESS, "NOT CHECKED"
        k_body = "No failure audit ran. Image was correctly classified."
    else:
        k_color, k_label = Colors.text_tertiary(), "NO MATCH"
        k_body = "No confirmed-failure match above threshold."

    if route == "rag_diagnosis":
        r_color, r_label = Colors.ACCENT, "DIAGNOSED"
        tags = ", ".join(diag.failure_tags) if diag and diag.failure_tags else "(no tags)"
        r_body = f"LLM produced causal diagnosis: {tags}"
    elif route == "interpretability":
        r_color, r_label = "#6366f1", "RULE-BASED"
        r_body = "LLM unavailable. Tags assigned by interpretability rules (geometry + probing)."
    elif not route:
        r_color, r_label = Colors.text_tertiary(), "SKIPPED"
        r_body = "No RAG diagnosis required."
    else:
        r_color, r_label = Colors.text_tertiary(), "SKIPPED"
        r_body = "Did not route through RAG diagnosis."

    if route == "novel_failure":
        n_color, n_label = "#7C3AED", "NOVEL"
        n_body = "Both probing and geometry were inconclusive. Human review required to expand the failure taxonomy."
    else:
        n_color, n_label = Colors.text_tertiary(), "N/A"
        n_body = "Not a novel failure. System produced a diagnosis."

    severity_color = Colors.DANGER if severity > 0.7 else (Colors.WARNING if severity > 0.3 else Colors.text_tertiary())
    st.markdown(
        f'<div style="margin-bottom:12px;font-size:12px;">'
        f'<span style="color:{Colors.text_tertiary()};">Severity:</span> '
        f'<span style="font-family:{Typography.MONO_FAMILY};color:{severity_color};font-weight:600;">{severity:.2f}</span> '
        f'<span style="color:{Colors.text_faint()};">(high risk >= 0.70)</span>'
        f'</div>', unsafe_allow_html=True,
    )

    html = (
        _stage_card("Stage 1: Known Failure Check", k_color, k_label, k_body)
        + _stage_card("Stage 2: RAG Diagnosis", r_color, r_label, r_body)
        + _stage_card("Stage 3: Novel Failure", n_color, n_label, n_body)
    )
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tags and LLM summary
# ---------------------------------------------------------------------------

def _render_tags_and_summary(event) -> None:
    _section_header("Diagnosis & Tags")
    st.markdown(
        f'<div style="font-size:13px;color:{Colors.text_secondary()};line-height:1.6;'
        f'margin-bottom:12px;font-style:italic;">'
        f'{event.tag_proposal.evidence_summary}</div>',
        unsafe_allow_html=True,
    )
    render_tag_pills(event.tag_proposal.proposed_tags)

    if event.failure_diagnosis is not None and event.failure_diagnosis.causal_summary:
        st.markdown(
            f'<div style="margin-top:16px;padding:12px 16px;border-radius:6px;'
            f'background:#f0f9ff;border-left:3px solid #3b82f6;">'
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;'
            f'letter-spacing:0.06em;margin-bottom:6px;">LLM Causal Summary</div>'
            f'<div style="font-size:13px;color:{Colors.text_secondary()};line-height:1.6;">'
            f'{event.failure_diagnosis.causal_summary}</div>'
            f'</div>', unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# CLIP signals
# ---------------------------------------------------------------------------

def _render_clip_signals(event) -> None:
    if event.model_signals is None:
        return
    _section_header("CLIP Signals", "Confidence · Entropy · Neighbourhood purity")
    s = event.model_signals

    rows = [
        ("CLIP confidence", s.clip_confidence, getattr(root_config, "CLIP_ZERO_SHOT_FAIL_THRESHOLD", 0.25), "below", "Low = CLIP is uncertain about this image"),
        ("CLIP entropy", s.clip_entropy, getattr(root_config, "CLIP_HIGH_ENTROPY_THRESHOLD", 2.1), "above", "High = probability spread across many categories"),
        ("CLIP margin", s.clip_margin, getattr(root_config, "CLIP_LOW_MARGIN_THRESHOLD", 0.02), "below", "Gap between top-1 and top-2 predictions"),
        ("Neighbourhood purity", s.clip_neighbourhood_purity, 0.4, "below", "Fraction of FAISS neighbours sharing the same label"),
        ("Scene consistency", s.scene_consistency_score or 0.0, 0.4, "below", "CLIP self-consistency score"),
    ]

    html = '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;">'
    for label, value, threshold, direction, tooltip in rows:
        val = float(value or 0.0)
        fail = (val < threshold) if direction == "below" else (val > threshold)
        color = Colors.DANGER if fail else Colors.text_primary()
        pct = min(val / max(threshold * 2, 0.01), 1.0) * 100
        html += (
            f'<div class="metric-card" style="padding:14px 16px;">'
            f'<div style="font-family:{Typography.MONO_FAMILY};font-size:18px;color:{color};font-weight:600;">{val:.3f}</div>'
            f'<div style="font-size:10px;color:{Colors.text_secondary()};margin-top:4px;font-weight:500;">{label}</div>'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-top:2px;">{tooltip}</div>'
            f'<div style="margin-top:6px;background:#e5e7eb;border-radius:3px;height:3px;">'
            f'<div style="background:{color};border-radius:3px;height:3px;width:{pct:.0f}%;"></div></div>'
            f'</div>'
        )
    if s.clip_retrieval_instability is not None:
        val = float(s.clip_retrieval_instability)
        html += (
            f'<div class="metric-card" style="padding:14px 16px;">'
            f'<div style="font-family:{Typography.MONO_FAMILY};font-size:18px;color:{Colors.WARNING};font-weight:600;">{val:.3f}</div>'
            f'<div style="font-size:10px;color:{Colors.text_secondary()};margin-top:4px;font-weight:500;">Retrieval instability</div>'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-top:2px;">FAISS neighbourhood shift under perturbation</div>'
            f'</div>'
        )
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Decision and review
# ---------------------------------------------------------------------------

def _render_decision_and_review(event, store) -> None:
    col_decision, col_review = st.columns([1, 1], gap="large")
    with col_decision:
        _section_header("Agent Decision")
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
            f'</div>', unsafe_allow_html=True,
        )
    with col_review:
        if event.annotation_state not in ("reviewed", "discarded"):
            reviewer = st.session_state.get("reviewer_name", "Reviewer")
            render_tag_review(event, store, reviewer)
        else:
            _render_decision_metadata(event)


def _render_decision_metadata(event) -> None:
    _section_header("Review Decision")
    prov = event.provenance
    action_color = {"approved": Colors.SUCCESS, "modified": Colors.WARNING, "discarded": Colors.DANGER}.get(prov.action, Colors.text_tertiary())
    tags_html = (
        " ".join(f'<span class="tag-pill tag-pill-success">{t}</span>' for t in event.tags)
        if event.tags
        else f'<span style="font-size:12px;color:{Colors.text_tertiary()};font-style:italic;">No tags</span>'
    )
    st.markdown(
        f'<div class="event-card">'
        f'<div style="margin-bottom:8px;">'
        f'<span style="font-size:12px;color:{action_color};text-transform:uppercase;font-weight:500;">{prov.action or "N/A"}</span>'
        f'<span style="font-size:12px;color:{Colors.text_tertiary()};margin-left:8px;">by {prov.reviewed_by or "unknown"}</span>'
        f'</div>'
        f'<div style="font-size:11px;color:{Colors.text_faint()};margin-bottom:12px;">{prov.reviewed_at or ""}</div>'
        f'<div>{tags_html}</div>'
        f'</div>', unsafe_allow_html=True,
    )