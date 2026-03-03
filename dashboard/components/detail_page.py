""" Full event detail page with image, stats, agent reasoning, and review controls."""

from __future__ import annotations

import streamlit as st

from dashboard.config import AGENT_DECISION_STYLES, Colors, Typography, coco_image_url
from dashboard.components.event_viewer import render_tag_pills, render_confidence_bar
from dashboard.components.evidence_panel import render_evidence_panel
from dashboard.components.tag_review import render_tag_review
from dashboard.components.change_history import render_change_history


def render_detail_page(store) -> None:
    """ Render the full event detail page."""
    event_id = st.session_state.get("selected_event_id")
    if not event_id:
        st.session_state.current_view = "grid"
        st.rerun()
        return

    event = store.get_event(event_id)
    if not event:
        st.warning(f"Event {event_id} not found.")
        if st.button("Back to Grid"):
            st.session_state.current_view = "grid"
            st.rerun()
        return

    # Back button
    if st.button("Back to Grid", key="back_to_grid"):
        st.session_state.current_view = "grid"
        st.rerun()

    # Header with event ID and state
    state_config = {
        "auto_accepted": (Colors.SUCCESS, "Auto Accepted"),
        "human_review": (Colors.WARNING, "Needs Review"),
        "edge_case": (Colors.DANGER, "Edge Case"),
        "reviewed": (Colors.text_tertiary(), "Reviewed"),
        "discarded": ("#666666", "Discarded"),
        "pending": (Colors.text_faint(), "Pending"),
    }
    state_color, state_label = state_config.get(
        event.annotation_state, (Colors.text_tertiary(), event.annotation_state)
    )

    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:24px;">'
        f'<div>'
        f'<span style="font-family:{Typography.HEADING_FAMILY};font-size:28px;font-weight:600;color:{Colors.text_primary()};letter-spacing:-0.02em;">{event.event_id}</span>'
        f'<span style="font-size:13px;color:{Colors.text_tertiary()};margin-left:12px;">COCO {event.coco_image_id}</span>'
        f'</div>'
        f'<div style="display:flex;align-items:center;gap:6px;">'
        f'<span class="status-dot" style="background:{state_color};"></span>'
        f'<span style="font-size:12px;color:{state_color};text-transform:uppercase;letter-spacing:0.05em;font-weight:500;">{state_label}</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Image
    img_url = event.image_path if event.image_path.startswith("http") else coco_image_url(event.coco_image_id)
    try:
        st.image(img_url, use_container_width=True)
    except Exception:
        st.markdown(
            f'<div style="background:{Colors.SURFACE};border:1px solid {Colors.border_rest()};border-radius:10px;'
            f'height:300px;display:flex;align-items:center;justify-content:center;">'
            f'<span style="color:{Colors.text_tertiary()};font-size:13px;">Image unavailable</span></div>',
            unsafe_allow_html=True,
        )

    # Stats grid
    cats_display = ", ".join(event.features.unique_categories[:4])
    if len(event.features.unique_categories) > 4:
        cats_display += f" +{len(event.features.unique_categories) - 4}"

    st.markdown(
        f'<div class="stat-grid">'
        f'<div class="stat-cell"><div class="stat-value">{event.features.object_count}</div><div class="stat-label">Objects</div></div>'
        f'<div class="stat-cell"><div class="stat-value">{event.features.avg_object_area:.3f}</div><div class="stat-label">Avg Area</div></div>'
        f'<div class="stat-cell"><div class="stat-value">{event.features.scene_density:.2f}</div><div class="stat-label">Density</div></div>'
        f'<div class="stat-cell"><div class="stat-value">{len(event.features.unique_categories)}</div><div class="stat-label">Categories</div></div>'
        f'</div>'
        f'<div style="font-size:12px;color:{Colors.text_tertiary()};margin-bottom:20px;padding:0 4px;">{cats_display}</div>',
        unsafe_allow_html=True,
    )

    # Two-column layout: left = evidence + RAG proposal, right = agent reasoning + review
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        # Retrieved neighbours
        render_evidence_panel(event, store)

        # RAG tag proposal
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        _render_rag_proposal(event)

    with col_right:
        # Agent reasoning
        _render_agent_reasoning(event)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # Review controls (only if not already reviewed/discarded)
        if event.annotation_state not in ("reviewed", "discarded"):
            reviewer = st.session_state.get("reviewer_name", "Omar")
            render_tag_review(event, store, reviewer)
        else:
            _render_decision_metadata(event)

    # Change history
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    render_change_history(event, store)


def _render_rag_proposal(event) -> None:
    """ Render the RAG tag proposal section."""
    st.markdown(
        f'<div style="margin-bottom:12px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Tag Proposal</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    render_tag_pills(event.tag_proposal.proposed_tags)

    st.markdown(
        f'<div style="margin-top:12px;margin-bottom:4px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Confidence</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    render_confidence_bar(event.tag_proposal.confidence)

    st.markdown(
        f'<div style="font-size:13px;color:{Colors.text_tertiary()};margin-top:8px;font-style:italic;">'
        f'{event.tag_proposal.evidence_summary}</div>',
        unsafe_allow_html=True,
    )


def _render_agent_reasoning(event) -> None:
    """ Render the agent's decision reasoning block."""
    agent = event.agent_decision
    color, dim, label = AGENT_DECISION_STYLES.get(
        agent.decision, (Colors.WARNING, Colors.WARNING_DIM, agent.decision)
    )

    st.markdown(
        f'<div style="margin-bottom:12px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Agent Decision</span>'
        f'</div>',
        unsafe_allow_html=True,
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


def _render_decision_metadata(event) -> None:
    """ Render metadata about the completed review."""
    prov = event.provenance

    st.markdown(
        f'<div style="margin-bottom:12px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Decision</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    action_color = {
        "approved": Colors.SUCCESS,
        "modified": Colors.WARNING,
        "rejected": Colors.DANGER,
        "discarded": "#666666",
    }.get(prov.action, Colors.text_tertiary())

    tags_html = ""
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
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.04em;">Final Tags</span>'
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
