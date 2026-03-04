""" Responsive image grid with selectable cards."""

from __future__ import annotations

import streamlit as st

from dashboard.config import AGENT_DECISION_STYLES, ANNOTATION_STATE_STYLES, Colors, Typography, coco_image_url

COLS = 4


def render_grid(events, store) -> None:
    """ Render the image grid with selectable event cards."""
    if not events:
        st.markdown(
            f'<p style="color:{Colors.text_tertiary()};text-align:center;padding:40px 0;">'
            "No events match the current filters.</p>",
            unsafe_allow_html=True,
        )
        return

    if "selected_events" not in st.session_state:
        st.session_state.selected_events = set()

    for row_start in range(0, len(events), COLS):
        row_events = events[row_start : row_start + COLS]
        cols = st.columns(COLS)
        for col, event in zip(cols, row_events):
            with col:
                _render_grid_card(event)


def _render_grid_card(event) -> None:
    """ Render a single grid card for an event."""
    eid = event.event_id
    is_selected = eid in st.session_state.get("selected_events", set())

    # Checkbox for batch selection
    checked = st.checkbox("Select", value=is_selected, key=f"select_{eid}", label_visibility="collapsed")
    if checked and eid not in st.session_state.selected_events:
        st.session_state.selected_events.add(eid)
    elif not checked and eid in st.session_state.selected_events:
        st.session_state.selected_events.discard(eid)

    # Agent decision badge
    agent = event.agent_decision
    color, dim, label = AGENT_DECISION_STYLES.get(
        agent.decision, (Colors.WARNING, Colors.WARNING_DIM, agent.decision)
    )

    # Annotation state badge
    state_color, state_dim, state_label = ANNOTATION_STATE_STYLES.get(
        event.annotation_state, (Colors.text_tertiary(), "rgba(0,0,0,0.04)", event.annotation_state)
    )

    # Cluster indicator
    cluster_html = ""
    cluster_id = event.agent_decision.duplication_check.cluster_id
    if cluster_id:
        cluster_html = (
            f'<span style="font-size:10px;color:#7C3AED;background:rgba(124,58,237,0.08);'
            f'padding:1px 6px;border-radius:3px;font-family:{Typography.MONO_FAMILY};">'
            f'{cluster_id}</span>'
        )

    card_class = "grid-card grid-card-selected" if is_selected else "grid-card"
    img_url = coco_image_url(event.coco_image_id)

    cluster_line = f'<div style="margin-top:4px;">{cluster_html}</div>' if cluster_html else ""

    card_html = (
        f'<div class="{card_class}">'
        f'<img src="{img_url}" alt="{eid}" loading="lazy" onerror="this.style.display=\'none\'">'
        f'<div style="margin-top:8px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;">'
        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{Colors.text_tertiary()};">{eid}</span>'
        f'<span class="agent-badge" style="background:{dim};color:{color};">{label}</span>'
        f'</div>'
        f'<div style="margin-top:4px;display:flex;justify-content:space-between;align-items:center;">'
        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{color};">Conf: {agent.confidence:.0%}</span>'
        f'<span class="agent-badge" style="background:{state_dim};color:{state_color};font-size:10px;">{state_label}</span>'
        f'</div>'
        f'{cluster_line}'
        f'</div></div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)

    if st.button("View", key=f"view_{eid}", use_container_width=True):
        st.session_state.current_view = "detail"
        st.session_state.selected_event_id = eid
        st.rerun()
