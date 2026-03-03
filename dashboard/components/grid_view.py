""" Responsive image grid with selectable cards."""

from __future__ import annotations

import streamlit as st

from dashboard.config import AGENT_DECISION_STYLES, Colors, Typography, coco_image_url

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
                _render_grid_card(event, store)


def _render_grid_card(event, store) -> None:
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

    # Human review badge
    review_html = ""
    if event.annotation_state == "reviewed":
        action = event.provenance.action or "reviewed"
        review_html = f'<span class="tag-pill tag-pill-success" style="font-size:10px;">{action}</span>'
    elif event.annotation_state == "discarded":
        review_html = '<span class="tag-pill tag-pill-danger" style="font-size:10px;">discarded</span>'

    # Categories summary
    cats = event.features.unique_categories[:3]
    cats_str = ", ".join(cats)
    if len(event.features.unique_categories) > 3:
        cats_str += f" +{len(event.features.unique_categories) - 3}"

    card_class = "grid-card grid-card-selected" if is_selected else "grid-card"
    img_url = coco_image_url(event.coco_image_id)

    card_html = f"""
    <div class="{card_class}">
        <img src="{img_url}" alt="{eid}" loading="lazy">
        <div style="margin-top:8px;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{Colors.text_tertiary()};">{eid}</span>
                <span class="agent-badge" style="background:{dim};color:{color};">{label}</span>
            </div>
            <div style="margin-top:4px;font-size:12px;color:{Colors.text_secondary()};">
                {event.features.object_count} objects &middot; {cats_str}
            </div>
            <div style="margin-top:4px;display:flex;justify-content:space-between;align-items:center;">
                <span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{color};">
                    {agent.confidence:.0%}
                </span>
                {review_html}
            </div>
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    if st.button("View", key=f"view_{eid}", use_container_width=True):
        st.session_state.current_view = "detail"
        st.session_state.selected_event_id = eid
        st.rerun()
