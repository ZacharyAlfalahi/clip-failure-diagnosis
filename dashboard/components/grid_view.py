""" Triage image grid — smart default sort, inline decide, keyboard-friendly."""

from __future__ import annotations

import streamlit as st

from dashboard.config import AGENT_DECISION_STYLES, ANNOTATION_STATE_STYLES, Colors, Typography, coco_image_url

COLS = 4

_TRIAGE_PRIORITY = {
    "novel_failure": 0,
    "human_review": 1,
    "edge_case": 2,
    "auto_failure_tagged": 3,
    "pending": 4,
    "auto_accepted": 5,
    "reviewed": 6,
    "failure_confirmed": 6,
    "discarded": 7,
}


def _severity(event) -> float:
    if event.failure_diagnosis is not None:
        return float(event.failure_diagnosis.severity)
    return 0.0


def triage_sort(events: list) -> list:
    """ Sort the queue by: state priority → severity desc → confidence asc.

    This surfaces novel/confirmed failures and low-confidence candidates at
    the top, which is where a QA triager wants to start each session.
    """
    return sorted(
        events,
        key=lambda e: (
            _TRIAGE_PRIORITY.get(e.annotation_state, 9),
            -_severity(e),
            e.agent_decision.confidence if e.agent_decision else 1.0,
        ),
    )


def render_grid(events, store) -> None:
    """ Render the image grid with selectable event cards + inline decide."""
    if not events:
        st.markdown(
            f'<p style="color:{Colors.text_tertiary()};text-align:center;padding:40px 0;">'
            "No events match the current filters.</p>",
            unsafe_allow_html=True,
        )
        return

    if "selected_events" not in st.session_state:
        st.session_state.selected_events = set()

    reviewer = st.session_state.get("reviewer_name", "Zach")

    for row_start in range(0, len(events), COLS):
        row_events = events[row_start : row_start + COLS]
        cols = st.columns(COLS)
        for col, event in zip(cols, row_events):
            with col:
                _render_grid_card(event, store, reviewer)


def _render_grid_card(event, store, reviewer: str) -> None:
    eid = event.event_id
    is_selected = eid in st.session_state.get("selected_events", set())

    checked = st.checkbox("Select", value=is_selected, key=f"select_{eid}", label_visibility="collapsed")
    if checked and eid not in st.session_state.selected_events:
        st.session_state.selected_events.add(eid)
    elif not checked and eid in st.session_state.selected_events:
        st.session_state.selected_events.discard(eid)

    agent = event.agent_decision
    color, dim, label = AGENT_DECISION_STYLES.get(
        agent.decision, (Colors.WARNING, Colors.WARNING_DIM, agent.decision)
    )
    state_color, state_dim, state_label = ANNOTATION_STATE_STYLES.get(
        event.annotation_state, (Colors.text_tertiary(), "rgba(0,0,0,0.04)", event.annotation_state)
    )

    severity_html = ""
    if event.failure_diagnosis is not None and event.failure_diagnosis.severity > 0:
        sev = event.failure_diagnosis.severity
        sev_color = Colors.DANGER if sev > 0.7 else (Colors.WARNING if sev > 0.3 else Colors.text_tertiary())
        severity_html = (
            f'<span style="font-family:{Typography.MONO_FAMILY};font-size:10px;color:{sev_color};">'
            f'sev {sev:.2f}</span>'
        )

    card_class = "grid-card grid-card-selected" if is_selected else "grid-card"
    img_url = coco_image_url(event.coco_image_id)

    severity_div = f'<div style="margin-top:4px;text-align:right;">{severity_html}</div>' if severity_html else ""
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
        f'{severity_div}'
        f'</div></div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)

    # Inline decide — only for items not yet reviewed
    if event.annotation_state not in ("reviewed", "discarded"):
        a_col, r_col, v_col = st.columns(3)
        with a_col:
            if st.button("Accept", key=f"a_{eid}", use_container_width=True, type="primary"):
                store.submit_review(eid, reviewer, "approved", list(event.tag_proposal.proposed_tags))
                st.rerun()
        with r_col:
            if st.button("Reject", key=f"r_{eid}", use_container_width=True):
                store.submit_review(eid, reviewer, "discarded", [], notes="Rejected from grid")
                st.rerun()
        with v_col:
            if st.button("Open", key=f"v_{eid}", use_container_width=True):
                st.session_state.current_view = "detail"
                st.session_state.selected_event_id = eid
                st.rerun()
    else:
        if st.button("Open", key=f"v_{eid}", use_container_width=True):
            st.session_state.current_view = "detail"
            st.session_state.selected_event_id = eid
            st.rerun()
