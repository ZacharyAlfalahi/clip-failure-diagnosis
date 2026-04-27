"""Triage image grid with pagination, inline decide, and geometry badges."""

from __future__ import annotations
import streamlit as st
from dashboard.config import (
    AGENT_DECISION_STYLES, ANNOTATION_STATE_STYLES,
    Colors, Typography, coco_image_url, local_image_url,
)

COLS = 4
PAGE_SIZE = 20  # images per page — keeps first load fast

_GEO_BADGE = {
    "OOD":       ("#f59e0b", "#fef3c7"),
    "BOUNDARY":  ("#3b82f6", "#dbeafe"),
    "AMBIGUOUS": ("#6b7280", "#f3f4f6"),
    "UNKNOWN":   ("#6b7280", "#f3f4f6"),
}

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
    return float(event.failure_diagnosis.severity) if event.failure_diagnosis else 0.0


def _get_geo(event) -> str:
    interp = getattr(event, "interp_data", None)
    return interp.get("geometry_failure_type", "UNKNOWN") if interp else "UNKNOWN"


def _get_layer(event):
    interp = getattr(event, "interp_data", None)
    return interp.get("failure_layer") if interp else None


def triage_sort(events: list) -> list:
    return sorted(
        events,
        key=lambda e: (
            _TRIAGE_PRIORITY.get(e.annotation_state, 9),
            -_severity(e),
            e.agent_decision.confidence if e.agent_decision else 1.0,
        ),
    )


def render_grid(events, store) -> None:
    if not events:
        st.markdown(
            f'<p style="color:{Colors.text_tertiary()};text-align:center;padding:40px 0;">'
            "No events match the current filters.</p>",
            unsafe_allow_html=True,
        )
        return

    if "selected_events" not in st.session_state:
        st.session_state.selected_events = set()

    reviewer = st.session_state.get("reviewer_name", "Reviewer")
    total = len(events)

    # Pagination state
    if "grid_page" not in st.session_state:
        st.session_state.grid_page = 0

    # Reset to page 0 when filter results change total
    max_page = max(0, (total - 1) // PAGE_SIZE)
    if st.session_state.grid_page > max_page:
        st.session_state.grid_page = 0

    page = st.session_state.grid_page
    start = page * PAGE_SIZE
    end = min(start + PAGE_SIZE, total)
    page_events = events[start:end]

    # Pagination controls + count
    pg_col1, pg_col2, pg_col3 = st.columns([1, 3, 1])
    with pg_col1:
        if st.button("← Prev", disabled=(page == 0), key="grid_prev"):
            st.session_state.grid_page -= 1
            st.rerun()
    with pg_col2:
        st.markdown(
            f'<div style="text-align:center;font-size:12px;color:{Colors.text_tertiary()};'
            f'padding-top:6px;">Showing {start+1}–{end} of {total}</div>',
            unsafe_allow_html=True,
        )
    with pg_col3:
        if st.button("Next →", disabled=(page >= max_page), key="grid_next"):
            st.session_state.grid_page += 1
            st.rerun()

    # Render current page only
    for row_start in range(0, len(page_events), COLS):
        row_events = page_events[row_start:row_start + COLS]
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
        agent.decision if agent else "",
        (Colors.text_tertiary(), "rgba(0,0,0,0.04)", "unknown"),
    )
    state_color, state_dim, state_label = ANNOTATION_STATE_STYLES.get(
        event.annotation_state,
        (Colors.text_tertiary(), "rgba(0,0,0,0.04)", event.annotation_state),
    )

    sev = _severity(event)
    severity_border = "#ef4444" if sev >= 0.7 else ("#f59e0b" if sev >= 0.4 else "#e5e7eb")

    geo_type = _get_geo(event)
    failure_layer = _get_layer(event)
    geo_text_col, geo_bg_col = _GEO_BADGE.get(geo_type, ("#6b7280", "#f3f4f6"))

    geo_badge_html = (
        f'<span style="display:inline-block;padding:1px 6px;border-radius:10px;'
        f'background:{geo_bg_col};color:{geo_text_col};font-size:9px;font-weight:600;">'
        f'{geo_type}</span>'
    ) if geo_type != "UNKNOWN" else ""

    layer_chip_html = (
        f'<span style="display:inline-block;padding:1px 5px;border-radius:10px;'
        f'background:#f3f4f6;color:#374151;font-size:9px;margin-left:3px;">L{failure_layer}</span>'
    ) if failure_layer is not None else ""

    img_url = local_image_url(event.image_path) or (
        coco_image_url(event.coco_image_id)
        if event.coco_image_id and event.coco_image_id > 0 else ""
    )

    card_class = "grid-card grid-card-selected" if is_selected else "grid-card"
    card_html = (
        f'<div class="{card_class}" style="border:2px solid {severity_border};border-radius:8px;">'
        f'<img src="{img_url}" alt="{eid}" loading="lazy" onerror="this.style.display=\'none\'">'
        f'<div style="margin-top:6px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:2px;">'
        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:10px;color:{Colors.text_tertiary()};">{eid}</span>'
        f'<span class="agent-badge" style="background:{state_dim};color:{state_color};font-size:9px;">{state_label}</span>'
        f'</div>'
        f'<div style="margin-bottom:3px;">{geo_badge_html}{layer_chip_html}</div>'
        f'</div></div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)

    # Inline decide buttons — smaller text
    if event.annotation_state not in ("reviewed", "discarded"):
        a_col, r_col, v_col = st.columns(3)
        with a_col:
            if st.button("✓", key=f"a_{eid}", use_container_width=True, type="primary",
                         help="Accept"):
                store.submit_review(eid, reviewer, "approved", list(event.tag_proposal.proposed_tags))
                st.rerun()
        with r_col:
            if st.button("✕", key=f"r_{eid}", use_container_width=True,
                         help="Reject"):
                store.submit_review(eid, reviewer, "discarded", [], notes="Rejected from grid")
                st.rerun()
        with v_col:
            if st.button("↗", key=f"v_{eid}", use_container_width=True,
                         help="Open detail"):
                st.session_state.current_view = "detail"
                st.session_state.selected_event_id = eid
                st.rerun()
    else:
        if st.button("↗", key=f"v_{eid}", use_container_width=True, help="Open detail"):
            st.session_state.current_view = "detail"
            st.session_state.selected_event_id = eid
            st.rerun()