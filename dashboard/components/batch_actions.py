""" Batch action bar for bulk approve/reject/discard."""

from __future__ import annotations

import streamlit as st

from dashboard.config import Colors, Typography


def render_batch_actions(store) -> None:
    """ Render the batch action bar when events are selected."""
    selected = st.session_state.get("selected_events", set())
    if not selected:
        return

    count = len(selected)
    reviewer = st.session_state.get("reviewer_name", "Omar")

    st.markdown(
        f'<div class="batch-bar">'
        f'<span style="font-family:{Typography.BODY_FAMILY};font-size:13px;color:{Colors.text_primary()};font-weight:600;">'
        f"{count} selected</span></div>",
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("Batch Approve", key="batch_approve"):
            store.batch_submit_review(list(selected), reviewer, "approved")
            st.session_state.selected_events = set()
            st.rerun()
    with col2:
        if st.button("Batch Reject", key="batch_reject"):
            store.batch_submit_review(list(selected), reviewer, "rejected")
            st.session_state.selected_events = set()
            st.rerun()
    with col3:
        if st.button("Batch Discard", key="batch_discard"):
            store.batch_submit_review(list(selected), reviewer, "discarded")
            st.session_state.selected_events = set()
            st.rerun()
    with col4:
        if st.button("Clear Selection", key="batch_clear"):
            st.session_state.selected_events = set()
            st.rerun()
