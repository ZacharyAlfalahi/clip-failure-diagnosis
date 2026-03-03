""" Tag review controls — approve, modify, reject, discard."""

from __future__ import annotations

import streamlit as st

from dashboard.config import CONTROLLED_VOCABULARY, Colors, Typography
from dashboard.data.schemas import Event
from dashboard.data.store import EventStore


def render_tag_review(event: Event, store: EventStore, reviewer: str = "Omar"):
    """Render approve/modify/reject controls for an event's tag proposal."""
    st.markdown(
        f'<div style="margin-bottom:16px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Review</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    proposed = event.tag_proposal.proposed_tags

    # Current proposal
    proposed_html = " ".join(f'<span class="tag-pill tag-pill-default">{t}</span>' for t in proposed)
    st.markdown(
        f'<div style="margin-bottom:16px;">'
        f'<div style="font-size:11px;color:{Colors.text_faint()};margin-bottom:6px;text-transform:uppercase;letter-spacing:0.04em;">Proposed</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:4px;">{proposed_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Editable tag selection
    final_tags = st.multiselect(
        "Final tags",
        options=CONTROLLED_VOCABULARY,
        default=proposed,
        key=f"tags_{event.event_id}",
        label_visibility="collapsed",
    )

    notes = st.text_area(
        "Notes",
        key=f"notes_{event.event_id}",
        placeholder="Optional reasoning...",
        height=80,
        label_visibility="collapsed",
    )

    col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

    with col1:
        if st.button("Approve", key=f"approve_{event.event_id}", use_container_width=True, type="primary"):
            action = "approved" if set(final_tags) == set(proposed) else "modified"
            store.submit_review(event_id=event.event_id, reviewer=reviewer, action=action, final_tags=final_tags, notes=notes or None)
            st.rerun()

    with col2:
        if st.button("Modify", key=f"modify_{event.event_id}", use_container_width=True):
            if set(final_tags) == set(proposed):
                st.toast("Tags unchanged.", icon="\u26a0\ufe0f")
            else:
                store.submit_review(event_id=event.event_id, reviewer=reviewer, action="modified", final_tags=final_tags, notes=notes or None)
                st.rerun()

    with col3:
        if st.button("Reject", key=f"reject_{event.event_id}", use_container_width=True):
            store.submit_review(event_id=event.event_id, reviewer=reviewer, action="rejected", final_tags=[], notes=notes or "Rejected by reviewer.")
            st.rerun()

    with col4:
        if st.button("Discard", key=f"discard_{event.event_id}", use_container_width=True):
            store.submit_review(event_id=event.event_id, reviewer=reviewer, action="discarded", final_tags=[], notes=notes or "Discarded by reviewer.")
            st.rerun()
