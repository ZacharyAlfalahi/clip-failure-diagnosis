"""Audit log viewer — table of all review actions."""

from __future__ import annotations

import streamlit as st

from dashboard.config import Colors, Typography
from dashboard.data.schemas import ReviewAction


def render_audit_log(actions: list[ReviewAction]):
    """Render the audit trail as a styled table."""
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:24px;">'
        f'<span class="section-title" style="margin-bottom:0;">Audit Log</span>'
        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:12px;color:{Colors.text_tertiary()};">{len(actions)} actions</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not actions:
        st.markdown(
            f'<div style="text-align:center;padding:48px 0;">'
            f'<div style="font-size:13px;color:{Colors.text_tertiary()};">No review actions recorded yet.</div>'
            f'<div style="font-size:12px;color:{Colors.text_faint()};margin-top:4px;">Actions will appear here after reviewing events in the Queue.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        return

    sorted_actions = sorted(actions, key=lambda a: a.timestamp, reverse=True)

    # Table header
    st.markdown(
        f'<div class="audit-header">'
        f'<span>Timestamp</span><span>Event</span><span>Reviewer</span>'
        f'<span>Action</span><span>Original Tags</span><span>Final Tags</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Build all rows as one blob
    rows_html = ""
    for action in sorted_actions:
        action_config = {
            "approved": (Colors.SUCCESS, "approved"),
            "modified": (Colors.WARNING, "modified"),
            "discarded": (Colors.DANGER, "discarded"),
        }
        action_color, action_label = action_config.get(
            action.action, (Colors.text_secondary(), action.action)
        )

        ts = action.timestamp[:16].replace("T", " ")
        original = ", ".join(action.original_tags) if action.original_tags else "\u2014"
        final = ", ".join(action.final_tags) if action.final_tags else "\u2014"

        notes_html = ""
        if action.notes:
            notes_html = (
                f'<div style="grid-column:1/-1;padding:4px 0 8px 0;font-size:12px;'
                f'color:{Colors.text_tertiary()};font-style:italic;">{action.notes}</div>'
            )

        rows_html += (
            f'<div class="audit-row">'
            f'<span style="color:{Colors.text_tertiary()};font-family:{Typography.MONO_FAMILY};font-size:12px;">{ts}</span>'
            f'<span style="color:{Colors.text_primary()};font-family:{Typography.MONO_FAMILY};font-size:12px;">{action.event_id}</span>'
            f'<span style="color:{Colors.text_secondary()};">{action.reviewer}</span>'
            f'<span style="display:flex;align-items:center;gap:5px;">'
            f'<span class="status-dot" style="background:{action_color};"></span>'
            f'<span style="color:{action_color};text-transform:uppercase;font-size:11px;font-weight:500;letter-spacing:0.04em;">{action_label}</span>'
            f'</span>'
            f'<span style="color:{Colors.text_tertiary()};font-size:12px;">{original}</span>'
            f'<span style="color:{Colors.text_secondary()};font-size:12px;">{final}</span>'
            f'{notes_html}'
            f'</div>'
        )

    st.markdown(rows_html, unsafe_allow_html=True)
