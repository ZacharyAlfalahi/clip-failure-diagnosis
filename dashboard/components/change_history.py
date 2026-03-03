""" Change history timeline for an event's review actions."""

from __future__ import annotations

import streamlit as st

from dashboard.config import Colors, Typography


def render_change_history(event, store) -> None:
    """ Render a vertical timeline of all actions taken on this event."""
    actions = store.get_actions_for_event(event.event_id)

    st.markdown(
        f'<div style="margin-bottom:12px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Change History</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not actions:
        st.markdown(
            f'<div style="font-size:13px;color:{Colors.text_tertiary()};padding:12px 0;">No actions recorded.</div>',
            unsafe_allow_html=True,
        )
        return

    sorted_actions = sorted(actions, key=lambda a: a.timestamp, reverse=True)

    timeline_html = ""
    for action in sorted_actions:
        action_color = {
            "approved": Colors.SUCCESS,
            "modified": Colors.WARNING,
            "rejected": Colors.DANGER,
            "discarded": "#666666",
        }.get(action.action, Colors.text_tertiary())

        original_html = " ".join(f'<span class="tag-pill tag-pill-default" style="font-size:10px;">{t}</span>' for t in action.original_tags)
        final_html = " ".join(f'<span class="tag-pill tag-pill-success" style="font-size:10px;">{t}</span>' for t in action.final_tags)
        if not action.final_tags:
            final_html = f'<span style="font-size:11px;color:{Colors.text_tertiary()};font-style:italic;">none</span>'

        notes_html = ""
        if action.notes:
            notes_html = f'<div style="font-size:12px;color:{Colors.text_tertiary()};font-style:italic;margin-top:6px;">{action.notes}</div>'

        timeline_html += f"""
        <div class="timeline-node">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                <span style="font-size:12px;color:{action_color};text-transform:uppercase;font-weight:500;">{action.action}</span>
                <span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{Colors.text_faint()};">{action.timestamp[:19]}</span>
            </div>
            <div style="font-size:12px;color:{Colors.text_secondary()};margin-bottom:6px;">by {action.reviewer}</div>
            <div style="margin-bottom:4px;">
                <span style="font-size:10px;color:{Colors.text_faint()};text-transform:uppercase;letter-spacing:0.04em;">Before: </span>
                {original_html}
            </div>
            <div>
                <span style="font-size:10px;color:{Colors.text_faint()};text-transform:uppercase;letter-spacing:0.04em;">After: </span>
                {final_html}
            </div>
            {notes_html}
        </div>
        """

    st.markdown(timeline_html, unsafe_allow_html=True)
