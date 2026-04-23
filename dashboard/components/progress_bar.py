""" Batch summary card + active-thresholds panel at the top of the triage queue.

Two responsibilities:
  1. Summarise what the pipeline produced in this batch (workload reduction).
  2. Surface the actual gate thresholds the pipeline ran against so the
     practitioner knows which gate fired for each event.
"""

from __future__ import annotations

import streamlit as st

from dashboard.config import Colors, DISCARDED_COLOR, Typography, get_pipeline_thresholds


def render_progress_bar(store) -> None:
    """ Render the batch summary + active thresholds panel."""
    events = store.get_all_events()
    total = len(events)
    if total == 0:
        return

    counts: dict[str, int] = {}
    for e in events:
        counts[e.annotation_state] = counts.get(e.annotation_state, 0) + 1

    auto = counts.get("auto_accepted", 0)
    human_review = counts.get("human_review", 0)
    auto_failure = counts.get("auto_failure_tagged", 0)
    novel = counts.get("novel_failure", 0)
    reviewed = counts.get("reviewed", 0)
    discarded = counts.get("discarded", 0)

    auto_tagged = auto + auto_failure
    needs_human = human_review + novel
    workload_reduction = auto_tagged / max(total, 1) * 100

    pct_auto = auto / total * 100
    pct_auto_failure = auto_failure / total * 100
    pct_human = human_review / total * 100
    pct_novel = novel / total * 100
    pct_reviewed = reviewed / total * 100
    pct_discarded = discarded / total * 100

    segments = [
        (pct_auto, Colors.SUCCESS),
        (pct_auto_failure, Colors.DANGER),
        (pct_reviewed, Colors.ACCENT),
        (pct_human, Colors.WARNING),
        (pct_novel, "#7C3AED"),
        (pct_discarded, DISCARDED_COLOR),
    ]
    bar_html = '<div class="progress-container">'
    for pct, color in segments:
        if pct > 0:
            bar_html += f'<div class="progress-segment" style="width:{pct}%;background:{color};"></div>'
    bar_html += "</div>"

    kpis_html = (
        f'<div style="display:flex;gap:24px;flex-wrap:wrap;margin-bottom:8px;">'
        f'<div style="font-size:13px;"><span style="color:{Colors.text_primary()};font-weight:600;">{total}</span>'
        f' <span style="color:{Colors.text_tertiary()};">Total</span></div>'
        f'<div style="font-size:13px;"><span style="color:{Colors.SUCCESS};font-weight:600;">{auto_tagged}</span>'
        f' <span style="color:{Colors.text_tertiary()};">Auto-tagged ({workload_reduction:.0f}% workload cut)</span></div>'
        f'<div style="font-size:13px;"><span style="color:{Colors.WARNING};font-weight:600;">{needs_human}</span>'
        f' <span style="color:{Colors.text_tertiary()};">Needs human</span></div>'
        f'<div style="font-size:13px;"><span style="color:#7C3AED;font-weight:600;">{novel}</span>'
        f' <span style="color:{Colors.text_tertiary()};">Novel failures</span></div>'
        f'<div style="font-size:13px;"><span style="color:{Colors.ACCENT};font-weight:600;">{reviewed}</span>'
        f' <span style="color:{Colors.text_tertiary()};">Reviewed</span></div>'
        f'<div style="font-size:13px;"><span style="color:{DISCARDED_COLOR};font-weight:600;">{discarded}</span>'
        f' <span style="color:{Colors.text_tertiary()};">Discarded</span></div>'
        f'</div>'
    )

    st.markdown(kpis_html + bar_html, unsafe_allow_html=True)

    # Active thresholds panel
    thresholds = get_pipeline_thresholds()
    chips_html = '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:10px;margin-bottom:20px;">'
    for label, value in thresholds.items():
        chips_html += (
            f'<span style="display:inline-flex;gap:6px;padding:4px 10px;border-radius:6px;'
            f'background:{Colors.SURFACE};border:1px solid {Colors.border_rest()};'
            f'font-size:11px;font-family:{Typography.MONO_FAMILY};color:{Colors.text_tertiary()};">'
            f'<span>{label}</span>'
            f'<span style="color:{Colors.ACCENT};font-weight:600;">{value:.2f}</span>'
            f'</span>'
        )
    chips_html += '</div>'
    st.markdown(
        f'<div style="font-size:10px;color:{Colors.text_faint()};text-transform:uppercase;letter-spacing:0.08em;margin-top:14px;">'
        f'Active pipeline gates</div>'
        + chips_html,
        unsafe_allow_html=True,
    )
