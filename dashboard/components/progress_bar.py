""" Top progress bar showing dataset overview and evaluation metrics."""

from __future__ import annotations

import json

import streamlit as st

from dashboard.config import Colors, DISCARDED_COLOR, Typography
from dashboard.evaluation.harness import validate_dataset
from dashboard.evaluation.metrics import compute_all_metrics


def render_progress_bar(store) -> None:
    """ Render a segmented progress bar with dataset statistics and evaluation metrics."""
    events = store.get_all_events()
    actions = store.get_all_actions()
    total = len(events)
    if total == 0:
        return

    # Compute evaluation metrics
    raw_events = [e.model_dump() for e in events]
    validation = validate_dataset(raw_events)
    metrics = compute_all_metrics(events, actions, validation)

    # State counts
    counts = metrics["events_by_state"]
    auto = counts.get("auto_accepted", 0)
    reviewed = counts.get("reviewed", 0)
    human = counts.get("human_review", 0)
    edge = counts.get("edge_case", 0)
    discarded = counts.get("discarded", 0)
    near_dup = counts.get("near_duplicate", 0)
    rare = counts.get("rare_case", 0)

    pct_auto = round(auto / total * 100, 1)
    pct_reviewed = round(reviewed / total * 100, 1)
    pct_human = round(human / total * 100, 1)
    pct_edge = round(edge / total * 100, 1)
    pct_discarded = round(discarded / total * 100, 1)
    pct_near_dup = round(near_dup / total * 100, 1)
    pct_rare = round(rare / total * 100, 1)

    # Progress bar segments
    segments = [
        (pct_auto, Colors.SUCCESS, "Auto Accepted"),
        (pct_reviewed, Colors.ACCENT, "Reviewed"),
        (pct_human, Colors.WARNING, "Awaiting Review"),
        (pct_edge, Colors.WARNING, "Edge Cases"),
        (pct_near_dup, "#7C3AED", "Near Duplicates"),
        (pct_rare, "#0891B2", "Rare Cases"),
        (pct_discarded, DISCARDED_COLOR, "Discarded"),
    ]

    bar_html = '<div class="progress-container">'
    for pct, color, _label in segments:
        if pct > 0:
            bar_html += f'<div class="progress-segment" style="width:{pct}%;background:{color};"></div>'
    bar_html += "</div>"

    # State stats row
    stats_html = f"""
    <div style="display:flex;gap:24px;flex-wrap:wrap;margin-bottom:8px;">
        <div style="font-family:{Typography.BODY_FAMILY};font-size:13px;">
            <span style="color:{Colors.text_primary()};font-weight:600;">{total}</span>
            <span style="color:{Colors.text_tertiary()};"> Total</span>
        </div>
        <div style="font-family:{Typography.BODY_FAMILY};font-size:13px;">
            <span style="color:{Colors.SUCCESS};font-weight:600;">{pct_auto}%</span>
            <span style="color:{Colors.text_tertiary()};"> Auto Accepted</span>
        </div>
        <div style="font-family:{Typography.BODY_FAMILY};font-size:13px;">
            <span style="color:{Colors.ACCENT};font-weight:600;">{pct_reviewed}%</span>
            <span style="color:{Colors.text_tertiary()};"> Reviewed</span>
        </div>
        <div style="font-family:{Typography.BODY_FAMILY};font-size:13px;">
            <span style="color:{Colors.WARNING};font-weight:600;">{pct_edge}%</span>
            <span style="color:{Colors.text_tertiary()};"> Edge Cases</span>
        </div>
        <div style="font-family:{Typography.BODY_FAMILY};font-size:13px;">
            <span style="color:#7C3AED;font-weight:600;">{pct_near_dup}%</span>
            <span style="color:{Colors.text_tertiary()};"> Near Dup</span>
        </div>
        <div style="font-family:{Typography.BODY_FAMILY};font-size:13px;">
            <span style="color:#0891B2;font-weight:600;">{pct_rare}%</span>
            <span style="color:{Colors.text_tertiary()};"> Rare</span>
        </div>
        <div style="font-family:{Typography.BODY_FAMILY};font-size:13px;">
            <span style="color:{DISCARDED_COLOR};font-weight:600;">{pct_discarded}%</span>
            <span style="color:{Colors.text_tertiary()};"> Discarded</span>
        </div>
    </div>
    """

    st.markdown(stats_html + bar_html, unsafe_allow_html=True)

    # Evaluation metrics row
    acc = metrics["acceptance_rate"]
    consistency = metrics["tag_consistency"]
    workload = metrics["workload_reduction"]
    invalid = metrics["invalid_output_rate"]
    disc = metrics["discard_rate"]
    mod = metrics["modification_rate"]

    invalid_color = Colors.DANGER if invalid > 0 else Colors.SUCCESS
    mod_color = Colors.WARNING if mod > 0.3 else Colors.text_primary()

    metrics_html = f"""
    <div style="display:flex;gap:16px;flex-wrap:wrap;margin-top:8px;margin-bottom:16px;">
        <div class="metric-card" style="flex:1;min-width:120px;padding:14px 16px;">
            <div style="font-family:{Typography.MONO_FAMILY};font-size:18px;color:{Colors.SUCCESS};font-weight:600;">{acc:.0%}</div>
            <div style="font-size:10px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.04em;margin-top:4px;">Acceptance Rate</div>
        </div>
        <div class="metric-card" style="flex:1;min-width:120px;padding:14px 16px;">
            <div style="font-family:{Typography.MONO_FAMILY};font-size:18px;color:{mod_color};font-weight:600;">{mod:.0%}</div>
            <div style="font-size:10px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.04em;margin-top:4px;">Modification Rate</div>
        </div>
        <div class="metric-card" style="flex:1;min-width:120px;padding:14px 16px;">
            <div style="font-family:{Typography.MONO_FAMILY};font-size:18px;color:{Colors.ACCENT};font-weight:600;">{consistency:.0%}</div>
            <div style="font-size:10px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.04em;margin-top:4px;">Tag Consistency</div>
        </div>
        <div class="metric-card" style="flex:1;min-width:120px;padding:14px 16px;">
            <div style="font-family:{Typography.MONO_FAMILY};font-size:18px;color:{Colors.text_primary()};font-weight:600;">{workload:.0%}</div>
            <div style="font-size:10px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.04em;margin-top:4px;">Workload Reduction</div>
        </div>
        <div class="metric-card" style="flex:1;min-width:120px;padding:14px 16px;">
            <div style="font-family:{Typography.MONO_FAMILY};font-size:18px;color:{invalid_color};font-weight:600;">{invalid:.0%}</div>
            <div style="font-size:10px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.04em;margin-top:4px;">Invalid Rate</div>
        </div>
        <div class="metric-card" style="flex:1;min-width:120px;padding:14px 16px;">
            <div style="font-family:{Typography.MONO_FAMILY};font-size:18px;color:{DISCARDED_COLOR};font-weight:600;">{disc:.0%}</div>
            <div style="font-size:10px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.04em;margin-top:4px;">Discard Rate</div>
        </div>
    </div>
    """

    st.markdown(metrics_html, unsafe_allow_html=True)
