"""Streamlit components for the evaluation report and comparison views."""

from __future__ import annotations

import json

import streamlit as st

from dashboard.config import Colors, Typography


def render_metric_card(label: str, value: str, description: str = "", accent: str = ""):
    """Render a single metric as a styled card."""
    color = accent or Colors.text_primary()
    st.markdown(
        f'<div class="metric-card">'
        f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:36px;font-weight:600;color:{color};line-height:1;letter-spacing:-0.02em;">{value}</div>'
        f'<div style="font-size:13px;color:{Colors.text_primary()};margin-top:10px;font-weight:500;">{label}</div>'
        f'<div style="font-size:12px;color:{Colors.text_tertiary()};margin-top:3px;">{description}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_evaluation_report(metrics: dict):
    """Render the full evaluation report page."""
    st.markdown(
        f'<div style="margin-bottom:8px;"><span class="section-title">Evaluation Report</span></div>'
        f'<div class="section-subtitle">{metrics["total_events"]} events &middot; {metrics["total_reviews"]} reviews completed</div>',
        unsafe_allow_html=True,
    )

    # ---- Row 1: Core metrics ----
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_metric_card(
            "Acceptance Rate",
            f"{metrics['acceptance_rate'] * 100:.0f}%",
            "Approved without change",
            accent=Colors.SUCCESS,
        )
    with col2:
        render_metric_card(
            "Tag Consistency",
            f"{metrics['tag_consistency'] * 100:.0f}%",
            "Jaccard across neighbours",
            accent=Colors.ACCENT,
        )
    with col3:
        render_metric_card(
            "Workload Reduction",
            f"{metrics['workload_reduction'] * 100:.0f}%",
            "Auto-accepted events",
            accent=Colors.text_primary(),
        )
    with col4:
        rate = metrics['invalid_output_rate'] * 100
        accent = Colors.SUCCESS if rate == 0 else Colors.DANGER
        render_metric_card(
            "Invalid Output Rate",
            f"{rate:.1f}%",
            "Failed validation",
            accent=accent,
        )

    # ---- Row 2: Extended metrics ----
    col5, col6, col7, col8 = st.columns(4)

    with col5:
        render_metric_card(
            "Discard Rate",
            f"{metrics['discard_rate'] * 100:.0f}%",
            "Events discarded by reviewers",
            accent=Colors.DANGER,
        )
    with col6:
        render_metric_card(
            "Modification Rate",
            f"{metrics['modification_rate'] * 100:.0f}%",
            "Tags changed during review",
            accent=Colors.WARNING,
        )
    with col7:
        dup = metrics.get("duplicate_detection", {})
        dup_rate = dup.get("confirmation_rate", 0)
        render_metric_card(
            "Duplicate Detection",
            f"{dup_rate * 100:.0f}%",
            f"{dup.get('confirmed', 0)}/{dup.get('reviewed', 0)} confirmed",
            accent=Colors.ACCENT,
        )
    with col8:
        rare = metrics.get("rare_case_identification", {})
        rare_rate = rare.get("confirmation_rate", 0)
        render_metric_card(
            "Rare Case ID",
            f"{rare_rate * 100:.0f}%",
            f"{rare.get('confirmed', 0)}/{rare.get('reviewed', 0)} confirmed",
            accent=Colors.ACCENT,
        )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ---- Confidence Calibration ----
    cal = metrics.get("confidence_calibration", {})
    if cal:
        st.markdown(
            f'<div style="margin-bottom:20px;">'
            f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Confidence Calibration</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        cal_cols = st.columns(len(cal))
        for i, (bin_label, bin_data) in enumerate(cal.items()):
            with cal_cols[i]:
                rate_val = bin_data["approval_rate"] * 100
                color = Colors.SUCCESS if rate_val >= 70 else (Colors.WARNING if rate_val >= 40 else Colors.DANGER)
                render_metric_card(
                    bin_label,
                    f"{rate_val:.0f}%",
                    f"{bin_data['approved']}/{bin_data['total']} approved",
                    accent=color,
                )

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ---- Events by State + Tag Distribution ----
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown(
            f'<div style="margin-bottom:20px;">'
            f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Events by State</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        states = metrics.get("events_by_state", {})
        state_colors = {
            "auto_accepted": Colors.SUCCESS,
            "human_review": Colors.WARNING,
            "edge_case": Colors.DANGER,
            "reviewed": Colors.text_secondary(),
            "pending": Colors.text_tertiary(),
            "discarded": Colors.DANGER,
            "near_duplicate": Colors.WARNING,
            "rare_case": Colors.ACCENT,
        }
        rows_html = ""
        for state, count in sorted(states.items(), key=lambda x: -x[1]):
            pct = count / max(metrics["total_events"], 1) * 100
            dot_color = state_colors.get(state, Colors.text_tertiary())
            rows_html += (
                f'<div style="margin-bottom:12px;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">'
                f'<div style="display:flex;align-items:center;gap:6px;">'
                f'<span class="status-dot" style="background:{dot_color};"></span>'
                f'<span style="font-size:13px;color:{Colors.text_secondary()};">{state.replace("_", " ").title()}</span>'
                f'</div>'
                f'<span style="font-family:{Typography.MONO_FAMILY};font-size:12px;color:{Colors.text_tertiary()};">{count} ({pct:.0f}%)</span>'
                f'</div>'
                f'<div class="confidence-bar"><div class="confidence-fill" style="width:{pct}%;background:{dot_color};"></div></div>'
                f'</div>'
            )
        st.markdown(rows_html, unsafe_allow_html=True)

    with col_right:
        st.markdown(
            f'<div style="margin-bottom:20px;">'
            f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Tag Distribution</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        breakdown = metrics.get("tag_breakdown", {})
        if breakdown:
            max_count = max(breakdown.values())
            bars_html = ""
            for tag, count in list(breakdown.items())[:12]:
                bar_width = count / max_count * 100
                bars_html += (
                    f'<div style="margin-bottom:10px;">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;">'
                    f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{Colors.text_secondary()};">{tag}</span>'
                    f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{Colors.text_tertiary()};">{count}</span>'
                    f'</div>'
                    f'<div class="confidence-bar"><div class="confidence-fill" style="width:{bar_width}%;"></div></div>'
                    f'</div>'
                )
            st.markdown(bars_html, unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div style="font-size:13px;color:{Colors.text_tertiary()};padding:20px 0;">No tagged events yet.</div>',
                unsafe_allow_html=True,
            )

    # ---- Per-Tag Precision/Recall ----
    pr = metrics.get("per_tag_precision_recall", {})
    if pr:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="margin-bottom:20px;">'
            f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Per-Tag Precision &amp; Recall</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        pr_html = ""
        for tag, vals in pr.items():
            p_pct = vals["precision"] * 100
            r_pct = vals["recall"] * 100
            pr_html += (
                f'<div style="margin-bottom:8px;display:flex;align-items:center;gap:12px;">'
                f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{Colors.text_secondary()};width:200px;flex-shrink:0;">{tag}</span>'
                f'<span style="font-size:11px;color:{Colors.SUCCESS};width:80px;">P: {p_pct:.0f}%</span>'
                f'<span style="font-size:11px;color:{Colors.ACCENT};width:80px;">R: {r_pct:.0f}%</span>'
                f'<span style="font-family:{Typography.MONO_FAMILY};font-size:10px;color:{Colors.text_tertiary()};">'
                f'{vals["true_positive"]} TP / {vals["proposed"]} proposed / {vals["final"]} final</span>'
                f'</div>'
            )
        st.markdown(pr_html, unsafe_allow_html=True)

    # ---- Export ----
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.download_button(
        "Export Metrics (JSON)",
        data=json.dumps(metrics, indent=2, default=str),
        file_name="evaluation_metrics.json",
        mime="application/json",
    )


def render_comparison_report(comparison: dict[str, dict]):
    """Render the baseline comparison view."""
    st.markdown(
        f'<div style="margin-bottom:8px;"><span class="section-title">Strategy Comparison</span></div>'
        f'<div class="section-subtitle">Agent-Orchestrated vs Similarity-Only vs Always-On RAG</div>',
        unsafe_allow_html=True,
    )

    strategies = list(comparison.keys())
    cols = st.columns(len(strategies))

    metric_labels = {
        "workload_reduction": ("Workload Reduction", "Auto-accepted fraction"),
        "tag_agreement_with_human": ("Human Agreement", "Jaccard vs reviewer tags"),
        "tag_consistency": ("Tag Consistency", "Jaccard across neighbours"),
        "coverage": ("Coverage", "Events with at least one tag"),
        "avg_tags_per_event": ("Avg Tags/Event", "Mean tag count"),
    }

    for i, strategy in enumerate(strategies):
        with cols[i]:
            st.markdown(
                f'<div style="font-size:13px;font-weight:600;color:{Colors.text_primary()};margin-bottom:16px;padding-bottom:8px;border-bottom:2px solid {Colors.ACCENT};">{strategy}</div>',
                unsafe_allow_html=True,
            )
            data = comparison[strategy]
            for key, (label, desc) in metric_labels.items():
                val = data.get(key, 0)
                if key == "avg_tags_per_event":
                    display = f"{val:.1f}"
                else:
                    display = f"{val * 100:.0f}%"
                render_metric_card(label, display, desc)

    # Export
    from dashboard.evaluation.comparison import comparison_to_csv
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Export Comparison (CSV)",
            data=comparison_to_csv(comparison),
            file_name="strategy_comparison.csv",
            mime="text/csv",
        )
    with c2:
        st.download_button(
            "Export Comparison (JSON)",
            data=json.dumps(comparison, indent=2),
            file_name="strategy_comparison.json",
            mime="application/json",
        )
