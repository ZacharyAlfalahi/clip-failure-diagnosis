""" Failure Library tab — organises failures by failure mode."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from dashboard.config import CONTROLLED_VOCABULARY, Colors, Typography


def render_failure_library(events: list) -> None:
    """ Render the Failure Library tab organised by failure mode."""
    st.markdown(
        f'<div style="margin-bottom:8px;"><span class="section-title">Failure Library</span></div>',
        unsafe_allow_html=True,
    )

    # Collect failure events
    failure_events = [
        e for e in events
        if e.failure_diagnosis is not None and e.failure_diagnosis.failure_tags
    ]

    if not failure_events:
        st.info("No failure diagnoses recorded yet. Run the audit pipeline to populate.")
        return

    # Count by tag
    tag_counts: Counter = Counter()
    tag_events: dict[str, list] = {tag: [] for tag in CONTROLLED_VOCABULARY}
    for e in failure_events:
        for tag in e.failure_diagnosis.failure_tags:
            tag_counts[tag] += 1
            if tag in tag_events:
                tag_events[tag].append(e)

    # Summary metrics
    cols = st.columns(3)
    with cols[0]:
        st.metric("Total Failures", len(failure_events))
    with cols[1]:
        avg_sev = sum(e.failure_diagnosis.severity for e in failure_events) / max(len(failure_events), 1)
        st.metric("Avg Severity", f"{avg_sev:.2f}")
    with cols[2]:
        unique_modes = sum(1 for c in tag_counts.values() if c > 0)
        st.metric("Failure Modes Active", unique_modes)

    st.markdown("---")

    # Search
    search = st.text_input("Search causal summaries", key="failure_lib_search")

    # Per-mode sections
    for tag in CONTROLLED_VOCABULARY:
        tag_evts = tag_events.get(tag, [])
        if search:
            tag_evts = [
                e for e in tag_evts
                if search.lower() in (e.failure_diagnosis.causal_summary or "").lower()
            ]
        count = len(tag_evts)
        if count == 0:
            continue

        severities = [e.failure_diagnosis.severity for e in tag_evts]
        avg_s = sum(severities) / max(len(severities), 1)

        with st.expander(f"{tag} ({count} failures, avg severity {avg_s:.2f})", expanded=False):
            # Severity distribution
            severity_bins = {"Low (< 0.3)": 0, "Medium (0.3-0.7)": 0, "High (> 0.7)": 0}
            for s in severities:
                if s < 0.3:
                    severity_bins["Low (< 0.3)"] += 1
                elif s <= 0.7:
                    severity_bins["Medium (0.3-0.7)"] += 1
                else:
                    severity_bins["High (> 0.7)"] += 1

            bin_cols = st.columns(3)
            for i, (label, val) in enumerate(severity_bins.items()):
                with bin_cols[i]:
                    st.metric(label, val)

            # Event list
            for e in tag_evts[:20]:
                diag = e.failure_diagnosis
                color = Colors.DANGER if diag.severity > 0.7 else Colors.WARNING if diag.severity > 0.3 else Colors.text_tertiary()
                st.markdown(
                    f'<div style="padding:8px 12px;border:1px solid {Colors.border_rest()};border-radius:6px;margin-bottom:6px;">'
                    f'<div style="display:flex;justify-content:space-between;">'
                    f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;">{e.event_id}</span>'
                    f'<span style="font-size:11px;color:{color};">severity: {diag.severity:.2f}</span>'
                    f'</div>'
                    f'<div style="font-size:12px;color:{Colors.text_secondary()};margin-top:4px;">{diag.causal_summary[:200]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # Export
    st.markdown("---")
    if st.button("Export Failure Library (JSON)"):
        import json
        export_data = []
        for e in failure_events:
            export_data.append({
                "event_id": e.event_id,
                "image_path": e.image_path,
                "failure_tags": e.failure_diagnosis.failure_tags,
                "severity": e.failure_diagnosis.severity,
                "causal_summary": e.failure_diagnosis.causal_summary,
                "route": e.failure_diagnosis.route,
            })
        st.download_button(
            "Download JSON",
            data=json.dumps(export_data, indent=2),
            file_name="failure_library.json",
            mime="application/json",
        )
