""" Failure Library — organises failures by mode; drill-down filters the Triage Queue."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from dashboard.config import CONTROLLED_VOCABULARY, Colors, Typography


def render_failure_library(events: list) -> None:
    st.markdown(
        f'<div style="margin-bottom:8px;"><span class="section-title">Failure Library</span></div>',
        unsafe_allow_html=True,
    )

    failure_events = [
        e for e in events
        if e.failure_diagnosis is not None and e.failure_diagnosis.failure_tags
    ]

    if not failure_events:
        st.info("No failure diagnoses recorded yet. Run the audit pipeline to populate.")
        return

    tag_counts: Counter = Counter()
    tag_events: dict[str, list] = {tag: [] for tag in CONTROLLED_VOCABULARY}
    for e in failure_events:
        for tag in e.failure_diagnosis.failure_tags:
            tag_counts[tag] += 1
            if tag in tag_events:
                tag_events[tag].append(e)

    cols = st.columns(3)
    with cols[0]:
        st.metric("Total failures", len(failure_events))
    with cols[1]:
        unique = sum(1 for c in tag_counts.values() if c > 0)
        st.metric("Active modes", unique)
    with cols[2]:
        avg_s = sum(e.failure_diagnosis.severity for e in failure_events) / max(len(failure_events), 1)
        st.metric("Avg severity", f"{avg_s:.2f}")

    st.markdown("---")

    search = st.text_input("Search causal summaries", key="failure_lib_search")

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
            # Drill-down: filter the Triage Queue to events with this failure tag
            if st.button(f"Open in Triage Queue →", key=f"drill_{tag}"):
                st.session_state["triage_prefilter_tag"] = tag
                st.session_state.current_view = "grid"
                st.session_state["active_tab"] = "Triage Queue"
                st.rerun()

            # Event list (capped)
            for e in tag_evts[:20]:
                diag = e.failure_diagnosis
                color = (
                    Colors.DANGER if diag.severity > 0.7
                    else Colors.WARNING if diag.severity > 0.3
                    else Colors.text_tertiary()
                )
                st.markdown(
                    f'<div style="padding:8px 12px;border:1px solid {Colors.border_rest()};border-radius:6px;margin-bottom:6px;">'
                    f'<div style="display:flex;justify-content:space-between;">'
                    f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;">{e.event_id}</span>'
                    f'<span style="font-size:11px;color:{color};">severity: {diag.severity:.2f} &middot; route: {diag.route or "—"}</span>'
                    f'</div>'
                    f'<div style="font-size:12px;color:{Colors.text_secondary()};margin-top:4px;">{diag.causal_summary[:240]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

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
                "contrastive_ids": e.failure_diagnosis.contrastive_ids,
            })
        st.download_button(
            "Download JSON",
            data=json.dumps(export_data, indent=2),
            file_name="failure_library.json",
            mime="application/json",
        )
