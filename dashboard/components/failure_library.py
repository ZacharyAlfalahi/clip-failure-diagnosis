""" Failure Library. organised by failure mode with full descriptions."""

from __future__ import annotations
from collections import Counter
import streamlit as st
from dashboard.config import CONTROLLED_VOCABULARY, Colors, Typography


_TAG_DESCRIPTIONS = {
    "OOD_FAILURE": "Image lies in a sparse region of CLIP's embedding space. the model has no reference for it. Fix: domain-specific fine-tuning or few-shot examples.",
    "BOUNDARY_FAILURE": "Image sits near the decision boundary between two or more categories. CLIP understands the image but cannot confidently pick one class. Fix: more discriminative text prompts.",
    "ZERO_SHOT_CONFUSION": "CLIP confidence is very low. the image is essentially unrecognised. Typically accompanies OOD failures.",
    "FINE_GRAINED_CONFUSION": "CLIP's embedding neighbourhood contains multiple similar classes. The model recognises something is present but cannot discriminate fine-grained subcategories.",
    "SCALE_MISMATCH": "Object is at an extreme scale relative to the image (very small or very large), causing CLIP confidence to degrade.",
    "LOW_TEXTURE_REGION": "Image contains featureless or uniform surfaces. CLIP relies on texture for many predictions and struggles without it.",
    "LIGHTING_EXTREME": "Extreme over- or under-exposure degrades CLIP feature extraction.",
}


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
        st.info("No failure diagnoses yet. Run the pipeline first.")
        return

    tag_counts: Counter = Counter()
    tag_events: dict[str, list] = {tag: [] for tag in CONTROLLED_VOCABULARY}
    for e in failure_events:
        for tag in e.failure_diagnosis.failure_tags:
            tag_counts[tag] += 1
            if tag in tag_events:
                tag_events[tag].append(e)

    # Summary metrics
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Total failures", len(failure_events))
    with c2:
        st.metric("Active failure modes", sum(1 for c in tag_counts.values() if c > 0))
    with c3:
        avg_s = sum(e.failure_diagnosis.severity for e in failure_events) / max(len(failure_events), 1)
        st.metric("Average severity", f"{avg_s:.2f}")

    st.markdown("---")
    search = st.text_input("Search summaries", placeholder="Search causal summaries...", key="failure_lib_search")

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
        high_sev = sum(1 for s in severities if s >= 0.7)

        with st.expander(f"{tag}: {count} failures · avg severity {avg_s:.2f}", expanded=False):

            # Tag description
            desc = _TAG_DESCRIPTIONS.get(tag, "")
            if desc:
                st.markdown(
                    f'<div style="padding:10px 14px;border-radius:6px;background:#f8f9fa;'
                    f'font-size:12px;color:{Colors.text_secondary()};line-height:1.6;margin-bottom:12px;">'
                    f'{desc}</div>',
                    unsafe_allow_html=True,
                )

            if high_sev:
                st.markdown(
                    f'<div style="font-size:11px;color:#dc2626;margin-bottom:10px;">'
                    f'⚠ {high_sev} high-severity failure(s) in this group</div>',
                    unsafe_allow_html=True,
                )

            # Drill-down button. navigates to Failure Review tab with tag pre-filtered
            if st.button(f"View in Failure Review →", key=f"drill_{tag}"):
                st.session_state["triage_prefilter_tag"] = tag
                st.session_state["active_tab"] = "Failure Review"
                st.rerun()

            st.markdown(
                f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:8px;">'
                f'Showing up to 20 of {count} failures</div>',
                unsafe_allow_html=True,
            )

            for e in tag_evts[:20]:
                diag = e.failure_diagnosis
                sev = diag.severity
                sev_color = "#dc2626" if sev > 0.7 else ("#d97706" if sev > 0.3 else Colors.text_tertiary())

                # Full causal summary. no truncation
                summary = diag.causal_summary or "No causal summary available."

                # GT label if available
                features = e.features if hasattr(e, "features") else None
                gt_label = getattr(features, "ground_truth_label", "") or "" if features else ""
                gt_html = (
                    f'<span style="font-size:11px;color:{Colors.SUCCESS};margin-left:8px;">GT: {gt_label}</span>'
                    if gt_label else ""
                )

                # Open detail button inline
                col_info, col_btn = st.columns([5, 1])
                with col_info:
                    st.markdown(
                        f'<div style="padding:10px 12px;border:1px solid {Colors.border_rest()};'
                        f'border-left:3px solid {sev_color};border-radius:6px;margin-bottom:6px;">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
                        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{Colors.text_tertiary()};">'
                        f'{e.event_id}</span>{gt_html}'
                        f'<span style="font-size:11px;color:{sev_color};">severity {sev:.2f}</span>'
                        f'</div>'
                        f'<div style="font-size:12px;color:{Colors.text_secondary()};line-height:1.6;">'
                        f'{summary}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with col_btn:
                    if st.button("Open", key=f"open_{e.event_id}_{tag}"):
                        st.session_state.current_view = "detail"
                        st.session_state.selected_event_id = e.event_id
                        st.rerun()

    st.markdown("---")
    if st.button("Export Failure Library (JSON)"):
        import json
        export_data = [
            {
                "event_id": e.event_id,
                "image_path": e.image_path,
                "failure_tags": e.failure_diagnosis.failure_tags,
                "severity": e.failure_diagnosis.severity,
                "causal_summary": e.failure_diagnosis.causal_summary,
                "route": e.failure_diagnosis.route,
            }
            for e in failure_events
        ]
        st.download_button(
            "Download JSON",
            data=json.dumps(export_data, indent=2),
            file_name="failure_library.json",
            mime="application/json",
        )