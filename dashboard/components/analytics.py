""" Analytics tab — per-model failure breakdown and metrics."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from dashboard.config import CONTROLLED_VOCABULARY, Colors, Typography


def render_analytics(events: list, actions: list) -> None:
    """ Render the Analytics tab with failure breakdown and metrics."""
    st.markdown(
        f'<div style="margin-bottom:8px;"><span class="section-title">Analytics</span></div>',
        unsafe_allow_html=True,
    )

    # Separate failure vs non-failure
    failure_events = [e for e in events if e.failure_diagnosis is not None]
    total = len(events)
    failure_count = len(failure_events)

    # Top-level metrics
    cols = st.columns(4)
    with cols[0]:
        st.metric("Total Events", total)
    with cols[1]:
        st.metric("Failure Candidates", failure_count)
    with cols[2]:
        rate = failure_count / max(total, 1) * 100
        st.metric("Failure Rate", f"{rate:.1f}%")
    with cols[3]:
        auto_tagged = sum(
            1 for e in events if e.annotation_state == "auto_failure_tagged"
        )
        workload_reduction = auto_tagged / max(failure_count, 1) * 100
        st.metric("Auto-Tagged", f"{workload_reduction:.0f}%")

    st.markdown("---")

    if not failure_events:
        st.info("No failure data available yet. Run the audit pipeline first.")
        return

    # Per-failure-mode breakdown
    st.subheader("Failures by Mode")
    tag_counts = Counter()
    for e in failure_events:
        if e.failure_diagnosis:
            for tag in e.failure_diagnosis.failure_tags:
                tag_counts[tag] += 1

    if tag_counts:
        import pandas as pd
        df = pd.DataFrame(
            [(tag, count) for tag, count in tag_counts.most_common()],
            columns=["Failure Mode", "Count"],
        )
        st.bar_chart(df.set_index("Failure Mode"))

    # Model confidence distributions
    st.subheader("Model Confidence Distributions")
    clip_confs = []
    dino_confs = []
    sam_confs = []
    for e in failure_events:
        if e.model_signals:
            clip_confs.append(e.model_signals.clip_confidence)
            dino_confs.append(e.model_signals.dino_detection_confidence)
            sam_confs.append(e.model_signals.sam_iou_score)

    if clip_confs:
        import pandas as pd
        conf_df = pd.DataFrame({
            "CLIP": clip_confs,
            "DINO": dino_confs,
            "SAM": sam_confs,
        })
        st.bar_chart(conf_df)

    # Annotation state breakdown
    st.subheader("Annotation States")
    state_counts = Counter(e.annotation_state for e in events)
    if state_counts:
        import pandas as pd
        state_df = pd.DataFrame(
            [(state, count) for state, count in state_counts.most_common()],
            columns=["State", "Count"],
        )
        st.dataframe(state_df, use_container_width=True, hide_index=True)

    # Route breakdown for failures
    st.subheader("Failure Routes")
    route_counts = Counter()
    for e in failure_events:
        if e.failure_diagnosis and e.failure_diagnosis.route:
            route_counts[e.failure_diagnosis.route] += 1
    if route_counts:
        import pandas as pd
        route_df = pd.DataFrame(
            [(route, count) for route, count in route_counts.most_common()],
            columns=["Route", "Count"],
        )
        st.dataframe(route_df, use_container_width=True, hide_index=True)

    # Human acceptance rate
    st.subheader("Review Actions")
    if actions:
        action_counts = Counter(a.action for a in actions)
        total_actions = len(actions)
        approved = action_counts.get("approved", 0)
        acceptance_rate = approved / max(total_actions, 1) * 100
        rev_cols = st.columns(3)
        with rev_cols[0]:
            st.metric("Total Reviews", total_actions)
        with rev_cols[1]:
            st.metric("Approved", approved)
        with rev_cols[2]:
            st.metric("Acceptance Rate", f"{acceptance_rate:.1f}%")
    else:
        st.info("No review actions yet.")
