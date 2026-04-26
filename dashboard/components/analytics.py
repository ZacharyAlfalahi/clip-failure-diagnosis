""" Analytics tab — batch KPIs, per-model failure attribution, routes."""

from __future__ import annotations

from collections import Counter, defaultdict

import streamlit as st

from dashboard.config import CONTROLLED_VOCABULARY, Colors, Typography

try:
    from schemas import FAILURE_TAG_DEFINITIONS
except ImportError:  # fallback for environments where root schemas isn't on path
    FAILURE_TAG_DEFINITIONS = {}


def _models_for_tag(tag: str) -> list[str]:
    meta = FAILURE_TAG_DEFINITIONS.get(tag, {})
    return meta.get("models", [])


def render_analytics(events: list, actions: list) -> None:
    st.markdown(
        f'<div style="margin-bottom:8px;"><span class="section-title">Analytics</span></div>',
        unsafe_allow_html=True,
    )

    total = len(events)
    failure_events = [e for e in events if e.failure_diagnosis is not None]
    auto_tagged = sum(
        1 for e in events
        if e.annotation_state in ("auto_accepted", "auto_failure_tagged")
    )
    human = sum(
        1 for e in events
        if e.annotation_state in ("human_review", "novel_failure", "edge_case")
    )

    cols = st.columns(4)
    with cols[0]:
        st.metric("Total events", total)
    with cols[1]:
        st.metric("Failure candidates", len(failure_events))
    with cols[2]:
        rate = len(failure_events) / max(total, 1) * 100
        st.metric("Failure rate", f"{rate:.1f}%")
    with cols[3]:
        reduction = auto_tagged / max(total, 1) * 100
        st.metric("Auto-tagged", f"{reduction:.0f}%")

    st.markdown("---")

    if not failure_events:
        st.info("No failure data available yet. Run the audit pipeline first.")
        return

    # ---- Per-model failure attribution ----
    st.subheader("Per-model failure attribution")
    st.caption(
        "Each failure tag is attributed to the model(s) whose signal triggered it. "
        "Use this to decide which model is driving the most failures."
    )

    model_by_tag: dict[str, Counter] = defaultdict(Counter)
    tag_counts: Counter = Counter()
    for e in failure_events:
        diag = e.failure_diagnosis
        if not diag:
            continue
        for tag in diag.failure_tags:
            tag_counts[tag] += 1
            for model in _models_for_tag(tag):
                model_by_tag[tag][model] += 1

    if tag_counts:
        import pandas as pd
        all_models = sorted({m for counters in model_by_tag.values() for m in counters})
        rows = []
        for tag, count in tag_counts.most_common():
            row = {"Failure Mode": tag, "Total": count}
            for m in all_models:
                row[m] = model_by_tag[tag].get(m, 0)
            rows.append(row)
        df = pd.DataFrame(rows)
        if all_models:
            st.bar_chart(df.set_index("Failure Mode")[all_models])
        st.dataframe(df, use_container_width=True, hide_index=True)

    # ---- Failure routes ----
    st.subheader("Failure routes")
    route_counts = Counter()
    for e in failure_events:
        diag = e.failure_diagnosis
        if diag and diag.route:
            route_counts[diag.route] += 1
    if route_counts:
        import pandas as pd
        df = pd.DataFrame(
            [(route, count) for route, count in route_counts.most_common()],
            columns=["Route", "Count"],
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

    # ---- Annotation states ----
    st.subheader("Annotation states")
    state_counts = Counter(e.annotation_state for e in events)
    if state_counts:
        import pandas as pd
        df = pd.DataFrame(
            [(state, count) for state, count in state_counts.most_common()],
            columns=["State", "Count"],
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

    # ---- Entanglement analysis (Madasu et al. inspired) ----
    st.markdown("---")
    from dashboard.components.entanglement_view import render_entanglement_panel
    render_entanglement_panel()

    # ---- Reviewer acceptance ----
    st.subheader("Reviewer actions")
    if actions:
        action_counts = Counter(a.action for a in actions)
        total_actions = len(actions)
        approved = action_counts.get("approved", 0)
        acceptance_rate = approved / max(total_actions, 1) * 100
        rev_cols = st.columns(3)
        with rev_cols[0]:
            st.metric("Total reviews", total_actions)
        with rev_cols[1]:
            st.metric("Approved", approved)
        with rev_cols[2]:
            st.metric("Acceptance rate", f"{acceptance_rate:.1f}%")
    else:
        st.info("No review actions yet.")