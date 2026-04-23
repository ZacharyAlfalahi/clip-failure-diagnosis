""" Sidebar filters for the triage queue."""

from __future__ import annotations

import streamlit as st

from dashboard.components.grid_view import triage_sort
from dashboard.config import ANNOTATION_STATES, CONTROLLED_VOCABULARY, REVIEW_ACTIONS


def render_sidebar_filters(store) -> list:
    """ Render sidebar filter controls and return the filtered, sorted event list."""
    # Allow Failure Library drill-down to pre-populate the tag filter
    preset_tag = st.session_state.pop("triage_prefilter_tag", None)
    if preset_tag:
        st.session_state["filter_tags"] = [preset_tag]

    with st.sidebar:
        st.markdown("### Filters")

        search = st.text_input("Search", placeholder="Event ID, tag, or category", key="filter_search")

        agent_opts = ["all", "auto_accept", "send_to_review", "discard", "auto_failure_tag", "novel_failure_review"]
        agent_decision_labels = {
            "all": "All",
            "auto_accept": "Auto-accept (tagging)",
            "send_to_review": "Human review (general)",
            "discard": "Discard (low quality)",
            "auto_failure_tag": "Auto-tag (failure)",
            "novel_failure_review": "Human review (novel failure)",
        }
        agent_decision = st.selectbox(
            "Agent decision",
            agent_opts,
            format_func=lambda k: agent_decision_labels.get(k, k),
            key="filter_agent_decision",
            help=(
                "What the agent decided to do with the image. "
                "The two 'failure' options come from the failure-audit pipeline; "
                "the others come from the tagging pipeline."
            ),
        )

        confidence_range = st.slider(
            "Confidence range",
            min_value=0.0, max_value=1.0,
            value=(0.0, 1.0), step=0.05,
            key="filter_confidence",
        )

        selected_tags = st.multiselect("Failure tags", CONTROLLED_VOCABULARY, key="filter_tags")

        state_opts = ["all"] + ANNOTATION_STATES
        annotation_state = st.selectbox(
            "Review state",
            state_opts,
            key="filter_state",
            help=(
                "Lifecycle state of the event. Distinct from 'Agent decision': "
                "this is updated by reviewer actions (approve, modify, discard) "
                "and is the fastest way to find what is still pending review."
            ),
        )

        action_opts = ["all", "unreviewed"] + REVIEW_ACTIONS
        reviewer_action = st.selectbox("Reviewer action", action_opts, key="filter_reviewer_action")

        st.markdown("---")
        st.markdown("### Sort")
        sort_by = st.radio(
            "Sort by",
            [
                "Triage priority (severity → novelty → confidence)",
                "Confidence (high first)",
                "Confidence (low first)",
                "Severity (high first)",
            ],
            key="filter_sort",
        )

    filters = {
        "search": search,
        "agent_decision": agent_decision,
        "confidence_range": confidence_range,
        "tags": selected_tags,
        "annotation_state": annotation_state,
        "reviewer_action": reviewer_action,
    }

    events = store.get_filtered_events(filters)

    if sort_by.startswith("Triage"):
        events = triage_sort(events)
    elif sort_by == "Confidence (low first)":
        events.sort(key=lambda e: e.agent_decision.confidence)
    elif sort_by == "Confidence (high first)":
        events.sort(key=lambda e: e.agent_decision.confidence, reverse=True)
    elif sort_by.startswith("Severity"):
        events.sort(
            key=lambda e: (e.failure_diagnosis.severity if e.failure_diagnosis else 0.0),
            reverse=True,
        )

    return events
