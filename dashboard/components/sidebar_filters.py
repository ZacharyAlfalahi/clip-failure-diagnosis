""" Left sidebar with filters, sorting, and search."""

from __future__ import annotations

import streamlit as st

from dashboard.config import ANNOTATION_STATES, CONTROLLED_VOCABULARY, REVIEW_ACTIONS


def render_sidebar_filters(store) -> list:
    """ Render sidebar filter controls and return the filtered, sorted event list."""
    with st.sidebar:
        st.markdown("### Filters")

        # Search
        search = st.text_input("Search", placeholder="Event ID, tag, or category", key="filter_search")

        # Agent decision
        agent_opts = ["all", "auto_accept", "send_to_review", "discard", "auto_failure_tag", "novel_failure_review"]
        agent_decision = st.selectbox("Agent Decision", agent_opts, key="filter_agent_decision")

        # Confidence range
        confidence_range = st.slider(
            "Confidence Range",
            min_value=0.0, max_value=1.0,
            value=(0.0, 1.0), step=0.05,
            key="filter_confidence",
        )

        # Tags
        selected_tags = st.multiselect("Tags", CONTROLLED_VOCABULARY, key="filter_tags")

        # Review state
        state_opts = ["all"] + ANNOTATION_STATES
        annotation_state = st.selectbox("Review State", state_opts, key="filter_state")
        
        # Reviewer action
        action_opts = ["all", "unreviewed"] + REVIEW_ACTIONS
        reviewer_action = st.selectbox("Reviewer Action", action_opts, key="filter_reviewer_action")

        # Min neighbours
        min_neighbours = st.number_input(
            "Min. Similar Neighbours",
            min_value=0, max_value=10, value=0, step=1,
            key="filter_min_neighbours",
        )

        st.markdown("---")
        st.markdown("### Sort")
        sort_by = st.radio(
            "Sort by",
            ["Confidence (high first)", "Confidence (low first)", "Similarity"],
            key="filter_sort",
        )

    filters = {
        "search": search,
        "agent_decision": agent_decision,
        "confidence_range": confidence_range,
        "tags": selected_tags,
        "annotation_state": annotation_state,
        "min_neighbours": min_neighbours if min_neighbours > 0 else None,
        "reviewer_action": reviewer_action,
    }

    events = store.get_filtered_events(filters)

    if sort_by == "Confidence (low first)":
        events.sort(key=lambda e: e.agent_decision.confidence)
    elif sort_by == "Confidence (high first)":
        events.sort(key=lambda e: e.agent_decision.confidence, reverse=True)
    elif sort_by == "Similarity":
        events.sort(
            key=lambda e: max((n.similarity_score for n in e.retrieved_neighbours), default=0),
            reverse=True,
        )

    return events
