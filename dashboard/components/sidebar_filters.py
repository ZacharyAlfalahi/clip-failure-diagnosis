""" Sidebar filters for the triage queue."""

from __future__ import annotations

import streamlit as st

from dashboard.components.grid_view import triage_sort
from dashboard.config import ANNOTATION_STATES, CONTROLLED_VOCABULARY, REVIEW_ACTIONS

GEOMETRY_TYPES = ["OOD", "BOUNDARY", "AMBIGUOUS", "UNKNOWN"]
FAILURE_LAYERS = list(range(12))


def _get_geometry(event) -> str:
    interp = getattr(event, "interp_data", None)
    if not interp:
        return "UNKNOWN"
    return interp.get("geometry_failure_type", "UNKNOWN")


def _get_failure_layer(event) -> int | None:
    interp = getattr(event, "interp_data", None)
    if not interp:
        return None
    return interp.get("failure_layer")


def render_sidebar_filters(store) -> list:
    """Render sidebar filter controls and return the filtered, sorted event list."""
    preset_tag = st.session_state.pop("triage_prefilter_tag", None)
    if preset_tag:
        st.session_state["filter_tags"] = [preset_tag]

    with st.sidebar:
        st.markdown("### Filters")

        search = st.text_input(
            "Search",
            placeholder="Event ID, tag, GT label, or category",
            key="filter_search",
        )

        st.markdown("**Interpretability**")

        geometry_opts = ["all"] + GEOMETRY_TYPES
        geometry_labels = {
            "all": "All geometry types",
            "OOD": "OOD: sparse embedding region",
            "BOUNDARY": "BOUNDARY: near decision boundary",
            "AMBIGUOUS": "AMBIGUOUS: inconclusive",
            "UNKNOWN": "UNKNOWN: no data",
        }
        geometry_filter = st.selectbox(
            "Failure geometry",
            geometry_opts,
            format_func=lambda k: geometry_labels.get(k, k),
            key="filter_geometry",
            help=(
                "OOD = image lies in a sparse region far from any known class cluster. "
                "BOUNDARY = image sits between two class clusters. "
                "Filter to OOD for fine-tuning candidates; BOUNDARY for prompt engineering."
            ),
        )

        layer_opts = ["all", "none"] + [str(l) for l in FAILURE_LAYERS]
        layer_filter = st.selectbox(
            "Failure layer",
            layer_opts,
            format_func=lambda k: {
                "all": "All layers",
                "none": "Inconclusive (no layer)",
            }.get(k, f"Layer {k}"),
            key="filter_layer",
            help=(
                "Layer where failure signal is strongest. "
                "Early layers (0-3) suggest low-level issues. "
                "Late layers (9-11) suggest high-level semantic failures."
            ),
        )

        severity_filter = st.selectbox(
            "Severity",
            ["all", "high", "medium", "low"],
            format_func=lambda k: {
                "all": "All severities",
                "high": "High >= 0.70",
                "medium": "Medium 0.40-0.70",
                "low": "Low < 0.40",
            }.get(k, k),
            key="filter_severity",
        )

        st.markdown("**Tags & Routing**")

        selected_tags = st.multiselect(
            "Failure tags", CONTROLLED_VOCABULARY, key="filter_tags"
        )

        agent_opts = [
            "all", "auto_accept", "send_to_review", "discard",
            "auto_failure_tag", "novel_failure_review",
        ]
        agent_decision_labels = {
            "all": "All",
            "auto_accept": "Auto-accepted",
            "send_to_review": "Sent to review",
            "discard": "Discarded",
            "auto_failure_tag": "Auto-tagged (known failure)",
            "novel_failure_review": "Novel failure",
        }
        agent_decision = st.selectbox(
            "Agent decision",
            agent_opts,
            format_func=lambda k: agent_decision_labels.get(k, k),
            key="filter_agent_decision",
        )

        state_opts = ["all"] + ANNOTATION_STATES
        annotation_state = st.selectbox(
            "Review state",
            state_opts,
            key="filter_state",
        )

        action_opts = ["all", "unreviewed"] + REVIEW_ACTIONS
        reviewer_action = st.selectbox(
            "Reviewer action", action_opts, key="filter_reviewer_action"
        )

        confidence_range = st.slider(
            "Confidence range",
            min_value=0.0, max_value=1.0,
            value=(0.0, 1.0), step=0.05,
            key="filter_confidence",
        )

        st.markdown("---")
        st.markdown("### Sort")
        sort_by = st.radio(
            "Sort by",
            [
                "Triage priority (severity + novelty + confidence)",
                "Severity (high first)",
                "Confidence (low first)",
                "Confidence (high first)",
                "Failure layer (late first)",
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

    # Interpretability filters applied client-side
    if geometry_filter != "all":
        events = [e for e in events if _get_geometry(e) == geometry_filter]

    if layer_filter == "none":
        events = [e for e in events if _get_failure_layer(e) is None]
    elif layer_filter != "all":
        target = int(layer_filter)
        events = [e for e in events if _get_failure_layer(e) == target]

    if severity_filter != "all":
        def _sev(e):
            return float(e.failure_diagnosis.severity) if e.failure_diagnosis else 0.0
        if severity_filter == "high":
            events = [e for e in events if _sev(e) >= 0.7]
        elif severity_filter == "medium":
            events = [e for e in events if 0.4 <= _sev(e) < 0.7]
        elif severity_filter == "low":
            events = [e for e in events if _sev(e) < 0.4]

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
    elif sort_by.startswith("Failure layer"):
        events.sort(key=lambda e: (_get_failure_layer(e) or -1), reverse=True)

    return events