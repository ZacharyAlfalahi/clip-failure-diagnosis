""" SWEGP Human Review Dashboard — Streamlit entry point."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

# Ensure the parent of dashboard/ is on sys.path so `dashboard.*` imports resolve
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

st.set_page_config(
    page_title="Agent-Orchestrated Retrieval-Augmented Annotation for Vision Datasets",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard.components.batch_actions import render_batch_actions
from dashboard.components.detail_page import render_detail_page
from dashboard.components.grid_view import render_grid
from dashboard.components.progress_bar import render_progress_bar
from dashboard.components.sidebar_filters import render_sidebar_filters
from dashboard.config import Colors, Typography, inject_custom_css
from dashboard.data.store import EventStore
from dashboard.evaluation.comparison import run_comparison
from dashboard.evaluation.harness import validate_dataset
from dashboard.evaluation.metrics import compute_all_metrics
from dashboard.evaluation.report import (
    render_comparison_report,
    render_evaluation_report,
)

# Inject custom CSS
st.markdown(inject_custom_css(), unsafe_allow_html=True)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_RESULTS_PATH = PROJECT_ROOT / "batch_results.json"
EVENTS_PATH = PROJECT_ROOT / "events.json"

@st.cache_resource
def load_store():
    if BATCH_RESULTS_PATH.exists():
        from pipeline_to_dashboard import convert, load_metadata
        batch = json.loads(BATCH_RESULTS_PATH.read_text())
        metadata = load_metadata(str(PROJECT_ROOT / "image_metadata.pkl"))
        events = convert(batch, metadata)
        return EventStore.from_event_dicts(events, EVENTS_PATH)
    return EventStore(EVENTS_PATH)


store = load_store()

# Session state defaults
if "current_view" not in st.session_state:
    st.session_state.current_view = "grid"
if "selected_event_id" not in st.session_state:
    st.session_state.selected_event_id = None
if "selected_events" not in st.session_state:
    st.session_state.selected_events = set()
if "reviewer_name" not in st.session_state:
    st.session_state.reviewer_name = "Zach"


# ---- Routing ----

if st.session_state.current_view == "detail":
    render_detail_page(store)
else:
    # Sidebar: logo + view selector + filters
    with st.sidebar:
        st.markdown(
            f'<div style="padding:8px 0 28px 0;">'
            f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:14px;font-weight:600;color:{Colors.text_primary()};letter-spacing:-0.02em;line-height:1.3;">Agent-Orchestrated Retrieval-Augmented Annotation for Vision Datasets</div>'
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-top:4px;letter-spacing:0.03em;">Evaluation Dashboard</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        view_mode = st.radio(
            "View",
            ["Image Review", "Failure Library", "Analytics", "Evaluation", "Comparison", "Audit Log"],
            key="view_mode",
            horizontal=True,
        )

    if view_mode == "Image Review":
        filtered_events = render_sidebar_filters(store)

        st.markdown(
            f'<div style="margin-bottom:8px;"><span class="section-title">Image Review</span></div>',
            unsafe_allow_html=True,
        )

        render_progress_bar(store)
        render_batch_actions(store)
        render_grid(filtered_events, store)

    elif view_mode == "Failure Library":
        from dashboard.components.failure_library import render_failure_library
        events = store.get_all_events()
        render_failure_library(events)

    elif view_mode == "Analytics":
        from dashboard.components.analytics import render_analytics
        events = store.get_all_events()
        actions = store.get_all_actions()
        render_analytics(events, actions)

    elif view_mode == "Evaluation":
        events = store.get_all_events()
        actions = store.get_all_actions()

        raw_events = [e.model_dump() for e in events]
        validation = validate_dataset(raw_events)
        metrics = compute_all_metrics(events, actions, validation)

        render_evaluation_report(metrics)

    elif view_mode == "Comparison":
        events = store.get_all_events()
        actions = store.get_all_actions()
        comparison = run_comparison(events, actions)
        render_comparison_report(comparison)

    elif view_mode == "Audit Log":
        from dashboard.components.audit_log import render_audit_log

        st.markdown(
            f'<div style="margin-bottom:8px;"><span class="section-title">Audit Log</span></div>',
            unsafe_allow_html=True,
        )

        actions = store.get_all_actions()
        if actions:
            render_audit_log(actions)

            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(["Timestamp", "Event ID", "Reviewer", "Action", "Original Tags", "Final Tags", "Notes"])
            for a in actions:
                writer.writerow([
                    a.timestamp, a.event_id, a.reviewer, a.action,
                    "; ".join(a.original_tags), "; ".join(a.final_tags),
                    a.notes or "",
                ])

            st.download_button(
                "Export Audit Log (CSV)",
                data=output.getvalue(),
                file_name="audit_log.csv",
                mime="text/csv",
            )
        else:
            st.markdown(
                f'<div style="font-size:13px;color:{Colors.text_tertiary()};padding:40px 0;">No review actions yet. Review some events to populate the audit log.</div>',
                unsafe_allow_html=True,
            )
