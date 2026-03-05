""" SWEGP Human Review Dashboard — Streamlit entry point."""

from __future__ import annotations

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

# Inject custom CSS
st.markdown(inject_custom_css(), unsafe_allow_html=True)

# Paths
DASHBOARD_DIR = Path(__file__).parent
EVENTS_PATH = DASHBOARD_DIR / "mock_data" / "events.json"


@st.cache_resource
def load_store():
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
    # Sidebar: logo + filters
    with st.sidebar:
        st.markdown(
            f'<div style="padding:8px 0 28px 0;">'
            f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:14px;font-weight:600;color:{Colors.text_primary()};letter-spacing:-0.02em;line-height:1.3;">Agent-Orchestrated Retrieval-Augmented Annotation for Vision Datasets</div>'
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-top:4px;letter-spacing:0.03em;">Evaluation Dashboard</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    filtered_events = render_sidebar_filters(store)

    # Main content: progress bar, batch actions, grid
    st.markdown(
        f'<div style="margin-bottom:8px;"><span class="section-title">Image Review</span></div>',
        unsafe_allow_html=True,
    )

    render_progress_bar(store)
    render_batch_actions(store)
    render_grid(filtered_events, store)
