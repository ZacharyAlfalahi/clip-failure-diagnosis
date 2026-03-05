"""SWEGP Human Review Dashboard — Streamlit entry point."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure the parent of dashboard/ is on sys.path so `dashboard.*` imports resolve
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

st.set_page_config(
    page_title="SWEGP Review Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard.components.audit_log import render_audit_log
from dashboard.components.event_viewer import render_event_card, render_event_detail
from dashboard.components.evidence_panel import render_evidence_panel
from dashboard.components.tag_review import render_tag_review
from dashboard.config import Colors, Typography, inject_custom_css
from dashboard.data.store import EventStore
from dashboard.evaluation.harness import validate_dataset
from dashboard.evaluation.metrics import compute_all_metrics
from dashboard.evaluation.report import render_evaluation_report

# Inject custom CSS
st.markdown(inject_custom_css(), unsafe_allow_html=True)

# Paths
DASHBOARD_DIR = Path(__file__).parent
EVENTS_PATH = DASHBOARD_DIR / "mock_data" / "events.json"


@st.cache_resource
def load_store():
    return EventStore(EVENTS_PATH)


store = load_store()

# Navigation state
if "current_view" not in st.session_state:
    st.session_state.current_view = "Queue"
if "selected_event_id" not in st.session_state:
    st.session_state.selected_event_id = None

# ---- Sidebar ----
with st.sidebar:
    # Logo / title
    st.markdown(
        f'<div style="padding:8px 0 28px 0;">'
        f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:20px;font-weight:600;color:{Colors.text_primary()};letter-spacing:-0.02em;">SWEGP</div>'
        f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-top:2px;letter-spacing:0.03em;">Review Dashboard</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Navigation
    queue_count = len(store.get_review_queue())
    nav_items = [
        ("Queue", f"Queue  ({queue_count})"),
        ("Audit Log", "Audit Log"),
        ("Evaluation", "Evaluation"),
    ]

    for key, label in nav_items:
        if st.button(label, key=f"nav_{key}", use_container_width=True):
            st.session_state.current_view = key
            st.session_state.selected_event_id = None
            st.rerun()

    # Stats
    st.markdown("---")
    review_count = len(store.get_all_actions())
    total_events = len(store.get_all_events())
    auto_count = len(store.get_events_by_state("auto_accepted"))
    st.caption(f"{total_events} events / {auto_count} auto / {review_count} reviewed")


# ---- Views ----

def view_queue():
    st.markdown(
        f'<div style="margin-bottom:8px;"><span class="section-title">Review Queue</span></div>'
        f'<div class="section-subtitle">Sorted by confidence, lowest first. Events below threshold require human review.</div>',
        unsafe_allow_html=True,
    )

    queue = store.get_review_queue()
    if not queue:
        st.markdown(
            f'<div style="text-align:center;padding:64px 0;">'
            f'<div style="font-size:15px;color:{Colors.text_secondary()};">Queue is empty.</div>'
            f'<div style="font-size:13px;color:{Colors.text_tertiary()};margin-top:4px;">All events have been reviewed or auto-accepted.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        return

    for event in queue:
        render_event_card(event)
        if st.button("Open", key=f"open_{event.event_id}", use_container_width=True):
            st.session_state.selected_event_id = event.event_id
            st.session_state.current_view = "Event Detail"
            st.rerun()
        st.markdown('<div style="height: 4px;"></div>', unsafe_allow_html=True)


def view_event_detail():
    event_id = st.session_state.selected_event_id
    if not event_id:
        st.session_state.current_view = "Queue"
        st.rerun()
        return

    event = store.get_event(event_id)
    if not event:
        st.error(f"Event {event_id} not found.")
        return

    # Back button
    if st.button("Back to Queue", key="back_to_queue"):
        st.session_state.current_view = "Queue"
        st.session_state.selected_event_id = None
        st.rerun()

    render_event_detail(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    col_evidence, col_review = st.columns([1, 1], gap="large")

    with col_evidence:
        render_evidence_panel(event, store)

    with col_review:
        if event.annotation_state != "reviewed":
            render_tag_review(event, store)
        else:
            # Already reviewed — show result
            action = event.provenance.action or "\u2014"
            action_config = {
                "approved": (Colors.SUCCESS, "Approved"),
                "modified": (Colors.WARNING, "Modified"),
                "rejected": (Colors.DANGER, "Rejected"),
            }
            action_color, action_label = action_config.get(action, (Colors.text_secondary(), action))

            tags_html = " ".join(
                f'<span class="tag-pill tag-pill-success">{t}</span>' for t in event.tags
            ) if event.tags else f'<span style="color:{Colors.text_tertiary()};font-size:13px;">\u2014</span>'

            notes_html = (
                f'<div style="font-size:13px;color:{Colors.text_tertiary()};font-style:italic;margin-top:12px;">{event.provenance.notes}</div>'
                if event.provenance.notes else ""
            )

            st.markdown(
                f'<div style="margin-bottom:16px;">'
                f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Review Complete</span>'
                f'</div>'
                f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:16px;">'
                f'<span class="status-dot" style="background:{action_color};"></span>'
                f'<span style="font-size:14px;color:{action_color};font-weight:500;">{action_label}</span>'
                f'<span style="font-size:12px;color:{Colors.text_tertiary()};margin-left:8px;">by {event.provenance.reviewed_by or "unknown"}</span>'
                f'</div>'
                f'<div style="margin-bottom:4px;">'
                f'<span style="font-size:11px;color:{Colors.text_faint()};text-transform:uppercase;letter-spacing:0.04em;">Final Tags</span>'
                f'</div>'
                f'<div style="display:flex;flex-wrap:wrap;gap:4px;">{tags_html}</div>'
                f'{notes_html}',
                unsafe_allow_html=True,
            )


def view_audit_log():
    actions = store.get_all_actions()
    render_audit_log(actions)


def view_evaluation():
    events = store.get_all_events()
    actions = store.get_all_actions()

    raw_events = json.loads(EVENTS_PATH.read_text()) if EVENTS_PATH.exists() else []
    validation = validate_dataset(raw_events)

    metrics = compute_all_metrics(events, actions, validation)
    render_evaluation_report(metrics)


# Route
current = st.session_state.current_view
if current == "Queue":
    view_queue()
elif current == "Event Detail":
    view_event_detail()
elif current == "Audit Log":
    view_audit_log()
elif current == "Evaluation":
    view_evaluation()
