""" SWEGP Human Review Dashboard — Streamlit entry point.

4-tab nav: Triage Queue / Failure Library / Analytics / Audit Log.
Benchmarks (Evaluation + Comparison) live behind ?view=benchmarks.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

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

st.markdown(inject_custom_css(), unsafe_allow_html=True)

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

# ---- Session state defaults ----
if "current_view" not in st.session_state:
    st.session_state.current_view = "grid"
if "selected_event_id" not in st.session_state:
    st.session_state.selected_event_id = None
if "selected_events" not in st.session_state:
    st.session_state.selected_events = set()
if "reviewer_name" not in st.session_state:
    st.session_state.reviewer_name = "Zach"
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Triage Queue"


# ---- Benchmarks secondary route ----
query_params = st.query_params
is_benchmarks_route = query_params.get("view") == "benchmarks"


def _inject_keyboard_shortcuts() -> None:
    """ j/k navigate the grid, o opens the focused event, esc returns to grid."""
    st.components.v1.html(
        """
        <script>
        const root = window.parent.document;
        if (!root.__swegp_keys_bound) {
            root.__swegp_keys_bound = true;
            root.addEventListener("keydown", (e) => {
                if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
                const btns = Array.from(root.querySelectorAll('button')).filter(b => /^(Accept|Reject|Open)$/.test((b.innerText || "").trim()));
                if (btns.length === 0) return;
                if (e.key === "a") { const b = btns.find(x => x.innerText.trim() === "Accept"); if (b) b.click(); }
                else if (e.key === "r") { const b = btns.find(x => x.innerText.trim() === "Reject"); if (b) b.click(); }
                else if (e.key === "o") { const b = btns.find(x => x.innerText.trim() === "Open"); if (b) b.click(); }
            });
        }
        </script>
        """,
        height=0,
    )


# ---- Routing ----

if st.session_state.current_view == "detail":
    render_detail_page(store)
elif is_benchmarks_route:
    # Lazy-import so the main triage path doesn't pay for heavy eval machinery
    from dashboard.evaluation.comparison import run_comparison
    from dashboard.evaluation.harness import validate_dataset
    from dashboard.evaluation.metrics import compute_all_metrics
    from dashboard.evaluation.report import render_comparison_report, render_evaluation_report

    with st.sidebar:
        st.markdown(
            f'<div style="padding:8px 0 18px 0;">'
            f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:14px;font-weight:600;color:{Colors.text_primary()};">Benchmarks</div>'
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-top:4px;">Evaluation · Comparison</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        sub = st.radio("Report", ["Evaluation", "Comparison"], key="bench_mode")
        st.markdown("---")
        if st.button("← Back to dashboard", key="back_to_triage"):
            st.query_params.clear()
            st.rerun()

    events = store.get_all_events()
    actions = store.get_all_actions()
    if sub == "Evaluation":
        raw_events = [e.model_dump() for e in events]
        validation = validate_dataset(raw_events)
        metrics = compute_all_metrics(events, actions, validation)
        render_evaluation_report(metrics)
    else:
        comparison = run_comparison(events, actions)
        render_comparison_report(comparison)
else:
    # Main 4-tab dashboard
    with st.sidebar:
        st.markdown(
            f'<div style="padding:8px 0 18px 0;">'
            f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:14px;font-weight:600;color:{Colors.text_primary()};letter-spacing:-0.02em;line-height:1.3;">Agent-Orchestrated RAG Annotation</div>'
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-top:4px;letter-spacing:0.03em;">Failure Triage Dashboard</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    tab_names = ["Triage Queue", "Failure Library", "Analytics", "Audit Log"]
    tab_cols = st.columns(len(tab_names))
    for i, name in enumerate(tab_names):
        with tab_cols[i]:
            is_active = st.session_state.active_tab == name
            btn_type = "primary" if is_active else "secondary"
            if st.button(name, key=f"tab_{name}", use_container_width=True, type=btn_type):
                st.session_state.active_tab = name
                st.rerun()

    active = st.session_state.active_tab

    if active == "Triage Queue":
        filtered_events = render_sidebar_filters(store)

        st.markdown(
            f'<div style="margin-bottom:8px;"><span class="section-title">Triage Queue</span></div>',
            unsafe_allow_html=True,
        )
        render_progress_bar(store)
        render_batch_actions(store)
        render_grid(filtered_events, store)
        _inject_keyboard_shortcuts()

    elif active == "Failure Library":
        from dashboard.components.failure_library import render_failure_library
        render_failure_library(store.get_all_events())

    elif active == "Analytics":
        from dashboard.components.analytics import render_analytics
        render_analytics(store.get_all_events(), store.get_all_actions())

    elif active == "Audit Log":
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

    # Footer: benchmarks link
    st.markdown(
        f'<div style="margin-top:40px;padding-top:20px;border-top:1px solid {Colors.border_rest()};'
        f'font-size:11px;color:{Colors.text_faint()};">'
        f'Looking for Evaluation or Comparison reports? Append <code>?view=benchmarks</code> to the URL.'
        f'</div>',
        unsafe_allow_html=True,
    )
