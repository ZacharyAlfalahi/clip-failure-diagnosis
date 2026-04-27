"""Analytics tab. pipeline KPIs and interpretability findings."""

from __future__ import annotations
from collections import Counter
import streamlit as st
from dashboard.config import CONTROLLED_VOCABULARY, Colors, Typography
from dashboard.components.entanglement_view import render_entanglement_panel

try:
    from schemas import FAILURE_TAG_DEFINITIONS
except ImportError:
    FAILURE_TAG_DEFINITIONS = {}


def _explain(text: str) -> None:
    st.markdown(
        f'<div style="font-size:12px;color:{Colors.text_secondary()};'
        f'line-height:1.6;margin-bottom:12px;max-width:720px;">{text}</div>',
        unsafe_allow_html=True,
    )


def render_analytics(events: list, actions: list) -> None:
    st.markdown(
        f'<div style="margin-bottom:8px;"><span class="section-title">Analytics</span></div>',
        unsafe_allow_html=True,
    )

    total = len(events)
    failure_events = [e for e in events if e.failure_diagnosis is not None]
    auto_tagged = sum(1 for e in events if e.annotation_state in ("auto_accepted", "auto_failure_tagged"))

    # --- KPI row ---
    cols = st.columns(4)
    with cols[0]:
        st.metric("Total images", total)
    with cols[1]:
        st.metric("CLIP failures", len(failure_events))
    with cols[2]:
        rate = len(failure_events) / max(total, 1) * 100
        st.metric("Failure rate", f"{rate:.1f}%")
    with cols[3]:
        reduction = auto_tagged / max(total, 1) * 100
        st.metric("Auto-resolved", f"{reduction:.0f}%")

    st.markdown("---")

    if not failure_events:
        st.info("No failure data yet. Run the pipeline first.")
        return

    # -------------------------------------------------------------------------
    # Failure Geometry
    # -------------------------------------------------------------------------
    st.subheader("Failure Geometry")
    _explain(
        "CLIP embeds every image into a 512-dimensional space. "
        "<b>OOD (Out-of-Distribution)</b> failures occur when an image lands in a sparse, unfamiliar "
        "region. the model has no nearby reference points and essentially guesses. "
        "<b>BOUNDARY</b> failures occur when an image lands near the decision boundary between two "
        "similar categories. the model is confused between them, not lost. "
        "The distinction matters for remediation: OOD needs more training data or fine-tuning; "
        "BOUNDARY needs better prompt discrimination."
    )

    geo_counts: Counter = Counter()
    for e in failure_events:
        interp = getattr(e, "interp_data", None)
        geo = interp.get("geometry_failure_type", "UNKNOWN") if interp else "UNKNOWN"
        geo_counts[geo] += 1

    if geo_counts:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [k for k in geo_counts if geo_counts[k] > 0]
        values = [geo_counts[k] for k in labels]
        pie_colors = {"OOD": "#f59e0b", "BOUNDARY": "#3b82f6",
                      "AMBIGUOUS": "#9ca3af", "UNKNOWN": "#d1d5db"}
        colors = [pie_colors.get(l, "#9ca3af") for l in labels]

        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor("#ffffff")
        wedges, texts, autotexts = ax.pie(
            values, labels=labels, colors=colors,
            autopct="%1.1f%%", startangle=90,
            textprops={"fontsize": 11, "color": "#374151"},
        )
        for at in autotexts:
            at.set_fontsize(10)
            at.set_color("#ffffff")
            at.set_fontweight("bold")
        ax.set_title("Failure Geometry Split", fontsize=12,
                     color="#1F4E79", fontweight="bold", pad=10)
        plt.tight_layout()
        col_pie, col_metrics = st.columns([1, 1])
        with col_pie:
            st.pyplot(fig, use_container_width=True)
        with col_metrics:
            st.metric("OOD", geo_counts.get("OOD", 0),
                      help="Sparse embedding region. Needs fine-tuning or more examples")
            st.metric("BOUNDARY", geo_counts.get("BOUNDARY", 0),
                      help="Near decision boundary. Needs better prompt discrimination")
            st.metric("Ambiguous", geo_counts.get("AMBIGUOUS", 0) + geo_counts.get("UNKNOWN", 0),
                      help="Interpretability inconclusive. Routed to human review")
        plt.close(fig)

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Failure Layer Distribution
    # -------------------------------------------------------------------------
    st.subheader("Failure Layer Distribution")
    _explain(
        "The framework runs a linear probe at each of CLIP's 12 internal ViT transformer layers and identifies "
        "the layer where failure signal is strongest. "
        "Failures concentrated in <b>early layers (0–3)</b> suggest low-level feature extraction problems "
        "— preprocessing may help. "
        "Failures in <b>late layers (9–11)</b> are high-level semantic failures. the model correctly "
        "extracts visual features but fails at categorisation. Preprocessing will not fix these; "
        "prompt engineering or fine-tuning is needed."
    )

    layer_counts: Counter = Counter()
    for e in failure_events:
        interp = getattr(e, "interp_data", None)
        layer = interp.get("failure_layer") if interp else None
        if layer is not None:
            layer_counts[layer] += 1

    if layer_counts:
        import pandas as pd
        layer_df = pd.DataFrame(
            [(f"Layer {l}", c) for l, c in sorted(layer_counts.items())],
            columns=["Layer", "Count"],
        )
        st.bar_chart(layer_df.set_index("Layer"), height=200)

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Failure Mode Tags
    # -------------------------------------------------------------------------
    st.subheader("Failure Mode Tags")
    _explain(
        "Tags are assigned deterministically from geometry and CLIP signal thresholds. not from the LLM. "
        "An image gets <b>OOD_FAILURE</b> if its mean neighbour distance exceeds the OOD threshold. "
        "It gets <b>BOUNDARY_FAILURE</b> if neighbourhood label purity is low. "
        "It may also get <b>ZERO_SHOT_CONFUSION</b> if CLIP confidence is simultaneously low, "
        "or <b>FINE_GRAINED_CONFUSION</b> if purity is poor without a clear boundary. "
        "Tags and geometry are related but not identical. geometry describes <i>where</i> the failure "
        "is in embedding space; tags describe <i>what kind</i> of failure it is."
    )

    tag_counts: Counter = Counter()
    for e in failure_events:
        if e.failure_diagnosis:
            for tag in e.failure_diagnosis.failure_tags:
                tag_counts[tag] += 1

    if tag_counts:
        import pandas as pd
        tag_df = pd.DataFrame(
            [(tag, count, f"{count / max(len(failure_events), 1) * 100:.1f}%")
             for tag, count in tag_counts.most_common()],
            columns=["Failure Mode", "Count", "% of failures"],
        )
        st.bar_chart(tag_df.set_index("Failure Mode")["Count"], height=200)
        st.dataframe(tag_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Agentic Routing
    # -------------------------------------------------------------------------
    st.subheader("Agentic Routing")
    _explain(
        "Every failure passes through a three-stage routing pipeline. "
        "<b>rag_diagnosis</b>: no close history match. the local LLM was called with similar past failures "
        "and contrastive successes to produce a causal explanation. "
        "<b>known_failure</b>: the failure closely matched a confirmed past failure (FAISS similarity ≥ 0.85) "
        "and was auto-tagged without an LLM call. "
        "<b>novel_failure</b>: both layer probing and geometry were inconclusive. the system reached its "
        "diagnostic limit and escalated to human review. "
        "<b>interpretability</b>: Ollama was unavailable. tags assigned by rule-based interpretability only."
    )

    route_counts: Counter = Counter()
    for e in failure_events:
        diag = e.failure_diagnosis
        route = diag.route if diag and diag.route else "interpretability"
        route_counts[route] += 1

    if route_counts:
        import pandas as pd
        route_df = pd.DataFrame(
            [(route, count, f"{count / max(len(failure_events), 1) * 100:.1f}%")
             for route, count in route_counts.most_common()],
            columns=["Route", "Count", "% of failures"],
        )
        # Table only, no bar chart
        st.dataframe(route_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Severity Distribution
    # -------------------------------------------------------------------------
    st.subheader("Severity Distribution")
    _explain(
        "Severity is a composite score (0–1) computed from CLIP confidence gap, prediction entropy, "
        "and geometry type. OOD failures receive a +0.1 severity penalty over BOUNDARY failures "
        "at equivalent confidence levels. <b>High severity (≥ 0.70)</b> failures are the most likely "
        "to cause downstream harm. these should be prioritised for human review."
    )

    severities = [
        float(e.failure_diagnosis.severity)
        for e in failure_events
        if e.failure_diagnosis and e.failure_diagnosis.severity is not None
    ]
    if severities:
        import statistics
        high = sum(1 for s in severities if s >= 0.7)
        med = sum(1 for s in severities if 0.4 <= s < 0.7)
        low = sum(1 for s in severities if s < 0.4)
        s1, s2, s3 = st.columns(3)
        with s1:
            st.metric("High (≥ 0.70)", high, help="Prioritise these for human review")
        with s2:
            st.metric("Medium (0.40–0.70)", med)
        with s3:
            st.metric("Low (< 0.40)", low)
        st.caption(
            f"Mean: {statistics.mean(severities):.3f} · "
            f"Median: {statistics.median(severities):.3f} · "
            f"Max: {max(severities):.3f}"
        )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Probing–Entanglement Correlation
    # -------------------------------------------------------------------------
    render_entanglement_panel()

    # -------------------------------------------------------------------------
    # Reviewer Actions
    # -------------------------------------------------------------------------
    if actions:
        st.markdown("---")
        st.subheader("Reviewer Actions")
        _explain("Actions taken by human reviewers on individual failure cases.")
        action_counts = Counter(a.action for a in actions)
        import pandas as pd
        action_df = pd.DataFrame(
            [(action, count) for action, count in action_counts.most_common()],
            columns=["Action", "Count"],
        )
        st.dataframe(action_df, use_container_width=True, hide_index=True)