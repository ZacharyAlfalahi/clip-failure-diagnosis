""" Full event detail page — 8 organized sections."""

from __future__ import annotations

import streamlit as st

from dashboard.config import (
    AGENT_DECISION_STYLES,
    ANNOTATION_STATE_STYLES,
    Colors,
    DUPLICATE_THRESHOLD,
    Typography,
    coco_image_url,
)
from dashboard.components.event_viewer import render_tag_pills, render_confidence_bar
from dashboard.components.evidence_panel import render_evidence_panel
from dashboard.components.tag_review import render_tag_review
from dashboard.components.change_history import render_change_history


def render_detail_page(store) -> None:
    """ Render the full event detail page."""
    event_id = st.session_state.get("selected_event_id")
    if not event_id:
        st.session_state.current_view = "grid"
        st.rerun()
        return

    event = store.get_event(event_id)
    if not event:
        st.warning(f"Event {event_id} not found.")
        if st.button("Back to Grid"):
            st.session_state.current_view = "grid"
            st.rerun()
        return

    # ---- Section 1: Image & Identity ----
    if st.button("Back to Grid", key="back_to_grid"):
        st.session_state.current_view = "grid"
        st.rerun()

    state_color, state_dim, state_label = ANNOTATION_STATE_STYLES.get(
        event.annotation_state, (Colors.text_tertiary(), "rgba(0,0,0,0.04)", event.annotation_state)
    )

    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:20px;">'
        f'<div>'
        f'<span style="font-family:{Typography.HEADING_FAMILY};font-size:28px;font-weight:600;'
        f'color:{Colors.text_primary()};letter-spacing:-0.02em;">{event.event_id}</span>'
        f'<span style="font-size:13px;color:{Colors.text_tertiary()};margin-left:12px;">COCO {event.coco_image_id}</span>'
        f'</div>'
        f'<span class="agent-badge" style="background:{state_dim};color:{state_color};">{state_label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    img_url = event.image_path if event.image_path.startswith("http") else coco_image_url(event.coco_image_id)
    st.markdown(
        f'<div class="image-container" style="max-height:500px;">'
        f'<img src="{img_url}" style="width:100%;max-height:500px;object-fit:contain;display:block;"'
        f' onerror="this.parentElement.innerHTML=\'<div style=padding:40px;text-align:center;color:{Colors.text_tertiary()}>Image unavailable</div>\'">'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ---- Route indicator ----
    route_raw = (event.provenance.notes or "").replace("route=", "").strip()
    route_label = {"llm": "LLM", "history": "History", "low_similarity": "Low Similarity"}.get(route_raw, route_raw or "Unknown")
    st.markdown(
        f'<div style="font-size:12px;color:{Colors.text_tertiary()};margin:8px 0 16px;">Route: <strong>{route_label}</strong></div>',
        unsafe_allow_html=True,
    )

    # ---- Section 2: LLM Summary & Tags ----
    _render_section_header("LLM Summary & Tags")
    st.markdown(
        f'<div style="font-size:13px;color:{Colors.text_secondary()};line-height:1.6;margin-bottom:12px;font-style:italic;">'
        f'{event.tag_proposal.evidence_summary}</div>',
        unsafe_allow_html=True,
    )
    render_tag_pills(event.tag_proposal.proposed_tags)

    st.markdown(
        f'<div style="margin-top:12px;margin-bottom:4px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;'
        f'letter-spacing:0.06em;font-weight:500;">LLM Confidence</span></div>',
        unsafe_allow_html=True,
    )
    render_confidence_bar(event.tag_proposal.confidence)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ---- Section 3: Agent Decision & Human Review ----
    col_decision, col_review = st.columns([1, 1], gap="large")

    with col_decision:
        _render_agent_decision(event)

    with col_review:
        if event.annotation_state not in ("reviewed", "discarded"):
            reviewer = st.session_state.get("reviewer_name", "Omar")
            render_tag_review(event, store, reviewer)
        else:
            _render_decision_metadata(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ---- Section 4: Pipeline Trace ----
    _render_pipeline_trace(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ---- Section 5: Key Metrics ----
    _render_key_metrics(event)

    # ---- Section 5b: DINO Signals (conditional) ----
    if event.model_signals and event.model_signals.dino_detection_confidence is not None:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        _render_dino_signals(event)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ---- Section 6: Similar Neighbours ----
    render_evidence_panel(event, store)

    # ---- Section 7: Duplicate Cluster (conditional) ----
    if event.agent_decision.duplication_check.status == "near_duplicate":
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        _render_duplicate_cluster(event, store)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ---- Section 8: History ----
    render_change_history(event, store)


def _render_section_header(title) -> None:
    st.markdown(
        f'<div style="margin-bottom:12px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;'
        f'letter-spacing:0.06em;font-weight:500;">{title}</span></div>',
        unsafe_allow_html=True,
    )


def _render_agent_decision(event) -> None:
    """ Render the agent's overall decision."""
    _render_section_header("Agent Decision")
    agent = event.agent_decision
    color, dim, label = AGENT_DECISION_STYLES.get(
        agent.decision, (Colors.WARNING, Colors.WARNING_DIM, agent.decision)
    )

    st.markdown(
        f'<div class="event-card" style="border-left:3px solid {color};">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">'
        f'<span class="agent-badge" style="background:{dim};color:{color};">{label}</span>'
        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:13px;color:{color};">{agent.confidence:.0%}</span>'
        f'</div>'
        f'<div style="font-size:13px;color:{Colors.text_secondary()};line-height:1.6;">{agent.reasoning}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_pipeline_trace(event) -> None:
    """ Render the 3-stage pipeline trace with status badges."""
    _render_section_header("Pipeline Trace")
    agent = event.agent_decision

    with st.expander("View pipeline stages", expanded=False):
        # Stage 1: Quality Gate
        qc = agent.quality_check
        q_passed = qc.passed
        q_color = Colors.SUCCESS if q_passed else Colors.DANGER
        q_label = "PASS" if q_passed else "FAIL"

        metrics = qc.metrics
        q_reason = qc.reason if qc.reason else "All quality checks passed."

        st.markdown(
            f'<div class="event-card" style="border-left:3px solid {q_color};margin-bottom:10px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
            f'<span style="font-size:13px;font-weight:500;color:{Colors.text_primary()};">Stage 1: Quality Gate</span>'
            f'<span class="agent-badge" style="background:{q_color};color:#fff;font-size:10px;">{q_label}</span>'
            f'</div>'
            f'<span style="font-size:12px;color:{Colors.text_tertiary()};">'
            f'{metrics.image_width}x{metrics.image_height} &middot; '
            f'coverage: {metrics.detection_coverage:.3f}</span>'
            f'<div style="font-size:12px;color:{Colors.text_secondary()};margin-top:6px;">{q_reason}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Stage 2: Duplication Check
        dc = agent.duplication_check
        if dc.status == "pass":
            d_color, d_label = Colors.SUCCESS, "PASS"
        elif dc.status == "near_duplicate":
            d_color, d_label = "#7C3AED", "NEAR DUPLICATE"
        else:
            d_color, d_label = "#0891B2", "RARE CASE"

        cluster_html = ""
        if dc.cluster_id:
            cluster_html = f'<div style="font-size:12px;color:{d_color};margin-top:4px;">Cluster: {dc.cluster_id}</div>'

        st.markdown(
            f'<div class="event-card" style="border-left:3px solid {d_color};margin-bottom:10px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
            f'<span style="font-size:13px;font-weight:500;color:{Colors.text_primary()};">Stage 2: Duplication Check</span>'
            f'<span class="agent-badge" style="background:{d_color};color:#fff;font-size:10px;">{d_label}</span>'
            f'</div>'
            f'<span style="font-size:12px;color:{Colors.text_tertiary()};">'
            f'max sim: {dc.max_similarity:.2f} &middot; avg sim: {dc.avg_similarity:.2f} &middot; '
            f'above threshold: {dc.num_above_threshold}</span>'
            f'{cluster_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Stage 3: Tag Trust
        tt = agent.tag_trust
        if tt.status == "auto_accept":
            t_color, t_label = Colors.SUCCESS, "AUTO ACCEPT"
        elif tt.status == "tag_conflict":
            t_color, t_label = Colors.DANGER, "TAG CONFLICT"
        else:
            t_color, t_label = Colors.WARNING, "HUMAN REVIEW"

        st.markdown(
            f'<div class="event-card" style="border-left:3px solid {t_color};">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
            f'<span style="font-size:13px;font-weight:500;color:{Colors.text_primary()};">Stage 3: Tag Trust</span>'
            f'<span class="agent-badge" style="background:{t_color};color:#fff;font-size:10px;">{t_label}</span>'
            f'</div>'
            f'<span style="font-size:12px;color:{Colors.text_tertiary()};">'
            f'confidence: {tt.confidence:.2f} &middot; tag agreement: {tt.tag_agreement:.2f}</span>'
            f'<div style="font-size:12px;color:{Colors.text_secondary()};margin-top:6px;">{tt.reasoning}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def _render_key_metrics(event) -> None:
    """ Render the key metrics grid."""
    _render_section_header("Key Metrics")

    f = event.features
    qm = event.agent_decision.quality_check.metrics
    cats_display = ", ".join(f.unique_categories[:4])
    if len(f.unique_categories) > 4:
        cats_display += f" +{len(f.unique_categories) - 4}"

    st.markdown(
        f'<div class="stat-grid">'
        f'<div class="stat-cell"><div class="stat-value">{f.object_count}</div><div class="stat-label">Objects</div></div>'
        f'<div class="stat-cell"><div class="stat-value">{f.avg_object_area:.3f}</div><div class="stat-label">Avg Area</div></div>'
        f'<div class="stat-cell"><div class="stat-value">{f.scene_density:.2f}</div><div class="stat-label">Density</div></div>'
        f'<div class="stat-cell"><div class="stat-value">{qm.detection_coverage:.3f}</div><div class="stat-label">Coverage</div></div>'
        f'</div>'
        f'<div style="font-size:12px;color:{Colors.text_tertiary()};margin-bottom:8px;padding:0 4px;">'
        f'{cats_display} &middot; {qm.image_width}x{qm.image_height}</div>',
        unsafe_allow_html=True,
    )


def _render_dino_signals(event) -> None:
    """ Render GroundingDINO signals as a compact metric grid."""
    _render_section_header("GroundingDINO Signals")
    s = event.model_signals

    from dashboard.components.event_viewer import render_confidence_bar

    cols = st.columns(3)
    with cols[0]:
        st.markdown(
            f'<div class="stat-cell"><div class="stat-value">{s.dino_detection_confidence:.3f}</div>'
            f'<div class="stat-label">Det. Confidence</div></div>',
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            f'<div class="stat-cell"><div class="stat-value">{s.dino_detection_count}</div>'
            f'<div class="stat-label">Detections</div></div>',
            unsafe_allow_html=True,
        )
    with cols[2]:
        agreement = s.dino_clip_label_agreement if s.dino_clip_label_agreement is not None else 0.0
        st.markdown(
            f'<div class="stat-cell"><div class="stat-value">{agreement:.3f}</div>'
            f'<div class="stat-label">CLIP Agreement</div></div>',
            unsafe_allow_html=True,
        )

    with st.expander("DINO detail", expanded=False):
        if s.dino_box_entropy is not None:
            st.markdown(
                f'<div style="font-size:12px;color:{Colors.text_secondary()};">Box entropy: {s.dino_box_entropy:.3f}</div>',
                unsafe_allow_html=True,
            )
        if s.dino_localization_stability is not None:
            st.markdown(
                f'<div style="font-size:12px;color:{Colors.text_secondary()};margin-top:4px;">'
                f'Localization stability: {s.dino_localization_stability:.3f}</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-top:8px;">CLIP label agreement</div>',
            unsafe_allow_html=True,
        )
        render_confidence_bar(agreement)


def _render_duplicate_cluster(event, store) -> None:
    """ Render near-duplicate neighbours as a grid for human keep/discard decisions."""
    _render_section_header("Near Duplicates")
    dc = event.agent_decision.duplication_check
    if dc.status != "near_duplicate":
        return

    # Only show neighbours that are genuinely above the duplicate threshold
    dup_neighbours = [
        n for n in event.retrieved_neighbours
        if n.similarity_score >= DUPLICATE_THRESHOLD
    ]
    if not dup_neighbours:
        return

    # Build display items: current event + each similar neighbour
    # Neighbours may or may not exist as events in the store
    display_items = []
    display_items.append({
        "id": event.event_id,
        "img_url": event.image_path if event.image_path.startswith("http") else coco_image_url(event.coco_image_id),
        "label": event.event_id,
        "sim": 1.0,
        "is_current": True,
        "is_store_event": True,
    })
    for n in dup_neighbours:
        store_event = store.get_event(n.event_id)
        if store_event:
            img_url = store_event.image_path if store_event.image_path.startswith("http") else coco_image_url(store_event.coco_image_id)
        elif n.coco_image_id:
            img_url = coco_image_url(n.coco_image_id)
        else:
            img_url = ""
        display_items.append({
            "id": n.event_id,
            "img_url": img_url,
            "label": n.event_id,
            "sim": n.similarity_score,
            "is_current": False,
            "is_store_event": store_event is not None,
        })

    cluster_key = f"cluster_keep_{event.event_id}"
    if cluster_key not in st.session_state:
        st.session_state[cluster_key] = set()

    st.markdown(
        f'<div style="font-size:12px;color:{Colors.text_tertiary()};margin-bottom:12px;">'
        f'{len(display_items)} similar images (max sim: {dc.max_similarity:.2f}) &middot; '
        f'Select which to keep</div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(min(len(display_items), 4))
    for col, item in zip(cols, display_items):
        with col:
            border_style = f"border:2px solid {Colors.ACCENT};" if item["is_current"] else f"border:1px solid {Colors.border_rest()};"

            sim_text = f"sim: {item['sim']:.2f}" if not item["is_current"] else "current"
            st.markdown(
                f'<div style="{border_style}border-radius:8px;overflow:hidden;margin-bottom:8px;">'
                f'<img src="{item["img_url"]}" style="width:100%;aspect-ratio:4/3;object-fit:cover;display:block;" loading="lazy"'
                f' onerror="this.style.display=\'none\'">'
                f'</div>'
                f'<div style="text-align:center;">'
                f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{Colors.text_tertiary()};">{item["label"]}</span>'
                f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-top:2px;">{sim_text}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            is_kept = item["id"] in st.session_state[cluster_key]
            kept = st.checkbox("Keep", value=is_kept, key=f"cluster_cb_{item['id']}")
            if kept and item["id"] not in st.session_state[cluster_key]:
                st.session_state[cluster_key].add(item["id"])
            elif not kept and item["id"] in st.session_state[cluster_key]:
                st.session_state[cluster_key].discard(item["id"])

            if not item["is_current"] and item["is_store_event"]:
                if st.button("View", key=f"cluster_view_{item['id']}", use_container_width=True):
                    st.session_state.selected_event_id = item["id"]
                    st.rerun()

    # Resolution actions (only for events that exist in the store)
    kept_ids = st.session_state[cluster_key]
    all_ids = [item["id"] for item in display_items]
    discard_ids = [eid for eid in all_ids if eid not in kept_ids]
    reviewer = st.session_state.get("reviewer_name", "Omar")

    if kept_ids:
        st.markdown(
            f'<div style="font-size:12px;color:{Colors.text_tertiary()};margin-top:8px;">'
            f'Keeping: {len(kept_ids)} &middot; Discarding: {len(discard_ids)}</div>',
            unsafe_allow_html=True,
        )

        if st.button("Apply cluster resolution", key=f"resolve_{event.event_id}", type="primary"):
            for eid in discard_ids:
                e = store.get_event(eid)
                if e and e.annotation_state not in ("reviewed", "discarded"):
                    store.submit_review(eid, reviewer, "discarded", [], notes=f"Discarded as near-duplicate of {event.event_id}")
            for eid in kept_ids:
                e = store.get_event(eid)
                if e and e.annotation_state not in ("reviewed", "discarded"):
                    store.submit_review(eid, reviewer, "approved", list(e.tag_proposal.proposed_tags), notes=f"Kept from near-duplicate group")
            st.session_state[cluster_key] = set()
            st.rerun()


def _render_decision_metadata(event) -> None:
    """ Render metadata about the completed review."""
    _render_section_header("Review Decision")
    prov = event.provenance

    action_color = {
        "approved": Colors.SUCCESS,
        "modified": Colors.WARNING,
        "discarded": Colors.DANGER,
    }.get(prov.action, Colors.text_tertiary())

    tags_html = ""
    if event.tags:
        tags_html = " ".join(f'<span class="tag-pill tag-pill-success">{t}</span>' for t in event.tags)
    else:
        tags_html = f'<span style="font-size:12px;color:{Colors.text_tertiary()};font-style:italic;">No tags</span>'

    st.markdown(
        f'<div class="event-card">'
        f'<div style="margin-bottom:8px;">'
        f'<span style="font-size:12px;color:{action_color};text-transform:uppercase;font-weight:500;">{prov.action or "N/A"}</span>'
        f'<span style="font-size:12px;color:{Colors.text_tertiary()};margin-left:8px;">by {prov.reviewed_by or "unknown"}</span>'
        f'</div>'
        f'<div style="font-size:11px;color:{Colors.text_faint()};margin-bottom:12px;">{prov.reviewed_at or ""}</div>'
        f'<div style="margin-bottom:8px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.04em;">Final Tags</span>'
        f'</div>'
        f'<div>{tags_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if prov.notes:
        st.markdown(
            f'<div style="font-size:12px;color:{Colors.text_tertiary()};font-style:italic;margin-top:8px;">{prov.notes}</div>',
            unsafe_allow_html=True,
        )
