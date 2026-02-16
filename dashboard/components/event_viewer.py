"""Event viewer component — image + segmentation stats display."""

from __future__ import annotations

import streamlit as st

from dashboard.config import Colors, Typography, coco_image_url
from dashboard.data.schemas import Event


def render_tag_pills(tags: list[str], style: str = "default"):
    """Render tags as styled pills."""
    html = '<div style="display:flex;flex-wrap:wrap;gap:4px;">'
    for tag in tags:
        html += f'<span class="tag-pill tag-pill-{style}">{tag}</span>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def render_confidence_bar(confidence: float, show_label: bool = True):
    """Render a confidence score as a thin bar."""
    width = confidence * 100
    color = Colors.ACCENT if confidence >= 0.7 else Colors.WARNING if confidence >= 0.5 else Colors.DANGER
    label = (
        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:12px;color:{Colors.text_tertiary()};'
        f'min-width:36px;text-align:right;">{confidence:.2f}</span>'
    ) if show_label else ""
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;">'
        f'<div class="confidence-bar" style="flex:1;">'
        f'<div class="confidence-fill" style="width:{width}%;background:{color};"></div>'
        f'</div>{label}</div>',
        unsafe_allow_html=True,
    )


def _queue_card_html(event: Event) -> str:
    """Build a queue card as a flat HTML string."""
    state_config = {
        "auto_accepted": (Colors.SUCCESS, "auto accepted"),
        "human_review": (Colors.WARNING, "needs review"),
        "edge_case": (Colors.DANGER, "edge case"),
        "reviewed": (Colors.text_tertiary(), "reviewed"),
        "pending": (Colors.text_faint(), "pending"),
    }
    state_color, state_label = state_config.get(
        event.annotation_state, (Colors.text_tertiary(), event.annotation_state)
    )

    img_url = event.image_path if event.image_path.startswith("http") else coco_image_url(event.coco_image_id)

    tags_html = " ".join(
        f'<span class="tag-pill tag-pill-default">{t}</span>'
        for t in event.tag_proposal.proposed_tags[:4]
    )
    overflow = (
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};">+{len(event.tag_proposal.proposed_tags) - 4}</span>'
        if len(event.tag_proposal.proposed_tags) > 4 else ""
    )

    conf = event.tag_proposal.confidence
    conf_color = Colors.ACCENT if conf >= 0.7 else Colors.WARNING if conf >= 0.5 else Colors.DANGER

    return (
        f'<div class="event-card" style="padding:0;overflow:hidden;">'
        f'<div style="display:flex;">'
        f'<div style="width:120px;min-height:100px;flex-shrink:0;overflow:hidden;background:{Colors.SURFACE};">'
        f'<img src="{img_url}" style="width:100%;height:100%;object-fit:cover;display:block;" onerror="this.style.display=\'none\'">'
        f'</div>'
        f'<div style="flex:1;padding:16px 20px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">'
        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:13px;color:{Colors.text_primary()};">{event.event_id}</span>'
        f'<div style="display:flex;align-items:center;gap:6px;">'
        f'<span class="status-dot" style="background:{state_color};"></span>'
        f'<span style="font-size:11px;color:{state_color};text-transform:uppercase;letter-spacing:0.05em;font-weight:500;">{state_label}</span>'
        f'</div></div>'
        f'<div style="font-size:12px;color:{Colors.text_tertiary()};margin-bottom:10px;letter-spacing:0.01em;">'
        f'{event.features.object_count} objects'
        f'<span style="opacity:0.4;margin:0 4px;">/</span>'
        f'{len(event.features.unique_categories)} categories'
        f'<span style="opacity:0.4;margin:0 4px;">/</span>'
        f'density {event.features.scene_density:.2f}'
        f'</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:10px;">{tags_html}{overflow}</div>'
        f'<div style="display:flex;align-items:center;gap:10px;">'
        f'<div class="confidence-bar" style="flex:1;">'
        f'<div class="confidence-fill" style="width:{conf * 100}%;background:{conf_color};"></div></div>'
        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{Colors.text_tertiary()};">{conf:.2f}</span>'
        f'</div>'
        f'</div></div></div>'
    )


def render_event_card(event: Event):
    """Render a compact event card for the queue view."""
    st.markdown(_queue_card_html(event), unsafe_allow_html=True)


def render_event_detail(event: Event):
    """Render the full event detail view with image and stats."""
    img_url = event.image_path if event.image_path.startswith("http") else coco_image_url(event.coco_image_id)

    state_config = {
        "auto_accepted": (Colors.SUCCESS, "Auto Accepted"),
        "human_review": (Colors.WARNING, "Needs Review"),
        "edge_case": (Colors.DANGER, "Edge Case"),
        "reviewed": (Colors.text_tertiary(), "Reviewed"),
        "pending": (Colors.text_faint(), "Pending"),
    }
    state_color, state_label = state_config.get(
        event.annotation_state, (Colors.text_tertiary(), event.annotation_state)
    )

    # Header
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:24px;">'
        f'<div>'
        f'<span style="font-family:{Typography.HEADING_FAMILY};font-size:28px;font-weight:600;color:{Colors.text_primary()};letter-spacing:-0.02em;">{event.event_id}</span>'
        f'<span style="font-size:13px;color:{Colors.text_tertiary()};margin-left:12px;">COCO {event.coco_image_id}</span>'
        f'</div>'
        f'<div style="display:flex;align-items:center;gap:6px;">'
        f'<span class="status-dot" style="background:{state_color};"></span>'
        f'<span style="font-size:12px;color:{state_color};text-transform:uppercase;letter-spacing:0.05em;font-weight:500;">{state_label}</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Image — use st.image for reliable rendering
    try:
        st.image(img_url, width="stretch")
    except Exception:
        st.markdown(
            f'<div style="background:{Colors.SURFACE};border:1px solid {Colors.border_rest()};border-radius:10px;height:300px;display:flex;align-items:center;justify-content:center;">'
            f'<span style="color:{Colors.text_tertiary()};font-size:13px;">Image unavailable</span></div>',
            unsafe_allow_html=True,
        )

    # Stats grid
    categories_display = ", ".join(event.features.unique_categories[:4])
    if len(event.features.unique_categories) > 4:
        categories_display += f" +{len(event.features.unique_categories) - 4}"

    st.markdown(
        f'<div class="stat-grid">'
        f'<div class="stat-cell"><div class="stat-value">{event.features.object_count}</div><div class="stat-label">Objects</div></div>'
        f'<div class="stat-cell"><div class="stat-value">{event.features.avg_object_area:.3f}</div><div class="stat-label">Avg Area</div></div>'
        f'<div class="stat-cell"><div class="stat-value">{event.features.scene_density:.2f}</div><div class="stat-label">Density</div></div>'
        f'<div class="stat-cell"><div class="stat-value">{len(event.features.unique_categories)}</div><div class="stat-label">Categories</div></div>'
        f'</div>'
        f'<div style="font-size:12px;color:{Colors.text_tertiary()};margin-bottom:20px;padding:0 4px;">{categories_display}</div>',
        unsafe_allow_html=True,
    )

    # Proposed tags
    st.markdown(
        f'<div style="margin-bottom:8px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Proposed Tags</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    render_tag_pills(event.tag_proposal.proposed_tags)

    # Confidence
    st.markdown(
        f'<div style="margin-top:16px;margin-bottom:4px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Confidence</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    render_confidence_bar(event.tag_proposal.confidence)

    st.markdown(
        f'<div style="font-size:13px;color:{Colors.text_tertiary()};margin-top:8px;font-style:italic;">{event.tag_proposal.evidence_summary}</div>',
        unsafe_allow_html=True,
    )
