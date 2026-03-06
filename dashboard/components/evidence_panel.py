""" Evidence panel — displays retrieved similar events with summary statistics."""

from __future__ import annotations

import streamlit as st

from dashboard.config import Colors, Typography, coco_image_url
from dashboard.data.schemas import Event


def _evidence_card_html(event_id: str, sim_score: float, obj_count: int, cat_count: int, density: float, tags: list[str], img_url: str) -> str:
    """Build a single evidence card as a flat HTML string."""
    sim_pct = sim_score * 100
    sim_color = Colors.ACCENT if sim_score >= 0.85 else Colors.text_secondary() if sim_score >= 0.7 else Colors.text_tertiary()

    tags_html = " ".join(f'<span class="tag-pill tag-pill-default">{t}</span>' for t in tags[:3])

    img_html = ""
    if img_url:
        img_html = (
            f'<div style="width:52px;height:52px;flex-shrink:0;border-radius:6px;overflow:hidden;background:rgba(0,0,0,0.04);">'
            f'<img src="{img_url}" style="width:100%;height:100%;object-fit:cover;display:block;" onerror="this.style.display=\'none\'">'
            f'</div>'
        )

    return (
        f'<div class="evidence-card">'
        f'<div style="display:flex;gap:12px;">'
        f'{img_html}'
        f'<div style="flex:1;min-width:0;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:12px;color:{Colors.text_primary()};">{event_id}</span>'
        f'<span style="font-family:{Typography.MONO_FAMILY};font-size:11px;color:{sim_color};">{sim_pct:.0f}%</span>'
        f'</div>'
        f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:6px;">'
        f'{obj_count} objects <span style="opacity:0.4;margin:0 3px;">/</span> '
        f'{cat_count} categories <span style="opacity:0.4;margin:0 3px;">/</span> '
        f'{density:.2f} density'
        f'</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:3px;">{tags_html}</div>'
        f'<div class="sim-bar"><div class="sim-fill" style="width:{sim_pct}%;background:{sim_color};"></div></div>'
        f'</div>'
        f'</div>'
        f'</div>'
    )


def render_evidence_panel(event: Event, store):
    """Render retrieved neighbours as evidence for tag proposals."""
    count = len(event.retrieved_neighbours)
    st.markdown(
        f'<div style="margin-bottom:12px;">'
        f'<span style="font-size:11px;color:{Colors.text_tertiary()};text-transform:uppercase;letter-spacing:0.06em;font-weight:500;">Evidence</span>'
        f'<span style="font-size:11px;color:{Colors.text_faint()};margin-left:6px;">{count} similar events</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not event.retrieved_neighbours:
        st.markdown(
            f'<div style="font-size:13px;color:{Colors.text_tertiary()};padding:20px 0;">No retrieved neighbours.</div>',
            unsafe_allow_html=True,
        )
        return

    # Summary statistics
    similarities = [n.similarity_score for n in event.retrieved_neighbours]
    avg_sim = sum(similarities) / len(similarities)
    max_sim = max(similarities)
    min_sim = min(similarities)

    # event_tags = set(event.tag_proposal.proposed_tags)
    # all_neighbour_tags = set()
    # for neighbour in event.retrieved_neighbours:
    #     n_event = store.get_event(neighbour.event_id)
    #     if n_event:
    #         n_tags = set(n_event.tags or n_event.tag_proposal.proposed_tags)
    #         all_neighbour_tags.update(n_tags)
    # shared_count = len(event_tags & all_neighbour_tags)

    st.markdown(
        f'<div style="display:flex;gap:16px;flex-wrap:wrap;margin-bottom:12px;">'
        f'<div style="font-size:12px;">'
        f'<span style="color:{Colors.text_tertiary()};">Avg: </span>'
        f'<span style="font-family:{Typography.MONO_FAMILY};color:{Colors.ACCENT};">{avg_sim:.0%}</span>'
        f'</div>'
        f'<div style="font-size:12px;">'
        f'<span style="color:{Colors.text_tertiary()};">Max: </span>'
        f'<span style="font-family:{Typography.MONO_FAMILY};color:{Colors.SUCCESS};">{max_sim:.0%}</span>'
        f'</div>'
        f'<div style="font-size:12px;">'
        f'<span style="color:{Colors.text_tertiary()};">Min: </span>'
        f'<span style="font-family:{Typography.MONO_FAMILY};color:{Colors.DANGER};">{min_sim:.0%}</span>'
        # f'</div>'
        # f'<div style="font-size:12px;">'
        # f'<span style="color:{Colors.text_tertiary()};">Shared tags: </span>'
        # f'<span style="font-family:{Typography.MONO_FAMILY};color:{Colors.text_primary()};">{shared_count}</span>'
        # f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Build all cards as a single HTML blob to avoid per-card st.markdown overhead
    cards_html = ""
    for neighbour in event.retrieved_neighbours:
        n_event = store.get_event(neighbour.event_id)
        n_features = neighbour.features

        img_url = ""
        if n_event:
            img_url = n_event.image_path if n_event.image_path.startswith("http") else coco_image_url(n_event.coco_image_id)

        # n_tags = n_event.tags if n_event and n_event.tags else n_event.tag_proposal.proposed_tags if n_event else []

        cards_html += _evidence_card_html(
            event_id=neighbour.event_id,
            sim_score=neighbour.similarity_score,
            obj_count=n_features.object_count,
            cat_count=len(n_features.unique_categories),
            density=n_features.scene_density,
            # tags=n_tags,
            img_url=img_url,
        )

    st.markdown(cards_html, unsafe_allow_html=True)
