""" Probing View Dashboard Component
=====================================
Renders layer-wise probe accuracy chart and interpretability summary
for a single failure event. Added as a new section in the detail page.

Displays:
  - Bar chart of probe accuracy per ViT layer
  - Failure layer highlight
  - Geometry type badge (OOD / BOUNDARY / AMBIGUOUS)
  - Remediation steps with priority ordering
"""

from __future__ import annotations

import streamlit as st
from dashboard.config import Colors, Typography


def render_probing_chart(layer_accuracies: dict[int, float], failure_layer: int | None) -> None:
    """Render a bar chart of probe accuracy per layer.

    Uses Streamlit's native bar_chart — no matplotlib dependency needed.
    Failure layer is annotated in the caption.
    """
    if not layer_accuracies:
        st.markdown(
            f'<div style="font-size:12px;color:{Colors.text_tertiary()};">'
            "Probe bank not yet trained. Run the pipeline on more images first "
            "to enable layer-wise probing."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    # Sort by layer index
    sorted_layers = sorted(layer_accuracies.items())
    labels = [f"L{layer}" for layer, _ in sorted_layers]
    values = [acc for _, acc in sorted_layers]

    # Streamlit bar chart expects a dict or dataframe
    chart_data = {label: val for label, val in zip(labels, values)}

    st.bar_chart(chart_data, height=200)

    if failure_layer is not None:
        acc = layer_accuracies.get(failure_layer, 0.0)
        st.caption(
            f"⚡ Failure localised to **Layer {failure_layer}** "
            f"(probe accuracy = {acc:.1%}). "
            "Representation breaks down at this depth."
        )
    else:
        st.caption("No failure layer localised — probing was inconclusive for this image.")


def _geometry_badge(failure_type: str) -> str:
    """Return an HTML badge for the geometry failure type."""
    colours = {
        "OOD": ("#f59e0b", "#fef3c7"),
        "BOUNDARY": ("#3b82f6", "#dbeafe"),
        "AMBIGUOUS": ("#6b7280", "#f3f4f6"),
        "UNKNOWN": ("#6b7280", "#f3f4f6"),
    }
    text_col, bg_col = colours.get(failure_type, ("#6b7280", "#f3f4f6"))
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:12px;'
        f'background:{bg_col};color:{text_col};font-size:11px;font-weight:600;">'
        f"{failure_type}</span>"
    )


def _effort_badge(effort: str) -> str:
    colours = {"low": "#16a34a", "medium": "#d97706", "high": "#dc2626"}
    col = colours.get(effort.lower(), "#6b7280")
    return (
        f'<span style="font-size:10px;color:{col};font-weight:500;">'
        f"effort: {effort}</span>"
    )


def render_interpretability_section(event) -> None:
    """Render the full interpretability section for a detail page event.

    Expects event to have an .interpretability attribute (InterpretabilityResult
    serialised to dict via the dashboard's EventStore).

    Gracefully handles missing interpretability data (success cases, pre-probe runs).
    """
    interp_data = getattr(event, "interpretability", None)
    if interp_data is None:
        return

    # Support both dict and object access
    def _get(key, default=None):
        if isinstance(interp_data, dict):
            return interp_data.get(key, default)
        return getattr(interp_data, key, default)

    failure_type = _get("geometry_failure_type", "UNKNOWN")
    failure_layer = _get("failure_layer")
    layer_accuracies = _get("layer_accuracies", {})
    geometry_summary = _get("geometry_summary", "")
    remediation_summary = _get("remediation_summary", "")
    remediation_steps = _get("remediation_steps", [])
    grounded = _get("remediation_grounded_in_history", False)
    top_labels = _get("top_neighbour_labels", [])
    purity = _get("neighbourhood_purity", 0.0)
    density = _get("local_density", 0.0)

    # --- Section header ---
    st.markdown(
        f'<div style="font-family:{Typography.HEADING_FAMILY};'
        f'font-size:13px;font-weight:600;color:{Colors.text_primary()};'
        f'margin-bottom:12px;">Representation Interpretability</div>',
        unsafe_allow_html=True,
    )

    # --- Geometry row ---
    col1, col2, col3 = st.columns([2, 2, 2])
    with col1:
        st.markdown(
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:4px;">Failure Type</div>'
            + _geometry_badge(failure_type),
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:4px;">Failure Layer</div>'
            f'<div style="font-size:14px;font-weight:600;color:{Colors.text_primary()};">'
            f'{"Layer " + str(failure_layer) if failure_layer is not None else "—"}'
            f"</div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:4px;">Neighbourhood Purity</div>'
            f'<div style="font-size:14px;font-weight:600;color:{Colors.text_primary()};">'
            f"{purity:.2f}"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin:12px 0;'></div>", unsafe_allow_html=True)

    # --- Probe chart ---
    st.markdown(
        f'<div style="font-size:11px;font-weight:600;color:{Colors.text_secondary()};'
        f'margin-bottom:6px;">Layer-wise Probe Accuracy</div>',
        unsafe_allow_html=True,
    )
    render_probing_chart(layer_accuracies, failure_layer)

    # --- Geometry summary ---
    if geometry_summary:
        st.markdown(
            f'<div style="margin-top:12px;padding:10px 14px;border-radius:6px;'
            f'background:{Colors.bg_secondary() if hasattr(Colors, "bg_secondary") else "#f8f9fa"};'
            f'font-size:12px;color:{Colors.text_secondary()};line-height:1.5;">'
            f"<b>Geometry:</b> {geometry_summary}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # --- Neighbourhood composition ---
    if top_labels:
        labels_str = ", ".join(top_labels)
        st.markdown(
            f'<div style="margin-top:8px;font-size:11px;color:{Colors.text_tertiary()};">'
            f"Nearest neighbours: <b>{labels_str}</b> — density={density:.2f}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # --- Remediation steps ---
    if remediation_steps:
        st.markdown(
            f'<div style="margin-top:16px;font-size:11px;font-weight:600;'
            f'color:{Colors.text_secondary()};margin-bottom:8px;">'
            f"Remediation Steps"
            f'{"  <span style=\"font-size:10px;color:#16a34a;\">(history-grounded)</span>" if grounded else ""}'
            f"</div>",
            unsafe_allow_html=True,
        )

        for step in sorted(remediation_steps, key=lambda s: s.get("priority", 99)):
            action_type = step.get("action_type", "")
            description = step.get("description", "")
            rationale = step.get("rationale", "")
            effort = step.get("estimated_effort", "medium")
            priority = step.get("priority", "—")

            st.markdown(
                f'<div style="margin-bottom:10px;padding:10px 14px;border-radius:6px;'
                f'border-left:3px solid {Colors.accent() if hasattr(Colors, "accent") else "#6366f1"};'
                f'background:{Colors.bg_secondary() if hasattr(Colors, "bg_secondary") else "#f8f9fa"};">'
                f'<div style="font-size:11px;font-weight:600;color:{Colors.text_primary()};margin-bottom:4px;">'
                f"#{priority} · {action_type}"
                f"</div>"
                f'<div style="font-size:12px;color:{Colors.text_secondary()};margin-bottom:4px;">'
                f"{description}"
                f"</div>"
                f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:4px;">'
                f"<i>{rationale}</i>"
                f"</div>"
                + _effort_badge(effort)
                + "</div>",
                unsafe_allow_html=True,
            )