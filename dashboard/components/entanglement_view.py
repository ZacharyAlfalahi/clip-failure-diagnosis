""" Entanglement Analysis Dashboard Component
=============================================
Renders the entanglement/association scores and probing correlation
in the dashboard. Surfaces the connection to Madasu et al. (2024)
so reviewers can see how the project extends prior work.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from dashboard.config import Colors, Typography

ENTANGLEMENT_RESULTS_PATH = Path("entanglement_scores.json")


def _load_entanglement_results() -> dict | None:
    if not ENTANGLEMENT_RESULTS_PATH.exists():
        return None
    try:
        with open(ENTANGLEMENT_RESULTS_PATH) as f:
            return json.load(f)
    except Exception:
        return None


def _score_bar(value: float, max_val: float = 1.0, colour: str = "#6366f1") -> str:
    """Render a simple inline HTML progress bar."""
    pct = min(value / max_val, 1.0) * 100
    return (
        f'<div style="background:#e5e7eb;border-radius:4px;height:8px;width:100%;">'
        f'<div style="background:{colour};border-radius:4px;height:8px;width:{pct:.1f}%;"></div>'
        f"</div>"
    )


def render_entanglement_panel() -> None:
    """Render the full entanglement analysis panel for the Analytics tab.

    Shows model-level entanglement/association scores (Madasu et al.)
    and the probing correlation that extends their work.
    """
    st.markdown(
        f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:13px;'
        f'font-weight:600;color:{Colors.text_primary()};margin-bottom:4px;">'
        "Head Entanglement Analysis"
        "</div>"
        f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:16px;">'
        "Inspired by Madasu et al. (2024) — extended to correlate with failure localisation"
        "</div>",
        unsafe_allow_html=True,
    )

    data = _load_entanglement_results()

    if data is None:
        st.markdown(
            f'<div style="font-size:12px;color:{Colors.text_tertiary()};padding:20px 0;">'
            "Entanglement scores not yet computed. Run:"
            "<br><code>python -m interpretability.entanglement "
            "--batch batch_results.json --probe-bank probe_bank.pkl</code>"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    scores = data.get("entanglement_scores", {})
    correlation = data.get("probing_correlation")

    # --- Global metrics row ---
    col1, col2, col3 = st.columns(3)

    global_entanglement = scores.get("global_entanglement", 0.0)
    global_association = scores.get("global_association", 0.0)
    n_heads = scores.get("n_heads_analysed", 0)

    with col1:
        st.markdown(
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:4px;">'
            "Global Entanglement"
            "</div>"
            f'<div style="font-size:22px;font-weight:700;color:{Colors.text_primary()};">'
            f"{global_entanglement:.3f}"
            "</div>"
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-top:2px;">'
            "0 = fully disentangled"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(_score_bar(global_entanglement, colour="#f59e0b"), unsafe_allow_html=True)

    with col2:
        st.markdown(
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:4px;">'
            "Global Association"
            "</div>"
            f'<div style="font-size:22px;font-weight:700;color:{Colors.text_primary()};">'
            f"{global_association:.3f}"
            "</div>"
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-top:2px;">'
            "1 = fully specialised heads"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(_score_bar(global_association, colour="#16a34a"), unsafe_allow_html=True)

    with col3:
        st.markdown(
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:4px;">'
            "Heads Analysed"
            "</div>"
            f'<div style="font-size:22px;font-weight:700;color:{Colors.text_primary()};">'
            f"{n_heads}"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin:20px 0 8px 0;'></div>", unsafe_allow_html=True)

    # --- Per-layer breakdown ---
    layer_entanglement = scores.get("layer_entanglement", {})
    layer_association = scores.get("layer_association", {})

    if layer_entanglement:
        st.markdown(
            f'<div style="font-size:11px;font-weight:600;color:{Colors.text_secondary()};'
            f'margin-bottom:8px;">Per-Layer Entanglement vs Association</div>',
            unsafe_allow_html=True,
        )

        # Build chart data
        sorted_layers = sorted(layer_entanglement.keys(), key=lambda x: int(x))
        chart_data = {
            f"L{l} entanglement": layer_entanglement[l] for l in sorted_layers
        }
        chart_data_assoc = {
            f"L{l} association": layer_association.get(l, 0.0) for l in sorted_layers
        }

        col_e, col_a = st.columns(2)
        with col_e:
            st.caption("Entanglement per layer (lower = more interpretable)")
            st.bar_chart({f"L{l}": layer_entanglement[l] for l in sorted_layers}, height=160)
        with col_a:
            st.caption("Association per layer (higher = more specialised)")
            st.bar_chart({f"L{l}": layer_association.get(l, 0.0) for l in sorted_layers}, height=160)

    # --- Probing correlation (our extension) ---
    st.markdown(
        f'<div style="margin-top:20px;font-size:11px;font-weight:600;'
        f'color:{Colors.text_secondary()};margin-bottom:8px;">'
        "Probing–Entanglement Correlation <span style='font-weight:400;color:"
        f"{Colors.text_tertiary()};font-size:10px;'>(our extension beyond Madasu et al.)</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    if correlation is None:
        st.markdown(
            f'<div style="font-size:12px;color:{Colors.text_tertiary()};">'
            "Correlation not yet computed — requires both entanglement scores and a trained probe bank."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        pearson_r = correlation.get("pearson_r", 0.0)
        spearman_r = correlation.get("spearman_r", 0.0)
        p_value = correlation.get("p_value", 1.0)
        n_layers = correlation.get("n_layers", 0)
        interpretation = correlation.get("interpretation", "")

        col_r, col_s, col_p, col_n = st.columns(4)
        with col_r:
            st.metric("Pearson r", f"{pearson_r:.3f}")
        with col_s:
            st.metric("Spearman r", f"{spearman_r:.3f}")
        with col_p:
            st.metric("p-value", f"{p_value:.3f}")
        with col_n:
            st.metric("Layers", n_layers)

        if interpretation:
            st.markdown(
                f'<div style="margin-top:10px;padding:10px 14px;border-radius:6px;'
                f'background:#f0f9ff;border-left:3px solid #3b82f6;'
                f'font-size:12px;color:{Colors.text_secondary()};line-height:1.5;">'
                f"{interpretation}"
                "</div>",
                unsafe_allow_html=True,
            )

        # Scatter-style table
        layer_ent = correlation.get("layer_entanglement", {})
        layer_acc = correlation.get("layer_probe_accuracy", {})
        if layer_ent and layer_acc:
            common = sorted(set(layer_ent) & set(layer_acc), key=lambda x: int(x))
            if common:
                st.markdown(
                    f'<div style="margin-top:12px;font-size:11px;color:{Colors.text_tertiary()};'
                    f'margin-bottom:4px;">Layer-level data points</div>',
                    unsafe_allow_html=True,
                )
                import pandas as pd
                rows = [
                    {"Layer": f"L{l}",
                     "Entanglement": round(layer_ent[l], 3),
                     "Probe Accuracy": round(layer_acc[l], 3)}
                    for l in common
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # --- Citation note ---
    st.markdown(
        f'<div style="margin-top:16px;padding:8px 12px;border-radius:4px;'
        f'background:#f8f9fa;font-size:10px;color:{Colors.text_tertiary()};'
        f'line-height:1.5;">'
        "<b>Reference:</b> Madasu et al. (2024), "
        "<i>Quantifying and Enabling the Interpretability of CLIP-like Models</i>, "
        "arXiv:2409.06579. "
        "Entanglement and association scores follow their definitions. "
        "The probing–entanglement correlation is our extension."
        "</div>",
        unsafe_allow_html=True,
    )