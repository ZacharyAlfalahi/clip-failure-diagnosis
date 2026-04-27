"""Entanglement Analysis. Probing-Entanglement Correlation Visualisation.

Replaces flat per-layer bar charts with a scatter plot showing the
relationship between cross-layer similarity and probe accuracy.
This is the actual finding: more redundant layers → weaker failure signal.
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


def render_entanglement_panel() -> None:
    st.markdown(
        f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:13px;'
        f'font-weight:600;color:{Colors.text_primary()};margin-bottom:4px;">'
        "Cross-Layer Similarity vs Probe Accuracy"
        "</div>"
        f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:16px;">'
        "Our extension of Madasu et al. (2024): more redundant layers produce weaker failure signal"
        "</div>",
        unsafe_allow_html=True,
    )

    data = _load_entanglement_results()
    if data is None:
        st.info("Entanglement scores not computed yet. Run: python -m interpretability.probing --batch batch_results.json")
        return

    correlation = data.get("probing_correlation")
    if correlation is None:
        st.info("Correlation data not available. Re-run probing with all 12 layers.")
        return

    pearson_r = correlation.get("pearson_r", 0.0)
    p_value = correlation.get("p_value", 1.0)
    n_layers = correlation.get("n_layers", 0)
    interpretation = correlation.get("interpretation", "")
    layer_sim = correlation.get("layer_entanglement", {})
    layer_acc = correlation.get("layer_probe_accuracy", {})

    # --- Key result metrics ---
    sig = p_value < 0.05
    r_color = "#16a34a" if sig else "#d97706"
    p_color = "#16a34a" if sig else "#d97706"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div style="padding:12px;border-radius:6px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-bottom:2px;">Pearson r</div>'
            f'<div style="font-size:22px;font-weight:700;color:{r_color};">{pearson_r:.3f}</div>'
            f'</div>', unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div style="padding:12px;border-radius:6px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-bottom:2px;">p-value</div>'
            f'<div style="font-size:22px;font-weight:700;color:{p_color};">{p_value:.3f}</div>'
            f'<div style="font-size:10px;color:{p_color};">{"significant" if sig else "not sig."}</div>'
            f'</div>', unsafe_allow_html=True,
        )
    with c3:
        spearman = correlation.get("spearman_r", 0.0)
        st.markdown(
            f'<div style="padding:12px;border-radius:6px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-bottom:2px;">Spearman r</div>'
            f'<div style="font-size:22px;font-weight:700;color:{Colors.text_primary()};">{spearman:.3f}</div>'
            f'</div>', unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div style="padding:12px;border-radius:6px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:10px;color:{Colors.text_tertiary()};margin-bottom:2px;">n layers</div>'
            f'<div style="font-size:22px;font-weight:700;color:{Colors.text_primary()};">{n_layers}</div>'
            f'</div>', unsafe_allow_html=True,
        )

    if interpretation:
        st.markdown(
            f'<div style="margin-top:12px;padding:10px 14px;border-radius:6px;'
            f'background:#f0f9ff;border-left:3px solid #3b82f6;'
            f'font-size:12px;color:{Colors.text_secondary()};line-height:1.5;">'
            f"{interpretation}</div>",
            unsafe_allow_html=True,
        )

    # --- Scatter plot: cross-layer similarity vs probe accuracy ---
    if layer_sim and layer_acc:
        common = sorted(set(layer_sim) & set(layer_acc), key=lambda x: int(x))
        if common:
            try:
                import pandas as pd
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                import numpy as np

                sims = [float(layer_sim[l]) for l in common]
                accs = [float(layer_acc[l]) for l in common]
                labels = [f"L{l}" for l in common]

                fig, ax = plt.subplots(figsize=(7, 4))
                fig.patch.set_facecolor("#ffffff")
                ax.set_facecolor("#f9fafb")

                # Scatter points
                sc = ax.scatter(sims, accs, c=accs, cmap="Blues",
                                s=120, zorder=3, edgecolors="#1F4E79", linewidths=0.8)

                # Label each point
                for x, y, lbl in zip(sims, accs, labels):
                    ax.annotate(lbl, (x, y), textcoords="offset points",
                                xytext=(6, 4), fontsize=8, color="#374151")

                # Trend line
                if len(sims) >= 3:
                    m, b = np.polyfit(sims, accs, 1)
                    x_line = np.linspace(min(sims), max(sims), 100)
                    ax.plot(x_line, m * x_line + b, color="#ef4444",
                            linewidth=1.5, linestyle="--", alpha=0.7, label=f"r = {pearson_r:.2f}")
                    ax.legend(fontsize=9, framealpha=0.8)

                ax.set_xlabel("Cross-layer similarity (higher = more redundant)", fontsize=10, color="#374151")
                ax.set_ylabel("Probe balanced accuracy", fontsize=10, color="#374151")
                ax.set_title("More redundant layers → weaker failure signal",
                             fontsize=11, color="#1F4E79", fontweight="bold", pad=10)
                ax.tick_params(colors="#6b7280", labelsize=8)
                ax.spines[["top", "right"]].set_visible(False)
                ax.spines[["left", "bottom"]].set_color("#e5e7eb")
                ax.grid(True, alpha=0.3, color="#e5e7eb")

                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            except Exception as e:
                # Fallback: table if matplotlib fails
                st.caption("Scatter plot unavailable. showing table")
                import pandas as pd
                rows = [
                    {"Layer": f"L{l}",
                     "Cross-layer similarity": round(float(layer_sim[l]), 3),
                     "Probe accuracy": round(float(layer_acc[l]), 3)}
                    for l in common
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # --- Citation ---
    st.markdown(
        f'<div style="margin-top:16px;padding:8px 12px;border-radius:4px;'
        f'background:#f8f9fa;font-size:10px;color:{Colors.text_tertiary()};line-height:1.5;">'
        "<b>Reference:</b> Madasu et al. (2024), "
        "<i>Quantifying and Enabling the Interpretability of CLIP-like Models</i>, "
        "arXiv:2409.06579. Cross-layer similarity is our proxy for head entanglement "
        "within the SentenceTransformer API constraints."
        "</div>",
        unsafe_allow_html=True,
    )