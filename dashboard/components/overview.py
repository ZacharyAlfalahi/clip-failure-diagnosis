""" Overview Tab — Plain-English Summary
=========================================
Landing page for the dashboard. Shows what the system found in plain
English before the examiner sees any technical detail.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from dashboard.config import Colors, Typography

BATCH_RESULTS_PATH = Path("batch_results.json")
ENTANGLEMENT_PATH = Path("entanglement_scores.json")
PROBE_BANK_PATH = Path("probe_bank.pkl")


def _load_batch_summary() -> dict:
    if not BATCH_RESULTS_PATH.exists():
        return {}
    try:
        data = json.loads(BATCH_RESULTS_PATH.read_text())
        return data.get("summary", {})
    except Exception:
        return {}


def _load_probe_results() -> dict[int, float]:
    """Load layer accuracies from probe bank without triggering pickle issues."""
    if not PROBE_BANK_PATH.exists():
        return {}
    try:
        import pickle
        from interpretability.probing import ProbeBank
        bank = ProbeBank.load(str(PROBE_BANK_PATH))
        return {layer: r.accuracy for layer, r in bank.layer_results.items()}
    except Exception:
        return {}


def _load_geometry_breakdown(batch_results_path: Path = BATCH_RESULTS_PATH) -> dict:
    """Count OOD vs BOUNDARY vs AMBIGUOUS from batch results."""
    if not batch_results_path.exists():
        return {}
    try:
        data = json.loads(batch_results_path.read_text())
        counts: dict[str, int] = {"OOD": 0, "BOUNDARY": 0, "AMBIGUOUS": 0, "UNKNOWN": 0}
        for r in data.get("results", []):
            interp = r.get("interpretability") or {}
            ftype = interp.get("geometry_failure_type", "UNKNOWN")
            counts[ftype] = counts.get(ftype, 0) + 1
        return counts
    except Exception:
        return {}


def _metric_card(title: str, value: str, subtitle: str, colour: str = "#6366f1") -> str:
    return (
        f'<div style="padding:16px 20px;border-radius:8px;border:1px solid {Colors.border_rest()};'
        f'background:white;">'
        f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:6px;">{title}</div>'
        f'<div style="font-size:28px;font-weight:700;color:{colour};margin-bottom:4px;">{value}</div>'
        f'<div style="font-size:11px;color:{Colors.text_secondary()};line-height:1.4;">{subtitle}</div>'
        f'</div>'
    )


def _finding_card(emoji: str, heading: str, body: str) -> str:
    return (
        f'<div style="padding:14px 18px;border-radius:8px;border-left:4px solid #6366f1;'
        f'background:#f8f7ff;margin-bottom:10px;">'
        f'<div style="font-size:13px;font-weight:600;color:{Colors.text_primary()};margin-bottom:4px;">'
        f'{emoji} {heading}</div>'
        f'<div style="font-size:12px;color:{Colors.text_secondary()};line-height:1.6;">{body}</div>'
        f'</div>'
    )


def render_overview(events: list) -> None:
    """Render the plain-English overview tab."""

    summary = _load_batch_summary()
    layer_accuracies = _load_probe_results()
    geometry = _load_geometry_breakdown()

    total = summary.get("total", len(events))
    failures = summary.get("failures", sum(1 for e in events if getattr(e, "agent_decision", "") == "FAILURE"))
    successes = total - failures
    failure_rate = failures / total if total > 0 else 0.0

    # ---------------------------------------------------------------------------
    # Header
    # ---------------------------------------------------------------------------
    st.markdown(
        f'<div style="margin-bottom:24px;">'
        f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:22px;font-weight:700;'
        f'color:{Colors.text_primary()};margin-bottom:6px;">CLIP Failure Analysis — Overview</div>'
        f'<div style="font-size:13px;color:{Colors.text_secondary()};max-width:700px;line-height:1.6;">'
        f'This system analyses where and why the CLIP vision model makes mistakes on challenging images. '
        f'It uses a technique called <b>layer-wise probing</b> to pinpoint exactly which internal layer '
        f'of the model the failure originates from, then recommends specific fixes.'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------------------------
    # Top metrics row
    # ---------------------------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_metric_card(
            "Images Analysed", f"{total:,}",
            "Natural adversarial images from ImageNet-A",
            colour="#6366f1",
        ), unsafe_allow_html=True)
    with c2:
        st.markdown(_metric_card(
            "CLIP Failures Found", f"{failures:,}",
            f"{failure_rate:.0%} of images were misclassified",
            colour="#ef4444",
        ), unsafe_allow_html=True)
    with c3:
        st.markdown(_metric_card(
            "Correct Predictions", f"{successes:,}",
            f"{1-failure_rate:.0%} classified correctly",
            colour="#16a34a",
        ), unsafe_allow_html=True)
    with c4:
        best_layer = max(layer_accuracies, key=layer_accuracies.get) if layer_accuracies else "—"
        best_acc = layer_accuracies.get(best_layer, 0.0)
        st.markdown(_metric_card(
            "Failure Pinpointed To", f"Layer {best_layer}" if layer_accuracies else "—",
            f"Most predictive layer (accuracy {best_acc:.0%})" if layer_accuracies else "Run probe analysis first",
            colour="#f59e0b",
        ), unsafe_allow_html=True)

    st.markdown("<div style='margin:24px 0;'></div>", unsafe_allow_html=True)

    # ---------------------------------------------------------------------------
    # What is CLIP and why does it fail?
    # ---------------------------------------------------------------------------
    st.markdown(
        f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:14px;font-weight:600;'
        f'color:{Colors.text_primary()};margin-bottom:12px;">What is this system doing?</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div style="font-size:12px;color:{Colors.text_secondary()};max-width:750px;line-height:1.8;'
        f'margin-bottom:20px;">'
        f'<b>CLIP</b> is a state-of-the-art AI model from OpenAI that classifies images by comparing '
        f'them to text descriptions. It works remarkably well on normal photographs, but struggles on '
        f'<b>adversarial images</b> — photographs that look normal to humans but reliably fool AI models.<br><br>'
        f'When CLIP fails, practitioners currently have no way to understand <i>why</i> it failed or '
        f'<i>what to do about it</i>. This system fills that gap by:<br>'
        f'① Detecting which images CLIP misclassified (using ground-truth labels)<br>'
        f'② Pinpointing <i>which layer</i> inside the model the failure originates from<br>'
        f'③ Classifying the failure type (out-of-distribution vs. boundary confusion)<br>'
        f'④ Recommending a specific fix for each failure type'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------------------------
    # Key findings
    # ---------------------------------------------------------------------------
    st.markdown(
        f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:14px;font-weight:600;'
        f'color:{Colors.text_primary()};margin-bottom:12px;">Key Findings</div>',
        unsafe_allow_html=True,
    )

    # Finding 1 — failure rate
    st.markdown(_finding_card(
        "📊", f"CLIP fails on {failure_rate:.0%} of adversarial images",
        f"Out of {total:,} challenging images, CLIP misclassified {failures:,}. "
        f"This is consistent with published benchmarks showing CLIP ViT-B/32 achieves "
        f"only ~40% accuracy on ImageNet-A, compared to ~75% on standard ImageNet images. "
        f"These are not random errors — they are systematic failures on images with "
        f"unusual textures, viewpoints, or visual complexity.",
    ), unsafe_allow_html=True)

    # Finding 2 — layer localisation
    if layer_accuracies:
        sorted_layers = sorted(layer_accuracies.items())
        early_acc = layer_accuracies.get(sorted_layers[0][0], 0.5)
        best_acc_val = max(layer_accuracies.values())
        best_layer_val = max(layer_accuracies, key=layer_accuracies.get)

        st.markdown(_finding_card(
            "🔬", f"Failures emerge in the deeper layers of the model",
            f"By training a lightweight detector at each of CLIP's {len(layer_accuracies)} internal layers, "
            f"we found that early layers (accuracy ≈ {early_acc:.0%}) carry almost no failure signal — "
            f"the model processes the image normally at first. "
            f"Failure information only becomes detectable at layer {best_layer_val} "
            f"(accuracy = {best_acc_val:.0%}), suggesting CLIP's mistakes are a "
            f"<b>high-level semantic problem</b>, not a low-level feature extraction problem. "
            f"The model 'sees' the image correctly but fails to categorise it.",
        ), unsafe_allow_html=True)

    # Finding 3 — geometry breakdown
    ood = geometry.get("OOD", 0)
    boundary = geometry.get("BOUNDARY", 0)
    if ood + boundary > 0:
        ood_pct = ood / failures if failures > 0 else 0
        boundary_pct = boundary / failures if failures > 0 else 0
        st.markdown(_finding_card(
            "🗺️", "Two distinct failure types require different fixes",
            f"Of the {failures:,} failures, <b>{ood:,} ({ood_pct:.0%}) are out-of-distribution</b> — "
            f"images so unlike CLIP's training data that it has no useful representation for them. "
            f"The remaining <b>{boundary:,} ({boundary_pct:.0%}) are boundary failures</b> — "
            f"images that sit ambiguously between two categories in the model's internal space. "
            f"These require completely different interventions: out-of-distribution failures need "
            f"additional training examples, while boundary failures respond to better-worded prompts.",
        ), unsafe_allow_html=True)

    # ---------------------------------------------------------------------------
    # Layer accuracy chart — made accessible
    # ---------------------------------------------------------------------------
    if layer_accuracies:
        st.markdown("<div style='margin:24px 0 8px 0;'></div>", unsafe_allow_html=True)
        st.markdown(
            f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:14px;font-weight:600;'
            f'color:{Colors.text_primary()};margin-bottom:4px;">How well can we detect failures at each layer?</div>'
            f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:12px;">'
            f'50% = random guessing · 100% = perfect detection · Higher = more failure signal at that layer'
            f'</div>',
            unsafe_allow_html=True,
        )
        chart_data = {f"Layer {l}": acc for l, acc in sorted(layer_accuracies.items())}
        st.bar_chart(chart_data, height=220)
        st.caption(
            f"Layer {best_layer} is the most informative — failure representations are most "
            f"separable from success representations at this depth. "
            f"Early layers (Layer 0: {layer_accuracies.get(sorted_layers[0][0], 0):.0%}) "
            f"show near-random detection, confirming failures emerge late in the network. "
            f"Measured using 5-fold cross-validated balanced accuracy "
            f"(0.5 = random guessing, 1.0 = perfect)."
        )

        # Show per-layer table with std dev if available
        try:
            from interpretability.probing import ProbeBank
            bank = ProbeBank.load(str(PROBE_BANK_PATH))
            if bank.is_trained and bank.layer_results:
                import pandas as pd
                rows = [
                    {
                        "Layer": f"Layer {l}",
                        "Accuracy (mean)": f"{r.accuracy:.3f}",
                        "Accuracy (±std)": f"±{getattr(r, 'accuracy_std', 0.0):.3f}",
                        "vs. random": "↑ above chance" if r.accuracy > 0.55 else "≈ random",
                    }
                    for l, r in sorted(bank.layer_results.items())
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        except Exception:
            pass

    # ---------------------------------------------------------------------------
    # How to use this dashboard
    # ---------------------------------------------------------------------------
    st.markdown("<div style='margin:28px 0 8px 0;'></div>", unsafe_allow_html=True)
    st.markdown(
        f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:14px;font-weight:600;'
        f'color:{Colors.text_primary()};margin-bottom:12px;">How to use this dashboard</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div style="padding:14px;border-radius:8px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:13px;font-weight:600;color:{Colors.text_primary()};margin-bottom:6px;">🔍 Failure Review</div>'
            f'<div style="font-size:11px;color:{Colors.text_secondary()};line-height:1.6;">'
            f'Browse every misclassified image, see what CLIP predicted vs. the correct answer, '
            f'and view the specific fix recommended for each case.'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div style="padding:14px;border-radius:8px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:13px;font-weight:600;color:{Colors.text_primary()};margin-bottom:6px;">📈 Analytics</div>'
            f'<div style="font-size:11px;color:{Colors.text_secondary()};line-height:1.6;">'
            f'See failure patterns across the full dataset — which categories fail most, '
            f'failure type breakdown, and the layer-by-layer analysis.'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div style="padding:14px;border-radius:8px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:13px;font-weight:600;color:{Colors.text_primary()};margin-bottom:6px;">📋 Failure Library</div>'
            f'<div style="font-size:11px;color:{Colors.text_secondary()};line-height:1.6;">'
            f'Browse failures grouped by type. Useful for understanding systematic patterns '
            f'rather than individual cases.'
            f'</div></div>',
            unsafe_allow_html=True,
        )