"""Overview Tab: landing page for the dashboard."""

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
    try:
        if ENTANGLEMENT_PATH.exists():
            data = json.loads(ENTANGLEMENT_PATH.read_text())
            corr = data.get("probing_correlation", {})
            accs = corr.get("layer_probe_accuracy", {})
            if accs:
                return {int(k): float(v) for k, v in accs.items()}
        if PROBE_BANK_PATH.exists():
            from interpretability.probing import ProbeBank
            bank = ProbeBank.load(str(PROBE_BANK_PATH))
            return {layer: r.accuracy for layer, r in bank.layer_results.items()}
    except Exception:
        pass
    return {}


def _load_geometry_breakdown() -> dict:
    if not BATCH_RESULTS_PATH.exists():
        return {}
    try:
        data = json.loads(BATCH_RESULTS_PATH.read_text())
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
        f'<div style="padding:16px 20px;border-radius:8px;border:1px solid {Colors.border_rest()};background:white;">'
        f'<div style="font-size:11px;color:{Colors.text_tertiary()};margin-bottom:6px;">{title}</div>'
        f'<div style="font-size:28px;font-weight:700;color:{colour};margin-bottom:4px;">{value}</div>'
        f'<div style="font-size:11px;color:{Colors.text_secondary()};line-height:1.4;">{subtitle}</div>'
        f'</div>'
    )


def render_overview(events: list) -> None:
    summary = _load_batch_summary()
    layer_accuracies = _load_probe_results()
    geometry = _load_geometry_breakdown()

    total = summary.get("total", len(events))
    failures = summary.get("failures", 0)
    successes = total - failures
    failure_rate = failures / total if total > 0 else 0.0

    ood = geometry.get("OOD", 0)
    boundary = geometry.get("BOUNDARY", 0)
    best_layer = max(layer_accuracies, key=layer_accuracies.get) if layer_accuracies else None

    # Header
    st.markdown(
        f'<div style="margin-bottom:24px;">'
        f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:22px;font-weight:700;'
        f'color:{Colors.text_primary()};margin-bottom:6px;">CLIP Failure Analysis</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Top metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_metric_card(
            "Images Analysed", f"{total:,}",
            "Natural adversarial images from ImageNet-A",
            colour="#6366f1",
        ), unsafe_allow_html=True)
    with c2:
        st.markdown(_metric_card(
            "CLIP Failures", f"{failures:,}",
            f"{failure_rate:.0%} of images were misclassified",
            colour="#ef4444",
        ), unsafe_allow_html=True)
    with c3:
        st.markdown(_metric_card(
            "OOD vs Boundary",
            f"{ood} vs {boundary}",
            "OOD failures vs boundary failures",
            colour="#f59e0b",
        ), unsafe_allow_html=True)
    with c4:
        layer_str = f"Layer {best_layer}" if best_layer is not None else "—"
        acc_str = f"Probe accuracy {layer_accuracies[best_layer]:.0%}" if best_layer is not None else "Run probing first"
        st.markdown(_metric_card(
            "Strongest Failure Signal",
            layer_str,
            acc_str,
            colour="#16a34a",
        ), unsafe_allow_html=True)

    st.markdown("<div style='margin:24px 0;'></div>", unsafe_allow_html=True)

    # How to use
    st.markdown(
        f'<div style="font-family:{Typography.HEADING_FAMILY};font-size:14px;font-weight:600;'
        f'color:{Colors.text_primary()};margin-bottom:10px;">How to use this dashboard</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div style="font-size:12px;color:{Colors.text_secondary()};max-width:750px;line-height:1.7;margin-bottom:20px;">'
        f'CLIP misclassified <b>{failures:,} of {total:,} images</b> in this run. '
        f'For each failure, the system identifies which internal layer the failure originates from '
        f'and whether it is an <b>OOD</b> failure (image is unlike the training data) or a '
        f'<b>BOUNDARY</b> failure (image sits between two similar categories). '
        f'Each failure gets a specific, prioritised fix.'
        f'</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div style="padding:14px;border-radius:8px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:13px;font-weight:600;color:{Colors.text_primary()};margin-bottom:6px;">Failure Review</div>'
            f'<div style="font-size:11px;color:{Colors.text_secondary()};line-height:1.6;">'
            f'Browse every misclassified image. See the failure type, which layer it originates from, '
            f'and the recommended fix. Accept or reject the system diagnosis.'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div style="padding:14px;border-radius:8px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:13px;font-weight:600;color:{Colors.text_primary()};margin-bottom:6px;">Failure Library</div>'
            f'<div style="font-size:11px;color:{Colors.text_secondary()};line-height:1.6;">'
            f'Failures grouped by type with full causal summaries. '
            f'Useful for spotting systematic patterns across many images at once.'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div style="padding:14px;border-radius:8px;border:1px solid {Colors.border_rest()};">'
            f'<div style="font-size:13px;font-weight:600;color:{Colors.text_primary()};margin-bottom:6px;">Analytics</div>'
            f'<div style="font-size:11px;color:{Colors.text_secondary()};line-height:1.6;">'
            f'Failure mode breakdown, geometry split, layer distribution, '
            f'agentic routing summary, and severity statistics across all {total:,} images.'
            f'</div></div>',
            unsafe_allow_html=True,
        )