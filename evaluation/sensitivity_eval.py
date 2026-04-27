"""Threshold Sensitivity Analysis
==================================
The OOD threshold (0.50) and BOUNDARY purity threshold (0.30 → purity < 0.70)
are design choices, not derived quantities. This script sweeps the OOD
distance threshold from 0.3 to 0.7 and shows how the OOD / BOUNDARY /
AMBIGUOUS split changes — demonstrating understanding of the system's
sensitivity to design decisions.

Key insight: the geometry signals (mean_neighbour_distance, neighbourhood_purity)
are already stored per-failure in batch_results.json, so we can re-classify
every failure under any threshold combination without re-running CLIP.

Also sweeps the BOUNDARY purity threshold from 0.1 to 0.5 (holding OOD fixed)
to show its independent effect.

Usage:
    python -m evaluation.sensitivity_eval
    python -m evaluation.sensitivity_eval --batch batch_results.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


# Data loading

def _load_batch(path: str) -> list[dict]:
    if not os.path.exists(path):
        print(f"'{path}' not found. Run the pipeline first.")
        return []
    with open(path) as f:
        return json.load(f).get("results", [])


def _extract_failure_geometry(records: list[dict]) -> list[dict]:
    """Extract geometry signals from failure records.

    Returns list of dicts with mean_distance, neighbourhood_purity, n_distinct.
    Only records with interpretability data are included.
    """
    geom = []
    for rec in records:
        if not rec.get("is_failure_candidate"):
            continue
        interp = rec.get("interpretability") or {}
        mean_dist = interp.get("mean_neighbour_distance")
        purity = interp.get("neighbourhood_purity")
        top_labels = interp.get("top_neighbour_labels", [])
        if mean_dist is None or purity is None:
            continue
        # Infer n_distinct from stored top_neighbour_labels length and purity
        # (purity < 1.0 implies multiple labels, len(top_labels) approximates n_distinct)
        n_distinct = len(top_labels) if top_labels else (2 if purity < 1.0 else 1)
        geom.append({
            "mean_distance": float(mean_dist),
            "purity": float(purity),
            "n_distinct": n_distinct,
        })
    return geom


# Re-classification under arbitrary thresholds

def reclassify(
    geom: list[dict],
    ood_threshold: float,
    boundary_purity_threshold: float,
) -> dict[str, int]:
    """Re-apply OOD/BOUNDARY/AMBIGUOUS classification with given thresholds.

    boundary_purity_threshold: the BOUNDARY_DISTANCE_THRESHOLD parameter
    (neighbourhood_purity < 1 - boundary_purity_threshold triggers BOUNDARY).
    """
    counts = {"OOD": 0, "BOUNDARY": 0, "AMBIGUOUS": 0}
    purity_cutoff = 1.0 - boundary_purity_threshold
    for g in geom:
        if g["mean_distance"] > ood_threshold:
            counts["OOD"] += 1
        elif g["purity"] < purity_cutoff and g["n_distinct"] > 1:
            counts["BOUNDARY"] += 1
        else:
            counts["AMBIGUOUS"] += 1
    return counts


# OOD threshold sweep

def ood_threshold_sweep(
    geom: list[dict],
    ood_range: np.ndarray,
    fixed_boundary: float = 0.30,
) -> list[dict]:
    """Sweep OOD threshold, holding BOUNDARY threshold fixed."""
    rows = []
    for ood_t in ood_range:
        counts = reclassify(geom, float(ood_t), fixed_boundary)
        n = len(geom)
        rows.append({
            "ood_threshold": round(float(ood_t), 3),
            "n_ood": counts["OOD"],
            "n_boundary": counts["BOUNDARY"],
            "n_ambiguous": counts["AMBIGUOUS"],
            "pct_ood": round(100 * counts["OOD"] / n, 1) if n else 0,
            "pct_boundary": round(100 * counts["BOUNDARY"] / n, 1) if n else 0,
            "pct_ambiguous": round(100 * counts["AMBIGUOUS"] / n, 1) if n else 0,
        })
    return rows


# BOUNDARY purity threshold sweep

def boundary_threshold_sweep(
    geom: list[dict],
    boundary_range: np.ndarray,
    fixed_ood: float = 0.50,
) -> list[dict]:
    """Sweep BOUNDARY purity threshold, holding OOD threshold fixed."""
    rows = []
    for bd_t in boundary_range:
        counts = reclassify(geom, fixed_ood, float(bd_t))
        n = len(geom)
        rows.append({
            "boundary_threshold": round(float(bd_t), 3),
            "purity_cutoff": round(1.0 - float(bd_t), 3),
            "n_ood": counts["OOD"],
            "n_boundary": counts["BOUNDARY"],
            "n_ambiguous": counts["AMBIGUOUS"],
            "pct_ood": round(100 * counts["OOD"] / n, 1) if n else 0,
            "pct_boundary": round(100 * counts["BOUNDARY"] / n, 1) if n else 0,
            "pct_ambiguous": round(100 * counts["AMBIGUOUS"] / n, 1) if n else 0,
        })
    return rows


# Results

def print_ood_sweep(rows: list[dict], current_threshold: float = 0.50, fixed_boundary: float = 0.30) -> None:
    print(f"\n=== OOD THRESHOLD SENSITIVITY (BOUNDARY threshold fixed at {fixed_boundary:.2f}) ===\n")
    print(f"{'OOD threshold':>15} {'% OOD':>8} {'% BOUNDARY':>12} {'% AMBIGUOUS':>13} {'n OOD':>7} {'n BOUNDARY':>11}")
    print("-" * 70)
    for r in rows:
        marker = " <- current" if abs(r["ood_threshold"] - current_threshold) < 0.001 else ""
        print(
            f"{r['ood_threshold']:>15.3f} "
            f"{r['pct_ood']:>7.1f}% "
            f"{r['pct_boundary']:>11.1f}% "
            f"{r['pct_ambiguous']:>12.1f}% "
            f"{r['n_ood']:>7} "
            f"{r['n_boundary']:>11}"
            f"{marker}"
        )


def print_boundary_sweep(rows: list[dict], current_threshold: float = 0.30, fixed_ood: float = 0.50) -> None:
    print(f"\n=== BOUNDARY PURITY THRESHOLD SENSITIVITY (OOD threshold fixed at {fixed_ood:.2f}) ===\n")
    print(f"{'BD threshold':>14} {'Purity cutoff':>14} {'% OOD':>8} {'% BOUNDARY':>12} {'% AMBIGUOUS':>13}")
    print("-" * 63)
    for r in rows:
        marker = " <- current" if abs(r["boundary_threshold"] - current_threshold) < 0.001 else ""
        print(
            f"{r['boundary_threshold']:>14.3f} "
            f"{r['purity_cutoff']:>14.3f} "
            f"{r['pct_ood']:>7.1f}% "
            f"{r['pct_boundary']:>11.1f}% "
            f"{r['pct_ambiguous']:>12.1f}%"
            f"{marker}"
        )


# Plots

def _plot_ood_sweep(rows: list[dict], output_dir: str, current_ood: float = 0.50, current_boundary: float = 0.30) -> str:
    import matplotlib.pyplot as plt

    thresholds = [r["ood_threshold"] for r in rows]
    pct_ood = [r["pct_ood"] for r in rows]
    pct_bd = [r["pct_boundary"] for r in rows]
    pct_amb = [r["pct_ambiguous"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, pct_ood, "o-", color="tomato", label="OOD %", linewidth=2, markersize=5)
    ax.plot(thresholds, pct_bd, "s-", color="steelblue", label="BOUNDARY %", linewidth=2, markersize=5)
    ax.plot(thresholds, pct_amb, "^--", color="goldenrod", label="AMBIGUOUS %", linewidth=1.5, markersize=4, alpha=0.8)

    ax.axvline(current_ood, color="gray", linestyle=":", linewidth=1.5, label=f"Current OOD threshold ({current_ood})")
    ax.set_xlabel("OOD Distance Threshold", fontsize=12)
    ax.set_ylabel("% of Failures", fontsize=12)
    ax.set_title(f"OOD / BOUNDARY Split Sensitivity to OOD Threshold\n(BOUNDARY purity threshold fixed at {current_boundary:.2f})", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim(-5, 105)
    ax.set_xticks(thresholds)
    ax.tick_params(axis="x", rotation=45)

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "sensitivity_ood_threshold.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
    return path


def _plot_boundary_sweep(rows: list[dict], output_dir: str, current_bd: float = 0.30, current_ood: float = 0.50) -> str:
    import matplotlib.pyplot as plt

    thresholds = [r["boundary_threshold"] for r in rows]
    pct_ood = [r["pct_ood"] for r in rows]
    pct_bd = [r["pct_boundary"] for r in rows]
    pct_amb = [r["pct_ambiguous"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, pct_ood, "o-", color="tomato", label="OOD %", linewidth=2, markersize=5)
    ax.plot(thresholds, pct_bd, "s-", color="steelblue", label="BOUNDARY %", linewidth=2, markersize=5)
    ax.plot(thresholds, pct_amb, "^--", color="goldenrod", label="AMBIGUOUS %", linewidth=1.5, markersize=4, alpha=0.8)

    ax.axvline(current_bd, color="gray", linestyle=":", linewidth=1.5, label=f"Current BOUNDARY threshold ({current_bd})")
    ax.set_xlabel("BOUNDARY Purity Threshold", fontsize=12)
    ax.set_ylabel("% of Failures", fontsize=12)
    ax.set_title(f"OOD / BOUNDARY Split Sensitivity to BOUNDARY Threshold\n(OOD distance threshold fixed at {current_ood:.2f})", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim(-5, 105)
    ax.set_xticks(thresholds)
    ax.tick_params(axis="x", rotation=45)

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "sensitivity_boundary_threshold.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
    return path


def _plot_2d_heatmap(
    geom: list[dict],
    ood_range: np.ndarray,
    boundary_range: np.ndarray,
    output_dir: str,
    current_ood: float = 0.50,
    current_bd: float = 0.30,
) -> str:
    """2D heatmap: OOD % as function of both thresholds simultaneously."""
    import matplotlib.pyplot as plt

    n = len(geom)
    if n == 0:
        return ""

    grid = np.zeros((len(ood_range), len(boundary_range)))
    for i, ood_t in enumerate(ood_range):
        for j, bd_t in enumerate(boundary_range):
            counts = reclassify(geom, float(ood_t), float(bd_t))
            grid[i, j] = 100 * counts["OOD"] / n

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(
        grid, aspect="auto", origin="lower",
        extent=[boundary_range[0], boundary_range[-1], ood_range[0], ood_range[-1]],
        cmap="RdYlBu_r", vmin=0, vmax=100,
    )
    plt.colorbar(im, ax=ax, label="% OOD failures")
    ax.set_xlabel("BOUNDARY Purity Threshold", fontsize=11)
    ax.set_ylabel("OOD Distance Threshold", fontsize=11)
    ax.set_title("OOD % as Function of Both Thresholds", fontsize=12)
    ax.plot(current_bd, current_ood, "w*", markersize=14, label=f"Current thresholds ({current_ood:.2f}, {current_bd:.2f})", markeredgecolor="black")
    ax.legend(fontsize=10)

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "sensitivity_2d_heatmap.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
    return path


# Save JSON

def _save_results(
    ood_rows: list[dict],
    boundary_rows: list[dict],
    output_dir: str,
    current_ood: float = 0.50,
    current_boundary: float = 0.30,
) -> None:
    out = {
        "current_ood_threshold":      current_ood,
        "current_boundary_threshold": current_boundary,
        "ood_sweep":      ood_rows,
        "boundary_sweep": boundary_rows,
    }
    os.makedirs(os.path.join(output_dir, "jsons"), exist_ok=True)
    path = os.path.join(output_dir, "jsons", "sensitivity_eval_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Results saved to '{path}'.")


# Entry point

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Threshold sensitivity analysis.")
    parser.add_argument("--batch", default="batch_results.json")
    parser.add_argument("--output-dir", default="evaluation_outputs")
    parser.add_argument(
        "--ood-steps", type=int, default=9,
        help="Number of OOD threshold steps from 0.3 to 0.7",
    )
    parser.add_argument(
        "--boundary-steps", type=int, default=9,
        help="Number of BOUNDARY threshold steps from 0.1 to 0.5",
    )
    args = parser.parse_args(argv)

    records = _load_batch(args.batch)
    if not records:
        print("No records to analyse.")
        return

    geom = _extract_failure_geometry(records)
    if not geom:
        print("No failure records with geometry data found.")
        return

    print(f"{len(geom)} failures with geometry signals.")

    # Read actual thresholds from config so the "current" marker is accurate
    try:
        import config as _cfg
        current_ood      = float(getattr(_cfg, "OOD_DISTANCE_THRESHOLD",      0.50))
        current_boundary = float(getattr(_cfg, "BOUNDARY_DISTANCE_THRESHOLD", 0.30))
    except ImportError:
        current_ood, current_boundary = 0.50, 0.30
    print(f"Current thresholds from config: OOD={current_ood}, BOUNDARY={current_boundary}")

    ood_range = np.linspace(0.30, 0.70, args.ood_steps)
    boundary_range = np.linspace(0.10, 0.50, args.boundary_steps)

    ood_rows = ood_threshold_sweep(geom, ood_range, fixed_boundary=current_boundary)
    print_ood_sweep(ood_rows, current_threshold=current_ood, fixed_boundary=current_boundary)

    boundary_rows = boundary_threshold_sweep(geom, boundary_range, fixed_ood=current_ood)
    print_boundary_sweep(boundary_rows, current_threshold=current_boundary, fixed_ood=current_ood)

    # Interpretation
    print()
    ood_at_min = next(r["pct_ood"] for r in ood_rows if abs(r["ood_threshold"] - 0.30) < 0.01)
    ood_at_max = next(r["pct_ood"] for r in ood_rows if abs(r["ood_threshold"] - 0.70) < 0.01)
    print(
        f"OOD % range across sweep: {min(r['pct_ood'] for r in ood_rows):.1f}% — "
        f"{max(r['pct_ood'] for r in ood_rows):.1f}% "
        f"(at threshold 0.30: {ood_at_min:.1f}%, at 0.70: {ood_at_max:.1f}%)"
    )
    sensitivity = abs(ood_at_max - ood_at_min)
    if sensitivity > 30:
        print("  → HIGH sensitivity: the OOD/BOUNDARY split changes substantially across the range.")
        print("    Threshold choice significantly affects downstream remediation recommendations.")
    elif sensitivity > 10:
        print("  → MODERATE sensitivity: threshold choice has meaningful but not extreme effect.")
    else:
        print("  → LOW sensitivity: OOD/BOUNDARY split is stable across threshold range.")

    try:
        _plot_ood_sweep(ood_rows, args.output_dir, current_ood=current_ood, current_boundary=current_boundary)
        _plot_boundary_sweep(boundary_rows, args.output_dir, current_bd=current_boundary, current_ood=current_ood)
        _plot_2d_heatmap(geom, ood_range, boundary_range, args.output_dir,
                         current_ood=current_ood, current_bd=current_boundary)
    except ImportError:
        print("matplotlib not available — skipping plots.")

    _save_results(ood_rows, boundary_rows, args.output_dir,
                  current_ood=current_ood, current_boundary=current_boundary)


if __name__ == "__main__":
    main()
