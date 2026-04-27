"""Probe Quality Evaluation
==========================
1. Layer accuracy curve with 5-fold CV error bars (from probe_bank.pkl)
2. Random Gaussian baseline — trains identical probes on random noise to
   confirm ~0.50 accuracy everywhere, proving real probes learn from CLIP
   activations not from the label distribution alone.
3. Failure-layer distribution stratified by geometry type (OOD vs BOUNDARY) —
   tests whether OOD failures surface at earlier layers than BOUNDARY failures.

Usage:
    python -m evaluation.probe_eval
    python -m evaluation.probe_eval --probe-bank probe_bank.pkl --batch batch_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np


# Helpers

def _load_probe_bank(path: str) -> dict:
    if not os.path.exists(path):
        print(f"Probe bank not found at '{path}'. Run the pipeline first.")
        sys.exit(1)
    with open(path, "rb") as f:
        return pickle.load(f)


def _load_batch(path: str) -> list[dict]:
    if not os.path.exists(path):
        print(f"batch_results.json not found at '{path}'.")
        return []
    with open(path) as f:
        return json.load(f).get("results", [])


# 1. Random Gaussian baseline

def compute_random_baseline(
    layer_results: dict,
    clip_hidden_dim: int = 768,
    seed: int = 42,
) -> dict[int, tuple[float, float]]:
    """Train identical probe pipelines on random Gaussian inputs.

    Uses the same balanced n_samples as the real probes so the comparison
    is apples-to-apples. Expected output: ~0.50 balanced accuracy at every
    layer, confirming that real probe accuracy comes from CLIP signal not
    from the label imbalance or probe capacity.

    Returns dict of {layer: (mean_acc, std_acc)}.
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    baseline: dict[int, tuple[float, float]] = {}

    for layer, r in sorted(layer_results.items()):
        n = r["n_train"] + r["n_test"]
        if n < 10:
            continue

        X_rand = rng.standard_normal((n, clip_hidden_dim)).astype(np.float32)
        y_rand = np.zeros(n, dtype=int)
        y_rand[: n // 2] = 1
        rng.shuffle(y_rand)

        n_pca = max(1, min(50, n // 5 - 1, clip_hidden_dim))
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_pca, random_state=42)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42, C=0.01)),
        ])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(
            pipe, X_rand, y_rand, cv=cv,
            scoring="balanced_accuracy", n_jobs=-1,
        )
        baseline[layer] = (float(np.mean(scores)), float(np.std(scores)))

    return baseline


# 2. Failure-layer distribution by geometry type

def failure_layers_by_type(
    records: list[dict],
) -> tuple[list[int], list[int], list[int]]:
    """Return lists of failure_layer values split by OOD / BOUNDARY / AMBIGUOUS."""
    ood, boundary, ambiguous = [], [], []
    for rec in records:
        if not rec.get("is_failure_candidate"):
            continue
        interp = rec.get("interpretability") or {}
        layer = interp.get("failure_layer")
        if layer is None:
            continue
        ft = interp.get("geometry_failure_type", "UNKNOWN")
        if ft == "OOD":
            ood.append(layer)
        elif ft == "BOUNDARY":
            boundary.append(layer)
        elif ft == "AMBIGUOUS":
            ambiguous.append(layer)
    return ood, boundary, ambiguous


# 3. Results

def print_summary(
    layer_results: dict,
    baseline: dict[int, tuple[float, float]],
    ood_layers: list[int],
    boundary_layers: list[int],
) -> None:
    print("\n=== PROBE QUALITY EVALUATION ===\n")
    print(
        f"{'Layer':>6}  {'Probe Acc':>10}  {'±Std':>7}  "
        f"{'Baseline Acc':>13}  {'±Std':>7}  {'Δ above baseline':>17}"
    )
    print("-" * 72)
    for layer in sorted(layer_results.keys()):
        r = layer_results[layer]
        bl_acc, bl_std = baseline.get(layer, (0.5, 0.0))
        delta = r["accuracy"] - bl_acc
        print(
            f"{layer:>6}  {r['accuracy']:>10.3f}  {r.get('accuracy_std', 0.0):>7.3f}  "
            f"{bl_acc:>13.3f}  {bl_std:>7.3f}  {delta:>+17.3f}"
        )

    print()
    for name, layers in [("OOD", ood_layers), ("BOUNDARY", boundary_layers)]:
        if layers:
            print(
                f"{name:>12} failures (n={len(layers):4d}): "
                f"mean failure_layer = {np.mean(layers):.2f} ± {np.std(layers):.2f}  "
                f"  median = {np.median(layers):.1f}"
            )
        else:
            print(f"{name:>12} failures: no localized failure_layer")

    if ood_layers and boundary_layers:
        try:
            from scipy import stats
            stat, pval = stats.mannwhitneyu(ood_layers, boundary_layers, alternative="two-sided")
            print(f"\nMann-Whitney U (OOD vs BOUNDARY failure_layer): U={stat:.1f}, p={pval:.4f}")
            if pval < 0.05:
                if np.mean(ood_layers) < np.mean(boundary_layers):
                    print("  → OOD failures localise to EARLIER layers (supports low-level OOD hypothesis)")
                else:
                    print("  → BOUNDARY failures localise to EARLIER layers")
            else:
                print("  → No statistically significant difference (p≥0.05)")
        except ImportError:
            pass


# 4. Plots

def _plot_accuracy_curve(
    layer_results: dict,
    baseline: dict[int, tuple[float, float]],
    output_dir: str,
) -> str:
    import matplotlib.pyplot as plt

    layers = sorted(layer_results.keys())
    accs = [layer_results[l]["accuracy"] for l in layers]
    stds = [layer_results[l].get("accuracy_std", 0.0) for l in layers]
    bl_accs = [baseline.get(l, (0.5, 0.0))[0] for l in layers]
    bl_stds = [baseline.get(l, (0.5, 0.0))[1] for l in layers]

    fig, ax = plt.subplots(figsize=(10, 5))
    if not layers:
        ax.text(0.5, 0.5, "No probe data available\n(probe_bank.pkl is empty)",
                ha="center", va="center", transform=ax.transAxes, fontsize=13, color="gray")
        ax.set_title("Layer-wise Probe Accuracy vs. Random Gaussian Baseline", fontsize=13)
        os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
        path = os.path.join(output_dir, "plots", "probe_accuracy_curve.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        return path
    ax.errorbar(
        layers, accs, yerr=stds,
        fmt="o-", color="steelblue", capsize=4,
        label="Probe (CLIP activations)", linewidth=2, markersize=6,
    )
    ax.errorbar(
        layers, bl_accs, yerr=bl_stds,
        fmt="s--", color="tomato", capsize=4,
        label="Baseline (random Gaussian)", linewidth=1.5, markersize=5, alpha=0.85,
    )
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Chance (0.50)")
    ax.axhline(0.6, color="seagreen", linestyle=":", linewidth=1, alpha=0.6,
               label="Detection threshold (0.60)")
    ax.set_xlabel("CLIP ViT Layer", fontsize=12)
    ax.set_ylabel("Balanced Accuracy (5-fold CV)", fontsize=12)
    ax.set_title("Layer-wise Probe Accuracy vs. Random Gaussian Baseline", fontsize=13)
    ax.set_xticks(layers)
    ax.legend(fontsize=10)
    ax.set_ylim(0.3, 1.05)
    ax.grid(axis="y", alpha=0.3)

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "probe_accuracy_curve.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
    return path


def _plot_failure_layer_distribution(
    ood_layers: list[int],
    boundary_layers: list[int],
    max_layer: int,
    output_dir: str,
) -> str:
    import matplotlib.pyplot as plt

    layer_range = list(range(max_layer + 1))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Histogram
    ax = axes[0]
    bins = [x - 0.5 for x in range(max_layer + 2)]
    for layers, color, label in [
        (ood_layers, "tomato", f"OOD (n={len(ood_layers)})"),
        (boundary_layers, "steelblue", f"BOUNDARY (n={len(boundary_layers)})"),
    ]:
        if layers:
            ax.hist(layers, bins=bins, alpha=0.7, color=color, label=label, density=True)
    ax.set_xlabel("Failure Layer", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Failure Layer Distribution by Geometry Type", fontsize=12)
    ax.set_xticks(layer_range)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Cumulative
    ax2 = axes[1]
    for layers, color, label in [
        (ood_layers, "tomato", "OOD"),
        (boundary_layers, "steelblue", "BOUNDARY"),
    ]:
        if layers:
            cumulative = [
                sum(1 for l in layers if l <= cutoff) / len(layers)
                for cutoff in layer_range
            ]
            ax2.plot(layer_range, cumulative, "o-", color=color, label=label, linewidth=2, markersize=5)
    ax2.set_xlabel("Layer cutoff", fontsize=11)
    ax2.set_ylabel("Fraction with failure_layer ≤ cutoff", fontsize=11)
    ax2.set_title("Cumulative Failure Layer Distribution (OOD vs BOUNDARY)", fontsize=12)
    ax2.set_xticks(layer_range)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "failure_layer_by_type.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
    return path


# 5. Save JSON results

def _save_results(
    layer_results: dict,
    baseline: dict[int, tuple[float, float]],
    ood_layers: list[int],
    boundary_layers: list[int],
    ambiguous_layers: list[int],
    output_dir: str,
) -> None:
    def _stats(layers):
        if not layers:
            return {"n": 0, "mean": None, "std": None, "median": None}
        return {
            "n": len(layers),
            "mean": round(float(np.mean(layers)), 3),
            "std": round(float(np.std(layers)), 3),
            "median": float(np.median(layers)),
        }

    out = {
        "layer_results": {
            str(k): {
                "accuracy": v["accuracy"],
                "accuracy_std": v.get("accuracy_std", 0.0),
                "n_train": v["n_train"],
                "n_test": v["n_test"],
            }
            for k, v in layer_results.items()
        },
        "random_baseline": {
            str(k): {"accuracy": round(acc, 4), "std": round(std, 4)}
            for k, (acc, std) in baseline.items()
        },
        "failure_layer_by_type": {
            "OOD": _stats(ood_layers),
            "BOUNDARY": _stats(boundary_layers),
            "AMBIGUOUS": _stats(ambiguous_layers),
        },
    }
    os.makedirs(os.path.join(output_dir, "jsons"), exist_ok=True)
    path = os.path.join(output_dir, "jsons", "probe_eval_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Results saved to '{path}'.")


# Entry point

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Probe quality evaluation.")
    parser.add_argument("--probe-bank", default="probe_bank.pkl")
    parser.add_argument("--batch", default="batch_results.json")
    parser.add_argument("--output-dir", default="evaluation_outputs")
    parser.add_argument(
        "--hidden-dim", type=int, default=768,
        help="CLIP hidden dimension (768 for clip-ViT-B-32)",
    )
    args = parser.parse_args(argv)

    raw = _load_probe_bank(args.probe_bank)
    layer_results: dict = raw["layer_results"]  # int-keyed dict of plain dicts

    print(f"Loaded {len(layer_results)} layer probes from '{args.probe_bank}'.")

    print("Computing random Gaussian baseline...")
    baseline = compute_random_baseline(layer_results, clip_hidden_dim=args.hidden_dim)

    records = _load_batch(args.batch)
    ood_layers, boundary_layers, ambiguous_layers = failure_layers_by_type(records)

    print_summary(layer_results, baseline, ood_layers, boundary_layers)

    max_layer = max(layer_results.keys()) if layer_results else 11

    try:
        _plot_accuracy_curve(layer_results, baseline, args.output_dir)
        if ood_layers or boundary_layers:
            _plot_failure_layer_distribution(ood_layers, boundary_layers, max_layer, args.output_dir)
    except ImportError:
        print("matplotlib not available — skipping plots.")

    _save_results(layer_results, baseline, ood_layers, boundary_layers, ambiguous_layers, args.output_dir)


if __name__ == "__main__":
    main()
