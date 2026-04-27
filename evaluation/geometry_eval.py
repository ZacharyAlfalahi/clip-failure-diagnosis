"""Geometry Evaluation
======================
Validates that OOD and BOUNDARY are meaningfully different categories by
comparing their signal profiles across three dimensions:

  1. Signal-profile table — mean ± std of neighbourhood purity, mean
     neighbour distance, and CLIP confidence per geometry type. If OOD and
     BOUNDARY have overlapping distributions across all three signals, the
     distinction is doing no useful work.

  2. Class distribution by failure type — which ImageNet-A classes concentrate
     in OOD vs BOUNDARY. Abstract/unusual classes should skew OOD; visually
     similar subcategories (dog breeds, bird species) should skew BOUNDARY.

Usage:
    python -m evaluation.geometry_eval
    python -m evaluation.geometry_eval --batch batch_results.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np


# Data loading

def _load_batch(path: str) -> list[dict]:
    if not os.path.exists(path):
        print(f"'{path}' not found. Run the pipeline first.")
        return []
    with open(path) as f:
        return json.load(f).get("results", [])


# 1. Signal profiles per geometry type

def compute_signal_profiles(records: list[dict]) -> dict[str, dict[str, list[float]]]:
    """Collect per-image signals grouped by geometry failure type.

    Returns dict of {geometry_type: {signal_name: [values]}}.
    Only processes failure records with interpretability data.
    """
    profiles: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for rec in records:
        if not rec.get("is_failure_candidate"):
            continue
        interp = rec.get("interpretability") or {}
        signals = rec.get("model_signals") or {}

        ft = interp.get("geometry_failure_type", "UNKNOWN")
        if ft in ("UNKNOWN", ""):
            continue

        # Geometry signals
        purity = interp.get("neighbourhood_purity")
        mean_dist = interp.get("mean_neighbour_distance")
        density = interp.get("local_density")

        # CLIP signals
        confidence = signals.get("clip_confidence")
        entropy = signals.get("clip_entropy")

        for name, val in [
            ("neighbourhood_purity", purity),
            ("mean_neighbour_distance", mean_dist),
            ("local_density", density),
            ("clip_confidence", confidence),
            ("clip_entropy", entropy),
        ]:
            if val is not None:
                profiles[ft][name].append(float(val))

    return dict(profiles)


def print_signal_profile_table(profiles: dict[str, dict[str, list[float]]]) -> None:
    signals = [
        "neighbourhood_purity",
        "mean_neighbour_distance",
        "local_density",
        "clip_confidence",
        "clip_entropy",
    ]
    types = ["OOD", "BOUNDARY", "AMBIGUOUS"]

    print("\n=== GEOMETRY SIGNAL PROFILES (failures only) ===\n")
    header_parts = [f"{'Signal':<30}"]
    for ft in types:
        n = len(profiles.get(ft, {}).get("neighbourhood_purity", []))
        header_parts.append(f"{ft} (n={n}):>22")
    # Build header
    col_w = 24
    header = f"{'Signal':<30}" + "".join(f"{ft + ' (n=' + str(len(profiles.get(ft, {}).get('neighbourhood_purity', []))) + ')':<{col_w}}" for ft in types)
    print(header)
    print("-" * (30 + col_w * len(types)))

    for sig in signals:
        row = f"{sig:<30}"
        for ft in types:
            vals = profiles.get(ft, {}).get(sig, [])
            if vals:
                row += f"  {np.mean(vals):.3f} ± {np.std(vals):.3f}  "
                # Pad to column width
                cell = f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"
                row_part = f"{cell:<{col_w - 2}}"
            else:
                row_part = f"{'—':<{col_w - 2}}"
            row = row  # already appending above
        # Rebuild row
        parts = [f"{sig:<30}"]
        for ft in types:
            vals = profiles.get(ft, {}).get(sig, [])
            if vals:
                cell = f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"
            else:
                cell = "—"
            parts.append(f"{cell:<{col_w}}")
        print("".join(parts))

    # Interpretation note
    print()
    ood_purity = profiles.get("OOD", {}).get("neighbourhood_purity", [])
    bd_purity = profiles.get("BOUNDARY", {}).get("neighbourhood_purity", [])
    ood_dist = profiles.get("OOD", {}).get("mean_neighbour_distance", [])
    bd_dist = profiles.get("BOUNDARY", {}).get("mean_neighbour_distance", [])
    ood_conf = profiles.get("OOD", {}).get("clip_confidence", [])
    bd_conf = profiles.get("BOUNDARY", {}).get("clip_confidence", [])

    findings = []
    if ood_dist and bd_dist and np.mean(ood_dist) > np.mean(bd_dist):
        findings.append(
            f"OOD has higher mean_neighbour_distance ({np.mean(ood_dist):.3f} vs {np.mean(bd_dist):.3f})"
        )
    if ood_purity and bd_purity and np.mean(ood_purity) > np.mean(bd_purity):
        findings.append(
            f"OOD has higher neighbourhood_purity ({np.mean(ood_purity):.3f} vs {np.mean(bd_purity):.3f}) "
            f"— unexpected; BOUNDARY should be more mixed"
        )
    elif ood_purity and bd_purity:
        findings.append(
            f"BOUNDARY has lower neighbourhood_purity ({np.mean(bd_purity):.3f} vs {np.mean(ood_purity):.3f})"
        )
    if ood_conf and bd_conf and np.mean(ood_conf) < np.mean(bd_conf):
        findings.append(
            f"OOD has lower CLIP confidence ({np.mean(ood_conf):.3f} vs {np.mean(bd_conf):.3f})"
        )

    if findings:
        print("Key findings:")
        for f in findings:
            print(f"  • {f}")
    else:
        print("  No clear signal separation detected between geometry types.")


# 2. Statistical separation test

def test_signal_separation(profiles: dict[str, dict[str, list[float]]]) -> dict:
    """Run Mann-Whitney U tests comparing OOD vs BOUNDARY for each signal."""
    results = {}
    signals = [
        "neighbourhood_purity",
        "mean_neighbour_distance",
        "clip_confidence",
        "clip_entropy",
    ]
    ood_data = profiles.get("OOD", {})
    bd_data = profiles.get("BOUNDARY", {})

    print("\n=== STATISTICAL SEPARATION: OOD vs BOUNDARY ===\n")
    print(f"{'Signal':<30} {'U-stat':>10} {'p-value':>10} {'Significant?':>14}")
    print("-" * 66)

    for sig in signals:
        ood_vals = ood_data.get(sig, [])
        bd_vals = bd_data.get(sig, [])
        if len(ood_vals) < 5 or len(bd_vals) < 5:
            print(f"{sig:<30} {'—':>10} {'—':>10} {'insufficient data':>14}")
            results[sig] = None
            continue
        try:
            from scipy import stats
            stat, pval = stats.mannwhitneyu(ood_vals, bd_vals, alternative="two-sided")
            sig_str = "yes (p<0.05)" if pval < 0.05 else "no"
            print(f"{sig:<30} {stat:>10.1f} {pval:>10.4f} {sig_str:>14}")
            results[sig] = {"U": float(stat), "p": float(pval), "significant": bool(pval < 0.05)}
        except ImportError:
            print(f"{sig:<30} {'scipy unavailable':>36}")
            results[sig] = None

    return results


# 3. Class distribution by failure type

def class_distribution_by_type(records: list[dict]) -> dict[str, Counter]:
    """Count failures per class, grouped by geometry type."""
    class_counts: dict[str, Counter] = defaultdict(Counter)

    for rec in records:
        if not rec.get("is_failure_candidate"):
            continue
        interp = rec.get("interpretability") or {}
        ft = interp.get("geometry_failure_type", "UNKNOWN")
        if ft in ("UNKNOWN", ""):
            continue

        # Ground-truth class from features.detected_objects (ImageNet-A: one entry = GT label)
        features = rec.get("features") or {}
        objects = features.get("detected_objects", [])
        gt_class = objects[0] if objects else _class_from_path(rec.get("image_path", ""))
        if gt_class:
            class_counts[ft][gt_class] += 1

    return dict(class_counts)


def _class_from_path(image_path: str) -> str:
    """Extract class label from path like images/n01440764/img.jpg → n01440764."""
    parts = image_path.replace("\\", "/").split("/")
    for i, part in enumerate(parts):
        if part.startswith("n") and len(part) == 9 and part[1:].isdigit():
            return part
    return ""


def print_class_distribution(class_counts: dict[str, Counter], top_n: int = 10) -> None:
    print(f"\n=== CLASS DISTRIBUTION BY FAILURE TYPE (top {top_n}) ===\n")
    for ft in ["OOD", "BOUNDARY", "AMBIGUOUS"]:
        counts = class_counts.get(ft)
        if not counts:
            continue
        total = sum(counts.values())
        print(f"  {ft} ({total} failures):")
        for cls, n in counts.most_common(top_n):
        #     bar = "█" * min(n, 20)
            print(f"    {cls:<25} {n:>4}")
        print()

    # Overlap analysis
    ood_classes = set(class_counts.get("OOD", {}).keys())
    bd_classes = set(class_counts.get("BOUNDARY", {}).keys())
    if ood_classes and bd_classes:
        overlap = ood_classes & bd_classes
        print(
            f"Classes appearing in both OOD and BOUNDARY: {len(overlap)} "
            f"({100 * len(overlap) / len(ood_classes | bd_classes):.1f}% of union)"
        )
        exclusively_ood = ood_classes - bd_classes
        exclusively_bd = bd_classes - ood_classes
        print(f"Exclusively OOD: {len(exclusively_ood)} classes")
        print(f"Exclusively BOUNDARY: {len(exclusively_bd)} classes")


# 4. Plots

def _plot_signal_profiles(
    profiles: dict[str, dict[str, list[float]]],
    output_dir: str,
) -> str:
    import matplotlib.pyplot as plt

    signals = [
        ("neighbourhood_purity", "Neighbourhood Purity"),
        ("mean_neighbour_distance", "Mean Neighbour Distance"),
        ("clip_confidence", "CLIP Confidence"),
        ("clip_entropy", "CLIP Entropy"),
    ]
    types = ["OOD", "BOUNDARY", "AMBIGUOUS"]
    colors = {"OOD": "tomato", "BOUNDARY": "steelblue", "AMBIGUOUS": "goldenrod"}

    fig, axes = plt.subplots(1, len(signals), figsize=(14, 4))
    for ax, (sig_key, sig_label) in zip(axes, signals):
        data = [profiles.get(ft, {}).get(sig_key, []) for ft in types]
        labels = [f"{ft}\n(n={len(d)})" for ft, d in zip(types, data)]
        data_nonempty = [(d, l, t) for d, l, t in zip(data, labels, types) if d]
        if not data_nonempty:
            ax.set_title(sig_label)
            continue
        bp = ax.boxplot(
            [d for d, _, _ in data_nonempty],
            labels=[l for _, l, _ in data_nonempty],
            patch_artist=True,
        )
        for patch, (_, _, ft) in zip(bp["boxes"], data_nonempty):
            patch.set_facecolor(colors.get(ft, "gray"))
            patch.set_alpha(0.7)
        ax.set_title(sig_label, fontsize=11)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Signal Distributions by Geometry Failure Type", fontsize=13, y=1.02)
    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "geometry_signal_profiles.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    return path


def _plot_class_distribution(
    class_counts: dict[str, Counter],
    output_dir: str,
    top_n: int = 15,
) -> str:
    import matplotlib.pyplot as plt

    types = [ft for ft in ["OOD", "BOUNDARY"] if ft in class_counts]
    if not types:
        return ""

    fig, axes = plt.subplots(1, len(types), figsize=(7 * len(types), 5))
    if len(types) == 1:
        axes = [axes]

    colors_map = {"OOD": "tomato", "BOUNDARY": "steelblue"}
    for ax, ft in zip(axes, types):
        counts = class_counts[ft]
        top = counts.most_common(top_n)
        labels = [cls for cls, _ in top]
        vals = [n for _, n in top]
        ax.barh(labels[::-1], vals[::-1], color=colors_map.get(ft, "gray"), alpha=0.8)
        ax.set_title(f"{ft} failures — top {top_n} classes", fontsize=11)
        ax.set_xlabel("Count")
        ax.grid(axis="x", alpha=0.3)

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "geometry_class_distribution.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    return path


# Save JSON results

def _save_results(
    profiles: dict,
    sep_tests: dict,
    class_counts: dict[str, Counter],
    output_dir: str,
) -> None:
    def _profile_summary(vals):
        if not vals:
            return None
        return {"n": len(vals), "mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    signals = ["neighbourhood_purity", "mean_neighbour_distance", "local_density", "clip_confidence", "clip_entropy"]
    out = {
        "signal_profiles": {
            ft: {sig: _profile_summary(profiles.get(ft, {}).get(sig, [])) for sig in signals}
            for ft in ["OOD", "BOUNDARY", "AMBIGUOUS"]
        },
        "separation_tests": sep_tests,
        "class_counts": {
            ft: dict(counter.most_common(20))
            for ft, counter in class_counts.items()
        },
    }
    os.makedirs(os.path.join(output_dir, "jsons"), exist_ok=True)
    path = os.path.join(output_dir, "jsons", "geometry_eval_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Results saved to '{path}'.")


# Entry point

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Geometry evaluation.")
    parser.add_argument("--batch", default="batch_results.json")
    parser.add_argument("--output-dir", default="evaluation_outputs")
    args = parser.parse_args(argv)

    records = _load_batch(args.batch)
    if not records:
        print("No records to evaluate.")
        return

    failures = [r for r in records if r.get("is_failure_candidate")]
    print(f"{len(failures)} failures out of {len(records)} total records.")

    profiles = compute_signal_profiles(records)
    print_signal_profile_table(profiles)

    sep_tests = test_signal_separation(profiles)

    class_counts = class_distribution_by_type(records)
    print_class_distribution(class_counts)

    try:
        _plot_signal_profiles(profiles, args.output_dir)
        _plot_class_distribution(class_counts, args.output_dir)
    except ImportError:
        print("matplotlib not available — skipping plots.")

    _save_results(profiles, sep_tests, class_counts, args.output_dir)


if __name__ == "__main__":
    main()
