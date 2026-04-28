"""Failure Mode Distribution Analysis
=====================================
Computes descriptive statistics over all 1000 images and reports them
as a results-section table, split into three groups:

  All images | Failures only | Successes only

Metrics reported:
  - Mean CLIP confidence
  - Mean CLIP entropy
  - Mean neighbourhood purity
  - % OOD failures (of failures)
  - % BOUNDARY failures (of failures)
  - Most / least common failure class
  - Failure rate

A high mean CLIP confidence for failures (e.g. > 0.6) indicates that CLIP
is confidently wrong on adversarial examples — a calibration finding worth
reporting.

Usage:
    python -m evaluation.distribution_eval
    python -m evaluation.distribution_eval --batch batch_results.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np


# Data loading

def _load_batch(path: str) -> list[dict]:
    if not os.path.exists(path):
        print(f"'{path}' not found. Run the pipeline first.")
        return []
    with open(path) as f:
        return json.load(f).get("results", [])


# Statistics computation

def compute_stats(records: list[dict]) -> dict:
    """Compute descriptive statistics across all/failure/success splits."""

    all_conf, all_entropy, all_purity = [], [], []
    fail_conf, fail_entropy, fail_purity = [], [], []
    succ_conf, succ_entropy, succ_purity = [], [], []
    fail_geo_types: list[str] = []
    fail_classes: list[str] = []
    succ_classes: list[str] = []
    all_classes: list[str] = []

    for rec in records:
        if rec.get("route") == "error":
            continue

        signals = rec.get("model_signals") or {}
        conf = signals.get("clip_confidence")
        entropy = signals.get("clip_entropy")
        purity = signals.get("clip_neighbourhood_purity")
        is_fail = bool(rec.get("is_failure_candidate"))

        features = rec.get("features") or {}
        objects = features.get("detected_objects", [])
        gt_class = objects[0] if objects else _class_from_path(rec.get("image_path", ""))

        for val, all_list, fail_list, succ_list in [
            (conf, all_conf, fail_conf, succ_conf),
            (entropy, all_entropy, fail_entropy, succ_entropy),
            (purity, all_purity, fail_purity, succ_purity),
        ]:
            if val is not None:
                all_list.append(float(val))
                if is_fail:
                    fail_list.append(float(val))
                else:
                    succ_list.append(float(val))

        if gt_class:
            all_classes.append(gt_class)
            if is_fail:
                fail_classes.append(gt_class)
            else:
                succ_classes.append(gt_class)

        if is_fail:
            interp = rec.get("interpretability") or {}
            ft = interp.get("geometry_failure_type", "")
            if ft:
                fail_geo_types.append(ft)

    n_total = sum(1 for r in records if r.get("route") != "error")
    n_fail = sum(1 for r in records if r.get("is_failure_candidate") and r.get("route") != "error")
    n_succ = n_total - n_fail

    geo_counter = Counter(fail_geo_types)
    n_geo = len(fail_geo_types)

    fail_class_counter = Counter(fail_classes)
    most_common_fail_class = fail_class_counter.most_common(1)[0] if fail_class_counter else ("—", 0)
    least_common_fail_class = fail_class_counter.most_common()[-1] if fail_class_counter else ("—", 0)

    def _mean_std(vals):
        if not vals:
            return None, None
        return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)

    return {
        "counts": {"total": n_total, "failures": n_fail, "successes": n_succ,
                   "failure_rate": round(n_fail / n_total, 4) if n_total else 0},
        "all": {
            "clip_confidence": _mean_std(all_conf),
            "clip_entropy": _mean_std(all_entropy),
            "neighbourhood_purity": _mean_std(all_purity),
        },
        "failures": {
            "clip_confidence": _mean_std(fail_conf),
            "clip_entropy": _mean_std(fail_entropy),
            "neighbourhood_purity": _mean_std(fail_purity),
            "pct_ood": round(100 * geo_counter.get("OOD", 0) / n_geo, 1) if n_geo else None,
            "pct_boundary": round(100 * geo_counter.get("BOUNDARY", 0) / n_geo, 1) if n_geo else None,
            "pct_ambiguous": round(100 * geo_counter.get("AMBIGUOUS", 0) / n_geo, 1) if n_geo else None,
            "most_common_class": most_common_fail_class[0],
            "most_common_class_count": most_common_fail_class[1],
            "least_common_class": least_common_fail_class[0],
            "least_common_class_count": least_common_fail_class[1],
        },
        "successes": {
            "clip_confidence": _mean_std(succ_conf),
            "clip_entropy": _mean_std(succ_entropy),
            "neighbourhood_purity": _mean_std(succ_purity),
        },
        "geo_type_counts": dict(geo_counter),
        "fail_class_top10": dict(fail_class_counter.most_common(10)),
    }


def _class_from_path(image_path: str) -> str:
    parts = image_path.replace("\\", "/").split("/")
    for part in parts:
        if part.startswith("n") and len(part) == 9 and part[1:].isdigit():
            return part
    return ""


# Results

def print_results_table(stats: dict) -> None:
    c = stats["counts"]
    print("=== FAILURE MODE DISTRIBUTION ANALYSIS ===\n")
    print(f"Dataset: {c['total']} images  |  {c['failures']} failures ({100*c['failure_rate']:.1f}%)  |  {c['successes']} successes\n")

    col_w = 26

    def _cell(mean_std):
        if mean_std is None or mean_std[0] is None:
            return "—"
        return f"{mean_std[0]:.3f} ± {mean_std[1]:.3f}"

    metrics = [
        ("Mean CLIP confidence",    "clip_confidence"),
        ("Mean CLIP entropy",       "clip_entropy"),
        ("Mean neighbourhood purity", "neighbourhood_purity"),
    ]

    header = f"{'Metric':<32}" + f"{'All images':<{col_w}}" + f"{'Failures only':<{col_w}}" + f"{'Successes only':<{col_w}}"
    print(header)
    print("-" * (32 + col_w * 3))

    for label, key in metrics:
        row = f"{label:<32}"
        row += f"{_cell(stats['all'].get(key)):<{col_w}}"
        row += f"{_cell(stats['failures'].get(key)):<{col_w}}"
        row += f"{_cell(stats['successes'].get(key)):<{col_w}}"
        print(row)

    f = stats["failures"]
    print()
    print(f"{'% OOD failures':<32}{'—':<{col_w}}{str(f['pct_ood']) + '%' if f['pct_ood'] is not None else '—':<{col_w}}{'—':<{col_w}}")
    print(f"{'% BOUNDARY failures':<32}{'—':<{col_w}}{str(f['pct_boundary']) + '%' if f['pct_boundary'] is not None else '—':<{col_w}}{'—':<{col_w}}")
    print(f"{'% AMBIGUOUS failures':<32}{'—':<{col_w}}{str(f['pct_ambiguous']) + '%' if f['pct_ambiguous'] is not None else '—':<{col_w}}{'—':<{col_w}}")
    print(f"{'Most common failure class':<32}{'—':<{col_w}}{str(f['most_common_class']) + ' (n=' + str(f['most_common_class_count']) + ')':<{col_w}}{'—':<{col_w}}")
    print(f"{'Least common failure class':<32}{'—':<{col_w}}{str(f['least_common_class']) + ' (n=' + str(f['least_common_class_count']) + ')':<{col_w}}{'—':<{col_w}}")

    # Calibration finding
    fail_conf = stats["failures"]["clip_confidence"]
    if fail_conf and fail_conf[0] is not None:
        if fail_conf[0] > 0.6:
            print(f"\n⚠  Calibration finding: CLIP is confidently WRONG on failures "
                  f"(mean confidence = {fail_conf[0]:.3f}). "
                  f"High confidence on adversarial inputs indicates poor calibration.")
        elif fail_conf[0] > 0.4:
            print(f"\n  Moderate calibration issue: mean failure confidence = {fail_conf[0]:.3f}.")
        else:
            print(f"\n  CLIP correctly shows low confidence on failures "
                  f"(mean = {fail_conf[0]:.3f}). Calibration appears adequate.")

    # Confidence gap between failures and successes
    succ_conf = stats["successes"]["clip_confidence"]
    if fail_conf and succ_conf and fail_conf[0] is not None and succ_conf[0] is not None:
        gap = succ_conf[0] - fail_conf[0]
        print(f"  Confidence gap (success − failure): {gap:+.3f}")

    print()
    print("Top 10 failure classes:")
    for cls, n in stats["fail_class_top10"].items():
        # bar = "█" * min(n, 30)
        print(f"  {cls:<25} {n:>4}")


# Plot

def _plot_signal_distributions(records: list[dict], output_dir: str) -> str:
    import matplotlib.pyplot as plt

    fail_conf, succ_conf = [], []
    fail_entropy, succ_entropy = [], []

    for rec in records:
        if rec.get("route") == "error":
            continue
        signals = rec.get("model_signals") or {}
        conf = signals.get("clip_confidence")
        entropy = signals.get("clip_entropy")
        is_fail = bool(rec.get("is_failure_candidate"))
        if conf is not None:
            (fail_conf if is_fail else succ_conf).append(float(conf))
        if entropy is not None:
            (fail_entropy if is_fail else succ_entropy).append(float(entropy))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    all_conf = fail_conf + succ_conf
    bins = np.linspace(min(all_conf), max(all_conf), 25) if all_conf else np.linspace(0, 1, 25)
    ax.hist(succ_conf, bins=bins, alpha=0.6, color="seagreen", label=f"Success (n={len(succ_conf)})", density=True)
    ax.hist(fail_conf, bins=bins, alpha=0.6, color="tomato", label=f"Failure (n={len(fail_conf)})", density=True)
    ax.set_xlabel("CLIP Confidence", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("CLIP Confidence: Failures vs Successes", fontsize=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    if fail_conf:
        ax.axvline(np.mean(fail_conf), color="tomato", linestyle="--", linewidth=1.5,
                   label=f"Failure mean={np.mean(fail_conf):.4f}")
    if succ_conf:
        ax.axvline(np.mean(succ_conf), color="seagreen", linestyle="--", linewidth=1.5)

    ax2 = axes[1]
    all_entropy = fail_entropy + succ_entropy
    entropy_bins = np.linspace(min(all_entropy), max(all_entropy), 25) if all_entropy else np.linspace(0, 5, 25)
    ax2.hist(succ_entropy, bins=entropy_bins, alpha=0.6, color="seagreen", label=f"Success (n={len(succ_entropy)})", density=True)
    ax2.hist(fail_entropy, bins=entropy_bins, alpha=0.6, color="tomato", label=f"Failure (n={len(fail_entropy)})", density=True)
    ax2.set_xlabel("CLIP Entropy", fontsize=11)
    ax2.set_ylabel("Density", fontsize=11)
    ax2.set_title("CLIP Entropy: Failures vs Successes", fontsize=12)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    if fail_entropy:
        ax2.axvline(np.mean(fail_entropy), color="tomato", linestyle="--", linewidth=1.5)
    if succ_entropy:
        ax2.axvline(np.mean(succ_entropy), color="seagreen", linestyle="--", linewidth=1.5)

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "distribution_confidence_entropy.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
    return path


def _plot_failure_class_bar(stats: dict, output_dir: str) -> str:
    import matplotlib.pyplot as plt

    top = list(stats["fail_class_top10"].items())
    if not top:
        return ""

    labels = [cls for cls, _ in top]
    vals = [n for _, n in top]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(labels[::-1], vals[::-1], color="tomato", alpha=0.8)
    ax.set_xlabel("Failure count", fontsize=11)
    ax.set_title("Most common failure classes (top 10)", fontsize=12)
    ax.grid(axis="x", alpha=0.3)

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "distribution_failure_classes.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
    return path


# Save JSON

def _save_results(stats: dict, output_dir: str) -> None:
    os.makedirs(os.path.join(output_dir, "jsons"), exist_ok=True)
    path = os.path.join(output_dir, "jsons", "distribution_eval_results.json")
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Results saved to '{path}'.")


# Entry point

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Failure mode distribution analysis.")
    parser.add_argument("--batch", default="batch_results.json")
    parser.add_argument("--output-dir", default="evaluation_outputs")
    args = parser.parse_args(argv)

    records = _load_batch(args.batch)
    if not records:
        print("No records to analyse.")
        return

    stats = compute_stats(records)
    print_results_table(stats)

    try:
        _plot_signal_distributions(records, args.output_dir)
        _plot_failure_class_bar(stats, args.output_dir)
    except ImportError:
        print("matplotlib not available — skipping plots.")

    _save_results(stats, args.output_dir)


if __name__ == "__main__":
    main()
