"""Run All Evaluations
======================
Runs all four evaluation modules sequentially and writes a markdown
summary of key findings to evaluation_outputs/evaluation_report.md.

Usage:
    python -m evaluation.run_all
    python -m evaluation.run_all --batch batch_results.json --probe-bank probe_bank.pkl
    python -m evaluation.run_all --output-dir evaluation_outputs --skip-probe-baseline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time


# Helpers

def _section(title: str) -> None:
    bar = "=" * (len(title) + 4)
    print(f"\n{bar}")
    print(f"  {title}")
    print(f"{bar}\n")


def _run_module(name: str, argv: list[str]) -> bool:
    """Run a sub-module's main() and return True on success."""
    try:
        if name == "probe":
            from evaluation.probe_eval import main
        elif name == "geometry":
            from evaluation.geometry_eval import main
        elif name == "distribution":
            from evaluation.distribution_eval import main
        elif name == "sensitivity":
            from evaluation.sensitivity_eval import main
        else:
            raise ValueError(f"Unknown module: {name}")
        main(argv)
        return True
    except SystemExit as e:
        if e.code != 0:
            print(f"[Evaluation] {name} exited with code {e.code}")
            return False
        return True
    except Exception as exc:
        print(f"[Evaluation] {name} failed: {exc}")
        import traceback
        traceback.print_exc()
        return False


# Markdown report

def _write_report(output_dir: str) -> None:
    """Read JSON results from each module and write a consolidated report."""
    lines = [
        "# Evaluation Report\n",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
        "---\n",
    ]

    # Probe quality
    lines.append("## 1. Probe Quality\n")
    probe_path = os.path.join(output_dir, "probe_eval_results.json")
    if os.path.exists(probe_path):
        with open(probe_path) as f:
            probe = json.load(f)
        lr = probe.get("layer_results", {})
        bl = probe.get("random_baseline", {})
        lines.append("| Layer | Probe Acc | ±Std | Baseline Acc | ±Std | Δ above baseline |\n")
        lines.append("|------:|----------:|-----:|-------------:|-----:|-----------------:|\n")
        for k in sorted(lr.keys(), key=int):
            r = lr[k]
            b = bl.get(k, {})
            delta = r["accuracy"] - b.get("accuracy", 0.5)
            lines.append(
                f"| {k} | {r['accuracy']:.3f} | {r.get('accuracy_std', 0):.3f} "
                f"| {b.get('accuracy', 0.5):.3f} | {b.get('std', 0):.3f} | {delta:+.3f} |\n"
            )
        flt = probe.get("failure_layer_by_type", {})
        lines.append("\n**Failure layer by geometry type:**\n\n")
        lines.append("| Type | n | Mean layer | Std |\n")
        lines.append("|------|---|-----------|-----|\n")
        for ft in ["OOD", "BOUNDARY", "AMBIGUOUS"]:
            d = flt.get(ft, {})
            n = d.get("n", 0)
            mean = f"{d['mean']:.2f}" if d.get("mean") is not None else "—"
            std = f"{d['std']:.2f}" if d.get("std") is not None else "—"
            lines.append(f"| {ft} | {n} | {mean} | {std} |\n")
    else:
        lines.append("_probe_eval_results.json not found._\n")

    lines.append("\n---\n")

    # Geometry
    lines.append("## 2. Geometry Evaluation\n")
    geo_path = os.path.join(output_dir, "geometry_eval_results.json")
    geo = None
    if os.path.exists(geo_path):
        try:
            with open(geo_path) as f:
                geo = json.load(f)
        except json.JSONDecodeError:
            lines.append("_geometry_eval_results.json is malformed (partial write from a previous crash)._\n")
    if geo is not None:
        sp = geo.get("signal_profiles", {})
        signals = [
            ("neighbourhood_purity", "Neighbourhood Purity"),
            ("mean_neighbour_distance", "Mean Neighbour Distance"),
            ("clip_confidence", "CLIP Confidence"),
            ("clip_entropy", "CLIP Entropy"),
        ]
        lines.append("| Signal | OOD | BOUNDARY | AMBIGUOUS |\n")
        lines.append("|--------|-----|----------|----------|\n")
        for sig, label in signals:
            row = f"| {label} |"
            for ft in ["OOD", "BOUNDARY", "AMBIGUOUS"]:
                d = sp.get(ft, {}).get(sig)
                if d and d.get("mean") is not None:
                    row += f" {d['mean']:.3f} ± {d['std']:.3f} |"
                else:
                    row += " — |"
            lines.append(row + "\n")

        sep = geo.get("separation_tests", {})
        if sep:
            lines.append("\n**Statistical separation (OOD vs BOUNDARY, Mann-Whitney U):**\n\n")
            lines.append("| Signal | p-value | Significant? |\n")
            lines.append("|--------|--------:|-------------:|\n")
            for sig, label in signals:
                d = sep.get(sig)
                if d:
                    lines.append(f"| {label} | {d['p']:.4f} | {'YES' if d['significant'] else 'no'} |\n")
    else:
        lines.append("_geometry_eval_results.json not found._\n")

    lines.append("\n---\n")

    # Distribution
    lines.append("## 3. Failure Mode Distribution\n")
    dist_path = os.path.join(output_dir, "distribution_eval_results.json")
    if os.path.exists(dist_path):
        with open(dist_path) as f:
            dist = json.load(f)
        c = dist.get("counts", {})
        lines.append(
            f"- **Total images**: {c.get('total', '—')}\n"
            f"- **Failures**: {c.get('failures', '—')} "
            f"({100 * c.get('failure_rate', 0):.1f}%)\n"
            f"- **Successes**: {c.get('successes', '—')}\n\n"
        )
        lines.append("| Metric | All images | Failures only | Successes only |\n")
        lines.append("|--------|-----------|---------------|----------------|\n")
        for key, label in [
            ("clip_confidence", "Mean CLIP confidence"),
            ("clip_entropy", "Mean CLIP entropy"),
            ("neighbourhood_purity", "Mean neighbourhood purity"),
        ]:
            def _fmt(d):
                ms = d.get(key)
                if ms and ms[0] is not None:
                    return f"{ms[0]:.3f} ± {ms[1]:.3f}"
                return "—"
            lines.append(f"| {label} | {_fmt(dist.get('all', {}))} | {_fmt(dist.get('failures', {}))} | {_fmt(dist.get('successes', {}))} |\n")

        f = dist.get("failures", {})
        lines.append(f"| % OOD failures | — | {f.get('pct_ood', '—')}% | — |\n")
        lines.append(f"| % BOUNDARY failures | — | {f.get('pct_boundary', '—')}% | — |\n")
        lines.append(f"| Most common failure class | — | {f.get('most_common_class', '—')} (n={f.get('most_common_class_count', '—')}) | — |\n")
        lines.append(f"| Least common failure class | — | {f.get('least_common_class', '—')} (n={f.get('least_common_class_count', '—')}) | — |\n")

        fail_conf = dist.get("failures", {}).get("clip_confidence")
        if fail_conf and fail_conf[0] is not None:
            if fail_conf[0] > 0.6:
                lines.append(f"\n> **Calibration finding**: CLIP mean confidence on failures = {fail_conf[0]:.3f} — confidently wrong on adversarial examples.\n")
    else:
        lines.append("_distribution_eval_results.json not found._\n")

    lines.append("\n---\n")

    # Sensitivity
    lines.append("## 4. Threshold Sensitivity\n")
    sens_path = os.path.join(output_dir, "sensitivity_eval_results.json")
    if os.path.exists(sens_path):
        with open(sens_path) as f:
            sens = json.load(f)
        ood_rows = sens.get("ood_sweep", [])
        if ood_rows:
            lines.append("**OOD threshold sweep (BOUNDARY fixed at 0.30):**\n\n")
            lines.append("| OOD threshold | % OOD | % BOUNDARY | % AMBIGUOUS |\n")
            lines.append("|:-------------:|------:|-----------:|------------:|\n")
            for r in ood_rows:
                marker = " ◄" if abs(r["ood_threshold"] - 0.50) < 0.001 else ""
                lines.append(
                    f"| {r['ood_threshold']:.2f}{marker} | {r['pct_ood']:.1f}% "
                    f"| {r['pct_boundary']:.1f}% | {r['pct_ambiguous']:.1f}% |\n"
                )
        bd_rows = sens.get("boundary_sweep", [])
        if bd_rows:
            lines.append("\n**BOUNDARY threshold sweep (OOD fixed at 0.50):**\n\n")
            lines.append("| BD threshold | Purity cutoff | % OOD | % BOUNDARY | % AMBIGUOUS |\n")
            lines.append("|:------------:|:-------------:|------:|-----------:|------------:|\n")
            for r in bd_rows:
                marker = " ◄" if abs(r["boundary_threshold"] - 0.30) < 0.001 else ""
                lines.append(
                    f"| {r['boundary_threshold']:.2f}{marker} | {r['purity_cutoff']:.2f} "
                    f"| {r['pct_ood']:.1f}% | {r['pct_boundary']:.1f}% | {r['pct_ambiguous']:.1f}% |\n"
                )
    else:
        lines.append("_sensitivity_eval_results.json not found._\n")

    lines.append("\n---\n")

    # Figures
    lines.append("## Figures\n\n")
    figure_files = [
        ("probe_accuracy_curve.png", "Layer-wise probe accuracy vs random Gaussian baseline"),
        ("failure_layer_by_type.png", "Failure layer distribution by geometry type"),
        ("geometry_signal_profiles.png", "Signal distributions by geometry type"),
        ("geometry_class_distribution.png", "Class distribution: OOD vs BOUNDARY failures"),
        ("distribution_confidence_entropy.png", "CLIP confidence and entropy: failures vs successes"),
        ("distribution_failure_classes.png", "Most common failure classes"),
        ("sensitivity_ood_threshold.png", "OOD threshold sensitivity sweep"),
        ("sensitivity_boundary_threshold.png", "BOUNDARY threshold sensitivity sweep"),
        ("sensitivity_2d_heatmap.png", "2D sensitivity heatmap (both thresholds)"),
    ]
    for fname, caption in figure_files:
        if os.path.exists(os.path.join(output_dir, fname)):
            lines.append(f"![{caption}]({fname})\n\n*{caption}*\n\n")

    report_path = os.path.join(output_dir, "evaluation_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"[Evaluation] Evaluation report saved to '{report_path}'.")


# Entry point

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run all evaluation modules.")
    parser.add_argument("--batch", default="batch_results.json")
    parser.add_argument("--probe-bank", default="probe_bank.pkl")
    parser.add_argument("--output-dir", default="evaluation_outputs")
    parser.add_argument("--hidden-dim", type=int, default=768)
    parser.add_argument("--skip-probe-baseline", action="store_true",
                        help="Skip the random Gaussian baseline (saves ~30s)")
    parser.add_argument("--skip-probe", action="store_true", help="Skip probe evaluation entirely")
    parser.add_argument("--skip-geometry", action="store_true")
    parser.add_argument("--skip-distribution", action="store_true")
    parser.add_argument("--skip-sensitivity", action="store_true")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    results: dict[str, bool] = {}
    t0 = time.time()

    common_argv = ["--batch", args.batch, "--output-dir", args.output_dir]

    # 1. Probe quality
    if not args.skip_probe:
        _section("1 / 4  Probe Quality Evaluation")
        probe_argv = common_argv + ["--probe-bank", args.probe_bank, "--hidden-dim", str(args.hidden_dim)]
        results["probe"] = _run_module("probe", probe_argv)
    else:
        print("[Evaluation] Skipping probe evaluation.")
        results["probe"] = None

    # 2. Geometry evaluation
    if not args.skip_geometry:
        _section("2 / 4  Geometry Evaluation")
        results["geometry"] = _run_module("geometry", common_argv)
    else:
        print("[Evaluation] Skipping geometry evaluation.")
        results["geometry"] = None

    # 3. Distribution analysis
    if not args.skip_distribution:
        _section("3 / 4  Failure Mode Distribution Analysis")
        results["distribution"] = _run_module("distribution", common_argv)
    else:
        print("[Evaluation] Skipping distribution analysis.")
        results["distribution"] = None

    # 4. Sensitivity analysis
    if not args.skip_sensitivity:
        _section("4 / 4  Threshold Sensitivity Analysis")
        results["sensitivity"] = _run_module("sensitivity", common_argv)
    else:
        print("[Evaluation] Skipping sensitivity analysis.")
        results["sensitivity"] = None

    elapsed = time.time() - t0

    # print(f"\n{'=' * 50}")
    print(f"\n[Evaluation] All evaluations complete ({elapsed:.1f}s)")
    # print(f"{'=' * 50}")
    for name, ok in results.items():
        skipped = []
        failed = []
        if ok is True:
            pass
        elif ok is None:
            skipped.append(name)
        else:
            failed.append(name)
    if skipped:
        print(f"Skipped: {skipped}")
    if failed:
        print(f"Failed: {failed}")

    _write_report(args.output_dir)
    print(f"[Evaluation] Outputs written to: {args.output_dir}/")


if __name__ == "__main__":
    main()
