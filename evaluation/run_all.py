"""Run All Evaluations
======================
Runs all four evaluation modules sequentially and writes a markdown
summary of key findings to evaluation_outputs/evaluation_report.md.

Usage:
    # Run all evaluation modules
    python -m evaluation.run_all

    # Specify a different batch file and include human-agent kappa (Layer E)
    python -m evaluation.run_all --batch batch_results.json --probe-bank probe_bank.pkl

    # Skip the random Gaussian baseline (slow) and the agent pipeline evaluation
    python -m evaluation.run_all --output-dir evaluation_outputs --skip-probe-baseline
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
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


class _Tee(io.TextIOBase):
    """Writes to both real stdout and an internal buffer simultaneously."""
    def __init__(self, real: io.TextIOBase) -> None:
        self._real = real
        self._buf  = io.StringIO()

    def write(self, s: str) -> int:
        self._real.write(s)
        self._buf.write(s)
        return len(s)

    def flush(self) -> None:
        self._real.flush()

    def getvalue(self) -> str:
        return self._buf.getvalue()


_NOISE_PREFIXES: tuple[str, ...] = (
    "Saved:",
    "Results saved to",
    "Loaded ",
    "Computing random Gaussian baseline",
    "matplotlib not available",
)


def _filter_console(raw: str) -> str:
    """Strip file-saving and loading noise from captured console output."""
    kept = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(stripped.startswith(p) for p in _NOISE_PREFIXES):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _run_module(name: str, argv: list[str]) -> tuple[bool, str]:
    """Run a sub-module's main(), tee stdout, and return (success, filtered_output)."""
    tee = _Tee(sys.stdout)
    try:
        if name == "probe":
            from evaluation.probe_eval import main
        elif name == "geometry":
            from evaluation.geometry_eval import main
        elif name == "distribution":
            from evaluation.distribution_eval import main
        elif name == "sensitivity":
            from evaluation.sensitivity_eval import main
        elif name == "agent":
            from evaluation.agent_eval import main
        elif name == "performance":
            from evaluation.performance_eval import main
        else:
            raise ValueError(f"Unknown module: {name}")
        with contextlib.redirect_stdout(tee):
            main(argv)
        return True, _filter_console(tee.getvalue())
    except SystemExit as e:
        captured = _filter_console(tee.getvalue())
        if e.code != 0:
            print(f"[Evaluation] {name} exited with code {e.code}")
            return False, captured
        return True, captured
    except Exception as exc:
        captured = _filter_console(tee.getvalue())
        print(f"[Evaluation] {name} failed: {exc}")
        import traceback
        traceback.print_exc()
        return False, captured


# Summary CSV

def _write_summary_csv(output_dir: str) -> None:
    """Flatten headline metrics from all JSON outputs into a flat metric,value CSV."""

    def _load(name: str) -> dict:
        path = os.path.join(output_dir, "jsons", f"{name}.json")
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return json.load(f)
            except json.JSONDecodeError:
                return {}
        return {}

    perf = _load("performance_eval_results")
    a   = _load("agent_eval_a_descriptive")
    b   = _load("agent_eval_b_sanity")
    c   = _load("agent_eval_c_routing")
    e   = _load("agent_eval_e_kappa")
    f   = _load("agent_eval_f_ood")
    g   = _load("agent_eval_g_geometry")
    h   = _load("agent_eval_h_signals")
    i   = _load("agent_eval_i_calibration")
    j   = _load("agent_eval_j_traceability")
    k   = _load("agent_eval_k_retrieval")
    prb = _load("probe_eval_results")
    geo = _load("geometry_eval_results")
    dst = _load("distribution_eval_results")
    sns = _load("sensitivity_eval_results")

    # Probe: best layer (highest accuracy)
    lr = prb.get("layer_results", {})
    bl = prb.get("random_baseline", {})
    best_layer_key = max(lr, key=lambda k: lr[k].get("accuracy", 0), default=None) if lr else None
    best_acc   = lr[best_layer_key]["accuracy"] if best_layer_key else None
    best_bl    = bl.get(best_layer_key, {}).get("accuracy", 0.5) if best_layer_key else None
    best_delta = round(best_acc - best_bl, 4) if best_acc is not None and best_bl is not None else None

    # Distribution
    dc = dst.get("counts", {})
    df = dst.get("failures", {})
    da = dst.get("all", {})
    fail_conf_all = da.get("clip_confidence")
    fail_conf_f   = df.get("clip_confidence")

    # Geometry separation tests
    geo_sep = geo.get("separation_tests", {})

    # Sensitivity current thresholds
    cur_ood = sns.get("current_ood_threshold")
    cur_bd  = sns.get("current_boundary_threshold")
    ood_rows = sns.get("ood_sweep", [])
    cur_ood_row = next((r for r in ood_rows if cur_ood is not None and abs(r["ood_threshold"] - cur_ood) < 0.001), {})

    # Signal discrimination top signal
    ranked_h = h.get("ranked_by_effect", [])
    top_signal    = ranked_h[0]["signal"] if ranked_h else None
    top_r_rb      = ranked_h[0].get("abs_r") if ranked_h else None

    # Tag traceability top signal
    ranked_j = j.get("ranked_by_effect", [])
    tag_top_signal = ranked_j[0]["signal"] if ranked_j else None
    tag_top_r_rb   = ranked_j[0].get("abs_r") if ranked_j else None

    # LLM faithfulness
    lf = g.get("llm_faithfulness", {})

    rows: list[tuple[str, object]] = [
        # Dataset overview (Layer A)
        ("total_records",              a.get("n")),
        ("failure_candidates",         a.get("n_failure_candidates")),
        ("failure_candidate_rate",     a.get("failure_candidate_rate")),
        # Routing (Layer A)
        ("route_rag_diagnosis_pct",    (a.get("route_distribution") or {}).get("pct_rag_diagnosis")),
        ("route_novel_failure_pct",    (a.get("route_distribution") or {}).get("pct_novel_failure")),
        # Failure diagnosis severity (Layer A)
        ("severity_mean",              (a.get("failure_diagnosis_severity") or {}).get("mean")),
        ("severity_median",            (a.get("failure_diagnosis_severity") or {}).get("median")),
        ("severity_high_count",        (a.get("failure_diagnosis_severity") or {}).get("buckets", {}).get("high_ge_0.7")),
        ("severity_medium_count",      (a.get("failure_diagnosis_severity") or {}).get("buckets", {}).get("medium_0.4_0.7")),
        ("severity_low_count",         (a.get("failure_diagnosis_severity") or {}).get("buckets", {}).get("low_lt_0.4")),
        # Sanity (Layer B)
        ("sanity_pass",                b.get("pass")),
        ("sanity_errors",              b.get("n_errors")),
        ("sanity_warnings",            b.get("n_warnings")),
        # Routing baseline (Layer C)
        ("agent_workload_reduction",   (c.get("agent") or {}).get("workload_reduction")),
        ("baseline_workload_reduction",(c.get("baseline") or {}).get("workload_reduction")),
        ("delta_workload",             c.get("delta_workload")),
        ("routing_kappa",              (c.get("kappa") or {}).get("kappa")),
        ("routing_kappa_interpretation",(c.get("kappa") or {}).get("interpretation")),
        # Human-agent kappa (Layer E)
        ("human_agent_kappa",          e.get("kappa")),
        ("human_agent_kappa_interp",   e.get("interpretation")),
        ("human_agent_n_paired",       e.get("n_paired")),
        # OOD baseline (Layer F)
        ("ood_threshold",              f.get("ood_threshold")),
        ("ood_flag_rate",              f.get("flag_rate")),
        ("ood_kappa",                  (f.get("kappa") or {}).get("kappa")),
        ("ood_kappa_interpretation",   (f.get("kappa") or {}).get("interpretation")),
        # Failure tag coverage (Layer G)
        ("n_with_any_tag",             g.get("n_with_any_tag")),
        ("n_failure_candidates_g",     g.get("n_failure_candidates")),
        ("n_absent_tags",              len(g.get("absent_tags", []))),
        ("pct_ood_geometry",           (g.get("per_geometry_type") or {}).get("OOD", {}).get("fraction")),
        ("pct_boundary_geometry",      (g.get("per_geometry_type") or {}).get("BOUNDARY", {}).get("fraction")),
        ("pct_ambiguous_geometry",     (g.get("per_geometry_type") or {}).get("AMBIGUOUS", {}).get("fraction")),
        ("llm_override_rate",          lf.get("override_rate")),
        ("llm_n_overrides",            lf.get("n_overrides")),
        ("llm_n_eligible",             lf.get("n_eligible")),
        # Signal discrimination (Layer H)
        ("signal_n_failure",           h.get("n_failure")),
        ("signal_n_nonfailure",        h.get("n_nonfailure")),
        ("signal_n_significant",       h.get("n_significant")),
        ("signal_n_tested",            h.get("n_signals_tested")),
        ("signal_top1",                top_signal),
        ("signal_top1_abs_r_rb",       top_r_rb),
        # Calibration (Layer I)
        ("conf_variance_severity",     i.get("variance_flag_severity")),
        ("conf_dominant_fraction",     i.get("dominant_value_fraction")),
        # Tag signal traceability (Layer J)
        ("tag_confirmed",              len(j.get("tag_confirmed", []))),
        ("tag_direction_only",         len(j.get("tag_direction_only", []))),
        ("geo_confirmed",              len(j.get("geo_confirmed", []))),
        ("geo_direction_only",         len(j.get("geo_direction_only", []))),
        ("tag_top1_signal",            tag_top_signal),
        ("tag_top1_abs_r_rb",          tag_top_r_rb),
        # Retrieval quality (Layer K)
        ("retrieval_n_with_data",      k.get("n_with_retrieval_data")),
        ("retrieval_mean_max_sim",     (k.get("max_similarity") or {}).get("mean")),
        ("retrieval_rag_n",            (k.get("by_route") or {}).get("rag_diagnosis", {}).get("n")),
        ("retrieval_novel_n",          (k.get("by_route") or {}).get("novel_failure", {}).get("n")),
        # Probe quality
        ("probe_best_layer",           best_layer_key),
        ("probe_best_accuracy",        best_acc),
        ("probe_best_delta_vs_baseline", best_delta),
        # Geometry signal separation
        ("geo_purity_p",               (geo_sep.get("neighbourhood_purity") or {}).get("p")),
        ("geo_purity_significant",     (geo_sep.get("neighbourhood_purity") or {}).get("significant")),
        ("geo_distance_p",             (geo_sep.get("mean_neighbour_distance") or {}).get("p")),
        ("geo_confidence_p",           (geo_sep.get("clip_confidence") or {}).get("p")),
        # Distribution
        ("total_images",               dc.get("total")),
        ("failure_rate",               dc.get("failure_rate")),
        ("pct_ood_failures",           df.get("pct_ood")),
        ("pct_boundary_failures",      df.get("pct_boundary")),
        ("mean_clip_confidence_all",   fail_conf_all[0] if fail_conf_all else None),
        ("mean_clip_confidence_fail",  fail_conf_f[0] if fail_conf_f else None),
        ("most_common_fail_class",     df.get("most_common_class")),
        # Sensitivity
        ("current_ood_threshold",      cur_ood),
        ("current_boundary_threshold", cur_bd),
        ("sensitivity_pct_ood_at_current", cur_ood_row.get("pct_ood")),
        ("sensitivity_pct_boundary_at_current", cur_ood_row.get("pct_boundary")),
        # Performance
        ("perf_n_images",            perf.get("n_images")),
        ("perf_wall_time_min",       perf.get("wall_time_min")),
        ("perf_throughput_per_hour", perf.get("throughput_per_hour")),
        ("perf_mean_latency_s",      (perf.get("overall") or {}).get("mean")),
        ("perf_median_latency_s",    (perf.get("overall") or {}).get("median")),
        ("perf_p95_latency_s",       (perf.get("overall") or {}).get("p95")),
        ("perf_stage1_median_s",     (perf.get("by_route") or {}).get("Stage 1 (known)", {}).get("median")),
        ("perf_stage2_median_s",     (perf.get("by_route") or {}).get("Stage 2 (LLM)", {}).get("median")),
        ("perf_stage3_median_s",     (perf.get("by_route") or {}).get("Stage 3 (novel)", {}).get("median")),
    ]

    csv_dir = os.path.join(output_dir, "jsons")
    os.makedirs(csv_dir, exist_ok=True)
    path = os.path.join(output_dir, "evaluation_summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerows(rows)
    print(f"[Evaluation] Summary CSV saved to '{path}'.")


# Markdown report

def _console_block(lines: list[str], name: str, console_outputs: dict[str, str]) -> None:
    text = console_outputs.get(name, "").strip()
    if text:
        lines.append("\n**Console output:**\n\n```\n")
        lines.append(text + "\n")
        lines.append("```\n\n")


def _write_report(output_dir: str, console_outputs: dict[str, str] | None = None) -> None:
    """Read JSON results from each module and write a consolidated report."""
    if console_outputs is None:
        console_outputs = {}
    lines = [
        "# Evaluation Report\n",
        "---\n",
    ]

    # Probe quality
    lines.append("## 1. Probe Quality\n")
    probe_path = os.path.join(output_dir, "jsons", "probe_eval_results.json")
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

    _console_block(lines, "probe", console_outputs)
    lines.append("\n---\n")

    # Geometry
    lines.append("## 2. Geometry Evaluation\n")
    geo_path = os.path.join(output_dir, "jsons", "geometry_eval_results.json")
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

    _console_block(lines, "geometry", console_outputs)
    lines.append("\n---\n")

    # Distribution
    lines.append("## 3. Failure Mode Distribution\n")
    dist_path = os.path.join(output_dir, "jsons", "distribution_eval_results.json")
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

    _console_block(lines, "distribution", console_outputs)
    lines.append("\n---\n")

    # Sensitivity
    lines.append("## 4. Threshold Sensitivity\n")
    sens_path = os.path.join(output_dir, "jsons", "sensitivity_eval_results.json")
    if os.path.exists(sens_path):
        with open(sens_path) as f:
            sens = json.load(f)
        cur_ood = sens.get("current_ood_threshold", 0.50)
        cur_bd  = sens.get("current_boundary_threshold", 0.30)
        ood_rows = sens.get("ood_sweep", [])
        if ood_rows:
            lines.append(f"**OOD threshold sweep (BOUNDARY fixed at {cur_bd:.2f}):**\n\n")
            lines.append("| OOD threshold | % OOD | % BOUNDARY | % AMBIGUOUS |\n")
            lines.append("|:-------------:|------:|-----------:|------------:|\n")
            for r in ood_rows:
                marker = " ◄" if abs(r["ood_threshold"] - cur_ood) < 0.001 else ""
                lines.append(
                    f"| {r['ood_threshold']:.2f}{marker} | {r['pct_ood']:.1f}% "
                    f"| {r['pct_boundary']:.1f}% | {r['pct_ambiguous']:.1f}% |\n"
                )
        bd_rows = sens.get("boundary_sweep", [])
        if bd_rows:
            lines.append(f"\n**BOUNDARY threshold sweep (OOD fixed at {cur_ood:.2f}):**\n\n")
            lines.append("| BD threshold | Purity cutoff | % OOD | % BOUNDARY | % AMBIGUOUS |\n")
            lines.append("|:------------:|:-------------:|------:|-----------:|------------:|\n")
            for r in bd_rows:
                marker = " ◄" if abs(r["boundary_threshold"] - cur_bd) < 0.001 else ""
                lines.append(
                    f"| {r['boundary_threshold']:.2f}{marker} | {r['purity_cutoff']:.2f} "
                    f"| {r['pct_ood']:.1f}% | {r['pct_boundary']:.1f}% | {r['pct_ambiguous']:.1f}% |\n"
                )
    else:
        lines.append("_sensitivity_eval_results.json not found._\n")

    _console_block(lines, "sensitivity", console_outputs)
    lines.append("\n---\n")

    # Agent pipeline evaluation
    lines.append("## 5. Agent Pipeline Evaluation\n")
    agent_files = {
        "A": "agent_eval_a_descriptive",
        "C": "agent_eval_c_routing",
        "F": "agent_eval_f_ood",
        "G": "agent_eval_g_geometry",
        "H": "agent_eval_h_signals",
        "I": "agent_eval_i_calibration",
        "J": "agent_eval_j_traceability",
        "K": "agent_eval_k_retrieval",
    }
    for layer, fname in agent_files.items():
        fpath = os.path.join(output_dir, "jsons", f"{fname}.json")
        if not os.path.exists(fpath):
            continue
        try:
            with open(fpath) as f:
                data = json.load(f)
        except json.JSONDecodeError:
            continue

        if layer == "A":
            n = data.get("n", 0)
            fc_rate = data.get("failure_candidate_rate", 0)
            lines.append(f"**Layer A — Descriptive:** {n} records, "
                         f"{fc_rate:.1%} failure candidates.\n\n")
            rd = data.get("route_distribution", {}).get("raw_decisions", {})
            if rd:
                lines.append("| Decision | Count | % |\n|---------|------:|---:|\n")
                for dec, info in rd.items():
                    lines.append(f"| {dec} | {info['count']} | {info['pct']*100:.1f}% |\n")
            lines.append("\n")
            # Failure diagnosis severity
            fds = data.get("failure_diagnosis_severity", {})
            if fds.get("n_with_severity", 0) > 0:
                bk = fds.get("buckets", {})
                lines.append(
                    f"**Failure diagnosis severity** (n={fds['n_with_severity']}, "
                    f"failures only): mean={fds.get('mean')}, median={fds.get('median')}, "
                    f"min={fds.get('min')}, max={fds.get('max')}. "
                    f"High (≥0.7): {bk.get('high_ge_0.7', 0)}, "
                    f"Medium (0.4–0.7): {bk.get('medium_0.4_0.7', 0)}, "
                    f"Low (<0.4): {bk.get('low_lt_0.4', 0)}.\n\n"
                )
            # Failure layer distribution
            fld = data.get("failure_layer_distribution", {})
            by_layer = fld.get("by_layer", {})
            n_inconclusive = fld.get("n_inconclusive", 0)
            if by_layer or n_inconclusive:
                lines.append("**Failure layer distribution** (failures only):\n\n")
                lines.append("| Layer | Count |\n|------:|------:|\n")
                for layer_id, cnt in sorted(by_layer.items(), key=lambda x: int(x[0])):
                    lines.append(f"| {layer_id} | {cnt} |\n")
                if n_inconclusive:
                    lines.append(f"| None (inconclusive) | {n_inconclusive} |\n")
                lines.append("\n")
            # Signal missingness
            sm = data.get("signal_missingness", {})
            if sm:
                lines.append("**Signal missingness** (all records):\n\n")
                lines.append("| Signal | Present | Missing | Present rate |\n"
                             "|--------|--------:|--------:|-------------:|\n")
                for sig, info in sm.items():
                    lines.append(f"| {sig} | {info['n_present']} | {info['n_missing']} "
                                 f"| {info['present_rate']*100:.0f}% |\n")
                lines.append("\n")
            # Failure rate by class (top 10)
            frc = data.get("failure_rate_by_class", [])
            if frc:
                lines.append("**Failure rate by class** (sorted by failure rate, top 10):\n\n")
                lines.append("| Class | Total | Failures | Failure rate |\n"
                             "|-------|------:|---------:|-------------:|\n")
                for row in frc[:10]:
                    lines.append(f"| {row['class']} | {row['total']} | {row['failures']} "
                                 f"| {row['failure_rate']*100:.0f}% |\n")
                lines.append("\n")

        elif layer == "C":
            agent_wr = data.get("agent", {}).get("workload_reduction", 0)
            base_wr  = data.get("baseline", {}).get("workload_reduction", 0)
            delta    = data.get("delta_workload", 0)
            kappa    = data.get("kappa", {})
            lines.append(
                f"**Layer C — Routing Baseline:** Agent workload reduction={agent_wr:.1%}, "
                f"baseline={base_wr:.1%}, delta={delta:+.3f}. "
                f"Routing kappa={kappa.get('kappa')} ({kappa.get('interpretation')}).\n\n"
            )

        elif layer == "F":
            thr  = data.get("ood_threshold")
            rate = data.get("flag_rate", 0)
            kappa = data.get("kappa", {})
            lines.append(
                f"**Layer F — OOD Baseline:** Threshold={thr}, flag rate={rate:.1%}. "
                f"OOD vs agent kappa={kappa.get('kappa')} ({kappa.get('interpretation')}).\n\n"
            )

        elif layer == "G":
            n_tagged = data.get("n_with_any_tag", 0)
            n_fail   = data.get("n_failure_candidates", 0)
            absent   = data.get("absent_tags", [])
            always   = data.get("always_co_occurring_pairs", [])
            lines.append(f"**Layer G — Failure Tag Coverage:** "
                         f"{n_tagged}/{n_fail} failure candidates tagged.\n\n")
            per_tag = data.get("per_tag", {})
            if per_tag:
                lines.append("| Tag | Count | % | Assignment |\n"
                             "|-----|------:|--:|------------|\n")
                for tag, info in per_tag.items():
                    lines.append(f"| {tag} | {info['count']} | "
                                 f"{info['fraction']*100:.1f}% | {info['assignment']} |\n")
                lines.append("\n")
            if absent:
                lines.append(f"Absent tags: {', '.join(absent)}\n\n")
            if always:
                pairs = ", ".join(f"({p['tag_a']} + {p['tag_b']})" for p in always)
                lines.append(f"Always co-occurring pairs: {pairs}\n\n")
            per_geo = data.get("per_geometry_type", {})
            if per_geo:
                lines.append("**Geometry types (interpretability):**\n\n")
                lines.append("| Type | Count | % |\n|------|------:|--:|\n")
                for gt, info in per_geo.items():
                    lines.append(f"| {gt} | {info['count']} | {info['fraction']*100:.1f}% |\n")
                lines.append("\n")
            lf = data.get("llm_faithfulness", {})
            if lf.get("n_eligible", 0) > 0:
                rate = lf.get("override_rate", 0)
                n_ov = lf.get("n_overrides", 0)
                n_el = lf.get("n_eligible", 0)
                added   = lf.get("tags_added_by_llm", {})
                removed = lf.get("tags_removed_by_llm", {})
                lines.append(
                    f"**LLM faithfulness:** {n_ov}/{n_el} failure records overridden "
                    f"({rate:.1%} override rate)."
                )
                if added:
                    lines.append(f" Tags added by LLM: {dict(added)}.")
                if removed:
                    lines.append(f" Tags removed by LLM: {dict(removed)}.")
                lines.append("\n\n")

        elif layer == "H":
            n_sig = data.get("n_significant", 0)
            n_tot = data.get("n_signals_tested", 0)
            ranked = data.get("ranked_by_effect", [])
            lines.append(f"**Layer H — Signal Discrimination:** {n_sig}/{n_tot} signals significant.\n\n")
            if ranked:
                lines.append("| Signal | |r_rb| | Effect | Significant? |\n")
                lines.append("|--------|------:|--------|-------------:|\n")
                for row in ranked[:5]:
                    sig_flag = "YES" if row["significant_corrected"] else "no"
                    lines.append(f"| {row['signal']} | {row['abs_r']:.3f} | {row['effect_size_label']} | {sig_flag} |\n")
                lines.append("\n")

        elif layer == "I":
            sev = data.get("variance_flag_severity", "unknown")
            dom = data.get("dominant_value_fraction", 0)
            lines.append(
                f"**Layer I — Calibration:** Variance flag={sev}, "
                f"dominant value fraction={dom:.1%}.\n\n"
            )

        elif layer == "J":
            tc = len(data.get("tag_confirmed", []))
            td = len(data.get("tag_direction_only", []))
            gc = len(data.get("geo_confirmed", []))
            gd = len(data.get("geo_direction_only", []))
            llm_tags = sorted(data.get("llm_only_tags", {}).keys())
            lines.append(
                f"**Layer J — Tag Signal Traceability:** "
                f"Tag-level: {tc} confirmed, {td} direction-only. "
                f"Geo-level: {gc} confirmed, {gd} direction-only. "
                f"LLM-only tags (no testable hypothesis): {', '.join(llm_tags)}.\n\n"
            )

        elif layer == "K":
            n_wr = data.get("n_with_retrieval_data", 0)
            ms   = data.get("max_similarity", {}).get("mean")
            lines.append(
                f"**Layer K — Retrieval Quality:** {n_wr} records with retrieval data. "
                f"Mean max_similarity={ms}.\n\n"
            )

    sanity_path = os.path.join(output_dir, "jsons", "agent_eval_b_sanity.json")
    if os.path.exists(sanity_path):
        try:
            with open(sanity_path) as f:
                b_data = json.load(f)
            status = "PASS" if b_data.get("pass") else "FAIL"
            lines.append(
                f"**Layer B — Sanity:** {status} — {b_data.get('n_errors', 0)} errors, "
                f"{b_data.get('n_warnings', 0)} warnings.\n\n"
            )
        except json.JSONDecodeError:
            pass

    kappa_path = os.path.join(output_dir, "jsons", "agent_eval_e_kappa.json")
    if os.path.exists(kappa_path):
        try:
            with open(kappa_path) as f:
                e_data = json.load(f)
            k_val = e_data.get("kappa")
            status = e_data.get("status", "unknown")
            if k_val is not None:
                lines.append(
                    f"**Layer E — Human-Agent Kappa:** kappa={k_val} "
                    f"({e_data.get('interpretation')}), n_paired={e_data.get('n_paired')}.\n\n"
                )
            else:
                lines.append(f"**Layer E — Human-Agent Kappa:** {status} — {e_data.get('message', '')}\n\n")
        except json.JSONDecodeError:
            pass

    _console_block(lines, "agent", console_outputs)
    lines.append("\n---\n")

    # Performance evaluation
    lines.append("## 6. Performance Evaluation\n")
    perf_path = os.path.join(output_dir, "jsons", "performance_eval_results.json")
    if os.path.exists(perf_path):
        with open(perf_path) as f:
            perf = json.load(f)
        ov = perf.get("overall", {})
        lines.append(
            f"- **Images processed**: {perf.get('n_images', '—')}\n"
            f"- **Wall time**: {perf.get('wall_time_min', '—')} min "
            f"({perf.get('wall_time_s', '—')} s)\n"
            f"- **Throughput**: {perf.get('throughput_per_hour', '—')} images / hour\n"
            f"- **Paused gaps excluded**: {perf.get('n_paused_gaps', 0)} "
            f"(gaps ≥ 60 s treated as pipeline pauses)\n\n"
        )
        if ov:
            lines.append("**Per-image latency (seconds):**\n\n")
            lines.append("| Stat | Value |\n|------|------:|\n")
            for stat in ["mean", "median", "std", "min", "p25", "p75", "p95", "p99", "max"]:
                lines.append(f"| {stat} | {ov.get(stat, '—')} |\n")
            lines.append("\n")
        by_route = perf.get("by_route", {})
        if by_route:
            lines.append("**Latency by routing path:**\n\n")
            lines.append("| Route | n | Mean (s) | Median (s) | p95 (s) |\n")
            lines.append("|-------|--:|---------:|-----------:|--------:|\n")
            for route, st in sorted(by_route.items()):
                lines.append(
                    f"| {route} | {st.get('n', '—')} | {st.get('mean', '—')} "
                    f"| {st.get('median', '—')} | {st.get('p95', '—')} |\n"
                )
            lines.append("\n")
    else:
        lines.append("_performance_eval_results.json not found. Run `python -m evaluation.performance_eval` to generate._\n")

    _console_block(lines, "performance", console_outputs)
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
        ("latency_histogram.png", "Latency histogram"),
        ("latency_by_route.png", "Latency by route"),
        ("latency_cumulative.png", "Cumulative latency"),
    ]
    for fname, caption in figure_files:
        if os.path.exists(os.path.join(output_dir, "plots", fname)):
            lines.append(f"![{caption}](plots/{fname})\n\n*{caption}*\n\n")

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
    parser.add_argument("--skip-agent", action="store_true", help="Skip agent pipeline evaluation")
    parser.add_argument("--skip-performance", action="store_true", help="Skip performance evaluation")
    parser.add_argument("--reviews", default="", help="Path to review_actions.json (for Layer E kappa)")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    results: dict[str, bool | None] = {}
    console_outputs: dict[str, str] = {}
    t0 = time.time()

    common_argv = ["--batch", args.batch, "--output-dir", args.output_dir]

    # 1. Probe quality
    if not args.skip_probe:
        _section("1 / 4  Probe Quality Evaluation")
        probe_argv = common_argv + ["--probe-bank", args.probe_bank, "--hidden-dim", str(args.hidden_dim)]
        results["probe"], console_outputs["probe"] = _run_module("probe", probe_argv)
    else:
        print("[Evaluation] Skipping probe evaluation.")
        results["probe"] = None

    # 2. Geometry evaluation
    if not args.skip_geometry:
        _section("2 / 4  Geometry Evaluation")
        results["geometry"], console_outputs["geometry"] = _run_module("geometry", common_argv)
    else:
        print("[Evaluation] Skipping geometry evaluation.")
        results["geometry"] = None

    # 3. Distribution analysis
    if not args.skip_distribution:
        _section("3 / 4  Failure Mode Distribution Analysis")
        results["distribution"], console_outputs["distribution"] = _run_module("distribution", common_argv)
    else:
        print("[Evaluation] Skipping distribution analysis.")
        results["distribution"] = None

    # 4. Sensitivity analysis
    if not args.skip_sensitivity:
        _section("4 / 4  Threshold Sensitivity Analysis")
        results["sensitivity"], console_outputs["sensitivity"] = _run_module("sensitivity", common_argv)
    else:
        print("[Evaluation] Skipping sensitivity analysis.")
        results["sensitivity"] = None

    # 5. Agent pipeline evaluation (Layers A-K)
    if not args.skip_agent:
        _section("Agent Pipeline Evaluation (Layers A-K)")
        agent_argv = common_argv[:]
        if args.reviews:
            agent_argv += ["--reviews", args.reviews]
        results["agent"], console_outputs["agent"] = _run_module("agent", agent_argv)
    else:
        print("[Evaluation] Skipping agent pipeline evaluation.")
        results["agent"] = None

    # 6. Performance evaluation
    if not args.skip_performance:
        _section("Performance Evaluation")
        results["performance"], console_outputs["performance"] = _run_module("performance", common_argv)
    else:
        print("[Evaluation] Skipping performance evaluation.")
        results["performance"] = None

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

    _write_report(args.output_dir, console_outputs)
    _write_summary_csv(args.output_dir)
    print(f"[Evaluation] Outputs written to: {args.output_dir}/")


if __name__ == "__main__":
    main()
