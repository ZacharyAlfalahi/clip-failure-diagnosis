"""Performance Evaluation
========================
Derives per-image latency and pipeline throughput from the timestamps
recorded in batch_results.json.  No pipeline re-run is needed.

Methodology
-----------
Each record in batch_results.json carries a second-resolution UTC timestamp
written immediately after processing.  The gap between consecutive timestamps
is a proxy for per-image processing time.  Gaps >= 60 s are treated as
pipeline pauses (startup, disk flush, model loading between restarts) and
excluded from latency statistics.

Outputs
-------
  jsons/performance_eval_results.json  — all computed metrics
  plots/latency_histogram.png          — latency distribution
  plots/latency_by_route.png           — box plot by routing path
  plots/latency_cumulative.png         — cumulative wall-clock throughput

Route labels used in plots
--------------------------
  Stage 1 (known)   — known_failure: history-pool auto-tag, no LLM call
  Stage 2 (LLM)     — rag_diagnosis: RAG + llama3.2 diagnosis
  Stage 3 (novel)   — novel_failure: escalated to human review
  Success path      — no agent (failure_diagnosis is None)

Usage:
    python -m evaluation.performance_eval
    python -m evaluation.performance_eval --batch batch_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from datetime import datetime, timezone
from collections import defaultdict


# ── Data loading ─────────────────────────────────────────────────────────────

def _load_batch(path: str) -> list[dict]:
    if not os.path.exists(path):
        print(f"  '{path}' not found. Run the pipeline first.")
        return []
    with open(path) as f:
        raw = json.load(f)
    return raw.get("results", raw) if isinstance(raw, dict) else raw


# ── Latency computation ───────────────────────────────────────────────────────

_PAUSE_THRESHOLD_S = 60.0   # gaps above this are pipeline pauses, not latency
_ROUTE_LABELS = {
    "known_failure":  "Stage 1 (known)",
    "rag_diagnosis":  "Stage 2 (LLM)",
    "novel_failure":  "Stage 3 (novel)",
    None:             "Success path",
    "unknown":        "Success path",
    "interpretability": "Stage 2 (rule fallback)",
}


def _route(rec: dict) -> str:
    ar = rec.get("agent_result") or {}
    raw = ar.get("route") or None
    return _ROUTE_LABELS.get(raw, f"other ({raw})")


def compute_latency(records: list[dict]) -> dict:
    """
    Compute per-image latency from timestamp gaps.

    Returns a dict with:
      overall   — dict of summary stats over all valid gaps
      by_route  — dict of {route_label: [gap_s]} (only valid gaps)
      wall_time — total wall-clock seconds from first to last timestamp
      throughput_per_hour — images / hour based on wall time
      n_valid   — number of valid inter-record gaps used
      n_paused  — number of gaps excluded as pauses
    """
    timestamps: list[tuple[datetime, str]] = []
    for rec in records:
        ts = rec.get("timestamp")
        if ts:
            try:
                timestamps.append((datetime.fromisoformat(ts), _route(rec)))
            except ValueError:
                pass

    if len(timestamps) < 2:
        return {}

    timestamps.sort(key=lambda x: x[0])

    gaps_all: list[float] = []
    gaps_by_route: dict[str, list[float]] = defaultdict(list)
    n_paused = 0

    for i in range(len(timestamps) - 1):
        t_cur, route_label = timestamps[i]
        t_next, _ = timestamps[i + 1]
        gap = (t_next - t_cur).total_seconds()
        if gap >= _PAUSE_THRESHOLD_S:
            n_paused += 1
            continue
        gaps_all.append(gap)
        gaps_by_route[route_label].append(gap)

    if not gaps_all:
        return {}

    def _stats(vals: list[float]) -> dict:
        s = sorted(vals)
        n = len(s)
        return {
            "n":      n,
            "mean":   round(statistics.mean(s), 3),
            "median": round(statistics.median(s), 3),
            "std":    round(statistics.stdev(s) if n > 1 else 0.0, 3),
            "min":    round(s[0], 3),
            "p25":    round(s[max(0, int(0.25 * n) - 1)], 3),
            "p75":    round(s[min(n - 1, int(0.75 * n))], 3),
            "p95":    round(s[min(n - 1, int(0.95 * n))], 3),
            "p99":    round(s[min(n - 1, int(0.99 * n))], 3),
            "max":    round(s[-1], 3),
        }

    wall_s = (timestamps[-1][0] - timestamps[0][0]).total_seconds()
    n_images = len(timestamps)
    throughput = round(n_images / (wall_s / 3600), 1) if wall_s > 0 else 0.0

    return {
        "overall":              _stats(gaps_all),
        "by_route":             {r: _stats(v) for r, v in gaps_by_route.items()},
        "wall_time_s":          round(wall_s, 1),
        "wall_time_min":        round(wall_s / 60, 1),
        "throughput_per_hour":  throughput,
        "n_images":             n_images,
        "n_valid_gaps":         len(gaps_all),
        "n_paused_gaps":        n_paused,
        # raw gaps kept for plotting (not written to JSON)
        "_raw_gaps":            gaps_all,
        "_raw_by_route":        dict(gaps_by_route),
        "_timestamps":          [t.isoformat() for t, _ in timestamps],
    }


# ── Console summary ───────────────────────────────────────────────────────────

def print_summary(result: dict) -> None:
    if not result:
        print("  No latency data available.")
        return

    ov = result["overall"]
    print(f"\n=== LATENCY SUMMARY ({result['n_valid_gaps']} valid gaps) ===\n")
    print(f"  Wall time          : {result['wall_time_min']:.1f} min "
          f"({result['wall_time_s']:.0f} s)")
    print(f"  Images processed   : {result['n_images']}")
    print(f"  Throughput         : {result['throughput_per_hour']:.1f} images / hour")
    print(f"  Paused gaps skipped: {result['n_paused_gaps']}")
    print()
    print(f"  Per-image latency (s):")
    print(f"    mean   {ov['mean']:.2f}   median {ov['median']:.2f}   "
          f"std {ov['std']:.2f}")
    print(f"    p25  {ov['p25']:.2f}   p75  {ov['p75']:.2f}   "
          f"p95 {ov['p95']:.2f}   p99 {ov['p99']:.2f}")
    print()
    print(f"  {'Route':<26} {'n':>5}  {'mean':>6}  {'median':>7}  {'p95':>6}")
    print(f"  {'-'*26}  {'-'*5}  {'-'*6}  {'-'*7}  {'-'*6}")
    for route, st in sorted(result["by_route"].items()):
        print(f"  {route:<26} {st['n']:>5}  {st['mean']:>6.2f}  "
              f"{st['median']:>7.2f}  {st['p95']:>6.2f}")


# ── Plots ─────────────────────────────────────────────────────────────────────

_ROUTE_COLORS = {
    "Stage 1 (known)":       "#16a34a",
    "Stage 2 (LLM)":         "#7c3aed",
    "Stage 2 (rule fallback)": "#6366f1",
    "Stage 3 (novel)":       "#dc2626",
    "Success path":          "#2563eb",
}


def plot_latency_histogram(result: dict, output_dir: str) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  matplotlib not available — skipping latency_histogram.png")
        return None

    gaps = result.get("_raw_gaps", [])
    if not gaps:
        return None

    ov = result["overall"]
    fig, ax = plt.subplots(figsize=(8, 4))

    bins = np.arange(0, min(max(gaps) + 2, 62), 1)
    ax.hist(gaps, bins=bins, color="#6366f1", alpha=0.75, edgecolor="white", linewidth=0.4)

    for val, label, color, ls in [
        (ov["mean"],   f"mean {ov['mean']:.1f}s",   "#ef4444", "--"),
        (ov["median"], f"median {ov['median']:.1f}s", "#f59e0b", "-"),
        (ov["p95"],    f"p95 {ov['p95']:.1f}s",     "#16a34a", ":"),
    ]:
        ax.axvline(val, color=color, linestyle=ls, linewidth=1.5, label=label)

    ax.set_xlabel("Per-image latency (seconds)", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Pipeline Latency Distribution", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, min(max(gaps) + 2, 62))
    fig.tight_layout()

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "latency_histogram.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def plot_latency_by_route(result: dict, output_dir: str) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available — skipping latency_by_route.png")
        return None

    by_route = result.get("_raw_by_route", {})
    if not by_route:
        return None

    # Sort by median latency descending
    sorted_routes = sorted(by_route.items(), key=lambda x: statistics.median(x[1]), reverse=True)
    labels = [r for r, _ in sorted_routes]
    data   = [v for _, v in sorted_routes]
    colors = [_ROUTE_COLORS.get(r, "#94a3b8") for r in labels]

    fig, ax = plt.subplots(figsize=(8, 4))
    bp = ax.boxplot(
        data, vert=True, patch_artist=True,
        medianprops=dict(color="white", linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker=".", markersize=3, alpha=0.4),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    # Annotate with n and median
    for i, (route, vals) in enumerate(sorted_routes, 1):
        med = statistics.median(vals)
        ax.text(i, med + 0.5, f"n={len(vals)}\nmed={med:.1f}s",
                ha="center", va="bottom", fontsize=7.5, color="#374151")

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=9, rotation=10, ha="right")
    ax.set_ylabel("Latency (seconds)", fontsize=10)
    ax.set_title("Per-image Latency by Routing Path", fontsize=12, fontweight="bold")
    ax.set_ylim(0, None)
    fig.tight_layout()

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "latency_by_route.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")
    return path



def plot_latency_cumulative(result: dict, output_dir: str) -> str | None:
    """Cumulative images processed over wall-clock time."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available — skipping latency_cumulative.png")
        return None

    raw_ts = result.get("_timestamps", [])
    if len(raw_ts) < 2:
        return None

    times = [datetime.fromisoformat(t) for t in raw_ts]
    times.sort()
    t0 = times[0]
    x_min = [(t - t0).total_seconds() / 60 for t in times]
    y_count = list(range(1, len(times) + 1))

    # Ideal throughput line (if constant at overall mean latency)
    mean_s = result["overall"]["mean"]
    x_ideal = [0, x_min[-1]]
    y_ideal = [0, x_min[-1] * 60 / mean_s]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x_min, y_count, color="#6366f1", linewidth=1.5, label="Actual throughput")
    ax.plot(x_ideal, y_ideal, color="#94a3b8", linewidth=1, linestyle="--",
            label=f"Ideal (const. {mean_s:.1f}s/img)")

    ax.set_xlabel("Wall-clock time (minutes)", fontsize=10)
    ax.set_ylabel("Images processed", fontsize=10)
    ax.set_title("Cumulative Pipeline Throughput", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, x_min[-1])
    ax.set_ylim(0, len(times) * 1.05)
    fig.tight_layout()

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    path = os.path.join(output_dir, "plots", "latency_cumulative.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")
    return path
    


# ── Persistence ───────────────────────────────────────────────────────────────

def _serialisable(result: dict) -> dict:
    """Strip private _raw_* keys before writing JSON."""
    return {k: v for k, v in result.items() if not k.startswith("_")}


def save_results(result: dict, output_dir: str) -> str:
    os.makedirs(os.path.join(output_dir, "jsons"), exist_ok=True)
    path = os.path.join(output_dir, "jsons", "performance_eval_results.json")
    with open(path, "w") as f:
        json.dump(_serialisable(result), f, indent=2)
    print(f"Results saved to '{path}'.")
    return path


# ── Entry point ───────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Performance evaluation from timestamps.")
    parser.add_argument("--batch",      default="batch_results.json")
    parser.add_argument("--output-dir", default="evaluation_outputs")
    args = parser.parse_args(argv)

    records = _load_batch(args.batch)
    if not records:
        return

    print(f"Loaded {len(records)} records from '{args.batch}'.")

    result = compute_latency(records)
    if not result:
        print("  Not enough timestamp data to compute latency.")
        return

    print_summary(result)
    save_results(result, args.output_dir)
    plot_latency_histogram(result, args.output_dir)
    plot_latency_by_route(result, args.output_dir)
    plot_latency_cumulative(result, args.output_dir)


if __name__ == "__main__":
    main()
