"""
Quick diagnostic: summarise agentic routing decisions from batch_results.json

Run with:
    python inspect_results.py
    python inspect_results.py --batch path/to/batch_results.json
"""

import csv
import json
import argparse
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", default="batch_results.json")
    args = parser.parse_args()

    data = json.loads(Path(args.batch).read_text())
    results = data.get("results", [])
    summary = data.get("summary", {})

    # CSV rows collected throughout; written at the end
    csv_rows: list[dict] = []

    print(f"\n{'='*55}")
    print(f"  Batch Results Summary")
    print(f"{'='*55}")
    print(f"  Total images   : {summary.get('total', len(results))}")
    print(f"  Failures       : {summary.get('failures', '?')}")
    print(f"  Successes      : {summary.get('successes', '?')}")
    print(f"  Errors         : {summary.get('errors', '?')}")

    for key, val in [
        ("total_images",  summary.get("total", len(results))),
        ("failures",      summary.get("failures", "?")),
        ("successes",     summary.get("successes", "?")),
        ("errors",        summary.get("errors", "?")),
    ]:
        csv_rows.append({"section": "summary", "key": key, "count": val, "pct": ""})

    failures = [r for r in results if r.get("is_failure_candidate")]
    successes = [r for r in results if not r.get("is_failure_candidate") and r.get("route") != "error"]

    # ----------------------------------------------------------------
    # Agentic routing breakdown
    # ----------------------------------------------------------------
    print(f"\n{'─'*55}")
    print(f"  Agentic Routing (failures only)")
    print(f"{'─'*55}")

    route_counts = Counter(r.get("route", "unknown") for r in failures)
    for route, count in sorted(route_counts.items(), key=lambda x: -x[1]):
        pct = count / len(failures) * 100 if failures else 0
        print(f"  {route:<22} {count:>4}  ({pct:.1f}%)")
        csv_rows.append({"section": "routing", "key": route, "count": count, "pct": round(pct, 1)})

    # ----------------------------------------------------------------
    # Agent decision breakdown
    # ----------------------------------------------------------------
    print(f"\n{'─'*55}")
    print(f"  Agent Decisions (failures only)")
    print(f"{'─'*55}")

    decision_counts = Counter(
        (r.get("agent_result") or {}).get("decision", "no_agent")
        for r in failures
    )
    for decision, count in sorted(decision_counts.items(), key=lambda x: -x[1]):
        pct = count / len(failures) * 100 if failures else 0
        print(f"  {decision:<26} {count:>4}  ({pct:.1f}%)")
        csv_rows.append({"section": "agent_decisions", "key": decision, "count": count, "pct": round(pct, 1)})

    # ----------------------------------------------------------------
    # Annotation states
    # ----------------------------------------------------------------
    print(f"\n{'─'*55}")
    print(f"  Annotation States (all images)")
    print(f"{'─'*55}")

    state_counts = Counter(r.get("annotation_state", "unknown") for r in results)
    for state, count in sorted(state_counts.items(), key=lambda x: -x[1]):
        pct = count / len(results) * 100 if results else 0
        print(f"  {state:<26} {count:>4}  ({pct:.1f}%)")
        csv_rows.append({"section": "annotation_states", "key": state, "count": count, "pct": round(pct, 1)})

    # ----------------------------------------------------------------
    # Geometry breakdown (failures only)
    # ----------------------------------------------------------------
    print(f"\n{'─'*55}")
    print(f"  Geometry Classification (failures only)")
    print(f"{'─'*55}")

    geo_counts = Counter(
        (r.get("interpretability") or {}).get("geometry_failure_type", "no_interp")
        for r in failures
    )
    for geo, count in sorted(geo_counts.items(), key=lambda x: -x[1]):
        pct = count / len(failures) * 100 if failures else 0
        print(f"  {geo:<26} {count:>4}  ({pct:.1f}%)")
        csv_rows.append({"section": "geometry", "key": geo, "count": count, "pct": round(pct, 1)})

    # ----------------------------------------------------------------
    # Failure layer distribution
    # ----------------------------------------------------------------
    print(f"\n{'─'*55}")
    print(f"  Failure Layer Distribution (failures only)")
    print(f"{'─'*55}")

    layer_counts = Counter(
        (r.get("interpretability") or {}).get("failure_layer")
        for r in failures
    )
    none_count = layer_counts.pop(None, 0)
    for layer in sorted(layer_counts.keys()):
        count = layer_counts[layer]
        pct = count / len(failures) * 100 if failures else 0
        bar = "█" * int(pct / 2)
        print(f"  Layer {layer:<2}  {count:>4}  ({pct:.1f}%)  {bar}")
        csv_rows.append({"section": "failure_layer", "key": f"layer_{layer}", "count": count, "pct": round(pct, 1)})
    if none_count:
        pct = none_count / len(failures) * 100 if failures else 0
        print(f"  None      {none_count:>4}  ({pct:.1f}%)  (probing inconclusive)")
        csv_rows.append({"section": "failure_layer", "key": "none_inconclusive", "count": none_count, "pct": round(pct, 1)})

    # ----------------------------------------------------------------
    # Tag breakdown (failures only)
    # ----------------------------------------------------------------
    print(f"\n{'─'*55}")
    print(f"  Failure Mode Tags (failures only)")
    print(f"{'─'*55}")

    tag_counts: Counter = Counter()
    for r in failures:
        diagnosis = r.get("failure_diagnosis") or {}
        for tag in diagnosis.get("tags", []):
            tag_counts[tag] += 1

    if tag_counts:
        for tag, count in tag_counts.most_common():
            pct = count / len(failures) * 100 if failures else 0
            print(f"  {tag:<26} {count:>4}  ({pct:.1f}%)")
            csv_rows.append({"section": "tags", "key": tag, "count": count, "pct": round(pct, 1)})
    else:
        print("  No tags found in failure_diagnosis.")

    # ----------------------------------------------------------------
    # Severity distribution
    # ----------------------------------------------------------------
    print(f"\n{'─'*55}")
    print(f"  Severity Distribution (failures only)")
    print(f"{'─'*55}")

    severities = [
        float((r.get("failure_diagnosis") or {}).get("severity", 0))
        for r in failures
        if (r.get("failure_diagnosis") or {}).get("severity") is not None
    ]
    if severities:
        import statistics
        print(f"  Mean   : {statistics.mean(severities):.3f}")
        print(f"  Median : {statistics.median(severities):.3f}")
        print(f"  Min    : {min(severities):.3f}")
        print(f"  Max    : {max(severities):.3f}")
        high = sum(1 for s in severities if s >= 0.7)
        med  = sum(1 for s in severities if 0.4 <= s < 0.7)
        low  = sum(1 for s in severities if s < 0.4)
        print(f"  High (≥0.7)  : {high}")
        print(f"  Medium (0.4–0.7): {med}")
        print(f"  Low (<0.4)   : {low}")
        for key, val in [
            ("mean",   round(statistics.mean(severities), 3)),
            ("median", round(statistics.median(severities), 3)),
            ("min",    round(min(severities), 3)),
            ("max",    round(max(severities), 3)),
            ("high_ge_0.7",    high),
            ("medium_0.4_0.7", med),
            ("low_lt_0.4",     low),
        ]:
            csv_rows.append({"section": "severity", "key": key, "count": val, "pct": ""})

    # ----------------------------------------------------------------
    # Sample failure
    # ----------------------------------------------------------------
    print(f"\n{'─'*55}")
    print(f"  Sample Failure Record")
    print(f"{'─'*55}")

    sample = next((r for r in failures if r.get("interpretability")), None)
    if sample:
        interp = sample.get("interpretability", {})
        agent = sample.get("agent_result") or {}
        signals = sample.get("model_signals") or {}
        features = sample.get("features") or {}
        print(f"  Image          : {Path(sample['image_path']).name}")
        print(f"  GT label       : {features.get('ground_truth_label', '?')}")
        print(f"  Route          : {sample.get('route', '?')}")
        print(f"  Geometry       : {interp.get('geometry_failure_type', '?')}")
        print(f"  Failure layer  : {interp.get('failure_layer', '?')}")
        print(f"  CLIP confidence: {signals.get('clip_confidence', 0):.3f}")
        print(f"  CLIP entropy   : {signals.get('clip_entropy', 0):.3f}")
        print(f"  Agent decision : {agent.get('decision', '?')}")
        print(f"  Agent reasoning: {(agent.get('reasoning') or '')[:120]}...")
        diagnosis = sample.get("failure_diagnosis") or {}
        print(f"  Tags           : {diagnosis.get('tags', [])}")
        print(f"  Severity       : {diagnosis.get('severity', '?')}")
        print(f"  Remediation    : {(interp.get('remediation_summary') or '')[:120]}...")

    print(f"\n{'='*55}\n")

    csv_path = Path("inspect_results.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["section", "key", "count", "pct"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Results saved to '{csv_path}'.")


if __name__ == "__main__":
    main()