# SWEGP — Human Review Dashboard & Evaluation Harness

## What This Is

A Streamlit dashboard for reviewing and evaluating the SWEGP pipeline's image annotation and failure audit outputs. Two responsibilities:

1. **Human Review Dashboard** — A queue-based interface where reviewers inspect pipeline-proposed tags, view evidence (similar events retrieved by the pipeline), and approve, modify, or reject annotations. For failure candidates it also surfaces the full model signal breakdown including GroundingDINO detection signals.

2. **Evaluation Harness** — Automated validation of pipeline outputs (schema conformance, vocabulary compliance, evidence grounding) plus metrics computation (acceptance rate, tag consistency, workload reduction).

## Quick Start

```bash
cd swegp
pip install -r requirements.txt
streamlit run dashboard/app.py        # launches on localhost:8501
```

## Dashboard Views

| View | What It Shows |
|------|---------------|
| **Queue** | Events routed for human review, sorted by confidence (lowest first). Each card displays the event ID, proposed tags, confidence bar, and object/category stats. |
| **Event Detail** | Full view of a single event: image, LLM summary, agent decision, 3-stage pipeline trace, key metrics, GroundingDINO signals panel (when available), similar neighbours, duplicate cluster (when applicable), and change history. |
| **Failure Library** | All confirmed failure events grouped by failure mode with severity distribution. |
| **Analytics** | Failure breakdown by mode, CLIP/SAM confidence distributions, GroundingDINO signal distributions (average detection confidence, count, label agreement), annotation state breakdown, route breakdown, and human acceptance rate. |
| **Evaluation** | Metrics dashboard: acceptance rate, tag consistency (Jaccard), workload reduction, invalid output rate, tag distribution, state breakdown. |
| **Audit Log** | Chronological table of all review actions — who reviewed what, when, and what changed. Exportable as CSV. |

## Controlled Vocabulary

The pipeline proposes tags from this fixed set:

```
OUT_OF_DISTRIBUTION        BOUNDARY_FAILURE          FINE_GRAINED_CONFUSION
OCCLUSION_FAILURE          SCALE_FAILURE             MULTI_MODEL_DISAGREEMENT
```

GroundingDINO signals are displayed as additional diagnostics in the detail view and analytics, but do not add new tag values.

## Integration With Pipeline

The dashboard consumes `events.json` produced by `pipeline_to_dashboard.py`. To generate it from a fresh pipeline run:

```bash
python pipeline.py                          # runs tag + audit concurrently
python pipeline_to_dashboard.py batch_results.json -o events.json --metadata image_metadata.pkl
```

The merged `batch_results.json` contains both `tag_proposal` (from the tagging pipeline) and `failure_diagnosis` / `model_signals` (from the audit pipeline) for each image. No code changes to the dashboard are needed when switching between mock and real data — the schema is identical.
