# SWEGP — Human Review Dashboard & Evaluation Harness

## What This Is

A Streamlit dashboard for reviewing and evaluating the SWEGP pipeline's image annotation outputs. Two responsibilities:

1. **Human Review Dashboard** — A queue-based interface where reviewers inspect pipeline-proposed tags, view evidence (similar events retrieved by the pipeline), and approve, modify, or reject annotations.

2. **Evaluation Harness** — Automated validation of pipeline outputs (schema conformance, vocabulary compliance, evidence grounding) plus metrics computation (acceptance rate, tag consistency, workload reduction).

## Quick Start

```bash
cd swegp
pip install -r dashboard/requirements.txt
python -m dashboard.mock_data.generate_mock   # generates 100 mock events
streamlit run dashboard/app.py                 # launches on localhost:8501
```

## Dashboard Views

| View | What It Shows |
|------|---------------|
| **Queue** | Events routed for human review, sorted by confidence (lowest first). Each card displays the event ID, proposed tags, confidence bar, and object/category stats. |
| **Event Detail** | Full view of a single event: image placeholder, segmentation stats, proposed tags with evidence panel (retrieved similar events as mini-cards), approve/modify/reject controls. |
| **Audit Log** | Chronological table of all review actions — who reviewed what, when, and what changed. |
| **Evaluation** | Metrics dashboard: acceptance rate, tag consistency (Jaccard), workload reduction, invalid output rate, tag distribution, state breakdown. |

## Controlled Vocabulary

The pipeline proposes tags from this fixed set:

```
CROWDED_SCENE        SPARSE_SCENE          NEAR_DUPLICATE
RARE_COMPOSITION     HIGH_DENSITY          LOW_DENSITY
SINGLE_DOMINANT_OBJECT  MULTI_CATEGORY     UNIFORM_SCALE
MIXED_SCALE          OCCLUDED_OBJECTS      SMALL_OBJECTS_DOMINANT
```

## Mock Data

Currently running on 100 simulated events derived from COCO-like annotation statistics. The mock generator (`mock_data/generate_mock.py`) produces realistic object counts, bounding box areas, category distributions, and heuristic tag proposals. Routing: ~60% auto-accepted, ~30% human-review, ~10% edge-case.

When the upstream pipeline is ready, replace `mock_data/events.json` with real pipeline output — the schema is identical.

## Integration With Pipeline

The dashboard consumes a single `events.json` file. To swap in real data:

1. Pipeline outputs events matching the schema in `data/schemas.py`
2. Drop the JSON at `mock_data/events.json` (or update the path in `app.py`)
3. Image paths should point to actual COCO images for the detail view
4. CLIP similarity scores replace the heuristic neighbour matching
5. LLM-generated evidence summaries replace the template strings

No code changes needed — just data.
