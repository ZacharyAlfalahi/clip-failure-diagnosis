# Dashboard

A Streamlit dashboard for reviewing, diagnosing, and triaging CLIP misclassification failures. Displays output from the interpretability and agentic routing pipeline.

---

## Running

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501`. Requires `events.json` and `batch_results.json` in the project root. Optionally reads `probe_bank.pkl` and `entanglement_scores.json` for the Overview and Analytics tabs.

---

## Tabs

### Overview
Landing page. Shows four summary metrics (total images, failure count, OOD vs boundary split, strongest failure signal layer) and plain-English descriptions of what each tab does. Reads failure counts from `batch_results.json` and layer accuracy from `entanglement_scores.json`.

### Failure Review
Paginated grid of all failure events (20 per page). Each card shows the image, event ID, annotation state badge, geometry badge (OOD/BOUNDARY), failure layer chip, and a severity-coded border (red for high severity, amber for medium). Inline buttons accept, reject, or open a case directly from the grid.

Clicking a card opens the detail page which shows:
- Failure type, failure layer, neighbourhood purity
- Geometry explanation with mangled class IDs automatically cleaned
- "Why this matters" callout: plain-English explanation of what the failure means and what to fix first
- Prioritised remediation steps
- Agentic routing trace (Stage 1: known failure, Stage 2: RAG diagnosis, Stage 3: novel failure)
- LLM causal summary (if Ollama was running during the pipeline)
- CLIP confidence signals with pass/fail indicators
- Agent decision and human review panel

### Failure Library
All failures grouped by tag type. Each tag section shows a description of the tag, a high-severity count, and up to 20 failure records with their full causal summaries. Each record has an Open button to navigate directly to its detail page. A "View in Failure Review" button pre-filters the queue to that tag.

### Analytics
Charts and tables across all 1,000 images:
- **Failure Geometry** — pie chart showing OOD vs BOUNDARY split with explanation
- **Failure Layer Distribution** — bar chart of which ViT layer has strongest failure signal per image
- **Failure Mode Tags** — bar chart and table of tag frequencies with percentage of failures
- **Agentic Routing** — table of route distribution (rag_diagnosis / known_failure / novel_failure / interpretability)
- **Severity Distribution** — high/medium/low counts with mean and median
- **Cross-Layer Similarity vs Probe Accuracy** — scatter plot of the entanglement-probing correlation (r = -0.61, p = 0.047) with trend line and layer labels

### Audit Log
Chronological log of all human review actions. Shows reviewer name, timestamp, action, and resulting tags. Exportable as CSV.

---

## Sidebar Filters (Failure Review tab)

| Filter | What it does |
|--------|-------------|
| Search | Matches event ID, tag name, or category |
| Failure geometry | Filter to OOD, BOUNDARY, AMBIGUOUS, or UNKNOWN |
| Failure layer | Filter to a specific ViT layer (0-11) or inconclusive cases |
| Severity | High (>=0.70), Medium (0.40-0.70), Low (<0.40) |
| Failure tags | Multi-select from controlled vocabulary |
| Agent decision | Filter by routing decision |
| Review state | Filter by annotation state |
| Reviewer action | Filter by human review action |
| Confidence range | Slider on agent confidence |
| Sort | Triage priority / Severity / Confidence / Failure layer |

---

## Structure

```
dashboard/
├── app.py                    # Streamlit entry point, tab routing
├── agent.py                  # 3-stage agentic routing logic
├── config.py                 # Design tokens, colours, pipeline gate thresholds
│
├── components/
│   ├── overview.py           # Overview tab
│   ├── grid_view.py          # Paginated failure grid with inline actions
│   ├── detail_page.py        # Full event detail view
│   ├── sidebar_filters.py    # Filter and sort controls
│   ├── analytics.py          # Analytics tab with charts
│   ├── failure_library.py    # Failures grouped by tag
│   ├── audit_log.py          # Reviewer action log
│   ├── entanglement_view.py  # Probing-entanglement scatter plot
│   ├── probing_view.py       # Layer probe accuracy chart
│   ├── tag_review.py         # Human review action panel
│   ├── change_history.py     # Per-event change log
│   ├── evidence_panel.py     # Retrieved failure neighbours display
│   ├── event_viewer.py       # Tag pill rendering
│   ├── batch_actions.py      # Bulk accept/reject actions
│   └── progress_bar.py       # Review progress indicator
│
├── data/
│   ├── schemas.py            # Pydantic Event schema
│   └── store.py              # EventStore: load, filter, persist reviews
│
└── evaluation/
    ├── metrics.py            # Evaluation metric computation
    ├── baselines.py          # Baseline comparisons
    ├── harness.py            # Evaluation harness
    ├── comparison.py         # Results comparison
    └── report.py             # Evaluation report generation
```

---

## Data Files Required

| File | Source | Description |
|------|--------|-------------|
| `events.json` | `pipeline_to_dashboard.py` | Pydantic-validated event records |
| `batch_results.json` | `pipeline.py` | Raw pipeline output (failure counts, routing) |
| `entanglement_scores.json` | `interpretability/probing.py` | Layer accuracies and correlation results |
| `probe_bank.pkl` | `interpretability/probing.py` | Trained layer probes (optional fallback) |
| `images/` | `imagenet_a_loader.py` | Source images (base64-encoded at display time) |

---

## Images

Images are rendered by reading the file from disk and base64-encoding it into an HTML data URI. No static file serving is required. The first load of each image encodes it; subsequent opens use `lru_cache(maxsize=512)` so repeated views are instant. If an image file is missing the card shows nothing silently.

---

## Human Review

Accepting or rejecting a case saves a `ReviewAction` to `review_actions.json` in the project root. This file persists across sessions and is read by the Audit Log tab. Accepted failures set `annotation_state` to `reviewed`; rejected failures set it to `discarded`.