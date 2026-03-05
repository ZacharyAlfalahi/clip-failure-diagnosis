# Design Document

## Dashboard Views

### 1. Queue View (default)
Events routed for human review, sorted by confidence (lowest first). Each card shows: event ID, proposed tags as pills, confidence score bar, route reason, object/category stats.

### 2. Event Detail View
Full image placeholder, segmentation stats (object count, avg area, scene density, categories), proposed tags with evidence panel (retrieved similar events as mini-cards with similarity scores), approve/modify/reject controls, notes field.

### 3. Audit Log
Table of all review actions with timestamp, reviewer, event ID, action (approved/modified/rejected), original tags, final tags, and notes.

### 4. Evaluation Report
Metrics dashboard: acceptance rate, tag consistency (Jaccard across similar events), workload reduction (% auto-accepted), invalid output rate, breakdown by tag, events by state.

## Data Schemas

See `data/schemas.py` for Pydantic models: `Event`, `TagProposal`, `ReviewAction`, `Features`, `RetrievedNeighbour`, `Provenance`.

### Controlled Vocabulary
```
CROWDED_SCENE, SPARSE_SCENE, NEAR_DUPLICATE, RARE_COMPOSITION,
HIGH_DENSITY, LOW_DENSITY, SINGLE_DOMINANT_OBJECT, MULTI_CATEGORY,
UNIFORM_SCALE, MIXED_SCALE, OCCLUDED_OBJECTS, SMALL_OBJECTS_DOMINANT
```

## Evaluation Harness

### Validation (`harness.py`)
- Schema validation against Pydantic models
- Vocabulary compliance (all tags in controlled vocabulary)
- Evidence grounding (all evidence IDs exist in dataset)
- Confidence bounds (0.0 to 1.0)

### Metrics (`metrics.py`)
- **Acceptance rate**: % approved without modification
- **Tag consistency**: Average Jaccard similarity across neighbours
- **Workload reduction**: % auto-accepted events
- **Invalid output rate**: % failing validation

## Mock Data

`generate_mock.py` creates 100 events with:
- Randomised COCO-like annotation stats (object counts, bbox areas, categories)
- Heuristic tag proposals (e.g., >10 objects → CROWDED_SCENE)
- Simulated retrieval neighbours (matched by similar object counts)
- Routing: ~60% auto-accept, ~30% human-review, ~10% edge-case

## Integration Path

When teammates deliver real pipeline outputs:
1. Replace `events.json` with actual pipeline output
2. Update `image_path` to point to real COCO images
3. CLIP embeddings replace heuristic similarity scores
4. LLM-generated evidence summaries replace template strings
