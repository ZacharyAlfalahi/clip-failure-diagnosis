"""Baseline tagging strategies for comparison against agent-orchestrated RAG."""

from __future__ import annotations

from collections import Counter

from dashboard.data.schemas import Event


def similarity_only_tags(event: Event) -> list[str]:
    """Baseline 1: majority-vote tags from retrieved neighbours.

    For each neighbour, look up its tags in the event map. Return tags
    that appear in >= 50% of neighbours. Falls back to the single most
    common tag if none meet the threshold.
    """
    if not event.retrieved_neighbours:
        return []

    tag_counts: Counter = Counter()
    neighbour_count = len(event.retrieved_neighbours)

    # Neighbours don't carry tags directly — use features to infer heuristic tags
    for n in event.retrieved_neighbours:
        inferred = _infer_tags_from_features(n.features)
        for t in inferred:
            tag_counts[t] += 1

    threshold = neighbour_count / 2
    result = [t for t, c in tag_counts.items() if c >= threshold]

    if not result and tag_counts:
        result = [tag_counts.most_common(1)[0][0]]

    return result


def similarity_only_with_event_map(
    event: Event,
    event_map: dict[str, Event],
) -> list[str]:
    """Baseline 1 (enhanced): majority-vote using actual neighbour tags.

    Uses the event_map to look up real tags for each neighbour.
    """
    if not event.retrieved_neighbours:
        return []

    tag_counts: Counter = Counter()
    neighbour_count = 0

    for n in event.retrieved_neighbours:
        neighbour_event = event_map.get(n.event_id)
        if neighbour_event and neighbour_event.tags:
            for t in neighbour_event.tags:
                tag_counts[t] += 1
            neighbour_count += 1

    if neighbour_count == 0:
        return similarity_only_tags(event)

    threshold = neighbour_count / 2
    result = [t for t, c in tag_counts.items() if c >= threshold]

    if not result and tag_counts:
        result = [tag_counts.most_common(1)[0][0]]

    return result


def always_on_rag_tags(event: Event) -> list[str]:
    """Baseline 2: use the LLM proposal for every event, no agent routing.

    The key difference from the agent is that this strategy never
    auto-accepts or skips — every event goes through full RAG.
    The tags are the same (since we have the proposal), but the
    workload is 100% (no auto-accept savings).
    """
    return list(event.tag_proposal.proposed_tags)


def _infer_tags_from_features(features) -> list[str]:
    """Heuristic tag assignment from Features (used when neighbours lack tags)."""
    tags = []
    oc = features.object_count
    density = features.scene_density
    area = features.avg_object_area
    cats = features.unique_categories

    if oc > 10:
        tags.append("CROWDED_SCENE")
    elif oc <= 3:
        tags.append("SPARSE_SCENE")

    if density > 2.0:
        tags.append("HIGH_DENSITY")
    elif density < 0.3:
        tags.append("LOW_DENSITY")

    if oc == 1:
        tags.append("SINGLE_DOMINANT_OBJECT")

    if len(cats) >= 4:
        tags.append("MULTI_CATEGORY")

    if area < 0.05:
        tags.append("SMALL_OBJECTS_DOMINANT")

    return tags or ["SPARSE_SCENE"]
