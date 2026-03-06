"""JSON-backed persistence for events and review actions."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from dashboard.data.schemas import Event, ReviewAction


class EventStore:
    """ Loads events from JSON and persists review actions."""

    def __init__(
        self,
        events_path: str | Path,
        actions_path: str | Path | None = None,
    ):
        self.events_path = Path(events_path)
        self.actions_path = Path(actions_path) if actions_path else self.events_path.parent / "review_actions.json"
        self.events: dict[str, Event] = {}
        self.actions: list[ReviewAction] = []
        self._load_events()
        self._load_actions()

    @classmethod
    def from_event_dicts(
        cls,
        event_dicts: list[dict],
        events_path: str | Path,
        actions_path: str | Path | None = None,
    ) -> "EventStore":
        """ Create an EventStore from pre-converted event dicts."""
        store = object.__new__(cls)
        store.events_path = Path(events_path)
        store.actions_path = Path(actions_path) if actions_path else store.events_path.parent / "review_actions.json"
        store.events = {}
        store.actions = []
        for item in event_dicts:
            event = Event.model_validate(item)
            store.events[event.event_id] = event
        # Write events.json so reviews can be persisted
        store._save_events()
        store._load_actions()
        return store

    def _load_events(self) -> None:
        if self.events_path.exists():
            data = json.loads(self.events_path.read_text())
            for item in data:
                event = Event.model_validate(item)
                self.events[event.event_id] = event

    def _load_actions(self) -> None:
        if self.actions_path.exists():
            data = json.loads(self.actions_path.read_text())
            self.actions = [ReviewAction.model_validate(a) for a in data]

    def _save_events(self) -> None:
        data = [e.model_dump() for e in self.events.values()]
        self.events_path.write_text(json.dumps(data, indent=2))

    def _save_actions(self) -> None:
        data = [a.model_dump() for a in self.actions]
        self.actions_path.write_text(json.dumps(data, indent=2))

    def get_event(self, event_id: str) -> Optional[Event]:
        return self.events.get(event_id)

    def get_events_by_state(self, state: str) -> list[Event]:
        return [e for e in self.events.values() if e.annotation_state == state]

    def get_review_queue(self) -> list[Event]:
        """Events needing human review, sorted by confidence (lowest first)."""
        candidates = [
            e for e in self.events.values()
            if e.annotation_state in ("human_review", "edge_case", "near_duplicate", "rare_case")
        ]
        return sorted(candidates, key=lambda e: e.tag_proposal.confidence)

    def submit_review(
        self,
        event_id: str,
        reviewer: str,
        action: str,
        final_tags: list[str],
        notes: str | None = None,
        persist: bool = True,
    ) -> ReviewAction:
        event = self.events[event_id]
        original_tags = list(event.tag_proposal.proposed_tags)

        review = ReviewAction(
            event_id=event_id,
            reviewer=reviewer,
            action=action,
            original_tags=original_tags,
            final_tags=final_tags,
            notes=notes,
        )
        self.actions.append(review)

        event.tags = final_tags
        event.annotation_state = "discarded" if action == "discarded" else "reviewed"
        event.provenance.reviewed_by = reviewer
        event.provenance.reviewed_at = datetime.now().isoformat()
        event.provenance.action = action
        event.provenance.original_tags = original_tags
        event.provenance.notes = notes

        if persist:
            self._save_events()
            self._save_actions()
        return review

    def get_actions_for_event(self, event_id: str) -> list[ReviewAction]:
        """ Get all review actions for a specific event."""
        return [a for a in self.actions if a.event_id == event_id]

    def get_filtered_events(self, filters: dict) -> list[Event]:
        """ Return events matching the given filter dict."""
        events = list(self.events.values())

        if filters.get("agent_decision") and filters["agent_decision"] != "all":
            events = [e for e in events
                      if e.agent_decision and e.agent_decision.decision == filters["agent_decision"]]

        if filters.get("confidence_range"):
            lo, hi = filters["confidence_range"]
            events = [e for e in events
                      if e.agent_decision and lo <= e.agent_decision.confidence <= hi]

        if filters.get("tags"):
            tag_set = set(filters["tags"])
            events = [e for e in events
                      if tag_set.intersection(set(e.tag_proposal.proposed_tags))]

        if filters.get("min_neighbours") is not None:
            events = [e for e in events
                      if len(e.retrieved_neighbours) >= filters["min_neighbours"]]

        if filters.get("annotation_state") and filters["annotation_state"] != "all":
            events = [e for e in events if e.annotation_state == filters["annotation_state"]]
            
        if filters.get("reviewer_action") and filters["reviewer_action"] != "all":
            if filters["reviewer_action"] == "unreviewed":
                events = [e for e in events if e.provenance.action is None]
            else:
                events = [e for e in events if e.provenance.action == filters["reviewer_action"]]

        if filters.get("search"):
            q = filters["search"].lower()
            events = [e for e in events
                      if q in e.event_id.lower()
                      or any(q in t.lower() for t in e.tag_proposal.proposed_tags)
                      or any(q in c.lower() for c in e.features.unique_categories)]

        return events

    def batch_submit_review(
        self,
        event_ids: list[str],
        reviewer: str,
        action: str,
        notes: str | None = None,
    ) -> list[ReviewAction]:
        """ Apply the same action to multiple events, saving once at the end."""
        results = []
        for eid in event_ids:
            event = self.get_event(eid)
            final_tags = list(event.tag_proposal.proposed_tags) if action == "approved" else []
            results.append(self.submit_review(eid, reviewer, action, final_tags, notes, persist=False))
        self._save_events()
        self._save_actions()
        return results

    def get_all_actions(self) -> list[ReviewAction]:
        return list(self.actions)

    def get_all_events(self) -> list[Event]:
        return list(self.events.values())
