"""JSON-backed persistence for events and review actions."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from dashboard.data.schemas import Event, ReviewAction


class EventStore:
    """Loads events from JSON and persists review actions."""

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
            if e.annotation_state in ("human_review", "edge_case")
        ]
        return sorted(candidates, key=lambda e: e.tag_proposal.confidence)

    def submit_review(
        self,
        event_id: str,
        reviewer: str,
        action: str,
        final_tags: list[str],
        notes: str | None = None,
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
        event.annotation_state = "reviewed"
        event.provenance.reviewed_by = reviewer
        event.provenance.reviewed_at = datetime.now().isoformat()
        event.provenance.action = action
        event.provenance.original_tags = original_tags
        event.provenance.notes = notes

        self._save_events()
        self._save_actions()
        return review

    def get_all_actions(self) -> list[ReviewAction]:
        return list(self.actions)

    def get_all_events(self) -> list[Event]:
        return list(self.events.values())
