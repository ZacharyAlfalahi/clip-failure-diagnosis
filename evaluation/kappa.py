"""
Layer E — Cohen's kappa: human review labels vs agent routing decisions.

Measures inter-rater agreement between the agent's automatic routing
decision and the decision a human reviewer would make on the same event.

Category mapping
----------------
Both the agent's 5-decision vocabulary and the reviewer's 3-action
vocabulary are collapsed to the same 3-way routing category space before
kappa is computed, so the comparison is fair:

  Agent decision          Human action        Shared category
  ─────────────────────   ─────────────────   ─────────────────
  auto_accept         ─┐  approved        ─▶  auto_accept
  auto_failure_tag    ─┘                       (agent auto-processed;
                                               human agreed it was fine)

  send_to_review      ─┐  modified        ─▶  send_to_review
  novel_failure_review─┘                       (agent sent for review;
                                               human changed the tags)

  discard             ──  discarded       ─▶  discard

Interpretation of kappa (Landis & Koch, 1977):
  < 0.00  less than chance     0.40–0.60  moderate
  0.00–0.20  slight            0.60–0.80  substantial
  0.20–0.40  fair              0.80–1.00  almost perfect

When no review actions exist yet
---------------------------------
compute_human_agent_kappa() returns a structured result with kappa=None
and an explicit message so the caller knows what is needed.  The full
computation runs automatically once review_actions.json is populated
via the dashboard.
"""

from __future__ import annotations

import json
import os
from typing import Any

from evaluation.routing_baseline import ROUTING_CATEGORIES, cohen_kappa, normalise_agent_decision

# ---------------------------------------------------------------------------
# Category mappings
# ---------------------------------------------------------------------------

HUMAN_ACTION_TO_CATEGORY: dict[str, str] = {
    "approved":  "auto_accept",
    "modified":  "send_to_review",
    "discarded": "discard",
}

VALID_HUMAN_ACTIONS: frozenset[str] = frozenset(HUMAN_ACTION_TO_CATEGORY)


def map_human_action(action: str | None) -> str | None:
    """
    Map a ReviewAction.action string to the shared 3-way routing category.

    Returns None for unrecognised or missing values (they are excluded
    from kappa computation rather than silently mis-categorised).
    """
    if action is None:
        return None
    return HUMAN_ACTION_TO_CATEGORY.get(action)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_review_actions(path: str) -> list[dict]:
    """
    Load review actions from a JSON file.

    Returns an empty list if the file does not exist or is empty,
    so callers can treat the no-label case uniformly.
    """
    if not os.path.isfile(path):
        return []
    try:
        data = json.load(open(path, encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


# ---------------------------------------------------------------------------
# Pairing
# ---------------------------------------------------------------------------

def pair_decisions(
    events: list[dict],
    actions: list[dict],
) -> tuple[list[str], list[str], list[dict]]:
    """
    Join events with their review actions and produce parallel category lists.

    Only events that have both an agent_decision and a matching review
    action with a recognised human action value are included.

    Parameters
    ----------
    events  : raw event dicts from events.json
    actions : raw action dicts from review_actions.json

    Returns
    -------
    agent_categories  : list[str] — one category per paired event
    human_categories  : list[str] — parallel list
    paired_records    : list[dict] — per-pair diagnostic detail
    """
    event_map: dict[str, dict] = {e["event_id"]: e for e in events if e.get("event_id")}

    # Latest action per event (in case of multiple submissions)
    latest_action: dict[str, dict] = {}
    for a in actions:
        eid = a.get("event_id")
        if not eid:
            continue
        existing = latest_action.get(eid)
        if existing is None or a.get("timestamp", "") >= existing.get("timestamp", ""):
            latest_action[eid] = a

    agent_cats: list[str] = []
    human_cats: list[str] = []
    records: list[dict] = []
    skipped: list[dict] = []

    for eid, action in latest_action.items():
        event = event_map.get(eid)
        if event is None:
            skipped.append({"event_id": eid, "reason": "event_id not found in events dataset"})
            continue

        raw_agent_dec = (event.get("agent_decision") or {}).get("decision")
        agent_cat = normalise_agent_decision(raw_agent_dec)

        human_action = action.get("action")
        human_cat = map_human_action(human_action)
        if human_cat is None:
            skipped.append({
                "event_id": eid,
                "reason": f"unrecognised human action '{human_action}'",
            })
            continue

        agent_cats.append(agent_cat)
        human_cats.append(human_cat)
        records.append({
            "event_id": eid,
            "agent_decision_raw": raw_agent_dec,
            "agent_category": agent_cat,
            "human_action": human_action,
            "human_category": human_cat,
            "agree": agent_cat == human_cat,
            "reviewer": action.get("reviewer"),
            "timestamp": action.get("timestamp"),
        })

    return agent_cats, human_cats, records


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def compute_human_agent_kappa(
    events: list[dict],
    actions: list[dict],
) -> dict[str, Any]:
    """
    Compute Cohen's kappa between agent routing decisions and human labels.

    Parameters
    ----------
    events  : raw event dicts from events.json
    actions : raw action dicts from review_actions.json
              (pass an empty list if no reviews exist yet)

    Returns
    -------
    dict with keys:
        kappa               — Cohen's kappa; None if n_paired == 0
        n_paired            — number of events with both agent decision and label
        n_actions_loaded    — total review actions passed in
        n_skipped           — actions excluded (missing event or unknown action)
        agreement_rate      — raw observed agreement; None if n_paired == 0
        confusion_matrix    — dict[agent_category → dict[human_category → count]]
                              (rows = agent, columns = human)
        interpretation      — qualitative kappa label
        p_observed          — alias for agreement_rate
        p_expected          — expected agreement under independence
        per_pair            — list of per-event diagnostic dicts
        skipped             — list of skipped-action diagnostic dicts
        category_mapping    — the agent→category and human→category tables
        status              — "computed" | "no_labels" | "insufficient_data"
        message             — human-readable status explanation
    """
    n_actions = len(actions)

    if n_actions == 0:
        return _no_labels_result(
            "No review actions found. Submit reviews via the dashboard to populate "
            "review_actions.json, then re-run the evaluation to compute kappa."
        )

    agent_cats, human_cats, records = pair_decisions(events, actions)
    n_paired = len(records)
    n_skipped = n_actions - n_paired  # may be less than total if duplicates merged

    if n_paired == 0:
        return _no_labels_result(
            f"{n_actions} review action(s) loaded but none could be paired with events "
            "(check that event_ids in review_actions.json match events.json).",
            n_actions_loaded=n_actions,
            skipped=[r for r in records],  # empty
        )

    kappa_result = cohen_kappa(
        agent_cats,
        human_cats,
        categories=ROUTING_CATEGORIES,
    )

    # Rewrite confusion matrix with agent=rows, human=cols (clearer for the dissertation)
    raw_cm = kappa_result["confusion_matrix"]
    # cohen_kappa() puts rater_a (agent) as rows and rater_b (human) as cols — already correct.
    confusion = raw_cm

    # Per-category agreement breakdown
    category_breakdown = _per_category_breakdown(records)

    # Status
    if kappa_result["kappa"] is None:
        status = "insufficient_data"
        message = (
            f"{n_paired} paired event(s) found but kappa is undefined "
            "(all predictions may fall in a single category, making expected "
            "agreement equal to observed agreement)."
        )
    else:
        status = "computed"
        message = (
            f"Kappa computed from {n_paired} agent-decision / human-label pairs. "
            f"Interpretation: {kappa_result['interpretation']}."
        )

    return {
        "kappa":            kappa_result["kappa"],
        "n_paired":         n_paired,
        "n_actions_loaded": n_actions,
        "n_skipped":        n_skipped,
        "agreement_rate":   kappa_result["agreement_rate"],
        "confusion_matrix": confusion,
        "interpretation":   kappa_result["interpretation"],
        "p_observed":       kappa_result["p_observed"],
        "p_expected":       kappa_result["p_expected"],
        "per_pair":         records,
        "skipped":          [
            r for a in actions
            if (r := _check_skipped(a, {e["event_id"]: e for e in events}))
        ],
        "category_breakdown": category_breakdown,
        "category_mapping": {
            "agent_to_category": {
                "auto_accept":          "auto_accept",
                "auto_failure_tag":     "auto_accept",
                "send_to_review":       "send_to_review",
                "novel_failure_review": "send_to_review",
                "discard":              "discard",
            },
            "human_to_category": HUMAN_ACTION_TO_CATEGORY,
        },
        "status":  status,
        "message": message,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _no_labels_result(message: str, n_actions_loaded: int = 0, skipped: list | None = None) -> dict:
    return {
        "kappa":            None,
        "n_paired":         0,
        "n_actions_loaded": n_actions_loaded,
        "n_skipped":        0,
        "agreement_rate":   None,
        "confusion_matrix": {
            r: {c: 0 for c in ROUTING_CATEGORIES} for r in ROUTING_CATEGORIES
        },
        "interpretation":   "no data",
        "p_observed":       None,
        "p_expected":       None,
        "per_pair":         [],
        "skipped":          skipped or [],
        "category_breakdown": {},
        "category_mapping": {
            "agent_to_category": {
                "auto_accept":          "auto_accept",
                "auto_failure_tag":     "auto_accept",
                "send_to_review":       "send_to_review",
                "novel_failure_review": "send_to_review",
                "discard":              "discard",
            },
            "human_to_category": HUMAN_ACTION_TO_CATEGORY,
        },
        "status":  "no_labels",
        "message": message,
    }


def _per_category_breakdown(records: list[dict]) -> dict[str, dict]:
    """Per-category agreement counts (how well does each category agree?)."""
    breakdown: dict[str, dict] = {}
    for cat in ROUTING_CATEGORIES:
        agent_predicted = [r for r in records if r["agent_category"] == cat]
        human_assigned  = [r for r in records if r["human_category"]  == cat]
        true_positive   = [r for r in records if r["agent_category"] == cat and r["human_category"] == cat]
        breakdown[cat] = {
            "agent_predicted_count":  len(agent_predicted),
            "human_assigned_count":   len(human_assigned),
            "true_positive_count":    len(true_positive),
            "precision": round(len(true_positive) / max(len(agent_predicted), 1), 4),
            "recall":    round(len(true_positive) / max(len(human_assigned),  1), 4),
        }
    return breakdown


def _check_skipped(action: dict, event_map: dict) -> dict | None:
    """Return a diagnostic dict if this action would be skipped, else None."""
    eid = action.get("event_id")
    if not eid or eid not in event_map:
        return {"event_id": eid, "reason": "event_id not found in events dataset"}
    human_cat = map_human_action(action.get("action"))
    if human_cat is None:
        return {"event_id": eid, "reason": f"unrecognised human action '{action.get('action')}'"}
    return None
