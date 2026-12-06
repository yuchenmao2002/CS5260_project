"""Generic pending clarification + planning-inputs versioning.

PendingClarification records an unfinished task and how to resume it after the
user answers. It is not a product-mode-specific FSM bypass.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any
from uuid import uuid4

from smartflight.services.attraction_memory import new_task_id


def empty_pending() -> None:
    return None


def make_pending(
    *,
    kind: str,
    unresolved_fields: list[str],
    question: str,
    resume_action: str,
    resume_intent: dict[str, Any] | None = None,
    reference_context: dict[str, Any] | None = None,
    task_id: str | None = None,
    planning_inputs_version: str | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id or new_task_id(),
        "clarification_id": f"pc:{uuid4().hex[:12]}",
        "kind": kind,
        "unresolved_fields": list(unresolved_fields or []),
        "question": question or "",
        "reference_context": deepcopy(reference_context or {}),
        "resume_action": resume_action,
        "resume_intent": deepcopy(resume_intent or {}),
        "planning_inputs_version": planning_inputs_version,
        "status": "open",
    }


def is_open(pending: dict | None) -> bool:
    return isinstance(pending, dict) and pending.get("status") == "open"


def resolve_pending(pending: dict | None) -> dict | None:
    if not isinstance(pending, dict):
        return None
    out = dict(pending)
    out["status"] = "resolved"
    return out


def cancel_pending(pending: dict | None) -> dict | None:
    if not isinstance(pending, dict):
        return None
    out = dict(pending)
    out["status"] = "cancelled"
    return out


def merge_resume_intent(intent: dict | None, pending: dict | None) -> dict[str, Any]:
    """Keep the original product intent while a pending clarification is open."""
    current = dict(intent or {})
    if not is_open(pending):
        return current
    resume = pending.get("resume_intent") or {}
    for key in ("wants_flights", "wants_itinerary", "wants_hotels", "wants_attractions"):
        if resume.get(key) is True:
            current[key] = True
        elif key not in current and resume.get(key) is False:
            current[key] = False
    return current


def planning_inputs_fingerprint(
    brief: dict | None,
    selection: dict | None = None,
    intent: dict | None = None,
) -> str:
    """Opaque version of the inputs that make a live plan valid or stale."""
    brief = brief or {}
    selection = selection or {}
    intent = intent or {}

    def _ids(values: object) -> str:
        rows = [str(v) for v in (values or []) if v]
        return ",".join(sorted(rows))

    parts = [
        str(brief.get("destination") or ""),
        str(brief.get("start_date") or ""),
        str(brief.get("end_date") or ""),
        str(brief.get("days") or ""),
        # Ignore policy-derived nights unless the user stated nights explicitly.
        str(brief.get("nights") or "") if brief.get("nights_explicit") else "",
        str(brief.get("travelers") or ""),
        str(bool(brief.get("scenic_5a_only"))),
        str(brief.get("scenic_query") or ""),
        str(bool(brief.get("scenic_national"))),
        _ids(selection.get("selected_ids")),
        _ids(selection.get("must_include_ids")),
        _ids(selection.get("must_exclude_ids")),
        _ids(selection.get("preferred_ids")),
        str(selection.get("total_count_constraint") or ""),
        str(selection.get("daily_count_constraint") or ""),
        str(selection.get("policy") or ""),
        str(bool(intent.get("wants_itinerary"))),
        str(bool(intent.get("wants_hotels"))),
        str(bool(intent.get("wants_attractions"))),
        str(bool(intent.get("wants_flights"))),
    ]
    return "piv:" + "|".join(parts)


def should_cancel_pending(
    pending: dict | None,
    *,
    intent: dict | None,
    brief: dict | None,
    signals_changed: bool,
    cancel_requested: bool = False,
    new_task_requested: bool = False,
    task_op: str | None = None,
) -> bool:
    """Cancel when the user abandons / replaces the suspended task.

    Assist / discuss / answer turns keep the pending task. Only cancel/replace
    (or an incompatible destination rewrite) clears it.
    """
    if not is_open(pending):
        return False
    if task_op in {"assist", "discuss_results", "answer_clarification", "continue_task", "modify_task"}:
        return False
    if cancel_requested or new_task_requested or task_op in {"cancel_task", "new_task"}:
        return True
    resume = pending.get("resume_intent") or {}
    intent = intent or {}
    brief = brief or {}
    # Destination rewrite while a selection pending is open → abandon old task.
    if signals_changed and brief.get("destination"):
        ctx_dest = (pending.get("reference_context") or {}).get("destination")
        if ctx_dest and str(ctx_dest).strip().lower() != str(brief.get("destination") or "").strip().lower():
            return True
    # Product intent replaced away from the resumed task (structured flags only).
    if resume.get("wants_itinerary") and not intent.get("wants_itinerary") and intent.get("wants_attractions"):
        if not intent.get("wants_hotels") and not intent.get("wants_flights"):
            return True
    return False
