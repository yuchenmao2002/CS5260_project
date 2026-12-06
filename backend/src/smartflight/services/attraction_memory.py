"""Durable multi-set attraction memory (conversation-scoped, not response payload)."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

MAX_RESULT_SETS = 5


def new_entity_id(*, external_id: str | None = None) -> str:
    """Prefer a stable external id when available; otherwise mint an internal UUID.

    Do NOT use hash(name|region|destination) as a cross-source entity id.
    """
    if external_id and str(external_id).strip():
        return f"ext:{str(external_id).strip()}"
    return f"ent:{uuid4().hex}"


def new_result_set_id() -> str:
    return f"rs:{uuid4().hex[:12]}"


def new_task_id() -> str:
    return f"task:{uuid4().hex[:12]}"


def empty_selection() -> dict[str, Any]:
    return {
        "selected_ids": [],
        # Candidates come from result-set membership; never treated as user-authorized picks.
        "candidate_ids": [],
        "must_include_ids": [],
        "must_exclude_ids": [],
        "preferred_ids": [],
        "optional_ids": [],
        "allow_new": None,
        "source_result_set_ids": [],
        "policy": "system_rank",
        "unresolved_references": [],
        "total_count_constraint": None,
        "daily_count_constraint": None,
    }


def build_result_set(
    attractions: list[dict],
    *,
    destination: str | None,
    query_summary: str | None = None,
    turn_index: int | None = None,
) -> dict[str, Any]:
    """Wrap a search batch as an ordered durable result set."""
    result_set_id = new_result_set_id()
    items: list[dict] = []
    for index, raw in enumerate(attractions):
        row = dict(raw)
        # Informational / rating-scheme outcome cards are reply metadata, not selectable entities.
        if row.get("informational") or row.get("placeKind") == "search_outcome":
            continue
        external = (
            row.get("externalId")
            or row.get("osmId")
            or row.get("wikiPageId")
            or row.get("mctContentId")
        )
        entity_id = row.get("entityId") or new_entity_id(external_id=str(external) if external else None)
        row["entityId"] = entity_id
        # Keep positional card id for UI, but entityId is the durable handle.
        if not row.get("id"):
            row["id"] = f"attr-{index + 1}"
        from smartflight.services.entity_bind import ensure_snapshot_aliases

        row = ensure_snapshot_aliases(row)
        items.append(
            {
                "entity_id": entity_id,
                "display_index": index + 1,
                "snapshot": row,
            }
        )
    return {
        "result_set_id": result_set_id,
        "destination": (destination or "").strip() or None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_turn": turn_index,
        "query_summary": query_summary,
        "items": items,
    }


def append_result_set(sets: list[dict] | None, new_set: dict) -> list[dict]:
    rows = list(sets or [])
    rows.append(new_set)
    if len(rows) > MAX_RESULT_SETS:
        rows = rows[-MAX_RESULT_SETS:]
    return rows


def latest_set(sets: list[dict] | None) -> dict | None:
    rows = list(sets or [])
    return rows[-1] if rows else None


def first_set(sets: list[dict] | None) -> dict | None:
    rows = list(sets or [])
    return rows[0] if rows else None


def latest_set_for_destination(sets: list[dict] | None, destination: str | None) -> dict | None:
    needle = _norm_place(destination)
    if not needle:
        return latest_set(sets)
    for row in reversed(list(sets or [])):
        if _norm_place(row.get("destination")) == needle:
            return row
    return None


def get_set(sets: list[dict] | None, result_set_id: str | None) -> dict | None:
    if not result_set_id:
        return None
    for row in sets or []:
        if row.get("result_set_id") == result_set_id:
            return row
    return None


def entity_index(sets: list[dict] | None) -> dict[str, dict]:
    """Map entity_id -> latest snapshot across retained sets."""
    index: dict[str, dict] = {}
    for result_set in sets or []:
        for item in result_set.get("items") or []:
            entity_id = item.get("entity_id")
            snap = item.get("snapshot")
            if entity_id and isinstance(snap, dict):
                index[str(entity_id)] = snap
    return index


def snapshots_in_display_order(result_set: dict | None) -> list[dict]:
    if not result_set:
        return []
    items = sorted(result_set.get("items") or [], key=lambda item: int(item.get("display_index") or 0))
    return [deepcopy(item["snapshot"]) for item in items if item.get("snapshot")]


def resolve_ordinal(result_set: dict | None, ordinal: int) -> dict | None:
    """1-based display ordinal within a result set."""
    if not result_set or ordinal < 1:
        return None
    for item in result_set.get("items") or []:
        if int(item.get("display_index") or 0) == ordinal:
            snap = item.get("snapshot")
            return deepcopy(snap) if isinstance(snap, dict) else None
    return None


def brief_version(brief: dict | None) -> str:
    """Opaque brief version token for payload linkage (not a timestamp join key)."""
    data = brief or {}
    parts = [
        str(data.get("destination") or ""),
        str(data.get("start_date") or ""),
        str(data.get("end_date") or ""),
        str(data.get("days") or ""),
        str(data.get("scenic_5a_only") or ""),
    ]
    return "bv:" + ":".join(parts)


def _norm_place(value: object) -> str:
    text = str(value or "").strip().lower()
    for token in ("市", "省", "自治区", "特别行政区", " "):
        text = text.replace(token, "")
    return text
