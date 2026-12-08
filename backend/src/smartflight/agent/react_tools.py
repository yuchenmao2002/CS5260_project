"""Four independent tools. Each validates its own args and owns its service calls."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from smartflight.services.temporal import TEMPORAL_SCHEMA, resolve_date_pair

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 2

_DATE_ABS = "Absolute YYYY-MM-DD only when the user named a calendar date. Prefer *_when for relative times."

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "plan_itinerary",
            "description": (
                "Create or revise a day-by-day itinerary. Does not search flights, hotels, or the web. "
                "Call only when the latest user message asks to plan or change the itinerary. "
                "If that message also asks for flights, hotels, or attractions, emit those calls in the same response."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "destination": {"type": "string"},
                    "days": {
                        "type": "integer",
                        "description": "Inclusive trip length in days. Preferred over end_date.",
                    },
                    "duration_days": {
                        "type": "integer",
                        "description": "Same as days: inclusive play days from start.",
                    },
                    "start_date": {"type": "string", "description": _DATE_ABS},
                    "end_date": {
                        "type": "string",
                        "description": "Avoid. Prefer start + days/duration_days.",
                    },
                    "start_when": TEMPORAL_SCHEMA,
                    "end_when": {
                        **TEMPORAL_SCHEMA,
                        "description": "Avoid. Prefer start_when + days/duration_days.",
                    },
                    "travelers": {"type": "integer"},
                    "interests": {"type": "array", "items": {"type": "string"}},
                    "pace": {"type": "string"},
                    "notes": {"type": "string"},
                    "language": {"type": "string", "enum": ["zh", "en"]},
                },
                "required": ["destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": (
                "Search flights only. Does not plan an itinerary or search hotels. "
                "Call only when the latest user message asks to search or refresh flights. "
                "If that message also asks for other tasks, emit those calls in the same response. "
                "Represent timing as departure + duration_days. Do not rely on a stored return date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "Departure city or IATA"},
                    "destination": {"type": "string", "description": "Arrival city or IATA"},
                    "departure_date": {"type": "string", "description": _DATE_ABS},
                    "return_date": {
                        "type": "string",
                        "description": "Avoid. Prefer departure + duration_days.",
                    },
                    "departure_when": TEMPORAL_SCHEMA,
                    "return_when": {
                        **TEMPORAL_SCHEMA,
                        "description": "Avoid. Prefer departure_when + duration_days.",
                    },
                    "duration_days": {
                        "type": "integer",
                        "description": "Inclusive play days from departure. Required for round trips unless return is explicit.",
                    },
                    "passengers": {"type": "integer"},
                    "seat_class": {"type": "string"},
                    "direct_only": {
                        "type": "boolean",
                        "description": "True for nonstop only. Prefer max_stops when allowing transfers.",
                    },
                    "max_stops": {
                        "type": "integer",
                        "description": "Max stops per leg. 0=direct. Omit to keep session preference. null clears the limit.",
                    },
                    "language": {"type": "string", "enum": ["zh", "en"]},
                },
                "required": ["origin", "destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_hotels",
            "description": (
                "Search hotels only. Does not plan an itinerary or search flights. "
                "Call only when the latest user message asks to search or refresh hotels. "
                "If that message also asks for other tasks, emit those calls in the same response. "
                "Represent stays as check_in + duration_nights (or trip duration_days - 1). Do not rely on a stored checkout date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "destination": {"type": "string"},
                    "check_in": {"type": "string", "description": _DATE_ABS},
                    "check_out": {
                        "type": "string",
                        "description": "Avoid. Prefer check_in + duration_nights.",
                    },
                    "check_in_when": TEMPORAL_SCHEMA,
                    "check_out_when": {
                        **TEMPORAL_SCHEMA,
                        "description": "Avoid. Prefer check_in_when + duration_nights.",
                    },
                    "duration_nights": {
                        "type": "integer",
                        "description": "Nights stayed. Defaults from trip duration_days - 1 when omitted.",
                    },
                    "duration_days": {
                        "type": "integer",
                        "description": "Inclusive trip days; nights = duration_days - 1 when duration_nights omitted.",
                    },
                    "travelers": {"type": "integer"},
                    "rooms": {"type": "integer"},
                    "area": {"type": "string"},
                    "hotel_min_stars": {
                        "type": "number",
                        "description": "Official hotel star minimum. Not guest rating. null clears the limit.",
                    },
                    "hotel_budget_per_night": {
                        "type": "number",
                        "description": "Max price per night. null clears the budget cap.",
                    },
                    "hotel_budget_currency": {
                        "type": "string",
                        "description": "Currency for hotel_budget_per_night, e.g. CNY.",
                    },
                    "language": {"type": "string", "enum": ["zh", "en"]},
                },
                "required": ["destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_attractions",
            "description": (
                "Look up scenic spots, including China national 5A from the local catalog, "
                "plus stored map and Wikipedia fields. Does not plan an itinerary. "
                "Call only when the latest user message asks for attractions. "
                "If that message also asks for other tasks, emit those calls in the same response."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "place": {"type": "string", "description": "City, province, or spot name"},
                    "spot_name": {"type": "string"},
                    "only_5a": {"type": "boolean"},
                    "language": {"type": "string", "enum": ["zh", "en"]},
                },
                "required": ["place"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_trip",
            "description": (
                "Save the user's actual trip or a lasting preference. Does not search or plan. "
                "Call only when the latest message changes those facts and does not ask for an itinerary, flights, hotels, or attractions. "
                "Set update_trip when the fields are the real trip. Set save_preference when the user states a lasting preference. "
                "Leave both false for a comparison or hypothetical. "
                "Save start_date/start_when plus days/duration_days. Do not save an independent end date as the source of truth."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "start_date": {"type": "string", "description": _DATE_ABS},
                    "end_date": {
                        "type": "string",
                        "description": "Avoid. Prefer start + days/duration_days.",
                    },
                    "start_when": TEMPORAL_SCHEMA,
                    "end_when": {
                        **TEMPORAL_SCHEMA,
                        "description": "Avoid. Prefer start_when + days/duration_days.",
                    },
                    "duration_days": {"type": "integer", "description": "Inclusive play days."},
                    "travelers": {"type": "integer"},
                    "days": {"type": "integer", "description": "Inclusive play days. Same as duration_days."},
                    "language": {"type": "string", "enum": ["zh", "en"]},
                    "interests": {"type": "array", "items": {"type": "string"}},
                    "pace": {"type": "string"},
                    "hotel_area": {"type": "string"},
                    "direct_only": {"type": "boolean"},
                    "seat_class": {"type": "string"},
                },
                "required": [],
            },
        },
    },
]


for _spec in TOOL_SCHEMAS:
    _spec["function"]["parameters"]["properties"].update(
        {
            "update_trip": {
                "type": "boolean",
                "description": "True only when the user is stating or changing their actual trip. False for a comparison or hypothetical.",
            },
            "save_preference": {
                "type": "boolean",
                "description": "True only when the user explicitly states a lasting preference.",
            },
        }
    )


def get_tool_schemas() -> list[dict]:
    """Return tool schemas; E1+ uses shorter descriptions and refreshed temporal schema."""
    from copy import deepcopy

    from smartflight.agent.v4_context import stage_level
    from smartflight.services import temporal as temporal_mod

    schemas = deepcopy(TOOL_SCHEMAS)
    if stage_level() < 1:
        return schemas

    temporal = temporal_mod._temporal_schema()
    short_date = "YYYY-MM-DD if user named a calendar date; else prefer *_when."
    short_tool_desc = {
        "plan_itinerary": "Day-by-day itinerary only. Call when user asks to plan/revise itinerary.",
        "search_flights": "Flight search only. Use departure + duration_days (not stored return as source of truth).",
        "search_hotels": "Hotel search only. Use check_in + duration_nights.",
        "query_attractions": "Scenic/5A lookup only. Does not plan itinerary.",
        "record_trip": "Save trip facts or lasting prefs when user is not asking to search/plan.",
    }
    for spec in schemas:
        fn = spec["function"]
        name = fn.get("name")
        if name in short_tool_desc:
            fn["description"] = short_tool_desc[name]
        props = fn["parameters"]["properties"]
        for key, val in list(props.items()):
            if key.endswith("_when") and isinstance(val, dict):
                props[key] = {**temporal, **({} if "description" not in val else {"description": val.get("description")})}
                # Prefer shared slim temporal object
                props[key] = deepcopy(temporal)
            if key in {"departure_date", "start_date", "check_in", "return_date", "end_date", "check_out"} and isinstance(
                val, dict
            ):
                props[key]["description"] = short_date
            if key in {"update_trip", "save_preference"} and isinstance(val, dict):
                props[key]["description"] = (
                    "True only for real trip edits."
                    if key == "update_trip"
                    else "True only for lasting preference."
                )
            if key in {"days", "duration_days", "duration_nights"} and isinstance(val, dict):
                props[key]["description"] = (
                    "Inclusive play days."
                    if key != "duration_nights"
                    else "Nights stayed."
                )
            if key == "direct_only" and isinstance(val, dict):
                props[key]["description"] = "Nonstop only."
            if key == "max_stops" and isinstance(val, dict):
                props[key]["description"] = "Max stops/leg; 0=direct; null clears."
            if key == "hotel_min_stars" and isinstance(val, dict):
                props[key]["description"] = "Official star minimum (not guest rating)."
            if key == "hotel_budget_per_night" and isinstance(val, dict):
                props[key]["description"] = "Max nightly price; null clears."
    return schemas


def _present(item: dict, *keys: str) -> dict:
    kept = {}
    for key in keys:
        value = item.get(key)
        if value not in (None, "", [], {}):
            kept[key] = value
    return kept


def model_tool_view(result: dict) -> dict:
    """Compact tool payload for the model. Full cards stay in result_store.

    Keep display order, entity ids, and the fields a later turn needs to refer
    to a result. Drop raw segments, evidence, and HTML.
    """
    view: dict = {}
    for key, value in result.items():
        if key.startswith("_") or key in {"html", "raw_html", "page_html", "debug", "traceback", "evidence"}:
            continue
        if key == "flights" and isinstance(value, list):
            view["flights_count"] = len(value)
            view["flights"] = [
                _present(
                    item,
                    "index",
                    "id",
                    "tool_call_id",
                    "from_airport",
                    "to_airport",
                    "departure_date",
                    "return_date",
                    "airlines",
                    "price",
                    "currency",
                    "is_direct",
                    "quoteStatus",
                    "dataMode",
                    "summary",
                )
                | {"index": index}
                for index, item in enumerate(value[:6], start=1)
                if isinstance(item, dict)
            ]
            continue
        if key == "hotels" and isinstance(value, list):
            view["hotels_count"] = len(value)
            view["hotels"] = [
                _present(
                    item,
                    "index",
                    "id",
                    "tool_call_id",
                    "name",
                    "area",
                    "pricePerNight",
                    "currency",
                    "quoteStatus",
                    "dataMode",
                    "checkIn",
                    "checkOut",
                )
                | {"index": index}
                for index, item in enumerate(value[:6], start=1)
                if isinstance(item, dict)
            ]
            continue
        if key == "attractions" and isinstance(value, list):
            view["attractions_count"] = len(value)
            view["attractions"] = [
                _present(
                    item,
                    "index",
                    "id",
                    "name",
                    "is5A",
                    "region",
                    "entityId",
                    "externalId",
                )
                | {"index": index}
                for index, item in enumerate(value[:8], start=1)
                if isinstance(item, dict)
            ]
            continue
        if key == "itinerary" and isinstance(value, dict):
            days = []
            for day in (value.get("days") or [])[:8]:
                if not isinstance(day, dict):
                    continue
                days.append(
                    _present(day, "day", "date", "title")
                )
            view["itinerary"] = {
                "destination": value.get("destination"),
                "summary": value.get("summary"),
                "day_count": len(value.get("days") or []),
                "days": days,
            }
            continue
        view[key] = value
    return view


def _explicit(original: dict, *keys: str) -> dict:
    return {key: original[key] for key in keys if key in original and original[key] not in (None, "", [])}


def _needs(tool: str, missing: list[str], original: dict, *, message: str | None = None) -> dict:
    payload = {
        "status": "needs_input",
        "tool": tool,
        "missing": missing,
        "provided": _explicit(original, *original.keys()),
        "requires_follow_up": False,
    }
    if message:
        payload["message"] = message
    return payload


def _time_context(state: dict) -> dict:
    existing = state.get("time_context") if isinstance(state.get("time_context"), dict) else None
    if existing and existing.get("current_date"):
        return existing
    from smartflight.services.temporal import build_time_context

    return build_time_context(
        user_context=state.get("user_context") if isinstance(state.get("user_context"), dict) else {},
        language=(state.get("trip_context") or {}).get("language"),
    )


def _resolve_tool_dates(
    *,
    tool: str,
    role: str,
    original: dict,
    state: dict,
    start_spec=None,
    end_spec=None,
    start_absolute=None,
    end_absolute=None,
    duration_days=None,
    duration_nights=None,
    required_start: bool = True,
) -> tuple[dict | None, dict | None]:
    """Return (error_payload, {"start": date|None, "end": date|None})."""
    if (
        start_spec is None
        and end_spec is None
        and start_absolute in (None, "")
        and end_absolute in (None, "")
        and duration_days is None
        and duration_nights is None
    ):
        if required_start:
            return _needs(tool, ["start_date"], original, message="Missing travel dates."), None
        return None, {"start": None, "end": None}
    result = resolve_date_pair(
        start_spec=start_spec if isinstance(start_spec, dict) else None,
        end_spec=end_spec if isinstance(end_spec, dict) else None,
        start_absolute=start_absolute,
        end_absolute=end_absolute,
        duration_days=duration_days,
        duration_nights=duration_nights,
        time_context=_time_context(state),
        trip_context=state.get("trip_context") or {},
        role=role,
    )
    if result.needs_clarification or result.error:
        missing = ["date_confirmation"] if result.needs_clarification else ["start_date"]
        return (
            _needs(
                tool,
                missing,
                original,
                message=result.message or result.ambiguity or result.error,
            ),
            None,
        )
    if required_start and not result.start:
        return _needs(tool, ["start_date"], original, message="Missing travel dates."), None
    return None, {"start": result.start, "end": result.end}


def call_signature(name: str, args: dict) -> str:
    payload = {
        key: args[key]
        for key in sorted(args)
        if key not in {"update_trip", "save_preference"} and args[key] not in (None, "", [])
    }
    return name + ":" + json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


_LEGACY_TRIP_TIME_KEYS = (
    "departure_date",
    "return_date",
    "end_date",
    "check_in",
    "check_out",
    "days",
)


def _parse_date(value: object) -> date | None:
    if value in (None, ""):
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _positive_int(value: object) -> int | None:
    if value in (None, ""):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _start_date_from_context(context: dict) -> date | None:
    """Canonical start_date, with legacy migration fallbacks."""
    return (
        _parse_date(context.get("start_date"))
        or _parse_date(context.get("departure_date"))
        or _parse_date(context.get("check_in"))
    )


def _duration_days_from_context(context: dict) -> int | None:
    """Canonical duration_days. Legacy days / end dates are migration only."""
    for key in ("duration_days", "days"):
        value = _positive_int(context.get(key))
        if value is not None:
            return value
    start = _start_date_from_context(context)
    end = (
        _parse_date(context.get("end_date"))
        or _parse_date(context.get("return_date"))
        or _parse_date(context.get("check_out"))
    )
    if start and end and end >= start:
        return (end - start).days + 1
    return None


def default_return_date(start: date, duration_days: int) -> date:
    """Inclusive play days: last day = start + duration_days - 1."""
    return start + timedelta(days=max(1, int(duration_days)) - 1)


def default_nights(duration_days: int) -> int:
    """Hotel nights default from inclusive play days."""
    return max(0, int(duration_days) - 1)


def duration_from_span(start: date, end: date) -> int:
    return (end - start).days + 1


def _timing_patch(start: date | None, duration_days: int | None) -> dict:
    """Only the canonical trip-time fields."""
    patch: dict = {}
    if start is not None:
        patch["start_date"] = start.isoformat()
    if duration_days is not None and int(duration_days) > 0:
        patch["duration_days"] = int(duration_days)
    return patch


def apply_trip_context_patch(context: dict, patch: dict) -> dict:
    """Merge trip facts and drop legacy duplicate time fields after a timing write."""
    updated = dict(context or {})
    for key, value in (patch or {}).items():
        if value not in (None, ""):
            updated[key] = value
    if patch and (("start_date" in patch and patch.get("start_date")) or ("duration_days" in patch and patch.get("duration_days"))):
        # Migrate once into canonical fields, then remove duplicates.
        start = _start_date_from_context(updated)
        duration = _duration_days_from_context(updated)
        if start is not None:
            updated["start_date"] = start.isoformat()
        if duration is not None:
            updated["duration_days"] = int(duration)
        for key in _LEGACY_TRIP_TIME_KEYS:
            updated.pop(key, None)
    return updated


def _trip_fact_patch(
    original: dict,
    *,
    start: date | None = None,
    duration_days: int | None = None,
    include_origin: bool = False,
) -> dict:
    """Facts that may update trip_context only when update_trip is true."""
    keys = ["destination", "travelers"]
    if include_origin:
        keys = ["origin", "destination", "passengers", "travelers"]
    patch = _explicit(original, *keys)
    if patch.get("origin"):
        patch["departure_city"] = patch["origin"]
    if patch.get("passengers") and "travelers" not in patch:
        patch["travelers"] = patch["passengers"]
    if original.get("update_trip") is True:
        patch.update(_timing_patch(start, duration_days))
    return patch


def _fill(args: dict, context: dict, *keys: str) -> dict:
    merged = dict(args)
    for key in keys:
        if merged.get(key) in (None, ""):
            if context.get(key) not in (None, ""):
                merged[key] = context[key]
    return merged


def _explicit_provided(original: dict, *keys: str) -> bool:
    return any(original.get(key) not in (None, "", {}) for key in keys)


def _resolve_duration_days(original: dict, context: dict) -> int | None:
    for key in ("duration_days", "days"):
        value = _positive_int(original.get(key))
        if value is not None:
            return value
    return _duration_days_from_context(context)


def run_plan_itinerary(args: dict, state: dict) -> dict:
    from smartflight.services.preferences import merge_tool_preferences, override_patch_from_args

    ctx = state.get("trip_context") or {}
    original = dict(args)
    effective = merge_tool_preferences("plan_itinerary", original, state)
    args = _fill(args, ctx, "destination", "duration_days", "start_date", "travelers")
    if not args.get("start_date"):
        start_from_ctx = _start_date_from_context(ctx)
        if start_from_ctx:
            args["start_date"] = start_from_ctx.isoformat()
    if not args.get("duration_days"):
        duration_from_ctx = _duration_days_from_context(ctx)
        if duration_from_ctx:
            args["duration_days"] = duration_from_ctx
    destination = (args.get("destination") or "").strip()
    if not destination:
        return _needs("plan_itinerary", ["destination"], original)
    duration = _resolve_duration_days(original, ctx)
    has_start = _explicit_provided(original, "start_when", "start_date") or bool(args.get("start_date"))
    start = end = None
    # Duration-only requests (e.g. "黄山玩3天，只要行程") should still produce a
    # Day-1..N plan. Absolute calendar dates are optional for itinerary drafting.
    if has_start or _explicit_provided(original, "end_date", "end_when"):
        err, resolved = _resolve_tool_dates(
            tool="plan_itinerary",
            role="trip",
            original=original,
            state=state,
            start_spec=original.get("start_when"),
            end_spec=original.get("end_when") if _explicit_provided(original, "end_when") else None,
            start_absolute=original.get("start_date") or args.get("start_date"),
            end_absolute=original.get("end_date") if _explicit_provided(original, "end_date") else None,
            duration_days=duration,
            required_start=True,
        )
        if err:
            return err
        start = resolved["start"] if resolved else None
        end = resolved["end"] if resolved else None
    length = duration
    if length is None and start and end:
        length = duration_from_span(start, end)
    if length is None:
        length = 3
    if start and not end:
        end = default_return_date(start, length)
    language = args.get("language") or ctx.get("language") or "zh"
    interests = effective.get("interests")
    pace = effective.get("pace")
    brief = {
        "destination": destination,
        "destination_label": destination,
        "days": int(length),
        "start_date": start.isoformat() if start else None,
        "end_date": end.isoformat() if end else None,
        "travelers": args.get("travelers") or ctx.get("travelers") or 1,
        "interests": interests,
        "pace": pace,
        "language": language,
    }
    from smartflight.services.itinerary_plan import build_itinerary

    prior = (state.get("result_store") or {}).get("itinerary")
    history = []
    if prior:
        history.append({"assistant_reply": json.dumps(prior, ensure_ascii=False)[:1500]})
    plan = build_itinerary(
        brief,
        history=history,
        user_input=args.get("notes") or state.get("user_input"),
    )
    return {
        "status": "ok",
        "tool": "plan_itinerary",
        "itinerary": plan,
        "requires_follow_up": False,
        "trip_context_patch": _trip_fact_patch(original, start=start, duration_days=int(length)),
        "preference_patch": _explicit(original, "interests", "pace"),
        "preference_override_patch": override_patch_from_args(original),
        "effective_preferences": {
            key: effective.get(key)
            for key in ("interests", "pace")
            if key in effective
        },
    }


def run_search_flights(args: dict, state: dict) -> dict:
    from smartflight.agent.filter_flights import filter_flights_node
    from smartflight.agent.search_flights import search_flights_node
    from smartflight.services.preferences import (
        flight_preference_payload,
        merge_tool_preferences,
        override_patch_from_args,
    )
    from smartflight.services.trip_flight_bridge import airports_for_city

    ctx = state.get("trip_context") or {}
    original = dict(args)
    effective = merge_tool_preferences("search_flights", original, state)
    args = _fill(args, ctx, "destination", "passengers")
    if not (args.get("origin") or "").strip():
        if effective.get("origin"):
            args["origin"] = effective["origin"]
    if not args.get("departure_date") and not _explicit_provided(original, "departure_when"):
        start_from_ctx = _start_date_from_context(ctx)
        if start_from_ctx:
            args["departure_date"] = start_from_ctx.isoformat()
    origin = (args.get("origin") or "").strip()
    destination = (args.get("destination") or "").strip()
    missing = [name for name, value in (("origin", origin), ("destination", destination)) if not value]
    if missing:
        return _needs("search_flights", missing, original)
    # Round-trip length comes from explicit tool args, or from saved trip when updating it.
    # A temporary one-way compare must not inherit duration_days into a return date.
    duration_days = _positive_int(original.get("duration_days")) or _positive_int(original.get("days"))
    explicit_return = _explicit_provided(original, "return_when", "return_date")
    if duration_days is None and (original.get("update_trip") is True or explicit_return):
        duration_days = _duration_days_from_context(ctx)
    err, resolved = _resolve_tool_dates(
        tool="search_flights",
        role="flight",
        original=original,
        state=state,
        start_spec=original.get("departure_when"),
        end_spec=original.get("return_when") if _explicit_provided(original, "return_when") else None,
        start_absolute=original.get("departure_date") or args.get("departure_date"),
        end_absolute=original.get("return_date") if _explicit_provided(original, "return_date") else None,
        duration_days=None if explicit_return else duration_days,
        required_start=True,
    )
    if err:
        return err
    departure = resolved["start"].isoformat()
    returning = resolved["end"].isoformat() if resolved["end"] else None
    if returning is None and duration_days:
        returning = default_return_date(resolved["start"], duration_days).isoformat()
    # Persist only canonical trip length when this call updates the trip.
    if explicit_return and resolved["start"] and resolved["end"]:
        length = duration_from_span(resolved["start"], resolved["end"])
    else:
        length = duration_days
        if length is None and resolved["start"] and resolved["end"]:
            length = duration_from_span(resolved["start"], resolved["end"])

    def _codes(label: str) -> list[str]:
        token = label.strip().upper()
        if len(token) == 3 and token.isalpha():
            return [token]
        return airports_for_city(label)[:2]

    from_codes = _codes(origin)
    to_codes = _codes(destination)
    if not from_codes or not to_codes:
        return {
            "status": "unavailable",
            "tool": "search_flights",
            "message": "Could not resolve airports for the requested cities.",
            "flights": [],
            "requires_follow_up": False,
        }
    language = args.get("language") or ctx.get("language") or "zh"
    seat = effective.get("seat_class") if "seat_class" in effective else None
    query = {
        "trip": "round_trip" if returning else "one_way",
        "from_airport": from_codes[0],
        "from_airports": from_codes,
        "to_airports": to_codes,
        "departure_date": departure,
        "return_date": returning,
        "passengers": int(args.get("passengers") or ctx.get("travelers") or 1),
        "seat_classes": original.get("seat_class") or seat or "economy",
        "is_multi_destination": len(to_codes) > 1,
    }
    preference = flight_preference_payload(effective)
    searched = search_flights_node(
        {
            "flight_query": query,
            "progress_id": state.get("progress_id"),
            "trip_brief": {"language": language, "end_date": query.get("return_date")},
        }
    )
    filtered = filter_flights_node(
        {
            "flight_choices": searched.get("flight_choices") or [],
            "flight_preference": preference,
            "flight_query": query,
            "progress_id": state.get("progress_id"),
            "error_message": searched.get("error_message"),
        }
    )
    flights = filtered.get("flight_choices") or []
    status = "ok" if flights else "unavailable"
    message = searched.get("error_message")
    if status == "unavailable" and preference and not message:
        message = "No flights matched the stop preference; limits were not relaxed."
    return {
        "status": status,
        "tool": "search_flights",
        "flight_query": query,
        "flights": flights,
        "message": message,
        "requires_follow_up": False,
        "trip_context_patch": _trip_fact_patch(
            original,
            start=resolved["start"],
            duration_days=length,
            include_origin=True,
        ),
        "preference_patch": (
            {"direct_only": True, "max_stops": 0}
            if original.get("direct_only") is True
            else ({"max_stops": original["max_stops"]} if "max_stops" in original else {})
        ),
        "preference_override_patch": override_patch_from_args(original),
        "effective_preferences": {
            key: effective.get(key)
            for key in ("origin", "max_stops", "direct_only", "seat_class", "home_city")
            if key in effective
        },
        "flight_preference": preference,
    }


def run_search_hotels(args: dict, state: dict) -> dict:
    from smartflight.services.hotel_search import search_hotels
    from smartflight.services.preferences import (
        filter_hotels,
        merge_tool_preferences,
        override_patch_from_args,
    )

    ctx = state.get("trip_context") or {}
    original = dict(args)
    effective = merge_tool_preferences("search_hotels", original, state)
    args = _fill(args, ctx, "destination", "travelers")
    if not args.get("check_in") and not _explicit_provided(original, "check_in_when"):
        start_from_ctx = _start_date_from_context(ctx)
        if start_from_ctx:
            args["check_in"] = start_from_ctx.isoformat()
    destination = (args.get("destination") or "").strip()
    if not destination:
        return _needs("search_hotels", ["destination"], original)
    duration_days = _resolve_duration_days(original, ctx)
    explicit_checkout = _explicit_provided(original, "check_out", "check_out_when")
    duration_nights = _positive_int(original.get("duration_nights"))
    if duration_nights is None and not explicit_checkout and duration_days is not None:
        duration_nights = default_nights(duration_days)
    err, resolved = _resolve_tool_dates(
        tool="search_hotels",
        role="hotel",
        original=original,
        state=state,
        start_spec=original.get("check_in_when"),
        end_spec=original.get("check_out_when") if _explicit_provided(original, "check_out_when") else None,
        start_absolute=original.get("check_in") or args.get("check_in"),
        end_absolute=original.get("check_out") if _explicit_provided(original, "check_out") else None,
        duration_nights=None if explicit_checkout else duration_nights,
        required_start=True,
    )
    if err:
        return err
    if not resolved["end"]:
        return _needs(
            "search_hotels",
            ["duration_nights"],
            original,
            message="Missing stay length. Provide duration_nights or duration_days.",
        )
    check_in = resolved["start"].isoformat()
    check_out = resolved["end"].isoformat()
    if explicit_checkout or duration_nights is not None:
        # Stay length expressed in nights; trip duration_days remains inclusive play days.
        length = duration_from_span(resolved["start"], resolved["end"])
    else:
        length = duration_days
        if length is None:
            length = duration_from_span(resolved["start"], resolved["end"])
    language = args.get("language") or ctx.get("language") or "zh"
    # Avoid accidental False/0 collapse: only use positive rooms.
    room_count = int(original["rooms"]) if _positive_int(original.get("rooms")) else (
        int(effective["rooms"]) if _positive_int(effective.get("rooms")) else 1
    )
    brief = {
        "destination": destination,
        "start_date": check_in,
        "end_date": check_out,
        "check_in": check_in,
        "check_out": check_out,
        "travelers": int(args.get("travelers") or 1),
        "hotel_rooms": room_count,
        "hotel_area": original.get("area") if "area" in original else effective.get("hotel_area"),
        "hotel_min_stars": effective.get("hotel_min_stars"),
        "hotel_budget_per_night": effective.get("hotel_budget_per_night"),
        "hotel_budget_currency": effective.get("hotel_budget_currency") or "CNY",
        "language": language,
    }
    try:
        hotels = search_hotels(brief) or []
    except Exception:
        logger.exception("search_hotels failed")
        hotels = []
    filtered = filter_hotels(list(hotels), effective)
    status = "ok" if filtered else "unavailable"
    message = None
    if hotels and not filtered:
        message = "No hotels matched the star/budget preference; limits were not relaxed."
    return {
        "status": status,
        "tool": "search_hotels",
        "hotels": filtered,
        "message": message,
        "requires_follow_up": False,
        "trip_context_patch": _trip_fact_patch(
            original,
            start=resolved["start"],
            duration_days=length,
        ),
        "preference_patch": {"hotel_area": original["area"]} if original.get("area") else {},
        "preference_override_patch": override_patch_from_args(original),
        "effective_preferences": {
            key: effective.get(key)
            for key in (
                "hotel_min_stars",
                "hotel_budget_per_night",
                "hotel_budget_currency",
                "hotel_area",
                "rooms",
            )
            if key in effective
        },
    }


def run_record_trip(args: dict, state: dict) -> dict:
    """Persist explicit facts only. This tool does not search or plan."""
    original = dict(args)
    ctx = state.get("trip_context") or {}
    patch = _explicit(
        original,
        "origin",
        "destination",
        "travelers",
        "language",
    )
    has_temporal = _explicit_provided(
        original,
        "start_when",
        "end_when",
        "start_date",
        "end_date",
        "duration_days",
        "days",
    )
    if has_temporal:
        duration_days = _resolve_duration_days(original, ctx)
        explicit_end = _explicit_provided(original, "end_when", "end_date")
        err, resolved = _resolve_tool_dates(
            tool="record_trip",
            role="trip",
            original=original,
            state=state,
            start_spec=original.get("start_when"),
            end_spec=original.get("end_when") if _explicit_provided(original, "end_when") else None,
            start_absolute=original.get("start_date") or (_start_date_from_context(ctx).isoformat() if _start_date_from_context(ctx) else None),
            end_absolute=original.get("end_date") if _explicit_provided(original, "end_date") else None,
            duration_days=None if explicit_end else duration_days,
            required_start=True,
        )
        if err:
            return err
        if explicit_end and resolved["start"] and resolved["end"]:
            length = duration_from_span(resolved["start"], resolved["end"])
        else:
            length = duration_days
            if length is None and resolved["start"] and resolved["end"]:
                length = duration_from_span(resolved["start"], resolved["end"])
        # record_trip always updates trip facts when called for timing.
        original = {**original, "update_trip": True}
        patch.update(_timing_patch(resolved["start"], length))
    if patch.get("origin"):
        patch["departure_city"] = patch["origin"]
    preferences = _explicit(original, "interests", "pace", "hotel_area", "direct_only", "seat_class")
    return {
        "status": "ok",
        "tool": "record_trip",
        "requires_follow_up": False,
        "trip_context_patch": patch,
        "preference_patch": preferences,
    }


def run_query_attractions(args: dict, state: dict) -> dict:
    from smartflight.services.preferences import merge_tool_preferences, override_patch_from_args
    from smartflight.services.scenic_5a import search_scenic_5a

    ctx = state.get("trip_context") or {}
    place = (args.get("place") or args.get("spot_name") or "").strip()
    original = dict(args)
    if not place:
        return _needs("query_attractions", ["place"], original)
    language = args.get("language") or ctx.get("language") or "zh"
    only_5a = bool(args.get("only_5a", True))
    effective = merge_tool_preferences("query_attractions", original, state)
    brief = {
        "destination": place,
        "scenic_region": place,
        "scenic_query": (args.get("spot_name") or "").strip(),
        "scenic_5a_only": only_5a,
        "language": language,
    }
    # Official 5A catalog / grade checks must not be filtered by travel interests.
    if not only_5a and effective.get("interests"):
        brief["interests"] = effective.get("interests")
    cards = search_scenic_5a(brief)
    return {
        "status": "ok" if cards else "unavailable",
        "tool": "query_attractions",
        "attractions": cards,
        "requires_follow_up": False,
        "trip_context_patch": {"destination": original["place"]} if original.get("place") else {},
        "preference_override_patch": override_patch_from_args(original),
        "effective_preferences": (
            {"interests": effective.get("interests")}
            if (not only_5a and "interests" in effective)
            else {}
        ),
    }


_RUNNERS = {
    "plan_itinerary": run_plan_itinerary,
    "search_flights": run_search_flights,
    "search_hotels": run_search_hotels,
    "query_attractions": run_query_attractions,
    "record_trip": run_record_trip,
}


def execute_tool_calls(calls: list[dict], state: dict) -> list[dict]:
    """Run a batch in parallel. Identical signatures in this turn are not executed twice."""
    from concurrent.futures import as_completed
    from contextvars import copy_context

    seen = set(state.get("executed_calls") or [])
    prepared: list[tuple[int, dict, str, bool]] = []
    for index, call in enumerate(calls):
        name = call.get("name") or ""
        args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
        signature = call_signature(name, args)
        duplicate = signature in seen or name not in _RUNNERS
        if not duplicate:
            seen.add(signature)
        prepared.append((index, call, signature, duplicate))

    def _one(item: tuple[int, dict, str, bool]) -> tuple[int, dict]:
        index, call, signature, duplicate = item
        name = call.get("name") or ""
        if duplicate or name not in _RUNNERS:
            payload = {
                "status": "skipped",
                "tool": name,
                "message": "duplicate_or_unknown",
                "signature": signature,
            }
            return index, payload
        try:
            snapshot = {
                "trip_context": dict(state.get("trip_context") or {}),
                "user_preferences": dict(state.get("user_preferences") or {}),
                "preference_overrides": dict(state.get("preference_overrides") or {}),
                "result_store": dict(state.get("result_store") or {}),
                "time_context": dict(state.get("time_context") or {}),
                "user_context": dict(state.get("user_context") or {}),
                "progress_id": state.get("progress_id"),
                "user_input": state.get("user_input"),
            }
            payload = _RUNNERS[name](dict(call.get("arguments") or {}), snapshot)
        except Exception as exc:
            logger.exception("Tool %s failed", name)
            payload = {
                "status": "unavailable",
                "tool": name,
                "message": str(exc),
                "requires_follow_up": False,
            }
        payload["signature"] = signature
        return index, payload

    ordered: list[dict | None] = [None] * len(prepared)
    # Propagate Trace ContextVar into worker threads so internal LLM usage is recorded.
    # One Context copy per worker: a single Context must not be entered by
    # multiple threads at once (RuntimeError: already entered).
    with ThreadPoolExecutor(max_workers=max(1, len(prepared))) as pool:
        futures = {pool.submit(copy_context().run, _one, item): item[0] for item in prepared}
        for fut in as_completed(futures):
            index, payload = fut.result()
            ordered[index] = payload
    state_executed = list(seen)
    for payload in ordered:
        if isinstance(payload, dict):
            payload["_executed_calls"] = state_executed
    return [item or {"status": "unavailable"} for item in ordered]
