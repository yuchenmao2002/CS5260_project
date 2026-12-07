"""Four independent tools. Each validates its own args and owns its service calls."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 2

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
                    "days": {"type": "integer"},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "end_date": {"type": "string"},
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
                "If that message also asks for other tasks, emit those calls in the same response."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "Departure city or IATA"},
                    "destination": {"type": "string", "description": "Arrival city or IATA"},
                    "departure_date": {"type": "string"},
                    "return_date": {"type": "string"},
                    "passengers": {"type": "integer"},
                    "seat_class": {"type": "string"},
                    "direct_only": {"type": "boolean"},
                    "language": {"type": "string", "enum": ["zh", "en"]},
                },
                "required": ["origin", "destination", "departure_date"],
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
                "If that message also asks for other tasks, emit those calls in the same response."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "destination": {"type": "string"},
                    "check_in": {"type": "string"},
                    "check_out": {"type": "string"},
                    "travelers": {"type": "integer"},
                    "rooms": {"type": "integer"},
                    "area": {"type": "string"},
                    "language": {"type": "string", "enum": ["zh", "en"]},
                },
                "required": ["destination", "check_in", "check_out"],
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
                "Leave both false for a comparison or hypothetical."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "end_date": {"type": "string"},
                    "travelers": {"type": "integer"},
                    "days": {"type": "integer"},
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


def _needs(tool: str, missing: list[str], original: dict) -> dict:
    return {
        "status": "needs_input",
        "tool": tool,
        "missing": missing,
        "provided": _explicit(original, *original.keys()),
        "requires_follow_up": False,
    }


def call_signature(name: str, args: dict) -> str:
    payload = {
        key: args[key]
        for key in sorted(args)
        if key not in {"update_trip", "save_preference"} and args[key] not in (None, "", [])
    }
    return name + ":" + json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def _trip_patch_from_flight(original: dict) -> dict:
    patch = _explicit(original, "origin", "destination", "departure_date", "return_date", "passengers")
    if patch.get("origin"):
        patch["departure_city"] = patch["origin"]
    if patch.get("departure_date"):
        patch["start_date"] = patch["departure_date"]
    if patch.get("return_date"):
        patch["end_date"] = patch["return_date"]
    if patch.get("passengers"):
        patch["travelers"] = patch["passengers"]
    return patch


def _trip_patch_from_hotel(original: dict) -> dict:
    patch = _explicit(original, "destination", "travelers")
    if original.get("check_in"):
        patch["start_date"] = original["check_in"]
    if original.get("check_out"):
        patch["end_date"] = original["check_out"]
    return patch


def _fill(args: dict, context: dict, *keys: str) -> dict:
    merged = dict(args)
    for key in keys:
        if merged.get(key) in (None, ""):
            if context.get(key) not in (None, ""):
                merged[key] = context[key]
    return merged


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def run_plan_itinerary(args: dict, state: dict) -> dict:
    ctx = state.get("trip_context") or {}
    prefs = state.get("user_preferences") or {}
    original = dict(args)
    args = _fill(args, ctx, "destination", "days", "start_date", "end_date", "travelers")
    args = _fill(args, prefs, "interests", "pace")
    destination = (args.get("destination") or "").strip()
    if not destination:
        return _needs("plan_itinerary", ["destination"], original)
    days = args.get("days")
    start = _parse_date(args.get("start_date"))
    end = _parse_date(args.get("end_date"))
    if days is None and start and end:
        days = max(1, (end - start).days + 1)
    if days is None:
        days = 3
    if start and not end:
        end = start + timedelta(days=int(days) - 1)
    language = args.get("language") or ctx.get("language") or "zh"
    brief = {
        "destination": destination,
        "destination_label": destination,
        "days": int(days),
        "start_date": start.isoformat() if start else None,
        "end_date": end.isoformat() if end else None,
        "travelers": args.get("travelers") or ctx.get("travelers") or 1,
        "interests": args.get("interests") or prefs.get("interests"),
        "pace": args.get("pace") or prefs.get("pace"),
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
        "trip_context_patch": _explicit(original, "destination", "days", "start_date", "end_date", "travelers"),
        "preference_patch": _explicit(original, "interests", "pace"),
    }


def run_search_flights(args: dict, state: dict) -> dict:
    from smartflight.agent.filter_flights import filter_flights_node
    from smartflight.agent.search_flights import search_flights_node
    from smartflight.services.trip_flight_bridge import airports_for_city

    ctx = state.get("trip_context") or {}
    prefs = state.get("user_preferences") or {}
    original = dict(args)
    args = _fill(args, ctx, "origin", "destination", "departure_date", "return_date", "passengers")
    origin = (args.get("origin") or "").strip()
    destination = (args.get("destination") or "").strip()
    departure = args.get("departure_date")
    missing = [
        name
        for name, value in (("origin", origin), ("destination", destination), ("departure_date", departure))
        if not value
    ]
    if missing:
        return _needs("search_flights", missing, original)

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
        }
    language = args.get("language") or ctx.get("language") or "zh"
    query = {
        "trip": "round_trip" if args.get("return_date") else "one_way",
        "from_airport": from_codes[0],
        "from_airports": from_codes,
        "to_airports": to_codes,
        "departure_date": str(departure)[:10],
        "return_date": str(args["return_date"])[:10] if args.get("return_date") else None,
        "passengers": int(args.get("passengers") or ctx.get("travelers") or 1),
        "seat_classes": args.get("seat_class") or prefs.get("seat_class") or "economy",
        "is_multi_destination": len(to_codes) > 1,
    }
    preference = {}
    if args.get("direct_only") is True or prefs.get("direct_only") is True:
        preference["direct_only"] = True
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
    return {
        "status": status,
        "tool": "search_flights",
        "flight_query": query,
        "flights": flights,
        "message": searched.get("error_message"),
        "requires_follow_up": False,
        "trip_context_patch": _trip_patch_from_flight(original),
        "preference_patch": {"direct_only": True} if original.get("direct_only") is True else {},
    }


def run_search_hotels(args: dict, state: dict) -> dict:
    from smartflight.services.hotel_search import search_hotels

    ctx = state.get("trip_context") or {}
    prefs = state.get("user_preferences") or {}
    original = dict(args)
    args = _fill(args, ctx, "destination", "check_in", "check_out", "travelers")
    if not args.get("check_in"):
        args["check_in"] = ctx.get("start_date") or ctx.get("departure_date")
    if not args.get("check_out"):
        args["check_out"] = ctx.get("end_date") or ctx.get("return_date")
    destination = (args.get("destination") or "").strip()
    missing = [
        name
        for name, value in (
            ("destination", destination),
            ("check_in", args.get("check_in")),
            ("check_out", args.get("check_out")),
        )
        if not value
    ]
    if missing:
        return _needs("search_hotels", missing, original)
    language = args.get("language") or ctx.get("language") or "zh"
    brief = {
        "destination": destination,
        "start_date": str(args["check_in"])[:10],
        "end_date": str(args["check_out"])[:10],
        "check_in": str(args["check_in"])[:10],
        "check_out": str(args["check_out"])[:10],
        "travelers": int(args.get("travelers") or 1),
        "hotel_rooms": int(args.get("rooms") or prefs.get("rooms") or 1),
        "hotel_area": args.get("area") or prefs.get("hotel_area"),
        "language": language,
    }
    try:
        hotels = search_hotels(brief) or []
    except Exception:
        logger.exception("search_hotels failed")
        hotels = []
    return {
        "status": "ok" if hotels else "unavailable",
        "tool": "search_hotels",
        "hotels": hotels,
        "requires_follow_up": False,
        "trip_context_patch": _trip_patch_from_hotel(original),
        "preference_patch": {"hotel_area": original["area"]} if original.get("area") else {},
    }


def run_record_trip(args: dict, state: dict) -> dict:
    """Persist explicit facts only. This tool does not search or plan."""
    original = dict(args)
    patch = _explicit(
        original,
        "origin",
        "destination",
        "start_date",
        "end_date",
        "travelers",
        "days",
        "language",
    )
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
    from smartflight.services.scenic_5a import search_scenic_5a

    ctx = state.get("trip_context") or {}
    place = (args.get("place") or args.get("spot_name") or "").strip()
    original = dict(args)
    if not place:
        return _needs("query_attractions", ["place"], original)
    language = args.get("language") or ctx.get("language") or "zh"
    only_5a = bool(args.get("only_5a", True))
    brief = {
        "destination": place,
        "scenic_region": place,
        "scenic_query": (args.get("spot_name") or "").strip(),
        "scenic_5a_only": only_5a,
        "language": language,
    }
    cards = search_scenic_5a(brief)
    return {
        "status": "ok" if cards else "unavailable",
        "tool": "query_attractions",
        "attractions": cards,
        "requires_follow_up": False,
        "trip_context_patch": {"destination": original["place"]} if original.get("place") else {},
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
                "result_store": dict(state.get("result_store") or {}),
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
    with ThreadPoolExecutor(max_workers=max(1, len(prepared))) as pool:
        for index, payload in pool.map(_one, prepared):
            ordered[index] = payload
    state_executed = list(seen)
    for payload in ordered:
        if isinstance(payload, dict):
            payload["_executed_calls"] = state_executed
    return [item or {"status": "unavailable"} for item in ordered]
