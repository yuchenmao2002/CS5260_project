"""NLU: Parse user intent from natural language using LangGraph agent."""

from datetime import date, datetime
import logging
import re
from uuid import uuid4

from smartflight.agent.runtime import get_graph
from smartflight.config import settings
from smartflight.services.progress import ProgressCancelledError
from smartflight.services.thread_lock import lock_for

# Compatibility alias: tests and callers may still patch `nlu.graph`.
graph = None
from smartflight.services.trip_discussion import (
    advance_trip_discussion,
    detect_trip_flags,
    infer_relative_start,
    is_unrelated_switch,
    mentions_flights,
    mentions_hotels,
    mentions_itinerary,
)

logger = logging.getLogger(__name__)

AIRPORT_HINTS: dict[str, tuple[str, ...]] = {
    "SIN": ("singapore", "asia/singapore", "sg", "新加坡"),
    "NRT": ("narita", "成田"),
    "HND": ("haneda", "羽田"),
    "TYO": ("tokyo", "japan", "asia/tokyo", "东京", "東京"),
    "PEK": ("beijing capital", "北京首都", "首都机场"),
    "PKX": ("daxing", "大兴"),
    "LJG": ("lijiang", "丽江"),
    "PVG": ("pudong", "浦东"),
    "SHA": ("hongqiao", "虹桥"),
    "KIX": ("osaka", "kix", "大阪"),
    "LON": ("london", "europe/london", "uk"),
    "KUL": ("malaysia", "kuala lumpur", "asia/kuala_lumpur"),
}
# Explicit IATA pairs in bilingual messages: SIN到NRT / SIN to NRT / SIN→NRT
EXPLICIT_IATA_ROUTE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z]{3})(?![A-Za-z0-9])"
    r".{0,12}?"
    r"(?:到|至|飞往|飞去|→|->|to)"
    r".{0,12}?"
    r"(?<![A-Za-z0-9])([A-Z]{3})(?![A-Za-z0-9])",
    re.I,
)
EXPLICIT_IATA_CODE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{3})(?![A-Za-z0-9])")

AIRLINE_HINTS: dict[str, tuple[str, ...]] = {
    "SQ": ("singapore airlines", "singapore airline", "sia", "sq"),
    "TR": ("scoot", "tr"),
    "CX": ("cathay", "cathay pacific", "cx"),
    "JL": ("japan airlines", "jal", "jl"),
    "NH": ("ana", "all nippon", "nh"),
    "AK": ("airasia", "air asia", "ak"),
}

DIRECT_TRUE_HINTS = ("direct", "non-stop", "nonstop", "no layover")
DIRECT_FALSE_HINTS = ("don't mind stops", "dont mind stops", "with stops is fine", "layover is fine")

PRICE_MAX_PATTERN = re.compile(r"(?:under|below|less than|max(?:imum)?(?: price)?)[^\d]*(\d+(?:\.\d+)?)", re.I)
PRICE_MIN_PATTERN = re.compile(r"(?:over|above|min(?:imum)?(?: price)?)[^\d]*(\d+(?:\.\d+)?)", re.I)
PRICE_AROUND_PATTERN = re.compile(r"(?:around|about)[^\d]*(\d+(?:\.\d+)?)", re.I)
ORIGIN_FROM_PATTERN = re.compile(
    r"\bfrom\s+([a-zA-Z\s]+?)(?:\s+\bto\b|,|$|\s+(?:june|jun|next|this|tomorrow|today|on)\b)",
    re.I,
)
DESTINATION_TO_PATTERN = re.compile(
    r"\bto\s+([a-zA-Z\s]+?)(?:$|\s+(?:next|this|tomorrow|today|on|under|below|less|more|above|around|about|with|for|return|round)\b)",
    re.I,
)
DATE_RANGE_PATTERN = re.compile(
    r"(?:june|jun)\s+(\d{1,2})(?:\s*(?:to|-)\s*(\d{1,2}))?",
    re.I,
)
MONTH_ONLY_PATTERN = re.compile(r"\b(?:june|jun)\b", re.I)
BROAD_DESTINATION_HINTS: dict[str, tuple[str, ...]] = {
    "Europe": ("europe",),
}
BROAD_DESTINATION_RECOMMENDATIONS: dict[str, list[str]] = {
    "Europe": ["LON", "PAR", "ROM", "AMS", "BCN"],
}
HOLIDAY_DURATION_HINTS = ("for a few days", "few days")
EMAIL_PATTERN = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
ALERT_HINTS = ("notify", "notify me", "email me", "send me", "alert me", "let me know")
CANCEL_ALERT_HINTS = ("do not notify", "don't notify", "stop notify", "stop notifying", "cancel alert", "stop alert")


def _resolve_session_id(session_id: str | None) -> str:
    return session_id or f"chat-{uuid4()}"


def _build_input_state(
    message: str,
    user_context: dict | None,
    session_id: str,
    progress_id: str | None,
    previous_state: dict | None = None,
) -> dict:
    """
    Build only the fresh per-turn input state.

    Previous graph state will be restored automatically by LangGraph
    via the checkpointer using thread_id.
    """
    previous_state = previous_state or {}
    return {
        "session_id": session_id,
        "progress_id": progress_id,
        "user_input": message,
        "user_context": user_context or {},
        "flight_query": previous_state.get("flight_query"),
        "clarification": previous_state.get("clarification"),
        "flight_preference": previous_state.get("flight_preference"),
        "alert_request": previous_state.get("alert_request"),
        "error_message": None,
        "flight_choices": None,
        "travel_intent": previous_state.get("travel_intent"),
        "trip_brief": previous_state.get("trip_brief"),
        "trip_clarification": previous_state.get("trip_clarification"),
        # Live prices / hours / weather cards are turn-scoped and must not leak.
        "hotel_choices": None,
        "attraction_choices": None,
        "itinerary_plan": None,
        # Durable attraction memory survives across turns (identity ≠ live price cards).
        "attraction_result_sets": previous_state.get("attraction_result_sets"),
        "attraction_selection": previous_state.get("attraction_selection"),
        "pending_clarification": previous_state.get("pending_clarification")
        or (previous_state.get("trip_brief") or {}).get("pending_clarification"),
        "trip_brief_version": previous_state.get("trip_brief_version"),
        "trip_task_id": previous_state.get("trip_task_id"),
        # Fresh turn decision; history includes assistant replies when persisted by chat.
        "turn_decision": None,
        "history": previous_state.get("history"),
    }


def _active_graph():
    return graph if graph is not None else get_graph()


def _get_previous_state(session_id: str) -> dict:
    snapshot = _active_graph().get_state({"configurable": {"thread_id": session_id}})
    values = getattr(snapshot, "values", None)
    return values if isinstance(values, dict) else {}


def _safe_get_previous_state(session_id: str) -> dict:
    try:
        previous_state = _get_previous_state(session_id)
        logger.info(
            "Previous chat state found" if previous_state else "Previous chat state missing",
            extra={"session_id": session_id},
        )
        return previous_state
    except Exception:
        logger.warning(
            "Previous chat state lookup failed",
            extra={"session_id": session_id},
            exc_info=True,
        )
        return {}


def _append_history(result: dict, previous_history: list[dict], max_turns: int = 20) -> dict:
    from smartflight.services.turn_decision import HISTORY_LIMIT

    limit = max(max_turns, HISTORY_LIMIT)
    history = list(previous_history)
    history.append(
        {
            "user_input": result.get("user_input"),
            "flight_query": result.get("flight_query"),
            "clarification": result.get("clarification"),
            "flight_preference": result.get("flight_preference"),
            "trip_brief": result.get("trip_brief"),
            "trip_clarification": result.get("trip_clarification"),
            "turn_decision": result.get("turn_decision"),
            "assistant_reply": result.get("assistant_reply"),
            "attraction_summary": result.get("attraction_summary"),
        }
    )
    result["history"] = history[-limit:]
    return result


def _persist_fallback_result(result: dict, session_id: str) -> None:
    try:
        _active_graph().update_state({"configurable": {"thread_id": session_id}}, result)
    except Exception:
        logger.warning(
            "Fallback parser state persistence failed",
            extra={"session_id": session_id},
            exc_info=True,
        )


def _match_airport_hint(text: str) -> str | None:
    normalized = text.lower()
    for airport_code, hints in AIRPORT_HINTS.items():
        if any(hint in normalized for hint in hints):
            return airport_code
    return None


def extract_explicit_iata_route(message: str) -> tuple[str | None, list[str]]:
    """Deterministic IATA origin/destination from explicit codes in the message."""
    text = message or ""
    route = EXPLICIT_IATA_ROUTE.search(text)
    if route:
        origin = route.group(1).upper()
        dest = route.group(2).upper()
        if origin != dest:
            return origin, [dest]
    codes = [c.upper() for c in EXPLICIT_IATA_CODE.findall(text)]
    # Prefer known airport codes; keep order of appearance.
    known = [c for c in codes if c in AIRPORT_HINTS]
    if len(known) >= 2:
        return known[0], [known[1]]
    if len(known) == 1:
        return known[0], []
    return None, []


def _infer_origin(message: str, user_context: dict | None, previous_query: dict) -> tuple[str | None, bool]:
    explicit_origin, _ = extract_explicit_iata_route(message)
    if explicit_origin:
        return explicit_origin, True

    if origin_match := ORIGIN_FROM_PATTERN.search(message):
        explicit_origin = _match_airport_hint(origin_match.group(1))
        if explicit_origin:
            return explicit_origin, True
    # Chinese 「从X」 / 「X出发」
    cn_origin = re.search(
        r"(?:从|出发地(?:是|为|:)?)\s*([\u4e00-\u9fffA-Za-z]{2,20})|"
        r"([\u4e00-\u9fffA-Za-z]{2,12})出发",
        message or "",
    )
    if cn_origin:
        token = (cn_origin.group(1) or cn_origin.group(2) or "").strip()
        hit = _match_airport_hint(token)
        if hit:
            return hit, True
    if re.search(r"\bto\b", message or "", re.I):
        explicit_origin = _match_airport_hint(re.split(r"\bto\b", message, flags=re.I)[0])
        if explicit_origin:
            return explicit_origin, True

    previous_origin = previous_query.get("from_airport")
    if previous_origin:
        return previous_origin, True

    # Durable profile home city (user panel prefs) — same priority as device location.
    prefs = (user_context or {}).get("preferences") or {}
    if hasattr(prefs, "model_dump"):
        prefs = prefs.model_dump()
    if isinstance(prefs, dict):
        home = (prefs.get("homeCity") or "").strip()
        if home:
            home_match = _match_airport_hint(home)
            if not home_match:
                try:
                    from smartflight.services.trip_flight_bridge import airports_for_city

                    codes = airports_for_city(home, allow_llm=False)
                    home_match = codes[0] if codes else None
                except Exception:
                    home_match = None
            if home_match:
                return home_match, True

    location = (user_context or {}).get("location") or ""
    time_zone = (user_context or {}).get("timeZone") or ""
    context_match = _match_airport_hint(f"{location} {time_zone}")
    if context_match:
        return context_match, True

    return None, False


def _infer_destination_scope(message: str, previous_query: dict) -> str | None:
    normalized = message.lower()
    for scope, hints in BROAD_DESTINATION_HINTS.items():
        if any(hint in normalized for hint in hints):
            return scope
    return previous_query.get("destination_scope")


def _infer_destinations(message: str, previous_query: dict, from_airport: str | None) -> list[str]:
    _, route_dests = extract_explicit_iata_route(message)
    if route_dests:
        return [code for code in route_dests if code != from_airport]

    if destination_match := DESTINATION_TO_PATTERN.search(message):
        explicit_destination = _match_airport_hint(destination_match.group(1))
        if explicit_destination and explicit_destination != from_airport:
            return [explicit_destination]

    # Chinese 「到/去/飞往 X」
    cn_dest = re.search(
        r"(?:到|去|飞往|飞去|前往)\s*([\u4e00-\u9fffA-Za-z]{2,20})",
        message or "",
    )
    if cn_dest:
        hit = _match_airport_hint(cn_dest.group(1))
        if hit and hit != from_airport:
            return [hit]

    normalized = (message or "").lower()
    matched_destinations = [
        airport_code
        for airport_code, hints in AIRPORT_HINTS.items()
        if airport_code != from_airport and any(hint in normalized for hint in hints)
    ]
    # Prefer concrete airport codes over metro umbrellas when both match.
    concrete = [code for code in matched_destinations if code not in {"TYO", "LON"}]
    if concrete:
        return concrete[:3]
    if matched_destinations:
        return matched_destinations[:3]

    previous_destinations = previous_query.get("to_airports")
    if previous_destinations:
        return list(previous_destinations)

    return []


def _recommended_destinations_for_scope(destination_scope: str | None) -> list[str]:
    if not destination_scope:
        return []
    return list(BROAD_DESTINATION_RECOMMENDATIONS.get(destination_scope, []))


def _infer_trip(message: str, previous_query: dict) -> str:
    normalized = message.lower()
    if any(keyword in normalized for keyword in ("round trip", "round-trip", "return")):
        return "round_trip"
    return previous_query.get("trip") or "one_way"


def _has_holiday_duration_intent(message: str) -> bool:
    normalized = message.lower()
    return any(hint in normalized for hint in HOLIDAY_DURATION_HINTS)


def _infer_dates(message: str, previous_query: dict) -> tuple[str | None, str | None]:
    text = message or ""
    # ISO or numeric: 2027-01-15 / 2027年1月15日
    iso = re.search(
        r"(20\d{2})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})\s*日?",
        text,
    )
    if iso:
        departure_date = f"{int(iso.group(1)):04d}-{int(iso.group(2)):02d}-{int(iso.group(3)):02d}"
        ret = re.search(
            r"(?:返回|回程|到|至|-)\s*(20\d{2})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})\s*日?",
            text[iso.end() :],
        )
        return_date = None
        if ret:
            return_date = (
                f"{int(ret.group(1)):04d}-{int(ret.group(2)):02d}-{int(ret.group(3)):02d}"
            )
        return departure_date, return_date or previous_query.get("return_date")

    if match := DATE_RANGE_PATTERN.search(text):
        year = datetime.now().year
        month = 6
        start_day = int(match.group(1))
        end_day = int(match.group(2)) if match.group(2) else None

        departure_date = f"{year:04d}-{month:02d}-{start_day:02d}"
        return_date = f"{year:04d}-{month:02d}-{end_day:02d}" if end_day else None
        return departure_date, return_date

    if MONTH_ONLY_PATTERN.search(text):
        return None, None

    relative = infer_relative_start(text, date.today())
    if relative:
        return relative.isoformat(), previous_query.get("return_date")

    return previous_query.get("departure_date"), previous_query.get("return_date")


def _build_clarification(
    *,
    from_airport: str | None,
    origin_reliable: bool,
    to_airports: list[str],
    destination_scope: str | None,
    departure_date: str | None,
    return_date: str | None,
    trip: str,
    holiday_duration_intent: bool,
    partial_query: dict,
) -> dict | None:
    needed_fields: list[str] = []
    if not origin_reliable or not from_airport:
        needed_fields.append("origin")
    if not to_airports and not destination_scope:
        needed_fields.append("destination")
    elif destination_scope and not to_airports:
        needed_fields.append("destination_choice")
    if not departure_date:
        needed_fields.append("departure_date")
    if (trip == "round_trip" or holiday_duration_intent) and not return_date:
        needed_fields.append("return_date_or_duration")

    if not needed_fields:
        return None

    question_parts: list[str] = []
    if "origin" in needed_fields:
        question_parts.append("where you will depart from")
    if "destination" in needed_fields:
        question_parts.append("which city or region you want to visit")
    if "departure_date" in needed_fields:
        question_parts.append("roughly when you want to depart")
    if "return_date_or_duration" in needed_fields:
        question_parts.append("how many days you will stay or when you will return")

    if question_parts:
        question = "Sure, I need to confirm " + ", ".join(question_parts) + "."
    else:
        label = destination_scope or "that region"
        question = (
            f"For {label}, would you like to choose specific cities, "
            "or should I suggest 3-5 popular or lower-price cities?"
        )

    if destination_scope and "destination_choice" in needed_fields and question_parts:
        question += f" For {destination_scope}, I can later suggest popular or lower-price cities."

    return {
        "needed_fields": needed_fields,
        "question": question,
        "partial_flight_query": partial_query,
        "can_search": False,
    }


def _infer_preference(
    message: str,
    previous_preference: dict,
    context_filters: list[dict] | None = None,
) -> dict:
    normalized = message.lower()
    preference = dict(previous_preference)

    if any(hint in normalized for hint in DIRECT_TRUE_HINTS):
        preference["direct_only"] = True
        preference["max_stops"] = 0
        preference["min_stops"] = None
    elif any(hint in normalized for hint in DIRECT_FALSE_HINTS):
        preference["direct_only"] = False

    if "max 1 stop" in normalized or "up to 1 stop" in normalized:
        preference["direct_only"] = False
        preference["max_stops"] = 1
        preference["min_stops"] = None

    if "2+ stops" in normalized or "at least 2 stops" in normalized:
        preference["direct_only"] = False
        preference["max_stops"] = None
        preference["min_stops"] = 2

    matched_airlines = [
        airline_code
        for airline_code, hints in AIRLINE_HINTS.items()
        if any(hint in normalized for hint in hints)
    ]
    if matched_airlines:
        preference["preferred_airlines"] = matched_airlines

    for raw_filter in (context_filters or []):
        filter_id = str(raw_filter.get("id") or "").strip()
        filter_label = str(raw_filter.get("label") or "").strip()
        if filter_id == "stops":
            if filter_label == "Direct flights only":
                preference["direct_only"] = True
                preference["max_stops"] = 0
                preference["min_stops"] = None
            elif filter_label == "Max 1 stop":
                preference["direct_only"] = False
                preference["max_stops"] = 1
                preference["min_stops"] = None
            elif filter_label == "2+ stops":
                preference["direct_only"] = False
                preference["max_stops"] = None
                preference["min_stops"] = 2
        elif filter_id.startswith("airline-"):
            airline_code = filter_id.removeprefix("airline-").upper()
            if airline_code:
                preference["preferred_airlines"] = [airline_code]

    if around_match := PRICE_AROUND_PATTERN.search(message):
        price = float(around_match.group(1))
        preference["min_price"] = round(price * 0.9, 2)
        preference["max_price"] = round(price * 1.1, 2)
    else:
        if max_match := PRICE_MAX_PATTERN.search(message):
            preference["max_price"] = float(max_match.group(1))
        if min_match := PRICE_MIN_PATTERN.search(message):
            preference["min_price"] = float(min_match.group(1))

    return preference


def _extract_email(text: str) -> str | None:
    match = EMAIL_PATTERN.search(text or "")
    return match.group(0).strip() if match else None


def _infer_alert_request(message: str, previous_alert_request: dict | None) -> dict | None:
    normalized = (message or "").lower()
    email = _extract_email(message)
    previous = dict(previous_alert_request or {})
    enabled = bool(previous.get("enabled", False))
    intent = previous.get("intent")

    if any(hint in normalized for hint in CANCEL_ALERT_HINTS):
        if email:
            previous["email"] = email
        previous["enabled"] = False
        previous["intent"] = "cancel"
        return previous

    if any(hint in normalized for hint in ALERT_HINTS):
        enabled = True
        intent = "create"

    if email:
        previous["email"] = email
        if any(hint in normalized for hint in ALERT_HINTS):
            enabled = True
            intent = "create"

    if not enabled and not previous.get("email"):
        return previous or None

    previous["enabled"] = bool(enabled)
    if intent:
        previous["intent"] = intent
    return previous


def _trip_is_open(previous_state: dict) -> bool:
    clarification = previous_state.get("trip_clarification") or {}
    if clarification.get("action") == "discuss":
        return True
    intent = previous_state.get("travel_intent") or {}
    return bool(
        intent.get("wants_itinerary")
        or intent.get("wants_hotels")
        or intent.get("wants_attractions")
    )


def _should_discuss_trip(message: str, previous_state: dict) -> bool:
    if is_unrelated_switch(message):
        return False
    # Prefer continuing an open trip; emergency heuristics only for cold-start fallback.
    if _trip_is_open(previous_state):
        return True
    clarification = previous_state.get("trip_clarification") or {}
    if clarification.get("phase") == "destination_pick":
        return True
    flags = detect_trip_flags(message)
    if flags.get("wants_itinerary") or flags.get("wants_hotels") or flags.get("wants_attractions"):
        return True
    from smartflight.services.destination_recommend import infer_destination_criteria

    if infer_destination_criteria(message).get("tags"):
        return True
    return False


def _fallback_wants_flights(message: str, previous_state: dict) -> bool:
    from smartflight.services.trip_discussion import excludes_flights_and_hotels

    flags = detect_trip_flags(message)
    # Explicit product exclusion / itinerary-only wording must win over bare
    # token hits like 「机票」inside 「不查机票」.
    if excludes_flights_and_hotels(message) or (
        flags.get("wants_itinerary") and not flags.get("wants_flights")
    ):
        return False
    if flags.get("wants_attractions") and not flags.get("wants_flights"):
        return False
    if flags.get("wants_flights") or (
        mentions_flights(message) and not excludes_flights_and_hotels(message)
    ):
        # Only treat as a flight ask when heuristics did not already clear the flag.
        if flags.get("wants_flights"):
            return True
        if mentions_flights(message) and not flags.get("wants_itinerary") and not flags.get("wants_hotels"):
            return True
    previous_intent = previous_state.get("travel_intent") or {}
    # Keep flight intent across trip discussion / confirmation turns ("yes", preferences, …).
    if previous_intent.get("wants_flights") and not flags.get("wants_attractions") and not flags.get(
        "wants_itinerary"
    ):
        if excludes_flights_and_hotels(message):
            return False
        return True
    if (previous_state.get("flight_query") or previous_state.get("clarification")) and not _should_discuss_trip(message, previous_state):
        return True
    if (
        mentions_itinerary(message)
        or mentions_hotels(message)
        or flags.get("wants_attractions")
        or _trip_is_open(previous_state)
    ):
        return False
    return True


def _trip_fallback_updates(
    message: str,
    previous_state: dict,
    progress_id: str | None,
    user_context: dict | None = None,
) -> dict:
    if not _should_discuss_trip(message, previous_state):
        return {}

    from smartflight.services.intent_validate import flags_to_ops, merge_product_ops, validate_travel_intent

    previous_intent = dict(previous_state.get("travel_intent") or {})
    flags = detect_trip_flags(message)
    # Bounded fallback: map heuristic flags to enable/disable/keep, not sticky-OR.
    if not flags.get("wants_flights") and _fallback_wants_flights(message, previous_state):
        flags = dict(flags)
        flags["wants_flights"] = True
    intent = validate_travel_intent(
        merge_product_ops(
            previous_intent,
            flags_to_ops(flags, previous_intent, message=message),
            intent_source="fallback",
        )
    )
    prefs = (user_context or {}).get("preferences")
    if isinstance(prefs, dict):
        pass
    elif prefs is not None and hasattr(prefs, "model_dump"):
        prefs = prefs.model_dump()
    else:
        prefs = prefs if isinstance(prefs, dict) else None
    # Emergency path only: DeepSeek failed or disabled. Prefer agent extract_trip when available.
    from smartflight.services.pending_clarification import is_open, merge_resume_intent

    pending = previous_state.get("pending_clarification") or (
        (previous_state.get("trip_brief") or {}).get("pending_clarification")
    )
    # Fallback path: merge resume intent unless product mode already replaced to attractions-only.
    from smartflight.services.trip_discussion import resolve_product_mode

    if is_open(pending) and resolve_product_mode(intent) != "attractions_only":
        intent = merge_resume_intent(intent, pending)

    brief, clarification = advance_trip_discussion(
        previous_state.get("trip_brief"),
        message,
        intent,
        history=previous_state.get("history"),
        use_text_heuristics=True,
        user_preferences=prefs,
        attraction_selection=previous_state.get("attraction_selection"),
        attraction_result_sets=previous_state.get("attraction_result_sets"),
        pending_clarification=pending,
    )
    updates = {
        "travel_intent": intent,
        "trip_brief": brief,
        "trip_clarification": clarification,
        "hotel_choices": None,
        "attraction_choices": None,
        "itinerary_plan": None,
        # Keep durable attraction memory on the emergency path as well.
        "attraction_result_sets": previous_state.get("attraction_result_sets"),
        "attraction_selection": previous_state.get("attraction_selection"),
        "pending_clarification": brief.get("pending_clarification"),
        "trip_brief_version": previous_state.get("trip_brief_version"),
        "trip_task_id": previous_state.get("trip_task_id"),
    }
    # Tool fan-out (hotels / itinerary / flights) happens in _run_trip_tools_parallel
    # so flights can share the same pool instead of waiting for trip tools.
    return updates


def _run_trip_tools_parallel(
    *,
    intent: dict,
    brief: dict,
    clarification: dict,
    message: str,
    progress_id: str | None,
    previous_state: dict,
    flight_query: dict | None = None,
) -> dict:
    """Run hotel / itinerary / flight searches concurrently when action == plan."""
    if clarification.get("action") != "plan":
        return {}

    from concurrent.futures import ThreadPoolExecutor

    from smartflight.deprecated.agent.plan_trip import plan_trip_node
    from smartflight.agent.search_flights import search_flights_node
    from smartflight.deprecated.agent.search_hotels_node import search_hotels_node

    plan_state = {
        "travel_intent": intent,
        "trip_brief": brief,
        "user_input": message,
        "progress_id": progress_id,
        "attraction_result_sets": previous_state.get("attraction_result_sets"),
        "attraction_selection": previous_state.get("attraction_selection"),
        "pending_clarification": brief.get("pending_clarification"),
        "trip_brief_version": previous_state.get("trip_brief_version"),
        "turn_decision": previous_state.get("turn_decision"),
        "history": previous_state.get("history"),
    }
    wants_hotels = bool(intent.get("wants_hotels"))
    wants_itinerary_work = bool(intent.get("wants_itinerary") or intent.get("wants_attractions"))
    # Caller only passes flight_query when a live search should run.
    wants_flights = bool(flight_query)

    updates: dict = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        hotel_fut = pool.submit(search_hotels_node, plan_state) if wants_hotels else None
        # Hotels-only → skip itinerary node; otherwise run plan_trip (attractions / days).
        plan_fut = (
            pool.submit(plan_trip_node, plan_state)
            if wants_itinerary_work or not wants_hotels
            else None
        )
        flight_fut = (
            pool.submit(
                search_flights_node,
                {"flight_query": flight_query, "progress_id": progress_id},
            )
            if wants_flights
            else None
        )

        hotel_updates = hotel_fut.result() if hotel_fut is not None else {}
        plan_updates = plan_fut.result() if plan_fut is not None else {}
        flight_updates = flight_fut.result() if flight_fut is not None else {}

    if hotel_updates:
        updates.update(hotel_updates)
    if plan_updates:
        updates.update(plan_updates)
    if hotel_updates.get("hotel_choices") is not None:
        updates["hotel_choices"] = hotel_updates["hotel_choices"]
    if flight_updates:
        updates["flight_choices"] = flight_updates.get("flight_choices")
        if flight_updates.get("error_message"):
            updates["error_message"] = flight_updates.get("error_message")
    if plan_fut is None and wants_hotels and not wants_itinerary_work:
        # Hotels-only plan: mark trip ready like plan_trip would.
        brief_out = dict(brief)
        brief_out["discussion_phase"] = "ready"
        brief_out["confirmed"] = True
        updates["trip_brief"] = brief_out
        updates["trip_clarification"] = {
            "needed_fields": [],
            "question": "",
            "phase": "ready",
            "can_plan": True,
            "action": "plan",
        }
    return updates


def _fallback_result(
    message: str,
    user_context: dict | None,
    previous_state: dict,
    session_id: str,
    progress_id: str | None,
    error: Exception | str,
) -> dict:
    logger.info(
        "Fallback parser used",
        extra={"session_id": session_id},
    )
    previous_clarification = previous_state.get("clarification") or {}
    previous_query = previous_state.get("flight_query") or previous_clarification.get("partial_flight_query") or {}
    previous_preference = dict(previous_state.get("flight_preference") or {})
    previous_history = list(previous_state.get("history") or [])
    previous_alert_request = dict(previous_state.get("alert_request") or {})
    context_filters = list((user_context or {}).get("filters") or [])
    profile_prefs = (user_context or {}).get("preferences") or {}
    if hasattr(profile_prefs, "model_dump"):
        profile_prefs = profile_prefs.model_dump()
    if isinstance(profile_prefs, dict) and profile_prefs.get("directOnly"):
        if previous_preference.get("direct_only") is None:
            previous_preference["direct_only"] = True
        if previous_preference.get("max_stops") is None:
            previous_preference["max_stops"] = 0
    trip_updates = _trip_fallback_updates(message, previous_state, progress_id, user_context)

    # Seed flight query from trip brief (if any) before fan-out so flights can run
    # in the same pool as hotels + itinerary.
    seeded_flight_query = None
    seeded_flight_clarification = None
    wants_flights_fallback = _fallback_wants_flights(message, previous_state)
    trip_brief = trip_updates.get("trip_brief") or previous_state.get("trip_brief")
    if (
        wants_flights_fallback
        and isinstance(trip_brief, dict)
        and (
            trip_brief.get("destination")
            or trip_brief.get("departure_city")
            or trip_brief.get("start_date")
        )
    ):
        from smartflight.services.trip_flight_bridge import enrich_flight_state_from_trip

        seed_state = {
            "travel_intent": {
                "wants_flights": True,
                **(trip_updates.get("travel_intent") or previous_state.get("travel_intent") or {}),
            },
            "trip_brief": trip_brief,
            "history": previous_history,
            "user_input": message,
            "flight_query": previous_query,
            "clarification": previous_clarification,
        }
        seeded = enrich_flight_state_from_trip(seed_state, {})
        seeded_flight_query = seeded.get("flight_query")
        seeded_flight_clarification = seeded.get("clarification")

    trip_clarification = trip_updates.get("trip_clarification") or {}
    if trip_updates and trip_clarification.get("action") == "plan":
        tool_updates = _run_trip_tools_parallel(
            intent=trip_updates.get("travel_intent") or previous_state.get("travel_intent") or {},
            brief=trip_updates.get("trip_brief") or {},
            clarification=trip_clarification,
            message=message,
            progress_id=progress_id,
            previous_state=previous_state,
            flight_query=seeded_flight_query,
        )
        if tool_updates:
            trip_updates = {**trip_updates, **tool_updates}

    def _finish(payload, history):
        if trip_updates:
            payload = {**payload, **trip_updates}
        return _append_history(payload, history)

    if not wants_flights_fallback:
        return _finish(
            {
                "session_id": session_id,
                "progress_id": progress_id,
                "user_input": message,
                "user_context": user_context or {},
                "flight_query": None,
                "clarification": None,
                "flight_preference": previous_preference,
                "alert_request": _infer_alert_request(message, previous_alert_request),
                "error_message": None,
                "flight_choices": None,
            },
            previous_history,
        )

    # When flights are requested with a trip brief, prefer the seeded parallel search.
    if seeded_flight_query:
        return _finish(
            {
                "session_id": session_id,
                "progress_id": progress_id,
                "user_input": message,
                "user_context": user_context or {},
                "flight_query": seeded_flight_query,
                "clarification": None,
                "flight_preference": previous_preference,
                "alert_request": _infer_alert_request(message, previous_alert_request),
                "error_message": trip_updates.get("error_message"),
                "flight_choices": trip_updates.get("flight_choices"),
            },
            previous_history,
        )
    if seeded_flight_clarification:
        return _finish(
            {
                "session_id": session_id,
                "progress_id": progress_id,
                "user_input": message,
                "user_context": user_context or {},
                "flight_query": None,
                "clarification": seeded_flight_clarification,
                "flight_preference": previous_preference,
                "alert_request": _infer_alert_request(message, previous_alert_request),
                "error_message": None,
                "flight_choices": None,
            },
            previous_history,
        )

    trip = _infer_trip(message, previous_query)
    holiday_duration_intent = _has_holiday_duration_intent(message)
    if holiday_duration_intent:
        trip = "round_trip"
    from_airport, origin_reliable = _infer_origin(message, user_context, previous_query)
    destination_scope = _infer_destination_scope(message, previous_query)
    to_airports = _infer_destinations(message, previous_query, from_airport)
    if destination_scope and not to_airports:
        to_airports = _recommended_destinations_for_scope(destination_scope)
    departure_date, return_date = _infer_dates(message, previous_query)
    inferred_preference = _infer_preference(message, previous_preference, context_filters)
    inferred_alert_request = _infer_alert_request(message, previous_alert_request)

    partial_query = {
        "from_airport": from_airport,
        "to_airports": to_airports,
        "destination_scope": destination_scope,
        "departure_date": departure_date,
        "return_date": return_date,
        "passengers": previous_query.get("passengers") or 1,
        "seat_classes": previous_query.get("seat_classes") or "economy",
        "trip": trip,
        "is_multi_destination": previous_query.get(
            "is_multi_destination",
            bool(destination_scope) or len(to_airports) > 1,
        ),
        "description_of_recommendation": previous_query.get("description_of_recommendation"),
    }
    partial_query = {
        key: value for key, value in partial_query.items() if value not in (None, [], "")
    }

    if from_airport in to_airports:
        return _finish(
            {
                "session_id": session_id,
                "progress_id": progress_id,
                "user_input": message,
                "user_context": user_context or {},
                "flight_query": None,
                "clarification": None,
                "flight_preference": inferred_preference,
                "alert_request": inferred_alert_request,
                "error_message": (
                    f"Your origin and destination both seem to be {from_airport}. "
                    "Please specify a different destination."
                ),
                "flight_choices": None,
            },
            previous_history,
        )

    clarification = _build_clarification(
        from_airport=from_airport,
        origin_reliable=origin_reliable,
        to_airports=to_airports,
        destination_scope=destination_scope,
        departure_date=departure_date,
        return_date=return_date,
        trip=trip,
        holiday_duration_intent=holiday_duration_intent,
        partial_query=partial_query,
    )
    if clarification:
        return _finish(
            {
                "session_id": session_id,
                "progress_id": progress_id,
                "user_input": message,
                "user_context": user_context or {},
                "flight_query": None,
                "clarification": clarification,
                "flight_preference": inferred_preference,
                "alert_request": inferred_alert_request,
                "error_message": None,
                "flight_choices": None,
            },
            previous_history,
        )

    flight_query = {
        "from_airport": from_airport,
        "to_airports": to_airports,
        "departure_date": departure_date,
        "return_date": return_date,
        "passengers": previous_query.get("passengers") or 1,
        "seat_classes": previous_query.get("seat_classes") or "economy",
        "trip": trip,
        "is_multi_destination": previous_query.get("is_multi_destination", len(to_airports) > 1),
        "description_of_recommendation": previous_query.get("description_of_recommendation"),
    }
    if destination_scope:
        flight_query["destination_scope"] = destination_scope

    return _finish(
        {
            "session_id": session_id,
            "progress_id": progress_id,
            "user_input": message,
            "user_context": user_context or {},
            "flight_query": flight_query,
            "clarification": None,
            "flight_preference": inferred_preference,
            "alert_request": inferred_alert_request,
            "error_message": None,
            "flight_choices": None,
        },
        previous_history,
    )


def run_flight_search(
    message: str,
    user_context: dict | None = None,
    session_id: str | None = None,
    progress_id: str | None = None,
) -> dict:
    """
    Run the full flight agent pipeline and return the graph state.
    """
    resolved_session_id = _resolve_session_id(session_id)
    lock = lock_for(resolved_session_id)

    with lock:
        try:
            if not settings.llm_enabled:
                logger.info(
                    "DeepSeek disabled; using fallback parser",
                    extra={"session_id": resolved_session_id},
                )
                raise ValueError("DEEPSEEK_API_KEY not set")

            from smartflight.services.privacy import scrub_user_text

            safe_message, _ = scrub_user_text(message)
            logger.info("DeepSeek extraction started", extra={"session_id": resolved_session_id})
            thread_config = {"configurable": {"thread_id": resolved_session_id}}
            result = _active_graph().invoke(
                {
                    "user_input": safe_message,
                    "session_id": resolved_session_id,
                    "progress_id": progress_id,
                    "user_context": user_context or {},
                },
                config=thread_config,
            )
            logger.info(
                "DeepSeek extraction completed",
                extra={
                    "session_id": resolved_session_id,
                    "flights_count": len(result.get("flight_choices") or []),
                },
            )
            return result
        except ProgressCancelledError:
            raise
        except Exception as e:
            logger.exception("ReAct turn failed")
            return {
                "session_id": resolved_session_id,
                "progress_id": progress_id,
                "user_input": message,
                "messages": [{"role": "assistant", "content": "This turn failed before a reliable answer was ready."}],
                "result_store": {"this_turn": {}},
                "error_message": str(e),
                "flight_choices": None,
                "hotel_choices": None,
                "itinerary_plan": None,
                "attraction_choices": None,
            }


def parse_flight_intent(message: str) -> dict:
    """
    Extract structured flight search parameters from user message using LLM.
    """
    result = run_flight_search(message)
    return {
        "flight_query": result.get("flight_query"),
        "clarification": result.get("clarification"),
        "flight_preference": result.get("flight_preference"),
        "error_message": result.get("error_message"),
    }
