"""Seed flight search fields from an agreed trip brief and chat history."""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, Field

from smartflight.services.trip_discussion import find_departure_city

logger = logging.getLogger(__name__)

# Common cities only — a cache / fast path. Unknown places resolve via LLM.
CITY_AIRPORTS: dict[str, list[str]] = {
    "Tokyo": ["NRT", "HND"],
    "Osaka": ["KIX", "ITM"],
    "Kyoto": ["KIX"],
    "Singapore": ["SIN"],
    # PVG is the international hub; SHA is mostly domestic and wastes search slots.
    "Shanghai": ["PVG"],
    "Beijing": ["PEK", "PKX"],
    "Hong Kong": ["HKG"],
    "Taipei": ["TPE"],
    "Seoul": ["ICN", "GMP"],
    "Bangkok": ["BKK"],
    "Paris": ["CDG", "ORY"],
    "London": ["LHR", "LGW"],
    "New York": ["JFK", "EWR", "LGA"],
    "Sydney": ["SYD"],
    "Rome": ["FCO"],
    "Barcelona": ["BCN"],
    "Bali": ["DPS"],
    "Dubai": ["DXB"],
    "Sapporo": ["CTS"],
    "Chengdu": ["CTU", "TFU"],
    "Chongqing": ["CKG"],
    "Guangzhou": ["CAN"],
    "Shenzhen": ["SZX"],
    "Hangzhou": ["HGH"],
    "Xi'an": ["XIY"],
    "Nanjing": ["NKG"],
    "Wuhan": ["WUH"],
    "Kunming": ["KMG"],
}

_AIRPORT_CACHE: dict[str, list[str]] = {}


class CityAirports(BaseModel):
    city: str = Field(description="Canonical city/region name in English when possible.")
    airport_codes: list[str] = Field(
        default_factory=list,
        description="IATA codes people fly to/from this place; primary first.",
    )
    confidence: str = Field(
        default="low",
        description="high | medium | low — use low when the place is unclear or has no airport.",
    )


def airports_for_city(city: str | None, *, allow_llm: bool = True) -> list[str]:
    """Map a city/region name to IATA codes. Local table first, then LLM for unknowns."""
    if not city:
        return []
    key = city.strip().lower()
    if not key:
        return []
    cached = _AIRPORT_CACHE.get(key)
    if cached is not None:
        return list(cached)
    for name, codes in CITY_AIRPORTS.items():
        if name.lower() == key:
            _AIRPORT_CACHE[key] = list(codes)
            return list(codes)
    if not allow_llm:
        return []
    resolved = _llm_resolve_airports(city.strip())
    # Cache negatives too so we do not spam the model on every turn.
    _AIRPORT_CACHE[key] = list(resolved)
    return list(resolved)


def clear_airport_cache() -> None:
    """Test helper."""
    _AIRPORT_CACHE.clear()


def _llm_resolve_airports(city: str) -> list[str]:
    from smartflight.config import settings

    if not settings.openai_enabled:
        return []
    try:
        from smartflight.services.llm import fast_model, get_llm_client

        client = get_llm_client()
        response = client.beta.chat.completions.parse(
            model=fast_model(),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Map a city or travel region (any language, including Chinese) "
                        "to commercial passenger airport IATA codes. "
                        "Return the main airport(s) travelers use for that place "
                        "(e.g. Chengdu→CTU/TFU, Bali→DPS, Kyoto→KIX). "
                        "airport_codes must be real 3-letter IATA codes, primary first. "
                        "If the input is not a real place with airports, return empty "
                        "airport_codes and confidence=low. Never invent fake codes."
                    ),
                },
                {"role": "user", "content": city},
            ],
            response_format=CityAirports,
        )
        parsed = response.choices[0].message.parsed
        if parsed is None:
            return []
        codes: list[str] = []
        for raw in parsed.airport_codes or []:
            code = str(raw).strip().upper()
            if re.fullmatch(r"[A-Z]{3}", code) and code not in codes:
                codes.append(code)
        if not codes:
            return []
        if str(parsed.confidence or "").lower() == "low" and len(codes) == 0:
            return []
        canon = (parsed.city or city).strip()
        if canon:
            # Grow the in-process table so later lookups skip the model.
            display = canon if re.search(r"[\u4e00-\u9fff]", canon) else canon.title()
            CITY_AIRPORTS.setdefault(display, list(codes))
            _AIRPORT_CACHE[canon.lower()] = list(codes)
        return codes
    except Exception:
        logger.warning("LLM city→airport resolve failed for %r", city, exc_info=True)
        return []


def enrich_flight_state_from_trip(state: dict, extracted: dict | None = None) -> dict:
    """Fill missing flight origin/destination/dates from the trip brief and history."""
    intent = state.get("travel_intent") or {}
    if not intent.get("wants_flights"):
        return extracted or {}

    brief = state.get("trip_brief") or {}
    history = state.get("history") or []
    message = state.get("user_input") or ""
    previous_query = (
        (extracted or {}).get("flight_query")
        or state.get("flight_query")
        or ((state.get("clarification") or {}).get("partial_flight_query"))
        or {}
    )
    clarification = (extracted or {}).get("clarification")
    if clarification is None:
        clarification = state.get("clarification")

    texts = [message] + [str(turn.get("user_input") or "") for turn in history[-5:]]
    joined = "\n".join(texts)

    origin_city = brief.get("departure_city") or find_departure_city(joined)
    if not origin_city:
        match = re.search(r"\bfrom\s+([A-Za-z][A-Za-z\s]{1,30})", joined, re.I)
        if match:
            origin_city = match.group(1).strip().title()

    dest_city = brief.get("destination")
    from_airport = previous_query.get("from_airport")
    to_airports = list(previous_query.get("to_airports") or [])

    origin_codes = airports_for_city(origin_city)
    if origin_codes:
        if not from_airport or from_airport not in origin_codes:
            from_airport = origin_codes[0]

    dest_codes = airports_for_city(dest_city)
    if dest_codes:
        # Drop stale destination airports when the trip brief city changed
        # (e.g. London LHR/LGW still present after switching to Paris).
        if not to_airports or not set(to_airports).intersection(dest_codes):
            to_airports = list(dest_codes)
    elif not to_airports:
        to_airports = []

    departure_date = brief.get("start_date") or previous_query.get("departure_date")
    return_date = brief.get("end_date") or previous_query.get("return_date")
    passengers = brief.get("travelers") or previous_query.get("passengers") or 1
    trip = previous_query.get("trip") or ("round_trip" if return_date else "one_way")

    partial = {
        "from_airport": from_airport,
        "to_airports": to_airports or None,
        "departure_date": departure_date,
        "return_date": return_date,
        "passengers": passengers,
        "seat_classes": previous_query.get("seat_classes") or "economy",
        "trip": trip,
        "is_multi_destination": False,
        "description_of_recommendation": previous_query.get("description_of_recommendation"),
    }
    partial = {key: value for key, value in partial.items() if value not in (None, [], "")}

    needed: list[str] = []
    if not partial.get("from_airport"):
        needed.append("origin")
    if not partial.get("to_airports"):
        needed.append("destination")
    if not partial.get("departure_date"):
        needed.append("departure_date")

    result = dict(extracted or {})
    if needed:
        question_parts = []
        if "origin" in needed:
            if origin_city:
                question_parts.append(
                    f"which airport near {origin_city} you depart from "
                    "(or confirm the city spelling)"
                )
            else:
                question_parts.append("where you will depart from")
        if "destination" in needed:
            if dest_city:
                question_parts.append(
                    f"which airport near {dest_city} you want to fly to "
                    "(or confirm the city spelling)"
                )
            else:
                question_parts.append("which city you want to fly to")
        if "departure_date" in needed:
            question_parts.append("roughly when you want to depart")
        result["flight_query"] = None
        result["clarification"] = {
            "needed_fields": needed,
            "question": "Sure, I need to confirm " + ", ".join(question_parts) + ".",
            "partial_flight_query": partial,
            "can_search": False,
        }
        return result

    result["flight_query"] = partial
    result["clarification"] = None
    return result
