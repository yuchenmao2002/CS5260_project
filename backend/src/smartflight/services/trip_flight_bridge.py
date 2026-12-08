"""Seed flight search fields from an agreed trip brief and chat history."""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, Field

from smartflight.services.trip_discussion import find_departure_city

logger = logging.getLogger(__name__)

# Cap airports returned for one place so province/region LLM answers cannot
# explode into PEK×(CTU,TFU,PZI,…) cartesian flight crawls.
MAX_AIRPORTS_PER_PLACE = 2

# Province / broad region → primary commercial hub(s) only (not every city airport).
REGION_HUB_AIRPORTS: dict[str, list[str]] = {
    "四川": ["CTU", "TFU"],
    "四川省": ["CTU", "TFU"],
    "Sichuan": ["CTU", "TFU"],
    "浙江": ["HGH"],
    "浙江省": ["HGH"],
    "Zhejiang": ["HGH"],
    "云南": ["KMG"],
    "云南省": ["KMG"],
    "Yunnan": ["KMG"],
    "陕西": ["XIY"],
    "陕西省": ["XIY"],
    "Shaanxi": ["XIY"],
    "湖南": ["CSX"],
    "湖南省": ["CSX"],
    "Hunan": ["CSX"],
    "广西": ["KWL"],
    "广西壮族自治区": ["KWL"],
    "Guangxi": ["KWL"],
    "贵州": ["KWE"],
    "贵州省": ["KWE"],
    "Guizhou": ["KWE"],
    "福建": ["XMN"],
    "福建省": ["XMN"],
    "Fujian": ["XMN"],
    "江西": ["KHN"],
    "江西省": ["KHN"],
    "Jiangxi": ["KHN"],
    "安徽": ["HFE"],
    "安徽省": ["HFE"],
    "Anhui": ["HFE"],
    "河南": ["CGO"],
    "河南省": ["CGO"],
    "Henan": ["CGO"],
    "山东": ["TAO"],
    "山东省": ["TAO"],
    "Shandong": ["TAO"],
    "山西": ["TYN"],
    "山西省": ["TYN"],
    "Shanxi": ["TYN"],
    "河北": ["SJW"],
    "河北省": ["SJW"],
    "Hebei": ["SJW"],
    "湖北": ["WUH"],
    "湖北省": ["WUH"],
    "Hubei": ["WUH"],
    "江苏": ["NKG"],
    "江苏省": ["NKG"],
    "Jiangsu": ["NKG"],
    "广东": ["CAN"],
    "广东省": ["CAN"],
    "Guangdong": ["CAN"],
    "海南": ["SYX"],
    "海南省": ["SYX"],
    "Hainan": ["SYX"],
    "西藏": ["LXA"],
    "西藏自治区": ["LXA"],
    "Tibet": ["LXA"],
    "Xinjiang": ["URC"],
    "新疆": ["URC"],
    "新疆维吾尔自治区": ["URC"],
}

# Common cities only — a cache / fast path. Unknown places resolve via LLM.
# Keys are matched case-insensitively; include Chinese aliases for offline lookup.
CITY_AIRPORTS: dict[str, list[str]] = {
    "Tokyo": ["NRT", "HND"],
    "东京": ["NRT", "HND"],
    "Osaka": ["KIX", "ITM"],
    "大阪": ["KIX", "ITM"],
    "Kyoto": ["KIX"],
    "京都": ["KIX"],
    "Singapore": ["SIN"],
    "新加坡": ["SIN"],
    # PVG is the international hub; SHA is mostly domestic and wastes search slots.
    "Shanghai": ["PVG"],
    "上海": ["PVG"],
    "Beijing": ["PEK", "PKX"],
    "北京": ["PEK", "PKX"],
    "Hong Kong": ["HKG"],
    "香港": ["HKG"],
    "Taipei": ["TPE"],
    "台北": ["TPE"],
    "Seoul": ["ICN", "GMP"],
    "首尔": ["ICN", "GMP"],
    "Bangkok": ["BKK"],
    "曼谷": ["BKK"],
    "Paris": ["CDG", "ORY"],
    "巴黎": ["CDG", "ORY"],
    "London": ["LHR", "LGW"],
    "伦敦": ["LHR", "LGW"],
    "New York": ["JFK", "EWR", "LGA"],
    "纽约": ["JFK", "EWR", "LGA"],
    "Sydney": ["SYD"],
    "悉尼": ["SYD"],
    "Rome": ["FCO"],
    "Barcelona": ["BCN"],
    "Bali": ["DPS"],
    "Dubai": ["DXB"],
    "Sapporo": ["CTS"],
    "Chengdu": ["CTU", "TFU"],
    "成都": ["CTU", "TFU"],
    "Chongqing": ["CKG"],
    "重庆": ["CKG"],
    "Guangzhou": ["CAN"],
    "广州": ["CAN"],
    "Shenzhen": ["SZX"],
    "深圳": ["SZX"],
    "Hangzhou": ["HGH"],
    "杭州": ["HGH"],
    "Xi'an": ["XIY"],
    "西安": ["XIY"],
    "Nanjing": ["NKG"],
    "南京": ["NKG"],
    "Wuhan": ["WUH"],
    "武汉": ["WUH"],
    "Kunming": ["KMG"],
    "昆明": ["KMG"],
    "Guilin": ["KWL"],
    "桂林": ["KWL"],
    "Lijiang": ["LJG"],
    "丽江": ["LJG"],
    "Zhangjiajie": ["DYG"],
    "张家界": ["DYG"],
    "Xiamen": ["XMN"],
    "厦门": ["XMN"],
    "Sanya": ["SYX"],
    "三亚": ["SYX"],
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


def _clip_airports(codes: list[str]) -> list[str]:
    return list(codes)[:MAX_AIRPORTS_PER_PLACE]


def airports_for_city(city: str | None, *, allow_llm: bool = True) -> list[str]:
    """Map a city/region name to IATA codes. Local table first, then LLM for unknowns."""
    if not city:
        return []
    key = city.strip().lower()
    if not key:
        return []
    # Region hubs win over any prior LLM cache (province crawls stick otherwise).
    for name, codes in REGION_HUB_AIRPORTS.items():
        if name.lower() == key:
            clipped = _clip_airports(list(codes))
            _AIRPORT_CACHE[key] = clipped
            return list(clipped)
    for name, codes in CITY_AIRPORTS.items():
        if name.lower() == key:
            clipped = _clip_airports(list(codes))
            _AIRPORT_CACHE[key] = clipped
            return list(clipped)
    cached = _AIRPORT_CACHE.get(key)
    if cached is not None:
        return _clip_airports(list(cached))
    if not allow_llm:
        return []
    resolved = _clip_airports(_llm_resolve_airports(city.strip()))
    # Cache negatives too so we do not spam the model on every turn.
    _AIRPORT_CACHE[key] = list(resolved)
    return list(resolved)


def flight_destination_city(brief: dict | None, state: dict | None = None) -> str | None:
    """Pick the city travelers should fly into (itinerary hub beats province label)."""
    brief = brief or {}
    state = state or {}
    dest = (brief.get("destination") or brief.get("destination_label") or "").strip()
    plan = state.get("itinerary_plan") if isinstance(state.get("itinerary_plan"), dict) else {}
    blob_parts = [
        str(plan.get("destination") or ""),
        str(plan.get("summary") or ""),
        str(plan.get("overview") or ""),
        str(plan.get("title") or ""),
    ]
    for day in (plan.get("days") or [])[:4]:
        if isinstance(day, dict):
            blob_parts.extend(
                [
                    str(day.get("title") or ""),
                    str(day.get("morning") or ""),
                    str(day.get("afternoon") or ""),
                ]
            )
    blob = "\n".join(blob_parts)
    if blob.strip():
        # Prefer longest known city alias that appears in the itinerary text.
        hits = [name for name in CITY_AIRPORTS if name and name in blob]
        if hits:
            hub = max(hits, key=len)
            # Prefer hub city when brief still says a province/region.
            if hub and hub != dest:
                return hub
    return dest or None


def clear_airport_cache() -> None:
    """Test helper."""
    _AIRPORT_CACHE.clear()


def _llm_resolve_airports(city: str) -> list[str]:
    from smartflight.config import settings

    if not settings.llm_enabled:
        return []
    try:
        from time import perf_counter

        from smartflight.services import trace as trace_svc
        from smartflight.services.llm import fast_model, get_llm_client

        client = get_llm_client()
        model_name = fast_model()
        started = perf_counter()
        trace_svc.emit("llm_started", status="running", model=model_name, scope="internal")
        response = client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Map a city or travel region (any language, including Chinese) "
                        "to commercial passenger airport IATA codes. "
                        "Return ONLY the primary hub(s) travelers fly into for that place "
                        "(usually 1, at most 2). Examples: Chengdu→CTU/TFU, Bali→DPS, "
                        "Kyoto→KIX, Sichuan province→CTU/TFU only — never every city "
                        "airport in a province. "
                        "airport_codes must be real 3-letter IATA codes, primary first. "
                        "If the input is not a real place with airports, return empty "
                        "airport_codes and confidence=low. Never invent fake codes."
                    ),
                },
                {"role": "user", "content": city},
            ],
            response_format=CityAirports,
        )
        usage = getattr(response, "usage", None)
        trace_svc.emit(
            "llm_completed",
            status="success",
            model=model_name,
            scope="internal",
            duration_ms=round((perf_counter() - started) * 1000, 1),
            input_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            output_tokens=getattr(usage, "completion_tokens", None) if usage else None,
        )
        parsed = response.choices[0].message.parsed
        if parsed is None:
            return []
        codes: list[str] = []
        for raw in parsed.airport_codes or []:
            code = str(raw).strip().upper()
            if re.fullmatch(r"[A-Z]{3}", code) and code not in codes:
                codes.append(code)
        codes = _clip_airports(codes)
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

    dest_city = flight_destination_city(brief, state)
    from_airport = previous_query.get("from_airport")
    to_airports = list(previous_query.get("to_airports") or [])

    from smartflight.services.trip_context import sync_trip_dates

    sync_trip_dates(brief)

    origin_codes = airports_for_city(origin_city)
    from_airports = list(previous_query.get("from_airports") or [])
    if origin_codes:
        # City-level multi-airport: keep the full set (e.g. Chengdu → CTU+TFU).
        from_airports = list(origin_codes)
        if not from_airport or from_airport not in origin_codes:
            from_airport = origin_codes[0]
    elif from_airport and not from_airports:
        from_airports = [from_airport]

    dest_codes = airports_for_city(dest_city)
    if dest_codes:
        dest_set = set(dest_codes)
        # Drop stale airports when the trip city/region changed, or when a
        # prior province crawl left extras (e.g. CTU+PZI → CTU/TFU only).
        if (
            not to_airports
            or not set(to_airports).intersection(dest_set)
            or not set(to_airports).issubset(dest_set)
        ):
            to_airports = list(dest_codes)
        else:
            to_airports = _clip_airports(to_airports)
    elif not to_airports:
        to_airports = []
    else:
        to_airports = _clip_airports(to_airports)

    departure_date = brief.get("departure_date") or brief.get("start_date") or previous_query.get("departure_date")
    return_date = brief.get("return_date") or brief.get("end_date") or previous_query.get("return_date")
    passengers = brief.get("travelers") or previous_query.get("passengers") or 1
    trip = previous_query.get("trip") or ("round_trip" if return_date else "one_way")

    partial = {
        "from_airport": from_airport,
        "from_airports": from_airports or None,
        "to_airports": to_airports or None,
        "departure_date": departure_date,
        "return_date": return_date,
        "passengers": passengers,
        "seat_classes": previous_query.get("seat_classes") or "economy",
        "trip": trip,
        "is_multi_destination": len(to_airports or []) > 1,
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
