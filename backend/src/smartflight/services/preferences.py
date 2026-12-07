"""Session preference snapshot, temporary overrides, and tool-arg merge.

Layers (highest wins): explicit tool args > preference_overrides > user_preferences > defaults.
Missing keys are not the same as an explicit None / False clear.
"""

from __future__ import annotations

from typing import Any

# Sentinel: key was not provided on any layer.
UNSET = object()

# Approximate FX to CNY for budget compares when quote currency differs.
_FX_TO_CNY = {
    "CNY": 1.0,
    "RMB": 1.0,
    "USD": 7.1,
    "SGD": 5.3,
    "EUR": 7.8,
    "JPY": 0.047,
    "HKD": 0.91,
}

_PROFILE_KEY_MAP = {
    "homeCity": "home_city",
    "home_city": "home_city",
    "hotelStars": "hotel_min_stars",
    "hotel_stars": "hotel_min_stars",
    "hotel_min_stars": "hotel_min_stars",
    "hotelBudgetPerNight": "hotel_budget_per_night",
    "hotel_budget_per_night": "hotel_budget_per_night",
    "hotelBudgetCurrency": "hotel_budget_currency",
    "hotel_budget_currency": "hotel_budget_currency",
    "directOnly": "direct_only",
    "direct_only": "direct_only",
    "max_stops": "max_stops",
    "interests": "interests",
    "pace": "pace",
    "seat_class": "seat_class",
    "hotel_area": "hotel_area",
    "rooms": "rooms",
}


def normalize_profile_preferences(raw: Any) -> dict:
    """Convert frontend camelCase (or mixed) archive prefs into backend session fields."""
    if raw is None:
        return {}
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump()
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key, value in raw.items():
        mapped = _PROFILE_KEY_MAP.get(key)
        if not mapped:
            continue
        if mapped == "home_city":
            text = str(value or "").strip()
            if text:
                out["home_city"] = text
            continue
        if mapped == "hotel_min_stars":
            if value in (None, ""):
                continue
            try:
                stars = float(value)
            except (TypeError, ValueError):
                continue
            if stars > 0:
                out["hotel_min_stars"] = stars
            continue
        if mapped == "hotel_budget_per_night":
            if value in (None, ""):
                continue
            try:
                budget = float(value)
            except (TypeError, ValueError):
                continue
            if budget > 0 and float(budget).is_integer():
                out["hotel_budget_per_night"] = int(budget)
            continue
        if mapped == "hotel_budget_currency":
            text = str(value or "").strip().upper()
            if text:
                out["hotel_budget_currency"] = text
            continue
        if mapped == "direct_only":
            if value is True:
                out["max_stops"] = 0
                out["direct_only"] = True
            elif value is False:
                # Explicit archive "中转不限": do not force max_stops.
                out["direct_only"] = False
            continue
        if mapped == "max_stops":
            if value is None:
                continue
            try:
                out["max_stops"] = int(value)
            except (TypeError, ValueError):
                continue
            continue
        if mapped == "interests":
            normalized = _normalize_interests(value)
            if normalized:
                out["interests"] = normalized
            continue
        if mapped in {"pace", "seat_class", "hotel_area"}:
            text = str(value or "").strip()
            if text:
                out[mapped] = text
            continue
        if mapped == "rooms":
            try:
                rooms = int(value)
            except (TypeError, ValueError):
                continue
            if rooms > 0:
                out["rooms"] = rooms
    if "hotel_budget_per_night" in out and "hotel_budget_currency" not in out:
        out["hotel_budget_currency"] = "CNY"
    return out


def _normalize_interests(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    if "、" in text or "," in text or "；" in text or ";" in text:
        parts = []
        for chunk in text.replace("；", ",").replace(";", ",").replace("、", ",").split(","):
            piece = chunk.strip()
            if piece:
                parts.append(piece)
        return parts
    return [text]


def layer_get(layer: dict | None, key: str) -> Any:
    if not isinstance(layer, dict) or key not in layer:
        return UNSET
    return layer[key]


def coalesce(*layers: dict | None, key: str) -> Any:
    for layer in layers:
        value = layer_get(layer, key)
        if value is not UNSET:
            return value
    return UNSET


def _normalize_tool_args(args: dict) -> dict:
    """Project tool-call preference fields into canonical keys (key presence preserved)."""
    if not isinstance(args, dict):
        return {}
    out: dict[str, Any] = {}
    if "origin" in args:
        text = str(args.get("origin") or "").strip()
        out["origin"] = text or None
    if "max_stops" in args:
        raw = args.get("max_stops")
        if raw is None:
            out["max_stops"] = None
        else:
            try:
                out["max_stops"] = int(raw)
            except (TypeError, ValueError):
                pass
    if "direct_only" in args:
        flag = args.get("direct_only")
        out["direct_only"] = bool(flag) if flag is not None else None
        if flag is True:
            out["max_stops"] = 0
        elif flag is False and "max_stops" not in args:
            out["max_stops"] = None
    for src, dest in (
        ("hotel_min_stars", "hotel_min_stars"),
        ("min_stars", "hotel_min_stars"),
        ("hotel_budget_per_night", "hotel_budget_per_night"),
        ("hotel_budget_currency", "hotel_budget_currency"),
        ("interests", "interests"),
        ("pace", "pace"),
        ("seat_class", "seat_class"),
        ("area", "hotel_area"),
        ("hotel_area", "hotel_area"),
        ("rooms", "rooms"),
    ):
        if src not in args:
            continue
        value = args.get(src)
        if dest == "interests":
            out[dest] = _normalize_interests(value)
        elif dest in {"pace", "seat_class", "hotel_area", "hotel_budget_currency"}:
            text = str(value or "").strip()
            out[dest] = text or None
        elif dest == "hotel_min_stars":
            if value is None or value == "":
                out[dest] = None
            else:
                try:
                    out[dest] = float(value)
                except (TypeError, ValueError):
                    pass
        elif dest == "hotel_budget_per_night":
            if value is None or value == "":
                out[dest] = None
            else:
                try:
                    out[dest] = float(value)
                except (TypeError, ValueError):
                    pass
        elif dest == "rooms":
            if value is None:
                out[dest] = None
            else:
                try:
                    out[dest] = int(value)
                except (TypeError, ValueError):
                    pass
    return out


def override_patch_from_args(args: dict) -> dict:
    """Temporary trip-task overrides from explicit tool preference args (not long-term archive)."""
    normalized = _normalize_tool_args(args)
    # Origin belongs to trip facts when update_trip; still allow temporary departure hint.
    keep = (
        "max_stops",
        "direct_only",
        "hotel_min_stars",
        "hotel_budget_per_night",
        "hotel_budget_currency",
        "interests",
        "pace",
        "seat_class",
        "hotel_area",
        "rooms",
    )
    return {key: normalized[key] for key in keep if key in normalized}


def merge_tool_preferences(tool: str, args: dict, state: dict) -> dict:
    """Merge preference layers for one tool call into a flat effective dict."""
    explicit = _normalize_tool_args(args if isinstance(args, dict) else {})
    overrides = state.get("preference_overrides") if isinstance(state.get("preference_overrides"), dict) else {}
    archive = state.get("user_preferences") if isinstance(state.get("user_preferences"), dict) else {}
    trip = state.get("trip_context") if isinstance(state.get("trip_context"), dict) else {}

    effective: dict[str, Any] = {}

    def take(key: str, default: Any = UNSET) -> Any:
        value = coalesce(explicit, overrides, archive, key=key)
        if value is UNSET:
            return default
        return value

    # Departure: tool origin > trip origin > home_city (never invent).
    origin = coalesce(explicit, key="origin")
    if origin is UNSET or origin in (None, ""):
        trip_origin = trip.get("origin") or trip.get("departure_city")
        if trip_origin not in (None, ""):
            origin = trip_origin
        else:
            home = take("home_city")
            origin = home if home is not UNSET else UNSET
    if origin is not UNSET and origin not in (None, ""):
        effective["origin"] = str(origin).strip()

    max_stops = take("max_stops")
    if max_stops is not UNSET:
        effective["max_stops"] = max_stops
        if max_stops == 0:
            effective["direct_only"] = True
        elif max_stops is None:
            effective["direct_only"] = False
    else:
        direct = take("direct_only")
        if direct is True:
            effective["max_stops"] = 0
            effective["direct_only"] = True
        elif direct is False:
            effective["direct_only"] = False

    for key in (
        "hotel_min_stars",
        "hotel_budget_per_night",
        "hotel_budget_currency",
        "interests",
        "pace",
        "seat_class",
        "hotel_area",
        "rooms",
        "home_city",
    ):
        value = take(key)
        if value is UNSET:
            continue
        effective[key] = value

    if tool == "search_hotels" and "hotel_budget_currency" not in effective:
        if effective.get("hotel_budget_per_night") is not None:
            effective["hotel_budget_currency"] = "CNY"

    effective["_tool"] = tool
    return effective


def amount_in_currency(amount: float, source_currency: str | None, target_currency: str | None) -> float | None:
    src = (source_currency or "CNY").strip().upper() or "CNY"
    dst = (target_currency or "CNY").strip().upper() or "CNY"
    if src == dst:
        return float(amount)
    src_rate = _FX_TO_CNY.get(src)
    dst_rate = _FX_TO_CNY.get(dst)
    if src_rate is None or dst_rate is None or dst_rate == 0:
        return None
    cny = float(amount) * src_rate
    return cny / dst_rate


def hotel_matches_preferences(hotel: dict, effective: dict) -> bool:
    """True when the hotel satisfies star/budget constraints. Unknown fields never pass a set constraint."""
    min_stars = effective.get("hotel_min_stars", UNSET)
    if min_stars is not UNSET and min_stars is not None:
        stars = hotel.get("stars")
        if stars is None:
            return False
        try:
            if float(stars) + 0.01 < float(min_stars):
                return False
        except (TypeError, ValueError):
            return False

    budget = effective.get("hotel_budget_per_night", UNSET)
    if budget is not UNSET and budget is not None:
        price = hotel.get("pricePerNight")
        if price is None:
            return False
        converted = amount_in_currency(
            float(price),
            hotel.get("currency"),
            effective.get("hotel_budget_currency") or "CNY",
        )
        if converted is None:
            return False
        if converted > float(budget) + 0.01:
            return False
    return True


def filter_hotels(hotels: list[dict], effective: dict) -> list[dict]:
    return [row for row in hotels if isinstance(row, dict) and hotel_matches_preferences(row, effective)]


def flight_preference_payload(effective: dict) -> dict:
    """Build filter_flights preference dict from merged effective prefs."""
    pref: dict[str, Any] = {}
    if "max_stops" in effective:
        max_stops = effective.get("max_stops")
        if max_stops is None:
            # Explicit unlimited: do not set direct_only / max_stops filters.
            return pref
        pref["max_stops"] = int(max_stops)
        if int(max_stops) == 0:
            pref["direct_only"] = True
    elif effective.get("direct_only") is True:
        pref["direct_only"] = True
        pref["max_stops"] = 0
    return pref


def ensure_preference_state(state: dict) -> tuple[dict, dict]:
    """Return (user_preferences, preference_overrides), seeding archive snapshot once."""
    preferences = dict(state.get("user_preferences") or {})
    overrides = dict(state.get("preference_overrides") or {})
    if preferences:
        return preferences, overrides
    user_context = state.get("user_context") if isinstance(state.get("user_context"), dict) else {}
    raw = user_context.get("preferences")
    if not raw:
        return preferences, overrides
    seeded = normalize_profile_preferences(raw)
    if seeded:
        preferences = seeded
    return preferences, overrides
