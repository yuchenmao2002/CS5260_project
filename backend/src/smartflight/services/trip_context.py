"""Unified trip date / stay / flight date model.

Canonical rules (unless the user sets independent constraints):
- days = calendar day count of the trip
- nights = days - 1 (3 days → 2 nights)
- end_date (checkout / return day) = start_date + nights
- hotel check_in = start_date, check_out = end_date
- flight departure_date = start_date, return_date = end_date for round trips
"""

from __future__ import annotations

from datetime import date, timedelta


def _parse(value: object) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def sync_trip_dates(brief: dict) -> dict:
    """Mutate brief so days/nights/start/end stay consistent. Returns brief."""
    if not isinstance(brief, dict):
        return brief

    start = _parse(brief.get("start_date"))
    end = _parse(brief.get("end_date"))
    days = _as_int(brief.get("days"))
    nights = _as_int(brief.get("nights"))
    nights_explicit = bool(brief.get("nights_explicit"))
    end_explicit = bool(brief.get("end_date_explicit") or brief.get("return_date_explicit"))

    if days is not None and days < 1:
        days = 1
    if nights is not None and nights < 0:
        nights = 0

    # Prefer explicit nights; else derive nights from days.
    if nights is None and days is not None:
        nights = max(days - 1, 0)
        brief["nights"] = nights
    elif days is None and nights is not None:
        days = nights + 1
        brief["days"] = days
    elif days is not None and nights is not None and not nights_explicit:
        # Soft reconcile: N-day trip ⇒ N-1 nights unless user locked nights.
        expected = max(days - 1, 0)
        if nights != expected:
            nights = expected
            brief["nights"] = nights

    if start and nights is not None and (end is None or not end_explicit):
        end = start + timedelta(days=int(nights))
        brief["end_date"] = end.isoformat()
    elif start and end and days is None and nights is None:
        nights = max((end - start).days, 0)
        days = nights + 1
        brief["nights"] = nights
        brief["days"] = days
    elif start and end and nights is not None and not end_explicit:
        # Keep nights authoritative for checkout when not independently locked.
        end = start + timedelta(days=int(nights))
        brief["end_date"] = end.isoformat()

    # Mirror onto stay / flight slots used by hotels and flight bridge.
    brief["check_in"] = brief.get("start_date")
    brief["check_out"] = brief.get("end_date")
    brief["departure_date"] = brief.get("start_date")
    if brief.get("trip_type") == "one_way" or brief.get("flight_trip") == "one_way":
        brief["return_date"] = None
    else:
        brief["return_date"] = brief.get("end_date")

    return brief


def trip_date_snapshot(brief: dict) -> dict:
    """Readonly view for LLM / response synthesis."""
    sync_trip_dates(brief)
    return {
        "start_date": brief.get("start_date"),
        "end_date": brief.get("end_date"),
        "days": brief.get("days"),
        "nights": brief.get("nights"),
        "check_in": brief.get("check_in") or brief.get("start_date"),
        "check_out": brief.get("check_out") or brief.get("end_date"),
        "departure_date": brief.get("departure_date") or brief.get("start_date"),
        "return_date": brief.get("return_date") or brief.get("end_date"),
        "nights_explicit": bool(brief.get("nights_explicit")),
    }


def _as_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
