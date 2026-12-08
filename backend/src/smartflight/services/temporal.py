"""Calendar resolution and date validation for travel tools.

The model names the temporal intent; this module does the calendar math.
Mock/Replay quote payloads never feed the current-time baseline.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from smartflight.config import settings
from smartflight.services.clock import get_clock

WEEKDAY_NAMES_EN = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
WEEKDAY_NAMES_ZH = (
    "星期一",
    "星期二",
    "星期三",
    "星期四",
    "星期五",
    "星期六",
    "星期日",
)

EXISTING_DATE_KEYS = {
    "today": None,
    "trip_start": ("start_date", "departure_date", "check_in"),
    "trip_end": ("end_date", "return_date", "check_out"),
    "departure": ("departure_date", "start_date", "check_in"),
    "return": ("return_date", "end_date", "check_out"),
    "check_in": ("check_in", "start_date", "departure_date"),
    "check_out": ("check_out", "end_date", "return_date"),
}

TEMPORAL_PROPERTIES: dict[str, Any] = {
    "absolute_date": {
        "type": "string",
        "description": "YYYY-MM-DD when the user named a calendar date.",
    },
    "relative_days": {
        "type": "integer",
        "description": "Offset from the reference date. 0=today, 1=tomorrow, -1=yesterday.",
    },
    "weekday": {
        "type": "integer",
        "description": "ISO weekday 0=Monday .. 6=Sunday.",
    },
    "week_offset": {
        "type": "integer",
        "description": "0=this week, 1=next week, -1=last week. Omit to use the next matching weekday from today.",
    },
    "month_offset": {
        "type": "integer",
        "description": "0=this month, 1=next month. Use with day_of_month.",
    },
    "day_of_month": {"type": "integer", "minimum": 1, "maximum": 31},
    "year": {"type": "integer"},
    "month": {"type": "integer", "minimum": 1, "maximum": 12},
    "relative_to_existing_date": {
        "type": "string",
        "enum": list(EXISTING_DATE_KEYS.keys()),
        "description": "Anchor relative to today or an already known trip date.",
    },
    "shift_days": {
        "type": "integer",
        "description": "Shift the resolved or existing date by this many days.",
    },
    "expected_weekday": {
        "type": "integer",
        "description": "Optional check: ISO weekday the absolute_date must match.",
    },
}

def _temporal_schema() -> dict[str, Any]:
    """Build temporal schema; E1+ uses shorter field descriptions to cut tool tokens."""
    try:
        from smartflight.agent.v4_context import slim_temporal_properties, stage_level

        props = slim_temporal_properties(TEMPORAL_PROPERTIES) if stage_level() >= 1 else TEMPORAL_PROPERTIES
        desc = (
            "Relative/absolute date intent; server resolves from turn clock."
            if stage_level() >= 1
            else (
                "Structured time intent. Prefer this for relative expressions. "
                "The server computes the calendar date from the turn clock."
            )
        )
    except Exception:
        props = TEMPORAL_PROPERTIES
        desc = (
            "Structured time intent. Prefer this for relative expressions. "
            "The server computes the calendar date from the turn clock."
        )
    return {
        "type": "object",
        "description": desc,
        "properties": props,
        "additionalProperties": False,
    }


# Default export used at import time; react_tools rebuilds via get_tool_schemas when staged.
TEMPORAL_SCHEMA: dict[str, Any] = _temporal_schema()


@dataclass
class ResolveResult:
    date: date | None = None
    error: str | None = None
    ambiguity: str | None = None
    source: str | None = None


@dataclass
class DatePairResult:
    start: date | None = None
    end: date | None = None
    error: str | None = None
    ambiguity: str | None = None
    needs_clarification: bool = False
    message: str | None = None


def resolve_timezone(user_context: dict | None = None) -> ZoneInfo:
    raw = None
    if isinstance(user_context, dict):
        raw = user_context.get("timeZone") or user_context.get("timezone")
    if not raw:
        raw = getattr(settings, "APP_TIMEZONE", None) or "Asia/Singapore"
    try:
        return ZoneInfo(str(raw))
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")


def build_time_context(
    *,
    user_context: dict | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Fresh snapshot for one user turn. Never read from checkpoint history as 'now'."""
    tz = resolve_timezone(user_context)
    now = get_clock().now(tz)
    today = now.date()
    lang = (language or (user_context or {}).get("language") or "zh").lower()
    weekday_name = WEEKDAY_NAMES_ZH[today.weekday()] if lang.startswith("zh") else WEEKDAY_NAMES_EN[today.weekday()]
    return {
        "current_datetime": now.isoformat(timespec="seconds"),
        "current_date": today.isoformat(),
        "current_weekday": weekday_name,
        "current_weekday_index": today.weekday(),
        "timezone": str(tz),
        "language": "zh" if lang.startswith("zh") else "en",
    }


def reminder_content(time_context: dict, *, location: str = "") -> str:
    """DeepSeek latest_reminder payload: date,weekday,location,platform,language."""
    lang = "中文" if (time_context.get("language") or "zh").startswith("zh") else "English"
    weekday = time_context.get("current_weekday") or WEEKDAY_NAMES_EN[0]
    return (
        f"{time_context.get('current_date')},{weekday},{location or ''},Web,{lang}"
    )


def parse_iso_date(value: object) -> date | None:
    if value in (None, ""):
        return None
    text = str(value).strip()[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _lookup_existing(context: dict, key: str) -> date | None:
    fields = EXISTING_DATE_KEYS.get(key)
    if fields is None:
        return None
    for field in fields:
        parsed = parse_iso_date(context.get(field))
        if parsed:
            return parsed
    return None


def _add_months(base: date, months: int) -> date:
    month_index = base.month - 1 + months
    year = base.year + month_index // 12
    month = month_index % 12 + 1
    day = min(base.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _has_relative_fields(spec: dict) -> bool:
    return any(
        spec.get(key) is not None
        for key in (
            "relative_days",
            "weekday",
            "week_offset",
            "month_offset",
            "day_of_month",
            "year",
            "month",
            "relative_to_existing_date",
            "shift_days",
        )
    )


def resolve_temporal(
    spec: dict | None,
    *,
    time_context: dict,
    trip_context: dict | None = None,
    absolute_fallback: object = None,
    allow_past: bool = False,
) -> ResolveResult:
    """Resolve one structured temporal object (or absolute string fallback)."""
    today = parse_iso_date(time_context.get("current_date"))
    if today is None:
        return ResolveResult(error="missing_current_date")
    ctx = trip_context or {}
    payload = dict(spec or {}) if isinstance(spec, dict) else {}

    absolute = parse_iso_date(payload.get("absolute_date")) or parse_iso_date(absolute_fallback)
    expected_weekday = payload.get("expected_weekday")
    if expected_weekday is None and payload.get("weekday") is not None and absolute and not _has_relative_fields(
        {k: v for k, v in payload.items() if k != "weekday"}
    ):
        # Bare weekday + absolute: treat weekday as a consistency check.
        expected_weekday = payload.get("weekday")

    if absolute and not _has_relative_fields(payload):
        if expected_weekday is not None and absolute.weekday() != int(expected_weekday):
            return ResolveResult(
                error="weekday_mismatch",
                ambiguity=(
                    f"{absolute.isoformat()} is {WEEKDAY_NAMES_EN[absolute.weekday()]}, "
                    f"not weekday {int(expected_weekday)}."
                ),
            )
        if not allow_past and absolute < today:
            return ResolveResult(error="past_date", date=absolute, source="absolute")
        return ResolveResult(date=absolute, source="absolute")

    if not payload and absolute_fallback not in (None, ""):
        # Absolute string only.
        if absolute is None:
            return ResolveResult(error="invalid_date")
        if not allow_past and absolute < today:
            return ResolveResult(error="past_date", date=absolute, source="absolute")
        return ResolveResult(date=absolute, source="absolute")

    if not payload and absolute_fallback in (None, ""):
        return ResolveResult(error="missing_date")

    anchor = today
    anchor_key = payload.get("relative_to_existing_date") or "today"
    if anchor_key != "today":
        existing = _lookup_existing(ctx, str(anchor_key))
        if existing is None:
            return ResolveResult(
                error="missing_reference_date",
                ambiguity=f"No stored date for {anchor_key}.",
            )
        # Ambiguity: weekday relative to today vs trip when both differ and no explicit relative_to was forced
        anchor = existing

    # Year/month/day_of_month / month_offset
    year = payload.get("year")
    month = payload.get("month")
    day_of_month = payload.get("day_of_month")
    month_offset = payload.get("month_offset")

    if day_of_month is not None or month is not None or year is not None or month_offset is not None:
        base = anchor
        # Pure month shift (postpone by N months): keep the same day-of-month.
        if (
            month_offset is not None
            and day_of_month is None
            and month is None
            and year is None
        ):
            resolved = _add_months(base, int(month_offset))
        else:
            if month_offset is not None:
                base = _add_months(date(base.year, base.month, 1), int(month_offset))
            target_year = int(year) if year is not None else base.year
            target_month = int(month) if month is not None else base.month
            target_day = (
                int(day_of_month)
                if day_of_month is not None
                else min(base.day, calendar.monthrange(target_year, target_month)[1])
            )
            last_day = calendar.monthrange(target_year, target_month)[1]
            if target_day < 1 or target_day > last_day:
                return ResolveResult(error="invalid_date")
            resolved = date(target_year, target_month, target_day)
            # Unspecified year that already passed this calendar year → next year.
            if year is None and month is not None and resolved < today and month_offset is None:
                resolved = date(
                    target_year + 1,
                    target_month,
                    min(target_day, calendar.monthrange(target_year + 1, target_month)[1]),
                )
    elif payload.get("weekday") is not None:
        target = int(payload["weekday"])
        if target < 0 or target > 6:
            return ResolveResult(error="invalid_weekday")
        week_offset = payload.get("week_offset")
        if week_offset is None and anchor_key == "today":
            # Next matching weekday including today.
            delta = (target - today.weekday()) % 7
            resolved = today + timedelta(days=delta)
            # If trip dates exist in another week and would give a different Friday, ask.
            trip_start = _lookup_existing(ctx, "trip_start")
            if trip_start and abs((trip_start - today).days) > 7:
                trip_week_date = trip_start + timedelta(days=(target - trip_start.weekday()) % 7)
                if trip_week_date != resolved and payload.get("relative_to_existing_date") is None:
                    return ResolveResult(
                        ambiguity=(
                            f"Weekday {target} could mean {resolved.isoformat()} from today "
                            f"or {trip_week_date.isoformat()} relative to the saved trip. "
                            "Say which one."
                        )
                    )
        elif week_offset is None:
            delta = (target - anchor.weekday()) % 7
            resolved = anchor + timedelta(days=delta)
        else:
            # Monday of the referenced week, then add weekday.
            monday = anchor - timedelta(days=anchor.weekday()) + timedelta(weeks=int(week_offset))
            resolved = monday + timedelta(days=target)
    elif payload.get("relative_days") is not None:
        resolved = anchor + timedelta(days=int(payload["relative_days"]))
    elif payload.get("relative_to_existing_date") is not None:
        resolved = anchor
    elif absolute is not None:
        resolved = absolute
    else:
        return ResolveResult(error="unresolved_temporal")

    if payload.get("shift_days") is not None:
        resolved = resolved + timedelta(days=int(payload["shift_days"]))

    if expected_weekday is not None and resolved.weekday() != int(expected_weekday):
        return ResolveResult(
            error="weekday_mismatch",
            date=resolved,
            ambiguity=(
                f"{resolved.isoformat()} is {WEEKDAY_NAMES_EN[resolved.weekday()]}, "
                f"not weekday {int(expected_weekday)}."
            ),
        )
    if not allow_past and resolved < today:
        return ResolveResult(error="past_date", date=resolved, source="resolved")
    return ResolveResult(date=resolved, source="resolved")


def resolve_date_pair(
    *,
    start_spec: dict | None = None,
    end_spec: dict | None = None,
    start_absolute: object = None,
    end_absolute: object = None,
    duration_days: int | None = None,
    duration_nights: int | None = None,
    time_context: dict,
    trip_context: dict | None = None,
    role: str = "trip",
    flight_horizon_days: int | None = None,
) -> DatePairResult:
    """Resolve start/end for flights, hotels, or itineraries."""
    start_res = resolve_temporal(
        start_spec,
        time_context=time_context,
        trip_context=trip_context,
        absolute_fallback=start_absolute,
    )
    if start_res.ambiguity and not start_res.date:
        return DatePairResult(needs_clarification=True, ambiguity=start_res.ambiguity, message=start_res.ambiguity)
    if start_res.error == "past_date":
        return DatePairResult(
            start=start_res.date,
            needs_clarification=True,
            error="past_date",
            message=f"Start date {start_res.date} is in the past relative to {time_context.get('current_date')}.",
        )
    if start_res.error == "weekday_mismatch":
        return DatePairResult(
            needs_clarification=True,
            error=start_res.error,
            ambiguity=start_res.ambiguity,
            message=start_res.ambiguity,
        )
    if start_res.error or not start_res.date:
        return DatePairResult(error=start_res.error or "missing_start", message="Could not resolve the start date.")

    end: date | None = None
    if end_spec or end_absolute not in (None, ""):
        end_res = resolve_temporal(
            end_spec,
            time_context=time_context,
            trip_context=trip_context,
            absolute_fallback=end_absolute,
        )
        if end_res.ambiguity and not end_res.date:
            return DatePairResult(
                start=start_res.date,
                needs_clarification=True,
                ambiguity=end_res.ambiguity,
                message=end_res.ambiguity,
            )
        if end_res.error == "past_date":
            return DatePairResult(
                start=start_res.date,
                end=end_res.date,
                needs_clarification=True,
                error="past_date",
                message=f"End date {end_res.date} is in the past.",
            )
        if end_res.error == "weekday_mismatch":
            return DatePairResult(
                start=start_res.date,
                needs_clarification=True,
                error=end_res.error,
                ambiguity=end_res.ambiguity,
                message=end_res.ambiguity,
            )
        if end_res.error:
            return DatePairResult(start=start_res.date, error=end_res.error, message="Could not resolve the end date.")
        end = end_res.date
    elif duration_nights is not None:
        end = start_res.date + timedelta(days=int(duration_nights))
    elif duration_days is not None:
        # Inclusive travel days: Wed–Fri is 3 days → end = start + 2.
        end = start_res.date + timedelta(days=max(0, int(duration_days) - 1))

    if end is not None and end < start_res.date:
        label = "check-out" if role == "hotel" else "return"
        return DatePairResult(
            start=start_res.date,
            end=end,
            needs_clarification=True,
            error="order",
            message=f"The {label} date {end.isoformat()} is before the start date {start_res.date.isoformat()}.",
        )

    if duration_days is not None and end is not None:
        span = (end - start_res.date).days + 1
        if span != int(duration_days):
            return DatePairResult(
                start=start_res.date,
                end=end,
                needs_clarification=True,
                error="duration_mismatch",
                message=(
                    f"Dates {start_res.date.isoformat()}–{end.isoformat()} span {span} days, "
                    f"not duration_days={duration_days}."
                ),
            )
    if duration_nights is not None and end is not None:
        nights = (end - start_res.date).days
        if nights != int(duration_nights):
            return DatePairResult(
                start=start_res.date,
                end=end,
                needs_clarification=True,
                error="duration_mismatch",
                message=(
                    f"Stay {start_res.date.isoformat()}→{end.isoformat()} is {nights} nights, "
                    f"not duration_nights={duration_nights}."
                ),
            )

    # Mock quotes are not gated by the live-search collection window.
    if flight_horizon_days is None and getattr(settings, "QUOTE_PROVIDER", "mock") == "mock":
        horizon = None
    else:
        horizon = (
            flight_horizon_days
            if flight_horizon_days is not None
            else int(getattr(settings, "FLIGHT_LIVE_SEARCH_HORIZON_DAYS", 30))
        )
    if (
        role == "flight"
        and horizon is not None
        and (start_res.date - parse_iso_date(time_context["current_date"])).days > horizon
    ):
        return DatePairResult(
            start=start_res.date,
            end=end,
            needs_clarification=True,
            error="beyond_flight_horizon",
            message=(
                f"Departure {start_res.date.isoformat()} is more than {horizon} days from "
                f"{time_context.get('current_date')}. Confirm before searching."
            ),
        )

    return DatePairResult(start=start_res.date, end=end)


def validate_resolved_dates(
    *,
    start: date | None,
    end: date | None = None,
    time_context: dict,
    role: str = "trip",
    expected_start_weekday: int | None = None,
    expected_end_weekday: int | None = None,
    duration_days: int | None = None,
    duration_nights: int | None = None,
    flight_horizon_days: int | None = None,
) -> DatePairResult:
    """Validate already-absolute dates before calling external services."""
    return resolve_date_pair(
        start_absolute=start.isoformat() if start else None,
        end_absolute=end.isoformat() if end else None,
        duration_days=duration_days,
        duration_nights=duration_nights,
        time_context=time_context,
        role=role,
        flight_horizon_days=flight_horizon_days,
    ) if expected_start_weekday is None and expected_end_weekday is None else _validate_with_weekdays(
        start=start,
        end=end,
        time_context=time_context,
        role=role,
        expected_start_weekday=expected_start_weekday,
        expected_end_weekday=expected_end_weekday,
        duration_days=duration_days,
        duration_nights=duration_nights,
        flight_horizon_days=flight_horizon_days,
    )


def _validate_with_weekdays(**kwargs) -> DatePairResult:
    start = kwargs.get("start")
    end = kwargs.get("end")
    time_context = kwargs["time_context"]
    start_spec = {"absolute_date": start.isoformat(), "expected_weekday": kwargs.get("expected_start_weekday")} if start else None
    end_spec = None
    if end is not None:
        end_spec = {"absolute_date": end.isoformat()}
        if kwargs.get("expected_end_weekday") is not None:
            end_spec["expected_weekday"] = kwargs["expected_end_weekday"]
    return resolve_date_pair(
        start_spec=start_spec,
        end_spec=end_spec,
        duration_days=kwargs.get("duration_days"),
        duration_nights=kwargs.get("duration_nights"),
        time_context=time_context,
        role=kwargs.get("role") or "trip",
        flight_horizon_days=kwargs.get("flight_horizon_days"),
    )
