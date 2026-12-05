"""Day-by-day plans from fixed destination guides, with live hour/ticket checks."""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta, timezone

import httpx
from pydantic import BaseModel, Field

from smartflight.config import settings
from smartflight.services.llm import chat_model, get_llm_client
from smartflight.services.themes import normalize_themes
from smartflight.services.live_search import search_web

logger = logging.getLogger(__name__)

FORECAST_HORIZON_DAYS = 16


class DayPlanModel(BaseModel):
    day: int
    morning_stop: str | None = None
    afternoon_stop: str | None = None
    evening_stop: str | None = None
    note: str | None = None


class ItineraryModel(BaseModel):
    days: list[DayPlanModel] = Field(default_factory=list)


class ThemeStopModel(BaseModel):
    name: str
    area: str | None = None
    blurb: str | None = None
    themes: list[str] = Field(default_factory=list)


class ThemeDayModel(BaseModel):
    day: int
    morning: ThemeStopModel | None = None
    afternoon: ThemeStopModel | None = None
    evening: ThemeStopModel | None = None


class ThemeItineraryModel(BaseModel):
    days: list[ThemeDayModel] = Field(default_factory=list)


def build_itinerary(brief: dict) -> dict:
    """LLM plans real places for any city; live search only re-checks hours/tickets.

    Fixed per-city guide enums are not used — they cannot cover every destination.
    """
    destination = brief.get("destination") or ""
    start, end, day_count = _span(brief)
    interests = normalize_themes(brief.get("interests") or [])
    language = brief.get("language") or "en"
    chinese = language == "zh"
    pace = brief.get("pace") or "moderate"
    if "pace" in (brief.get("delegated") or []):
        pace = "moderate"

    source_kind = "model"
    guide = {
        "guide_url": None,
        "guide_name": "model theme plan",
        "stops": [],
    }
    theme_plan = _llm_theme_itinerary(brief, day_count)
    if theme_plan:
        assignments, stops = theme_plan
        # Optional: let the model rearrange named stops into day slots again.
        if stops:
            rearranged = _assign_stops(brief, stops, day_count)
            if rearranged and any(any(slot) for slot in rearranged):
                assignments = rearranged
        live_notes = _live_enrich(stops, destination)
    else:
        # LLM failure (e.g. provider 402): honest placeholders, no junk web enrich.
        logger.warning("LLM itinerary unavailable; using placeholder day slots for %s", destination)
        source_kind = "unavailable"
        assignments, stops = _placeholder_itinerary(destination, day_count, interests, chinese)
        live_notes = {"retrieved_at": datetime.now(timezone.utc).isoformat()}
    weather = fetch_weather(destination, start, end)
    retrieved_at = max(
        [live_notes.get("retrieved_at") or "", weather["retrieved_at"]],
    )

    days = []
    sources = []
    if guide and guide.get("guide_url"):
        sources.append(guide["guide_url"])
    for index in range(day_count):
        current = start + timedelta(days=index)
        morning, afternoon, evening = assignments[index]
        for stop in (morning, afternoon, evening):
            if stop and stop.get("url"):
                sources.append(stop["url"])
        theme = ", ".join(interests) if interests else ("城市亮点" if chinese else "city highlights")
        title = (
            f"第 {index + 1} 天 · {current.isoformat()} · {theme}"
            if chinese
            else f"Day {index + 1} · {current.isoformat()} · {theme}"
        )
        if chinese:
            if source_kind == "unavailable":
                origin_note = "行程模型暂时不可用（请检查 LLM 额度后重试）"
            else:
                origin_note = "景点由大模型按你的主题编排"
            slot_note = f"节奏：{pace}。{origin_note}；开放时间/票价仅在实时结果写明时列出。"
        else:
            if source_kind == "unavailable":
                origin_note = "Itinerary model unavailable (check LLM balance / key, then retry)"
            else:
                origin_note = "Stops were arranged by the model from your theme"
            slot_note = f"Pace: {pace}. {origin_note}; hours/prices only when the live check stated them."
        days.append(
            {
                "day": index + 1,
                "date": current.isoformat(),
                "title": title,
                "morning": _slot_copy(morning, live_notes, chinese, "morning"),
                "afternoon": _slot_copy(afternoon, live_notes, chinese, "afternoon"),
                "evening": _slot_copy(evening, live_notes, chinese, "evening"),
                "notes": slot_note,
            }
        )

    if chinese:
        if source_kind == "unavailable":
            summary = (
                f"{destination}（{start.isoformat()}–{end.isoformat()}）行程生成失败："
                f"大模型暂时不可用（常见原因：API 额度不足）。请充值或更换密钥后回复「yes」重试。"
            )
        else:
            summary = (
                f"{destination}（{start.isoformat()}–{end.isoformat()}）行程，"
                f"由大模型按主题推荐，本轮于 {retrieved_at} 复核开放信息。"
            )
        note = "未写明的开放时间与票价标为未知，不沿用上一轮搜索。"
    else:
        if source_kind == "unavailable":
            summary = (
                f"{destination} itinerary ({start.isoformat()}–{end.isoformat()}) could not be generated: "
                f"the LLM is unavailable (often insufficient API balance). "
                f"Top up or fix the key, then reply \"yes\" to retry."
            )
        else:
            summary = (
                f"{destination} itinerary ({start.isoformat()}–{end.isoformat()}) "
                f"recommended by the model from your theme. Live hour check at {retrieved_at}."
            )
        note = "Missing hours and ticket prices stay unknown and are not reused from earlier turns."

    # Dedupe sources while keeping order.
    ordered_sources: list[str] = []
    seen: set[str] = set()
    for url in sources:
        if url and url not in seen:
            seen.add(url)
            ordered_sources.append(url)

    return {
        "destination": destination,
        "summary": summary,
        "days": days,
        "weather": weather.get("summary"),
        "searchedAt": retrieved_at,
        "sources": ordered_sources[:8],
        "note": note,
    }


def fetch_weather(destination: str, start: date, end: date) -> dict:
    retrieved_at = datetime.now(timezone.utc).isoformat()
    source_url = "https://api.open-meteo.com/v1/forecast"
    today = date.today()
    horizon = today + timedelta(days=FORECAST_HORIZON_DAYS)
    if start > horizon:
        return {
            "summary": (
                f"Weather: live forecast unavailable for {start.isoformat()}–{end.isoformat()} "
                f"(beyond the ~{FORECAST_HORIZON_DAYS}-day horizon from {today.isoformat()})."
            ),
            "retrieved_at": retrieved_at,
            "source_url": source_url,
        }
    request_end = min(end, horizon)
    try:
        with httpx.Client(timeout=8.0) as client:
            geo = client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": destination, "count": 1},
                headers={"Cache-Control": "no-cache"},
            )
            geo.raise_for_status()
            results = (geo.json() or {}).get("results") or []
            if not results:
                return {
                    "summary": f"Weather: could not geocode {destination} at {retrieved_at}.",
                    "retrieved_at": retrieved_at,
                    "source_url": source_url,
                }
            place = results[0]
            forecast = client.get(
                source_url,
                params={
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min",
                    "timezone": "auto",
                    "start_date": start.isoformat(),
                    "end_date": request_end.isoformat(),
                },
                headers={"Cache-Control": "no-cache"},
            )
            forecast.raise_for_status()
            daily = (forecast.json() or {}).get("daily") or {}
            highs = daily.get("temperature_2m_max") or []
            lows = daily.get("temperature_2m_min") or []
            if not highs or not lows:
                summary = f"Weather: no live forecast rows for these dates (checked {retrieved_at})."
            else:
                summary = (
                    f"Weather (live {retrieved_at}): {min(lows):.0f}–{max(highs):.0f}°C in {destination}."
                )
            return {"summary": summary, "retrieved_at": retrieved_at, "source_url": source_url}
    except Exception:
        logger.warning("Live weather search failed", extra={"destination": destination}, exc_info=True)
        return {
            "summary": f"Weather: live retrieval failed at {retrieved_at}.",
            "retrieved_at": retrieved_at,
            "source_url": source_url,
        }


def _span(brief: dict) -> tuple[date, date, int]:
    start = date.fromisoformat(brief["start_date"])
    if brief.get("end_date"):
        end = date.fromisoformat(brief["end_date"])
    elif brief.get("nights"):
        end = start + timedelta(days=int(brief["nights"]))
    elif brief.get("days"):
        end = start + timedelta(days=max(int(brief["days"]) - 1, 0))
    else:
        end = start
    if end < start:
        end = start
    # Prefer explicit itinerary day count when the user kept both days and nights.
    if brief.get("days"):
        day_count = max(int(brief["days"]), 1)
    else:
        day_count = max((end - start).days + 1, 1)
    return start, end, min(day_count, 10)


def _assign_stops(brief: dict, stops: list[dict], day_count: int) -> list[list[dict | None]]:
    assignments: list[list[dict | None]] = [[None, None, None] for _ in range(day_count)]
    if not stops:
        return assignments

    llm_plan = _llm_day_plan(brief, stops, day_count)
    by_name = {stop["name"].lower(): stop for stop in stops}
    if llm_plan:
        for day in llm_plan:
            index = max(int(day.day) - 1, 0)
            if index >= day_count:
                continue
            for slot, label in (
                (0, day.morning_stop),
                (1, day.afternoon_stop),
                (2, day.evening_stop),
            ):
                if not label:
                    continue
                stop = by_name.get(label.lower()) or _fuzzy_stop(label, stops)
                if stop:
                    assignments[index][slot] = stop

    # Fill any empty morning/afternoon (and spare evenings) from unused guide stops.
    # Partial LLM plans must not leave whole days blank.
    _fill_empty_slots(assignments, stops)
    return assignments


def _used_stop_names(assignments: list[list[dict | None]]) -> set[str]:
    used: set[str] = set()
    for day in assignments:
        for stop in day:
            if stop and stop.get("name"):
                used.add(stop["name"].lower())
    return used


def _fill_empty_slots(assignments: list[list[dict | None]], stops: list[dict]) -> None:
    """Deterministically pack unused stops into blank slots; mornings/afternoons before evenings."""
    used = _used_stop_names(assignments)
    remaining = [stop for stop in stops if stop["name"].lower() not in used]
    cursor = 0

    for day in assignments:
        for slot in (0, 1):
            if day[slot] is None and cursor < len(remaining):
                day[slot] = remaining[cursor]
                used.add(remaining[cursor]["name"].lower())
                cursor += 1

    for day in assignments:
        if day[2] is not None:
            continue
        evening = next(
            (
                stop
                for stop in remaining[cursor:]
                if stop["name"].lower() not in used
                and set(stop.get("themes") or []) & {"nightlife", "food", "shopping", "sightseeing"}
            ),
            None,
        )
        if evening is None:
            evening = next(
                (stop for stop in remaining[cursor:] if stop["name"].lower() not in used),
                None,
            )
        if evening:
            day[2] = evening
            used.add(evening["name"].lower())
            while cursor < len(remaining) and remaining[cursor]["name"].lower() in used:
                cursor += 1


def _fuzzy_stop(label: str, stops: list[dict]) -> dict | None:
    needle = label.lower()
    for stop in stops:
        name = stop["name"].lower()
        if needle in name or name in needle:
            return stop
    return None


def _llm_day_plan(brief: dict, stops: list[dict], day_count: int) -> list[DayPlanModel] | None:
    if not settings.openai_enabled:
        return None
    catalog = "\n".join(
        f"- {stop['name']} ({stop.get('area')}) themes={','.join(stop.get('themes') or [])}"
        for stop in stops
    )
    try:
        client = get_llm_client()
        response = client.beta.chat.completions.parse(
            model=chat_model(),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Arrange a realistic day-by-day sightseeing plan using ONLY the listed stops. "
                        "Do not invent places. Prefer matching the user's interests and pace. "
                        f"You MUST return exactly {day_count} days (day 1 through {day_count}). "
                        "Fill morning and afternoon every day when enough stops remain; "
                        "evening may be lighter or null. Never invent place names."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Destination: {brief.get('destination')}\n"
                        f"Days: {day_count} (cover every day)\n"
                        f"Interests: {brief.get('interests')}\n"
                        f"Pace: {brief.get('pace')}\n"
                        f"Allowed stops:\n{catalog}"
                    ),
                },
            ],
            response_format=ItineraryModel,
        )
        parsed = response.choices[0].message.parsed
        return list(parsed.days) if parsed else None
    except Exception:
        logger.info("LLM itinerary arrangement unavailable; using guide order", exc_info=True)
        return None


def _theme_stop_dict(stop: ThemeStopModel | None, interests: list[str]) -> dict | None:
    if stop is None or not (stop.name or "").strip():
        return None
    return {
        "name": stop.name.strip()[:80],
        "area": (stop.area or "").strip() or None,
        "themes": list(stop.themes or interests or ["sightseeing"]),
        "url": None,
        "blurb": (stop.blurb or "").strip()[:180] or None,
    }


def _placeholder_itinerary(
    destination: str,
    day_count: int,
    interests: list[str],
    chinese: bool,
) -> tuple[list[list[dict | None]], list[dict]]:
    """Structured placeholder when the model is unavailable — never SERP titles."""
    theme = ", ".join(interests) if interests else ("当地亮点" if chinese else "local highlights")
    assignments: list[list[dict | None]] = []
    stops: list[dict] = []
    for index in range(day_count):
        morning = {
            "name": f"{destination} morning · {theme}" if not chinese else f"{destination} 上午 · {theme}",
            "area": destination,
            "themes": interests or ["sightseeing"],
            "url": None,
            "blurb": (
                "模型暂时不可用，请稍后重新生成具体景点。"
                if chinese
                else "Model unavailable; regenerate later for concrete attractions."
            ),
        }
        afternoon = {
            "name": f"{destination} afternoon · {theme}" if not chinese else f"{destination} 下午 · {theme}",
            "area": destination,
            "themes": interests or ["sightseeing"],
            "url": None,
            "blurb": morning["blurb"],
        }
        assignments.append([morning, afternoon, None])
        stops.extend([morning, afternoon])
    return assignments, stops


def _llm_theme_itinerary(
    brief: dict, day_count: int
) -> tuple[list[list[dict | None]], list[dict]] | None:
    """Ask the model for a themed day-by-day route for any destination."""
    if not settings.openai_enabled:
        return None
    interests = normalize_themes(brief.get("interests") or [])
    try:
        client = get_llm_client()
        response = client.beta.chat.completions.parse(
            model=chat_model(),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a travel planner. Build a realistic day-by-day itinerary for ANY destination. "
                        "Do not rely on a fixed city catalog — use your knowledge of real places. "
                        "Match the user's themes/interests and pace. Use real, well-known places only. "
                        "Give morning, afternoon, and optional evening stops. "
                        "Do not invent ticket prices or opening hours. "
                        "Keep areas geographically sensible for each day (cluster nearby stops). "
                        f"Return exactly {day_count} days with morning and afternoon filled each day."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Destination: {brief.get('destination')}\n"
                        f"Trip days: {day_count} (cover every day from 1 to {day_count})\n"
                        f"Start date: {brief.get('start_date')}\n"
                        f"End date: {brief.get('end_date')}\n"
                        f"Themes / interests: {interests or ['city highlights']}\n"
                        f"Pace: {brief.get('pace') or 'moderate'}\n"
                        f"Travelers: {brief.get('travelers')}\n"
                        "Return exactly one plan entry per day; no blank days."
                    ),
                },
            ],
            response_format=ThemeItineraryModel,
        )
        parsed = response.choices[0].message.parsed
        if parsed is None or not parsed.days:
            return None
        assignments: list[list[dict | None]] = [[None, None, None] for _ in range(day_count)]
        stops: list[dict] = []
        seen: set[str] = set()
        for day in parsed.days:
            index = max(int(day.day) - 1, 0)
            if index >= day_count:
                continue
            for slot, model_stop in (
                (0, day.morning),
                (1, day.afternoon),
                (2, day.evening),
            ):
                stop = _theme_stop_dict(model_stop, interests)
                if not stop:
                    continue
                assignments[index][slot] = stop
                key = stop["name"].lower()
                if key not in seen:
                    seen.add(key)
                    stops.append(stop)
        if not stops:
            return None
        return assignments, stops
    except Exception as exc:
        message = str(exc)
        if "402" in message or "insufficient_balance" in message.lower():
            logger.warning(
                "LLM theme itinerary unavailable: provider balance/ quota exhausted (%s)",
                type(exc).__name__,
            )
        else:
            logger.info("LLM theme itinerary unavailable", exc_info=True)
        return None


def _live_enrich(stops: list[dict], destination: str) -> dict:
    """Re-search each chosen stop this turn for hour/ticket snippets."""
    retrieved_at = datetime.now(timezone.utc).isoformat()
    notes: dict[str, str] = {}
    for stop in stops[:8]:
        query = f"{stop['name']} {destination} opening hours tickets official"
        bundle = search_web(query, limit=3)
        retrieved_at = max(retrieved_at, bundle["retrieved_at"])
        snippet = ""
        for hit in bundle["hits"]:
            text = f"{hit.get('title') or ''} {hit.get('snippet') or ''}"
            first = stop["name"].split()[0].lower()
            if first in text.lower() or "open" in text.lower() or "ticket" in text.lower():
                snippet = re.sub(r"\s+", " ", (hit.get("snippet") or hit.get("title") or "")).strip()
                if snippet:
                    break
        if snippet:
            notes[stop["name"]] = snippet[:220]
    return {"retrieved_at": retrieved_at, "notes": notes}


def _slot_copy(stop: dict | None, live_notes: dict, chinese: bool, slot: str) -> str:
    if not stop:
        if chinese:
            return f"{'晚间' if slot == 'evening' else '此时段'}留白：可就近用餐或休息；开放时间未知。"
        return f"Free {slot}: rest, local food, or a short neighborhood walk. Hours unknown."
    live = (live_notes.get("notes") or {}).get(stop["name"])
    base = f"{stop['name']} ({stop.get('area')}). {stop.get('blurb') or ''}".strip()
    if live:
        hours = live
        if chinese:
            return f"{base} 本轮实时摘要：{hours}（未写明的票价/时间仍视为未知）。"
        return f"{base} Live check: {hours} (unstated hours/prices remain unknown)."
    if chinese:
        return f"{base} 本轮未检索到明确开放时间/票价。"
    return f"{base} No explicit hours/ticket price in this turn's live check."
