"""Itinerary entrypoint: LLM-first day plans with light validation.

Legacy helpers below (theme packing, live enrich, haversine packing) remain for
tests/compat but are no longer on the main planning path.
"""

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


def build_itinerary(
    brief: dict,
    attractions: list[dict] | None = None,
    *,
    selection: dict | None = None,
    task_id: str | None = None,
    itinerary_id: str | None = None,
    source_result_set_ids: list[str] | None = None,
    brief_version: str | None = None,
    history: list[dict] | None = None,
    user_input: str | None = None,
) -> dict:
    """LLM-first day plan; light validation only (no live web / haversine gate)."""
    from uuid import uuid4

    from smartflight.services.itinerary_llm import (
        generate_llm_itinerary,
        light_validate_itinerary,
        regenerate_with_feedback,
    )

    destination = brief.get("destination_label") or brief.get("destination") or ""
    start, end, day_count, has_calendar = _span(brief)
    language = brief.get("language") or "en"
    chinese = language == "zh" or bool(
        re.search(r"[\u4e00-\u9fff]", str(destination or brief.get("destination") or ""))
    )

    selection = selection or {
        "selected_ids": [
            str(item.get("entityId") or item.get("id"))
            for item in (attractions or [])
            if item.get("entityId") or item.get("id")
        ],
        "must_include_ids": [],
        "must_exclude_ids": [],
        "preferred_ids": [],
        "allow_new": True,
        "source_result_set_ids": source_result_set_ids or [],
    }
    # Map selected attraction names for must-include text checks.
    name_by_id = {
        str(item.get("entityId") or item.get("id")): item.get("name")
        for item in (attractions or [])
        if item.get("entityId") or item.get("id")
    }
    selection = dict(selection)
    selection["must_include_names"] = [
        name_by_id[i] for i in (selection.get("must_include_ids") or []) if name_by_id.get(i)
    ]
    selection["must_exclude_names"] = [
        name_by_id[i] for i in (selection.get("must_exclude_ids") or []) if name_by_id.get(i)
    ]
    if source_result_set_ids:
        selection["source_result_set_ids"] = list(source_result_set_ids)

    plan = generate_llm_itinerary(
        brief=brief,
        selection=selection,
        attractions=attractions,
        history=history,
        user_input=user_input,
        day_count=day_count,
        language="zh" if chinese else "en",
    )
    if plan is None:
        # Minimal non-blocking fallback — never refuse planning due to missing geo.
        plan = {
            "destination": destination,
            "summary": (
                f"{destination} {day_count} 日行程建议（模型暂不可用，请稍后重试）。"
                if chinese
                else f"{destination} {day_count}-day outline unavailable (model offline)."
            ),
            "days": [
                {
                    "day": i + 1,
                    "date": None,
                    "title": f"Day {i + 1}",
                    "morning": "待补充上午安排" if chinese else "Morning plan pending",
                    "afternoon": "待补充下午安排" if chinese else "Afternoon plan pending",
                    "evening": "休息或自由活动" if chinese else "Rest or free time",
                    "notes": None,
                }
                for i in range(day_count)
            ],
            "weather": None,
            "searchedAt": datetime.now(timezone.utc).isoformat(),
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "sources": [],
            "note": "LLM unavailable",
            "dataMode": "llm_suggestion",
            "planning_audit": {"source_kind": "fallback"},
        }

    validation = light_validate_itinerary(
        plan,
        selection=selection,
        day_count=day_count,
        destination=destination,
    )
    if not validation.get("ok"):
        repaired = regenerate_with_feedback(
            brief=brief,
            selection=selection,
            attractions=attractions,
            history=history,
            user_input=user_input,
            day_count=day_count,
            language="zh" if chinese else "en",
            feedback=validation.get("hard_issues") or validation.get("issues") or [],
        )
        if repaired:
            plan = repaired
            validation = light_validate_itinerary(
                plan,
                selection=selection,
                day_count=day_count,
                destination=destination,
            )

    plan["task_id"] = task_id
    plan["itinerary_id"] = itinerary_id or plan.get("itinerary_id") or f"itin:{uuid4().hex[:12]}"
    plan["brief_version"] = brief_version
    plan["selected_attraction_ids"] = list(selection.get("selected_ids") or [])
    plan["source_result_set_ids"] = list(
        source_result_set_ids or selection.get("source_result_set_ids") or []
    )
    plan["validation"] = validation
    plan["quality"] = {
        "ok": bool(validation.get("ok")),
        "severity": "ok" if validation.get("ok") else "soft",
        "issues": validation.get("issues") or [],
        "message_zh": None,
        "message_en": None,
    }
    plan["constraint_unsatisfied"] = not bool(validation.get("ok"))
    plan["dataMode"] = plan.get("dataMode") or "llm_suggestion"
    if has_calendar and start and end:
        plan["note"] = (
            (plan.get("note") or "")
            + (
                " 行程日期供参考；开放时间/票价请出行前确认。"
                if chinese
                else " Dates are indicative; confirm hours/tickets before travel."
            )
        ).strip()
    return plan




def assess_itinerary_quality(
    plan: dict,
    *,
    selection: dict | None,
    day_count: int,
) -> dict:
    """Independent quality score — not a fixed daily stop quota."""
    selection = selection or {}
    days = plan.get("days") or []
    filled = 0
    distinct = set()
    distinct_names: set[str] = set()
    same_day_dupes = 0
    for day in days:
        day_ids: list[str] = []
        for key in ("morning_entity_id", "afternoon_entity_id", "evening_entity_id"):
            eid = day.get(key)
            if eid:
                filled += 1
                distinct.add(str(eid))
                day_ids.append(str(eid))
        if len(day_ids) != len(set(day_ids)):
            same_day_dupes += 1
        for slot in ("morning", "afternoon", "evening"):
            text = str(day.get(slot) or "")
            if text and "留白" not in text and "Free " not in text and "unknown" not in text.lower():
                distinct_names.add(text.split("(")[0].strip().lower()[:40])
                if not day.get(f"{slot}_entity_id"):
                    filled += 0.5
    slots = max(day_count * 2, 1)  # morning+afternoon expected density baseline
    fill_ratio = filled / float(slots)
    issues: list[str] = []
    if day_count >= 2 and filled < 2:
        issues.append("too_sparse")
    if day_count >= 3 and fill_ratio < 0.34:
        issues.append("low_fill_ratio")
    if day_count >= 3 and filled < max(3, day_count):
        # A 3-day plan with only one activity is never a successful outcome.
        issues.append("too_sparse")
    if same_day_dupes:
        # Repeating the same entity id in morning+afternoon is not meaningful coverage.
        issues.append("same_day_duplicate")
    if (
        day_count >= 2
        and len(distinct) <= 1
        and len(distinct_names) <= 1
        and not selection.get("total_count_constraint")
        and filled >= day_count
    ):
        # Single POI name reused as filler across days without a one-scenic constraint.
        issues.append("low_diversity")
    ok = "too_sparse" not in issues and "same_day_duplicate" not in issues
    severity = (
        "hard"
        if ("too_sparse" in issues or "same_day_duplicate" in issues)
        else ("soft" if issues else "ok")
    )
    return {
        "ok": ok,
        "severity": severity,
        "fill_ratio": round(fill_ratio, 3),
        "filled_slots": filled,
        "distinct_entities": len(distinct),
        "distinct_names": len(distinct_names),
        "issues": issues,
        "message_zh": (
            "行程有效游览安排过少，不能视为完整行程。可补充景点检索、放宽选择，或明确接受简略行程。"
            if not ok
            else ("行程可用，但仍有较多留白。" if issues else "质量检查通过。")
        ),
        "message_en": (
            "Too few meaningful activities to treat this as a complete itinerary."
            if not ok
            else ("Usable but sparse." if issues else "Quality check passed.")
        ),
    }


def _verify_theme_stops(stops: list[dict], destination: str) -> list[dict]:
    """Theme LLM names are candidates only — require geo resolution."""
    from smartflight.services.geo_resolver import apply_resolution_to_card, record_resolution, resolve_place

    verified: list[dict] = []
    for stop in stops:
        name = (stop.get("name") or "").strip()
        if not name:
            continue
        place = resolve_place(
            [name, f"{name} {destination}"],
            anchor_queries=[destination],
            admin_hints=[destination],
            expect="attraction",
        )
        record_resolution(place)
        if place.resolution_status != "resolved":
            continue
        card = apply_resolution_to_card(
            {
                **stop,
                "entityId": stop.get("entityId"),
                "name": name,
            },
            place,
        )
        verified.append(card)
    return verified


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


def _span(brief: dict) -> tuple[date | None, date | None, int, bool]:
    """Resolve itinerary window.

    Without a concrete start_date, keep a relative day count and do NOT default to today.
    Returns (start, end, day_count, has_calendar_dates).
    """
    raw_start = brief.get("start_date")
    has_start = isinstance(raw_start, str) and bool(raw_start.strip())
    start = date.fromisoformat(raw_start.strip()) if has_start else None

    raw_end = brief.get("end_date")
    end: date | None
    if isinstance(raw_end, str) and raw_end.strip():
        end = date.fromisoformat(raw_end.strip())
    elif start is not None and brief.get("nights") is not None:
        end = start + timedelta(days=int(brief["nights"]))
    elif start is not None and brief.get("days"):
        end = start + timedelta(days=max(int(brief["days"]) - 1, 0))
    elif start is not None:
        end = start
    else:
        end = None

    if start and end and end < start:
        end = start

    if brief.get("days"):
        day_count = max(int(brief["days"]), 1)
    elif start and end:
        day_count = max((end - start).days + 1, 1)
    else:
        day_count = 1
    return start, end, min(day_count, 10), bool(start and end)


def _expand_scenic_internals(
    stops: list[dict],
    planned_meta: list[dict],
    *,
    destination: str,
    day_count: int,
    selection: dict,
    pace: str,
) -> tuple[list[dict], list[dict]]:
    """When focusing on one official scenic area for multiple days, expand to

    grounded internal visit nodes (parentScenicId set). Never invent places —
    only Wikipedia/geo-resolved names are accepted. Falls back to multi-day
    scheduling of the same scenic area with extract-based activity notes.
    """
    from smartflight.services.itinerary_constraint import plan_constrained_days

    total_cap = selection.get("total_count_constraint")
    scenic_stops = [s for s in stops if s.get("placeKind") == "scenic_area" or s.get("is5A")]
    focus_one = (total_cap is not None and int(total_cap) == 1) or len(stops) == 1
    if not focus_one or day_count <= 1 or not scenic_stops:
        return stops, planned_meta
    root = scenic_stops[0]
    internals = _grounded_internal_visit_nodes(root, destination)
    if len(internals) >= 2:
        expanded = [root] + internals
        sel = dict(selection or {})
        sel["selected_ids"] = [str(item.get("entityId")) for item in internals if item.get("entityId")]
        sel["allow_new"] = False
        meta = plan_constrained_days(
            expanded,
            day_count=day_count,
            selection=sel,
            pace=pace,
            daily_count_constraint=selection.get("daily_count_constraint"),
        )
        return expanded, meta

    blurbs = _wiki_activity_blurbs(root, destination, day_count)
    for index, day in enumerate(planned_meta):
        if index < len(blurbs) and blurbs[index]:
            day["activity_notes"] = blurbs[index]
            # Prefer afternoon slot note over inventing a second scenic area.
            if day.get("slots") and day["slots"][0] and day["slots"][1] is None:
                # Keep single stop; activity note travels via estimated metadata.
                pass
    return stops, planned_meta


def _grounded_internal_visit_nodes(root: dict, destination: str) -> list[dict]:
    """Resolve candidate internal sights from Wikipedia text; drop unresolved names."""
    from smartflight.services.geo_resolver import apply_resolution_to_card, resolve_place
    from smartflight.services.wikipedia_entity import resolve_wikipedia_entity

    name = (root.get("name") or "").strip()
    if not name:
        return []
    extract = ""
    try:
        match = resolve_wikipedia_entity(name, region=destination or root.get("area"))
        extract = str(getattr(match, "extract", None) or "") if match is not None else ""
    except Exception:
        logger.info("Wikipedia resolve failed for scenic internals", exc_info=True)
    # Also accept an already-attached summary on the card.
    extract = extract or str(root.get("blurb") or root.get("summary") or "")
    candidates = _extract_internal_place_names(extract, root_name=name)
    parent_id = str(root.get("entityId") or root.get("id") or "")
    out: list[dict] = []
    seen: set[str] = set()
    for cand in candidates[:8]:
        if cand in seen or cand == name:
            continue
        seen.add(cand)
        place = resolve_place(
            [cand, f"{cand} {destination}", f"{name} {cand}"],
            anchor_queries=[destination, name],
            admin_hints=[destination],
            expect="attraction",
        )
        if getattr(place, "resolution_status", None) != "resolved":
            continue
        card = apply_resolution_to_card(
            {
                "name": cand[:80],
                "area": root.get("area") or destination,
                "themes": ["sightseeing"],
                "blurb": f"位于{name}景区内" if name else None,
                "entityId": f"visit:{parent_id}:{cand}" if parent_id else f"visit:{cand}",
                "placeKind": "visit_activity",
                "parentScenicId": parent_id or None,
                "visitDurationMinutes": 90,
            },
            place,
        )
        if card.get("latitude") is None:
            continue
        out.append(card)
    return out


def _extract_internal_place_names(extract: str, *, root_name: str) -> list[str]:
    text = extract or ""
    names: list[str] = []
    for match in re.finditer(r"《([^》]{2,20})》", text):
        names.append(match.group(1).strip())
    for match in re.finditer(
        r"(?:主要景点|主要景观|包括|设有|内有)[：:为]?\s*([\u4e00-\u9fff、，,]{4,80})",
        text,
    ):
        chunk = match.group(1)
        for part in re.split(r"[、，,/;；]", chunk):
            part = part.strip(" 的和与及等")
            if 2 <= len(part) <= 16:
                names.append(part)
    # Deduplicate while preserving order; drop the official area title itself.
    root_soft = re.sub(r"(风景区|景区|名胜区|旅游区)$", "", root_name or "").strip()
    out: list[str] = []
    seen: set[str] = set()
    for name in names:
        if name in seen or name == root_name or name == root_soft:
            continue
        seen.add(name)
        out.append(name)
    return out


def _wiki_activity_blurbs(root: dict, destination: str, day_count: int) -> list[str]:
    """Split grounded Wikipedia extract into per-day activity notes (no new places)."""
    from smartflight.services.wikipedia_entity import resolve_wikipedia_entity

    name = (root.get("name") or "").strip()
    extract = str(root.get("blurb") or root.get("summary") or "")
    if name:
        try:
            match = resolve_wikipedia_entity(name, region=destination or root.get("area"))
            if match is not None:
                extract = str(getattr(match, "extract", None) or "") or extract
        except Exception:
            logger.info("Wikipedia extract unavailable for scenic internals", exc_info=True)
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[。！？.!?])\s*", extract or "")
        if part and len(part.strip()) >= 8
    ]
    if not sentences:
        return [f"围绕{name}深度游览" if name else ""] * day_count
    blurbs: list[str] = []
    for index in range(day_count):
        if index < len(sentences):
            blurbs.append(sentences[index][:120])
        elif sentences:
            blurbs.append(sentences[index % len(sentences)][:120])
        else:
            blurbs.append("")
    return blurbs


def _stops_from_attractions(attractions: list[dict], interests: list[str]) -> list[dict]:
    stops: list[dict] = []
    seen: set[str] = set()
    for item in attractions:
        name = (item.get("name") or "").strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        themes = list(interests or ["sightseeing"])
        if item.get("is5A"):
            themes = ["sightseeing"] + [theme for theme in themes if theme != "sightseeing"]
        blurb = item.get("summary") or ""
        if item.get("is5A"):
            year = item.get("designationYear")
            region = item.get("region")
            blurb = (
                f"国家5A景区"
                + (f" · {region}" if region else "")
                + (f" · {year}" if year else "")
                + (f"。{blurb}" if blurb else "")
            )
        stops.append(
            {
                "name": name[:80],
                "area": item.get("region") or None,
                "themes": themes,
                "url": item.get("officialUrl") or item.get("wikiUrl") or item.get("mapUrl"),
                "blurb": (blurb or "")[:180] or None,
                "entityId": item.get("entityId") or item.get("id"),
                "latitude": item.get("latitude"),
                "longitude": item.get("longitude"),
                "is5A": bool(item.get("is5A")),
                "placeKind": item.get("placeKind") or ("scenic_area" if item.get("is5A") else "poi"),
                "visitDurationMinutes": item.get("visitDurationMinutes"),
                "geoStatus": item.get("geoStatus"),
                "designationYear": item.get("designationYear"),
            }
        )
    return stops


def _pack_stops(stops: list[dict], day_count: int) -> list[list[dict | None]]:
    assignments: list[list[dict | None]] = [[None, None, None] for _ in range(max(day_count, 1))]
    cursor = 0
    for day_index in range(len(assignments)):
        for slot in (0, 1, 2):
            if cursor >= len(stops):
                return assignments
            assignments[day_index][slot] = stops[cursor]
            cursor += 1
    return assignments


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


def _dedupe_day_assignments(assignments: list[list[dict | None]]) -> None:
    """Drop same-day repeated entity ids / display names (mechanical filler)."""
    for day in assignments:
        seen: set[str] = set()
        for index, stop in enumerate(day):
            if not stop:
                continue
            eid = str(stop.get("entityId") or stop.get("id") or "").strip()
            name = str(stop.get("name") or "").strip().lower()
            token = eid or name
            if not token:
                continue
            if token in seen:
                day[index] = None
            else:
                seen.add(token)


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
    if not settings.llm_enabled:
        return None
    chinese = (brief.get("language") or "") == "zh" or bool(
        re.search(r"[\u4e00-\u9fff]", str(brief.get("destination") or ""))
    )
    catalog = "\n".join(
        f"- {stop['name']} ({stop.get('area')}) themes={','.join(stop.get('themes') or [])}"
        for stop in stops
    )
    try:
        client = get_llm_client()
        lang_rule = (
            "所有 stop 名称与 note 使用中文；可保留官方外文专名。"
            if chinese
            else "Write stop labels in the user's language."
        )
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
                        "evening may be lighter or null. Never invent place names. "
                        f"{lang_rule}"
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
    if not settings.llm_enabled:
        return None
    interests = normalize_themes(brief.get("interests") or [])
    chinese = (brief.get("language") or "") == "zh" or bool(
        re.search(r"[\u4e00-\u9fff]", str(brief.get("destination") or ""))
    )
    try:
        client = get_llm_client()
        lang_rule = (
            "输出全部使用中文（景点名、区域、简介）。官方外文专名可附在中文后。"
            if chinese
            else "Write in the user's language."
        )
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
                        f"Return exactly {day_count} days with morning and afternoon filled each day. "
                        "Avoid meaningless empty days when real places are known. "
                        f"{lang_rule}"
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
    """Re-search each chosen stop this turn for hour/ticket snippets.

    Hits must pass a relevance gate (entity + travel attribute + non-junk source).
    Unverified snippets are never copied into the itinerary.
    """
    retrieved_at = datetime.now(timezone.utc).isoformat()
    notes: dict[str, str] = {}
    audit: list[dict] = []
    for stop in stops[:8]:
        name = str(stop.get("name") or "").strip()
        if not name:
            continue
        query = f"{name} {destination} 开放时间 门票 官方"
        bundle = search_web(query, limit=5)
        retrieved_at = max(retrieved_at, bundle.get("retrieved_at") or retrieved_at)
        chosen = None
        rejected: list[dict] = []
        scored_hits: list[dict] = []
        for hit in bundle.get("hits") or []:
            decision = _score_live_hit(hit, stop_name=name, destination=destination)
            scored_hits.append(
                {
                    "title": (hit.get("title") or "")[:80],
                    "url": hit.get("url"),
                    "accept": decision.get("accept"),
                    "reason": decision.get("reason"),
                    "evidence": decision.get("evidence"),
                }
            )
            if decision.get("accept") and not chosen:
                chosen = decision
            else:
                rejected.append(decision)
        if chosen:
            notes[name] = chosen["snippet"][:220]
        # Rejected / empty: leave notes unset so slot copy marks hours/prices unknown.
        audit.append(
            {
                "stop": name,
                "query": query,
                "retrieved_at": bundle.get("retrieved_at"),
                "query_time": bundle.get("retrieved_at"),
                "cache": bundle.get("cache"),
                "providers": bundle.get("providers"),
                "hit_count": len(bundle.get("hits") or []),
                "accepted": bool(chosen),
                "snippet_source": (chosen or {}).get("url"),
                "evidence": (chosen or {}).get("evidence"),
                "scored_hits": scored_hits[:5],
                "reject_reasons": [r.get("reason") for r in rejected[:5]],
            }
        )
        logger.info(
            "Live enrich decision",
            extra={
                "stop": name[:40],
                "query": query[:80],
                "accepted": bool(chosen),
                "hits": len(bundle.get("hits") or []),
            },
        )
    return {"retrieved_at": retrieved_at, "notes": notes, "audit": audit}


def _score_live_hit(hit: dict, *, stop_name: str, destination: str) -> dict:
    """Relevance gate for live hour/ticket snippets — no unvalidated paste."""
    title = str(hit.get("title") or "")
    snippet = str(hit.get("snippet") or "")
    url = str(hit.get("url") or "")
    text = f"{title} {snippet}"
    text_l = text.lower()
    name = stop_name.strip()
    soft = re.sub(r"(?:风景名胜区|风景区|名胜区|旅游区|景区)$", "", name).strip() or name
    aliases = [a for a in (name, soft) if a and len(a) >= 2]
    # Stop-name entity match is required. Destination alone is never enough
    # (avoids accepting city-name co-occurrence in unrelated product pages).
    entity_hit = any(alias.lower() in text_l or alias in text for alias in aliases)
    dest_hit = bool(
        destination
        and len(destination) >= 2
        and (destination.lower() in text_l or destination in text)
    )

    hours_evidence = bool(
        re.search(
            r"(?:开放时间|营业时间|闭馆|开放至|每日\s*\d|上午|下午|\d{1,2}[:：点]\d{0,2}"
            r"|hours?\s*[:：]|\d{1,2}\s*[ap]m|\d{1,2}:\d{2})",
            text,
            re.I,
        )
    )
    ticket_evidence = bool(
        re.search(
            r"(?:门票|票价|门票价格|成人票|免票|admission|ticket\s*price|¥|￥|元/?[张人天])",
            text,
            re.I,
        )
    )
    # Soft keyword alone is insufficient — require concrete hours or ticket evidence.
    attr_hit = hours_evidence or ticket_evidence
    junk = bool(
        re.search(
            r"chatgpt|openai|chat\s*gpt|订阅|pricing\s*plan|plus\s*plan|api\s*key|"
            r"gpt-?\d|llm\s*api|下载app|免费注册|crypto|casino|porn|"
            r"what\s+is\s+chatgpt|introducing\s+chatgpt",
            text,
            re.I,
        )
    ) or bool(re.search(r"chatgpt|openai|chat\.openai", url, re.I))

    if junk:
        return {"accept": False, "reason": "junk_or_offtopic_source", "url": url}
    if not entity_hit:
        return {
            "accept": False,
            "reason": "entity_mismatch",
            "url": url,
            "evidence": {"entity": False, "destination_only": dest_hit},
        }
    if not attr_hit:
        return {"accept": False, "reason": "missing_travel_attribute", "url": url}
    cleaned = re.sub(r"\s+", " ", (snippet or title)).strip()
    if len(cleaned) < 12:
        return {"accept": False, "reason": "snippet_too_thin", "url": url}
    # Never claim concrete hours/prices without explicit evidence in the hit.
    if not hours_evidence and not ticket_evidence:
        cleaned = f"{cleaned}（开放时间/票价：未知）"
    return {
        "accept": True,
        "reason": "ok",
        "url": url,
        "snippet": cleaned,
        "evidence": {
            "entity": True,
            "attribute": True,
            "hours": hours_evidence,
            "tickets": ticket_evidence,
            "source_ok": True,
            "retrieved_query_time": True,
        },
    }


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
