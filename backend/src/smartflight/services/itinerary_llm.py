"""LLM-first itinerary generation with light deterministic validation."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from smartflight.config import settings
from smartflight.services.llm import chat_model, get_llm_client

logger = logging.getLogger(__name__)


class LlmDayPlan(BaseModel):
    day: int = Field(description="1-based day index")
    date: Optional[str] = None
    title: str
    morning: str = Field(description="Concrete morning activity in the user language")
    afternoon: str = Field(description="Concrete afternoon activity")
    evening: str = Field(description="Concrete evening activity or rest note")
    notes: Optional[str] = None
    morning_parent: Optional[str] = Field(
        default=None, description="Parent scenic/area name if morning is inside one"
    )
    afternoon_parent: Optional[str] = None
    evening_parent: Optional[str] = None


class LlmItinerary(BaseModel):
    destination: str
    summary: str
    days: list[LlmDayPlan]
    note: Optional[str] = Field(
        default=None,
        description="Disclaimer: hours/tickets need pre-trip confirmation; not invented live data.",
    )


def generate_llm_itinerary(
    *,
    brief: dict,
    selection: dict | None,
    attractions: list[dict] | None,
    history: list[dict] | None,
    user_input: str | None,
    day_count: int,
    language: str,
) -> dict | None:
    if not settings.llm_enabled:
        return None
    selection = selection or {}
    attractions = attractions or []
    chinese = language == "zh"
    destination = brief.get("destination_label") or brief.get("destination") or (
        "目的地" if chinese else "destination"
    )
    start = brief.get("start_date")
    end = brief.get("end_date")
    selected_names = []
    for item in attractions:
        if item.get("informational") or item.get("placeKind") == "search_outcome":
            continue
        selected_names.append(
            {
                "name": item.get("name"),
                "is5A": item.get("is5A"),
                "region": item.get("region"),
                "entityId": item.get("entityId") or item.get("id"),
            }
        )
    must = selection.get("must_include_ids") or []
    exclude = selection.get("must_exclude_ids") or []
    total_cap = selection.get("total_count_constraint")
    prefs = {
        "interests": brief.get("interests"),
        "pace": brief.get("pace"),
        "travelers": brief.get("travelers"),
    }
    history_lines = []
    # E2+: only recent user lines — avoid full chat + long assistant dumps.
    try:
        from smartflight.agent.v4_context import stage_level

        hist_n = 2 if stage_level() >= 2 else 8
        include_assistant = stage_level() < 2
    except Exception:
        hist_n = 8
        include_assistant = True
    for turn in (history or [])[-hist_n:]:
        u = turn.get("user_input")
        a = turn.get("assistant_reply")
        if u:
            history_lines.append(f"User: {u}")
        if include_assistant and a:
            history_lines.append(f"Assistant: {str(a)[:300]}")

    system = (
        "You are SmartFlight's itinerary planner. Produce a structured day-by-day plan.\n"
        "Use trip constraints and attraction facts provided. No live web inventing of prices/hours.\n"
        "Each morning/afternoon/evening must be a concrete activity. Write in the user language.\n"
        f"Generate exactly {day_count} days. Respect must-include/exclude/count caps when given.\n"
    )
    user = {
        "user_input": user_input,
        "destination": destination,
        "days": day_count,
        "start_date": start,
        "end_date": end,
        "preferences": prefs,
        "selected_attractions": selected_names[:12],
        "must_include_ids": must,
        "must_exclude_ids": exclude,
        "max_parent_scenic_count": total_cap,
        "history": history_lines,
        "language": language,
    }
    try:
        from time import perf_counter

        from smartflight.services import trace as trace_svc

        client = get_llm_client()
        model_name = chat_model()
        started = perf_counter()
        trace_svc.emit("llm_started", status="running", model=model_name, scope="internal")
        response = client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": str(user)},
            ],
            response_format=LlmItinerary,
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
            return None
        return _to_plan_dict(parsed, brief=brief, selection=selection, day_count=day_count, chinese=chinese)
    except Exception:
        logger.warning("LLM itinerary generation failed", exc_info=True)
        return None


def light_validate_itinerary(
    plan: dict,
    *,
    selection: dict | None,
    day_count: int,
    destination: str | None,
) -> dict:
    """Lightweight hard checks only — no geo/haversine requirements."""
    selection = selection or {}
    issues: list[str] = []
    days = plan.get("days") or []
    if len(days) != day_count:
        issues.append("day_count_mismatch")
    dest = (destination or plan.get("destination") or "").strip().lower()
    if dest and plan.get("destination") and dest not in str(plan.get("destination")).lower() and str(plan.get("destination")).lower() not in dest:
        issues.append("destination_mismatch")

    text_blob = " ".join(
        f"{d.get('morning','')} {d.get('afternoon','')} {d.get('evening','')} {d.get('title','')}"
        for d in days
    )
    # Parent count: count distinct parent hints when constraint set.
    total_cap = selection.get("total_count_constraint")
    parents = set()
    for d in days:
        for key in ("morning_parent", "afternoon_parent", "evening_parent"):
            # stored only on LLM model; map from notes if absent
            pass
        for slot in ("morning", "afternoon", "evening"):
            # Prefer entity parent fields if present on day dict
            parent = d.get(f"{slot}_parent")
            if parent:
                parents.add(str(parent))
    if total_cap is not None and parents and len(parents) > int(total_cap):
        issues.append("parent_count_exceeded")

    must_names = selection.get("must_include_names") or []
    for name in must_names:
        if name and str(name) not in text_blob:
            issues.append(f"missing_required:{name}")

    exclude_names = selection.get("must_exclude_names") or []
    for name in exclude_names:
        if name and str(name) in text_blob:
            issues.append(f"excluded_present:{name}")

    # Structure completeness
    for d in days:
        for slot in ("morning", "afternoon", "evening"):
            if not str(d.get(slot) or "").strip():
                issues.append("incomplete_structure")
                break

    hard = [i for i in issues if i.split(":")[0] in {
        "day_count_mismatch",
        "destination_mismatch",
        "parent_count_exceeded",
        "missing_required",
        "excluded_present",
        "incomplete_structure",
    }]
    return {
        "ok": not hard,
        "issues": issues,
        "hard_issues": hard,
    }


def regenerate_with_feedback(
    *,
    brief: dict,
    selection: dict | None,
    attractions: list[dict] | None,
    history: list[dict] | None,
    user_input: str | None,
    day_count: int,
    language: str,
    feedback: list[str],
) -> dict | None:
    if not settings.llm_enabled:
        return None
    plan = generate_llm_itinerary(
        brief={**brief, "_repair_feedback": feedback},
        selection=selection,
        attractions=attractions,
        history=history,
        user_input=(user_input or "") + f"\n\nValidation feedback to fix: {feedback}",
        day_count=day_count,
        language=language,
    )
    return plan


def _to_plan_dict(
    parsed: LlmItinerary,
    *,
    brief: dict,
    selection: dict,
    day_count: int,
    chinese: bool,
) -> dict:
    start = _parse_date(brief.get("start_date"))
    days = []
    for index, day in enumerate(parsed.days[:day_count]):
        day_date = None
        if start:
            day_date = (start + timedelta(days=index)).isoformat()
        elif day.date:
            day_date = day.date
        days.append(
            {
                "day": index + 1,
                "date": day_date,
                "title": day.title,
                "morning": day.morning,
                "afternoon": day.afternoon,
                "evening": day.evening,
                "notes": day.notes
                or (
                    "具体开放时间与票价请出行前向官方渠道确认。"
                    if chinese
                    else "Confirm hours and tickets with official sources before travel."
                ),
                "morning_parent": day.morning_parent,
                "afternoon_parent": day.afternoon_parent,
                "evening_parent": day.evening_parent,
                "morning_entity_id": None,
                "afternoon_entity_id": None,
                "evening_entity_id": None,
            }
        )
    while len(days) < day_count:
        n = len(days) + 1
        days.append(
            {
                "day": n,
                "date": (start + timedelta(days=n - 1)).isoformat() if start else None,
                "title": f"Day {n}",
                "morning": "自由活动 / 按兴趣补充" if chinese else "Free exploration",
                "afternoon": "自由活动 / 按兴趣补充" if chinese else "Free exploration",
                "evening": "休息或当地餐饮" if chinese else "Rest or local dining",
                "notes": None,
            }
        )
    generated_at = datetime.now(timezone.utc).isoformat()
    return {
        "destination": parsed.destination or brief.get("destination"),
        "summary": parsed.summary,
        "days": days,
        "weather": None,
        "searchedAt": generated_at,
        "generatedAt": generated_at,
        "sources": [],
        "note": parsed.note
        or (
            "行程由模型根据对话与本地景区信息生成；非实时网页检索结果。不确定的开放时间/票价请出行前确认。"
            if chinese
            else "Itinerary generated from conversation + local catalog facts; not a live web scrape. Confirm hours/tickets before travel."
        ),
        "task_id": None,
        "itinerary_id": f"itin:{uuid4().hex[:12]}",
        "source_result_set_ids": list(selection.get("source_result_set_ids") or []),
        "selected_attraction_ids": list(selection.get("selected_ids") or []),
        "brief_version": None,
        "planning_audit": {"source_kind": "llm_direct"},
        "dataMode": "llm_suggestion",
    }


def _parse_date(value: object) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _span_days(brief: dict) -> int:
    if brief.get("days"):
        try:
            return max(int(brief["days"]), 1)
        except (TypeError, ValueError):
            pass
    start = _parse_date(brief.get("start_date"))
    end = _parse_date(brief.get("end_date"))
    if start and end:
        return max((end - start).days + 1, 1)
    return 1
