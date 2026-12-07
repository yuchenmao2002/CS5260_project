"""LLM-first trip turn extraction; deterministic code only merges policy/state."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Literal, Optional, get_args

from pydantic import BaseModel, Field, model_validator

from smartflight.agent.state import AgentState
from smartflight.config import settings
from smartflight.services.llm import chat_model, get_llm_client
from smartflight.services.progress import emit_progress, raise_if_progress_cancelled
from smartflight.services.themes import CANONICAL_THEMES
from smartflight.services.intent_validate import (
    flags_to_ops,
    merge_bool_patch,
    merge_product_ops,
    sanitize_scenic_fields,
    validate_travel_intent,
)
from smartflight.services.trip_discussion import (
    advance_trip_discussion,
    detect_trip_flags,
)

logger = logging.getLogger(__name__)

TurnIntent = Literal[
    "set_destination",
    "set_departure",
    "request_destination_suggestions",
    "pick_destination",
    "clear_destination",
    "set_dates",
    "set_duration",
    "set_travelers",
    "set_interests",
    "set_pace",
    "set_hotel",
    "delegate",
    "confirm",
    "set_product_flags",
    "set_scenic",
    "answer_clarification",
    "cancel_pending",
]

TaskOp = Literal[
    "new_task",
    "continue_task",
    "modify_task",
    "answer_clarification",
    "refresh",
    "discuss_results",
    "cancel_task",
    "assist",
    "fact_check",
    "compare",
    "select_attractions",
    "plan_itinerary",
]


_ALLOWED_TURN_INTENTS = frozenset(get_args(TurnIntent))
_ALLOWED_TASK_OPS = frozenset(get_args(TaskOp))
# Models sometimes put lifecycle ops into turn_intents; move/drop instead of failing parse.
_LIFECYCLE_AS_INTENT = frozenset(
    {
        "plan_itinerary",
        "select_attractions",
        "fact_check",
        "compare",
        "new_task",
        "continue_task",
        "modify_task",
        "refresh",
        "discuss_results",
        "cancel_task",
        "assist",
    }
)


class TripExtraction(BaseModel):
    """Per-turn agent judgment: which intents fired, then the field patch for those intents."""

    turn_intents: list[TurnIntent] = Field(
        default_factory=list,
        description=(
            "Intents expressed in the LATEST user message only. "
            "Judge meaning from paraphrase; do not require fixed keywords. "
            "Empty list if the message adds nothing to the trip brief. "
            "Do NOT put plan_itinerary / select_attractions / refresh here — use task_op."
        ),
    )
    task_op: Optional[TaskOp] = Field(
        default=None,
        description=(
            "Task lifecycle / semantic operation for this turn (separate from product flags): "
            "new_task, continue_task, modify_task, answer_clarification, refresh, "
            "discuss_results, cancel_task, assist, "
            "fact_check (verify whether a place holds a rating / attribute — not a selection), "
            "compare, select_attractions, plan_itinerary. "
            "Mentioning an attraction name is NOT automatically select_attractions."
        ),
    )
    destination: Optional[str] = Field(
        default=None,
        description="Visit city only when set_destination or pick_destination. Never the fly-from city.",
    )
    departure_city: Optional[str] = Field(
        default=None,
        description="City the user flies FROM (set_departure). Not the trip destination.",
    )
    destination_criteria: Optional[list[str]] = Field(
        default=None,
        description="Mood tags: warm, cold, beach, nature, city, budget.",
    )
    destination_season_hint: Optional[str] = Field(
        default=None,
        description="winter | summer | spring | autumn when the user implies a season.",
    )
    wants_destination_suggestions: Optional[bool] = Field(
        default=None,
        description="True with request_destination_suggestions / clear_destination.",
    )
    clear_destination: Optional[bool] = Field(
        default=None,
        description="True to drop a locked destination so suggestions can run.",
    )
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    days: Optional[int] = None
    nights: Optional[int] = None
    nights_explicit: Optional[bool] = Field(
        default=None,
        description="True only when the user stated nights or a checkout date.",
    )
    travelers: Optional[int] = None
    interests: Optional[list[str]] = Field(
        default=None,
        description=f"Canonical themes only: {', '.join(CANONICAL_THEMES)}.",
    )
    pace: Optional[str] = Field(default=None, description="relaxed | moderate | packed")
    hotel_budget_per_night: Optional[float] = None
    hotel_area: Optional[str] = None
    wants_flights: Optional[bool] = Field(
        default=None,
        description="True to enable flights, False to disable, null to leave unchanged.",
    )
    wants_itinerary: Optional[bool] = Field(
        default=None,
        description="True to enable itinerary, False to disable, null unchanged.",
    )
    wants_hotels: Optional[bool] = Field(
        default=None,
        description="True to enable hotels, False to disable, null unchanged.",
    )
    wants_attractions: Optional[bool] = Field(
        default=None,
        description="True to enable attractions/5A, False to disable, null unchanged.",
    )
    scenic_place: Optional[str] = Field(
        default=None,
        description="City/area for a scenic list query (e.g. Guilin). Not a spot name.",
    )
    scenic_region: Optional[str] = Field(
        default=None,
        description="Province/region filter for 5A catalog (e.g. 广西壮族自治区).",
    )
    scenic_grade_filter: Optional[str] = Field(
        default=None,
        description="Grade filter only, e.g. national_5a. Never put this in scenic_spot_name.",
    )
    scenic_spot_name: Optional[str] = Field(
        default=None,
        description=(
            "Concrete attraction name only (e.g. 束河古镇, 东西巷). "
            "Never category phrases like 5A级旅游景区 / 景区 / 景点."
        ),
    )
    delegate_remaining: Optional[bool] = Field(
        default=None,
        description="True when the user asks you to decide remaining preferences.",
    )
    confirm: Optional[bool] = Field(
        default=None,
        description="True when the user confirms the summarized brief (yes/ok/好的).",
    )
    date_conflict_resolution: Optional[Literal["days", "nights", "keep_both"]] = None
    notes: Optional[str] = Field(
        default=None,
        description="Unused. Do not put prices, opening hours, or weather here.",
    )

    @model_validator(mode="before")
    @classmethod
    def _sanitize_lifecycle_vs_intents(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        raw_intents = list(data.get("turn_intents") or [])
        kept: list[str] = []
        task_op = data.get("task_op")
        for item in raw_intents:
            value = str(item or "").strip()
            if not value:
                continue
            if value in _LIFECYCLE_AS_INTENT:
                if not task_op and value in _ALLOWED_TASK_OPS:
                    task_op = value
                continue
            if value in _ALLOWED_TURN_INTENTS:
                kept.append(value)
            # Drop unknown literals instead of failing the whole TripExtraction parse.
        data["turn_intents"] = kept
        if task_op in _ALLOWED_TASK_OPS:
            data["task_op"] = task_op
        elif task_op is not None and task_op not in _ALLOWED_TASK_OPS:
            data["task_op"] = None
        return data


def extract_trip_node(state: AgentState) -> dict:
    raise_if_progress_cancelled(state.get("progress_id"))
    text = state.get("user_input") or ""
    # Product intent already applied by understand_turn — do not sticky-OR override.
    intent = dict(state.get("travel_intent") or {})
    decision = state.get("turn_decision") if isinstance(state.get("turn_decision"), dict) else {}

    emit_progress(
        state.get("progress_id"),
        "discussing_trip",
        "Checking which trip details still need a decision...",
    )
    raise_if_progress_cancelled(state.get("progress_id"))

    patch: dict = {}
    llm_ok = False
    if settings.llm_enabled:
        try:
            patch = _llm_patch(state, intent)
            llm_ok = True
        except Exception:
            logger.warning("Trip extraction model call failed; using text heuristics", exc_info=True)

    # Slot extraction only — ignore product wants_* from slot LLM when TurnDecision exists.
    if decision:
        for key in ("wants_flights", "wants_hotels", "wants_itinerary", "wants_attractions"):
            patch.pop(key, None)
    else:
        if not llm_ok:
            flags = detect_trip_flags(text)
            intent = validate_travel_intent(
                merge_product_ops(
                    intent, flags_to_ops(flags, intent, message=text), intent_source="fallback"
                )
            )
        merge_bool_patch(intent, patch)
        intent = validate_travel_intent(intent)

    patch = sanitize_scenic_fields(patch)
    if patch.get("scenic_place") and not patch.get("destination"):
        patch["destination"] = patch["scenic_place"]
    if patch.get("scenic_grade_filter"):
        patch["scenic_5a_only"] = True

    from smartflight.services.pending_clarification import is_open, merge_resume_intent
    from smartflight.services.turn_decision import business_ops as decision_business_ops

    task_op = _task_op_from_decision(decision) or patch.get("task_op")
    ops = decision_business_ops(state)
    if "rating_fact_check" in ops:
        task_op = "fact_check"
    elif "compare" in ops:
        task_op = "compare"
    elif "plan_itinerary" in ops and task_op not in {
        "answer_clarification",
        "select_attractions",
        "fact_check",
    }:
        task_op = task_op or "plan_itinerary"
    elif "select_attractions" in ops:
        task_op = task_op or "select_attractions"

    constraints = decision.get("constraints") or {}
    if constraints.get("clear_scenic_query"):
        patch["scenic_query"] = None
        patch["clear_scenic_query"] = True
    if constraints.get("scenic_query"):
        patch["scenic_query"] = constraints["scenic_query"]
        patch["scenic_spot_name"] = constraints["scenic_query"]
    if constraints.get("destination") and not patch.get("destination"):
        patch["destination"] = constraints["destination"]
        patch.setdefault("turn_intents", [])
        if "set_destination" not in patch["turn_intents"]:
            patch["turn_intents"] = list(patch.get("turn_intents") or []) + ["set_destination"]
    if constraints.get("departure_city") and not patch.get("departure_city"):
        patch["departure_city"] = constraints["departure_city"]
    if constraints.get("days") is not None and patch.get("days") is None:
        patch["days"] = constraints["days"]
    if constraints.get("start_date") and not patch.get("start_date"):
        patch["start_date"] = constraints["start_date"]
    if constraints.get("end_date") and not patch.get("end_date"):
        patch["end_date"] = constraints["end_date"]
    if constraints.get("travelers") is not None and patch.get("travelers") is None:
        patch["travelers"] = constraints["travelers"]

    if task_op == "cancel_task":
        patch["cancel_pending"] = True
    if decision.get("task_relation") == "new_task":
        patch["new_task"] = True
        task_op = task_op or "new_task"

    pending = state.get("pending_clarification")
    if pending is None:
        pending = (state.get("trip_brief") or {}).get("pending_clarification")
    if is_open(pending) and task_op in {
        None,
        "answer_clarification",
        "assist",
        "continue_task",
        "modify_task",
        "discuss_results",
    }:
        intent = merge_resume_intent(intent, pending)
    if task_op in {"fact_check", "compare"} and is_open(pending):
        patch["answers_pending"] = False
    if decision.get("pending_action") in {"cancel", "supersede"}:
        patch["cancel_pending"] = True
    patch["task_op"] = task_op

    if (
        not intent.get("wants_itinerary")
        and not intent.get("wants_hotels")
        and not intent.get("wants_attractions")
        and "plan_itinerary" not in ops
        and "attractions_search" not in ops
        and "rating_fact_check" not in ops
        and "hotel_search" not in ops
        and "select_attractions" not in ops
    ):
        return {"travel_intent": intent} if intent.get("wants_flights") else {}

    prefs = (state.get("user_context") or {}).get("preferences")
    if prefs is not None and hasattr(prefs, "model_dump"):
        prefs = prefs.model_dump()
    elif not isinstance(prefs, dict):
        prefs = None

    # Start from brief already cleared/patched by apply_turn_decision.
    from smartflight.services.turn_decision import turn_execution_intent

    brief_in = state.get("trip_brief")
    brief, clarification = advance_trip_discussion(
        brief_in,
        text,
        intent,
        llm_patch=patch,
        history=state.get("history"),
        use_text_heuristics=not llm_ok and not decision,
        user_preferences=prefs,
        attraction_selection=state.get("attraction_selection"),
        attraction_result_sets=state.get("attraction_result_sets"),
        pending_clarification=pending,
        # Pref / confirm gates follow THIS-turn ops, not sticky travel_intent.
        execution_intent=turn_execution_intent(state),
    )
    # clear_scenic_query drops the *prior* query; a same-turn scenic_query constraint wins.
    if constraints.get("scenic_query") or patch.get("scenic_query"):
        brief["scenic_query"] = constraints.get("scenic_query") or patch.get("scenic_query")
    elif patch.get("clear_scenic_query") or constraints.get("clear_scenic_query"):
        brief["scenic_query"] = None
    if decision.get("act") == "clarify" and decision.get("clarify_question"):
        clarification = {
            **clarification,
            "question": decision.get("clarify_question") or clarification.get("question"),
            "action": "discuss",
            "can_plan": False,
            "phase": clarification.get("phase") or "constraints",
        }
    brief["last_task_op"] = task_op
    logger.info(
        "Trip discussion updated",
        extra={
            "phase": clarification.get("phase"),
            "action": clarification.get("action"),
            "needed": ",".join(clarification.get("needed_fields") or []),
            "llm_ok": llm_ok,
            "turn_intents": ",".join(patch.get("turn_intents") or []),
            "task_op": task_op,
            "decision_ops": ",".join(ops),
            "pending_open": is_open(brief.get("pending_clarification")),
        },
    )
    return {
        "travel_intent": intent,
        "trip_brief": brief,
        "trip_clarification": clarification,
        "pending_clarification": brief.get("pending_clarification"),
    }


def _task_op_from_decision(decision: dict) -> str | None:
    if not decision:
        return None
    relation = decision.get("task_relation")
    ops = set(decision.get("business_ops") or [])
    if relation == "cancel_task":
        return "cancel_task"
    if relation == "answer_clarification":
        return "answer_clarification"
    if relation == "refresh":
        return "refresh"
    if relation == "discuss_results":
        return "discuss_results"
    if "rating_fact_check" in ops:
        return "fact_check"
    if "compare" in ops:
        return "compare"
    if "select_attractions" in ops:
        return "select_attractions"
    if "plan_itinerary" in ops:
        return "plan_itinerary"
    if relation in {
        "new_task",
        "continue_task",
        "modify_task",
        "assist",
    }:
        return relation
    return None


def _normalize_turn_patch(raw: dict) -> dict:
    """Derive clear/suggest flags from turn_intents; drop contradictory destination."""
    from smartflight.services.trip_discussion import _is_plausible_place_token

    data = dict(raw)
    intents = {str(item) for item in (data.get("turn_intents") or [])}

    if "request_destination_suggestions" in intents or "clear_destination" in intents:
        data["wants_destination_suggestions"] = True
        data["clear_destination"] = True
        data.pop("destination", None)

    if "set_departure" in intents and "set_destination" not in intents and "pick_destination" not in intents:
        # Origin-only turns must not leak a visit city.
        data.pop("destination", None)

    dest = data.get("destination")
    if isinstance(dest, str) and dest.strip() and not _is_plausible_place_token(dest.strip()):
        data.pop("destination", None)
    for key in ("scenic_place", "scenic_region"):
        value = data.get(key)
        if isinstance(value, str) and value.strip() and not _is_plausible_place_token(value.strip()):
            data.pop(key, None)

    if "set_travelers" in intents and data.get("travelers") is None:
        # Model forgot the count; leave null — state machine may still ask.
        pass

    if "delegate" in intents:
        data["delegate_remaining"] = True
    if "confirm" in intents:
        data["confirm"] = True
    if data.get("task_op") == "cancel_task":
        data["cancel_pending"] = True

    return data


def _llm_patch(state: AgentState, intent: dict) -> dict:
    client = get_llm_client()
    brief = state.get("trip_brief") or {}
    clarification = state.get("trip_clarification") or {}
    earlier = [
        str(turn.get("user_input"))
        for turn in (state.get("history") or [])[-5:]
        if turn.get("user_input")
    ]
    history_text = "\n".join(f"- {line}" for line in earlier) or "(none)"
    themes = ", ".join(CANONICAL_THEMES)
    phase = brief.get("discussion_phase") or clarification.get("phase") or "(none)"
    needed = clarification.get("needed_fields") or []
    needed_text = ", ".join(needed) if needed else "(none)"
    response = client.beta.chat.completions.parse(
        model=chat_model(),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the trip-planning agent's per-turn judge. "
                    "Read the latest user message in context and decide which turn_intents apply, "
                    "then fill ONLY the fields those intents require. "
                    "Null means unchanged — do not copy the whole brief. "
                    "Understand natural language and paraphrase; do not rely on keyword lists.\n\n"
                    "Intent guide:\n"
                    "- set_departure: user names where they fly/depart FROM → departure_city only.\n"
                    "- set_destination / pick_destination: user names or chooses the visit city → destination.\n"
                    "- request_destination_suggestions / clear_destination: open-ended place "
                    "('somewhere warm', 'recommend a destination') → destination_criteria + "
                    "wants_destination_suggestions=true, clear_destination=true, destination must stay null.\n"
                    "- set_travelers: party size (alone/just me/solo → travelers=1).\n"
                    "- set_dates / set_duration: start_date/end_date or days/nights.\n"
                    "- set_interests / set_pace / set_hotel: preferences.\n"
                    "- delegate: user asks you to decide remaining items.\n"
                    "- confirm: user accepts the summary.\n"
                    "- set_product_flags: enable/disable products via wants_* booleans "
                    "(True=enable, False=disable, omit=unchanged).\n"
                    "- set_scenic: attractions/5A queries → scenic_place / scenic_region / "
                    "scenic_grade_filter=national_5a / scenic_spot_name (concrete spot only).\n"
                    "- answer_clarification: user is answering the assistant's open clarifying "
                    "question (names, ordinals, counts, yes/no to a pending ask).\n"
                    "- cancel_pending: user abandons the suspended clarifying task.\n\n"
                    "Also set task_op for this turn (product flags ≠ task operation):\n"
                    "- new_task: user starts a disjoint product focus — set wants_* explicitly.\n"
                    "- continue_task / modify_task: keep working on the same task.\n"
                    "- answer_clarification: answering an open clarifying question with a pick.\n"
                    "- assist / discuss_results: side question or talk about retained results.\n"
                    "- fact_check: verify a rating/attribute (e.g. 'is X an independent 5A?') — "
                    "NOT a selection answer; use set_scenic + scenic_spot_name.\n"
                    "- select_attractions / plan_itinerary: explicitly choosing or planning.\n"
                    "- refresh / cancel_task: re-search or abandon.\n"
                    "- Naming a place while asking a yes/no fact is fact_check, not selection.\n\n"
                    "Hard rules:\n"
                    "- Never copy departure_city into destination.\n"
                    "- Never invent cities, budgets, areas, prices, hours, or weather.\n"
                    "- destination must be a real place name. Never put product-scope phrases "
                    "(机票/酒店/不查…) into destination.\n"
                    "- Negating flights/hotels does NOT change destination.\n"
                    "- Never put category phrases (5A级旅游景区, 景区, 景点) into scenic_spot_name.\n"
                    "- Listing 'which 5A in Guilin' → scenic_place + scenic_grade_filter, spot_name null.\n"
                    "- Mentioning attractions is not always a new research: use discuss_results "
                    "when reading/filtering/comparing retained results; use new_task only when "
                    "starting a fresh attractions-only catalog task.\n"
                    "- If the assistant just asked for travelers/dates/destination pick, "
                    "interpret bare answers against that question "
                    f"(current phase={phase}, needed={needed_text}).\n"
                    f"Today is {date.today().isoformat()}. "
                    "Resolve relative dates to YYYY-MM-DD "
                    "('after two weeks' = today+14; 'Dec 20th' = next Dec 20). "
                    "An N-day trip implies nights=N-1 unless nights/checkout were stated; "
                    "set nights_explicit=true only when nights/checkout were stated this turn. "
                    f"Map interests to: {themes}. "
                    "Fill missing brief gaps from earlier user messages only when the latest "
                    "message left them unknown AND the brief still lacks them.\n"
                    f"Prior product flags: itinerary={bool(intent.get('wants_itinerary'))}, "
                    f"hotels={bool(intent.get('wants_hotels'))}, "
                    f"flights={bool(intent.get('wants_flights'))}.\n"
                    f"Earlier user messages:\n{history_text}\n"
                    f"Already known brief: {brief}"
                ),
            },
            {"role": "user", "content": state.get("user_input") or ""},
        ],
        response_format=TripExtraction,
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        return {}
    return _normalize_turn_patch(parsed.model_dump(exclude_none=True))
