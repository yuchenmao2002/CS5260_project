"""LLM-first trip turn extraction; deterministic code only merges policy/state."""

from __future__ import annotations

import logging
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field

from smartflight.agent.state import AgentState
from smartflight.config import settings
from smartflight.services.llm import chat_model, get_llm_client
from smartflight.services.progress import emit_progress, raise_if_progress_cancelled
from smartflight.services.themes import CANONICAL_THEMES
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
]


class TripExtraction(BaseModel):
    """Per-turn agent judgment: which intents fired, then the field patch for those intents."""

    turn_intents: list[TurnIntent] = Field(
        default_factory=list,
        description=(
            "Intents expressed in the LATEST user message only. "
            "Judge meaning from paraphrase; do not require fixed keywords. "
            "Empty list if the message adds nothing to the trip brief."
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
    wants_flights: Optional[bool] = None
    wants_itinerary: Optional[bool] = None
    wants_hotels: Optional[bool] = None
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


def extract_trip_node(state: AgentState) -> dict:
    raise_if_progress_cancelled(state.get("progress_id"))
    text = state.get("user_input") or ""
    intent = dict(state.get("travel_intent") or {})

    emit_progress(
        state.get("progress_id"),
        "discussing_trip",
        "Checking which trip details still need a decision...",
    )
    raise_if_progress_cancelled(state.get("progress_id"))

    patch: dict = {}
    llm_ok = False
    if settings.openai_enabled:
        try:
            patch = _llm_patch(state, intent)
            llm_ok = True
        except Exception:
            logger.warning("Trip extraction model call failed; using text heuristics", exc_info=True)

    if not llm_ok:
        # Emergency only when the model is down — not the primary NLU path.
        flags = detect_trip_flags(text)
        for key in ("wants_flights", "wants_itinerary", "wants_hotels"):
            if flags.get(key):
                intent[key] = True

    _merge_intent_from_patch(intent, patch)

    if not intent.get("wants_itinerary") and not intent.get("wants_hotels"):
        # Pure flight turns skip the trip brief state machine.
        return {"travel_intent": intent} if intent.get("wants_flights") or patch.get("wants_flights") else {}

    brief, clarification = advance_trip_discussion(
        state.get("trip_brief"),
        text,
        intent,
        llm_patch=patch,
        history=state.get("history"),
        use_text_heuristics=not llm_ok,
    )
    logger.info(
        "Trip discussion updated",
        extra={
            "phase": clarification.get("phase"),
            "action": clarification.get("action"),
            "needed": ",".join(clarification.get("needed_fields") or []),
            "llm_ok": llm_ok,
            "turn_intents": ",".join(patch.get("turn_intents") or []),
        },
    )
    return {
        "travel_intent": intent,
        "trip_brief": brief,
        "trip_clarification": clarification,
    }


def _merge_intent_from_patch(intent: dict, patch: dict) -> None:
    for key in ("wants_flights", "wants_itinerary", "wants_hotels"):
        if patch.get(key) is True:
            intent[key] = True


def _normalize_turn_patch(raw: dict) -> dict:
    """Derive clear/suggest flags from turn_intents; drop contradictory destination."""
    data = dict(raw)
    intents = {str(item) for item in (data.get("turn_intents") or [])}

    if "request_destination_suggestions" in intents or "clear_destination" in intents:
        data["wants_destination_suggestions"] = True
        data["clear_destination"] = True
        data.pop("destination", None)

    if "set_departure" in intents and "set_destination" not in intents and "pick_destination" not in intents:
        # Origin-only turns must not leak a visit city.
        data.pop("destination", None)

    if "set_travelers" in intents and data.get("travelers") is None:
        # Model forgot the count; leave null — state machine may still ask.
        pass

    if "delegate" in intents:
        data["delegate_remaining"] = True
    if "confirm" in intents:
        data["confirm"] = True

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
                    "- set_product_flags: vacation/getaway needing flights/itinerary/hotels.\n\n"
                    "Hard rules:\n"
                    "- Never copy departure_city into destination.\n"
                    "- Never invent cities, budgets, areas, prices, hours, or weather.\n"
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
