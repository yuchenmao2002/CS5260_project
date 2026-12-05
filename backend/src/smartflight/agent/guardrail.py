# smartflight/agent/guardrail.py
import logging
import re

from pydantic import BaseModel

from smartflight.agent.state import AgentState
from smartflight.config import settings
from smartflight.services.llm import fast_model, get_llm_client
from smartflight.services.progress import emit_progress, raise_if_progress_cancelled
from smartflight.services.trip_discussion import (
    detect_trip_flags,
    is_unrelated_switch,
)

logger = logging.getLogger(__name__)


SHORT_FOLLOWUP_PATTERN = re.compile(
    r"""
    ^\s*
    (?:
        yes|no|ok|okay|sure|
        suggest|recommend|any\s+city|anywhere|surprise\s+me|
        \d{1,3}\s*(?:day|days|night|nights|week|weeks)|
        (?:under|below|less\s+than|around|about)\s+\d+(?:\.\d+)?|
        (?:january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|october|oct|november|nov|december|dec)\s+\d{1,2}|
        next\s+\w+|this\s+\w+|tomorrow|today|
        from\s+.+|to\s+.+
    )
    [.!?]?\s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)


# Define a minimal output schema to ensure fast model response
class IntentClassification(BaseModel):
    is_flight_related: bool
    wants_flights: bool = False
    wants_itinerary: bool = False
    wants_hotels: bool = False


def _is_pending_clarification_followup(state: AgentState) -> bool:
    clarification = state.get("clarification") or {}
    if not clarification or clarification.get("can_search", True):
        return False

    user_input = str(state.get("user_input") or "").strip()
    if not user_input:
        return False

    return bool(SHORT_FOLLOWUP_PATTERN.fullmatch(user_input))


def _is_pending_trip_followup(state: AgentState) -> bool:
    clarification = state.get("trip_clarification") or {}
    if clarification.get("action") != "discuss":
        return False
    user_input = str(state.get("user_input") or "").strip()
    if not user_input or len(user_input) > 500 or is_unrelated_switch(user_input):
        return False
    return True


def _build_guardrail_context(state: AgentState) -> str:
    context_parts: list[str] = []

    clarification = state.get("clarification") or {}
    if clarification:
        context_parts.append(
            "Pending flight clarification: "
            f"needed_fields={clarification.get('needed_fields')}, "
            f"question={clarification.get('question')}, "
            f"partial_flight_query={clarification.get('partial_flight_query')}"
        )

    flight_query = state.get("flight_query")
    if flight_query:
        context_parts.append(f"Previous flight query: {flight_query}")

    trip_clarification = state.get("trip_clarification") or {}
    if trip_clarification:
        context_parts.append(
            "Pending trip discussion: "
            f"phase={trip_clarification.get('phase')}, "
            f"needed_fields={trip_clarification.get('needed_fields')}, "
            f"question={trip_clarification.get('question')}"
        )
    if state.get("trip_brief"):
        context_parts.append(f"Current trip brief: {state.get('trip_brief')}")

    history = state.get("history") or []
    if history:
        recent = history[-3:]
        history_lines = []
        for turn in recent:
            history_lines.append(
                "User: "
                f"{turn.get('user_input')}; "
                f"clarification={turn.get('clarification')}; "
                f"flight_query={turn.get('flight_query')}"
            )
        context_parts.append("Recent turns:\n" + "\n".join(history_lines))

    if not context_parts:
        return "No previous flight context."

    return "\n\n".join(context_parts)


def intent_guardrail_node(state: AgentState) -> AgentState:
    raise_if_progress_cancelled(state.get("progress_id"))

    emit_progress(
        state.get("progress_id"),
        "checking_intent",
        "Checking whether this is a flight, itinerary, or hotel request...",
    )
    raise_if_progress_cancelled(state.get("progress_id"))

    user_input = state["user_input"]
    guardrail_context = _build_guardrail_context(state)

    # Trip confirmation ("yes") must win over a stale flight clarification follow-up.
    if _is_pending_trip_followup(state):
        logger.info(
            "Intent guardrail accepted pending trip follow-up",
            extra={"message_length": len(user_input)},
        )
        return {
            **state,
            "error_message": None,
            "travel_intent": _merge_travel_intent(state, user_input, None),
        }

    if _is_pending_clarification_followup(state):
        logger.info(
            "Intent guardrail accepted pending clarification follow-up",
            extra={"message_length": len(user_input)},
        )
        return {
            **state,
            "error_message": None
        }

    if not settings.openai_enabled:
        travel_intent = _merge_travel_intent(state, user_input, None)
        if not any(travel_intent.values()):
            return {
                **state,
                "error_message": (
                    "I can help with flights, day-by-day itineraries, and hotel stays. "
                    "Tell me where you want to go."
                ),
            }
        return {**state, "error_message": None, "travel_intent": travel_intent}

    system_prompt = """
You are an intent classification router for a travel assistant (flights, day-by-day itineraries, hotels).
Decide wants_flights, wants_itinerary, and wants_hotels from natural language — do not rely on keyword lists.
- wants_flights: searching/booking flights, "book the tickets", airfare, "will depart/fly from …", or continuing a flight search.
- wants_itinerary: day-by-day plan, attractions, sightseeing, "plan a trip", vacation/getaway with places to visit.
- wants_hotels: hotel/stay/accommodation search or booking.
- A vacation / holiday / "somewhere warm for winter vacation" / full trip plan usually needs ALL THREE true unless the user clearly excludes one.
- "Plan a 5-day London trip and book flight tickets and hotel" → all three true.
- "I want to go to London" alone (no plan/stay wording) → typically wants_flights true only.
- "Just hotels in Paris" → wants_hotels only.
- Set all flags false for chit-chat, coding, math, or unrelated topics.
- is_flight_related should be true when wants_flights is true or the user is answering a pending flight question.
Use previous context to continue an active trip or flight conversation.
""".strip()

    client = get_llm_client()
    response = client.beta.chat.completions.parse(
        model=fast_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "system", "content": f"Previous flight context:\n{guardrail_context}"},
            {"role": "user", "content": user_input},
        ],
        response_format=IntentClassification
    )

    parsed = response.choices[0].message.parsed
    travel_intent = _merge_travel_intent(state, user_input, parsed)
    logger.info(
        "Intent guardrail completed",
        extra={"message_length": len(user_input), "travel_intent": travel_intent},
    )

    if not any(travel_intent.values()):
        return {
            **state,
            "error_message": (
                "I can help with flights, day-by-day itineraries, and hotel stays. "
                "Tell me where you want to go."
            ),
        }

    return {
        **state,
        "error_message": None,
        "travel_intent": travel_intent,
    }


def _merge_travel_intent(state: AgentState, user_input: str, parsed: IntentClassification | None) -> dict:
    """Prefer LLM intent. Sticky-OR previous so multi-turn trip planning does not drop flags.

    Regex detect_trip_flags is emergency-only when the model did not run and nothing is known yet.
    """
    previous = state.get("travel_intent") or {}
    if parsed is not None:
        return {
            "wants_flights": bool(
                parsed.wants_flights or parsed.is_flight_related or previous.get("wants_flights")
            ),
            "wants_itinerary": bool(parsed.wants_itinerary or previous.get("wants_itinerary")),
            "wants_hotels": bool(parsed.wants_hotels or previous.get("wants_hotels")),
        }

    # No model this turn (trip follow-up shortcut, or OpenAI disabled).
    if any(previous.get(key) for key in ("wants_flights", "wants_itinerary", "wants_hotels")):
        return {
            "wants_flights": bool(previous.get("wants_flights")),
            "wants_itinerary": bool(previous.get("wants_itinerary")),
            "wants_hotels": bool(previous.get("wants_hotels")),
        }
    # Cold start without LLM: thin emergency heuristics only.
    return detect_trip_flags(user_input)
