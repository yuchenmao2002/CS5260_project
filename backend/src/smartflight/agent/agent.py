"""Lightweight ReAct graph: START → reason → tools → reason → END."""

from __future__ import annotations

import json
import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from smartflight.agent.react_tools import (
    MAX_TOOL_ROUNDS,
    TOOL_SCHEMAS,
    execute_tool_calls,
    model_tool_view,
)
from smartflight.agent.state import AgentState
from smartflight.config import settings
from smartflight.services.llm import chat_model, get_llm_client
from smartflight.services.progress import emit_progress, raise_if_progress_cancelled

logger = logging.getLogger(__name__)

_SYSTEM = """You are SmartFlight, a travel assistant for itineraries, flights, hotels, and scenic lookups.
Use the conversation, persisted trip facts, and tool results. Reply in the user's language.
The time_context block is the authoritative current clock for this turn. Use it for every relative date.
Never invent a year or calendar date from memory. Never treat saved trip dates or tool quote timestamps as "today".
Canonical trip time is start_date plus duration_days. duration_days is inclusive of the departure day and the last day.
Default return/checkout is start_date + duration_days - 1. Default hotel nights are duration_days - 1. Do not confuse play days with nights.
Do not store return_date, end_date, departure_date, check_in, check_out, or days as the source of truth.
When the user gives a relative time, fill start_when / departure_when / check_in_when and duration_days or duration_nights. Let the server compute calendar dates.
If the user names an end date, keep start_date and set duration_days from that inclusive span.
Postpone or bring forward only changes start_date; lengthen or shorten only changes duration_days. A one-month postpone uses calendar month math, not +30 days.
Tool calls may use explicit query dates for this search only. Those temporary dates must leave update_trip false so they do not overwrite the saved trip.
Use the full conversation to decide whether origin, dates, travelers, and other facts still apply. A new destination alone does not clear other trip facts.
If the departure city is unknown from the conversation, ask for it. Do not invent an origin.
Use absolute YYYY-MM-DD only when the user named a calendar date, or after a tool already resolved that date.
If two readings would change the query and you cannot tell which one, ask a short clarification instead of calling the tool.
Call a tool only when the latest user message asks for that task or a refresh of it.
plan_itinerary does not search flights or hotels.
search_flights does not plan an itinerary or search hotels.
search_hotels does not plan an itinerary or search flights.
query_attractions does not plan an itinerary.
When the latest user message requests several independent tasks, emit every needed tool call in that same response.
Do not run a task from earlier turns unless the latest message asks for it again.
If a required argument is missing, ask a short question and do not call the tool.
Never invent prices. If a tool status is unavailable, say so and do not call that tool again.
After tool results, summarize them for the user. Call another tool only when a tool result sets requires_follow_up.
Set update_trip only when the user is stating their actual trip. A comparison or hypothetical must leave it false.
Set save_preference only when the user explicitly states a lasting preference.
If the user only changes the trip or a lasting preference and does not ask for a search or a plan, call record_trip. Do not call a search or planning tool for that.
Persisted trip facts are context, not an order to re-run tools. The next search may inherit omitted arguments from them.
"""


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "" if content is None else str(content)


def _migrate(state: dict) -> tuple[list, dict, dict, bool]:
    messages = [dict(item) for item in (state.get("messages") or []) if isinstance(item, dict)]
    imported_history = False
    if not messages and not state.get("history_migrated"):
        imported_history = True
        for turn in state.get("history") or []:
            if not isinstance(turn, dict):
                continue
            if turn.get("user_input"):
                messages.append({"role": "user", "content": str(turn["user_input"])})
            reply = turn.get("assistant_reply")
            if reply:
                messages.append({"role": "assistant", "content": str(reply)})
    context = dict(state.get("trip_context") or {})
    brief = state.get("trip_brief") if isinstance(state.get("trip_brief"), dict) else {}
    if state.get("history_migrated"):
        brief = {}
    for key in (
        "destination",
        "departure_city",
        "start_date",
        "end_date",
        "days",
        "travelers",
        "language",
    ):
        if context.get(key) in (None, "") and brief.get(key) not in (None, ""):
            context[key] = brief[key]
    if not context.get("origin") and context.get("departure_city"):
        context["origin"] = context["departure_city"]
    preferences = dict(state.get("user_preferences") or {})
    for key in ("interests", "pace", "hotel_area", "direct_only", "seat_class"):
        if preferences.get(key) in (None, "") and brief.get(key) not in (None, ""):
            preferences[key] = brief[key]
    return messages, context, preferences, imported_history


def _append_user(messages: list, user_input: str) -> list:
    text = (user_input or "").strip()
    if not text:
        return messages
    if messages and messages[-1].get("role") == "user" and _text(messages[-1]).strip() == text:
        return messages
    messages.append({"role": "user", "content": text})
    return messages


def _context_block(state: dict, context: dict, preferences: dict, overrides: dict | None = None) -> str:
    store = state.get("result_store") if isinstance(state.get("result_store"), dict) else {}
    known = [key for key in ("flights", "hotels", "itinerary", "attractions") if store.get(key)]
    time_context = state.get("time_context") if isinstance(state.get("time_context"), dict) else {}
    overrides = overrides if isinstance(overrides, dict) else (
        state.get("preference_overrides") if isinstance(state.get("preference_overrides"), dict) else {}
    )
    return (
        "time_context="
        + json.dumps(time_context, ensure_ascii=False, default=str)
        + "\ntrip_context="
        + json.dumps(context, ensure_ascii=False, default=str)
        + "\nuser_preferences="
        + json.dumps(preferences, ensure_ascii=False, default=str)
        + "\npreference_overrides="
        + json.dumps(overrides, ensure_ascii=False, default=str)
        + "\nPreference layers: tool args > preference_overrides > user_preferences. "
        "home_city is the durable home departure city; origin in trip_context is this trip. "
        "Temporary star/budget/stop changes belong in tool args (and then overrides), not the durable archive. "
        "save_preference only for an explicit lasting preference; UserPanel is the durable archive UI."
        + "\nstored_result_kinds="
        + json.dumps(known, ensure_ascii=False)
        + "\nweekday_index: 0=Monday .. 6=Sunday"
    )


def _ensure_time_context(state: dict, *, refresh: bool) -> dict:
    existing = state.get("time_context") if isinstance(state.get("time_context"), dict) else None
    if not refresh and existing and existing.get("current_date"):
        return dict(existing)
    from smartflight.services.temporal import build_time_context

    language = None
    context = state.get("trip_context") if isinstance(state.get("trip_context"), dict) else {}
    if context.get("language"):
        language = context.get("language")
    return build_time_context(
        user_context=state.get("user_context") if isinstance(state.get("user_context"), dict) else {},
        language=language,
    )


def _reminder_location(state: dict) -> str:
    user_context = state.get("user_context") if isinstance(state.get("user_context"), dict) else {}
    return str(user_context.get("location") or user_context.get("city") or "").strip()


def _messages_with_reminder(messages: list, time_context: dict, state: dict) -> list[dict]:
    """Insert DeepSeek latest_reminder immediately before the latest user message."""
    from smartflight.services.temporal import reminder_content

    if not messages:
        return messages
    last_user = None
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            last_user = index
            break
    if last_user is None:
        return messages
    reminder = {
        "role": "latest_reminder",
        "content": reminder_content(time_context, location=_reminder_location(state)),
    }
    return [*messages[:last_user], reminder, *messages[last_user:]]


def _tool_results_need_follow_up(messages: list) -> bool:
    """A second tool batch is allowed only when a tool result asks for one."""
    for message in reversed(messages):
        role = message.get("role")
        if role in {"user", "assistant"}:
            break
        if role != "tool":
            continue
        try:
            body = json.loads(message.get("content") or "{}")
        except json.JSONDecodeError:
            continue
        if isinstance(body, dict) and body.get("requires_follow_up") is True:
            return True
    return False


def _llm_messages(state: dict, messages: list, context: dict, preferences: dict) -> list[dict]:
    trimmed = []
    for message in messages[-24:]:
        role = message.get("role")
        if role not in {"user", "assistant", "tool"}:
            continue
        item = {"role": role, "content": _text(message)}
        if message.get("tool_calls"):
            item["tool_calls"] = message["tool_calls"]
        if message.get("tool_call_id"):
            item["tool_call_id"] = message["tool_call_id"]
        trimmed.append(item)
    time_context = state.get("time_context") if isinstance(state.get("time_context"), dict) else {}
    with_reminder = _messages_with_reminder(trimmed, time_context, state)
    overrides = state.get("preference_overrides") if isinstance(state.get("preference_overrides"), dict) else {}
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "system", "content": _context_block(state, context, preferences, overrides)},
        *with_reminder,
    ]


def reason_node(state: AgentState) -> dict:
    raise_if_progress_cancelled(state.get("progress_id"))
    from smartflight.services.preferences import ensure_preference_state

    messages, context, preferences, imported_history = _migrate(state)
    preferences, overrides = ensure_preference_state({**state, "user_preferences": preferences})
    followup = bool(messages) and messages[-1].get("role") == "tool"
    if followup:
        rounds = int(state.get("tool_rounds") or 0)
        time_context = _ensure_time_context(state, refresh=False)
    else:
        messages = _append_user(messages, state.get("user_input") or "")
        rounds = 0
        time_context = _ensure_time_context(state, refresh=True)
    emit_progress(
        state.get("progress_id"),
        "checking_intent",
        "Understanding this turn...",
    )
    updates: dict = {
        "messages": messages,
        "trip_context": context,
        "user_preferences": preferences,
        "preference_overrides": overrides,
        "time_context": time_context,
        "tool_rounds": rounds,
        "history_migrated": True if imported_history or state.get("messages") or state.get("history_migrated") else False,
    }
    if not followup:
        updates["executed_calls"] = []
        store = dict(state.get("result_store") or {})
        store["this_turn"] = {}
        updates["result_store"] = store
        updates["flight_choices"] = None
        updates["hotel_choices"] = None
        updates["itinerary_plan"] = None
        updates["attraction_choices"] = None
    if not settings.llm_enabled:
        messages = list(messages)
        messages.append(
            {
                "role": "assistant",
                "content": "The travel model is unavailable, so I cannot continue this turn.",
            }
        )
        updates["messages"] = messages
        updates["error_message"] = "llm_disabled"
        return updates

    # First response of a turn may call tools. Later rounds summarize unless a tool
    # result sets requires_follow_up. At the budget, tools are unbound so the model
    # must produce the user-facing reply.
    allow_tools = rounds < MAX_TOOL_ROUNDS and (not followup or _tool_results_need_follow_up(messages))
    client = get_llm_client()
    llm_messages = _llm_messages({**state, **updates}, messages, context, preferences)
    response = client.chat.completions.create(
        model=chat_model(),
        messages=llm_messages,
        tools=TOOL_SCHEMAS if allow_tools else None,
        temperature=0.2,
    )
    message = response.choices[0].message
    content = message.content or ""
    if not allow_tools and not content.strip():
        response = client.chat.completions.create(
            model=chat_model(),
            messages=[
                *llm_messages,
                {
                    "role": "user",
                    "content": "Summarize the tool results for the user in natural language. Do not call tools.",
                },
            ],
            tools=None,
            temperature=0.2,
        )
        message = response.choices[0].message
        content = message.content or ""
    tool_calls = []
    if not allow_tools:
        message_tool_calls = []
    else:
        message_tool_calls = list(message.tool_calls or [])
    for call in message_tool_calls:
        raw = call.function.arguments or "{}"
        try:
            arguments = json.loads(raw)
        except json.JSONDecodeError:
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        tool_calls.append(
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": raw},
                "name": call.function.name,
                "arguments": arguments,
            }
        )
    if not content.strip() and not tool_calls:
        content = "I could not produce a reply for this turn."
    assistant = {"role": "assistant", "content": content}
    if tool_calls:
        assistant["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": call["function"],
            }
            for call in tool_calls
        ]
        assistant["pending_tool_calls"] = tool_calls
    messages = list(messages)
    messages.append(assistant)
    updates["messages"] = messages
    updates["pending_action"] = None
    logger.info(
        "Reason completed tool_calls=%s rounds=%s",
        ",".join(call["name"] for call in tool_calls) or "-",
        rounds,
    )
    return updates


def route_after_reason(state: AgentState) -> str:
    messages = state.get("messages") or []
    if not messages:
        return "end"
    last = messages[-1]
    pending = last.get("pending_tool_calls") or []
    if pending and int(state.get("tool_rounds") or 0) < MAX_TOOL_ROUNDS:
        return "tools"
    return "end"


def _tagged_cards(items: list, call_id: str, query: dict | None = None) -> list:
    tagged = []
    for item in items:
        card = dict(item) if isinstance(item, dict) else {"value": item}
        card["tool_call_id"] = call_id
        if query:
            card.setdefault("from_airport", query.get("from_airport"))
            destinations = query.get("to_airports") or []
            if destinations:
                card.setdefault("to_airport", destinations[0])
        tagged.append(card)
    return tagged


def tools_node(state: AgentState) -> dict:
    raise_if_progress_cancelled(state.get("progress_id"))
    messages = [dict(item) for item in (state.get("messages") or [])]
    last = messages[-1] if messages else {}
    calls = list(last.get("pending_tool_calls") or [])
    emit_progress(
        state.get("progress_id"),
        "running_tools",
        "Running requested tools...",
    )
    results = execute_tool_calls(calls, dict(state))
    context = dict(state.get("trip_context") or {})
    preferences = dict(state.get("user_preferences") or {})
    overrides = dict(state.get("preference_overrides") or {})
    store = dict(state.get("result_store") or {})
    this_turn = dict(store.get("this_turn") or {})
    executed = list(state.get("executed_calls") or [])
    for call, result in zip(calls, results):
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.get("id"),
                "name": call.get("name"),
                "content": json.dumps(model_tool_view(result), ensure_ascii=False, default=str)[:8000],
            }
        )
        if result.get("_executed_calls"):
            executed = list(result["_executed_calls"])
        arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
        # Request order, not completion order. Flags come from this call, not from defaults.
        if arguments.get("update_trip") is True:
            from smartflight.agent.react_tools import apply_trip_context_patch

            context = apply_trip_context_patch(context, result.get("trip_context_patch") or {})
        # Temporary trip-task preference overlays (stars/budget/stops) survive later date-only edits.
        for key, value in (result.get("preference_override_patch") or {}).items():
            overrides[key] = value
        if arguments.get("save_preference") is True:
            for key, value in (result.get("preference_patch") or {}).items():
                if value not in (None, ""):
                    preferences[key] = value
                    overrides.pop(key, None)
            if "direct_only" in (result.get("preference_patch") or {}):
                if result["preference_patch"].get("direct_only") is True:
                    preferences["max_stops"] = 0
                overrides.pop("max_stops", None)
                overrides.pop("direct_only", None)
        tool = result.get("tool")
        record = {
            "id": call.get("id"),
            "tool": tool,
            "status": result.get("status"),
            "arguments": arguments,
        }
        if result.get("message"):
            record["message"] = result.get("message")
        if result.get("missing"):
            record["missing"] = result.get("missing")
        if tool == "search_flights":
            flights = _tagged_cards(list(result.get("flights") or []), call.get("id"), result.get("flight_query"))
            record["flights"] = flights
            record["flight_query"] = result.get("flight_query")
            store["flights"] = flights
            this_turn["flights"] = list(this_turn.get("flights") or []) + flights
            queries = list(this_turn.get("flight_queries") or [])
            if result.get("flight_query"):
                queries.append(result["flight_query"])
            this_turn["flight_queries"] = queries
            this_turn["flight_query"] = queries[-1] if queries else None
        elif tool == "search_hotels":
            hotels = list(result.get("hotels") or [])
            record["hotels"] = hotels
            store["hotels"] = hotels
            this_turn["hotels"] = list(this_turn.get("hotels") or []) + hotels
        elif tool == "plan_itinerary":
            record["itinerary"] = result.get("itinerary")
            if arguments.get("update_trip") is True or "itinerary" not in this_turn:
                store["itinerary"] = result.get("itinerary")
                this_turn["itinerary"] = result.get("itinerary")
        elif tool == "query_attractions":
            attractions = list(result.get("attractions") or [])
            record["attractions"] = attractions
            store["attractions"] = attractions
            this_turn["attractions"] = list(this_turn.get("attractions") or []) + attractions
        recorded_calls = list(this_turn.get("calls") or [])
        recorded_calls.append(record)
        this_turn["calls"] = recorded_calls
        names = list(this_turn.get("tools") or [])
        if tool and tool not in names:
            names.append(tool)
        this_turn["tools"] = names
    if results and messages and messages[-(len(results) + 1)].get("pending_tool_calls"):
        assistant = dict(messages[-(len(results) + 1)])
        assistant.pop("pending_tool_calls", None)
        messages[-(len(results) + 1)] = assistant
    store["this_turn"] = this_turn
    return {
        "messages": messages,
        "trip_context": context,
        "user_preferences": preferences,
        "preference_overrides": overrides,
        "result_store": store,
        "pending_action": None,
        "executed_calls": executed,
        "tool_rounds": int(state.get("tool_rounds") or 0) + 1,
        "flight_choices": this_turn.get("flights"),
        "flight_query": this_turn.get("flight_query"),
        "hotel_choices": this_turn.get("hotels"),
        "itinerary_plan": this_turn.get("itinerary"),
        "attraction_choices": this_turn.get("attractions"),
    }


builder = StateGraph(AgentState)
builder.add_node("reason", reason_node)
builder.add_node("tools", tools_node)
builder.add_edge(START, "reason")
builder.add_conditional_edges("reason", route_after_reason, {"tools": "tools", "end": END})
builder.add_edge("tools", "reason")

memory = MemorySaver(serde=JsonPlusSerializer())
graph = builder.compile(checkpointer=memory)
