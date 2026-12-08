"""Lightweight ReAct graph: START → reason → tools → reason → END."""

from __future__ import annotations

import json
import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from smartflight.agent.react_tools import (
    MAX_TOOL_ROUNDS,
    execute_tool_calls,
    get_tool_schemas,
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
Do not run a task from earlier turns unless the latest message asks for it again or clearly resumes that task.
If the user pauses then resumes the same trip, restore the active trip constraints from conversation and trip_context; re-run only the tools the resume message asks for.
If a required argument is missing, ask a short question and do not call the tool.
Never invent prices. If a tool status is unavailable, say so and do not call that tool again.
After tool results, summarize them for the user. Call another tool only when a tool result sets requires_follow_up.
Set update_trip only when the user is stating their actual trip. A comparison or hypothetical must leave it false.
Set save_preference only when the user explicitly states a lasting preference.
If the user only changes the trip or a lasting preference and does not ask for a search or a plan, call record_trip. Do not call a search or planning tool for that.
Persisted trip facts are context, not an order to re-run tools. The next search may inherit omitted arguments from them.
Never store payment passwords, card PINs, or full national IDs into preferences. If the user pastes secrets, refuse to save or charge and continue only with travel planning.
"""


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "" if content is None else str(content)


def _migrate(state: dict) -> tuple[list, dict, dict, bool]:
    from smartflight.services.privacy import scrub_message_list, scrub_user_text

    messages = [dict(item) for item in (state.get("messages") or []) if isinstance(item, dict)]
    imported_history = False
    if not messages and not state.get("history_migrated"):
        imported_history = True
        for turn in state.get("history") or []:
            if not isinstance(turn, dict):
                continue
            if turn.get("user_input"):
                cleaned, _ = scrub_user_text(str(turn["user_input"]))
                messages.append({"role": "user", "content": cleaned})
            reply = turn.get("assistant_reply")
            if reply:
                messages.append({"role": "assistant", "content": str(reply)})
    messages = scrub_message_list(messages)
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
    from smartflight.services.privacy import scrub_user_text

    text, _ = scrub_user_text((user_input or "").strip())
    if not text:
        return messages
    if messages and messages[-1].get("role") == "user" and _text(messages[-1]).strip() == text:
        return messages
    messages.append({"role": "user", "content": text})
    return messages


def _compact_tool_content(content: str, *, keep_detail: bool) -> str:
    """Shrink historical tool payloads; keep ids/status/counts for later references."""
    if keep_detail or not content:
        return content
    try:
        body = json.loads(content)
    except json.JSONDecodeError:
        return content[:500] + ("…" if len(content) > 500 else "")
    if not isinstance(body, dict):
        return content[:500]
    compact: dict = {
        "status": body.get("status"),
        "tool": body.get("tool"),
        "message": body.get("message"),
        "missing": body.get("missing"),
    }
    if "flights_count" in body or "flights" in body:
        compact["flights_count"] = body.get("flights_count") or len(body.get("flights") or [])
        compact["flight_ids"] = [
            item.get("id") for item in (body.get("flights") or [])[:6] if isinstance(item, dict) and item.get("id")
        ]
    if "hotels_count" in body or "hotels" in body:
        compact["hotels_count"] = body.get("hotels_count") or len(body.get("hotels") or [])
        compact["hotel_ids"] = [
            item.get("id") or item.get("name")
            for item in (body.get("hotels") or [])[:6]
            if isinstance(item, dict)
        ]
    if body.get("itinerary") is not None or body.get("days") is not None:
        itin = body.get("itinerary") if isinstance(body.get("itinerary"), dict) else body
        compact["itinerary_days"] = len((itin or {}).get("days") or []) if isinstance(itin, dict) else None
        compact["destination"] = (itin or {}).get("destination") if isinstance(itin, dict) else None
    if body.get("attractions") is not None:
        compact["attractions_count"] = len(body.get("attractions") or [])
    return json.dumps({k: v for k, v in compact.items() if v not in (None, [], "")}, ensure_ascii=False)


def _sanitize_history_for_llm(messages: list, *, max_messages: int = 40) -> list[dict]:
    """Keep recent dialogue; compact old tool results; never orphan tool messages.

    Full history remains in checkpointer state; this only shapes the model prompt.
    """
    vanilla = bool(getattr(settings, "VANILLA_REACT", False))
    window = 80 if vanilla else max_messages
    prepared: list[dict] = []
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    recent_tool_cutoff = tool_indices[-4] if len(tool_indices) > 4 else -1

    for index, message in enumerate(messages):
        role = message.get("role")
        if role not in {"user", "assistant", "tool"}:
            continue
        item: dict = {"role": role, "content": _text(message)}
        if message.get("tool_calls"):
            item["tool_calls"] = message["tool_calls"]
        if message.get("tool_call_id"):
            item["tool_call_id"] = message["tool_call_id"]
        if role == "tool":
            item["content"] = _compact_tool_content(
                item["content"],
                keep_detail=vanilla or index >= recent_tool_cutoff,
            )
            if message.get("name"):
                item["name"] = message["name"]
        prepared.append(item)

    if len(prepared) > window:
        prepared = prepared[-window:]

    # Drop leading orphan tool messages (parent assistant tool_calls fell outside window).
    while prepared and prepared[0].get("role") == "tool":
        prepared.pop(0)

    # Ensure every assistant tool_calls block has matching tool responses in-window.
    fixed: list[dict] = []
    pending_ids: set[str] = set()
    for message in prepared:
        role = message.get("role")
        if role == "assistant" and message.get("tool_calls"):
            pending_ids = {
                str(call.get("id"))
                for call in message["tool_calls"]
                if isinstance(call, dict) and call.get("id")
            }
            fixed.append(message)
            continue
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if call_id and call_id not in pending_ids:
                # Orphan tool result — skip to avoid API 400.
                continue
            fixed.append(message)
            if call_id in pending_ids:
                pending_ids.discard(call_id)
            continue
        # User/assistant text: if previous assistant still awaits tools, drop those tool_calls
        # from the open assistant (should not happen with correct graph) by closing pending.
        if pending_ids:
            # Incomplete batch before a new user turn — strip broken open assistant tool_calls.
            for idx in range(len(fixed) - 1, -1, -1):
                if fixed[idx].get("role") == "assistant" and fixed[idx].get("tool_calls"):
                    stripped = dict(fixed[idx])
                    stripped.pop("tool_calls", None)
                    if not (stripped.get("content") or "").strip():
                        stripped["content"] = "Tools were requested; results are summarized in trip context."
                    fixed[idx] = stripped
                    break
            pending_ids = set()
        fixed.append(message)

    if pending_ids:
        # Trailing incomplete tool_calls — strip to avoid API error on this request.
        for idx in range(len(fixed) - 1, -1, -1):
            if fixed[idx].get("role") == "assistant" and fixed[idx].get("tool_calls"):
                stripped = dict(fixed[idx])
                stripped.pop("tool_calls", None)
                if not (stripped.get("content") or "").strip():
                    stripped["content"] = "Tools were requested; results are summarized in trip context."
                fixed[idx] = stripped
                break
    return fixed


def _context_block(state: dict, context: dict, preferences: dict, overrides: dict | None = None) -> str:
    from smartflight.agent.v4_context import slim_context_block

    store = state.get("result_store") if isinstance(state.get("result_store"), dict) else {}
    known = [key for key in ("flights", "hotels", "itinerary", "attractions") if store.get(key)]
    time_context = state.get("time_context") if isinstance(state.get("time_context"), dict) else {}
    overrides = overrides if isinstance(overrides, dict) else (
        state.get("preference_overrides") if isinstance(state.get("preference_overrides"), dict) else {}
    )
    return slim_context_block(
        time_context=time_context,
        context=context,
        preferences=preferences,
        overrides=overrides,
        known=known,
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


def _dedupe_assistant_display(messages: list[dict]) -> list[dict]:
    """X2: shorten older assistant display prose that restates tool results already in history.

    Keeps user text, clarifications, choice indices, and the latest assistant turn intact.
    """
    from smartflight.agent.v4_context import x_flag

    if not x_flag("x2") or not messages:
        return messages
    # Find last assistant index — never truncate the in-flight / latest assistant shell.
    last_asst = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    out: list[dict] = []
    for i, message in enumerate(messages):
        if message.get("role") != "assistant" or i == last_asst or message.get("tool_calls"):
            out.append(message)
            continue
        text = _text(message)
        # Only trim long display replies that look like result restatements (tables / long plans).
        if len(text) < 600 or ("|" not in text and "Day " not in text and "航班" not in text and "酒店" not in text):
            out.append(message)
            continue
        keep = text[:360].rstrip()
        if "推荐" in text[:200] or "理由" in text[:200]:
            # Prefer head which usually holds recommendation rationale.
            pass
        # Preserve stable result ids if present later in the text.
        import re as _re

        ids = list(dict.fromkeys(_re.findall(r"\b(?:FL|HT|IT)-[A-Za-z0-9_-]{4,}\b", text)))[:8]
        suffix = (" ids=" + ",".join(ids)) if ids else ""
        out.append({**message, "content": keep + "…" + suffix})
    return out


def _llm_messages(
    state: dict,
    messages: list,
    context: dict,
    preferences: dict,
    *,
    for_final_reply: bool = False,
) -> list[dict]:
    from smartflight.agent.v4_context import compact_completed_tool_batches, stage_level, system_prompt, x_flag

    # Persist full messages in state; only the prompt view is sanitized/compacted.
    window = 28 if stage_level() >= 2 and not bool(getattr(settings, "VANILLA_REACT", False)) else 40
    trimmed = _sanitize_history_for_llm(messages, max_messages=window)
    # X1: when tools are unbound for the final user-facing reply, drop older tool batches
    # so we do not re-inject full history results already reflected in trip_context / this_turn.
    if for_final_reply and x_flag("x1"):
        trimmed = compact_completed_tool_batches(trimmed, keep_recent_batches=1, force=True)
    else:
        trimmed = compact_completed_tool_batches(trimmed, keep_recent_batches=1)
    trimmed = _dedupe_assistant_display(trimmed)
    time_context = state.get("time_context") if isinstance(state.get("time_context"), dict) else {}
    with_reminder = _messages_with_reminder(trimmed, time_context, state)
    overrides = state.get("preference_overrides") if isinstance(state.get("preference_overrides"), dict) else {}
    return [
        {"role": "system", "content": system_prompt(_SYSTEM)},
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
    llm_messages = _llm_messages(
        {**state, **updates},
        messages,
        context,
        preferences,
        for_final_reply=not allow_tools,
    )
    from smartflight.services import trace as trace_svc
    from time import perf_counter
    import os as _os

    # Competitive eval freezes temperature at 0 when SMARTFLIGHT_REASON_TEMPERATURE is set.
    _temp_raw = (_os.getenv("SMARTFLIGHT_REASON_TEMPERATURE") or "").strip()
    reason_temperature = float(_temp_raw) if _temp_raw else 0.2
    model_name = chat_model()
    llm_started = perf_counter()
    trace_svc.emit("llm_started", status="running", model=model_name, scope="top", tool_round=rounds)
    response = client.chat.completions.create(
        model=model_name,
        messages=llm_messages,
        tools=get_tool_schemas() if allow_tools else None,
        temperature=reason_temperature,
    )
    usage = getattr(response, "usage", None)
    trace_svc.emit(
        "llm_completed",
        status="success",
        model=model_name,
        scope="top",
        tool_round=rounds,
        duration_ms=round((perf_counter() - llm_started) * 1000, 1),
        input_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
        output_tokens=getattr(usage, "completion_tokens", None) if usage else None,
        tool_call_count=len(getattr(response.choices[0].message, "tool_calls", None) or []),
    )
    message = response.choices[0].message
    content = message.content or ""
    if not allow_tools and not content.strip():
        llm_started = perf_counter()
        trace_svc.emit("llm_started", status="running", model=model_name, scope="top", tool_round=rounds)
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                *llm_messages,
                {
                    "role": "user",
                    "content": "Summarize the tool results for the user in natural language. Do not call tools.",
                },
            ],
            tools=None,
            temperature=reason_temperature,
        )
        usage = getattr(response, "usage", None)
        trace_svc.emit(
            "llm_completed",
            status="success",
            model=model_name,
            scope="top",
            tool_round=rounds,
            duration_ms=round((perf_counter() - llm_started) * 1000, 1),
            input_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            output_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            tool_call_count=0,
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
    from time import perf_counter

    from smartflight.services import trace as trace_svc

    messages = [dict(item) for item in (state.get("messages") or [])]
    last = messages[-1] if messages else {}
    calls = list(last.get("pending_tool_calls") or [])
    emit_progress(
        state.get("progress_id"),
        "running_tools",
        "Running requested tools...",
    )
    batch_started = perf_counter()
    if calls:
        trace_svc.emit(
            "tool_batch_started",
            status="running",
            tool_names=[call.get("name") for call in calls],
            batch_size=len(calls),
        )
        for call in calls:
            trace_svc.emit(
                "tool_started",
                status="running",
                tool_call_id=call.get("id"),
                tool_name=call.get("name"),
                tool_round=int(state.get("tool_rounds") or 0),
                effective_arguments=call.get("arguments") if isinstance(call.get("arguments"), dict) else {},
            )
    results = execute_tool_calls(calls, dict(state))
    if calls:
        for call, result in zip(calls, results):
            status = str((result or {}).get("status") or "unknown")
            event = "tool_failed" if status in {"unavailable", "error", "failed"} else "tool_completed"
            provider = None
            quote_source = None
            for key in ("flights", "hotels"):
                cards = (result or {}).get(key) or []
                if cards and isinstance(cards[0], dict):
                    provider = cards[0].get("quoteProvider") or cards[0].get("dataMode")
                    quote_source = cards[0].get("quoteStatus") or cards[0].get("dataMode")
                    break
            count = 0
            for key in ("flights", "hotels", "attractions"):
                items = (result or {}).get(key)
                if isinstance(items, list):
                    count = max(count, len(items))
            if (result or {}).get("itinerary"):
                count = max(count, 1)
            trace_svc.emit(
                event,
                status=status,
                tool_call_id=call.get("id"),
                tool_name=call.get("name") or (result or {}).get("tool"),
                tool_round=int(state.get("tool_rounds") or 0),
                effective_arguments=(result or {}).get("effective_preferences")
                or (call.get("arguments") if isinstance(call.get("arguments"), dict) else {}),
                result_count=count,
                result_status=status,
                provider=provider,
                quote_source=quote_source,
                error_code=(result or {}).get("error") or ((result or {}).get("message") if status != "ok" else None),
            )
        trace_svc.emit(
            "tool_batch_completed",
            status="success",
            duration_ms=round((perf_counter() - batch_started) * 1000, 1),
            batch_size=len(calls),
        )
    context = dict(state.get("trip_context") or {})
    preferences = dict(state.get("user_preferences") or {})
    overrides = dict(state.get("preference_overrides") or {})
    store = dict(state.get("result_store") or {})
    this_turn = dict(store.get("this_turn") or {})
    executed = list(state.get("executed_calls") or [])
    prior_destination = str(context.get("destination") or "").strip()
    prior_origin = str(context.get("origin") or context.get("departure_city") or "").strip()
    from smartflight.agent.v4_context import x_flag as _x_flag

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
        override_patch = dict(result.get("preference_override_patch") or {})
        # X3: when the real trip destination/origin changes, drop stale temporary overlays
        # that were not restated in this call (prevents Chengdu budget leaking into Hangzhou).
        if _x_flag("x3") and arguments.get("update_trip") is True:
            new_destination = str(context.get("destination") or "").strip()
            new_origin = str(context.get("origin") or context.get("departure_city") or "").strip()
            trip_changed = (
                (new_destination and prior_destination and new_destination != prior_destination)
                or (new_origin and prior_origin and new_origin != prior_origin)
            )
            if trip_changed:
                for key in (
                    "max_stops",
                    "direct_only",
                    "hotel_min_stars",
                    "hotel_budget_per_night",
                    "hotel_budget_currency",
                    "seat_class",
                    "hotel_area",
                    "rooms",
                    "interests",
                    "pace",
                ):
                    if key not in override_patch:
                        overrides.pop(key, None)
            prior_destination = new_destination or prior_destination
            prior_origin = new_origin or prior_origin
        # Temporary trip-task preference overlays (stars/budget/stops) survive later date-only edits.
        for key, value in override_patch.items():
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
