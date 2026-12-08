"""Chat / flight search API endpoints."""

from __future__ import annotations

import json
import logging
import re
from asyncio import TimeoutError as AsyncTimeoutError, wait_for
from collections.abc import Iterator
from queue import Empty
from threading import Thread
from time import perf_counter
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from smartflight.services.chat_formatting import format_demo_flight, format_graph_flight
from smartflight.services.booking import (
    get_latest_intent,
    remember_latest_intent,
    resolve_booking_url,
    store_result_set,
)
from smartflight.services.alerts import cancel_active_alerts, create_alert, get_alert, list_alerts
from smartflight.services.emailer import send_test_email
from smartflight.services.nlu import run_flight_search
from smartflight.config import settings
from smartflight.services.flight_search import get_flights, is_demo_trigger
from smartflight.services.progress import (
    cancel_progress,
    emit_completed,
    emit_error,
    emit_progress,
    is_progress_cancelled,
    ProgressCancelledError,
    register_progress_queue,
    unregister_progress_queue,
)
from smartflight.services.recommendation_text import rephrase_recommendation_as_assistant
from smartflight.logging_config import copy_request_context, get_request_context, set_request_context
from smartflight.services.turn_decision import (
    HISTORY_LIMIT,
    business_ops,
    turn_execution_intent,
)

router = APIRouter()
logger = logging.getLogger(__name__)
EMAIL_PATTERN = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
ALERT_HINTS = ("notify", "email me", "alert me", "let me know", "send me")
CANCEL_ALERT_HINTS = ("do not notify", "don't notify", "stop notify", "stop notifying", "cancel alert", "stop alert")


def _compact_attraction_summary(attractions: list | None) -> list[dict]:
    rows: list[dict] = []
    for index, item in enumerate(attractions or [], start=1):
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "display_index": index,
                "entityId": item.get("entityId") or item.get("id"),
                "name": item.get("name"),
                "is5A": item.get("is5A"),
            }
        )
    return rows[:12]


def _persist_assistant_turn(session_id: str, result: dict, response: ChatResponse) -> None:
    """Write assistant reply + compact cards onto the latest history turn for understand_turn."""
    try:
        from smartflight.agent.runtime import get_graph

        snapshot = get_graph().get_state({"configurable": {"thread_id": session_id}})
        values = getattr(snapshot, "values", None) or {}
        history = list(values.get("history") or result.get("history") or [])
        if not history:
            history = [
                {
                    "user_input": result.get("user_input"),
                    "trip_brief": result.get("trip_brief"),
                    "trip_clarification": result.get("trip_clarification"),
                    "turn_decision": result.get("turn_decision"),
                }
            ]
        last = dict(history[-1])
        last["assistant_reply"] = (response.reply or "")[:2000]
        last["attraction_summary"] = _compact_attraction_summary(
            response.attractions
            if isinstance(response.attractions, list)
            else result.get("attraction_choices")
        )
        itin = response.itinerary
        if itin is not None:
            last["selected_attraction_ids"] = list(
                getattr(itin, "selected_attraction_ids", None)
                or (itin.get("selected_attraction_ids") if isinstance(itin, dict) else [])
                or []
            )
        elif result.get("itinerary_plan"):
            last["selected_attraction_ids"] = list(
                (result.get("itinerary_plan") or {}).get("selected_attraction_ids") or []
            )
        if result.get("turn_decision"):
            last["turn_decision"] = result.get("turn_decision")
        tc = result.get("trip_clarification")
        if tc:
            last["trip_clarification"] = tc
        history[-1] = last
        get_graph().update_state(
            {"configurable": {"thread_id": session_id}},
            {"history": history[-HISTORY_LIMIT:]},
        )
    except Exception:
        logger.warning(
            "Failed to persist assistant history turn",
            extra={"session_id": session_id},
            exc_info=True,
        )


class UserPreferencesPayload(BaseModel):
    homeCity: str | None = None
    hotelStars: int | float | None = None
    hotelBudgetPerNight: int | float | None = None
    hotelBudgetCurrency: str | None = None
    directOnly: bool | None = None
    interests: str | None = None
    pace: str | None = None


class ChatContext(BaseModel):
    timeZone: str | None = None
    location: str | None = None
    filters: list[dict[str, str]] | None = None
    preferences: UserPreferencesPayload | None = None
    userId: str | None = None
    conversationId: str | None = None
    # When false, do not seed long-term profile preferences into a new/empty session.
    attachPreferences: bool | None = True

class ChatRequest(BaseModel):
    """Chat request body."""

    message: str
    session_id: str = Field(default_factory=lambda: f"chat-{uuid4()}")  # LangGraph thread_id
    conversation_id: str | None = None
    context: ChatContext | None = None


class FlightLeg(BaseModel):
    """A single leg of a journey (e.g. Outbound or Inbound)."""
    airlineCode: str
    departure: str
    arrival: str
    duration: str
    duration_minutes: int
    stops: str
    stopCount: int
    stopAirports: list[str]


class FlightOption(BaseModel):
    """Flight option for response, containing one or more legs."""

    id: str
    price: float
    tripType: str
    legs: list[FlightLeg]
    bookingUrl: str | None = None
    dataMode: str | None = None
    quoteStatus: str | None = None
    summary: str | None = None
    fromAirport: str | None = None
    toAirport: str | None = None
    outboundOrigin: str | None = None
    outboundDestination: str | None = None
    returnOrigin: str | None = None
    returnDestination: str | None = None
    departureDate: str | None = None
    returnDate: str | None = None
    currency: str | None = None
    priceLow: float | None = None
    priceHigh: float | None = None
    priceSource: str | None = None
    priceBasis: str | None = None
    itineraryCompatibility: str | None = None
    compatibilityNotes: list[str] | None = None
    sampleCount: int | None = None


class HotelStay(BaseModel):
    id: str
    name: str
    area: str | None = None
    pricePerNight: float | None = None
    priceLow: float | None = None
    priceHigh: float | None = None
    stayTotalLow: float | None = None
    stayTotalHigh: float | None = None
    nights: int | None = None
    rooms: int | None = None
    currency: str | None = None
    stars: float | None = None
    starsSource: str | None = None
    guestRating: float | None = None
    bookingUrl: str | None = None
    googleHotelsUrl: str | None = None
    bookingComUrl: str | None = None
    sourceUrl: str | None = None
    summary: str | None = None
    searchedAt: str | None = None
    quoteStatus: str | None = None
    priceSource: str | None = None
    dataMode: str | None = None
    checkIn: str | None = None
    checkOut: str | None = None
    travelers: int | None = None


class AttractionPlace(BaseModel):
    id: str
    name: str
    summary: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    distanceKm: float | None = None
    wikiUrl: str | None = None
    mapUrl: str | None = None
    searchMapUrl: str | None = None
    is5A: bool = False
    region: str | None = None
    designationYear: str | None = None
    officialUrl: str | None = None
    searchedAt: str
    catalogUpdatedAt: str | None = None
    catalogTotal: int | None = None
    dataMode: str | None = None
    entityId: str | None = None
    geoStatus: str | None = None
    geoSource: str | None = None
    mapLinkKind: str | None = None
    coordinateRole: str | None = None
    wikipediaTitle: str | None = None
    wikipediaPageId: str | None = None
    wikidataId: str | None = None
    entityRelation: str | None = None
    mapTargetLabel: str | None = None
    mapTargetTitle: str | None = None
    coordinateSource: str | None = None
    usedNominatim: bool | None = None


class ItineraryDay(BaseModel):
    day: int
    date: str | None = None
    title: str
    morning: str
    afternoon: str
    evening: str
    notes: str | None = None
    morning_entity_id: str | None = None
    afternoon_entity_id: str | None = None
    evening_entity_id: str | None = None
    estimated_hours: float | None = None


class ItineraryPlan(BaseModel):
    destination: str
    summary: str
    days: list[ItineraryDay]
    weather: str | None = None
    searchedAt: str | None = None
    generatedAt: str | None = None
    sources: list[str] = Field(default_factory=list)
    note: str | None = None
    task_id: str | None = None
    itinerary_id: str | None = None
    source_result_set_ids: list[str] = Field(default_factory=list)
    selected_attraction_ids: list[str] = Field(default_factory=list)
    brief_version: str | None = None
    constraint_unsatisfied: bool | None = None
    quality_unsatisfied: bool | None = None
    quality: dict | None = None
    validation: dict | None = None
    planning_audit: dict | None = None
    dataMode: str | None = None


class ChatResponse(BaseModel):
    """Chat response body."""

    reply: str
    flights: list[FlightOption] | None = None
    resultSetId: str | None = None
    alertId: str | None = None
    alertStatus: str | None = None
    description_of_recommendation: str | None = None
    hotels: list[HotelStay] | None = None
    attractions: list[AttractionPlace] | None = None
    itinerary: ItineraryPlan | None = None
    intent: dict | None = None
    taskId: str | None = None
    briefVersion: str | None = None
    conversationId: str | None = None
    executionTrace: dict | None = None


class BookingUrlRequest(BaseModel):
    session_id: str
    result_set_id: str
    flight_id: str
    expected_price: float | None = None


class BookingUrlResponse(BaseModel):
    bookingUrl: str
    verified: bool = True
    currentPrice: float | None = None


class TestEmailRequest(BaseModel):
    to_email: str | None = None


class TestEmailResponse(BaseModel):
    status: str
    recipient: str


class AlertSummary(BaseModel):
    id: str
    session_id: str
    email: str
    status: str
    created_at: str
    expires_at: str
    notified_at: str | None = None
    last_error: str | None = None
    flight_query: dict
    flight_preference: dict
    metadata: dict


def _to_alert_summary(record) -> AlertSummary:
    return AlertSummary(
        id=record.id,
        session_id=record.session_id,
        email=record.email,
        status=record.status,
        created_at=record.created_at.isoformat(),
        expires_at=record.expires_at.isoformat(),
        notified_at=record.notified_at.isoformat() if record.notified_at else None,
        last_error=record.last_error,
        flight_query=dict(record.flight_query or {}),
        flight_preference=dict(record.flight_preference or {}),
        metadata=dict(record.metadata or {}),
    )


def _build_intent(result: dict) -> dict:
    return {
        "flight_query": result.get("flight_query"),
        "clarification": result.get("clarification"),
        "flight_preference": result.get("flight_preference"),
        "travel_intent": result.get("travel_intent"),
        "trip_brief": result.get("trip_brief"),
        "trip_clarification": result.get("trip_clarification"),
        "error_message": result.get("error_message"),
        "turn_decision": result.get("turn_decision"),
    }


def _completed_event(session_id: str, result: dict, response: ChatResponse) -> dict:
    _persist_assistant_turn(session_id, result, response)
    return {"type": "completed", "data": response}


def _build_route_info(query: dict) -> str:
    origin_str = query.get("from_airport", "Unknown Origin")
    destinations = query.get("to_airports", [])

    if not destinations:
        destination_str = "anywhere"
    elif len(destinations) > 2:
        destination_str = f"several destinations (including {destinations[0]}, {destinations[1]})"
    else:
        destination_str = " and ".join(destinations)

    departure_date = query.get("departure_date")
    return_date = query.get("return_date")
    trip_type = query.get("trip")

    date_info = f" on {departure_date}" if departure_date else ""
    if trip_type == "round_trip" and return_date:
        date_info += f" (returning {return_date})"

    return f"from {origin_str} to {destination_str}{date_info}"


def _live_travel_text(result: dict) -> str:
    """Short intro only; cards below carry the full itinerary and hotel details."""
    chinese = (result.get("trip_brief") or {}).get("language") == "zh"
    parts: list[str] = []
    itinerary = result.get("itinerary_plan") or {}
    hotels = [h for h in (result.get("hotel_choices") or []) if isinstance(h, dict)]
    attractions = [
        a
        for a in (result.get("attraction_choices") or [])
        if isinstance(a, dict)
        and not a.get("informational")
        and a.get("placeKind") != "search_outcome"
    ]
    info = [
        a
        for a in (result.get("attraction_choices") or [])
        if isinstance(a, dict)
        and (a.get("informational") or a.get("placeKind") == "search_outcome")
    ]
    if itinerary:
        parts.append(
            "下面是本轮行程建议（开放时间/票价请出行前确认）。"
            if chinese
            else "Below is this turn's itinerary suggestion — confirm hours/tickets before travel."
        )
    if hotels:
        parts.append(
            "住宿预算与预订入口见下方卡片（非实时核验报价）。"
            if chinese
            else "Stay budget and booking links are below (not verified live quotes)."
        )
    if attractions:
        parts.append(
            f"景点查询结果 {len(attractions)} 处，详见卡片。"
            if chinese
            else f"Attraction results: {len(attractions)} — see cards."
        )
    err = (result.get("error_message") or "").strip()
    # Prefer a single informational outcome summary; avoid duplicating it with card text.
    if err:
        parts.append(err)
    elif info:
        summary = (info[0].get("summary") or "").strip()
        if summary:
            parts.append(summary)
    return "\n\n".join(parts) if (err or info) else " ".join(parts)


def _finalize_reply(result: dict, fallback: str | None) -> str:
    """Grounded LLM synthesis over verified facts; falls back to template text."""
    from smartflight.services.response_synth import synthesize_grounded_reply

    return synthesize_grounded_reply(result, fallback=fallback)


def _scope_turn_results(result: dict) -> dict:
    """Legacy helper. The ReAct path already stores only this turn's tool output."""
    store = result.get("result_store") if isinstance(result.get("result_store"), dict) else None
    if store is not None and "this_turn" in store:
        return result
    scoped = dict(result)
    decision = scoped.get("turn_decision") if isinstance(scoped.get("turn_decision"), dict) else {}
    ops = business_ops(scoped)
    execution = turn_execution_intent(scoped)
    # When TurnDecision is absent (legacy/demo), keep existing payload.
    if not decision and not ops:
        return scoped

    if not execution.get("wants_hotels") and "hotel_search" not in ops:
        scoped["hotel_choices"] = None
    if not execution.get("wants_itinerary") and "plan_itinerary" not in ops:
        scoped["itinerary_plan"] = None
    attraction_ops = {
        "attractions_search",
        "rating_fact_check",
        "attraction_intro",
        "compare",
        "select_attractions",
    }
    if not execution.get("wants_attractions") and not (ops & attraction_ops):
        scoped["attraction_choices"] = None
    if not execution.get("wants_flights") and "flight_search" not in ops:
        scoped["flight_choices"] = None
    return scoped


def _with_live_travel(response: ChatResponse, result: dict) -> ChatResponse:
    result = _scope_turn_results(result)
    hotels = result.get("hotel_choices") or None
    raw_attractions = result.get("attraction_choices")
    # None = field omitted by older nodes; [] = intentional no cards this turn.
    attractions = raw_attractions if isinstance(raw_attractions, list) else None
    itinerary = result.get("itinerary_plan")
    if not hotels and not itinerary and not attractions:
        return response
    # Reply text is owned by grounded synthesis / discuss question — do not re-append
    # the same outcome summary (prevents duplicate fact-check / catalog blurbs).
    reply = response.reply or ""
    if not reply.strip():
        reply = _live_travel_text(result)
    itin_model = None
    if itinerary:
        # Drop nested validation blob / travel_estimates lists that are not in the schema.
        slim = {
            k: v
            for k, v in itinerary.items()
            if k
            in {
                "destination",
                "summary",
                "days",
                "weather",
                "searchedAt",
                "generatedAt",
                "sources",
                "note",
                "task_id",
                "itinerary_id",
                "source_result_set_ids",
                "selected_attraction_ids",
                "brief_version",
                "constraint_unsatisfied",
                "quality_unsatisfied",
                "quality",
                "validation",
                "planning_audit",
                "dataMode",
            }
        }
        days = []
        for day in slim.get("days") or []:
            days.append(
                {
                    k: day.get(k)
                    for k in (
                        "day",
                        "date",
                        "title",
                        "morning",
                        "afternoon",
                        "evening",
                        "notes",
                        "morning_entity_id",
                        "afternoon_entity_id",
                        "evening_entity_id",
                        "estimated_hours",
                    )
                    if k in day or k in {"day", "title", "morning", "afternoon", "evening"}
                }
            )
        slim["days"] = days
        itin_model = ItineraryPlan(**slim)
    return response.model_copy(
        update={
            "reply": reply,
            "hotels": [_hotel_payload(item) for item in hotels] if hotels else None,
            "attractions": (
                [AttractionPlace(**_attraction_payload(item)) for item in attractions]
                if attractions
                else None
            ),
            "itinerary": itin_model,
            "taskId": result.get("trip_task_id") or (itinerary or {}).get("task_id"),
            "briefVersion": result.get("trip_brief_version") or (itinerary or {}).get("brief_version"),
        }
    )


def _hotel_payload(item: dict) -> HotelStay:
    allowed = {
        "id",
        "name",
        "area",
        "pricePerNight",
        "priceLow",
        "priceHigh",
        "stayTotalLow",
        "stayTotalHigh",
        "nights",
        "rooms",
        "currency",
        "stars",
        "starsSource",
        "guestRating",
        "bookingUrl",
        "googleHotelsUrl",
        "bookingComUrl",
        "sourceUrl",
        "summary",
        "searchedAt",
        "quoteStatus",
        "priceSource",
        "dataMode",
        "checkIn",
        "checkOut",
        "travelers",
    }
    payload = {k: item.get(k) for k in allowed if k in item or k in {"id", "name"}}
    # Required display fields: never pass explicit nulls that break response validation.
    if not payload.get("bookingUrl"):
        payload["bookingUrl"] = (
            item.get("googleHotelsUrl")
            or item.get("bookingComUrl")
            or item.get("sourceUrl")
            or ""
        )
    if not payload.get("searchedAt"):
        from datetime import datetime, timezone

        payload["searchedAt"] = datetime.now(timezone.utc).isoformat()
    return HotelStay(**payload)


def _attraction_payload(item: dict) -> dict:
    allowed = {
        "id",
        "name",
        "summary",
        "latitude",
        "longitude",
        "distanceKm",
        "wikiUrl",
        "mapUrl",
        "searchMapUrl",
        "is5A",
        "region",
        "designationYear",
        "officialUrl",
        "searchedAt",
        "catalogUpdatedAt",
        "catalogTotal",
        "dataMode",
        "entityId",
        "geoStatus",
        "geoSource",
        "mapLinkKind",
        "coordinateRole",
        "wikipediaTitle",
        "wikipediaPageId",
        "wikidataId",
        "entityRelation",
        "mapTargetLabel",
        "mapTargetTitle",
        "coordinateSource",
        "usedNominatim",
    }
    return {k: item.get(k) for k in allowed if k in item or k in {"id", "name", "searchedAt"}}


def _new_progress_id(session_id: str) -> str:
    return f"{session_id}:stream:{uuid4()}"


def _fallback_alert_request_from_message(message: str) -> dict:
    normalized = (message or "").lower()
    email_match = EMAIL_PATTERN.search(message or "")
    email = email_match.group(0).strip() if email_match else ""
    if any(hint in normalized for hint in CANCEL_ALERT_HINTS):
        return {"intent": "cancel", "enabled": False, "email": email}
    enabled = bool(email) and any(hint in normalized for hint in ALERT_HINTS)
    return {"intent": "create" if enabled else "none", "enabled": enabled, "email": email}


def _assistant_reply(result: dict) -> str:
    for message in reversed(result.get("messages") or []):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        if message.get("tool_calls"):
            continue
        text = message.get("content")
        if isinstance(text, str) and text.strip():
            return text.strip()
    return result.get("error_message") or ""


def _iter_react_events(result: dict, session_id: str, intent: dict, query: dict):
    """Render only this turn's tool payloads. No historical card scoping."""
    this_turn = (result.get("result_store") or {}).get("this_turn") or {}
    reply = _assistant_reply(result) or "Done."
    flights = this_turn.get("flights") if "flights" in this_turn else None
    hotels = this_turn.get("hotels") if "hotels" in this_turn else None
    attractions = this_turn.get("attractions") if "attractions" in this_turn else None
    itinerary = this_turn.get("itinerary") if "itinerary" in this_turn else None
    result_set_id = None
    flight_query = this_turn.get("flight_query") or query or {}
    if flights:
        result_set_id = str(uuid4())
        store_result_set(session_id, result_set_id, flight_query, flight_choices=flights)
    display = dict(result)
    display["flight_choices"] = flights
    display["hotel_choices"] = hotels
    display["attraction_choices"] = attractions
    display["itinerary_plan"] = itinerary
    response = ChatResponse(
        reply=reply,
        flights=_flight_options(flights, flight_query) if flights else None,
        resultSetId=result_set_id,
        alertId=None,
        alertStatus=None,
        description_of_recommendation=None,
        intent=intent,
    )
    yield _completed_event(session_id, display, _with_live_travel(response, display))


def _flight_options(flights: list, query: dict):
    options = []
    for index, choice in enumerate(flights, start=1):
        if not isinstance(choice, dict):
            continue
        try:
            options.append(FlightOption(**format_graph_flight(choice, index)))
        except Exception:
            logger.info("Skipped a flight card that did not match the response schema", exc_info=True)
    return options or None


def _iter_response_events(
    result: dict,
    message: str,
    session_id: str,
    progress_id: str | None = None,
) -> Iterator[dict]:
    intent = _build_intent(result)
    alert_request = result.get("alert_request") or {}
    alert_source = "llm" if alert_request else "regex_fallback"
    if not alert_request:
        alert_request = _fallback_alert_request_from_message(message)

    intent["alert_detection"] = {
        "source": alert_source,
        "intent": alert_request.get("intent"),
        "enabled": bool(alert_request.get("enabled")),
        "email": (alert_request.get("email") or "").strip() or None,
    }

    logger.info(
        "alert_detection source=%s intent=%s enabled=%s email_present=%s",
        alert_source,
        alert_request.get("intent"),
        bool(alert_request.get("enabled")),
        bool((alert_request.get("email") or "").strip()),
    )

    alert_email = (alert_request.get("email") or "").strip()
    alert_enabled = bool(alert_request.get("enabled"))
    alert_intent = str(alert_request.get("intent") or "").strip().lower()
    query_from_result = intent.get("flight_query") or {}
    clarification = intent.get("clarification") or {}

    def _create_alert_from_available_query() -> tuple[str | None, str | None]:
        if not alert_enabled or not alert_email:
            return None, None

        alert_query = query_from_result
        alert_preference = intent.get("flight_preference") or {}
        if not alert_query:
            latest_intent = get_latest_intent(session_id) or {}
            alert_query = latest_intent.get("flight_query") or {}
            alert_preference = latest_intent.get("flight_preference") or alert_preference

        if not alert_query:
            return None, None

        alert_record = create_alert(
            session_id=session_id,
            email=alert_email,
            flight_query=alert_query,
            flight_preference=alert_preference,
            metadata={"source": "chat"},
        )
        return alert_record.id, alert_record.status

    def _cancel_alerts_if_requested() -> tuple[str | None, str | None]:
        if alert_intent != "cancel":
            return None, None
        cancelled = cancel_active_alerts(session_id=session_id, email=alert_email or None)
        if cancelled:
            return f"Okay, I cancelled {cancelled} active alert(s).", "cancelled"
        return "There were no active alerts to cancel.", "cancelled"

    store = result.get("result_store") if isinstance(result.get("result_store"), dict) else None
    if store is not None and "this_turn" in store:
        yield from _iter_react_events(result, session_id, intent, query_from_result)
        return

    cancel_reply, cancel_status = _cancel_alerts_if_requested()
    if cancel_reply:
        yield _completed_event(
            session_id,
            result,
            ChatResponse(
                reply=cancel_reply,
                flights=None,
                resultSetId=None,
                alertId=None,
                alertStatus=cancel_status,
                description_of_recommendation=None,
                intent=intent,
            ),
        )
        return

    result = _scope_turn_results(result)
    trip_clarification = result.get("trip_clarification") or {}
    travel_intent = result.get("travel_intent") if isinstance(result.get("travel_intent"), dict) else {}
    execution = turn_execution_intent(result)
    ops = business_ops(result)
    # Prefer THIS-turn execution flags; fall back to sticky intent only when no TurnDecision.
    if result.get("turn_decision") or ops:
        wants_flights = bool(execution.get("wants_flights") or "flight_search" in ops)
        wants_itinerary = bool(execution.get("wants_itinerary") or "plan_itinerary" in ops)
        wants_hotels = bool(execution.get("wants_hotels") or "hotel_search" in ops)
    elif travel_intent:
        wants_flights = bool(travel_intent.get("wants_flights"))
        wants_itinerary = bool(travel_intent.get("wants_itinerary"))
        wants_hotels = bool(travel_intent.get("wants_hotels"))
    else:
        wants_flights = True
        wants_itinerary = False
        wants_hotels = False
    trip_live = bool(
        result.get("hotel_choices")
        or result.get("itinerary_plan")
        or result.get("attraction_choices")
    )
    trip_ready = trip_clarification.get("action") in {"plan", "hold"} and (wants_itinerary or wants_hotels)

    if trip_clarification.get("action") == "discuss":
        draft = trip_clarification.get("question") or result.get("error_message") or (
            "Could you share a bit more about the trip?"
        )
        reply = _finalize_reply(result, draft)
        response = ChatResponse(
            reply=reply,
            flights=None,
            resultSetId=None,
            alertId=None,
            alertStatus=None,
            description_of_recommendation=None,
            intent=intent,
        )
        # Fact-check / catalog discuss turns still attach cards when present.
        if result.get("attraction_choices") or result.get("itinerary_plan") or result.get("hotel_choices"):
            response = _with_live_travel(response, result)
            # Avoid appending the same error/outcome text again after synthesis.
            if response.reply and draft and draft in (response.reply or "") and result.get("error_message"):
                # _with_live_travel may re-append; strip duplicate trailing error.
                live = _live_travel_text(result)
                if live and response.reply.endswith(live) and draft in live:
                    response = response.model_copy(update={"reply": reply})
        yield _completed_event(session_id, result, response)
        return

    if not wants_flights:
        draft = _live_travel_text(result)
        if not draft:
            chinese = (result.get("trip_brief") or {}).get("language") == "zh"
            if result.get("error_message"):
                draft = result.get("error_message")
            elif trip_clarification.get("question"):
                draft = trip_clarification.get("question")
            elif trip_clarification.get("action") == "hold":
                draft = (
                    "当前行程需求未改动。若要继续查景点/5A名录，请直接说明查询范围；"
                    "若要重查酒店或重建行程，请明确说一声。"
                    if chinese
                    else (
                        "The confirmed trip brief is unchanged. Ask to look up attractions/5A listings, "
                        "or ask me to search hotels / rebuild the itinerary for live prices and hours."
                    )
                )
            else:
                draft = (
                    "本轮没有新的可展示结果。可以换个查询范围，或说明要重建行程/重查酒店。"
                    if chinese
                    else (
                        "No new displayable results this turn. Try a different lookup scope, "
                        "or ask to rebuild the itinerary / search hotels."
                    )
                )
        reply = _finalize_reply(result, draft)
        yield _completed_event(
            session_id,
            result,
            _with_live_travel(
                ChatResponse(
                    reply=reply,
                    flights=None,
                    resultSetId=None,
                    alertId=None,
                    alertStatus=None,
                    description_of_recommendation=None,
                    intent=intent,
                ),
                result,
            ),
        )
        return

    if intent.get("error_message"):
        alert_id, alert_status = _create_alert_from_available_query()
        reply = intent["error_message"]
        if alert_id:
            reply = (
                "No matching flights right now. "
                f"I will notify {alert_email} when any matching flight appears."
            )
        response = ChatResponse(
            reply=reply,
            flights=None,
            resultSetId=None,
            alertId=alert_id,
            alertStatus=alert_status,
            description_of_recommendation=None,
            intent=intent,
        )
        if trip_ready and trip_live:
            response = _with_live_travel(response, result)
        yield _completed_event(session_id, result, response)
        return

    # Ask for missing flight fields, but still show hotel/itinerary if those are ready.
    if wants_flights and clarification and not clarification.get("can_search", True):
        reply = clarification.get("question") or "Could you share a bit more detail about the trip?"
        if trip_ready and trip_live:
            trip_text = _live_travel_text(result)
            if trip_text:
                reply = f"{reply}\n\n{trip_text}"
        response = ChatResponse(
            reply=reply,
            flights=None,
            resultSetId=None,
            alertId=None,
            alertStatus=None,
            description_of_recommendation=None,
            intent=intent,
        )
        if trip_ready and trip_live:
            response = _with_live_travel(response, result)
        yield _completed_event(session_id, result, response)
        return

    yield {
        "type": "progress",
        "stage": "preparing_results",
        "message": "Preparing results for display...",
    }

    query = query_from_result
    preference = intent.get("flight_preference") or {}
    if query:
        remember_latest_intent(session_id, query, preference)
    route_info = _build_route_info(query)
    use_demo = is_demo_trigger(message)
    graph_flights = result.get("flight_choices") or []
    result_set_id = str(uuid4())
    alert_id: str | None = None
    alert_status: str | None = None

    if graph_flights:
        store_result_set(
            session_id,
            result_set_id,
            query,
            flight_choices=graph_flights,
        )
        live_quotes = [
            c
            for c in graph_flights
            if isinstance(c, dict)
            and c.get("quoteStatus") in {"live_quote", "quoted"}
            and c.get("dataMode") == "live_flight_quote"
        ]
        hist = [
            c
            for c in graph_flights
            if isinstance(c, dict) and c.get("quoteStatus") == "historical_reference"
        ]
        if live_quotes:
            incompatible = sum(
                1 for c in live_quotes if c.get("itineraryCompatibility") == "incompatible"
            )
            reply = (
                f"找到 {len(live_quotes)} 个本轮核实航班报价 {route_info}。"
                + (f"其中 {incompatible} 个与当前行程日期不完全兼容，已标注。" if incompatible else "")
                + "价格为每人报价，请以预订页最终确认为准。"
                if (result.get("trip_brief") or {}).get("language") == "zh"
                else (
                    f"Found {len(live_quotes)} verified live flight quote(s) {route_info}."
                    + (
                        f" {incompatible} may not fit the planned itinerary dates."
                        if incompatible
                        else ""
                    )
                    + " Prices are per person; confirm on the booking site."
                )
            )
        elif hist:
            reply = (
                f"暂无本轮实时航班报价 {route_info}。已展示可追溯历史参考价与 Google Flights 入口；"
                "搜索入口不计入真实航班结果。"
                if (result.get("trip_brief") or {}).get("language") == "zh"
                else (
                    f"No live flight quotes {route_info}. Showing verified historical reference "
                    "and a Google Flights entry — entries are not counted as live results."
                )
            )
        else:
            reply = (
                f"暂无可靠机票报价 {route_info}。已提供 Google Flights 查询入口；"
                "不会用估算数字填补。"
                if (result.get("trip_brief") or {}).get("language") == "zh"
                else (
                    f"No reliable airfare {route_info}. Google Flights entry provided — "
                    "no invented price figures."
                )
            )
        flight_options = [
            FlightOption(**format_graph_flight(choice, idx))
            for idx, choice in enumerate(graph_flights, start=1)
        ]
    else:
        live_error = result.get("error_message")
        demo_flights = get_flights(intent, use_demo=use_demo) if use_demo else []
        if demo_flights:
            store_result_set(
                session_id,
                result_set_id,
                query,
                demo_flights=demo_flights,
            )
            reply = (
                f"Demo mode: showing {len(demo_flights)} sample option(s) {route_info}. "
                "These are not live fares."
            )
            flight_options = [FlightOption(**format_demo_flight(flight)) for flight in demo_flights]
        else:
            reply = live_error or "No matching live flights were found for your request."
            flight_options = None
            result_set_id = None

            alert_id, alert_status = _create_alert_from_available_query()
            if alert_id:
                reply = (
                    "No matching flights right now. "
                    f"I will notify {alert_email} when any matching flight appears."
                )

    yield {
        "type": "progress",
        "stage": "writing_recommendation",
        "message": "Generating recommendation summary...",
    }

    description_of_recommendation = None
    if not is_progress_cancelled(progress_id):
        live_count = len(
            [
                c
                for c in (graph_flights or [])
                if isinstance(c, dict)
                and c.get("quoteStatus") in {"live_quote", "quoted"}
                and c.get("dataMode") == "live_flight_quote"
            ]
        )
        description_of_recommendation = rephrase_recommendation_as_assistant(
            query.get("description_of_recommendation"),
            flight_query=query,
            flight_count=live_count,
        )

    response = ChatResponse(
        reply=reply,
        flights=flight_options,
        resultSetId=result_set_id,
        alertId=alert_id,
        alertStatus=alert_status,
        description_of_recommendation=description_of_recommendation,
        intent=intent,
    )
    if trip_clarification.get("action") == "plan":
        response = _with_live_travel(response, result)
    yield _completed_event(session_id, result, response)


def _resolve_conversation_binding(user_context: dict, session_id: str) -> dict | None:
    """Bind chat to a conversation row. Application-layer isolation only (not auth)."""
    from smartflight.services import app_store

    conversation_id = user_context.get("conversationId")
    profile_id = user_context.get("userId") or "guest"
    if conversation_id:
        conversation = app_store.get_conversation(str(conversation_id))
        if conversation is None or conversation.get("archivedAt"):
            raise HTTPException(status_code=404, detail="会话不存在")
        if conversation.get("threadId") != session_id:
            raise HTTPException(status_code=403, detail="会话与 thread 不匹配")
        # Soft ownership check: reject cross-profile access when both are known non-guest.
        owner = conversation.get("profileId")
        if owner and profile_id and owner != "guest" and profile_id != "guest" and owner != profile_id:
            raise HTTPException(status_code=403, detail="无权访问该会话")
        return conversation
    existing = app_store.get_conversation_by_thread(session_id)
    if existing:
        return existing
    return app_store.create_conversation(profile_id or "guest", thread_id=session_id)


def _run_chat_request_sync(
    message: str,
    user_context: dict,
    session_id: str,
    progress_id: str | None = None,
    on_event=None,
) -> ChatResponse:
    from smartflight.services import app_store, trace as trace_svc

    start = perf_counter()
    conversation = _resolve_conversation_binding(user_context, session_id)
    conversation_id = (conversation or {}).get("id")
    logger.info(
        "Chat pipeline started",
        extra={
            "session_id": session_id,
            "progress_id": progress_id,
            "message_length": len(message),
            "conversation_id": conversation_id,
        },
    )
    # Respect attachPreferences: empty/missing preferences means do not seed archive.
    if user_context.get("attachPreferences") is False:
        user_context = dict(user_context)
        user_context["preferences"] = {}
    trace_svc.start_turn(conversation_id=conversation_id, thread_id=session_id)
    status = "success"
    try:
        result = run_flight_search(message, user_context, session_id, progress_id=progress_id)
        response: ChatResponse | None = None
        for event in _iter_response_events(result, message, session_id, progress_id):
            if on_event is not None:
                on_event(event)
            if event["type"] == "completed":
                response = event["data"]

        if response is None:
            raise RuntimeError("Chat pipeline completed without a response.")
        if result.get("error_message"):
            status = "failed"
    except Exception:
        status = "failed"
        trace_svc.finish_turn(status="failed")
        raise

    summary = trace_svc.finish_turn(status=status) or {}
    if conversation_id:
        title = None
        if not (conversation or {}).get("title"):
            title = (message or "").strip().replace("\n", " ")[:40]
        app_store.touch_conversation(conversation_id, title=title)
    response = response.model_copy(
        update={
            "conversationId": conversation_id,
            "executionTrace": summary,
        }
    )
    # Re-emit completed payload with trace for streaming clients.
    if on_event is not None:
        on_event({"type": "completed", "data": response})

    elapsed_ms = (perf_counter() - start) * 1000
    logger.info(
        "Chat pipeline completed",
        extra={
            "session_id": session_id,
            "progress_id": progress_id,
            "flights_count": len(response.flights or []),
            "result_set_id": response.resultSetId,
            "elapsed_ms": round(elapsed_ms, 1),
            "conversation_id": conversation_id,
        },
    )
    return response


def _serialize_stream_event(event: dict) -> str:
    payload = dict(event)
    if payload.get("type") == "completed" and hasattr(payload.get("data"), "model_dump"):
        payload["data"] = payload["data"].model_dump()
    return f"data: {json.dumps(payload)}\n\n"


async def _stream_chat_request(
    http_request: Request,
    chat_request: ChatRequest,
    request_context: dict[str, str],
):
    user_context = chat_request.context.model_dump() if chat_request.context else {}
    if chat_request.conversation_id and not user_context.get("conversationId"):
        user_context["conversationId"] = chat_request.conversation_id
    progress_id = _new_progress_id(chat_request.session_id)
    set_request_context(
        request_id=request_context.get("request_id"),
        session_id=chat_request.session_id,
        progress_id=progress_id,
    )
    progress_queue = register_progress_queue(progress_id)

    try:
        def on_event(event: dict) -> None:
            if event["type"] == "completed":
                emit_completed(progress_id, event["data"].model_dump())
            else:
                emit_progress(
                    progress_id,
                    event["stage"],
                    event["message"],
                )

        def run_worker() -> None:
            try:
                logger.info(
                    "Streaming chat request received",
                    extra={
                        "session_id": chat_request.session_id,
                        "progress_id": progress_id,
                        "message_length": len(chat_request.message),
                    },
                )
                emit_progress(
                    progress_id,
                    "starting_pipeline",
                    "Starting the flight request pipeline...",
                )
                _run_chat_request_sync(
                    chat_request.message,
                    user_context,
                    chat_request.session_id,
                    progress_id,
                    on_event,
                )
            except ProgressCancelledError:
                logger.info(
                    "Streaming chat request cancelled",
                    extra={
                        "session_id": chat_request.session_id,
                        "progress_id": progress_id,
                    },
                )
                return
            except Exception as exc:
                logger.exception(
                    "Streaming chat request failed",
                    extra={
                        "session_id": chat_request.session_id,
                        "progress_id": progress_id,
                    },
                )
                emit_error(progress_id, str(exc))

        worker_context = copy_request_context()
        worker = Thread(target=lambda: worker_context.run(run_worker), daemon=True)
        worker.start()

        while worker.is_alive() or not progress_queue.empty():
            if await http_request.is_disconnected():
                logger.info(
                    "Streaming client disconnected",
                    extra={
                        "session_id": chat_request.session_id,
                        "progress_id": progress_id,
                    },
                )
                cancel_progress(progress_id)
                break

            try:
                event = await wait_for(
                    run_in_threadpool(progress_queue.get, True, 0.5),
                    timeout=1.0,
                )
            except (Empty, AsyncTimeoutError):
                continue
            yield _serialize_stream_event(event)
    finally:
        cancel_progress(progress_id)
        unregister_progress_queue(progress_id)


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process user message, run the flight agent pipeline, and return matching flights.
    """
    try:
        user_context = request.context.model_dump() if request.context else {}
        if request.conversation_id and not user_context.get("conversationId"):
            user_context["conversationId"] = request.conversation_id
        set_request_context(session_id=request.session_id)
        logger.info(
            "Chat request received",
            extra={
                "session_id": request.session_id,
                "message_length": len(request.message),
            },
        )
        return await run_in_threadpool(
            _run_chat_request_sync,
            request.message,
            user_context,
            request.session_id,
            None,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(
            "Chat request failed",
            extra={"session_id": request.session_id},
        )
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/booking-url", response_model=BookingUrlResponse)
async def booking_url(request: BookingUrlRequest):
    set_request_context(session_id=request.session_id)
    start = perf_counter()
    logger.info(
        "Booking URL request received",
        extra={
            "session_id": request.session_id,
            "result_set_id": request.result_set_id,
            "flight_id": request.flight_id,
        },
    )
    try:
        booking_payload = await run_in_threadpool(
            resolve_booking_url,
            request.session_id,
            request.result_set_id,
            request.flight_id,
            request.expected_price,
        )
    except HTTPException as exc:
        logger.warning(
            "Booking URL request failed",
            extra={
                "session_id": request.session_id,
                "result_set_id": request.result_set_id,
                "flight_id": request.flight_id,
                "status_code": exc.status_code,
                "elapsed_ms": round((perf_counter() - start) * 1000, 1),
            },
        )
        raise

    logger.info(
        "Booking URL request completed",
        extra={
            "session_id": request.session_id,
            "result_set_id": request.result_set_id,
            "flight_id": request.flight_id,
            "elapsed_ms": round((perf_counter() - start) * 1000, 1),
        },
    )
    return BookingUrlResponse(**booking_payload)


@router.post("/email/test", response_model=TestEmailResponse)
async def test_email(
    request: TestEmailRequest,
    to_email: str | None = Query(default=None),
):
    if not settings.ENABLE_EMAIL_TEST_ENDPOINT:
        raise HTTPException(status_code=404, detail="Email test endpoint is disabled.")

    recipient = (to_email or request.to_email or settings.SMTP_FROM_EMAIL or "").strip()
    if not recipient:
        raise HTTPException(status_code=400, detail="No recipient provided. Set query to_email, body to_email, or SMTP_FROM_EMAIL.")

    try:
        await run_in_threadpool(send_test_email, recipient)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to send test email: {exc}")

    return TestEmailResponse(status="sent", recipient=recipient)


@router.get("/alerts", response_model=list[AlertSummary])
async def alerts(session_id: str = Query(..., min_length=1)):
    records = await run_in_threadpool(list_alerts, session_id)
    return [_to_alert_summary(record) for record in records]


@router.get("/alerts/{alert_id}", response_model=AlertSummary)
async def alert_detail(alert_id: str):
    record = await run_in_threadpool(get_alert, alert_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    return _to_alert_summary(record)


@router.post("/chat/stream")
async def chat_stream(request: Request, payload: ChatRequest):
    """
    Stream real backend progress updates and the final chat response.
    """
    return StreamingResponse(
        _stream_chat_request(request, payload, get_request_context()),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
