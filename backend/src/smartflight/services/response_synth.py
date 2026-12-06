"""Grounded natural-language reply synthesis — facts stay in structured cards."""

from __future__ import annotations

import json
import logging
from typing import Any

from smartflight.config import settings
from smartflight.services.llm import chat_model, get_llm_client

logger = logging.getLogger(__name__)


def synthesize_grounded_reply(result: dict, *, fallback: str | None = None) -> str:
    """Produce a short user-facing reply from TurnDecision + verified tool facts.

    Never invents flights, hotels, prices, coordinates, or links — those stay on cards.
    Falls back to the provided template text when LLM is unavailable.
    """
    fallback_text = (fallback or "").strip()
    if not settings.llm_enabled:
        return fallback_text

    decision = result.get("turn_decision") if isinstance(result.get("turn_decision"), dict) else {}
    brief = result.get("trip_brief") if isinstance(result.get("trip_brief"), dict) else {}
    intent = result.get("travel_intent") if isinstance(result.get("travel_intent"), dict) else {}
    chinese = (brief.get("language") or decision.get("language") or "zh") == "zh"

    attrs = [
        a
        for a in (result.get("attraction_choices") or [])
        if isinstance(a, dict)
        and not a.get("informational")
        and a.get("placeKind") != "search_outcome"
    ]
    info_cards = [
        a
        for a in (result.get("attraction_choices") or [])
        if isinstance(a, dict)
        and (a.get("informational") or a.get("placeKind") == "search_outcome")
    ]
    hotels = [h for h in (result.get("hotel_choices") or []) if isinstance(h, dict)]
    quoted_hotels = [h for h in hotels if h.get("quoteStatus") == "quoted"]
    budget_hotels = [
        h
        for h in hotels
        if h.get("dataMode") in {"hotel_budget_estimate", "hotel_reference", "budget_estimate"}
        or h.get("quoteStatus") == "estimated"
    ]
    flights = [f for f in (result.get("flight_choices") or []) if isinstance(f, dict)]
    live_flights = [
        f
        for f in flights
        if f.get("quoteStatus") == "quoted" and f.get("dataMode") == "live_flight_quote"
    ]
    budget_flights = [
        f
        for f in flights
        if f.get("dataMode")
        in {"flight_budget_estimate", "flight_search_entry", "flight_page_reference"}
        or f.get("quoteStatus") in {"estimated", "search_entry"}
    ]
    itin = result.get("itinerary_plan") if isinstance(result.get("itinerary_plan"), dict) else {}
    days = itin.get("days") or []

    facts: dict[str, Any] = {
        "user_input": result.get("user_input"),
        "turn_decision": {
            "act": decision.get("act"),
            "task_relation": decision.get("task_relation"),
            "business_ops": decision.get("business_ops"),
            "notes": decision.get("notes"),
        },
        "travel_intent": {
            k: intent.get(k)
            for k in ("wants_flights", "wants_hotels", "wants_itinerary", "wants_attractions")
        },
        "brief": {
            "destination": brief.get("destination"),
            "departure_city": brief.get("departure_city"),
            "days": brief.get("days"),
            "nights": brief.get("nights"),
            "start_date": brief.get("start_date"),
            "end_date": brief.get("end_date"),
        },
        "clarification_question": (result.get("trip_clarification") or {}).get("question"),
        "error_message": result.get("error_message"),
        "attractions_matched": [
            {"name": a.get("name"), "is5A": a.get("is5A")} for a in attrs[:8]
        ],
        "attraction_match_count": len(attrs),
        "informational_outcomes": [
            {
                "kind": (a.get("searchOutcome") or {}).get("kind"),
                "summary": (a.get("summary") or "")[:240],
            }
            for a in info_cards[:3]
        ],
        "hotels_live_quoted": len(quoted_hotels),
        "hotels_budget_estimate": len(budget_hotels),
        "hotel_names": [h.get("name") for h in (quoted_hotels or budget_hotels)[:5]],
        "hotel_price_source": (budget_hotels[0].get("priceSource") if budget_hotels else None),
        "flights_live_quoted": len(live_flights),
        "flights_budget_or_search_entry": len(budget_flights),
        "flights_count_live_only": len(live_flights),
        "itinerary_days": len(days),
        "itinerary_summary": (itin.get("summary") or "")[:240],
        "itinerary_data_mode": itin.get("dataMode"),
        "itinerary_quality": itin.get("quality"),
        "constraint_unsatisfied": itin.get("constraint_unsatisfied"),
    }

    system = (
        "You write the FINAL short assistant reply for SmartFlight.\n"
        "Use ONLY the provided verified facts JSON. Do not invent flights, hotels, prices, "
        "coordinates, links, ratings, or attraction counts.\n"
        "Rules:\n"
        "- Speak the user's language (zh or en from facts).\n"
        "- Be concise (2–5 sentences). No bullet dump of algorithm/validator internals.\n"
        "- Do not repeat the same fact-check sentence multiple times.\n"
        "- Informational / search_outcome cards are explanations, NOT new 5A matches — "
        "never say you found N new 5A sites because of them.\n"
        "- flights_live_quoted is the ONLY count of real flights. Search entries / budget "
        "estimates are NOT real flight results — never say you found a round-trip fare "
        "from them.\n"
        "- Distinguish LLM itinerary suggestions, budget estimates, and live quotes.\n"
        "- When structured cards will show details, only introduce them briefly.\n"
        "- If clarification_question is the main action, ask it cleanly once.\n"
        "- Never paste English truncated dictionary fragments or technical logs.\n"
    )
    try:
        client = get_llm_client()
        response = client.chat.completions.create(
            model=chat_model(),
            messages=[
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": (
                        "Verified facts:\n"
                        + json.dumps(facts, ensure_ascii=False)[:6000]
                        + "\n\nDraft a natural reply."
                    ),
                },
            ],
            temperature=0.3,
        )
        text = (response.choices[0].message.content or "").strip()
        if text:
            return text[:2000]
    except Exception:
        logger.warning("Grounded reply synthesis failed", exc_info=True)

    return fallback_text or (
        "本轮结果已更新，请查看下方卡片。"
        if chinese
        else "Results for this turn are ready — see the cards below."
    )
