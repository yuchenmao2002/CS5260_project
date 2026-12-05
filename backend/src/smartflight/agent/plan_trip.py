"""Search hotels and build an itinerary from this turn's live results."""

from __future__ import annotations

import logging

from smartflight.agent.state import AgentState
from smartflight.services.hotel_search import search_hotels
from smartflight.services.itinerary_plan import build_itinerary
from smartflight.services.progress import emit_progress, raise_if_progress_cancelled

logger = logging.getLogger(__name__)


def plan_trip_node(state: AgentState) -> dict:
    """Plan from a fresh search. Previous hotel and itinerary results are ignored."""
    raise_if_progress_cancelled(state.get("progress_id"))
    intent = state.get("travel_intent") or {}
    brief = dict(state.get("trip_brief") or {})
    updates: dict = {}

    if intent.get("wants_hotels"):
        emit_progress(
            state.get("progress_id"),
            "searching_hotels",
            "Searching live hotel availability and prices...",
        )
        raise_if_progress_cancelled(state.get("progress_id"))
        updates["hotel_choices"] = search_hotels(brief)
        logger.info(
            "Live hotel search completed",
            extra={"hotel_count": len(updates["hotel_choices"])},
        )

    if intent.get("wants_itinerary"):
        emit_progress(
            state.get("progress_id"),
            "planning_itinerary",
            "Searching live weather, opening hours, and events...",
        )
        raise_if_progress_cancelled(state.get("progress_id"))
        updates["itinerary_plan"] = build_itinerary(brief)
        logger.info(
            "Live itinerary search completed",
            extra={"day_count": len((updates["itinerary_plan"] or {}).get("days") or [])},
        )

    return updates
