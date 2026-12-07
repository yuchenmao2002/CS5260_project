"""Independent hotel search node — fans out in parallel with flights / itinerary."""

from __future__ import annotations

import logging

from smartflight.agent.state import AgentState
from smartflight.services.hotel_search import search_hotels
from smartflight.services.progress import emit_progress, raise_if_progress_cancelled
from smartflight.services.retry_ops import retry_offer_zh, run_with_visible_retries
from smartflight.services.trip_context import sync_trip_dates

logger = logging.getLogger(__name__)


def search_hotels_node(state: AgentState) -> dict:
    """Fetch hotel quote / booking links without blocking flights or itinerary."""
    raise_if_progress_cancelled(state.get("progress_id"))
    intent = dict(state.get("travel_intent") or {})
    brief = dict(state.get("trip_brief") or {})
    sync_trip_dates(brief)
    progress_id = state.get("progress_id")

    retry_kinds = set((brief.get("pending_retry") or {}).get("kinds") or [])
    force_hotels = "hotels" in retry_kinds or not retry_kinds
    if not intent.get("wants_hotels") and "hotel_search" not in (
        set((state.get("turn_decision") or {}).get("business_ops") or [])
        if isinstance(state.get("turn_decision"), dict)
        else set()
    ):
        return {}
    if not force_hotels:
        return {}

    # Province labels (四川) are too broad for hotel quotes; prefer itinerary hub city.
    from smartflight.services.trip_flight_bridge import flight_destination_city

    hub_city = flight_destination_city(brief, state)
    if hub_city and hub_city != brief.get("destination"):
        brief = {**brief, "destination": hub_city, "destination_label": hub_city}

    emit_progress(
        progress_id,
        "searching_hotels",
        "Searching hotel quotes / booking links...",
    )
    raise_if_progress_cancelled(progress_id)

    def _hotels():
        rows = search_hotels(brief)
        if rows is None:
            raise RuntimeError("hotel search returned nothing")
        return rows

    hotels, hotel_err, _ = run_with_visible_retries(
        _hotels,
        progress_id=progress_id,
        stage="searching_hotels",
        label="酒店查询",
    )
    updates: dict = {"trip_brief": brief}
    if hotel_err is not None:
        pending = dict(brief.get("pending_retry") or {})
        kinds = list(pending.get("kinds") or [])
        if "hotels" not in kinds:
            kinds.append("hotels")
        pending["kinds"] = kinds
        brief["pending_retry"] = pending
        updates["trip_brief"] = brief
        updates["hotel_choices"] = []
        updates["error_message"] = retry_offer_zh("hotels")
        return updates

    updates["hotel_choices"] = hotels or []
    logger.info(
        "Parallel hotel search completed",
        extra={"hotel_count": len(updates["hotel_choices"])},
    )
    # Clear hotels from pending_retry when this kind succeeded.
    if brief.get("pending_retry"):
        pending = dict(brief["pending_retry"])
        kinds = [k for k in (pending.get("kinds") or []) if k != "hotels"]
        brief["pending_retry"] = {"kinds": kinds} if kinds else None
        updates["trip_brief"] = brief
    return updates
