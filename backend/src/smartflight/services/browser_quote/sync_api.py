"""Sync wrappers for LangGraph / sync call sites."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from smartflight.services.browser_quote.models import QuoteFetchResult
from smartflight.services.browser_quote.service import (
    BrowserQuoteService,
    get_shared_service,
    shutdown_shared_service,
)
from smartflight.services.quote_store import save_flight_quote, save_hotel_quote

logger = logging.getLogger(__name__)


def _run(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        # Nested event loop (e.g. already async): run in a fresh thread loop.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(coro)).result()
    return asyncio.run(coro)


def fetch_hotels_sync(**kwargs) -> dict[str, Any]:
    async def _go():
        svc = await get_shared_service()
        result = await svc.fetch_hotels(**kwargs)
        return result.to_dict()

    return _run(_go())


def fetch_flights_sync(**kwargs) -> dict[str, Any]:
    async def _go():
        svc = await get_shared_service()
        result = await svc.fetch_flights(**kwargs)
        return result.to_dict()

    return _run(_go())


def shutdown_browser_quote_sync() -> None:
    _run(shutdown_shared_service())


def persist_hotel_quotes_from_result(result: dict[str, Any] | QuoteFetchResult) -> list[int]:
    data = result.to_dict() if isinstance(result, QuoteFetchResult) else result
    ids: list[int] = []
    if not data.get("ok"):
        return ids
    for q in data.get("quotes") or []:
        if q.get("price") is None or not q.get("currency") or not q.get("name"):
            continue
        query = (q.get("evidence") or {}).get("query") or {}
        basis = str(q.get("price_unit") or "listed_card_rate")
        rid = save_hotel_quote(
            source="playwright_google_hotels",
            query=query,
            destination=str(query.get("destination") or ""),
            hotel_name=str(q["name"]),
            price_per_night=float(q["price"]),
            currency=str(q["currency"]),
            price_basis=basis,
            evidence={
                "page_url": data.get("url"),
                "consent": data.get("consent"),
                "snippet": (q.get("evidence") or {}).get("snippet"),
                "price_text": (q.get("evidence") or {}).get("price_text"),
                "offer_platform": q.get("offer_platform"),
                "guest_rating": q.get("guest_rating"),
                "tax_included": q.get("tax_included"),
                "price_unit": q.get("price_unit"),
            },
            check_in=q.get("check_in"),
            check_out=q.get("check_out"),
            stars=float(q["stars"]) if q.get("stars") is not None else None,
            entity_id=q.get("entity_id") or q.get("detail_url") or q.get("name"),
        )
        if rid is not None:
            ids.append(rid)
    return ids


def persist_flight_quotes_from_result(result: dict[str, Any] | QuoteFetchResult) -> list[int]:
    """Persist only priced quotes. Incomplete RT estimates are stored with explicit evidence."""
    data = result.to_dict() if isinstance(result, QuoteFetchResult) else result
    ids: list[int] = []
    if not data.get("ok"):
        return ids
    for q in data.get("quotes") or []:
        if q.get("price") is None or not q.get("currency"):
            continue
        if not q.get("origin") or not q.get("destination"):
            continue
        # Do not persist incomplete RT as if it were a confirmed full round-trip booking.
        if q.get("itinerary_role") == "outbound_candidate" and not q.get("round_trip_complete"):
            price_basis = "per_person_round_trip_estimate_unconfirmed_return"
        else:
            price_basis = "per_person"
        query = (q.get("evidence") or {}).get("query") or {}
        trip_type = "round_trip" if query.get("return_date") else "one_way"
        rid = save_flight_quote(
            source="playwright_google_flights",
            query=query,
            origin=str(q["origin"]),
            destination=str(q["destination"]),
            trip_type=trip_type,
            price=float(q["price"]),
            currency=str(q["currency"]),
            price_basis=price_basis,
            evidence={
                "page_url": data.get("url"),
                "consent": data.get("consent"),
                "snippet": (q.get("evidence") or {}).get("snippet"),
                "airline": q.get("airline"),
                "duration_minutes": q.get("duration_minutes"),
                "stops": q.get("stops"),
                "stop_airports": q.get("stop_airports"),
                "depart_time": q.get("depart_time"),
                "arrive_time": q.get("arrive_time"),
                "arrive_day_offset": q.get("arrive_day_offset"),
                "itinerary_role": q.get("itinerary_role"),
                "price_covers": q.get("price_covers"),
                "round_trip_complete": q.get("round_trip_complete"),
            },
            travel_date=q.get("depart_date") or query.get("departure_date"),
            return_date=query.get("return_date"),
            seat_class=q.get("seat_class"),
            passengers=1,
            entity_id="|".join(
                [
                    str(q.get("airline") or ""),
                    str(q.get("depart_time") or ""),
                    str(q.get("arrive_time") or ""),
                    str(q.get("duration_minutes") or ""),
                ]
            ),
        )
        if rid is not None:
            ids.append(rid)
    return ids
