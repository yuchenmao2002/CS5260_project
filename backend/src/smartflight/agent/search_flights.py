from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
import logging
from time import perf_counter

from smartflight.agent.fast_flights import (
    FlightQuery as FastFlightQuery,
    Passengers,
    SelectedFlight,
    create_query,
    get_flights,
)
from smartflight.agent.state import AgentState, FlightInformation, FlightQuery
from smartflight.config import settings
from smartflight.logging_config import copy_request_context
from smartflight.services.progress import emit_progress, is_progress_cancelled

logger = logging.getLogger(__name__)

DEFAULT_MAX_ROUTE_SEARCH_CONCURRENCY = 10
DEFAULT_MAX_ROUND_TRIP_OUTBOUNDS = 5

_CN_AIRPORTS = {
    "PEK", "PKX", "PVG", "SHA", "CAN", "SZX", "CTU", "TFU", "CKG", "HGH",
    "XIY", "NKG", "WUH", "KMG", "KWL", "LJG", "XMN", "SYX", "DYG", "TNA", "CGO",
    "URC", "HAK", "NGB", "FOC", "CSX", "TAO", "SHE", "DLC", "HRB",
}


def _query_currency(from_airport: str, to_airport: str) -> str:
    if from_airport in _CN_AIRPORTS and to_airport in _CN_AIRPORTS:
        return "CNY"
    return "SGD"


def _wall_clock_minutes(segments) -> int:
    """Door-to-door minutes from first departure to last arrival (includes layovers)."""
    if not segments:
        return 0
    first = segments[0]
    last = segments[-1]
    dep = getattr(first, "departure", None)
    arr = getattr(last, "arrival", None)
    if dep is None or arr is None:
        return int(sum(int(getattr(s, "duration", 0) or 0) for s in segments))
    try:
        dep_dt = datetime(*(dep.date + dep.time))
        arr_dt = datetime(*(arr.date + arr.time))
        minutes = int((arr_dt - dep_dt).total_seconds() // 60)
        return max(minutes, 0)
    except Exception:
        return int(sum(int(getattr(s, "duration", 0) or 0) for s in segments))


def _segment_evidence(segments) -> list[dict]:
    rows = []
    for seg in segments or []:
        dep = getattr(seg, "departure", None)
        arr = getattr(seg, "arrival", None)
        rows.append(
            {
                "from": getattr(getattr(seg, "from_airport", None), "code", None),
                "to": getattr(getattr(seg, "to_airport", None), "code", None),
                "flight": f"{getattr(seg, 'flight_number_airline_code', '') or ''}"
                f"{getattr(seg, 'flight_number_numeric', '') or ''}",
                "departure": {
                    "date": list(dep.date) if dep else None,
                    "time": list(dep.time) if dep else None,
                },
                "arrival": {
                    "date": list(arr.date) if arr else None,
                    "time": list(arr.time) if arr else None,
                },
                "duration_minutes": getattr(seg, "duration", None),
            }
        )
    return rows


def _parse_iso_date(value: object) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def days_until_departure(departure_date: object, *, today: date | None = None) -> int | None:
    """Calendar days from today to departure (0 = today). None if unparseable."""
    dep = _parse_iso_date(departure_date)
    if dep is None:
        return None
    base = today or datetime.now(timezone.utc).date()
    return (dep - base).days


def within_live_flight_horizon(
    departure_date: object,
    *,
    horizon_days: int | None = None,
    today: date | None = None,
) -> bool:
    """True when departure is today..today+horizon (inclusive). Past dates → live attempt.

    Mock quote mode has no live collection window, so every dated query is in-horizon.
    """
    if horizon_days is None and getattr(settings, "QUOTE_PROVIDER", "mock") == "mock":
        return True
    delta = days_until_departure(departure_date, today=today)
    if delta is None:
        return True  # missing date: try live rather than invent a far-out skip
    horizon = (
        settings.FLIGHT_LIVE_SEARCH_HORIZON_DAYS if horizon_days is None else int(horizon_days)
    )
    if delta < 0:
        return True
    return delta <= horizon


def _flight_search_entry(flight_query: FlightQuery) -> list[FlightInformation]:
    """Dated Google Flights deep-link card when live API is skipped or failed."""
    from smartflight.agent.filter_flights import google_flights_explore_url

    origin = flight_query.get("from_airport") or ""
    destinations = list(flight_query.get("to_airports") or [])
    destination = destinations[0] if destinations else ""
    departure = flight_query.get("departure_date")
    return_date = flight_query.get("return_date") if flight_query.get("trip") == "round_trip" else None
    passengers = int(flight_query.get("passengers") or 1)
    seat = flight_query.get("seat_class") or flight_query.get("seat_classes") or "economy"
    currency = _query_currency(str(origin), str(destination)) if origin and destination else "CNY"
    url = google_flights_explore_url(
        from_airport=str(origin),
        to_airport=str(destination),
        departure_date=str(departure) if departure else None,
        return_date=str(return_date) if return_date else None,
        seat=str(seat),
        passengers=passengers,
        currency=currency,
    )
    trip = flight_query.get("trip") or "one_way"
    return [
        {
            "trip": trip,
            "from_airport": origin,
            "to_airport": destination,
            "departure_date": departure,
            "return_date": return_date,
            "booking_url": url,
            "outbound_selection_handle": None,
            "selected_leg": None,
            "selected_itinerary": None,
            "is_direct": None,
            "airlines": [],
            "price": 0.0,
            "duration": 0,
            "flights": [],
            "is_direct_2": None,
            "airlines_2": None,
            "price_2": None,
            "duration_2": None,
            "flights_2": None,
            "dataMode": "flight_search_entry",
            "quoteStatus": "search_entry",
            "summary": (
                f"Open Google Flights for {origin} → {destination}"
                + (f" on {departure}" if departure else "")
                + (f", return {return_date}" if return_date else "")
                + f", {passengers} passenger(s). "
                "Search entry only — not a live flight quote; confirm prices on the booking site."
            ),
        }
    ]


def _selected_segments_from_flights(flights) -> list[SelectedFlight]:
    """Build protobuf selection segments for every leg of an outbound itinerary."""
    segments: list[SelectedFlight] = []
    for leg in flights or []:
        airline = getattr(leg, "flight_number_airline_code", None)
        number = getattr(leg, "flight_number_numeric", None)
        origin = getattr(getattr(leg, "from_airport", None), "code", None)
        destination = getattr(getattr(leg, "to_airport", None), "code", None)
        departure = getattr(leg, "departure", None)
        date_tuple = getattr(departure, "date", None) if departure is not None else None
        if not (airline and number and origin and destination and date_tuple):
            return []
        year, month, day = date_tuple
        segments.append(
            SelectedFlight(
                from_airport=str(origin),
                date=f"{int(year):04d}-{int(month):02d}-{int(day):02d}",
                to_airport=str(destination),
                airline_code=str(airline),
                flight_number=str(number),
            )
        )
    return segments


def _get_flights_with_retry(
    query,
    route_label: str,
    max_retries: int = 3,
    delay: float = 1.0,
    progress_id: str | None = None,
):
    """Return a FlightFetch. Live keeps the existing retry. Other sources do not retry."""
    from smartflight.services.quote_source import FlightFetch, get_quote_provider
    from smartflight.services.retry_ops import run_with_visible_retries

    provider = get_quote_provider()
    if provider.name != "live":
        return provider.fetch_flights(query)

    result, error, _attempts = run_with_visible_retries(
        lambda: get_flights(query),
        progress_id=progress_id,
        stage="searching_flights",
        label=f"航班查询 {route_label}",
        max_retries=max_retries,
        delay=delay,
    )
    if error is not None:
        logger.error(
            "Flight search failed for %s after %d attempts: %s",
            route_label,
            max_retries,
            error,
        )
        raise error
    flights = list(result or [])
    if flights and getattr(settings, "QUOTE_REPLAY_RECORD", False):
        from smartflight.services.quote_source import _flight_query_view, _public_flight, record_replay

        record_replay(
            "flights",
            _flight_query_view(query),
            {"flights": [_public_flight(item) for item in flights]},
            datetime.now(timezone.utc).isoformat(),
        )
    return FlightFetch(source="live", flights=flights)


def _choices_from_flight_fetch(page, *, trip: str, from_airport: str, to_airport: str, departure_date: str, return_date: str | None, currency: str) -> list[FlightInformation]:
    from smartflight.services.quote_source import failure_flight_card, label_flight_choice

    view = page.query or {
        "legs": [
            {"origin": from_airport, "destination": to_airport, "date": departure_date},
            *([{"origin": to_airport, "destination": from_airport, "date": return_date}] if return_date else []),
        ],
        "currency": currency,
    }
    if page.source != "live" and (page.failure or not page.flights):
        return [failure_flight_card(view, page.source, page.failure or "empty")]
    choices: list[FlightInformation] = []
    for result in page.flights or []:
        outbound_flights = result.flights or []
        if not outbound_flights:
            continue
        try:
            price = float(result.price)
        except (TypeError, ValueError):
            continue
        if price <= 0:
            continue
        choice = {
            "trip": trip,
            "from_airport": from_airport,
            "to_airport": to_airport,
            "outbound_origin": from_airport,
            "outbound_destination": to_airport,
            "return_origin": to_airport if return_date else None,
            "return_destination": from_airport if return_date else None,
            "departure_date": departure_date,
            "return_date": return_date,
            "booking_url": None,
            "outbound_selection_handle": None,
            "selected_leg": None,
            "selected_itinerary": None,
            "is_direct": len(outbound_flights) == 1,
            "airlines": list(result.airlines),
            "price": price,
            "price_2": None,
            "currency": currency,
            "priceBasis": "per_person",
            "duration": _wall_clock_minutes(outbound_flights),
            "duration_flight_only": sum(int(f.duration or 0) for f in outbound_flights),
            "flights": outbound_flights,
            "is_direct_2": None,
            "airlines_2": None,
            "duration_2": None,
            "flights_2": None,
            "evidence": {
                "source": page.source,
                "currency_requested": currency,
                "raw_price": result.price,
                "segments": _segment_evidence(outbound_flights),
                "collected_at": page.collected_at,
            },
        }
        if page.source != "live":
            label_flight_choice(choice, page.source)
        choices.append(choice)
    if page.source != "live" and not choices:
        return [failure_flight_card(view, page.source, "missing_price")]
    return choices


def _get_seat(seat_class: str) -> str:
    raw = (seat_class or "").strip().lower().replace("_", "-").replace(" ", "")
    seat_map = {
        "economy": "economy",
        "economic": "economy",
        "经济舱": "economy",
        "经济": "economy",
        "business": "business",
        "公务舱": "business",
        "商务舱": "business",
        "公务": "business",
        "first": "first",
        "头等舱": "first",
        "头等": "first",
        "premium-economy": "premium-economy",
        "premiumeconomy": "premium-economy",
        "超级经济舱": "premium-economy",
        "超经": "premium-economy",
    }
    # Also match original Chinese before lowercasing wiped nothing useful for CJK.
    raw_zh = (seat_class or "").strip()
    if raw in seat_map:
        return seat_map[raw]
    if raw_zh in seat_map:
        return seat_map[raw_zh]
    raise ValueError(f"Unsupported seat class: {seat_class}")


def _bounded_concurrency(task_count: int, max_concurrency: int) -> int:
    return max(1, min(task_count, max_concurrency))


def _collect_parallel_route_results(route_tasks, *, max_concurrency: int):
    if not route_tasks:
        return []

    ordered_results = [None] * len(route_tasks)
    worker_count = _bounded_concurrency(len(route_tasks), max_concurrency)
    completed_count = 0

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_index = {}
        for idx, task in enumerate(route_tasks):
            task_context = copy_request_context()
            future_to_index[executor.submit(task_context.run, task["fn"])] = idx

        for future in as_completed(future_to_index):
            idx = future_to_index[future]
            route_label = route_tasks[idx]["label"]
            try:
                ordered_results[idx] = future.result()
                if route_tasks[idx].get("progress_id"):
                    completed_count += 1
                    emit_progress(
                        route_tasks[idx]["progress_id"],
                        "searching_flights",
                        f"Finished {route_tasks[idx]['display_label']} ({completed_count}/{len(route_tasks)})...",
                    )
            except Exception as e:
                logger.warning(
                    "Skipping route %s due to error: %s",
                    route_label,
                    e,
                    exc_info=True,
                )
                ordered_results[idx] = []

    return ordered_results


def _search_one_way_route(
    from_airport: str,
    to_airport: str,
    departure_date: str,
    seat_class: str,
    passengers: int,
    progress_id: str | None = None,
    route_index: int | None = None,
    route_total: int | None = None,
) -> list[FlightInformation]:
    route_label = f"{from_airport} -> {to_airport} on {departure_date}"
    started_at = perf_counter()

    if is_progress_cancelled(progress_id):
        return []

    if progress_id and route_index is not None and route_total is not None:
        emit_progress(
            progress_id,
            "searching_flights",
            f"Checking {from_airport} -> {to_airport} ({route_index}/{route_total})...",
        )

    currency = _query_currency(from_airport, to_airport)
    query = create_query(
        flights=[
            FastFlightQuery(
                date=departure_date,
                from_airport=from_airport,
                to_airport=to_airport,
            )
        ],
        seat=_get_seat(seat_class),
        trip="one-way",
        passengers=Passengers(adults=passengers),
        language="en-US",
        currency=currency,
    )

    page = _get_flights_with_retry(query, route_label, progress_id=progress_id)
    if page.source != "live":
        flight_choices = _choices_from_flight_fetch(
            page,
            trip="one_way",
            from_airport=from_airport,
            to_airport=to_airport,
            departure_date=departure_date,
            return_date=None,
            currency=currency,
        )
        logger.info(
            "Completed one-way route search: %s, results=%d, source=%s, elapsed=%.2fs",
            route_label,
            len(flight_choices),
            page.source,
            perf_counter() - started_at,
        )
        return flight_choices
    results = page.flights or []
    flight_choices: list[FlightInformation] = []

    for result in results:
        outbound_flights = result.flights or []
        if not outbound_flights:
            continue
        outbound_duration = _wall_clock_minutes(outbound_flights)
        price = float(result.price)

        flight_choices.append(
            {
                "trip": "one_way",
                "from_airport": from_airport,
                "to_airport": to_airport,
                "outbound_origin": from_airport,
                "outbound_destination": to_airport,
                "return_origin": None,
                "return_destination": None,
                "departure_date": departure_date,
                "return_date": None,
                "booking_url": None,
                "outbound_selection_handle": None,
                "selected_leg": None,
                "selected_itinerary": None,
                "is_direct": len(outbound_flights) == 1,
                "airlines": list(result.airlines),
                "price": price,
                "price_2": None,
                "currency": currency,
                "priceBasis": "per_person",
                "duration": outbound_duration,
                "duration_flight_only": sum(int(f.duration or 0) for f in outbound_flights),
                "flights": outbound_flights,
                "is_direct_2": None,
                "airlines_2": None,
                "duration_2": None,
                "flights_2": None,
                "evidence": {
                    "source": "google_flights_api",
                    "currency_requested": currency,
                    "raw_price": result.price,
                    "segments": _segment_evidence(outbound_flights),
                },
            }
        )

    logger.info(
        "Completed one-way route search: %s, results=%d, elapsed=%.2fs",
        route_label,
        len(flight_choices),
        perf_counter() - started_at,
    )
    return flight_choices


def search_one_way(
    flight_query: FlightQuery,
    *,
    max_concurrency: int = DEFAULT_MAX_ROUTE_SEARCH_CONCURRENCY,
    progress_id: str | None = None,
) -> list[FlightInformation]:
    from_airports = list(flight_query.get("from_airports") or [])
    if not from_airports and flight_query.get("from_airport"):
        from_airports = [flight_query["from_airport"]]
    to_airports = flight_query["to_airports"]
    departure_date = flight_query["departure_date"]
    seat_class = flight_query["seat_classes"]
    passengers = flight_query["passengers"]
    started_at = perf_counter()
    pairs = [(origin, dest) for origin in from_airports for dest in to_airports]

    if progress_id:
        emit_progress(
            progress_id,
            "searching_flights",
            f"Searching {len(pairs)} city-airport route(s) on {departure_date}...",
        )
        if is_progress_cancelled(progress_id):
            return []

    route_tasks = [
        {
            "label": f"{origin} -> {dest} on {departure_date}",
            "display_label": f"{origin} -> {dest}",
            "progress_id": progress_id,
            "fn": lambda origin=origin, dest=dest, route_index=idx + 1, route_total=len(pairs): _search_one_way_route(
                from_airport=origin,
                to_airport=dest,
                departure_date=departure_date,
                seat_class=seat_class,
                passengers=passengers,
                progress_id=progress_id,
                route_index=route_index,
                route_total=route_total,
            ),
        }
        for idx, (origin, dest) in enumerate(pairs)
    ]

    route_results = _collect_parallel_route_results(
        route_tasks,
        max_concurrency=max_concurrency,
    )
    flight_choices = [choice for route_result in route_results for choice in route_result]

    logger.info(
        "Finished one-way flight search: from=%s, destinations=%d, total_choices=%d, elapsed=%.2fs",
        ",".join(from_airports),
        len(to_airports),
        len(flight_choices),
        perf_counter() - started_at,
    )
    return flight_choices


def _search_round_trip_route(
    from_airport: str,
    to_airport: str,
    departure_date: str,
    return_date: str,
    seat_class: str,
    passengers: int,
    progress_id: str | None = None,
    route_index: int | None = None,
    route_total: int | None = None,
) -> list[FlightInformation]:
    route_label = f"{from_airport} <-> {to_airport} ({departure_date} / {return_date})"
    started_at = perf_counter()

    if is_progress_cancelled(progress_id):
        return []

    if progress_id and route_index is not None and route_total is not None:
        emit_progress(
            progress_id,
            "searching_flights",
            f"Checking {from_airport} <-> {to_airport} ({route_index}/{route_total})...",
        )

    flights = [
        FastFlightQuery(
            date=departure_date,
            from_airport=from_airport,
            to_airport=to_airport,
        ),
        FastFlightQuery(
            date=return_date,
            from_airport=to_airport,
            to_airport=from_airport,
        ),
    ]

    currency = _query_currency(from_airport, to_airport)
    step1_query = create_query(
        flights=flights,
        seat=_get_seat(seat_class),
        trip="round-trip",
        passengers=Passengers(adults=passengers),
        language="en-US",
        currency=currency,
    )

    step1_page = _get_flights_with_retry(step1_query, route_label, progress_id=progress_id)
    if step1_page.source != "live":
        return _choices_from_flight_fetch(
            step1_page,
            trip="round_trip",
            from_airport=from_airport,
            to_airport=to_airport,
            departure_date=departure_date,
            return_date=return_date,
            currency=currency,
        )
    step1_results = step1_page.flights or []
    if not step1_results:
        logger.info(
            "Completed round-trip route search: %s, outbound_options=0, combinations=0, elapsed=%.2fs",
            route_label,
            perf_counter() - started_at,
        )
        return []

    flight_choices: list[FlightInformation] = []
    outbound_candidates = list(step1_results)[:DEFAULT_MAX_ROUND_TRIP_OUTBOUNDS]

    for outbound_option in outbound_candidates:
        outbound_flights = outbound_option.flights or []
        if not outbound_flights:
            continue

        outbound_duration = _wall_clock_minutes(outbound_flights)
        selected_token = outbound_option.tfu_token
        selected_outbound_segments = _selected_segments_from_flights(outbound_flights)

        if not selected_token or not selected_outbound_segments:
            continue

        step2_query = create_query(
            flights=flights,
            seat=_get_seat(seat_class),
            trip="round-trip",
            passengers=Passengers(adults=passengers),
            language="en-US",
            currency=currency,
            tfu=selected_token,
            selected_outbound_segments=selected_outbound_segments,
        )

        try:
            step2_page = _get_flights_with_retry(
                step2_query,
                f"{route_label} [selected outbound]",
                progress_id=progress_id,
            )
            step2_results = step2_page.flights or []
        except Exception:
            logger.warning(
                "Return-flight follow-up failed; skipping outbound option",
                extra={
                    "from_airport": from_airport,
                    "to_airport": to_airport,
                    "airlines": list(outbound_option.airlines),
                    "price": outbound_option.price,
                },
                exc_info=True,
            )
            continue

        for inbound_option in step2_results:
            inbound_flights = inbound_option.flights or []
            if not inbound_flights:
                continue

            inbound_duration = _wall_clock_minutes(inbound_flights)
            # Step-2 price is the full round-trip total for this combination — do NOT add step-1.
            total_price = float(inbound_option.price)
            flight_choices.append(
                {
                    "trip": "round_trip",
                    "from_airport": from_airport,
                    "to_airport": to_airport,
                    "outbound_origin": from_airport,
                    "outbound_destination": to_airport,
                    "return_origin": to_airport,
                    "return_destination": from_airport,
                    "departure_date": departure_date,
                    "return_date": return_date,
                    "booking_url": None,
                    "outbound_selection_handle": None,
                    "selected_leg": None,
                    "selected_itinerary": None,
                    "is_direct": len(outbound_flights) == 1,
                    "airlines": list(outbound_option.airlines),
                    "price": total_price,
                    "price_2": None,
                    "currency": currency,
                    "priceBasis": "per_person",
                    "duration": outbound_duration,
                    "duration_flight_only": sum(int(f.duration or 0) for f in outbound_flights),
                    "flights": outbound_flights,
                    "is_direct_2": len(inbound_flights) == 1,
                    "airlines_2": list(inbound_option.airlines),
                    "duration_2": inbound_duration,
                    "duration_2_flight_only": sum(int(f.duration or 0) for f in inbound_flights),
                    "flights_2": inbound_flights,
                    "evidence": {
                        "source": "google_flights_api",
                        "currency_requested": currency,
                        "outbound_list_price": outbound_option.price,
                        "round_trip_total_price": inbound_option.price,
                        "outbound_segments": _segment_evidence(outbound_flights),
                        "return_segments": _segment_evidence(inbound_flights),
                    },
                }
            )

    # If return-leg selection failed (missing TFU tokens / parse errors), still surface
    # outbound candidates from the live protobuf API instead of falling to unavailable.
    if not flight_choices:
        for outbound_option in outbound_candidates:
            outbound_flights = outbound_option.flights or []
            if not outbound_flights:
                continue
            try:
                price = float(outbound_option.price)
            except (TypeError, ValueError):
                continue
            if price <= 0:
                continue
            flight_choices.append(
                {
                    "trip": "round_trip",
                    "from_airport": from_airport,
                    "to_airport": to_airport,
                    "outbound_origin": from_airport,
                    "outbound_destination": to_airport,
                    "return_origin": to_airport,
                    "return_destination": from_airport,
                    "departure_date": departure_date,
                    "return_date": return_date,
                    "booking_url": None,
                    "outbound_selection_handle": None,
                    "selected_leg": None,
                    "selected_itinerary": None,
                    "is_direct": len(outbound_flights) == 1,
                    "airlines": list(outbound_option.airlines),
                    "price": price,
                    "price_2": None,
                    "currency": currency,
                    "priceBasis": "per_person",
                    "priceCovers": "round_trip_estimate",
                    "roundTripComplete": False,
                    "duration": _wall_clock_minutes(outbound_flights),
                    "duration_flight_only": sum(int(f.duration or 0) for f in outbound_flights),
                    "flights": outbound_flights,
                    "is_direct_2": None,
                    "airlines_2": None,
                    "duration_2": None,
                    "flights_2": None,
                    "summary": (
                        f"Outbound candidate {from_airport}→{to_airport}; "
                        "listed price is Google Flights round-trip estimate before return selection."
                    ),
                    "evidence": {
                        "source": "google_flights_api",
                        "currency_requested": currency,
                        "outbound_list_price": outbound_option.price,
                        "round_trip_complete": False,
                        "outbound_segments": _segment_evidence(outbound_flights),
                    },
                }
            )

    logger.info(
        "Completed round-trip route search: %s, outbound_options=%d, combinations=%d, elapsed=%.2fs",
        route_label,
        len(step1_results),
        len(flight_choices),
        perf_counter() - started_at,
    )
    return flight_choices


def search_round_trip(
    flight_query: FlightQuery,
    *,
    max_concurrency: int = DEFAULT_MAX_ROUTE_SEARCH_CONCURRENCY,
    progress_id: str | None = None,
) -> list[FlightInformation]:
    from_airports = list(flight_query.get("from_airports") or [])
    if not from_airports and flight_query.get("from_airport"):
        from_airports = [flight_query["from_airport"]]
    to_airports = flight_query["to_airports"]
    departure_date = flight_query["departure_date"]
    return_date = flight_query["return_date"]
    seat_class = flight_query["seat_classes"]
    passengers = flight_query["passengers"]
    started_at = perf_counter()
    pairs = [(origin, dest) for origin in from_airports for dest in to_airports]

    if not return_date:
        raise ValueError("Missing return_date for round_trip.")

    if progress_id:
        emit_progress(
            progress_id,
            "searching_flights",
            f"Searching {len(pairs)} round-trip city-airport route(s)...",
        )
        if is_progress_cancelled(progress_id):
            return []

    route_tasks = [
        {
            "label": f"{origin} <-> {dest} ({departure_date} / {return_date})",
            "display_label": f"{origin} <-> {dest}",
            "progress_id": progress_id,
            "fn": lambda origin=origin, dest=dest, route_index=idx + 1, route_total=len(pairs): _search_round_trip_route(
                from_airport=origin,
                to_airport=dest,
                departure_date=departure_date,
                return_date=return_date,
                seat_class=seat_class,
                passengers=passengers,
                progress_id=progress_id,
                route_index=route_index,
                route_total=route_total,
            ),
        }
        for idx, (origin, dest) in enumerate(pairs)
    ]

    route_results = _collect_parallel_route_results(
        route_tasks,
        max_concurrency=min(max_concurrency, 2),
    )
    flight_choices = [choice for route_result in route_results for choice in route_result]

    logger.info(
        "Finished round-trip flight search: from=%s, destinations=%d, total_choices=%d, elapsed=%.2fs",
        ",".join(from_airports),
        len(to_airports),
        len(flight_choices),
        perf_counter() - started_at,
    )
    return flight_choices


def _reference_entry(flight_query: FlightQuery, *, language: str = "en") -> list[FlightInformation]:
    """Search-entry + historical reference or unavailable (never LLM/preset prices)."""
    from smartflight.services.price_estimate import flight_reference_card

    entries = _flight_search_entry(flight_query)
    estimate = flight_reference_card(flight_query, language=language)
    status = estimate.get("quoteStatus") or "unavailable"
    for row in entries:
        row["dataMode"] = estimate.get("dataMode") or "flight_unavailable"
        row["quoteStatus"] = status
        row["price"] = float(estimate.get("pricePerPerson") or 0)
        row["currency"] = estimate.get("currency")
        row["priceLow"] = estimate.get("priceLow")
        row["priceHigh"] = estimate.get("priceHigh")
        row["priceBasis"] = estimate.get("priceBasis")
        row["priceSource"] = estimate.get("priceSource")
        row["sampleCount"] = estimate.get("sampleCount")
        row["summary"] = estimate.get("summary")
        row["booking_url"] = row.get("booking_url")
        if status == "unavailable":
            row["price"] = 0.0
    return entries


def _persist_live_flight_quotes(flight_query: FlightQuery, choices: list[FlightInformation]) -> None:
    from smartflight.services.quote_store import save_flight_quote

    for choice in choices:
        if choice.get("quoteProvider") not in {None, "live"}:
            continue
        if choice.get("quoteStatus") not in {None, "quoted", "live_quote"}:
            continue
        price = float(choice.get("price") or 0)
        currency = choice.get("currency")
        origin = choice.get("from_airport")
        dest = choice.get("to_airport")
        if price <= 0 or not currency or not origin or not dest:
            continue
        evidence = choice.get("evidence") or {}
        if not evidence:
            continue
        save_flight_quote(
            source="google_flights_api",
            query={
                "from_airport": origin,
                "to_airport": dest,
                "departure_date": choice.get("departure_date"),
                "return_date": choice.get("return_date"),
                "trip": choice.get("trip"),
                "passengers": flight_query.get("passengers"),
                "seat_classes": flight_query.get("seat_classes"),
            },
            origin=str(origin),
            destination=str(dest),
            trip_type=str(choice.get("trip") or "one_way"),
            price=price,
            currency=str(currency),
            price_basis=str(choice.get("priceBasis") or "per_person"),
            evidence=evidence,
            travel_date=choice.get("departure_date"),
            return_date=choice.get("return_date"),
            seat_class=str(flight_query.get("seat_classes") or "economy"),
            passengers=int(flight_query.get("passengers") or 1),
            entity_id=",".join(
                [
                    str(s.get("flight") or "")
                    for s in (evidence.get("outbound_segments") or evidence.get("segments") or [])
                ]
            )[:120]
            or None,
        )


def _annotate_trip_compatibility(choices: list[FlightInformation], brief: dict | None) -> None:
    """Mark overnight arrivals / returns that break an N-day itinerary window."""
    if not brief:
        return
    start = _parse_iso_date(brief.get("start_date") or brief.get("departure_date"))
    end = _parse_iso_date(brief.get("end_date") or brief.get("return_date"))
    chinese = (brief.get("language") or "") == "zh"
    if not start:
        return
    for choice in choices:
        notes: list[str] = []
        outbound = choice.get("flights") or []
        inbound = choice.get("flights_2") or []
        if outbound:
            arr = getattr(outbound[-1], "arrival", None)
            if arr and tuple(arr.date) > (start.year, start.month, start.day):
                notes.append(
                    "去程跨日到达，当天行程可能无法按计划开始。"
                    if chinese
                    else "Outbound arrives next calendar day — day-1 plan may not fit."
                )
        if end and inbound:
            arr = getattr(inbound[-1], "arrival", None)
            if arr and tuple(arr.date) > (end.year, end.month, end.day):
                notes.append(
                    "返程跨日到达，晚于行程结束日。"
                    if chinese
                    else "Return arrives after the planned trip end date."
                )
            dep = getattr(inbound[0], "departure", None)
            if dep and tuple(dep.date) > (end.year, end.month, end.day):
                notes.append(
                    "返程起飞晚于行程结束日，与当前行程不兼容。"
                    if chinese
                    else "Return departs after the planned trip end — incompatible with this itinerary."
                )
        if notes:
            choice["itineraryCompatibility"] = "incompatible"
            choice["compatibilityNotes"] = notes
            extra = " ".join(notes)
            choice["summary"] = f"{(choice.get('summary') or '').strip()} {extra}".strip()
        else:
            choice["itineraryCompatibility"] = "compatible"


def _maybe_attach_playwright_flight_compare(
    flight_query: FlightQuery,
    flight_choices: list[FlightInformation],
) -> None:
    """Shadow Playwright scrape for comparison; does not replace the API primary source."""
    if getattr(settings, "QUOTE_PROVIDER", "mock") != "live":
        return
    if not getattr(settings, "BROWSER_QUOTE_ENABLED", False):
        return
    if not getattr(settings, "BROWSER_QUOTE_FLIGHTS_COMPARE", False):
        return
    if not flight_choices:
        return
    try:
        from smartflight.services.browser_quote import (
            fetch_flights_sync,
            persist_flight_quotes_from_result,
        )
    except Exception:
        return

    origin = str(flight_query.get("from_airport") or "")
    destinations = list(flight_query.get("to_airports") or [])
    destination = str(destinations[0] if destinations else "")
    if not origin or not destination:
        return
    currency = _query_currency(origin, destination)
    try:
        result = fetch_flights_sync(
            origin=origin,
            destination=destination,
            departure_date=flight_query.get("departure_date"),
            return_date=flight_query.get("return_date")
            if flight_query.get("trip") == "round_trip"
            else None,
            currency=currency,
            seat=str(
                flight_query.get("seat_class")
                or flight_query.get("seat_classes")
                or "economy"
            ),
            passengers=int(flight_query.get("passengers") or 1),
            limit=6,
        )
    except Exception:
        logger.info("Playwright flight compare failed", exc_info=True)
        return

    if result.get("ok"):
        persist_flight_quotes_from_result(result)
    compare = {
        "ok": result.get("ok"),
        "failure": result.get("failure"),
        "elapsed_s": result.get("elapsed_s"),
        "consent": result.get("consent"),
        "url": result.get("url"),
        "quoteCount": len(result.get("quotes") or []),
        "quotes": (result.get("quotes") or [])[:4],
        "message": result.get("message"),
        "note": (
            "Playwright outbound candidates are not a confirmed full round-trip "
            "unless round_trip_complete=true."
        ),
    }
    for choice in flight_choices:
        choice["playwrightCompare"] = compare


def search_flights_node(state: AgentState) -> AgentState:
    """Within horizon: live API + persist. Beyond / failure: historical or unavailable + link."""
    flight_query = state.get("flight_query")

    if not flight_query:
        return {
            "flight_choices": None,
            "error_message": "Missing flight_query.",
        }

    try:
        progress_id = state.get("progress_id")
        language = (state.get("trip_brief") or {}).get("language") or "en"
        brief = state.get("trip_brief") or {}

        if not flight_query["from_airport"] or not flight_query["to_airports"]:
            return {
                "flight_choices": None,
                "error_message": "Missing airports.",
            }

        trip = flight_query.get("trip")
        if trip not in {"one_way", "round_trip"}:
            return {
                "flight_choices": None,
                "error_message": f"Unsupported trip type: {trip}",
            }

        if not within_live_flight_horizon(flight_query.get("departure_date")):
            emit_progress(
                progress_id,
                "searching_flights",
                "Departure beyond live-search horizon — historical reference + Google Flights link...",
            )
            return {
                "flight_choices": _reference_entry(flight_query, language=language),
                "error_message": None,
            }

        emit_progress(progress_id, "searching_flights", "Searching live flight options...")
        # Normalize slots so parallel city-airport expansion cannot KeyError into unavailable.
        flight_query = dict(flight_query)
        flight_query.setdefault("seat_classes", flight_query.get("seat_class") or "economy")
        flight_query.setdefault("passengers", 1)
        if trip == "one_way":
            flight_choices = search_one_way(flight_query, progress_id=progress_id)
        else:
            flight_choices = search_round_trip(flight_query, progress_id=progress_id)

        if not flight_choices:
            return {
                "flight_choices": _reference_entry(flight_query, language=language),
                "error_message": None,
            }

        for choice in flight_choices:
            if choice.get("quoteProvider") not in {None, "live"}:
                continue
            choice["dataMode"] = "live_flight_quote"
            choice["quoteStatus"] = "live_quote"
            choice["priceSource"] = "live_quote"
            # Booking / label airports follow the outbound leg, never the return arrival.
            choice.setdefault("outbound_origin", flight_query.get("from_airport"))
            choice.setdefault(
                "outbound_destination",
                (flight_query.get("to_airports") or [None])[0],
            )

        _annotate_trip_compatibility(flight_choices, brief)
        _persist_live_flight_quotes(flight_query, flight_choices)
        _maybe_attach_playwright_flight_compare(flight_query, flight_choices)

        return {
            "flight_choices": flight_choices,
            "error_message": None,
        }
    except Exception:
        logger.exception(
            "Live flight search failed for trip=%s; degrading to historical/unavailable",
            flight_query.get("trip"),
        )
        language = (state.get("trip_brief") or {}).get("language") or "en"
        return {
            "flight_choices": _reference_entry(flight_query, language=language),
            "error_message": None,
        }
