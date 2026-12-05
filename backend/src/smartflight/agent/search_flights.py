from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from time import perf_counter, sleep

from smartflight.agent.fast_flights import (
    FlightQuery as FastFlightQuery,
    Passengers,
    SelectedFlight,
    create_query,
    get_flights,
)
from smartflight.agent.state import AgentState, FlightInformation, FlightQuery
from smartflight.logging_config import copy_request_context
from smartflight.services.progress import emit_progress, is_progress_cancelled

logger = logging.getLogger(__name__)

DEFAULT_MAX_ROUTE_SEARCH_CONCURRENCY = 10
DEFAULT_MAX_ROUND_TRIP_OUTBOUNDS = 5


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


def _get_flights_with_retry(query, route_label: str, max_retries: int = 3, delay: float = 1.0):
    for attempt in range(max_retries):
        try:
            return get_flights(query)
        except Exception as e:
            if attempt < max_retries - 1:
                logger.warning(
                    "Retrying flight search for %s after attempt %d/%d failed: %s",
                    route_label,
                    attempt + 1,
                    max_retries,
                    e,
                )
                sleep(delay * (attempt + 1))
            else:
                logger.error(
                    "Flight search failed for %s after %d attempts: %s",
                    route_label,
                    max_retries,
                    e,
                )
                raise


def _get_seat(seat_class: str) -> str:
    seat_map = {
        "economy": "economy",
        "business": "business",
        "first": "first",
        "premium-economy": "premium-economy",
    }
    if seat_class not in seat_map:
        raise ValueError(f"Unsupported seat class: {seat_class}")
    return seat_map[seat_class]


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
        currency="SGD",
    )

    results = _get_flights_with_retry(query, route_label) or []
    flight_choices: list[FlightInformation] = []

    for result in results:
        outbound_flights = result.flights or []
        if not outbound_flights:
            continue
        outbound_duration = sum(f.duration for f in outbound_flights)

        flight_choices.append(
            {
                "trip": "one_way",
                "from_airport": from_airport,
                "to_airport": to_airport,
                "departure_date": departure_date,
                "return_date": None,
                "booking_url": None,
                "outbound_selection_handle": None,
                "selected_leg": None,
                "selected_itinerary": None,
                "is_direct": len(outbound_flights) == 1,
                "airlines": list(result.airlines),
                "price": float(result.price),
                "duration": outbound_duration,
                "flights": outbound_flights,
                "is_direct_2": None,
                "airlines_2": None,
                "price_2": None,
                "duration_2": None,
                "flights_2": None,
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
    from_airport = flight_query["from_airport"]
    to_airports = flight_query["to_airports"]
    departure_date = flight_query["departure_date"]
    seat_class = flight_query["seat_classes"]
    passengers = flight_query["passengers"]
    started_at = perf_counter()

    if progress_id:
        emit_progress(
            progress_id,
            "searching_flights",
            f"Searching {len(to_airports)} destination(s) from {from_airport} on {departure_date}...",
        )
        if is_progress_cancelled(progress_id):
            return []

    route_tasks = [
        {
            "label": f"{from_airport} -> {to_airport} on {departure_date}",
            "display_label": f"{from_airport} -> {to_airport}",
            "progress_id": progress_id,
            "fn": lambda to_airport=to_airport, route_index=idx + 1, route_total=len(to_airports): _search_one_way_route(
                from_airport=from_airport,
                to_airport=to_airport,
                departure_date=departure_date,
                seat_class=seat_class,
                passengers=passengers,
                progress_id=progress_id,
                route_index=route_index,
                route_total=route_total,
            ),
        }
        for idx, to_airport in enumerate(to_airports)
    ]

    route_results = _collect_parallel_route_results(
        route_tasks,
        max_concurrency=max_concurrency,
    )
    flight_choices = [choice for route_result in route_results for choice in route_result]

    logger.info(
        "Finished one-way flight search: from=%s, destinations=%d, total_choices=%d, elapsed=%.2fs",
        from_airport,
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

    step1_query = create_query(
        flights=flights,
        seat=_get_seat(seat_class),
        trip="round-trip",
        passengers=Passengers(adults=passengers),
        language="en-US",
        currency="SGD",
    )

    step1_results = _get_flights_with_retry(step1_query, route_label) or []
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

        outbound_duration = sum(f.duration for f in outbound_flights)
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
            currency="SGD",
            tfu=selected_token,
            selected_outbound_segments=selected_outbound_segments,
        )

        try:
            step2_results = _get_flights_with_retry(
                step2_query,
                f"{route_label} [selected outbound]",
            ) or []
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

            inbound_duration = sum(f.duration for f in inbound_flights)
            flight_choices.append(
                {
                    "trip": "round_trip",
                    "from_airport": from_airport,
                    "to_airport": to_airport,
                    "departure_date": departure_date,
                    "return_date": return_date,
                    "booking_url": None,
                    "outbound_selection_handle": None,
                    "selected_leg": None,
                    "selected_itinerary": None,
                    "is_direct": len(outbound_flights) == 1,
                    "airlines": list(outbound_option.airlines),
                    "price": float(outbound_option.price),
                    "duration": outbound_duration,
                    "flights": outbound_flights,
                    "is_direct_2": len(inbound_flights) == 1,
                    "airlines_2": list(inbound_option.airlines),
                    "price_2": float(inbound_option.price),
                    "duration_2": inbound_duration,
                    "flights_2": inbound_flights,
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
    from_airport = flight_query["from_airport"]
    to_airports = flight_query["to_airports"]
    departure_date = flight_query["departure_date"]
    return_date = flight_query["return_date"]
    seat_class = flight_query["seat_classes"]
    passengers = flight_query["passengers"]
    started_at = perf_counter()

    if not return_date:
        raise ValueError("Missing return_date for round_trip.")

    if progress_id:
        emit_progress(
            progress_id,
            "searching_flights",
            f"Searching round-trip flights for {len(to_airports)} destination(s) from {from_airport}...",
        )
        if is_progress_cancelled(progress_id):
            return []

    route_tasks = [
        {
            "label": f"{from_airport} <-> {to_airport} ({departure_date} / {return_date})",
            "display_label": f"{from_airport} <-> {to_airport}",
            "progress_id": progress_id,
            "fn": lambda to_airport=to_airport, route_index=idx + 1, route_total=len(to_airports): _search_round_trip_route(
                from_airport=from_airport,
                to_airport=to_airport,
                departure_date=departure_date,
                return_date=return_date,
                seat_class=seat_class,
                passengers=passengers,
                progress_id=progress_id,
                route_index=route_index,
                route_total=route_total,
            ),
        }
        for idx, to_airport in enumerate(to_airports)
    ]

    route_results = _collect_parallel_route_results(
        route_tasks,
        max_concurrency=min(max_concurrency, 2),
    )
    flight_choices = [choice for route_result in route_results for choice in route_result]

    logger.info(
        "Finished round-trip flight search: from=%s, destinations=%d, total_choices=%d, elapsed=%.2fs",
        from_airport,
        len(to_airports),
        len(flight_choices),
        perf_counter() - started_at,
    )
    return flight_choices


def search_flights_node(state: AgentState) -> AgentState:
    flight_query = state.get("flight_query")

    if not flight_query:
        return {
            "flight_choices": None,
            "error_message": "Missing flight_query.",
        }

    try:
        trip = flight_query["trip"]
        progress_id = state.get("progress_id")

        if not flight_query["from_airport"] or not flight_query["to_airports"]:
            return {
                "flight_choices": None,
                "error_message": "Missing airports.",
            }

        if trip == "one_way":
            flight_choices = search_one_way(flight_query, progress_id=progress_id)
        elif trip == "round_trip":
            flight_choices = search_round_trip(flight_query, progress_id=progress_id)
        else:
            return {
                "flight_choices": None,
                "error_message": f"Unsupported trip type: {trip}",
            }

        if not flight_choices:
            logger.warning(
                "Live flight search returned no options for trip=%s",
                flight_query.get("trip"),
            )
            return {
                "flight_choices": None,
                "error_message": (
                    "Live flight search returned no priced options for these dates/airports. "
                    "Try nearby dates or another airport."
                ),
            }

        return {
            "flight_choices": flight_choices,
            "error_message": None,
        }
    except Exception as exc:
        logger.exception("Flight search failed for trip=%s", flight_query.get("trip"))
        return {
            "flight_choices": None,
            "error_message": (
                "Live flight search failed before prices could be loaded. Please retry."
            ),
        }
