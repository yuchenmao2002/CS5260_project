from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from urllib.parse import urlencode

from smartflight.agent.state import AgentState, FlightInformation, FlightPreference, FlightQuery
from smartflight.logging_config import copy_request_context
from smartflight.services.progress import emit_progress, is_progress_cancelled

logger = logging.getLogger(__name__)

DEFAULT_MAX_BOOKING_URL_FETCH_CONCURRENCY = 5
DEFAULT_CURRENCY = "SGD"


def _segment_attr(segment, key: str):
    if isinstance(segment, dict):
        return segment.get(key)
    return getattr(segment, key, None)


def _airport_code(airport) -> str | None:
    if isinstance(airport, dict):
        return airport.get("code") or airport.get("airport")
    return getattr(airport, "code", None) or getattr(airport, "airport", None)


def _date_value(value) -> tuple[int, int, int] | None:
    if isinstance(value, dict):
        date = value.get("date")
    else:
        date = getattr(value, "date", None)
    if isinstance(date, list):
        date = tuple(date)
    if isinstance(date, tuple) and len(date) == 3:
        return (int(date[0]), int(date[1]), int(date[2]))
    return None


def _time_value(value) -> tuple[int, int] | None:
    if isinstance(value, dict):
        time = value.get("time")
    else:
        time = getattr(value, "time", None)
    if isinstance(time, list):
        time = tuple(time)
    if isinstance(time, tuple) and len(time) >= 2:
        return (int(time[0]), int(time[1]))
    return None


def _segment_duration(segment) -> int:
    duration = _segment_attr(segment, "duration")
    return int(duration or 0)


def _segment_airline_code(segment) -> str | None:
    if isinstance(segment, dict):
        return segment.get("flight_number_airline_code")
    return getattr(segment, "flight_number_airline_code", None)


def _segment_flight_number(segment) -> str | None:
    if isinstance(segment, dict):
        return segment.get("flight_number_numeric") or segment.get("flight_number")
    return getattr(segment, "flight_number_numeric", None) or getattr(segment, "flight_number", None)


def _segment_departure(segment):
    return _segment_attr(segment, "departure")


def _segment_arrival(segment):
    return _segment_attr(segment, "arrival")


def google_flights_explore_url(
    *,
    from_airport: str,
    to_airport: str,
    departure_date: str | None,
    return_date: str | None = None,
    currency: str = DEFAULT_CURRENCY,
    seat: str = "economy",
    passengers: int = 1,
) -> str:
    """Deep-link to a real Google Flights search page (tfs-encoded, hotel-style)."""
    if departure_date:
        try:
            from smartflight.agent.fast_flights import (
                FlightQuery as FastFlightQuery,
                Passengers,
                create_query,
            )

            legs = [
                FastFlightQuery(
                    date=departure_date,
                    from_airport=from_airport,
                    to_airport=to_airport,
                )
            ]
            trip = "one-way"
            if return_date:
                legs.append(
                    FastFlightQuery(
                        date=return_date,
                        from_airport=to_airport,
                        to_airport=from_airport,
                    )
                )
                trip = "round-trip"
            query = create_query(
                flights=legs,
                seat=seat if seat in {"economy", "premium-economy", "business", "first"} else "economy",
                trip=trip,  # type: ignore[arg-type]
                passengers=Passengers(adults=max(1, int(passengers))),
                language="en-US",
                currency=currency,
            )
            return query.url()
        except Exception:
            logger.warning(
                "Failed to build tfs Google Flights URL; falling back to q= link",
                exc_info=True,
            )

    if return_date:
        text = (
            f"Flights from {from_airport} to {to_airport} "
            f"on {departure_date or ''} returning {return_date}"
        )
    else:
        text = f"Flights from {from_airport} to {to_airport} on {departure_date or ''}"
    return "https://www.google.com/travel/flights?" + urlencode(
        {"q": text.strip(), "hl": "en", "curr": currency}
    )


def explore_url_for_choice(
    choice: FlightInformation,
    currency: str = DEFAULT_CURRENCY,
    *,
    seat: str | None = None,
    passengers: int | None = None,
) -> str | None:
    origin = choice.get("from_airport")
    destination = choice.get("to_airport")
    departure = choice.get("departure_date")
    if not origin or not destination:
        return None
    return google_flights_explore_url(
        from_airport=str(origin),
        to_airport=str(destination),
        departure_date=str(departure) if departure else None,
        return_date=choice.get("return_date"),
        currency=currency,
        seat=seat or "economy",
        passengers=passengers or 1,
    )


def _fetch_booking_url_for_choice(
    choice: FlightInformation,
    flight_query: FlightQuery,
) -> str | None:
    """Return a Google Flights search URL for this route/dates (not an airline checkout)."""
    return explore_url_for_choice(
        choice,
        seat=str(flight_query.get("seat_classes") or "economy"),
        passengers=int(flight_query.get("passengers") or 1),
    )


def _get_total_price(choice: FlightInformation) -> float:
    # Live round-trip combinations store the full total in `price`.
    if choice.get("price_2") is None:
        return float(choice.get("price") or 0.0)
    if choice.get("quoteStatus") in {"live_quote", "quoted"} or choice.get("dataMode") == "live_flight_quote":
        return float(choice.get("price") or 0.0)
    return float(choice.get("price") or 0.0) + float(choice.get("price_2") or 0.0)


def _get_total_duration(choice: FlightInformation) -> int:
    if choice["trip"] == "one_way":
        return int(choice["duration"])
    return int(choice["duration"]) + int(choice["duration_2"] or 0)


def _is_direct_effective(choice: FlightInformation) -> bool:
    if choice["trip"] == "one_way":
        return bool(choice["is_direct"])
    return bool(choice["is_direct"]) and bool(choice["is_direct_2"])


def _leg_stop_count(segments) -> int:
    if not segments:
        return 0
    return max(0, len(segments) - 1)


def _effective_stop_bounds(choice: FlightInformation) -> tuple[int, int]:
    outbound_stops = _leg_stop_count(choice.get("flights") or [])
    if choice["trip"] == "one_way":
        return outbound_stops, outbound_stops
    inbound_stops = _leg_stop_count(choice.get("flights_2") or [])
    return min(outbound_stops, inbound_stops), max(outbound_stops, inbound_stops)


def _all_airlines(choice: FlightInformation) -> list[str]:
    return list(choice.get("airlines") or []) + list(choice.get("airlines_2") or [])


def _matches_preferences(choice: FlightInformation, pref: FlightPreference) -> bool:
    total_price = _get_total_price(choice)
    total_duration = _get_total_duration(choice)
    effective_min_stops, effective_max_stops = _effective_stop_bounds(choice)

    if pref.get("direct_only") is True and not _is_direct_effective(choice):
        return False
    if pref.get("max_stops") is not None and effective_max_stops > pref["max_stops"]:
        return False
    if pref.get("min_stops") is not None and effective_min_stops < pref["min_stops"]:
        return False
    if pref.get("max_price") is not None and total_price > pref["max_price"]:
        return False
    if pref.get("min_price") is not None and total_price < pref["min_price"]:
        return False
    if pref.get("max_duration") is not None and total_duration > pref["max_duration"]:
        return False
    if pref.get("min_duration") is not None and total_duration < pref["min_duration"]:
        return False
    return True


def _compute_rank_score(
    choice: FlightInformation,
    pref: FlightPreference,
    price_min: float,
    price_max: float,
    duration_min: int,
    duration_max: int,
) -> float:
    total_price = _get_total_price(choice)
    total_duration = _get_total_duration(choice)
    is_direct = _is_direct_effective(choice)

    preferred_airlines = pref.get("preferred_airlines") or []
    airline_match = 0
    if preferred_airlines:
        choice_airlines = set(_all_airlines(choice))
        if any(airline in choice_airlines for airline in preferred_airlines):
            airline_match = 1

    price_norm = 0.0 if price_max == price_min else (total_price - price_min) / (price_max - price_min)
    duration_norm = (
        0.0 if duration_max == duration_min else (total_duration - duration_min) / (duration_max - duration_min)
    )
    direct_penalty = 0.0 if is_direct else 0.15
    airline_penalty = 0.0 if airline_match else (0.08 if preferred_airlines else 0.0)
    return 0.55 * price_norm + 0.30 * duration_norm + direct_penalty + airline_penalty


def _attach_booking_url(
    choice: FlightInformation,
    flight_query: FlightQuery,
    progress_id: str | None = None,
    progress_label: str | None = None,
) -> FlightInformation:
    if is_progress_cancelled(progress_id):
        return choice
    if choice.get("booking_url"):
        return choice

    if progress_id and progress_label:
        emit_progress(
            progress_id,
            "preparing_results",
            f"Fetching booking link for {progress_label}...",
        )

    booking_url = _fetch_booking_url_for_choice(choice, flight_query)
    return {**choice, "booking_url": booking_url}


def fetch_booking_url_for_choice(choice: FlightInformation, flight_query: FlightQuery) -> str | None:
    return _attach_booking_url(choice, flight_query).get("booking_url")


def _bounded_concurrency(task_count: int, max_concurrency: int) -> int:
    return max(1, min(task_count, max_concurrency))


def _attach_booking_urls_in_parallel(
    choices: list[FlightInformation],
    flight_query: FlightQuery,
    *,
    max_concurrency: int = DEFAULT_MAX_BOOKING_URL_FETCH_CONCURRENCY,
    progress_id: str | None = None,
) -> list[FlightInformation]:
    if not choices:
        return choices

    ordered_choices: list[FlightInformation | None] = [None] * len(choices)
    worker_count = _bounded_concurrency(len(choices), max_concurrency)
    completed_count = 0

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_index = {}
        for idx, choice in enumerate(choices):
            task_context = copy_request_context()
            future = executor.submit(
                task_context.run,
                _attach_booking_url,
                choice,
                flight_query,
                progress_id,
                f"{choice['from_airport']} -> {choice['to_airport']}",
            )
            future_to_index[future] = idx

        for future in as_completed(future_to_index):
            idx = future_to_index[future]
            try:
                ordered_choices[idx] = future.result()
                if progress_id:
                    completed_count += 1
                    emit_progress(
                        progress_id,
                        "preparing_results",
                        f"Finished booking link check for {choices[idx]['from_airport']} -> {choices[idx]['to_airport']} ({completed_count}/{len(choices)})...",
                    )
            except Exception:
                logger.warning("Booking URL attachment failed", exc_info=True)
                ordered_choices[idx] = choices[idx]

    return [choice for choice in ordered_choices if choice is not None]


def _keep_best_option_per_destination(choices: list[FlightInformation]) -> list[FlightInformation]:
    best_by_destination: dict[str, FlightInformation] = {}
    for choice in choices:
        best_by_destination.setdefault(choice["to_airport"], choice)
    return list(best_by_destination.values())


def _log_choice_segments(prefix: str, segments: list) -> None:
    for idx, segment in enumerate(segments, 1):
        departure = _segment_departure(segment)
        arrival = _segment_arrival(segment)
        logger.debug(
            "    Leg %d:\n"
            "      %s -> %s\n"
            "      depart: %s %s\n"
            "      arrive: %s %s\n"
            "      duration: %s min\n"
            "      flight_no: %s",
            idx,
            _airport_code(_segment_attr(segment, "from_airport")),
            _airport_code(_segment_attr(segment, "to_airport")),
            _date_value(departure),
            _time_value(departure),
            _date_value(arrival),
            _time_value(arrival),
            _segment_duration(segment),
            _segment_flight_number(segment),
        )


def filter_flights_node(state: AgentState) -> AgentState:
    flight_choices = state.get("flight_choices")
    flight_preference = state.get("flight_preference") or {}
    flight_query = state.get("flight_query") or {}
    progress_id = state.get("progress_id")
    is_multi_destination = flight_query.get("is_multi_destination", False)

    if not flight_choices:
        logger.info(
            "No flight choices to filter",
            extra={"choices_count": 0, "filtered_count": 0},
        )
        # Keep upstream search errors (do not wipe them to None).
        return {
            "flight_choices": [],
            "error_message": state.get("error_message"),
        }

    try:
        emit_progress(progress_id, "ranking_results", "Ranking and filtering flight results...")
        logger.info(
            "Filtering flight choices started",
            extra={
                "choices_count": len(flight_choices),
                "trip": flight_query.get("trip"),
            },
        )

        # Page-scrape reference / search-entry cards skip preference filters (no full legs).
        search_entries = [
            choice
            for choice in flight_choices
            if choice.get("dataMode")
            in {
                "flight_search_entry",
                "flight_page_reference",
                "flight_budget_estimate",
                "flight_historical_reference",
                "flight_unavailable",
            }
            or choice.get("quoteStatus")
            in {"search_entry", "estimated", "historical_reference", "unavailable"}
        ]
        live_choices = [choice for choice in flight_choices if choice not in search_entries]
        filtered_choices = [
            choice for choice in live_choices if _matches_preferences(choice, flight_preference)
        ]
        if not filtered_choices and search_entries:
            return {"flight_choices": search_entries, "error_message": None}
        if not filtered_choices:
            logger.warning(
                "No matching flights after preference filters",
                extra={
                    "choices_count": len(flight_choices),
                    "filtered_count": 0,
                    "trip": flight_query.get("trip"),
                },
            )
            # Prefer a Google Flights entry over an empty wall when we still have route/date.
            if flight_query.get("from_airport") and flight_query.get("to_airports"):
                from smartflight.agent.search_flights import _flight_search_entry

                return {
                    "flight_choices": _flight_search_entry(flight_query),
                    "error_message": None,
                }
            return {"flight_choices": [], "error_message": None}

        prices = [_get_total_price(choice) for choice in filtered_choices]
        durations = [_get_total_duration(choice) for choice in filtered_choices]
        price_min = min(prices) if prices else 0.0
        price_max = max(prices) if prices else 0.0
        duration_min = min(durations) if durations else 0
        duration_max = max(durations) if durations else 0

        def sort_key(choice: FlightInformation):
            score = _compute_rank_score(
                choice=choice,
                pref=flight_preference,
                price_min=price_min,
                price_max=price_max,
                duration_min=duration_min,
                duration_max=duration_max,
            )
            return (
                score,
                _get_total_price(choice),
                _get_total_duration(choice),
                0 if _is_direct_effective(choice) else 1,
            )

        sorted_choices = sorted(filtered_choices, key=sort_key)
        if is_multi_destination:
            sorted_choices = _keep_best_option_per_destination(sorted_choices)

        result = {
            **state,
            "flight_choices": sorted_choices,
            "error_message": None,
        }

        logger.debug("=== flight_query ===")
        for key, value in (result.get("flight_query") or {}).items():
            logger.debug("  %s: %s", key, value)

        logger.debug("\n=== flight_preference ===")
        for key, value in (result.get("flight_preference") or {}).items():
            logger.debug("  %s: %s", key, value)

        logger.debug("\n=== flight_choices ===")
        for i, choice in enumerate(result.get("flight_choices") or [], 1):
            logger.debug(
                "\n--- Option %d ---\n"
                "  trip: %s\n"
                "  route: %s -> %s\n"
                "  departure_date: %s",
                i,
                choice["trip"],
                choice["from_airport"],
                choice["to_airport"],
                choice["departure_date"],
            )
            if choice.get("return_date"):
                logger.debug("  return_date: %s", choice["return_date"])

            logger.debug(
                "\n  [Outbound]\n"
                "    airlines: %s\n"
                "    price: %s\n"
                "    duration: %s min\n"
                "    direct: %s",
                choice["airlines"],
                choice["price"],
                choice["duration"],
                choice["is_direct"],
            )
            _log_choice_segments("Outbound", choice.get("flights") or [])

            if choice["trip"] == "round_trip":
                logger.debug(
                    "\n  [Inbound]\n"
                    "    airlines: %s\n"
                    "    price: %s\n"
                    "    duration: %s min\n"
                    "    direct: %s",
                    choice.get("airlines_2"),
                    choice.get("price_2"),
                    choice.get("duration_2"),
                    choice.get("is_direct_2"),
                )
                _log_choice_segments("Inbound", choice.get("flights_2") or [])

        logger.info(
            "Filtering flight choices completed",
            extra={
                "choices_count": len(flight_choices),
                "filtered_count": len(sorted_choices),
                "trip": flight_query.get("trip"),
            },
        )
        return result
    except Exception as exc:
        return {
            "error_message": f"Flight filtering failed: {exc}",
        }
