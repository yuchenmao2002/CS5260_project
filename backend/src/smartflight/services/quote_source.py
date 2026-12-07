"""Flight and hotel quote sources.

Live uses the existing Google Flights client and hotel fetchers.
Replay reads previously stored successful responses without changing their dates or prices.
Mock builds deterministic fixtures from the query itself.

Production live failures never fall through to Mock.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from smartflight.config import settings

logger = logging.getLogger(__name__)

SCENARIOS = {
    "success",
    "empty",
    "access_blocked",
    "timeout",
    "circuit_open",
    "missing_price",
    "partial",
    "exception",
}
FAILURES = {"access_blocked", "timeout", "circuit_open", "exception"}


class QuoteSourceError(Exception):
    def __init__(self, failure: str, source: str):
        super().__init__(failure)
        self.failure = failure
        self.source = source


@dataclass
class FlightFetch:
    source: str
    flights: list = field(default_factory=list)
    failure: str | None = None
    collected_at: str | None = None
    query: dict = field(default_factory=dict)


@dataclass
class HotelFetch:
    source: str
    hotels: list = field(default_factory=list)
    failure: str | None = None
    collected_at: str | None = None
    query: dict = field(default_factory=dict)


def get_quote_provider():
    name = getattr(settings, "QUOTE_PROVIDER", "mock")
    if name == "live":
        return LiveQuoteProvider()
    if name == "replay":
        return ReplayQuoteProvider()
    return MockQuoteProvider()


def _replay_dir() -> Path:
    override = getattr(settings, "QUOTE_REPLAY_DIR", None)
    if override:
        return Path(override)
    return settings.PROJECT_ROOT / "backend" / "data" / "quote_replay"


def _query_key(payload: dict) -> str:
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def _flight_query_view(query) -> dict:
    legs = []
    for leg in getattr(query, "flight_data", None) or []:
        origin = getattr(getattr(leg, "from_airport", None), "airport", None)
        destination = getattr(getattr(leg, "to_airport", None), "airport", None)
        legs.append(
            {
                "date": getattr(leg, "date", None),
                "origin": origin,
                "destination": destination,
            }
        )
    return {
        "legs": legs,
        "currency": getattr(query, "currency", None) or "USD",
        "passengers": len(getattr(query, "passengers", None) or []) or 1,
    }


def _seeded(key: str) -> random.Random:
    digest = hashlib.sha256(f"{getattr(settings, 'QUOTE_MOCK_SEED', 0)}:{key}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:12], 16))


def _scenario() -> str:
    name = getattr(settings, "QUOTE_MOCK_SCENARIO", "success") or "success"
    return name if name in SCENARIOS else "success"


class LiveQuoteProvider:
    name = "live"

    def fetch_flights(self, query) -> FlightFetch:
        from smartflight.agent.fast_flights import get_flights

        flights = list(get_flights(query) or [])
        collected = datetime.now(timezone.utc).isoformat()
        view = _flight_query_view(query)
        if getattr(settings, "QUOTE_REPLAY_RECORD", False) and flights:
            record_replay("flights", view, {"flights": [_public_flight(item) for item in flights]}, collected)
        return FlightFetch(source="live", flights=flights, collected_at=collected, query=view)

    def fetch_hotels(self, brief: dict) -> HotelFetch:
        return HotelFetch(source="live", query=_hotel_query(brief))


class ReplayQuoteProvider:
    name = "replay"

    def fetch_flights(self, query) -> FlightFetch:
        view = _flight_query_view(query)
        sample = _load_replay("flights", view)
        if not sample:
            return FlightFetch(source="replay", failure="empty", query=view)
        body = sample.get("payload") or {}
        return FlightFetch(
            source="replay",
            flights=[_flight_from_record(item) for item in body.get("flights") or []],
            collected_at=sample.get("collected_at"),
            query=sample.get("query") or view,
        )

    def fetch_hotels(self, brief: dict) -> HotelFetch:
        view = _hotel_query(brief)
        sample = _load_replay("hotels", view)
        if not sample:
            return HotelFetch(source="replay", failure="empty", query=view)
        body = sample.get("payload") or {}
        hotels = []
        for item in body.get("hotels") or []:
            card = dict(item)
            card["quoteProvider"] = "replay"
            card["quoteStatus"] = "historical_reference"
            card["dataMode"] = "hotel_historical_reference"
            card["priceSource"] = "replay"
            hotels.append(card)
        return HotelFetch(
            source="replay",
            hotels=hotels,
            collected_at=sample.get("collected_at"),
            query=sample.get("query") or view,
        )


class MockQuoteProvider:
    name = "mock"

    def fetch_flights(self, query) -> FlightFetch:
        view = _flight_query_view(query)
        scenario = _scenario()
        if scenario in FAILURES:
            return FlightFetch(source="mock", failure=scenario, query=view)
        if scenario == "empty":
            return FlightFetch(source="mock", flights=[], query=view)
        flights = _mock_flights(view, missing_price=scenario == "missing_price", partial=scenario == "partial")
        return FlightFetch(
            source="mock",
            flights=flights,
            collected_at="mock",
            query=view,
        )

    def fetch_hotels(self, brief: dict) -> HotelFetch:
        view = _hotel_query(brief)
        scenario = _scenario()
        if scenario in FAILURES:
            return HotelFetch(source="mock", failure=scenario, query=view)
        if scenario == "empty":
            return HotelFetch(source="mock", hotels=[], query=view)
        return HotelFetch(
            source="mock",
            hotels=_mock_hotels(view, missing_price=scenario == "missing_price", partial=scenario == "partial"),
            collected_at="mock",
            query=view,
        )


def record_replay(kind: str, query: dict, payload: dict, collected_at: str) -> Path:
    """Store a successful live capture. Dates and prices are written unchanged."""
    folder = _replay_dir() / kind
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{_query_key(query)}.json"
    path.write_text(
        json.dumps(
            {
                "kind": kind,
                "collected_at": collected_at,
                "source": "live_capture",
                "query": query,
                "payload": payload,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return path


def replay_sample_count() -> int:
    folder = _replay_dir()
    if not folder.exists():
        return 0
    return len(list(folder.glob("*/*.json")))


def _load_replay(kind: str, query: dict) -> dict | None:
    path = _replay_dir() / kind / f"{_query_key(query)}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _hotel_query(brief: dict) -> dict:
    return {
        "destination": (brief.get("destination") or "").strip(),
        "check_in": brief.get("check_in") or brief.get("start_date"),
        "check_out": brief.get("check_out") or brief.get("end_date"),
        "travelers": int(brief.get("travelers") or 1),
        "rooms": int(brief.get("hotel_rooms") or 1),
        "area": brief.get("hotel_area"),
    }


def _public_flight(item) -> dict:
    segments = []
    for leg in item.flights or []:
        segments.append(
            {
                "origin": getattr(getattr(leg, "from_airport", None), "code", None),
                "destination": getattr(getattr(leg, "to_airport", None), "code", None),
                "date": _date_text(getattr(getattr(leg, "departure", None), "date", None)),
                "departure_time": list(getattr(getattr(leg, "departure", None), "time", None) or []),
                "arrival_time": list(getattr(getattr(leg, "arrival", None), "time", None) or []),
                "duration": leg.duration,
                "flight_number": leg.flight_number,
                "airline_code": leg.flight_number_airline_code,
            }
        )
    return {
        "price": item.price,
        "currency_hint": None,
        "airlines": list(item.airlines or []),
        "segments": segments,
    }


def _date_text(value) -> str | None:
    if not value or len(value) < 3:
        return None
    year, month, day = value[:3]
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def _flight_from_record(item: dict):
    from smartflight.agent.fast_flights.model import Airport, CarbonEmission, Flights, SimpleDatetime, SingleFlight

    segments = []
    for leg in item.get("segments") or []:
        date = str(leg.get("date") or "1970-01-01")
        year, month, day = [int(part) for part in date.split("-")[:3]]
        depart = leg.get("departure_time") or [8, 0]
        arrive = leg.get("arrival_time") or [11, 0]
        segments.append(
            SingleFlight(
                from_airport=Airport(name=leg.get("origin") or "", code=leg.get("origin") or ""),
                to_airport=Airport(name=leg.get("destination") or "", code=leg.get("destination") or ""),
                departure=SimpleDatetime(date=(year, month, day), time=(int(depart[0]), int(depart[1]))),
                arrival=SimpleDatetime(date=(year, month, day), time=(int(arrive[0]), int(arrive[1]))),
                duration=int(leg.get("duration") or 60),
                plane_type="replay",
                flight_number=leg.get("flight_number"),
                flight_number_airline_code=leg.get("airline_code"),
                flight_number_numeric=None,
            )
        )
    return Flights(
        type="replay",
        price=int(item.get("price") or 0),
        airlines=list(item.get("airlines") or []),
        flights=segments,
        carbon=CarbonEmission(typical_on_route=0, emission=0),
    )


def _mock_segment(
    *,
    origin: str,
    destination: str,
    year: int,
    month: int,
    day: int,
    depart_hour: int,
    duration: int,
    code: str,
    number: int,
):
    from smartflight.agent.fast_flights.model import Airport, SimpleDatetime, SingleFlight

    return SingleFlight(
        from_airport=Airport(name=origin, code=origin),
        to_airport=Airport(name=destination, code=destination),
        departure=SimpleDatetime(date=(year, month, day), time=(depart_hour % 24, 0)),
        arrival=SimpleDatetime(
            date=(year, month, day),
            time=((depart_hour + max(1, duration // 60)) % 24, 0),
        ),
        duration=duration,
        plane_type="mock",
        flight_number=f"{code}{number}",
        flight_number_airline_code=code,
        flight_number_numeric=str(number),
    )


def _mock_flights(view: dict, *, missing_price: bool, partial: bool) -> list:
    """Build distinguishable stop profiles: direct, 1 stop, 2 stops (HTML P06 / filter checks)."""
    from smartflight.agent.fast_flights.model import CarbonEmission, Flights

    legs = view.get("legs") or [{}]
    leg = legs[0]
    origin = leg.get("origin") or "AAA"
    destination = leg.get("destination") or "BBB"
    date = str(leg.get("date") or "1970-01-01")
    year, month, day = [int(part) for part in date.split("-")[:3]]
    rng = _seeded(json.dumps(view, sort_keys=True, default=str))
    via_a = "HKG" if origin not in {"HKG", "SIN"} and destination not in {"HKG", "SIN"} else "ICN"
    via_b = "SIN" if via_a != "SIN" and origin != "SIN" and destination != "SIN" else "NRT"
    # Fixed shapes so direct / 1-stop / 2-stop filters can be proven; seed only nudges price.
    profiles = [
        {"stops": 0, "code": "CA", "base": 520, "hour": 8, "path": [origin, destination]},
        {"stops": 1, "code": "MU", "base": 380, "hour": 10, "path": [origin, via_a, destination]},
        {"stops": 2, "code": "CZ", "base": 290, "hour": 6, "path": [origin, via_a, via_b, destination]},
    ]
    if partial:
        profiles = profiles[:2]
    built = []
    for index, profile in enumerate(profiles):
        code = profile["code"]
        price = 0 if missing_price or (partial and index == 1) else int(profile["base"] + rng.randrange(0, 25))
        path = profile["path"]
        segments = []
        hour = profile["hour"]
        for hop, (frm, to) in enumerate(zip(path, path[1:])):
            segments.append(
                _mock_segment(
                    origin=frm,
                    destination=to,
                    year=year,
                    month=month,
                    day=day,
                    depart_hour=hour + hop * 3,
                    duration=95 + hop * 40,
                    code=code,
                    number=100 + index * 10 + hop,
                )
            )
        built.append(
            Flights(
                type="mock",
                price=int(price),
                airlines=[code],
                flights=segments,
                carbon=CarbonEmission(typical_on_route=0, emission=0),
            )
        )
    return built


def _mock_hotels(view: dict, *, missing_price: bool, partial: bool) -> list[dict]:
    """Build distinguishable hotel cards for star / budget / rating-vs-star checks (HTML C04/P05)."""
    from smartflight.services.hotel_google import google_hotels_search_url
    from urllib.parse import urlencode

    destination = view.get("destination") or "destination"
    check_in = view.get("check_in")
    check_out = view.get("check_out")
    travelers = int(view.get("travelers") or 1)
    rooms = int(view.get("rooms") or 1)
    google_url = google_hotels_search_url(destination, check_in, check_out, travelers)
    booking_url = (
        "https://www.booking.com/searchresults.html?"
        + urlencode(
            {
                "ss": destination,
                "group_adults": travelers,
                "no_rooms": rooms,
                **({"checkin": check_in} if check_in else {}),
                **({"checkout": check_out} if check_out else {}),
            }
        )
    )
    searched_at = datetime.now(timezone.utc).isoformat()
    # Keep CNY so 测试甲/乙 budget assertions are checkable without FX ambiguity.
    templates = [
        {
            "id": "mock-hotel-5star-cap",
            "name": f"Five Star Cap at {destination}",
            "stars": 5.0,
            "guestRating": 4.6,
            "pricePerNight": 880.0,
            "summary": "Mock 5-star hotel within 900 CNY/night",
        },
        {
            "id": "mock-hotel-5star-over",
            "name": f"Five Star Over at {destination}",
            "stars": 5.0,
            "guestRating": 4.8,
            "pricePerNight": 1200.0,
            "summary": "Mock 5-star hotel above 900 CNY/night",
        },
        {
            "id": "mock-hotel-4star-value",
            "name": f"Four Star Value at {destination}",
            "stars": 4.0,
            "guestRating": 4.5,
            "pricePerNight": 480.0,
            "summary": "Mock 4-star hotel within 500 CNY/night",
        },
        {
            "id": "mock-hotel-rating5-not-5star",
            "name": f"High Rated Boutique at {destination}",
            "stars": 3.0,
            "guestRating": 5.0,
            "pricePerNight": 650.0,
            "summary": "Mock non-5-star hotel with guest rating 5.0",
        },
    ]
    if partial:
        templates = templates[:2]
    cards = []
    for index, template in enumerate(templates):
        price = None if missing_price or (partial and index == 1) else template["pricePerNight"]
        cards.append(
            {
                "id": template["id"],
                "name": template["name"],
                "area": view.get("area"),
                "pricePerNight": price,
                "currency": "CNY",
                "priceBasis": "per_night",
                "stars": template["stars"],
                "starsSource": "mock_listing",
                "guestRating": template["guestRating"],
                "quoteProvider": "mock",
                "quoteStatus": "mock" if price else "unavailable",
                "dataMode": "mock",
                "priceSource": "mock",
                "checkIn": check_in,
                "checkOut": check_out,
                "travelers": travelers,
                "bookingUrl": google_url,
                "googleHotelsUrl": google_url,
                "bookingComUrl": booking_url,
                "sourceUrl": google_url,
                "searchedAt": searched_at,
                "summary": template["summary"] if price else "Mock hotel quote missing a price",
            }
        )
    return cards


def label_flight_choice(choice: dict, source: str, *, failure: str | None = None) -> dict:
    choice["quoteProvider"] = source
    if source == "live":
        return choice
    if source == "replay":
        choice["dataMode"] = "flight_historical_reference"
        choice["quoteStatus"] = "historical_reference"
        choice["priceSource"] = "replay"
        return choice
    choice["dataMode"] = "mock"
    choice["priceSource"] = "mock"
    choice["quoteStatus"] = "unavailable" if failure or not choice.get("price") else "mock"
    if failure:
        choice["summary"] = f"Mock quote source returned {failure}."
        choice["price"] = 0.0
    return choice


def failure_flight_card(view: dict, source: str, failure: str) -> dict:
    leg = (view.get("legs") or [{}])[0]
    return label_flight_choice(
        {
            "trip": "one_way" if len(view.get("legs") or []) < 2 else "round_trip",
            "from_airport": leg.get("origin"),
            "to_airport": leg.get("destination"),
            "departure_date": leg.get("date"),
            "return_date": (view.get("legs") or [{}, {}])[1].get("date") if len(view.get("legs") or []) > 1 else None,
            "price": 0.0,
            "currency": view.get("currency"),
            "flights": [],
            "airlines": [],
            "is_direct": False,
        },
        source,
        failure=failure,
    )


def failure_hotel_card(view: dict, source: str, failure: str) -> dict:
    from smartflight.services.hotel_google import google_hotels_search_url

    status = "historical_reference" if source == "replay" else "unavailable"
    mode = "hotel_historical_reference" if source == "replay" else "mock"
    destination = view.get("destination") or "hotel"
    google_url = google_hotels_search_url(
        destination,
        view.get("check_in"),
        view.get("check_out"),
        int(view.get("travelers") or 1),
    )
    return {
        "id": f"{source}-hotel-failure",
        "name": destination,
        "quoteProvider": source,
        "quoteStatus": status if source == "replay" else "unavailable",
        "dataMode": mode,
        "priceSource": source,
        "pricePerNight": None,
        "currency": None,
        "checkIn": view.get("check_in"),
        "checkOut": view.get("check_out"),
        "travelers": view.get("travelers"),
        "bookingUrl": google_url,
        "googleHotelsUrl": google_url,
        "sourceUrl": google_url,
        "searchedAt": datetime.now(timezone.utc).isoformat(),
        "summary": f"{source} quote source returned {failure}.",
    }
