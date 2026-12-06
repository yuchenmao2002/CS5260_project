"""Typed results for Browser Quote Service — no invented prices."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


FailureKind = Literal[
    "success",
    "consent_required",
    "consent",
    "no_results",
    "price_unavailable",
    "access_blocked",
    "access_restricted",
    "timeout",
    "parse_error",
    "browser_error",
    "incomplete_round_trip",
    "circuit_open",
]


@dataclass
class HotelQuote:
    name: str
    entity_id: str | None = None
    stars: float | None = None  # property class, not guest rating
    guest_rating: float | None = None
    area: str | None = None
    price: float | None = None
    currency: str | None = None
    price_unit: str | None = None  # per_night | stay_total | unknown
    tax_included: bool | None = None
    check_in: str | None = None
    check_out: str | None = None
    adults: int | None = None
    rooms: int | None = None
    offer_platform: str | None = None
    detail_url: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FlightQuote:
    airline: str | None = None
    flight_numbers: list[str] = field(default_factory=list)
    origin: str | None = None
    destination: str | None = None
    depart_date: str | None = None
    arrive_date: str | None = None
    depart_time: str | None = None
    arrive_time: str | None = None
    arrive_day_offset: int = 0
    stops: int | None = None
    stop_airports: list[str] = field(default_factory=list)
    duration_minutes: int | None = None
    seat_class: str | None = None
    price: float | None = None
    currency: str | None = None
    price_unit: str | None = None  # per_person
    # outbound_candidate | return_candidate | one_way | full_round_trip
    itinerary_role: str = "one_way"
    # How much of an RT fare the listed price covers when role is outbound_candidate.
    price_covers: str | None = None  # round_trip_estimate | one_way | unknown
    round_trip_complete: bool = False
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QuoteFetchResult:
    ok: bool
    kind: str  # hotels | flights
    url: str
    elapsed_s: float
    headless: bool
    consent: str | None = None  # rejected_nonessential | accepted_all | none | failed
    quotes: list[dict[str, Any]] = field(default_factory=list)
    failure: FailureKind | None = None
    message: str | None = None
    visible_excerpt: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
