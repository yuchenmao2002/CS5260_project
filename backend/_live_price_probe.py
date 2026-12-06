"""One-off live probe for verified flight/hotel quotes (not a report file for docs)."""

from __future__ import annotations

from smartflight.agent.search_flights import search_flights_node
from smartflight.services.chat_formatting import format_graph_flight
from smartflight.services.hotel_search import search_hotels
from smartflight.services.quote_store import count_quotes, init_db


def main() -> None:
    init_db()
    print("DB before", count_quotes())

    state = {
        "progress_id": None,
        "trip_brief": {
            "language": "zh",
            "start_date": "2026-12-15",
            "end_date": "2026-12-17",
            "days": 3,
            "destination": "桂林",
            "departure_city": "成都",
        },
        "flight_query": {
            "trip": "round_trip",
            "from_airport": "TFU",
            "from_airports": ["TFU", "CTU"],
            "to_airports": ["KWL"],
            "departure_date": "2026-12-15",
            "return_date": "2026-12-17",
            "passengers": 1,
            "seat_classes": "economy",
        },
    }
    out = search_flights_node(state)
    choices = out.get("flight_choices") or []
    print("choices", len(choices), "err", out.get("error_message"))
    ranked = sorted(
        [c for c in choices if c.get("quoteStatus") == "live_quote"],
        key=lambda c: c.get("price") or 9e9,
    )[:4]
    print("--- TOP4 LIVE TRACE ---")
    for i, c in enumerate(ranked):
        segs = c.get("flights") or []
        segs2 = c.get("flights_2") or []
        evidence = c.get("evidence") or {}
        print(
            f"#{i} price={c.get('price')} currency={c.get('currency')} "
            f"basis={c.get('priceBasis')} status={c.get('quoteStatus')}"
        )
        print(
            f"   route {c.get('outbound_origin')}->{c.get('outbound_destination')} / "
            f"return {c.get('return_origin')}->{c.get('return_destination')}"
        )
        print(
            f"   duration_out={c.get('duration')} "
            f"(flight_only={c.get('duration_flight_only')}) duration_ret={c.get('duration_2')}"
        )
        print(f"   compat={c.get('itineraryCompatibility')} notes={c.get('compatibilityNotes')}")
        print(
            f"   evidence_rt_price={evidence.get('round_trip_total_price')} "
            f"outbound_list={evidence.get('outbound_list_price')}"
        )
        for s in segs:
            print(
                "   OUT",
                s.flight_number_airline_code,
                s.flight_number_numeric,
                s.from_airport.code,
                "->",
                s.to_airport.code,
                s.departure.date,
                s.departure.time,
                "->",
                s.arrival.date,
                s.arrival.time,
                "seg",
                s.duration,
            )
        for s in segs2[:2]:
            print(
                "   RET",
                s.flight_number_airline_code,
                s.flight_number_numeric,
                s.from_airport.code,
                "->",
                s.to_airport.code,
                s.departure.date,
                s.departure.time,
                "->",
                s.arrival.date,
                s.arrival.time,
                "seg",
                s.duration,
            )
        fmt = format_graph_flight(c, i + 1)
        print(
            "   formatted",
            fmt.get("fromAirport"),
            "->",
            fmt.get("toAirport"),
            "price",
            fmt.get("price"),
            fmt.get("currency"),
            "legs",
            [(leg.get("departure"), leg.get("arrival"), leg.get("duration")) for leg in fmt.get("legs") or []],
        )
        print("   bookingUrl", (fmt.get("bookingUrl") or "")[:120])

    print("DB after flights", count_quotes())

    hotels = search_hotels(
        {
            "destination": "桂林",
            "start_date": "2026-12-15",
            "end_date": "2026-12-17",
            "days": 3,
            "travelers": 1,
            "hotel_min_stars": 3,
            "language": "zh",
        }
    )
    h = hotels[0]
    print(
        "HOTEL",
        h.get("quoteStatus"),
        h.get("priceSource"),
        h.get("name"),
        h.get("pricePerNight"),
        h.get("currency"),
        "samples",
        h.get("sampleCount"),
    )
    print(" hotel summary", (h.get("summary") or "")[:240])
    print("DB final", count_quotes())


if __name__ == "__main__":
    main()
