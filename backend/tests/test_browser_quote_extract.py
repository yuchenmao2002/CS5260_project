"""Offline extraction tests using real page text samples (no network)."""

from smartflight.services.browser_quote.extract_flights import _parse_visible_flight_cards
from smartflight.services.browser_quote.extract_hotels import _parse_visible_hotel_cards

HOTEL_VISIBLE = """
Explore
Hotels
Sponsored·Guilin hotels
O.Live Social
€33
Booking.com
4.5/5
(8)
Free cancellation · Free Wi-Fi
Yangshuo Green Lotus Hotel
€38
Agoda
4.2/5
(59)
· 5-star hotel
Free cancellation · Pool
Jora Hotel
€153
Trip.com
5.0/5
(2)
· 5-star hotel
Under €25
4+ rating
"""

FLIGHT_VISIBLE = """
Top departing flights
Sorted by top flights
11:20 AM
–
6:45 PM
Shandong
7 hr 25 min
TFU–KWL
1 stop
2 hr 35 min TNA
245 kg CO2e
+145% emissions
CN¥8,180
round trip
10:10 PM
–
11:15 AM+1
Shandong
13 hr 5 min
TFU–KWL
1 stop
8 hr 5 min TNA
CN¥8,180
round trip
9:50 AM
–
11:40 AM
Air China
1 hr 50 min
TFU–KWL
Nonstop
Price unavailable
"""


def test_hotel_cards_bind_price_to_name():
    quotes = _parse_visible_hotel_cards(
        HOTEL_VISIBLE,
        check_in="2026-12-15",
        check_out="2026-12-17",
        adults=1,
        rooms=1,
        limit=5,
    )
    names = [q.name for q in quotes]
    assert "O.Live Social" in names
    assert "Yangshuo Green Lotus Hotel" in names
    assert "Under €25" not in names
    assert "4+ rating" not in names
    live = {q.name: q for q in quotes}
    assert live["O.Live Social"].price == 33
    assert live["O.Live Social"].currency == "EUR"
    assert live["O.Live Social"].offer_platform == "Booking.com"
    assert live["Yangshuo Green Lotus Hotel"].stars == 5.0
    assert live["Yangshuo Green Lotus Hotel"].guest_rating == 4.2


def test_flight_cards_duration_stops_and_incomplete_rt():
    quotes = _parse_visible_flight_cards(
        FLIGHT_VISIBLE,
        origin="TFU",
        destination="KWL",
        depart_date="2026-12-09",
        seat_class="economy",
        trip="round_trip",
        looking_at_outbound_rt=True,
        limit=5,
    )
    assert len(quotes) >= 2
    first = quotes[0]
    assert first.airline == "Shandong"
    assert first.duration_minutes == 445
    assert first.stops == 1
    assert first.stop_airports == ["TNA"]
    assert first.price == 8180
    assert first.currency == "CNY"
    assert first.round_trip_complete is False
    assert first.itinerary_role == "outbound_candidate"
    assert first.price_covers == "round_trip_estimate"
    air = next(q for q in quotes if q.airline == "Air China")
    assert air.stops == 0
    assert air.price is None
