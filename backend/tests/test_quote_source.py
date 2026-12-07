"""Quote providers sit under the existing flight and hotel services."""

from __future__ import annotations

from datetime import date, timedelta

from smartflight.config import settings
from smartflight.services.quote_source import get_quote_provider, record_replay, replay_sample_count


def _soon() -> str:
    return (date.today() + timedelta(days=10)).isoformat()


def _flight_state(origin="AAA", destination="BBB", when=None):
    when = when or _soon()
    return {
        "flight_query": {
            "trip": "one_way",
            "from_airport": origin,
            "from_airports": [origin],
            "to_airports": [destination],
            "departure_date": when,
            "passengers": 1,
            "seat_classes": "economy",
        },
        "trip_brief": {"language": "en"},
    }


def test_mock_flights_are_seeded_labeled_and_not_stored(monkeypatch, tmp_path):
    from smartflight.agent.search_flights import search_flights_node
    from smartflight.services.quote_store import count_quotes

    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SEED", 7)
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    monkeypatch.setattr(settings, "QUOTE_DB_PATH", str(tmp_path / "quotes.sqlite3"))
    first = search_flights_node(_flight_state())
    second = search_flights_node(_flight_state())
    prices = [item["price"] for item in first["flight_choices"]]
    assert prices == [item["price"] for item in second["flight_choices"]]
    assert prices[0] > 0
    assert {item["quoteStatus"] for item in first["flight_choices"]} == {"mock"}
    assert {item["dataMode"] for item in first["flight_choices"]} == {"mock"}
    assert count_quotes() == {"flights": 0, "hotels": 0}


def test_mock_scenarios_do_not_become_live_quotes(monkeypatch):
    from smartflight.agent.search_flights import search_flights_node

    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SEED", 3)
    seen = {}
    for scenario in ("empty", "access_blocked", "timeout", "circuit_open", "missing_price", "partial", "exception"):
        monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", scenario)
        result = search_flights_node(_flight_state())
        cards = result["flight_choices"]
        assert cards
        assert all(card.get("quoteProvider") == "mock" for card in cards)
        assert all(card.get("quoteStatus") != "live_quote" for card in cards)
        seen[scenario] = cards[0]["quoteStatus"]
    assert seen["access_blocked"] == "unavailable"
    assert seen["partial"] == "mock"
    assert get_quote_provider().name == "mock"


def test_live_empty_result_is_not_replaced_by_mock(monkeypatch):
    from smartflight.agent.search_flights import search_flights_node

    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "live")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    monkeypatch.setattr("smartflight.agent.fast_flights.fetcher.get_flights", lambda *args, **kwargs: [])
    monkeypatch.setattr("smartflight.agent.search_flights.get_flights", lambda *args, **kwargs: [])
    result = search_flights_node(_flight_state())
    assert result["flight_choices"]
    assert all(card.get("quoteProvider") != "mock" for card in result["flight_choices"])
    assert all(card.get("dataMode") != "mock" for card in result["flight_choices"])


def test_replay_keeps_original_price_and_date(monkeypatch, tmp_path):
    from smartflight.agent.fast_flights import Passengers, create_query
    from smartflight.agent.fast_flights.querying import FlightQuery as Leg
    from smartflight.agent.search_flights import search_flights_node

    when = "2024-01-15"
    monkeypatch.setattr(settings, "QUOTE_REPLAY_DIR", str(tmp_path))
    query = create_query(
        flights=[Leg(date=when, from_airport="AAA", to_airport="BBB")],
        seat="economy",
        trip="one-way",
        passengers=Passengers(adults=1),
        language="en-US",
        currency="SGD",
    )
    from smartflight.services.quote_source import _flight_query_view

    view = _flight_query_view(query)
    record_replay(
        "flights",
        view,
        {
            "flights": [
                {
                    "price": 432,
                    "airlines": ["SQ"],
                    "segments": [
                        {
                            "origin": "AAA",
                            "destination": "BBB",
                            "date": when,
                            "departure_time": [9, 30],
                            "arrival_time": [12, 0],
                            "duration": 150,
                            "flight_number": "SQ1",
                            "airline_code": "SQ",
                        }
                    ],
                }
            ]
        },
        "2024-01-01T00:00:00+00:00",
    )
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "replay")
    result = search_flights_node(_flight_state(when=when))
    card = result["flight_choices"][0]
    assert card["price"] == 432
    assert card["departure_date"] == when
    assert card["quoteStatus"] == "historical_reference"
    assert card["dataMode"] == "flight_historical_reference"
    assert card["evidence"]["collected_at"] == "2024-01-01T00:00:00+00:00"
    assert replay_sample_count() == 1


def test_mock_hotels_follow_the_query_and_filter_keeps_mock_prices(monkeypatch):
    from smartflight.agent.filter_flights import filter_flights_node
    from smartflight.agent.search_flights import search_flights_node
    from smartflight.services.chat_formatting import format_graph_flight
    from smartflight.services.hotel_search import search_hotels

    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SEED", 11)
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    stay = _soon()
    leave = (date.today() + timedelta(days=12)).isoformat()
    hotels = search_hotels(
        {
            "destination": "Sample City",
            "start_date": stay,
            "end_date": leave,
            "check_in": stay,
            "check_out": leave,
            "travelers": 2,
            "language": "en",
        }
    )
    assert hotels
    assert all(item["dataMode"] == "mock" for item in hotels)
    assert all("Sample City" in item["name"] for item in hotels)
    assert hotels[0]["checkIn"] == stay
    searched = search_flights_node(_flight_state())
    ranked = filter_flights_node(
        {"flight_choices": searched["flight_choices"], "flight_query": _flight_state()["flight_query"], "flight_preference": {}}
    )
    prices = sorted(item["price"] for item in ranked["flight_choices"])
    assert prices == sorted(item["price"] for item in searched["flight_choices"])
    assert ranked["flight_choices"][0]["quoteStatus"] == "mock"
    formatted = format_graph_flight(ranked["flight_choices"][0], 1)
    assert formatted["quoteStatus"] == "mock"
    assert formatted["dataMode"] == "mock"
    assert formatted["price"] == ranked["flight_choices"][0]["price"]


def test_mock_candidates_are_distinguishable_for_pref_filters(monkeypatch):
    from smartflight.agent.filter_flights import filter_flights_node
    from smartflight.agent.search_flights import search_flights_node
    from smartflight.services.hotel_search import search_hotels

    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SEED", 0)
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    stay = _soon()
    leave = (date.today() + timedelta(days=12)).isoformat()
    hotels = search_hotels(
        {
            "destination": "Beijing",
            "start_date": stay,
            "end_date": leave,
            "check_in": stay,
            "check_out": leave,
            "travelers": 1,
            "language": "zh",
        }
    )
    assert len(hotels) >= 4
    assert {h.get("currency") for h in hotels} == {"CNY"}
    stars = {float(h["stars"]) for h in hotels if h.get("stars") is not None}
    assert 5.0 in stars and 4.0 in stars and 3.0 in stars
    prices = [float(h["pricePerNight"]) for h in hotels if h.get("pricePerNight") is not None]
    assert any(p <= 900 for p in prices) and any(p > 900 for p in prices)
    assert any(p <= 500 for p in prices)
    assert any(float(h.get("guestRating") or 0) >= 5 and float(h.get("stars") or 0) < 5 for h in hotels)

    searched = search_flights_node(_flight_state())
    choices = searched["flight_choices"]
    assert len(choices) >= 3
    stop_counts = sorted(
        max(0, len(item.get("flights") or []) - 1) for item in choices
    )
    assert stop_counts == [0, 1, 2]
    direct_only = filter_flights_node(
        {
            "flight_choices": choices,
            "flight_query": _flight_state()["flight_query"],
            "flight_preference": {"direct_only": True},
        }
    )["flight_choices"]
    assert direct_only and all(max(0, len(c.get("flights") or []) - 1) == 0 for c in direct_only)
    one_stop = filter_flights_node(
        {
            "flight_choices": choices,
            "flight_query": _flight_state()["flight_query"],
            "flight_preference": {"max_stops": 1},
        }
    )["flight_choices"]
    assert one_stop and all(max(0, len(c.get("flights") or []) - 1) <= 1 for c in one_stop)


def test_mock_provider_ignores_live_flight_horizon(monkeypatch):
    from smartflight.agent.search_flights import search_flights_node, within_live_flight_horizon
    from smartflight.services.temporal import resolve_date_pair

    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    far = (date.today() + timedelta(days=120)).isoformat()
    assert within_live_flight_horizon(far, today=date.today())
    result = search_flights_node(_flight_state(when=far))
    assert result["flight_choices"]
    assert all(card.get("quoteStatus") == "mock" for card in result["flight_choices"])
    assert all((card.get("flights") or []) for card in result["flight_choices"])

    pair = resolve_date_pair(
        start_absolute=far,
        time_context={"current_date": date.today().isoformat(), "timezone": "Asia/Singapore"},
        role="flight",
    )
    assert pair.error is None
    assert not pair.needs_clarification
