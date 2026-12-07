"""Regression: local 5A, flight horizon, verified quotes only."""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import patch

from smartflight.agent.search_flights import (
    _reference_entry,
    _flight_search_entry,
    _wall_clock_minutes,
    within_live_flight_horizon,
)
from smartflight.config import settings
from smartflight.services.hotel_search import search_hotels
from smartflight.services.quote_store import init_db, save_hotel_quote, count_quotes
from smartflight.services.scenic_5a import catalog_meta, search_scenic_5a
from smartflight.services.trip_context import sync_trip_dates


class _FakeDT:
    def __init__(self, d, t):
        self.date = d
        self.time = t


class _FakeSeg:
    def __init__(self, dep, arr, duration):
        self.departure = _FakeDT(*dep)
        self.arrival = _FakeDT(*arr)
        self.duration = duration


def test_local_5a_catalog_available_without_mct_http():
    meta = catalog_meta()
    assert meta.get("available") is True
    with patch("httpx.Client") as client_cls:
        cards = search_scenic_5a({"destination": "张家界", "scenic_5a_only": True, "language": "zh"})
        client_cls.assert_not_called()
    assert cards
    assert any(c.get("is5A") for c in cards if not c.get("informational"))


def test_local_5a_seed_restores_wiki_and_map():
    cards = search_scenic_5a(
        {"destination": "北京", "scenic_query": "故宫博物院", "scenic_5a_only": True, "language": "zh"}
    )
    palace = next(c for c in cards if "故宫" in (c.get("name") or ""))
    assert palace.get("wikiUrl") and palace.get("mapUrl")
    assert palace.get("latitude") is not None


def test_province_5a_list_skips_live_wikipedia_crawl():
    """Province lists match many sites; must not serially hit Wikipedia per card."""
    with patch(
        "smartflight.services.wikipedia_entity.resolve_wikipedia_entity"
    ) as resolve_wiki:
        cards = search_scenic_5a(
            {
                "destination": "浙江",
                "scenic_region": "浙江",
                "scenic_5a_only": True,
                "language": "zh",
            }
        )
        resolve_wiki.assert_not_called()
    scenic = [c for c in cards if c.get("is5A") and not c.get("informational")]
    assert len(scenic) > 3


def test_sichuan_province_flights_use_chengdu_hubs_only():
    """Province 5A + Chengdu itinerary must not crawl every Sichuan airport (PZI…)."""
    from smartflight.services.trip_flight_bridge import (
        airports_for_city,
        clear_airport_cache,
        enrich_flight_state_from_trip,
        flight_destination_city,
    )

    clear_airport_cache()
    assert airports_for_city("四川", allow_llm=False) == ["CTU", "TFU"]

    brief = {
        "destination": "四川",
        "departure_city": "北京",
        "start_date": "2025-12-15",
        "end_date": "2025-12-17",
        "travelers": 1,
    }
    itinerary = {
        "destination": "成都+都江堰+青城山",
        "summary": "成都市区经典与熊猫、古堰水利工程、青城山幽静冬日",
        "days": [{"title": "成都市区经典文化初探"}],
    }
    assert flight_destination_city(brief, {"itinerary_plan": itinerary}) == "成都"

    enriched = enrich_flight_state_from_trip(
        {
            "travel_intent": {"wants_flights": True, "wants_hotels": True},
            "trip_brief": brief,
            "itinerary_plan": itinerary,
            "history": [],
            "user_input": "我1个人从北京出发，查机票和酒店",
            "flight_query": {
                "from_airport": "PEK",
                "to_airports": ["CTU", "PZI", "XIC", "NAO"],
                "departure_date": "2025-12-15",
                "return_date": "2025-12-17",
                "trip": "round_trip",
                "passengers": 1,
            },
        }
    )
    assert enriched.get("clarification") is None
    assert enriched["flight_query"]["to_airports"] == ["CTU", "TFU"]
    assert "PZI" not in enriched["flight_query"]["to_airports"]


def test_flight_horizon_boundary_inclusive_30_days(monkeypatch):
    today = date(2026, 4, 1)
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "live")
    assert settings.FLIGHT_LIVE_SEARCH_HORIZON_DAYS == 30
    assert within_live_flight_horizon((today + timedelta(days=30)).isoformat(), today=today)
    assert not within_live_flight_horizon((today + timedelta(days=31)).isoformat(), today=today)
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    assert within_live_flight_horizon((today + timedelta(days=120)).isoformat(), today=today)


def test_flight_search_entry_url_carries_airports_and_dates():
    entries = _flight_search_entry(
        {
            "trip": "round_trip",
            "from_airport": "SIN",
            "to_airports": ["PKX"],
            "departure_date": "2026-12-01",
            "return_date": "2026-12-08",
            "passengers": 2,
            "seat_class": "economy",
        }
    )
    assert entries[0]["dataMode"] == "flight_search_entry"
    assert "google.com/travel/flights" in (entries[0]["booking_url"] or "")


def test_wall_clock_duration_includes_layover():
    segs = [
        _FakeSeg(((2026, 12, 15), (20, 15)), ((2026, 12, 15), (23, 0)), 165),
        _FakeSeg(((2026, 12, 16), (8, 0)), ((2026, 12, 16), (9, 50)), 110),
    ]
    assert _wall_clock_minutes(segs) == 815  # 13h35m, not 275
    assert sum(s.duration for s in segs) == 275


def test_hotel_unavailable_without_verified_history(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_DB_PATH", str(tmp_path / "empty_quotes.sqlite3"))
    monkeypatch.setattr(
        "smartflight.services.hotel_search._try_playwright_hotel_quote",
        lambda brief: None,
    )
    monkeypatch.setattr(
        "smartflight.services.hotel_search._try_live_hotel_quote",
        lambda brief: None,
    )
    hotels = search_hotels(
        {
            "destination": "桂林",
            "start_date": "2026-05-01",
            "days": 3,
            "travelers": 2,
            "hotel_min_stars": 3,
            "language": "zh",
        }
    )
    assert len(hotels) == 1
    assert hotels[0]["quoteStatus"] == "unavailable"
    assert hotels[0]["pricePerNight"] is None
    assert hotels[0]["priceLow"] is None
    # Must NOT show the old artificial CNY 220–450 band.
    assert "220" not in (hotels[0].get("summary") or "")
    assert hotels[0]["googleHotelsUrl"]
    assert hotels[0]["bookingComUrl"]


def test_hotel_historical_from_verified_store_only(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_DB_PATH", str(tmp_path / "quotes.sqlite3"))
    init_db()
    save_hotel_quote(
        source="google_hotels_html",
        query={"destination": "桂林", "check_in": "2026-04-01"},
        destination="桂林",
        hotel_name="测试酒店A",
        price_per_night=368.0,
        currency="CNY",
        price_basis="per_room_night",
        evidence={"raw": {"price": 368}, "retrieved_at": "2026-04-01T00:00:00+00:00"},
        check_in="2026-04-01",
        check_out="2026-04-03",
        stars=3.0,
        entity_id="hotel-a",
    )
    from smartflight.services.price_estimate import hotel_reference_card

    card = hotel_reference_card(
        {"destination": "桂林", "start_date": "2026-05-01", "days": 3, "hotel_min_stars": 3, "language": "zh"}
    )
    assert card["quoteStatus"] == "historical_reference"
    assert card["priceLow"] == 368.0
    assert card["priceHigh"] == 368.0  # single sample → point, not invented band
    assert card["sampleCount"] == 1


def test_flight_reference_no_invented_price(monkeypatch):
    monkeypatch.setattr(
        "smartflight.services.price_estimate.find_flight_history",
        lambda **kwargs: [],
    )
    choices = _reference_entry(
        {
            "trip": "one_way",
            "from_airport": "SIN",
            "to_airports": ["TYO"],
            "departure_date": "2026-12-20",
            "passengers": 1,
            "seat_class": "economy",
        },
        language="en",
    )
    assert choices[0]["quoteStatus"] == "unavailable"
    assert choices[0].get("priceLow") is None
    assert choices[0]["booking_url"]


def test_sync_trip_dates_three_days_two_nights():
    brief = {"start_date": "2026-02-10", "days": 3, "language": "zh"}
    sync_trip_dates(brief)
    assert brief["nights"] == 2
    assert brief["end_date"] == "2026-02-12"


def test_multi_airport_city_includes_chinese_alias():
    from smartflight.services.trip_flight_bridge import airports_for_city, clear_airport_cache

    clear_airport_cache()
    assert airports_for_city("Chengdu", allow_llm=False) == ["CTU", "TFU"]
    assert airports_for_city("成都", allow_llm=False) == ["CTU", "TFU"]


def test_itinerary_plan_path_makes_zero_web_calls(monkeypatch):
    from smartflight.deprecated.agent.plan_trip import plan_trip_node

    def boom(*args, **kwargs):
        raise AssertionError(f"unexpected web call: {args[:1]} {kwargs}")

    monkeypatch.setattr("smartflight.deprecated.services.attractions.search_attractions", boom)
    monkeypatch.setattr("smartflight.deprecated.services.attractions._wikipedia_geosearch", boom)
    monkeypatch.setattr("smartflight.services.geo_resolver.resolve_destination", boom)
    monkeypatch.setattr("smartflight.services.live_search.search_web", boom)
    monkeypatch.setattr(
        "smartflight.deprecated.agent.plan_trip.build_itinerary",
        lambda brief, attractions=None, **kwargs: {
            "destination": brief.get("destination"),
            "summary": "outline",
            "days": [{"day": 1, "title": "D1", "morning": "A", "afternoon": "B", "evening": "C"}],
            "dataMode": "llm_suggestion",
            "searchedAt": "t",
        },
    )
    result = plan_trip_node(
        {
            "progress_id": None,
            "user_input": "帮我规划张家界三日游",
            "travel_intent": {
                "wants_flights": False,
                "wants_hotels": True,
                "wants_itinerary": True,
                "wants_attractions": False,
            },
            "trip_brief": {"destination": "张家界", "start_date": "2026-05-01", "days": 3, "language": "zh"},
        }
    )
    assert result["itinerary_plan"]
    assert result.get("attraction_choices") in ([], None)
    assert "hotel_choices" not in result


def test_quote_store_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_DB_PATH", str(tmp_path / "quotes.sqlite3"))
    init_db()
    counts = count_quotes()
    assert counts == {"flights": 0, "hotels": 0}
