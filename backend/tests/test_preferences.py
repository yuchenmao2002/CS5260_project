"""Preference normalize/merge and tool application (mock quotes)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from smartflight.agent import react_tools
from smartflight.config import settings
from smartflight.services import preferences as pref


PREF_A = {
    "homeCity": "北京",
    "hotelStars": 5,
    "hotelBudgetPerNight": 900,
    "hotelBudgetCurrency": "CNY",
    "directOnly": True,
    "interests": "历史文化",
    "pace": "轻松",
}


def test_normalize_profile_preferences_maps_camel_case():
    got = pref.normalize_profile_preferences(PREF_A)
    assert got["home_city"] == "北京"
    assert got["hotel_min_stars"] == 5.0
    assert got["hotel_budget_per_night"] == 900
    assert got["hotel_budget_currency"] == "CNY"
    assert got["max_stops"] == 0
    assert got["direct_only"] is True
    assert got["interests"] == ["历史文化"]
    assert got["pace"] == "轻松"


def test_merge_priority_explicit_over_override_over_archive():
    state = {
        "user_preferences": pref.normalize_profile_preferences(PREF_A),
        "preference_overrides": {"hotel_min_stars": 4.0, "hotel_budget_per_night": 500, "max_stops": 1},
        "trip_context": {},
    }
    merged = pref.merge_tool_preferences(
        "search_hotels",
        {"hotel_min_stars": 3, "destination": "北京"},
        state,
    )
    assert merged["hotel_min_stars"] == 3.0
    assert merged["hotel_budget_per_night"] == 500
    flights = pref.merge_tool_preferences("search_flights", {}, state)
    assert flights["max_stops"] == 1
    assert flights["origin"] == "北京"


def test_explicit_clear_budget_is_not_collapsed_to_archive():
    state = {
        "user_preferences": pref.normalize_profile_preferences(PREF_A),
        "preference_overrides": {},
        "trip_context": {},
    }
    merged = pref.merge_tool_preferences(
        "search_hotels",
        {"hotel_budget_per_night": None, "hotel_min_stars": None},
        state,
    )
    assert "hotel_budget_per_night" in merged
    assert merged["hotel_budget_per_night"] is None
    assert merged["hotel_min_stars"] is None


def test_home_city_fills_origin_but_trip_origin_wins():
    state = {
        "user_preferences": pref.normalize_profile_preferences(PREF_A),
        "preference_overrides": {},
        "trip_context": {"origin": "上海"},
    }
    merged = pref.merge_tool_preferences("search_flights", {"destination": "东京"}, state)
    assert merged["origin"] == "上海"


def test_filter_hotels_distinguishes_stars_budget_and_guest_rating(monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    from smartflight.services.hotel_search import search_hotels

    stay = (date.today() + timedelta(days=10)).isoformat()
    leave = (date.today() + timedelta(days=12)).isoformat()
    hotels = search_hotels(
        {
            "destination": "北京",
            "check_in": stay,
            "check_out": leave,
            "travelers": 1,
            "language": "zh",
        }
    )
    assert len(hotels) >= 4
    five_cap = pref.filter_hotels(
        hotels,
        {"hotel_min_stars": 5, "hotel_budget_per_night": 900, "hotel_budget_currency": "CNY"},
    )
    assert five_cap
    assert all(float(h["stars"]) >= 5 and float(h["pricePerNight"]) <= 900 for h in five_cap)
    four_cap = pref.filter_hotels(
        hotels,
        {"hotel_min_stars": 4, "hotel_budget_per_night": 500, "hotel_budget_currency": "CNY"},
    )
    assert four_cap
    assert all(float(h["stars"]) >= 4 and float(h["pricePerNight"]) <= 500 for h in four_cap)
    # Guest rating 5 must not satisfy a 5-star official filter by itself.
    assert any(float(h.get("guestRating") or 0) >= 5 and float(h.get("stars") or 0) < 5 for h in hotels)
    assert all(float(h["stars"]) >= 5 for h in five_cap)


def test_search_hotels_applies_archive_without_relaxing(monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    stay = (date.today() + timedelta(days=10)).isoformat()
    state = {
        "trip_context": {},
        "user_preferences": pref.normalize_profile_preferences(PREF_A),
        "preference_overrides": {},
        "time_context": {"current_date": date.today().isoformat(), "timezone": "Asia/Singapore"},
        "result_store": {},
    }
    result = react_tools.run_search_hotels(
        {
            "destination": "北京",
            "check_in": stay,
            "duration_nights": 2,
            "travelers": 1,
        },
        state,
    )
    assert result["status"] == "ok"
    assert result["hotels"]
    assert all(float(h["stars"]) >= 5 for h in result["hotels"])
    assert all(float(h["pricePerNight"]) <= 900 for h in result["hotels"])
    assert result["effective_preferences"]["hotel_min_stars"] == 5.0
    assert result["effective_preferences"]["hotel_budget_per_night"] == 900


def test_search_flights_max_stops_override_and_no_relax(monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    when = (date.today() + timedelta(days=20)).isoformat()
    state = {
        "trip_context": {},
        "user_preferences": pref.normalize_profile_preferences(PREF_A),
        "preference_overrides": {},
        "time_context": {"current_date": date.today().isoformat(), "timezone": "Asia/Singapore"},
        "result_store": {},
    }
    direct = react_tools.run_search_flights(
        {"origin": "北京", "destination": "上海", "departure_date": when, "passengers": 1},
        state,
    )
    assert direct["status"] == "ok"
    assert direct["flight_preference"].get("max_stops") == 0
    assert all(max(0, len(f.get("flights") or []) - 1) == 0 for f in direct["flights"])

    one_stop = react_tools.run_search_flights(
        {
            "origin": "北京",
            "destination": "上海",
            "departure_date": when,
            "passengers": 1,
            "max_stops": 1,
        },
        state,
    )
    assert one_stop["status"] == "ok"
    assert one_stop["preference_override_patch"].get("max_stops") == 1
    assert all(max(0, len(f.get("flights") or []) - 1) <= 1 for f in one_stop["flights"])
    assert any(max(0, len(f.get("flights") or []) - 1) == 1 for f in one_stop["flights"])


def test_override_survives_date_only_hotel_research(monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    day1 = (date.today() + timedelta(days=10)).isoformat()
    day2 = (date.today() + timedelta(days=20)).isoformat()
    state = {
        "trip_context": {"destination": "北京"},
        "user_preferences": pref.normalize_profile_preferences(PREF_A),
        "preference_overrides": {
            "hotel_min_stars": 4.0,
            "hotel_budget_per_night": 500,
            "hotel_budget_currency": "CNY",
        },
        "time_context": {"current_date": date.today().isoformat(), "timezone": "Asia/Singapore"},
        "result_store": {},
    }
    first = react_tools.run_search_hotels(
        {"destination": "北京", "check_in": day1, "duration_nights": 2},
        state,
    )
    second = react_tools.run_search_hotels(
        {"destination": "北京", "check_in": day2, "duration_nights": 2},
        state,
    )
    assert first["hotels"] and second["hotels"]
    assert all(float(h["pricePerNight"]) <= 500 for h in second["hotels"])
    assert all(float(h["stars"]) >= 4 for h in second["hotels"])


def test_ensure_preference_state_seeds_once_from_context():
    state = {"user_context": {"preferences": PREF_A}, "user_preferences": {}, "preference_overrides": {}}
    prefs, overrides = pref.ensure_preference_state(state)
    assert prefs["home_city"] == "北京"
    assert overrides == {}
    prefs2, _ = pref.ensure_preference_state({"user_preferences": prefs, "user_context": {"preferences": {}}})
    assert prefs2["home_city"] == "北京"


@pytest.mark.parametrize(
    "raw,ok",
    [
        ("", True),
        ("900", True),
        ("0", False),
        ("-1", False),
        ("12.5", False),
        ("abc", False),
    ],
)
def test_budget_validation_rules_match_frontend_contract(raw, ok):
    # Mirror frontend validateBudgetInput semantics for regression docs.
    trimmed = raw.strip()
    if not trimmed:
        assert ok is True
        return
    valid = trimmed.isdigit() and int(trimmed) > 0
    assert valid is ok
