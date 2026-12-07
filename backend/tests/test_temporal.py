"""Deterministic calendar and trip-time tests with a fixed clock."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from smartflight.agent import react_tools
from smartflight.services.clock import FixedClock, reset_clock, set_clock
from smartflight.services.temporal import (
    build_time_context,
    resolve_date_pair,
    resolve_temporal,
)


@pytest.fixture
def monday_sg():
    """2026-12-07 is a Monday in Asia/Singapore."""
    clock = FixedClock(datetime(2026, 12, 7, 15, 0, tzinfo=__import__("zoneinfo").ZoneInfo("Asia/Singapore")))
    previous = set_clock(clock)
    yield build_time_context(user_context={"timeZone": "Asia/Singapore"}, language="zh")
    set_clock(previous)
    reset_clock()


def _fake_flight_backend(monkeypatch, captured):
    def _fake_search(state):
        captured["query"] = state["flight_query"]
        return {"flight_choices": [{"price": 1, "quoteStatus": "mock"}], "error_message": None}

    def _fake_filter(state):
        return {"flight_choices": state["flight_choices"]}

    monkeypatch.setattr("smartflight.agent.search_flights.search_flights_node", _fake_search)
    monkeypatch.setattr("smartflight.agent.filter_flights.filter_flights_node", _fake_filter)
    monkeypatch.setattr(
        "smartflight.services.trip_flight_bridge.airports_for_city",
        lambda city: ["PEK"] if city in {"北京", "PEK"} else (["SYX"] if "三亚" in city or city == "SYX" else ["SIN"]),
    )


def test_time_context_uses_clock_not_hardcoded(monday_sg):
    assert monday_sg["current_date"] == "2026-12-07"
    assert monday_sg["current_weekday"] == "星期一"
    assert monday_sg["timezone"] == "Asia/Singapore"


def test_wednesday_to_friday_as_duration(monday_sg):
    result = resolve_date_pair(
        start_spec={"weekday": 2},
        end_spec={"weekday": 4},
        time_context=monday_sg,
        role="trip",
    )
    assert result.start == date(2026, 12, 9)
    assert result.end == date(2026, 12, 11)
    assert react_tools.duration_from_span(result.start, result.end) == 3
    assert react_tools.default_nights(3) == 2


def test_friday_two_play_days(monday_sg, monkeypatch):
    captured = {}
    _fake_flight_backend(monkeypatch, captured)
    result = react_tools.run_search_flights(
        {
            "origin": "北京",
            "destination": "三亚",
            "departure_when": {"weekday": 4},
            "duration_days": 2,
            "update_trip": True,
        },
        {"trip_context": {}, "time_context": monday_sg, "user_preferences": {}, "result_store": {}},
    )
    assert result["status"] == "ok"
    assert captured["query"]["departure_date"] == "2026-12-11"
    assert captured["query"]["return_date"] == "2026-12-12"
    assert result["trip_context_patch"] == {
        "origin": "北京",
        "destination": "三亚",
        "departure_city": "北京",
        "start_date": "2026-12-11",
        "duration_days": 2,
    }
    assert "return_date" not in result["trip_context_patch"]
    assert "days" not in result["trip_context_patch"]


def test_two_nights_is_not_two_play_days(monday_sg, monkeypatch):
    hotels = []

    def _fake_hotels(brief):
        hotels.append(brief)
        return [{"id": "h1", "name": "Stay", "dataMode": "mock", "quoteStatus": "mock"}]

    monkeypatch.setattr("smartflight.services.hotel_search.search_hotels", _fake_hotels)
    result = react_tools.run_search_hotels(
        {
            "destination": "三亚",
            "check_in_when": {"weekday": 4},
            "duration_nights": 2,
            "update_trip": True,
        },
        {"trip_context": {}, "time_context": monday_sg, "user_preferences": {}, "result_store": {}},
    )
    assert result["status"] == "ok"
    assert hotels[0]["check_in"] == "2026-12-11"
    assert hotels[0]["check_out"] == "2026-12-13"
    assert result["trip_context_patch"]["start_date"] == "2026-12-11"
    assert result["trip_context_patch"]["duration_days"] == 3


def test_postpone_one_calendar_month(monkeypatch):
    captured = {}
    _fake_flight_backend(monkeypatch, captured)
    # Today near the postponed date so the flight horizon check does not block the unit test.
    clock = FixedClock(datetime(2026, 12, 20, 15, 0, tzinfo=__import__("zoneinfo").ZoneInfo("Asia/Singapore")))
    previous = set_clock(clock)
    try:
        time_ctx = build_time_context(user_context={"timeZone": "Asia/Singapore"}, language="zh")
        result = react_tools.run_search_flights(
            {
                "origin": "北京",
                "destination": "三亚",
                "departure_when": {"relative_to_existing_date": "trip_start", "month_offset": 1},
                "update_trip": True,
            },
            {
                "trip_context": {"origin": "北京", "destination": "三亚", "start_date": "2026-12-11", "duration_days": 2},
                "time_context": time_ctx,
                "user_preferences": {},
                "result_store": {},
            },
        )
    finally:
        set_clock(previous)
        reset_clock()
    assert result["status"] == "ok"
    assert captured["query"]["departure_date"] == "2027-01-11"
    assert captured["query"]["return_date"] == "2027-01-12"
    assert result["trip_context_patch"]["start_date"] == "2027-01-11"
    assert result["trip_context_patch"]["duration_days"] == 2


def test_early_return_updates_duration_from_explicit_end(monday_sg):
    result = react_tools.run_record_trip(
        {
            "start_date": "2026-12-11",
            "end_date": "2026-12-12",
            "destination": "三亚",
            "update_trip": True,
        },
        {
            "trip_context": {"start_date": "2026-12-11", "duration_days": 3},
            "time_context": monday_sg,
            "user_preferences": {},
            "result_store": {},
        },
    )
    assert result["trip_context_patch"]["start_date"] == "2026-12-11"
    assert result["trip_context_patch"]["duration_days"] == 2
    assert "end_date" not in result["trip_context_patch"]


def test_cross_month_and_year(monday_sg):
    result = resolve_date_pair(
        start_absolute="2026-12-30",
        duration_days=4,
        time_context=monday_sg,
        role="trip",
    )
    assert result.start == date(2026, 12, 30)
    assert result.end == date(2027, 1, 2)
    assert react_tools.default_nights(4) == 3


def test_one_way_flight_has_no_return(monday_sg, monkeypatch):
    captured = {}
    _fake_flight_backend(monkeypatch, captured)
    result = react_tools.run_search_flights(
        {
            "origin": "北京",
            "destination": "三亚",
            "departure_date": "2026-12-11",
            "update_trip": False,
        },
        {
            "trip_context": {"start_date": "2026-12-11", "duration_days": 2},
            "time_context": monday_sg,
            "user_preferences": {},
            "result_store": {},
        },
    )
    assert result["status"] == "ok"
    assert captured["query"]["return_date"] is None
    assert "start_date" not in result["trip_context_patch"]
    assert "duration_days" not in result["trip_context_patch"]


def test_segment_hotel_dates_do_not_overwrite_trip_without_flag(monday_sg, monkeypatch):
    def _fake_hotels(brief):
        return [{"id": "h1", "name": "Stay", "checkIn": brief["check_in"], "checkOut": brief["check_out"]}]

    monkeypatch.setattr("smartflight.services.hotel_search.search_hotels", _fake_hotels)
    result = react_tools.run_search_hotels(
        {
            "destination": "三亚",
            "check_in": "2026-12-20",
            "check_out": "2026-12-22",
            "update_trip": False,
        },
        {
            "trip_context": {"start_date": "2026-12-11", "duration_days": 2, "destination": "三亚"},
            "time_context": monday_sg,
            "user_preferences": {},
            "result_store": {},
        },
    )
    assert result["status"] == "ok"
    assert "start_date" not in result["trip_context_patch"]
    assert "duration_days" not in result["trip_context_patch"]


def test_apply_trip_context_patch_keeps_only_canonical_time():
    updated = react_tools.apply_trip_context_patch(
        {
            "origin": "北京",
            "destination": "三亚",
            "departure_date": "2026-12-11",
            "return_date": "2026-12-13",
            "days": 3,
        },
        {"start_date": "2026-12-11", "duration_days": 2},
    )
    assert updated["start_date"] == "2026-12-11"
    assert updated["duration_days"] == 2
    assert "departure_date" not in updated
    assert "return_date" not in updated
    assert "days" not in updated


def test_legacy_context_still_reads_for_migration(monday_sg, monkeypatch):
    captured = {}
    _fake_flight_backend(monkeypatch, captured)
    result = react_tools.run_search_flights(
        {"origin": "北京", "destination": "三亚", "update_trip": True},
        {
            "trip_context": {
                "origin": "北京",
                "destination": "三亚",
                "departure_date": "2026-12-11",
                "return_date": "2026-12-12",
                "days": 2,
            },
            "time_context": monday_sg,
            "user_preferences": {},
            "result_store": {},
        },
    )
    assert captured["query"]["departure_date"] == "2026-12-11"
    assert captured["query"]["return_date"] == "2026-12-12"
    assert result["trip_context_patch"]["start_date"] == "2026-12-11"
    assert result["trip_context_patch"]["duration_days"] == 2


def test_destination_change_may_still_inherit_origin(monday_sg, monkeypatch):
    captured = {}
    _fake_flight_backend(monkeypatch, captured)
    result = react_tools.run_search_flights(
        {
            "destination": "三亚",
            "departure_when": {"weekday": 4},
            "duration_days": 2,
            "update_trip": True,
        },
        {
            "trip_context": {"origin": "北京", "destination": "丽江", "start_date": "2026-12-08", "duration_days": 2},
            "time_context": monday_sg,
            "user_preferences": {},
            "result_store": {},
        },
    )
    assert result["status"] == "ok"
    assert captured["query"]["from_airport"] == "PEK"


def test_temporary_query_keeps_saved_trip_time(monday_sg, monkeypatch):
    captured = {}
    _fake_flight_backend(monkeypatch, captured)
    result = react_tools.run_search_flights(
        {
            "origin": "北京",
            "destination": "三亚",
            "departure_date": "2026-12-20",
            "return_date": "2026-12-22",
            "update_trip": False,
        },
        {
            "trip_context": {"origin": "北京", "destination": "三亚", "start_date": "2026-12-11", "duration_days": 2},
            "time_context": monday_sg,
            "user_preferences": {},
            "result_store": {},
        },
    )
    assert captured["query"]["departure_date"] == "2026-12-20"
    assert captured["query"]["return_date"] == "2026-12-22"
    assert "start_date" not in result["trip_context_patch"]
    assert "duration_days" not in result["trip_context_patch"]


def test_past_date_still_blocked(monday_sg, monkeypatch):
    called = {"n": 0}

    def _boom(*args, **kwargs):
        called["n"] += 1
        raise AssertionError("must not search")

    monkeypatch.setattr("smartflight.agent.search_flights.search_flights_node", _boom)
    result = react_tools.run_search_flights(
        {"origin": "北京", "destination": "三亚", "departure_date": "2025-06-11", "duration_days": 2},
        {"trip_context": {}, "time_context": monday_sg, "user_preferences": {}, "result_store": {}},
    )
    assert result["status"] == "needs_input"
    assert called["n"] == 0


def test_month_offset_calendar_math(monday_sg):
    result = resolve_temporal(
        {"relative_to_existing_date": "trip_start", "month_offset": 1},
        time_context=monday_sg,
        trip_context={"start_date": "2026-12-11"},
    )
    assert result.date == date(2027, 1, 11)
