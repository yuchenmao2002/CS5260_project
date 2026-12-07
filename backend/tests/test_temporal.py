"""Deterministic calendar tests with a fixed clock."""

from __future__ import annotations

from datetime import date, datetime

import pytest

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


def test_time_context_uses_clock_not_hardcoded(monday_sg):
    assert monday_sg["current_date"] == "2026-12-07"
    assert monday_sg["current_weekday"] == "星期一"
    assert monday_sg["timezone"] == "Asia/Singapore"
    assert monday_sg["current_weekday_index"] == 0


def test_wednesday_to_friday_this_week(monday_sg):
    result = resolve_date_pair(
        start_spec={"weekday": 2},
        end_spec={"weekday": 4},
        time_context=monday_sg,
        role="flight",
    )
    assert result.start == date(2026, 12, 9)
    assert result.end == date(2026, 12, 11)
    assert not result.needs_clarification


def test_this_wednesday_and_next_wednesday(monday_sg):
    this_week = resolve_temporal({"weekday": 2, "week_offset": 0}, time_context=monday_sg)
    next_week = resolve_temporal({"weekday": 2, "week_offset": 1}, time_context=monday_sg)
    assert this_week.date == date(2026, 12, 9)
    assert next_week.date == date(2026, 12, 16)


def test_tomorrow_for_three_days(monday_sg):
    result = resolve_date_pair(
        start_spec={"relative_days": 1},
        duration_days=3,
        time_context=monday_sg,
        role="trip",
    )
    assert result.start == date(2026, 12, 8)
    assert result.end == date(2026, 12, 10)


def test_next_month_tenth_two_nights(monday_sg):
    result = resolve_date_pair(
        start_spec={"month_offset": 1, "day_of_month": 10},
        duration_nights=2,
        time_context=monday_sg,
        role="hotel",
    )
    assert result.start == date(2027, 1, 10)
    assert result.end == date(2027, 1, 12)


def test_year_end_cross_year(monday_sg):
    result = resolve_date_pair(
        start_absolute="2026-12-30",
        duration_days=4,
        time_context=monday_sg,
        role="trip",
    )
    assert result.start == date(2026, 12, 30)
    assert result.end == date(2027, 1, 2)


def test_leap_day_2028():
    clock = FixedClock(datetime(2028, 2, 1, 12, 0, tzinfo=__import__("zoneinfo").ZoneInfo("Asia/Singapore")))
    set_clock(clock)
    try:
        ctx = build_time_context(user_context={"timeZone": "Asia/Singapore"})
        result = resolve_temporal({"year": 2028, "month": 2, "day_of_month": 29}, time_context=ctx)
        assert result.date == date(2028, 2, 29)
        invalid = resolve_temporal({"year": 2027, "month": 2, "day_of_month": 29}, time_context=ctx)
        assert invalid.error == "invalid_date"
    finally:
        reset_clock()


def test_month_without_year_rolls_forward(monday_sg):
    # November already passed relative to December 2026.
    result = resolve_temporal({"month": 11, "day_of_month": 10}, time_context=monday_sg)
    assert result.date == date(2027, 11, 10)


def test_weekday_after_saved_month_ambiguous(monday_sg):
    trip = {"start_date": "2027-06-01", "end_date": "2027-06-05"}
    result = resolve_temporal({"weekday": 4}, time_context=monday_sg, trip_context=trip)
    assert result.ambiguity
    assert result.date is None


def test_postpone_existing_trip_two_days(monday_sg):
    trip = {"start_date": "2026-12-20", "end_date": "2026-12-22"}
    start = resolve_temporal(
        {"relative_to_existing_date": "trip_start", "shift_days": 2},
        time_context=monday_sg,
        trip_context=trip,
    )
    end = resolve_temporal(
        {"relative_to_existing_date": "trip_end", "shift_days": 2},
        time_context=monday_sg,
        trip_context=trip,
    )
    assert start.date == date(2026, 12, 22)
    assert end.date == date(2026, 12, 24)


def test_past_absolute_date_rejected(monday_sg):
    result = resolve_date_pair(
        start_absolute="2025-06-11",
        end_absolute="2025-06-13",
        time_context=monday_sg,
        role="flight",
    )
    assert result.needs_clarification
    assert result.error == "past_date"


def test_weekday_mismatch_rejected(monday_sg):
    # 2026-12-09 is Wednesday (2), not Friday (4).
    result = resolve_temporal(
        {"absolute_date": "2026-12-09", "expected_weekday": 4},
        time_context=monday_sg,
    )
    assert result.error == "weekday_mismatch"


def test_order_and_duration_mismatch(monday_sg):
    ordered = resolve_date_pair(
        start_absolute="2026-12-20",
        end_absolute="2026-12-18",
        time_context=monday_sg,
        role="hotel",
    )
    assert ordered.error == "order"
    mismatched = resolve_date_pair(
        start_absolute="2026-12-20",
        end_absolute="2026-12-22",
        duration_days=5,
        time_context=monday_sg,
        role="trip",
    )
    assert mismatched.error == "duration_mismatch"


def test_flight_horizon_clarification(monday_sg):
    result = resolve_date_pair(
        start_absolute="2027-03-01",
        time_context=monday_sg,
        role="flight",
        flight_horizon_days=30,
    )
    assert result.needs_clarification
    assert result.error == "beyond_flight_horizon"


def test_timezone_midnight_boundary():
    # 2026-12-07 16:30 UTC == 2026-12-08 00:30 in Singapore.
    clock = FixedClock(datetime(2026, 12, 7, 16, 30, tzinfo=__import__("zoneinfo").ZoneInfo("UTC")))
    set_clock(clock)
    try:
        sg = build_time_context(user_context={"timeZone": "Asia/Singapore"})
        utc = build_time_context(user_context={"timeZone": "UTC"})
        assert sg["current_date"] == "2026-12-08"
        assert utc["current_date"] == "2026-12-07"
        tomorrow_sg = resolve_temporal({"relative_days": 1}, time_context=sg)
        assert tomorrow_sg.date == date(2026, 12, 9)
    finally:
        reset_clock()


def test_tool_rejects_past_dates_without_external_search(monday_sg, monkeypatch):
    from smartflight.agent import react_tools

    called = {"flights": 0}

    def _boom(*args, **kwargs):
        called["flights"] += 1
        raise AssertionError("external search must not run")

    monkeypatch.setattr("smartflight.agent.search_flights.search_flights_node", _boom)
    result = react_tools.run_search_flights(
        {
            "origin": "SIN",
            "destination": "NRT",
            "departure_date": "2025-06-11",
            "return_date": "2025-06-13",
        },
        {"trip_context": {}, "time_context": monday_sg, "user_preferences": {}, "result_store": {}},
    )
    assert result["status"] == "needs_input"
    assert called["flights"] == 0


def test_tool_resolves_weekday_range(monday_sg, monkeypatch):
    from smartflight.agent import react_tools

    captured = {}

    def _fake_search(state):
        captured["query"] = state["flight_query"]
        return {"flight_choices": [{"price": 1, "quoteStatus": "mock"}], "error_message": None}

    def _fake_filter(state):
        return {"flight_choices": state["flight_choices"]}

    monkeypatch.setattr("smartflight.agent.search_flights.search_flights_node", _fake_search)
    monkeypatch.setattr("smartflight.agent.filter_flights.filter_flights_node", _fake_filter)
    monkeypatch.setattr(
        "smartflight.services.trip_flight_bridge.airports_for_city",
        lambda city: [city] if len(city) == 3 else ["SIN"],
    )
    result = react_tools.run_search_flights(
        {
            "origin": "SIN",
            "destination": "NRT",
            "departure_when": {"weekday": 2},
            "return_when": {"weekday": 4},
            "update_trip": True,
        },
        {"trip_context": {}, "time_context": monday_sg, "user_preferences": {}, "result_store": {}},
    )
    assert result["status"] == "ok"
    assert captured["query"]["departure_date"] == "2026-12-09"
    assert captured["query"]["return_date"] == "2026-12-11"
    assert result["trip_context_patch"]["start_date"] == "2026-12-09"
