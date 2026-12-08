"""Duration-only itinerary requests should not require a start date."""

from smartflight.agent.react_tools import run_plan_itinerary
from smartflight.services.clock import FixedClock, reset_clock, set_clock
from datetime import datetime
from zoneinfo import ZoneInfo


def test_plan_itinerary_without_start_date(monkeypatch):
    clock = FixedClock(datetime(2026, 12, 7, 15, 0, tzinfo=ZoneInfo("Asia/Singapore")))
    prev = set_clock(clock)
    try:
        def fake_build(brief, history=None, user_input=None):
            assert brief["destination"] == "黄山"
            assert int(brief["days"]) == 3
            assert brief.get("start_date") in (None, "")
            return {
                "destination": "黄山",
                "summary": "test",
                "days": [
                    {"day": 1, "title": "d1", "morning": "a", "afternoon": "b", "evening": "c"},
                    {"day": 2, "title": "d2", "morning": "a", "afternoon": "b", "evening": "c"},
                    {"day": 3, "title": "d3", "morning": "a", "afternoon": "b", "evening": "c"},
                ],
            }

        monkeypatch.setattr(
            "smartflight.services.itinerary_plan.build_itinerary",
            fake_build,
        )
        result = run_plan_itinerary(
            {"destination": "黄山", "duration_days": 3, "language": "zh", "update_trip": True},
            {"trip_context": {}, "user_input": "去黄山玩3天，只要行程", "result_store": {}},
        )
        assert result["status"] == "ok"
        assert result.get("itinerary")
        assert len(result["itinerary"]["days"]) == 3
    finally:
        set_clock(prev)
        reset_clock()
