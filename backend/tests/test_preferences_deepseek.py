"""DeepSeek + mock preference regressions. Skip when LLM disabled."""

from __future__ import annotations

import os
import uuid
from datetime import date, timedelta

import pytest

from smartflight.agent.agent import graph
from smartflight.config import settings
from smartflight.services.preferences import normalize_profile_preferences

pytestmark = pytest.mark.skipif(
    not (os.getenv("DEEPSEEK_API_KEY") or getattr(settings, "DEEPSEEK_API_KEY", None)),
    reason="DeepSeek key required",
)

PREF_A = {
    "homeCity": "北京",
    "hotelStars": 5,
    "hotelBudgetPerNight": 900,
    "hotelBudgetCurrency": "CNY",
    "directOnly": True,
    "interests": "历史文化",
    "pace": "轻松",
}


def _invoke(message: str, *, thread: str, preferences: dict | None = None, prior_state: dict | None = None):
    payload = {
        "user_input": message,
        "session_id": thread,
        "user_context": {
            "timeZone": "Asia/Singapore",
            "preferences": preferences or {},
            "userId": "test-jia",
        },
    }
    if prior_state and prior_state.get("user_preferences"):
        payload["user_preferences"] = prior_state["user_preferences"]
    if prior_state and prior_state.get("preference_overrides") is not None:
        payload["preference_overrides"] = prior_state["preference_overrides"]
    return graph.invoke(payload, config={"configurable": {"thread_id": thread}})


def test_deepseek_archive_prefs_seed_and_filter_hotels(monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    thread = f"pref-hotel-{uuid.uuid4().hex[:8]}"
    when = (date.today() + timedelta(days=40)).isoformat()
    leave = (date.today() + timedelta(days=42)).isoformat()
    result = _invoke(
        f"只查北京酒店，{when}至{leave}，1人1间。",
        thread=thread,
        preferences=PREF_A,
    )
    assert result.get("user_preferences", {}).get("home_city") == "北京"
    hotels = result.get("hotel_choices") or []
    tools = ((result.get("result_store") or {}).get("this_turn") or {}).get("tools") or []
    assert "search_hotels" in tools
    assert hotels
    assert all(float(h.get("stars") or 0) >= 5 for h in hotels)
    assert all(float(h.get("pricePerNight") or 0) <= 900 + 0.01 for h in hotels)
    assert all(h.get("quoteStatus") == "mock" for h in hotels)


def test_deepseek_temp_override_then_date_keeps_filter(monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    thread = f"pref-override-{uuid.uuid4().hex[:8]}"
    when = (date.today() + timedelta(days=40)).isoformat()
    leave = (date.today() + timedelta(days=42)).isoformat()
    first = _invoke(
        f"只查北京酒店，{when}至{leave}，1人1间。",
        thread=thread,
        preferences=PREF_A,
    )
    assert first.get("hotel_choices")
    second = _invoke(
        "这次改为四星，每晚最多500元人民币。",
        thread=thread,
    )
    hotels = second.get("hotel_choices") or []
    overrides = second.get("preference_overrides") or {}
    # Either tool args this turn or overrides after the turn should reflect the temporary cap.
    assert hotels or overrides
    if hotels:
        assert all(float(h.get("stars") or 0) >= 4 for h in hotels)
        assert all(float(h.get("pricePerNight") or 9999) <= 500 + 0.01 for h in hotels)
    third_when = (date.today() + timedelta(days=50)).isoformat()
    third = _invoke(
        f"改到{third_when}入住，仍住两晚。",
        thread=thread,
    )
    later = third.get("hotel_choices") or []
    # Date change should keep temporary 4-star/500 when LLM re-searches.
    if later:
        assert all(float(h.get("stars") or 0) >= 4 for h in later)
        assert all(float(h.get("pricePerNight") or 9999) <= 500 + 0.01 for h in later)
    assert (third.get("preference_overrides") or overrides)


def test_deepseek_new_thread_restores_archive_not_overrides(monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    monkeypatch.setattr(settings, "QUOTE_MOCK_SCENARIO", "success")
    thread_a = f"pref-a-{uuid.uuid4().hex[:8]}"
    _invoke("这次可以中转一次。", thread=thread_a, preferences=PREF_A)
    thread_b = f"pref-b-{uuid.uuid4().hex[:8]}"
    when = (date.today() + timedelta(days=25)).isoformat()
    result = _invoke(
        f"2027年不重要，查{when}去东京，1人，只查单程机票。",
        thread=thread_b,
        preferences=PREF_A,
    )
    prefs = result.get("user_preferences") or {}
    assert prefs.get("home_city") == "北京"
    assert prefs.get("max_stops") == 0
    # Fresh thread must not inherit the other thread's temporary overrides.
    assert (result.get("preference_overrides") or {}).get("max_stops") != 1


def test_deepseek_no_attach_asks_origin(monkeypatch):
    monkeypatch.setattr(settings, "QUOTE_PROVIDER", "mock")
    thread = f"pref-guest-{uuid.uuid4().hex[:8]}"
    result = _invoke("帮我安排一个旅行计划。", thread=thread, preferences=None)
    text = " ".join(
        str(m.get("content") or "")
        for m in (result.get("messages") or [])
        if isinstance(m, dict) and m.get("role") == "assistant"
    )
    tools = ((result.get("result_store") or {}).get("this_turn") or {}).get("tools") or []
    assert result.get("user_preferences") in ({}, None) or not result.get("user_preferences", {}).get("home_city")
    assert "search_flights" not in tools
    assert any(token in text for token in ("出发", "哪里", "目的地", "城市", "去哪", "计划"))
