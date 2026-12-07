"""This-turn ops isolation: sticky wants_* must not re-execute itinerary."""

from __future__ import annotations

from smartflight.deprecated.agent.plan_trip import plan_trip_node
from smartflight.routers.chat import _scope_turn_results
from smartflight.services.browser_quote.health import (
    allow_request,
    record_failure,
    reset_for_tests,
    snapshot,
)
from smartflight.services.trip_discussion import (
    preference_fields,
    resolve_product_mode,
    advance_trip_discussion,
)
from smartflight.services.turn_decision import execution_intent_from_ops


def test_execution_intent_from_ops_ignores_sticky_products():
    assert execution_intent_from_ops(["flight_search", "hotel_search"]) == {
        "wants_flights": True,
        "wants_hotels": True,
        "wants_itinerary": False,
        "wants_attractions": False,
    }


def test_quotes_only_mode_skips_interest_prefs():
    sticky = {
        "wants_flights": True,
        "wants_hotels": True,
        "wants_itinerary": True,
        "wants_attractions": False,
    }
    # Sticky affinity alone still looks like flights_trip.
    assert resolve_product_mode(sticky) == "flights_trip"
    # Ops-derived execution for refresh must be quotes_only with no prefs.
    execution = execution_intent_from_ops(["flight_search", "hotel_search"])
    assert resolve_product_mode(execution) == "quotes_only"
    assert preference_fields(execution) == []


def test_advance_discussion_with_execution_does_not_ask_interests():
    brief = {
        "destination": "桂林",
        "destination_label": "桂林",
        "departure_city": "成都",
        "start_date": "2026-12-15",
        "end_date": "2026-12-17",
        "days": 3,
        "travelers": 2,
        "language": "zh",
        "discussed": ["destination", "dates", "travelers", "departure_city"],
        "delegated": [],
        "discussion_phase": "ready",
        "confirmed": True,
    }
    sticky = {
        "wants_flights": True,
        "wants_hotels": True,
        "wants_itinerary": True,
        "wants_attractions": False,
    }
    execution = {
        "wants_flights": True,
        "wants_hotels": True,
        "wants_itinerary": False,
        "wants_attractions": False,
    }
    updated, clarification = advance_trip_discussion(
        brief,
        "再帮我查一下机票和酒店",
        sticky,
        llm_patch={"task_op": "refresh", "turn_intents": []},
        use_text_heuristics=False,
        execution_intent=execution,
    )
    assert clarification.get("action") == "plan"
    assert "interests" not in (clarification.get("needed_fields") or [])
    assert "pace" not in (clarification.get("needed_fields") or [])
    assert clarification.get("phase") in {"ready", "confirm"} or clarification.get("can_plan")


def test_scope_turn_results_hides_historical_itinerary():
    result = {
        "turn_decision": {
            "business_ops": ["flight_search", "hotel_search"],
            "execution_intent": {
                "wants_flights": True,
                "wants_hotels": True,
                "wants_itinerary": False,
                "wants_attractions": False,
            },
        },
        "travel_intent": {
            "wants_flights": True,
            "wants_hotels": True,
            "wants_itinerary": True,
        },
        "flight_choices": [{"id": "f1"}],
        "hotel_choices": [{"id": "h1"}],
        "itinerary_plan": {"destination": "Guilin", "days": [{"day": 1}]},
        "attraction_choices": [{"name": "old"}],
    }
    scoped = _scope_turn_results(result)
    assert scoped.get("flight_choices")
    assert scoped.get("hotel_choices")
    assert scoped.get("itinerary_plan") is None
    assert scoped.get("attraction_choices") is None


def test_plan_trip_skips_itinerary_without_plan_op(monkeypatch):
    calls = {"build": 0}

    def boom(*args, **kwargs):
        calls["build"] += 1
        raise AssertionError("itinerary planner must not run")

    monkeypatch.setattr("smartflight.deprecated.agent.plan_trip.build_itinerary", boom)
    monkeypatch.setattr("smartflight.deprecated.agent.plan_trip.search_scenic_5a", lambda *a, **k: [])

    out = plan_trip_node(
        {
            "travel_intent": {
                "wants_flights": True,
                "wants_hotels": True,
                "wants_itinerary": True,
            },
            "trip_brief": {
                "destination": "桂林",
                "days": 3,
                "start_date": "2026-12-15",
                "end_date": "2026-12-17",
                "confirmed": True,
                "language": "zh",
            },
            "trip_clarification": {"action": "plan", "can_plan": True},
            "turn_decision": {
                "business_ops": ["hotel_search", "flight_search"],
                "act": "execute",
                "task_relation": "refresh",
            },
            "user_input": "再查酒店和机票",
        }
    )
    assert calls["build"] == 0
    assert not out.get("itinerary_plan")


def test_circuit_opens_on_access_block():
    reset_for_tests()
    record_failure("google_hotels", "access_restricted")
    allowed, reason = allow_request("google_hotels")
    assert allowed is False
    assert "circuit_open" in (reason or "")
    # Flights breaker stays independent.
    ok_flights, _ = allow_request("google_flights")
    assert ok_flights is True
    snap = snapshot()
    assert snap["google_hotels"]["state"] == "open"
    reset_for_tests()
