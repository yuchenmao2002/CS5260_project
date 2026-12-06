"""Trip discussion, live hotel search, and itinerary planning."""

from datetime import date
from types import SimpleNamespace
from uuid import uuid4

from smartflight.agent import guardrail as guardrail_module
from smartflight.agent.agent import route_after_extraction, route_after_flights
from smartflight.agent.plan_trip import plan_trip_node
from smartflight.services import nlu as nlu_service
from smartflight.services.hotel_search import search_hotels
from smartflight.services.itinerary_plan import build_itinerary
from smartflight.services.live_search import search_web
from smartflight.services.trip_discussion import advance_trip_discussion


TODAY = date(2026, 12, 5)
TRIP_INTENT = {"wants_flights": False, "wants_itinerary": True, "wants_hotels": True}


def test_trip_discussion_asks_before_searching_and_then_confirms():
    """Uncertain dates, travelers, and preferences stay in the conversation until the user agrees."""

    brief, clarification = advance_trip_discussion(
        None,
        "帮我规划东京行程并订酒店",
        TRIP_INTENT,
        today=TODAY,
    )
    assert brief["destination"] == "Tokyo"
    assert clarification["action"] == "discuss"
    assert clarification["can_plan"] is False
    assert "dates" in clarification["needed_fields"]
    assert "travelers" in clarification["needed_fields"]

    brief, clarification = advance_trip_discussion(
        brief,
        "2个人，6月1日出发，住4晚",
        TRIP_INTENT,
        today=TODAY,
    )
    assert brief["start_date"] == "2027-06-01"
    assert brief["end_date"] == "2027-06-05"
    assert brief["nights"] == 4
    assert brief["travelers"] == 2
    assert clarification["phase"] == "preferences"
    assert "interests" in clarification["needed_fields"]
    assert "pace" in clarification["needed_fields"]
    # Hotel budget/area are optional filters — never block planning.
    assert "hotel_budget" not in clarification["needed_fields"]
    assert clarification["can_plan"] is False

    brief, clarification = advance_trip_discussion(brief, "你来定", TRIP_INTENT, today=TODAY)
    assert clarification["phase"] == "confirm"
    assert clarification["can_plan"] is False
    assert "pace" in brief["delegated"]
    assert "hotel_budget" not in brief["delegated"]
    assert "好的" in clarification["question"]

    brief, clarification = advance_trip_discussion(brief, "好的", TRIP_INTENT, today=TODAY)
    assert clarification["action"] == "plan"
    assert clarification["can_plan"] is True
    assert brief["confirmed"] is True
    assert "price" not in brief


def test_after_two_weeks_becomes_a_calendar_date():
    """'After two weeks' is 14 days from today, not another question."""

    brief, clarification = advance_trip_discussion(
        None,
        "Plan a Tokyo itinerary and book a hotel after two weeks for 2 adults, 4 nights",
        TRIP_INTENT,
        today=TODAY,
    )

    assert brief["start_date"] == "2026-12-19"
    assert brief["end_date"] == "2026-12-23"
    assert brief["nights"] == 4
    assert "dates" not in clarification["needed_fields"]

    chinese, _ = advance_trip_discussion(None, "两周后去东京", TRIP_INTENT, today=TODAY)
    assert chinese["start_date"] == "2026-12-19"
    assert chinese["destination"] == "Tokyo"


def test_followups_keep_the_day_count_from_earlier_messages():
    """A later 'after two weeks' or 'Dec 30th' combines with the 5-day trip already in the chat."""

    brief, clarification = advance_trip_discussion(
        None,
        "Plan a 5-day Tokyo trip and book a hotel",
        TRIP_INTENT,
        today=TODAY,
    )
    assert brief["days"] == 5
    assert "dates" in clarification["needed_fields"]

    history = [{"user_input": "Plan a 5-day Tokyo trip and book a hotel"}]
    brief, clarification = advance_trip_discussion(
        brief,
        "After two weeks. 3 family members.",
        TRIP_INTENT,
        today=TODAY,
        history=history,
    )
    assert brief["start_date"] == "2026-12-19"
    assert brief["travelers"] == 3
    assert brief["days"] == 5
    assert brief["nights"] == 4
    assert brief["end_date"] == "2026-12-23"
    assert "nights" not in clarification["needed_fields"]
    assert "dates" not in clarification["needed_fields"]
    assert clarification["phase"] == "preferences"

    history.append({"user_input": "After two weeks. 3 family members."})
    forgotten = dict(brief)
    forgotten["days"] = None
    forgotten["nights"] = None
    forgotten["end_date"] = None
    brief, clarification = advance_trip_discussion(
        forgotten,
        "On Dec 30th. 3 people",
        TRIP_INTENT,
        today=TODAY,
        history=history,
    )
    assert brief["start_date"] == "2026-12-30"
    assert brief["days"] == 5
    assert brief["nights"] == 4
    assert brief["travelers"] == 3
    assert "nights" not in clarification["needed_fields"]
    assert "dates" not in clarification["needed_fields"]


def test_from_city_is_origin_not_trip_destination():
    """'From Shanghai' answers flight origin; Tokyo stays the trip destination."""

    brief = {
        "destination": "Tokyo",
        "destination_label": "tokyo",
        "start_date": "2026-12-30",
        "end_date": "2027-01-03",
        "days": 5,
        "nights": 4,
        "travelers": 3,
        "interests": ["art"],
        "pace": "moderate",
        "hotel_budget_per_night": None,
        "hotel_budget_currency": None,
        "hotel_area": None,
        "discussed": ["interests", "pace", "hotel_budget", "hotel_area"],
        "delegated": ["hotel_budget", "hotel_area"],
        "confirmed": False,
        "nights_explicit": True,
        "discussion_phase": "confirm",
        "language": "en",
    }
    brief, clarification = advance_trip_discussion(
        brief,
        "yes",
        TRIP_INTENT,
        today=TODAY,
    )
    assert clarification["action"] == "plan"
    assert brief["destination"] == "Tokyo"

    brief, clarification = advance_trip_discussion(
        brief,
        "From shanghai. Decide everything else for me",
        TRIP_INTENT,
        today=TODAY,
    )
    assert brief["destination"] == "Tokyo"
    assert brief["departure_city"] == "Shanghai"
    # Origin-only patch may reconfirm; must not swap destination to Shanghai.
    assert clarification["action"] in {"plan", "hold", "discuss"}
    assert clarification["phase"] in {"ready", "confirm", "preferences"}

    brief, clarification = advance_trip_discussion(
        brief,
        "I said depart from Shanghai. The trip will be in Tokyo",
        TRIP_INTENT,
        today=TODAY,
    )
    assert brief["destination"] == "Tokyo"
    assert brief["destination_label"] in {"tokyo", "Tokyo"}
    assert brief["departure_city"] == "Shanghai"


def test_historical_attractions_replace_previous_interests():
    brief, _ = advance_trip_discussion(
        None,
        "Plan a 5-day Tokyo trip and book a hotel for 3 people, 4 nights, start from 2026/12/30",
        TRIP_INTENT,
        today=TODAY,
    )
    brief["interests"] = ["art"]
    brief, clarification = advance_trip_discussion(
        brief,
        "Moderate pace. I want to visit historical tourist attractions. Decide everything else",
        TRIP_INTENT,
        today=TODAY,
    )
    assert "history" in brief["interests"]
    assert "sightseeing" in brief["interests"]
    assert "art" not in brief["interests"]
    assert brief["pace"] == "moderate"
    assert clarification["phase"] == "confirm"


def test_day_night_conflict_can_keep_both():
    brief, clarification = advance_trip_discussion(
        None,
        "Plan a 5-day Tokyo trip and book a hotel",
        TRIP_INTENT,
        today=TODAY,
    )
    brief, clarification = advance_trip_discussion(
        brief,
        "From Dec 30th. 3 people. 5 nights.",
        TRIP_INTENT,
        today=TODAY,
    )
    assert clarification["needed_fields"] == ["date_conflict"]
    assert brief["days"] == 5
    assert brief["nights"] == 5

    brief, clarification = advance_trip_discussion(
        brief,
        "5 day and 5 night",
        TRIP_INTENT,
        today=TODAY,
    )
    assert "date_conflict" not in clarification["needed_fields"]
    assert brief["date_conflict_accepted"] is True
    assert brief["days"] == 5
    assert brief["nights"] == 5
    assert brief["end_date"] == "2027-01-04"
    assert clarification["phase"] == "preferences"

    aligned, clarification = advance_trip_discussion(
        {
            **brief,
            "date_conflict_accepted": False,
            "discussion_phase": "constraints",
        },
        "nights",
        TRIP_INTENT,
        today=TODAY,
    )
    assert aligned["days"] == 6
    assert aligned["nights"] == 5
    assert "date_conflict" not in clarification["needed_fields"]


def test_depart_does_not_count_as_art_interest():
    brief, clarification = advance_trip_discussion(
        None,
        "Plan a 5-day Tokyo trip and book a hotel. I will depart from Shanghai on 2026/12/30. "
        "I want to visit historical tourist attractions. I'll stay 4 nights and there are 3 people in total.",
        TRIP_INTENT,
        today=TODAY,
    )
    assert brief["destination"] == "Tokyo"
    assert brief["start_date"] == "2026-12-30"
    assert brief["nights"] == 4
    assert brief["travelers"] == 3
    assert set(brief["interests"] or []) == {"history", "sightseeing"}
    assert "art" not in (brief["interests"] or [])
    assert clarification["phase"] == "preferences"


def test_slash_dates_and_start_from_phrases():
    brief, clarification = advance_trip_discussion(
        None,
        "Plan a 5-day Tokyo trip and book a hotel",
        TRIP_INTENT,
        today=TODAY,
    )
    brief, clarification = advance_trip_discussion(
        brief,
        "start from 2026/12/30. 3 people",
        TRIP_INTENT,
        today=TODAY,
        history=[{"user_input": "Plan a 5-day Tokyo trip and book a hotel"}],
    )

    assert brief["start_date"] == "2026-12-30"
    assert brief["days"] == 5
    assert brief["nights"] == 4
    assert brief["end_date"] == "2027-01-03"
    assert brief["travelers"] == 3
    assert "nights" not in clarification["needed_fields"]
    assert clarification["phase"] == "preferences"


def test_there_are_n_of_us_counts_as_travelers():
    brief, clarification = advance_trip_discussion(
        None,
        "Plan a 5-day Paris trip and book the tickets and hotel. "
        "We plan to depart on Dec 30th. There are 3 of us.",
        {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True},
        today=TODAY,
    )
    assert brief["destination"] == "Paris"
    assert brief["start_date"] == "2026-12-30"
    assert brief["days"] == 5
    assert brief["nights"] == 4
    assert brief["travelers"] == 3
    assert "nights" not in clarification["needed_fields"]
    assert "travelers" not in clarification["needed_fields"]
    assert clarification["needed_fields"] == ["departure_city"]


def test_day_count_defaults_to_n_minus_one_nights():
    brief, clarification = advance_trip_discussion(
        None,
        "帮我订东京酒店，5天，2个人，6月1日出发",
        {"wants_flights": False, "wants_itinerary": False, "wants_hotels": True},
        today=TODAY,
    )

    assert brief["days"] == 5
    assert brief["nights"] == 4
    assert brief["end_date"] == "2027-06-05"
    assert "nights" not in clarification["needed_fields"]
    # Hotel-only skips optional budget/area prefs and searches once dates are known.
    assert clarification["phase"] == "ready"
    assert clarification["action"] == "plan"


def test_explicit_go_ahead_with_complete_hotel_details_can_search():
    brief, clarification = advance_trip_discussion(
        None,
        "Book a hotel in Paris from June 1 to June 5 for 2 adults, 200 SGD a night, stay in Le Marais, just book",
        {"wants_flights": False, "wants_itinerary": False, "wants_hotels": True},
        today=TODAY,
    )

    assert brief["destination"] == "Paris"
    assert brief["hotel_area"] == "Le Marais"
    assert brief["hotel_budget_per_night"] == 200
    assert brief["hotel_budget_currency"] == "SGD"
    assert clarification["action"] == "plan"


def test_changing_a_confirmed_brief_asks_again():
    """Hotel-only edits update TripContext and re-query without forced reconfirm."""
    brief, clarification = advance_trip_discussion(
        None,
        "Book a hotel in Paris from June 1 to June 5 for 2 adults, 200 SGD a night, stay in Le Marais, just book",
        {"wants_flights": False, "wants_itinerary": False, "wants_hotels": True},
        today=TODAY,
    )
    assert clarification["action"] == "plan"

    brief, clarification = advance_trip_discussion(
        brief,
        "Change the budget to 150 SGD per night",
        {"wants_flights": False, "wants_itinerary": False, "wants_hotels": True},
        today=TODAY,
    )
    assert brief["hotel_budget_per_night"] == 150
    assert clarification["phase"] == "ready"
    assert clarification["action"] == "plan"
    assert clarification["can_plan"] is True


def test_hotel_search_returns_single_card_without_invented_price(monkeypatch):
    monkeypatch.setattr(
        "smartflight.services.hotel_search._try_live_hotel_quote",
        lambda brief: None,
    )
    brief = {
        "destination": "Tokyo",
        "start_date": "2027-06-01",
        "end_date": "2027-06-05",
        "travelers": 2,
        "hotel_area": "Asakusa",
        "hotel_min_stars": 3,
        "delegated": [],
        "language": "en",
    }

    first = search_hotels(brief)
    second = search_hotels(brief)

    assert len(first) == 1
    assert first[0]["quoteStatus"] in {"unavailable", "historical_reference", "live_quote"}
    if first[0]["quoteStatus"] == "unavailable":
        assert first[0]["pricePerNight"] is None
    assert first[0]["googleHotelsUrl"]
    assert first[0]["bookingComUrl"]
    assert second[0]["id"] == first[0]["id"] or second[0]["quoteStatus"]


def test_hotel_search_links_include_dates(monkeypatch):
    monkeypatch.setattr(
        "smartflight.services.hotel_search._try_live_hotel_quote",
        lambda brief: None,
    )
    hotels = search_hotels(
        {
            "destination": "Tokyo",
            "start_date": "2026-12-15",
            "end_date": "2026-12-19",
            "travelers": 1,
            "delegated": [],
            "language": "en",
        }
    )
    assert len(hotels) == 1
    ref = hotels[0]
    assert ref["googleHotelsUrl"]
    assert "checkin=2026-12-15" in ref["bookingComUrl"]
    assert ref["checkIn"] == "2026-12-15"
    assert ref["checkOut"] == "2026-12-19"
    assert ref["nights"] == 4


def test_hotel_search_no_llm_or_preset_fallback(monkeypatch):
    monkeypatch.setattr(
        "smartflight.services.hotel_search._try_live_hotel_quote",
        lambda brief: None,
    )
    monkeypatch.setattr(
        "smartflight.services.price_estimate.find_hotel_history",
        lambda **kwargs: [],
    )
    hotels = search_hotels(
        {
            "destination": "桂林",
            "start_date": "2026-12-15",
            "end_date": "2026-12-17",
            "travelers": 1,
            "hotel_min_stars": 3,
            "delegated": [],
            "language": "zh",
        }
    )
    assert len(hotels) == 1
    assert hotels[0]["quoteStatus"] == "unavailable"
    assert hotels[0]["priceLow"] is None
    assert "220" not in (hotels[0].get("summary") or "")


def test_new_york_guide_is_available():
    from smartflight.services.destination_guides import guide_for, pick_stops

    guide = guide_for("New York")
    assert guide is not None
    assert guide["guide_name"] == "nycgo.com"
    stops = pick_stops("New York", ["history", "museums"], 4)
    names = " ".join(stop["name"].lower() for stop in stops)
    assert "metropolitan" in names or "9/11" in names or "statue" in names


def test_unguided_city_uses_model_theme_plan(monkeypatch):
    from smartflight.services import itinerary_llm as ilm

    calls = {"n": 0}

    def fake_gen(**kwargs):
        calls["n"] += 1
        return {
            "destination": "Istanbul",
            "summary": "LLM suggestion for a history day in Sultanahmet.",
            "days": [
                {
                    "day": 1,
                    "title": "Old city",
                    "morning": "Blue Mosque courtyard and interior",
                    "afternoon": "Hagia Sophia visit",
                    "evening": "Rooftop dinner near the Hippodrome",
                    "notes": "Confirm hours before travel.",
                }
            ],
            "dataMode": "llm_suggestion",
            "searchedAt": f"2026-12-05T01:00:0{calls['n']}+00:00",
        }

    monkeypatch.setattr(ilm, "generate_llm_itinerary", fake_gen)
    monkeypatch.setattr(ilm, "regenerate_with_feedback", lambda **kwargs: None)

    plan = build_itinerary(
        {
            "destination": "Istanbul",
            "start_date": "2027-06-01",
            "end_date": "2027-06-01",
            "days": 1,
            "interests": ["history"],
            "pace": "moderate",
            "language": "en",
            "delegated": [],
        }
    )

    assert plan.get("dataMode") == "llm_suggestion"
    assert "blue mosque" in plan["days"][0]["morning"].lower()
    assert "hagia sophia" in plan["days"][0]["afternoon"].lower()


def test_itinerary_searches_again_for_every_plan(monkeypatch):
    from smartflight.services import itinerary_llm as ilm

    calls = {"n": 0}

    def fake_gen(**kwargs):
        calls["n"] += 1
        return {
            "destination": "Tokyo",
            "summary": "LLM museum-focused Tokyo outline.",
            "days": [
                {
                    "day": 1,
                    "title": "Ueno",
                    "morning": "Tokyo National Museum highlights",
                    "afternoon": "Ueno Park stroll",
                    "evening": "Rest",
                    "notes": "Confirm hours before travel.",
                }
            ]
            + [
                {
                    "day": i,
                    "title": f"Day {i}",
                    "morning": f"Museum morning {i}",
                    "afternoon": f"Museum afternoon {i}",
                    "evening": "Rest",
                }
                for i in range(2, 6)
            ],
            "dataMode": "llm_suggestion",
            "searchedAt": f"2026-12-05T01:00:0{calls['n']}+00:00",
        }

    monkeypatch.setattr(ilm, "generate_llm_itinerary", fake_gen)
    monkeypatch.setattr(ilm, "regenerate_with_feedback", lambda **kwargs: None)
    brief = {
        "destination": "Tokyo",
        "start_date": "2027-06-01",
        "end_date": "2027-06-05",
        "language": "en",
        "interests": ["museums"],
        "pace": "relaxed",
        "delegated": [],
    }

    first = build_itinerary(brief)
    second = build_itinerary(brief)

    assert calls["n"] >= 2
    assert first["searchedAt"] != second["searchedAt"]
    assert "tokyo national museum" in first["days"][0]["morning"].lower()
    assert first.get("dataMode") == "llm_suggestion"


def test_plan_trip_ignores_previous_live_results(monkeypatch):
    from smartflight.agent.search_hotels_node import search_hotels_node

    monkeypatch.setattr(
        "smartflight.agent.search_hotels_node.search_hotels",
        lambda brief: [{"id": "fresh", "searchedAt": "now"}],
    )
    monkeypatch.setattr(
        "smartflight.agent.plan_trip.build_itinerary",
        lambda brief, attractions=None, **kwargs: {
            "destination": brief["destination"],
            "days": [],
            "searchedAt": "now",
        },
    )
    monkeypatch.setattr("smartflight.agent.plan_trip.search_scenic_5a", lambda brief, limit=20: [])

    state = {
        "progress_id": None,
        "travel_intent": TRIP_INTENT,
        "trip_brief": {"destination": "Tokyo", "start_date": "2027-06-01"},
        "hotel_choices": [{"id": "stale", "pricePerNight": 999}],
        "itinerary_plan": {"summary": "old plan", "days": []},
    }
    hotels = search_hotels_node(state)
    result = plan_trip_node(state)

    assert hotels["hotel_choices"][0]["id"] == "fresh"
    assert result["itinerary_plan"]["searchedAt"] == "now"
    # Itinerary node must not rewrite hotel cards (parallel hotel node owns them).
    assert "hotel_choices" not in result


def test_route_waits_for_a_confirmed_brief_before_searching():
    waiting = {
        "travel_intent": {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True},
        "flight_query": {"from_airport": "SIN", "to_airports": ["HND"]},
        "clarification": None,
        "error_message": None,
        "trip_clarification": {"action": "discuss", "can_plan": False},
        "turn_decision": {
            "business_ops": ["flight_search", "hotel_search", "plan_itinerary"],
            "act": "clarify",
            "execution_intent": {
                "wants_flights": True,
                "wants_hotels": True,
                "wants_itinerary": True,
                "wants_attractions": False,
            },
        },
    }
    assert route_after_extraction(waiting) == "end"

    ready = {
        "travel_intent": {"wants_flights": False, "wants_itinerary": True, "wants_hotels": True},
        "flight_query": None,
        "clarification": None,
        "error_message": None,
        "trip_clarification": {"action": "plan", "can_plan": True},
        "turn_decision": {
            "business_ops": ["hotel_search", "plan_itinerary"],
            "act": "execute",
            "execution_intent": {
                "wants_flights": False,
                "wants_hotels": True,
                "wants_itinerary": True,
                "wants_attractions": False,
            },
        },
    }
    assert route_after_extraction(ready) == ["search_hotels", "plan_trip"]

    flights_and_trip = {
        **ready,
        "travel_intent": {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True},
        "flight_query": {"from_airport": "SIN", "to_airports": ["HND"]},
        "turn_decision": {
            "business_ops": ["flight_search", "hotel_search", "plan_itinerary"],
            "act": "execute",
            "execution_intent": {
                "wants_flights": True,
                "wants_hotels": True,
                "wants_itinerary": True,
                "wants_attractions": False,
            },
        },
    }
    # Flights, hotels, and itinerary fan out independently (no sequential blocking).
    assert route_after_extraction(flights_and_trip) == [
        "search_flights",
        "search_hotels",
        "plan_trip",
    ]
    assert route_after_flights(flights_and_trip) == "end"

    flight_only = {
        "travel_intent": {"wants_flights": True, "wants_itinerary": False, "wants_hotels": False},
        "flight_query": {"from_airport": "SIN", "to_airports": ["HND"]},
        "clarification": None,
        "error_message": None,
        "trip_clarification": None,
        "turn_decision": {
            "business_ops": ["flight_search"],
            "act": "execute",
            "execution_intent": {
                "wants_flights": True,
                "wants_hotels": False,
                "wants_itinerary": False,
                "wants_attractions": False,
            },
        },
    }
    assert route_after_extraction(flight_only) == "search_flights"


def test_sticky_itinerary_does_not_rerun_plan_on_quote_refresh():
    """After a planned trip, refreshing flights+hotels must not call plan_trip."""
    refresh = {
        "travel_intent": {
            "wants_flights": True,
            "wants_itinerary": True,
            "wants_hotels": True,
            "wants_attractions": False,
        },
        "flight_query": {"from_airport": "TFU", "to_airports": ["KWL"]},
        "clarification": None,
        "error_message": None,
        "trip_clarification": {"action": "plan", "can_plan": True},
        "itinerary_plan": {"destination": "Guilin", "days": [{"day": 1}]},
        "turn_decision": {
            "act": "execute",
            "task_relation": "refresh",
            "business_ops": ["flight_search", "hotel_search"],
            "execution_intent": {
                "wants_flights": True,
                "wants_hotels": True,
                "wants_itinerary": False,
                "wants_attractions": False,
            },
        },
    }
    assert route_after_extraction(refresh) == ["search_flights", "search_hotels"]

    hotel_only_refresh = {
        **refresh,
        "turn_decision": {
            "act": "execute",
            "task_relation": "refresh",
            "business_ops": ["hotel_search"],
            "execution_intent": {
                "wants_flights": False,
                "wants_hotels": True,
                "wants_itinerary": False,
                "wants_attractions": False,
            },
        },
    }
    assert route_after_extraction(hotel_only_refresh) == "search_hotels"


def test_guardrail_accepts_hotel_request(monkeypatch):
    """Thin guardrail passes when TurnDecision already enabled hotels."""
    result = guardrail_module.intent_guardrail_node(
        {
            "user_input": "订东京的酒店",
            "user_context": {},
            "flight_query": None,
            "clarification": None,
            "flight_preference": None,
            "flight_choices": None,
            "error_message": None,
            "history": [],
            "travel_intent": {
                "wants_flights": False,
                "wants_hotels": True,
                "wants_itinerary": False,
                "wants_attractions": False,
            },
            "turn_decision": {
                "in_scope": True,
                "act": "execute",
                "task_relation": "new_task",
                "business_ops": ["hotel_search"],
                "language": "zh",
            },
        }
    )

    assert result.get("error_message") is None


def test_llm_patch_drives_brief_without_text_heuristics():
    """Agent path: structured extraction alone fills the brief; regex is off."""
    intent = {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True}
    brief, clarification = advance_trip_discussion(
        None,
        "Plan a 5-day Paris trip and book the tickets and hotel. "
        "We plan to depart on Dec 30th. There are 3 of us.",
        intent,
        llm_patch={
            "destination": "Paris",
            "start_date": "2026-12-30",
            "days": 5,
            "nights": 4,
            "nights_explicit": False,
            "travelers": 3,
            "wants_flights": True,
            "wants_itinerary": True,
            "wants_hotels": True,
        },
        today=TODAY,
        use_text_heuristics=False,
    )
    assert brief["destination"] == "Paris"
    assert brief["start_date"] == "2026-12-30"
    assert brief["days"] == 5
    assert brief["nights"] == 4
    assert brief["end_date"] == "2027-01-03"
    assert brief["travelers"] == 3
    assert clarification["needed_fields"] == ["departure_city"]
    assert "nights" not in clarification["needed_fields"]


def test_llm_patch_delegate_and_interests():
    intent = {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True}
    brief, _ = advance_trip_discussion(
        None,
        "ignored when heuristics off",
        intent,
        llm_patch={
            "destination": "Paris",
            "departure_city": "Singapore",
            "start_date": "2026-12-30",
            "days": 5,
            "nights": 4,
            "travelers": 3,
            "interests": ["Museums", "galleries"],
            "delegate_remaining": True,
        },
        today=TODAY,
        use_text_heuristics=False,
    )
    assert brief["interests"] == ["museums"]
    assert "interests" not in brief["delegated"]
    assert "pace" in brief["delegated"]
    # Optional hotel filters are not part of preference gates / auto-delegate.
    assert "hotel_budget" not in brief["delegated"]


def test_extract_trip_node_uses_llm_patch(monkeypatch):
    from smartflight.agent import extract_trip as extract_trip_module

    class _FakeSettings:
        openai_enabled = True
        openai_api_key = "test-key"
        llm_enabled = True
        DEEPSEEK_API_KEY = "test-key"

    monkeypatch.setattr(extract_trip_module, "settings", _FakeSettings())
    monkeypatch.setattr(
        extract_trip_module,
        "_llm_patch",
        lambda state, intent: {
            "destination": "Paris",
            "departure_city": "Singapore",
            "start_date": "2026-12-30",
            "days": 5,
            "nights": 4,
            "nights_explicit": False,
            "travelers": 3,
            "interests": ["museums"],
            "delegate_remaining": True,
            "wants_flights": True,
            "wants_itinerary": True,
            "wants_hotels": True,
        },
    )

    result = extract_trip_module.extract_trip_node(
        {
            "user_input": "whatever phrasing the model already understood",
            "travel_intent": {"wants_flights": False, "wants_itinerary": True, "wants_hotels": True},
            "trip_brief": None,
            "history": [],
            "progress_id": None,
        }
    )

    assert result["travel_intent"]["wants_flights"] is True
    assert result["trip_brief"]["destination"] == "Paris"
    assert result["trip_brief"]["travelers"] == 3
    assert result["trip_brief"]["interests"] == ["museums"]
    assert result["trip_clarification"]["phase"] == "confirm"


def test_theme_plurals_and_aliases_normalize_robustly():
    from smartflight.services.destination_guides import pick_stops
    from smartflight.services.themes import extract_themes_from_text, normalize_themes

    assert extract_themes_from_text("museums") == ["museums"]
    assert extract_themes_from_text("museum") == ["museums"]
    assert extract_themes_from_text("MUSEUMS.") == ["museums"]
    assert extract_themes_from_text("art galleries and restaurants") == ["art", "museums", "food"]
    assert extract_themes_from_text("I will depart from Shanghai") == []
    assert "art" not in extract_themes_from_text("depart")
    assert normalize_themes(["Museums", "Foods", "历史"]) == ["museums", "food", "history"]

    museum_stops = pick_stops("Paris", ["museums"], 6)
    assert any("museum" in stop["name"].lower() or "musée" in stop["name"].lower() for stop in museum_stops[:4])


def test_museums_kept_when_user_delegates_the_rest():
    intent = {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True}
    brief, clarification = advance_trip_discussion(
        None,
        "Plan a 5-day Paris trip and book the flight tickets and hotel",
        intent,
        today=TODAY,
    )
    assert "departure_city" in clarification["needed_fields"]

    brief, clarification = advance_trip_discussion(
        brief,
        "From Singapore. Dec 30th, 4 nights, 3 people",
        intent,
        today=TODAY,
        history=[{"user_input": "Plan a 5-day Paris trip and book the flight tickets and hotel"}],
    )
    assert brief["departure_city"] == "Singapore"
    assert brief["destination"] == "Paris"
    assert clarification["phase"] == "preferences"

    brief, clarification = advance_trip_discussion(
        brief,
        "museums. you decice the else",
        intent,
        today=TODAY,
    )
    assert brief["interests"] == ["museums"]
    assert "interests" not in brief["delegated"]
    assert "pace" in brief["delegated"]
    assert clarification["phase"] == "confirm"
    assert "museums" in clarification["question"].lower()
    assert "i'll choose" in clarification["question"].lower()


def test_paris_itinerary_fills_all_days_from_llm_theme(monkeypatch):
    from smartflight.services import itinerary_llm as ilm

    def fake_gen(**kwargs):
        days = []
        for i, (morning_name, afternoon_name) in enumerate(
            [
                ("Louvre Museum", "Tuileries Garden"),
                ("Musée d'Orsay", "Seine cruise"),
                ("Centre Pompidou", "Le Marais walk"),
                ("Sainte-Chapelle", "Île de la Cité"),
                ("Eiffel Tower", "Trocadéro views"),
            ],
            start=1,
        ):
            days.append(
                {
                    "day": i,
                    "title": f"Day {i}",
                    "morning": morning_name,
                    "afternoon": afternoon_name,
                    "evening": "Local dinner",
                }
            )
        return {
            "destination": "Paris",
            "summary": "LLM 5-day Paris museum outline.",
            "days": days,
            "dataMode": "llm_suggestion",
            "searchedAt": "t",
        }

    monkeypatch.setattr(ilm, "generate_llm_itinerary", fake_gen)
    monkeypatch.setattr(ilm, "regenerate_with_feedback", lambda **kwargs: None)

    plan = build_itinerary(
        {
            "destination": "Paris",
            "start_date": "2026-12-30",
            "end_date": "2027-01-03",
            "days": 5,
            "language": "en",
            "interests": ["museums"],
            "pace": "moderate",
            "delegated": ["pace", "hotel_budget", "hotel_area"],
        }
    )

    assert len(plan["days"]) == 5
    assert "louvre" in plan["days"][0]["morning"].lower()
    for day in plan["days"]:
        assert "Free morning" not in day["morning"]
        assert "Free afternoon" not in day["afternoon"]


def test_flight_bridge_uses_brief_departure_city():
    from smartflight.services.trip_flight_bridge import enrich_flight_state_from_trip

    enriched = enrich_flight_state_from_trip(
        {
            "travel_intent": {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True},
            "trip_brief": {
                "destination": "Paris",
                "departure_city": "Singapore",
                "start_date": "2026-12-30",
                "end_date": "2027-01-03",
                "travelers": 3,
            },
            "history": [],
            "user_input": "yes",
        }
    )

    assert enriched["clarification"] is None
    assert enriched["flight_query"]["from_airport"] == "SIN"
    assert "CDG" in enriched["flight_query"]["to_airports"]
    assert enriched["flight_query"]["departure_date"] == "2026-12-30"
    assert enriched["flight_query"]["passengers"] == 3


def _ready_london_brief(**overrides):
    brief = {
        "destination": "London",
        "destination_label": "london",
        "start_date": "2026-12-30",
        "end_date": "2027-01-03",
        "days": 5,
        "nights": 4,
        "travelers": 3,
        "departure_city": "Beijing",
        "interests": None,
        "pace": None,
        "delegated": ["interests", "pace", "hotel_budget", "hotel_area"],
        "discussed": ["interests", "pace", "hotel_budget", "hotel_area"],
        "confirmed": True,
        "discussion_phase": "ready",
        "language": "en",
        "nights_explicit": False,
        "date_conflict_accepted": False,
        "hotel_budget_per_night": None,
        "hotel_budget_currency": None,
        "hotel_area": None,
    }
    brief.update(overrides)
    return brief


FULL_TRIP_INTENT = {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True}


def test_destination_change_overwrites_brief_and_reseeds_airports():
    """Mid-trip 'go to Paris instead' must leave London and drop LHR/LGW."""
    from smartflight.services.trip_flight_bridge import enrich_flight_state_from_trip

    brief, clarification = advance_trip_discussion(
        _ready_london_brief(),
        "I've changed my mind. I want to go to Paris instead",
        FULL_TRIP_INTENT,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["destination"] == "Paris"
    assert brief["departure_city"] == "Beijing"
    assert clarification["phase"] == "confirm"
    assert clarification["can_plan"] is False

    enriched = enrich_flight_state_from_trip(
        {
            "travel_intent": FULL_TRIP_INTENT,
            "trip_brief": brief,
            "history": [],
            "user_input": "I've changed my mind. I want to go to Paris instead",
            "flight_query": {
                "from_airport": "PEK",
                "to_airports": ["LHR", "LGW"],
                "departure_date": "2026-12-30",
                "return_date": "2027-01-03",
                "trip": "round_trip",
                "passengers": 3,
            },
        }
    )
    assert enriched["clarification"] is None
    assert enriched["flight_query"]["from_airport"] == "PEK"
    assert enriched["flight_query"]["to_airports"] == ["CDG", "ORY"]
    assert "LHR" not in enriched["flight_query"]["to_airports"]


def test_incremental_travelers_days_and_start_date_overwrite():
    """Ready brief accepts mid-trip traveler and date patches, then asks to reconfirm."""
    previous = _ready_london_brief()

    brief, clarification = advance_trip_discussion(
        previous,
        "actually 4 of us",
        FULL_TRIP_INTENT,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["travelers"] == 4
    assert brief["destination"] == "London"
    assert clarification["phase"] == "confirm"

    brief, clarification = advance_trip_discussion(
        {**brief, "confirmed": False, "discussion_phase": "confirm"},
        "make it 7 days",
        FULL_TRIP_INTENT,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["days"] == 7
    assert brief["nights"] == 6
    assert brief["start_date"] == "2026-12-30"
    assert brief["end_date"] == "2027-01-05"
    assert clarification["phase"] == "confirm"

    brief, clarification = advance_trip_discussion(
        {**brief, "confirmed": False, "discussion_phase": "confirm"},
        "depart 2027-01-05 instead",
        FULL_TRIP_INTENT,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["start_date"] == "2027-01-05"
    assert brief["days"] == 7
    assert brief["nights"] == 6
    assert brief["end_date"] == "2027-01-11"
    assert clarification["phase"] == "confirm"

    brief, clarification = advance_trip_discussion(
        brief,
        "yes",
        FULL_TRIP_INTENT,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert clarification["phase"] == "ready"
    assert clarification["action"] == "plan"
    assert brief["travelers"] == 4
    assert brief["days"] == 7
    assert brief["start_date"] == "2027-01-05"


def test_incremental_pace_budget_area_and_interests_overwrite():
    previous = _ready_london_brief(pace="moderate")

    brief, clarification = advance_trip_discussion(
        previous,
        "packed pace, museums, budget 150 per night, stay in Marais",
        FULL_TRIP_INTENT,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["pace"] == "packed"
    assert brief["interests"] == ["museums"]
    assert brief["hotel_budget_per_night"] == 150.0
    assert brief["hotel_area"] == "Marais"
    assert "pace" not in brief["delegated"]
    assert "interests" not in brief["delegated"]
    assert "hotel_budget" not in brief["delegated"]
    assert "hotel_area" not in brief["delegated"]
    assert clarification["phase"] == "confirm"


def test_incremental_origin_change_reseeds_from_airport():
    from smartflight.services.trip_flight_bridge import enrich_flight_state_from_trip

    brief, clarification = advance_trip_discussion(
        _ready_london_brief(),
        "fly from Shanghai instead",
        FULL_TRIP_INTENT,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["departure_city"] == "Shanghai"
    assert brief["destination"] == "London"
    assert clarification["phase"] == "confirm"

    enriched = enrich_flight_state_from_trip(
        {
            "travel_intent": FULL_TRIP_INTENT,
            "trip_brief": brief,
            "history": [],
            "user_input": "fly from Shanghai instead",
            "flight_query": {
                "from_airport": "PEK",
                "to_airports": ["LHR", "LGW"],
                "departure_date": "2026-12-30",
                "return_date": "2027-01-03",
                "trip": "round_trip",
                "passengers": 3,
            },
        }
    )
    assert enriched["flight_query"]["from_airport"] == "PVG"
    assert enriched["flight_query"]["to_airports"] == ["LHR", "LGW"]
    assert enriched["flight_query"]["passengers"] == 3


def test_chengdu_origin_and_llm_airport_fallback(monkeypatch):
    """Unknown / CN cities: free-form departure parse + LLM IATA when not in the table."""
    from smartflight.services import trip_flight_bridge as bridge
    from smartflight.services.trip_discussion import find_departure_city

    assert find_departure_city("From Chengdu") == "Chengdu"
    assert find_departure_city("I will fly from Chengdu") == "Chengdu"

    brief, clarification = advance_trip_discussion(
        {
            "destination": "Bali",
            "destination_label": "Bali",
            "start_date": "2026-12-20",
            "end_date": "2026-12-26",
            "days": 7,
            "travelers": 3,
            "language": "en",
            "discussion_phase": "constraints",
            "delegated": ["pace"],
            "discussed": ["pace", "interests"],
            "interests": ["food"],
            "confirmed": False,
            "nights_explicit": False,
            "date_conflict_accepted": False,
        },
        "I will fly from Chengdu",
        FULL_TRIP_INTENT,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["departure_city"] == "Chengdu"
    assert "departure_city" not in (clarification.get("needed_fields") or [])

    # Static map still wins for Chengdu (EN + ZH); not CTU-only.
    assert bridge.airports_for_city("Chengdu", allow_llm=False) == ["CTU", "TFU"]
    assert bridge.airports_for_city("成都", allow_llm=False) == ["CTU", "TFU"]

    bridge.clear_airport_cache()
    calls: list[str] = []

    def fake_llm(city: str) -> list[str]:
        calls.append(city)
        return ["XYZ"]

    monkeypatch.setattr(bridge, "_llm_resolve_airports", fake_llm)
    # Force miss on the static table.
    assert bridge.airports_for_city("Phuket") == ["XYZ"]
    assert calls == ["Phuket"]
    # Cached — no second LLM call.
    assert bridge.airports_for_city("Phuket") == ["XYZ"]
    assert calls == ["Phuket"]

    enriched = bridge.enrich_flight_state_from_trip(
        {
            "travel_intent": FULL_TRIP_INTENT,
            "trip_brief": {
                "destination": "Bali",
                "departure_city": "Phuket",
                "start_date": "2026-12-20",
                "end_date": "2026-12-26",
                "travelers": 3,
            },
            "history": [],
            "user_input": "yes",
        }
    )
    assert enriched["clarification"] is None
    assert enriched["flight_query"]["from_airport"] == "XYZ"
    assert enriched["flight_query"]["to_airports"] == ["DPS"]
    bridge.clear_airport_cache()


def test_llm_patch_incremental_days_overwrite():
    """Agent-path patch overwrites days even when text heuristics are off."""
    brief, clarification = advance_trip_discussion(
        _ready_london_brief(),
        "whatever the model already understood",
        FULL_TRIP_INTENT,
        llm_patch={"days": 7},
        today=TODAY,
        use_text_heuristics=False,
    )
    assert brief["days"] == 7
    assert brief["nights"] == 6
    assert brief["end_date"] == "2027-01-05"
    assert clarification["phase"] == "confirm"


def test_one_week_and_will_depart_parse():
    from smartflight.services.trip_discussion import _find_duration_days, _find_travelers, mentions_flights

    assert _find_duration_days("1 week") == 7
    assert _find_duration_days("a week") == 7
    assert _find_duration_days("2 weeks") == 14
    assert _find_duration_days("after 1 week") is None
    assert _find_travelers("3 will depart on 2026/12/30 from Beijing") == 3
    assert mentions_flights("3 will depart on 2026/12/30 from Beijing")

    intent = FULL_TRIP_INTENT
    brief, clarification = advance_trip_discussion(
        {
            "destination": "Bali",
            "destination_label": "Bali",
            "language": "en",
            "discussion_phase": "constraints",
            "delegated": [],
            "discussed": [],
            "confirmed": False,
            "nights_explicit": False,
            "date_conflict_accepted": False,
        },
        "1 week",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["days"] == 7
    assert brief["nights"] == 6

    brief, clarification = advance_trip_discussion(
        brief,
        "3 will depart on 2026/12/30 from Beijing",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["travelers"] == 3
    assert brief["departure_city"] == "Beijing"
    assert brief["start_date"] == "2026-12-30"
    assert clarification["phase"] in {"preferences", "confirm"}


def test_bali_llm_itinerary_fills_week(monkeypatch):
    from smartflight.services import itinerary_llm as ilm

    def fake_gen(**kwargs):
        days = []
        for i in range(1, 8):
            days.append(
                {
                    "day": i,
                    "title": f"Day {i}",
                    "morning": f"Bali morning activity {i}",
                    "afternoon": f"Bali afternoon activity {i}",
                    "evening": "Local dinner",
                }
            )
        return {
            "destination": "Bali",
            "summary": "LLM 7-day Bali outline with beaches and temples.",
            "days": days,
            "dataMode": "llm_suggestion",
            "searchedAt": "t",
        }

    monkeypatch.setattr(ilm, "generate_llm_itinerary", fake_gen)
    monkeypatch.setattr(ilm, "regenerate_with_feedback", lambda **kwargs: None)

    plan = build_itinerary(
        {
            "destination": "Bali",
            "start_date": "2026-12-30",
            "end_date": "2027-01-05",
            "days": 7,
            "language": "en",
            "interests": None,
            "pace": "moderate",
            "delegated": ["interests", "pace", "hotel_budget", "hotel_area"],
        }
    )
    assert len(plan["days"]) == 7
    assert plan.get("dataMode") == "llm_suggestion"
    for day in plan["days"]:
        assert "Free morning" not in day["morning"]
        assert "Free afternoon" not in day["afternoon"]


def test_guardrail_honors_turn_decision_without_reclassifying(monkeypatch):
    """Guardrail is a thin scope gate; product intent already lives on TurnDecision."""
    from smartflight.agent import guardrail as guardrail_module

    result = guardrail_module.intent_guardrail_node(
        {
            "user_input": "I want to go to somewhere warm for this winter vacation",
            "progress_id": None,
            "history": [],
            "travel_intent": {
                "wants_flights": True,
                "wants_itinerary": True,
                "wants_hotels": True,
                "wants_attractions": True,
            },
            "trip_brief": None,
            "trip_clarification": None,
            "clarification": None,
            "flight_query": None,
            "turn_decision": {
                "in_scope": True,
                "act": "execute",
                "task_relation": "new_task",
                "business_ops": ["flight_search", "hotel_search", "plan_itinerary"],
                "language": "en",
            },
        }
    )
    assert result.get("error_message") is None


def test_warm_winter_vacation_recommends_destinations(monkeypatch):
    monkeypatch.setattr(
        "smartflight.services.destination_recommend._llm_recommend",
        lambda **kwargs: [],
    )

    brief, clarification = advance_trip_discussion(
        None,
        "I want to go to somewhere warm for this winter vacation",
        {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True},
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["destination"] is None
    assert "warm" in (brief["destination_criteria"] or [])
    assert brief["destination_season_hint"] == "winter"
    assert clarification["phase"] == "destination_pick"
    assert clarification["needed_fields"] == ["destination_choice"]
    options = brief["destination_options"] or []
    assert len(options) >= 3
    cities = [option["city"] for option in options]
    assert any(city in {"Bangkok", "Bali", "Singapore", "Sydney", "Dubai"} for city in cities)
    assert "Sapporo" not in cities
    assert "1." in clarification["question"]


def test_agent_patch_warm_vacation_depart_guangzhou_alone(monkeypatch):
    """Agent path: LLM turn patch alone — no text heuristics — drives warm+origin+solo."""
    monkeypatch.setattr(
        "smartflight.services.destination_recommend._llm_recommend",
        lambda **kwargs: [],
    )
    msg = (
        "I want to spend my 7-day winter vacation in somewhere warm. "
        "I plan to depart from Guangzhou on Dec 20th alone."
    )
    intent = FULL_TRIP_INTENT
    brief, clarification = advance_trip_discussion(
        None,
        msg,
        intent,
        llm_patch={
            "turn_intents": [
                "request_destination_suggestions",
                "set_departure",
                "set_dates",
                "set_duration",
                "set_travelers",
                "set_product_flags",
            ],
            "destination_criteria": ["warm"],
            "destination_season_hint": "winter",
            "wants_destination_suggestions": True,
            "clear_destination": True,
            "departure_city": "Guangzhou",
            "start_date": "2026-12-20",
            "days": 7,
            "travelers": 1,
            "wants_flights": True,
            "wants_itinerary": True,
            "wants_hotels": True,
        },
        today=TODAY,
        use_text_heuristics=False,
    )
    assert brief["destination"] is None
    assert brief["departure_city"] == "Guangzhou"
    assert brief["travelers"] == 1
    assert brief["days"] == 7
    assert brief["start_date"] == "2026-12-20"
    assert "warm" in (brief["destination_criteria"] or [])
    assert clarification["phase"] == "destination_pick"
    cities = [option["city"] for option in brief["destination_options"] or []]
    assert "Guangzhou" not in cities
    assert any(city in {"Bangkok", "Bali", "Singapore", "Sydney", "Dubai"} for city in cities)


def test_agent_patch_recommend_clears_wrong_destination(monkeypatch):
    """Agent path: clear_destination / request suggestions unlocks a bad locked city."""
    monkeypatch.setattr(
        "smartflight.services.destination_recommend._llm_recommend",
        lambda **kwargs: [],
    )
    locked = {
        "destination": "Guangzhou",
        "destination_label": "guangzhou",
        "departure_city": "Guangzhou",
        "destination_criteria": ["warm"],
        "destination_season_hint": "winter",
        "start_date": "2026-12-20",
        "end_date": "2026-12-26",
        "days": 7,
        "nights": 6,
        "travelers": 1,
        "language": "en",
        "discussion_phase": "confirm",
        "destination_options": None,
        "delegated": ["pace"],
        "discussed": ["pace", "interests"],
        "interests": ["food"],
        "confirmed": False,
        "nights_explicit": False,
        "date_conflict_accepted": False,
    }
    brief, clarification = advance_trip_discussion(
        locked,
        "You should recommend the destination",
        FULL_TRIP_INTENT,
        llm_patch={
            "turn_intents": ["request_destination_suggestions", "clear_destination"],
            "wants_destination_suggestions": True,
            "clear_destination": True,
            "destination_criteria": ["warm"],
        },
        today=TODAY,
        use_text_heuristics=False,
    )
    assert brief["destination"] is None
    assert brief["departure_city"] == "Guangzhou"
    assert clarification["phase"] == "destination_pick"
    assert brief["destination_options"]


def test_normalize_turn_patch_strips_origin_as_destination():
    from smartflight.agent.extract_trip import _normalize_turn_patch

    cleaned = _normalize_turn_patch(
        {
            "turn_intents": ["set_departure", "request_destination_suggestions", "set_travelers"],
            "destination": "Guangzhou",
            "departure_city": "Guangzhou",
            "travelers": 1,
            "destination_criteria": ["warm"],
        }
    )
    assert "destination" not in cleaned
    assert cleaned["clear_destination"] is True
    assert cleaned["wants_destination_suggestions"] is True
    assert cleaned["departure_city"] == "Guangzhou"


def test_destination_pick_by_number_city_and_you_decide():
    intent = {"wants_flights": False, "wants_itinerary": True, "wants_hotels": False}
    brief, clarification = advance_trip_discussion(
        None,
        "I want to go to somewhere warm for this winter vacation",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert clarification["phase"] == "destination_pick"
    options = brief["destination_options"]
    assert options

    by_number, clarification = advance_trip_discussion(
        brief,
        "2",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert by_number["destination"] == options[1]["city"]
    assert clarification["phase"] == "constraints"
    needed = clarification["needed_fields"]
    assert "dates" in needed or "travelers" in needed or "duration" in needed

    brief, clarification = advance_trip_discussion(
        None,
        "somewhere warm for winter vacation",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    by_name, clarification = advance_trip_discussion(
        brief,
        "Bali",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert by_name["destination"] == "Bali"
    assert clarification["phase"] == "constraints"

    brief, clarification = advance_trip_discussion(
        None,
        "somewhere warm for winter vacation",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    top = brief["destination_options"][0]["city"]
    decided, clarification = advance_trip_discussion(
        brief,
        "you decide",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert decided["destination"] == top
    assert clarification["phase"] == "constraints"


def test_colder_instead_regenerates_cold_options():
    intent = {"wants_flights": False, "wants_itinerary": True, "wants_hotels": False}
    brief, _ = advance_trip_discussion(
        None,
        "somewhere warm for this winter vacation",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    brief, _ = advance_trip_discussion(
        brief,
        "Bali",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["destination"] == "Bali"

    brief, clarification = advance_trip_discussion(
        brief,
        "somewhere colder instead",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["destination"] is None
    assert "cold" in (brief["destination_criteria"] or [])
    assert clarification["phase"] == "destination_pick"
    cities = [option["city"] for option in brief["destination_options"] or []]
    assert any(city in {"Sapporo", "Seoul", "Tokyo", "New York"} for city in cities)
    assert "Bali" not in cities
    assert "Bangkok" not in cities


def test_london_llm_itinerary_fills_five_days(monkeypatch):
    from smartflight.services import itinerary_llm as ilm

    def fake_london(**kwargs):
        days = []
        for i in range(1, 6):
            days.append(
                {
                    "day": i,
                    "title": f"Day {i}",
                    "morning": f"London morning {i}",
                    "afternoon": f"London afternoon {i}",
                    "evening": "Pub dinner",
                }
            )
        return {
            "destination": "London",
            "summary": "LLM 5-day London winter outline.",
            "days": days,
            "dataMode": "llm_suggestion",
            "searchedAt": "t",
        }

    monkeypatch.setattr(ilm, "generate_llm_itinerary", fake_london)
    monkeypatch.setattr(ilm, "regenerate_with_feedback", lambda **kwargs: None)

    plan = build_itinerary(
        {
            "destination": "London",
            "start_date": "2026-12-30",
            "end_date": "2027-01-03",
            "days": 5,
            "language": "en",
            "interests": None,
            "pace": "moderate",
            "delegated": ["interests", "pace", "hotel_budget", "hotel_area"],
        }
    )

    assert len(plan["days"]) == 5
    assert plan.get("dataMode") == "llm_suggestion"
    for day in plan["days"]:
        assert "Free morning" not in day["morning"]
        assert "Free afternoon" not in day["afternoon"]


def test_fallback_conversation_persists_and_researches(monkeypatch):
    from smartflight.services import itinerary_llm as ilm

    hotel_calls = {"n": 0}

    def counting_hotels(brief):
        hotel_calls["n"] += 1
        # Avoid live Google Hotels HTTP in this conversation regression.
        return [
            {
                "id": "hotel-quote",
                "name": "Tokyo stay",
                "bookingUrl": "https://example.com",
                "googleHotelsUrl": "https://example.com/g",
                "bookingComUrl": "https://example.com/b",
                "searchedAt": f"t-{hotel_calls['n']}",
                "quoteStatus": "unavailable",
                "priceSource": "unavailable",
                "dataMode": "hotel_unavailable",
            }
        ]

    def fake_gen(**kwargs):
        return {
            "destination": "Tokyo",
            "summary": "LLM Tokyo outline",
            "days": [
                {
                    "day": 1,
                    "title": "Day 1",
                    "morning": "Tokyo National Museum",
                    "afternoon": "Ueno Park",
                    "evening": "Rest",
                }
            ],
            "dataMode": "llm_suggestion",
            "searchedAt": "t",
        }

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", None)
    monkeypatch.setattr(nlu_service.settings, "DEEPSEEK_API_KEY", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr("smartflight.agent.search_hotels_node.search_hotels", counting_hotels)
    monkeypatch.setattr(ilm, "generate_llm_itinerary", fake_gen)
    monkeypatch.setattr(ilm, "regenerate_with_feedback", lambda **kwargs: None)
    monkeypatch.setattr("smartflight.agent.plan_trip.search_scenic_5a", lambda brief, limit=20: [])

    session_id = f"trip-{uuid4()}"
    first = nlu_service.run_flight_search("帮我规划东京行程并订酒店", session_id=session_id)
    assert first["trip_clarification"]["action"] == "discuss"
    assert hotel_calls["n"] == 0

    second = nlu_service.run_flight_search("2个人，6月1日出发，住4晚", session_id=session_id)
    assert second["trip_clarification"]["phase"] == "preferences"
    assert hotel_calls["n"] == 0

    third = nlu_service.run_flight_search("你来定", session_id=session_id)
    assert third["trip_clarification"]["phase"] == "confirm"
    assert hotel_calls["n"] == 0

    fourth = nlu_service.run_flight_search("好的", session_id=session_id)
    assert fourth["trip_clarification"]["action"] == "plan"
    assert fourth["hotel_choices"][0]["quoteStatus"] in {
        "unavailable",
        "historical_reference",
        "live_quote",
        "estimated",
    }
    assert len(fourth["hotel_choices"]) == 1
    # Itinerary-only planning must not dump internal attraction candidates as cards.
    assert fourth.get("attraction_choices") in ([], None)
    assert fourth["itinerary_plan"]["days"]
    searched_once = hotel_calls["n"]
    assert searched_once > 0

    fifth = nlu_service.run_flight_search("重新搜酒店", session_id=session_id)
    assert fifth["trip_clarification"]["action"] == "plan"
    assert hotel_calls["n"] > searched_once
    assert fifth["hotel_choices"][0]["searchedAt"] != fourth["hotel_choices"][0]["searchedAt"]

def test_itinerary_uses_this_turn_attractions(monkeypatch):
    from smartflight.services import itinerary_llm as ilm

    def fake_gen(**kwargs):
        attrs = kwargs.get("attractions") or []
        names = [a.get("name") for a in attrs]
        assert "Forbidden City" in names
        return {
            "destination": "Beijing",
            "summary": "Selected attractions itinerary",
            "days": [
                {
                    "day": 1,
                    "title": "Day 1",
                    "morning": "Forbidden City halls",
                    "afternoon": "Jingshan Park overlook",
                    "evening": "Rest",
                    "notes": "Selected attraction focus; confirm hours before travel.",
                },
                {
                    "day": 2,
                    "title": "Day 2",
                    "morning": "Temple of Heaven morning rites area",
                    "afternoon": "Temple of Heaven park walk",
                    "evening": "Rest",
                },
            ],
            "dataMode": "llm_suggestion",
            "searchedAt": "t",
        }

    monkeypatch.setattr(ilm, "generate_llm_itinerary", fake_gen)
    monkeypatch.setattr(ilm, "regenerate_with_feedback", lambda **kwargs: None)

    plan = build_itinerary(
        {
            "destination": "Beijing",
            "start_date": "2027-06-01",
            "end_date": "2027-06-03",
            "days": 2,
            "language": "en",
            "interests": ["sightseeing"],
            "pace": "moderate",
            "delegated": [],
        },
        attractions=[
            {
                "name": "Forbidden City",
                "entityId": "fc",
                "summary": "Imperial palace",
                "is5A": True,
                "region": "北京市",
                "designationYear": "2007",
                "wikiUrl": "https://en.wikipedia.org/wiki/Forbidden_City",
                "officialUrl": "https://www.mct.gov.cn/example",
            },
            {
                "name": "Temple of Heaven",
                "entityId": "th",
                "summary": "Ming altar",
                "is5A": True,
                "region": "北京市",
                "designationYear": "2007",
                "wikiUrl": "https://en.wikipedia.org/wiki/Temple_of_Heaven",
            },
        ],
    )
    assert "selected" in plan["days"][0]["notes"].lower() or "attraction" in plan["days"][0]["notes"].lower()
    assert "forbidden city" in plan["days"][0]["morning"].lower()


def test_scenic_5a_filters_by_region(monkeypatch):
    from smartflight.services import scenic_5a as scenic_module

    monkeypatch.setattr(
        scenic_module,
        "_load_local_payload",
        lambda: {
            "updated_at": "2026-01-01T00:00:00+00:00",
            "items": [
                {
                    "name": "故宫博物院",
                    "province": "北京市",
                    "city": "北京",
                    "region": "北京市",
                    "grade": "5A",
                    "designationYear": "2007",
                    "entityId": "mct:gugong",
                    "officialUrl": None,
                },
                {
                    "name": "拙政园",
                    "province": "江苏省",
                    "city": "苏州",
                    "region": "江苏省",
                    "grade": "5A",
                    "designationYear": "2007",
                    "entityId": "mct:zhuozheng",
                    "officialUrl": None,
                },
            ],
        },
    )
    rows = scenic_module.search_scenic_5a({"destination": "北京", "scenic_5a_only": True})
    matched = [r for r in rows if not r.get("informational")]
    assert len(matched) == 1
    assert matched[0]["name"] == "故宫博物院"
    assert matched[0]["region"] == "北京市"
    assert matched[0]["designationYear"] == "2007"
    assert matched[0]["officialUrl"] is None
