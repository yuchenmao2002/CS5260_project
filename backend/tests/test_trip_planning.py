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
    assert "hotel_budget" in clarification["needed_fields"]
    assert clarification["can_plan"] is False

    brief, clarification = advance_trip_discussion(brief, "你来定", TRIP_INTENT, today=TODAY)
    assert clarification["phase"] == "confirm"
    assert clarification["can_plan"] is False
    assert "hotel_budget" in brief["delegated"]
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
    assert clarification["phase"] == "preferences"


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
    assert clarification["phase"] == "confirm"
    assert clarification["can_plan"] is False


def test_hotel_search_reads_live_results_every_time_and_does_not_invent_prices(monkeypatch):
    calls = []

    def fake_search(query, limit=6):
        calls.append(query)
        return {
            "query": query,
            "retrieved_at": f"2026-12-05T00:00:0{len(calls)}+00:00",
            "hits": [
                {
                    "title": "Example Hotel - Listing",
                    "url": "https://example.com/hotel",
                    "snippet": "Central hotel with breakfast. Opening hours were not listed.",
                }
            ],
        }

    monkeypatch.setattr("smartflight.services.hotel_search.search_web", fake_search)
    brief = {
        "destination": "Tokyo",
        "start_date": "2027-06-01",
        "end_date": "2027-06-05",
        "travelers": 2,
        "hotel_area": "Asakusa",
        "delegated": [],
    }

    first = search_hotels(brief)
    second = search_hotels(brief)

    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert first[0]["pricePerNight"] is None
    assert second[0]["searchedAt"] != first[0]["searchedAt"]
    assert "checkin=2027-06-01" in first[0]["bookingUrl"]
    assert "checkout=2027-06-05" in first[0]["bookingUrl"]
    assert not hasattr(search_web, "cache_info")


def test_hotel_search_rejects_seo_listicle_fake_prices(monkeypatch):
    """Listicle snippets like 'From US$39' must not become nightly rates."""

    def fake_search(query, limit=6):
        return {
            "query": query,
            "retrieved_at": "2026-12-05T00:00:00+00:00",
            "hits": [
                {
                    "title": "10 Best Tokyo Hotels, Japan (From US$39)",
                    "url": "https://www.booking.com/city/jp/tokyo.html",
                    "snippet": "Great savings on hotels in Tokyo from US$39 per night.",
                },
                {
                    "title": "The Best Tokyo-to Hotels",
                    "url": "https://www.booking.com/region/jp/tokyo.html",
                    "snippet": "The average price per night for a 3-star hotel is $332.",
                },
                {
                    "title": "Park Hyatt Tokyo",
                    "url": "https://www.booking.com/hotel/jp/park-hyatt-tokyo.html",
                    "snippet": "Luxury hotel in Shinjuku. From US$450 (ignore this scraped number).",
                },
            ],
        }

    monkeypatch.setattr("smartflight.services.hotel_search.search_web", fake_search)
    hotels = search_hotels(
        {
            "destination": "Tokyo",
            "start_date": "2026-12-15",
            "end_date": "2026-12-19",
            "travelers": 1,
            "delegated": [],
        }
    )
    names = [hotel["name"] for hotel in hotels]
    assert "10 Best Tokyo Hotels, Japan (From US$39)" not in names
    assert "The Best Tokyo-to Hotels" not in names
    assert all(hotel["pricePerNight"] is None for hotel in hotels)
    assert any(hotel["id"] == "hotel-booking-search" for hotel in hotels)
    assert any(hotel["id"] == "hotel-google-search" for hotel in hotels)
    assert "checkin=2026-12-15" in hotels[-2]["bookingUrl"]


def test_new_york_guide_is_available():
    from smartflight.services.destination_guides import guide_for, pick_stops

    guide = guide_for("New York")
    assert guide is not None
    assert guide["guide_name"] == "nycgo.com"
    stops = pick_stops("New York", ["history", "museums"], 4)
    names = " ".join(stop["name"].lower() for stop in stops)
    assert "metropolitan" in names or "9/11" in names or "statue" in names


def test_unguided_city_uses_model_theme_plan(monkeypatch):
    monkeypatch.setattr(
        "smartflight.services.itinerary_plan._llm_theme_itinerary",
        lambda brief, day_count: (
            [
                [
                    {
                        "name": "Blue Mosque",
                        "area": "Sultanahmet",
                        "themes": ["history"],
                        "url": None,
                        "blurb": "Ottoman mosque.",
                    },
                    {
                        "name": "Hagia Sophia",
                        "area": "Sultanahmet",
                        "themes": ["history"],
                        "url": None,
                        "blurb": "Byzantine landmark.",
                    },
                    None,
                ]
            ],
            [
                {
                    "name": "Blue Mosque",
                    "area": "Sultanahmet",
                    "themes": ["history"],
                    "url": None,
                    "blurb": "Ottoman mosque.",
                },
                {
                    "name": "Hagia Sophia",
                    "area": "Sultanahmet",
                    "themes": ["history"],
                    "url": None,
                    "blurb": "Byzantine landmark.",
                },
            ],
        ),
    )
    monkeypatch.setattr(
        "smartflight.services.itinerary_plan.search_web",
        lambda query, limit=6: {"query": query, "retrieved_at": "t1", "hits": []},
    )
    monkeypatch.setattr(
        "smartflight.services.itinerary_plan.fetch_weather",
        lambda destination, start, end: {
            "summary": None,
            "retrieved_at": "t0",
            "source_url": None,
        },
    )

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

    assert "model" in plan["summary"].lower()
    assert "blue mosque" in plan["days"][0]["morning"].lower()
    assert "hagia sophia" in plan["days"][0]["afternoon"].lower()
    assert "model" in plan["days"][0]["notes"].lower()


def test_itinerary_searches_again_for_every_plan(monkeypatch):
    calls = []

    def fake_search(query, limit=6):
        calls.append(query)
        return {"query": query, "retrieved_at": f"t{len(calls)}", "hits": []}

    def fake_theme(brief, day_count):
        stop = {
            "name": "Tokyo National Museum",
            "area": "Ueno",
            "themes": ["museums"],
            "url": "https://www.tnm.jp/",
            "blurb": "National collections.",
        }
        assignments = [[stop, stop, None] for _ in range(day_count)]
        return assignments, [stop]

    monkeypatch.setattr("smartflight.services.itinerary_plan.search_web", fake_search)
    monkeypatch.setattr("smartflight.services.itinerary_plan._llm_theme_itinerary", fake_theme)
    monkeypatch.setattr("smartflight.services.itinerary_plan._llm_day_plan", lambda *args, **kwargs: None)
    weather_calls = {"count": 0}

    def fake_weather(destination, start, end):
        weather_calls["count"] += 1
        return {
            "summary": "Forecast unavailable",
            "retrieved_at": f"2026-12-05T01:00:0{weather_calls['count']}+00:00",
            "source_url": None,
        }

    monkeypatch.setattr("smartflight.services.itinerary_plan.fetch_weather", fake_weather)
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

    assert len(calls) >= 2
    assert first["searchedAt"] != second["searchedAt"]
    assert "tokyo national museum" in first["days"][0]["morning"].lower()
    assert "model" in first["summary"].lower()


def test_plan_trip_ignores_previous_live_results(monkeypatch):
    monkeypatch.setattr(
        "smartflight.agent.plan_trip.search_hotels",
        lambda brief: [{"id": "fresh", "searchedAt": "now"}],
    )
    monkeypatch.setattr(
        "smartflight.agent.plan_trip.build_itinerary",
        lambda brief: {"destination": brief["destination"], "days": [], "searchedAt": "now"},
    )

    result = plan_trip_node(
        {
            "progress_id": None,
            "travel_intent": TRIP_INTENT,
            "trip_brief": {"destination": "Tokyo", "start_date": "2027-06-01"},
            "hotel_choices": [{"id": "stale", "pricePerNight": 999}],
            "itinerary_plan": {"summary": "old plan", "days": []},
        }
    )

    assert result["hotel_choices"][0]["id"] == "fresh"
    assert result["itinerary_plan"]["searchedAt"] == "now"


def test_route_waits_for_a_confirmed_brief_before_searching():
    waiting = {
        "travel_intent": {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True},
        "flight_query": {"from_airport": "SIN", "to_airports": ["HND"]},
        "clarification": None,
        "error_message": None,
        "trip_clarification": {"action": "discuss", "can_plan": False},
    }
    assert route_after_extraction(waiting) == "end"

    ready = {
        "travel_intent": {"wants_flights": False, "wants_itinerary": True, "wants_hotels": True},
        "flight_query": None,
        "clarification": None,
        "error_message": None,
        "trip_clarification": {"action": "plan", "can_plan": True},
    }
    assert route_after_extraction(ready) == "plan_trip"

    flights_and_trip = {
        **ready,
        "travel_intent": {"wants_flights": True, "wants_itinerary": True, "wants_hotels": True},
        "flight_query": {"from_airport": "SIN"},
    }
    assert route_after_extraction(flights_and_trip) == "search_flights"
    assert route_after_flights(flights_and_trip) == "plan_trip"

    flight_only = {
        "flight_query": {"from_airport": "SIN", "to_airports": ["HND"]},
        "clarification": None,
        "error_message": None,
    }
    assert route_after_extraction(flight_only) == "search_flights"


def test_guardrail_accepts_hotel_request(monkeypatch):
    class FakeCompletions:
        def parse(self, model, messages, response_format):
            parsed = response_format(
                is_flight_related=False,
                wants_flights=False,
                wants_itinerary=False,
                wants_hotels=True,
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])

    class FakeOpenAIClient:
        def __init__(self, api_key=None):
            self.beta = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    monkeypatch.setattr(guardrail_module.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(guardrail_module.settings, "DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(guardrail_module, "get_llm_client", lambda: FakeOpenAIClient())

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
        }
    )

    assert result["error_message"] is None
    assert result["travel_intent"]["wants_hotels"] is True
    assert result["travel_intent"]["wants_flights"] is False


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
    assert "hotel_budget" in brief["delegated"]


def test_extract_trip_node_uses_llm_patch(monkeypatch):
    from smartflight.agent import extract_trip as extract_trip_module

    class _FakeSettings:
        openai_enabled = True
        openai_api_key = "test-key"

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
    def fake_theme(brief, day_count):
        names = [
            ("Louvre Museum", "Eiffel Tower"),
            ("Musée d'Orsay", "Montmartre & Sacré-Cœur"),
            ("Centre Pompidou", "Le Marais"),
            ("Sainte-Chapelle", "Latin Quarter & Pantheon"),
            ("Musée Rodin", "Canal Saint-Martin"),
        ]
        assignments = []
        stops = []
        for index in range(day_count):
            morning_name, afternoon_name = names[index % len(names)]
            morning = {
                "name": morning_name,
                "area": "Paris",
                "themes": ["museums"],
                "url": None,
                "blurb": "Model pick.",
            }
            afternoon = {
                "name": afternoon_name,
                "area": "Paris",
                "themes": ["sightseeing"],
                "url": None,
                "blurb": "Model pick.",
            }
            assignments.append([morning, afternoon, None])
            stops.extend([morning, afternoon])
        return assignments, stops

    monkeypatch.setattr("smartflight.services.itinerary_plan._llm_theme_itinerary", fake_theme)
    monkeypatch.setattr(
        "smartflight.services.itinerary_plan.search_web",
        lambda query, limit=6: {"query": query, "retrieved_at": "t", "hits": []},
    )
    monkeypatch.setattr(
        "smartflight.services.itinerary_plan.fetch_weather",
        lambda destination, start, end: {"summary": None, "retrieved_at": "w", "source_url": None},
    )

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

    # Static map still wins for Chengdu.
    assert bridge.airports_for_city("Chengdu", allow_llm=False) == ["CTU", "TFU"]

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
    def fake_theme(brief, day_count):
        stops = []
        assignments = []
        for index in range(day_count):
            morning = {
                "name": f"Bali stop A{index}",
                "area": "Ubud",
                "themes": ["nature"],
                "url": None,
                "blurb": "Model pick.",
            }
            afternoon = {
                "name": f"Bali stop B{index}",
                "area": "Seminyak",
                "themes": ["beach"],
                "url": None,
                "blurb": "Model pick.",
            }
            assignments.append([morning, afternoon, None])
            stops.extend([morning, afternoon])
        return assignments, stops

    monkeypatch.setattr("smartflight.services.itinerary_plan._llm_theme_itinerary", fake_theme)
    monkeypatch.setattr(
        "smartflight.services.itinerary_plan.search_web",
        lambda query, limit=6: {"query": query, "retrieved_at": "t", "hits": []},
    )
    monkeypatch.setattr(
        "smartflight.services.itinerary_plan.fetch_weather",
        lambda destination, start, end: {"summary": None, "retrieved_at": "w", "source_url": None},
    )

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
    assert "model" in plan["summary"].lower()
    for day in plan["days"]:
        assert "Free morning" not in day["morning"]
        assert "Free afternoon" not in day["afternoon"]


def test_guardrail_intent_prefers_llm_not_regex(monkeypatch):
    from types import SimpleNamespace

    from smartflight.agent import guardrail as guardrail_module

    class FakeCompletions:
        def parse(self, model, messages, response_format):
            parsed = response_format(
                is_flight_related=True,
                wants_flights=True,
                wants_itinerary=True,
                wants_hotels=True,
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])

    monkeypatch.setattr(guardrail_module.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(guardrail_module.settings, "DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(
        guardrail_module,
        "get_llm_client",
        lambda: SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))),
    )

    result = guardrail_module.intent_guardrail_node(
        {
            "user_input": "I want to go to somewhere warm for this winter vacation",
            "progress_id": None,
            "history": [],
            "travel_intent": None,
            "trip_brief": None,
            "trip_clarification": None,
            "clarification": None,
            "flight_query": None,
        }
    )
    intent = result["travel_intent"]
    assert intent["wants_flights"] is True
    assert intent["wants_itinerary"] is True
    assert intent["wants_hotels"] is True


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
    assert "dates" in clarification["needed_fields"] or "travelers" in clarification["needed_fields"]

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
    def fake_theme(brief, day_count):
        assignments = []
        stops = []
        for index in range(day_count):
            morning = {
                "name": f"London morning {index}",
                "area": "Central",
                "themes": ["sightseeing"],
                "url": None,
                "blurb": "Model pick.",
            }
            afternoon = {
                "name": f"London afternoon {index}",
                "area": "Central",
                "themes": ["sightseeing"],
                "url": None,
                "blurb": "Model pick.",
            }
            assignments.append([morning, afternoon, None])
            stops.extend([morning, afternoon])
        return assignments, stops

    monkeypatch.setattr("smartflight.services.itinerary_plan._llm_theme_itinerary", fake_theme)
    monkeypatch.setattr(
        "smartflight.services.itinerary_plan.search_web",
        lambda query, limit=6: {"query": query, "retrieved_at": "t", "hits": []},
    )
    monkeypatch.setattr(
        "smartflight.services.itinerary_plan.fetch_weather",
        lambda destination, start, end: {"summary": None, "retrieved_at": "w", "source_url": None},
    )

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
    assert "model" in plan["summary"].lower()
    for day in plan["days"]:
        assert "Free morning" not in day["morning"]
        assert "Free afternoon" not in day["afternoon"]


def test_fallback_conversation_persists_and_researches(monkeypatch):
    calls = {"web": 0}

    def fake_search(query, limit=6):
        calls["web"] += 1
        return {
            "query": query,
            "retrieved_at": f"t{calls['web']}",
            "hits": [
                {
                    "title": "Museum",
                    "url": "https://example.com/museum",
                    "snippet": "A museum listing without a ticket price.",
                }
            ],
        }

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", None)
    monkeypatch.setattr(nlu_service.settings, "DEEPSEEK_API_KEY", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr("smartflight.services.hotel_search.search_web", fake_search)
    monkeypatch.setattr("smartflight.services.itinerary_plan.search_web", fake_search)
    monkeypatch.setattr(
        "smartflight.services.itinerary_plan.fetch_weather",
        lambda destination, start, end: {"summary": None, "retrieved_at": "weather", "source_url": None},
    )

    session_id = f"trip-{uuid4()}"
    first = nlu_service.run_flight_search("帮我规划东京行程并订酒店", session_id=session_id)
    assert first["trip_clarification"]["action"] == "discuss"
    assert calls["web"] == 0

    second = nlu_service.run_flight_search("2个人，6月1日出发，住4晚", session_id=session_id)
    assert second["trip_clarification"]["phase"] == "preferences"
    assert calls["web"] == 0

    third = nlu_service.run_flight_search("你来定", session_id=session_id)
    assert third["trip_clarification"]["phase"] == "confirm"
    assert calls["web"] == 0

    fourth = nlu_service.run_flight_search("好的", session_id=session_id)
    assert fourth["trip_clarification"]["action"] == "plan"
    assert fourth["hotel_choices"][0]["pricePerNight"] is None
    assert fourth["itinerary_plan"]["days"]
    searched_once = calls["web"]
    assert searched_once > 0

    fifth = nlu_service.run_flight_search("重新搜酒店", session_id=session_id)
    assert fifth["trip_clarification"]["action"] == "plan"
    assert calls["web"] > searched_once
    assert fifth["hotel_choices"][0]["searchedAt"] != fourth["hotel_choices"][0]["searchedAt"]
