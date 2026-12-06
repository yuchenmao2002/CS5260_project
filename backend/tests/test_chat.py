"""Tests for chat API."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException

from smartflight.agent import agent as agent_module
from smartflight.agent import extract_preference as extract_preference_module
from smartflight.agent import extract_query as extract_query_module
from smartflight.agent import filter_flights as filter_flights_module
from smartflight.agent import guardrail as guardrail_module
from smartflight.main import app
from smartflight.routers import chat as chat_router
from smartflight.services import booking as booking_service
from smartflight.services import nlu as nlu_service
from smartflight.services import progress as progress_service
from smartflight.services import alerts as alert_service
from smartflight.services.chat_formatting import format_demo_flight, format_graph_flight

client = TestClient(app)


def test_graph_memory_uses_default_json_serializer():
    """Checkpoint serde should no longer require fast-flight msgpack allowlists."""

    assert agent_module.memory is not None
    assert agent_module.memory.serde is not None


def test_guardrail_treats_short_answer_as_flight_followup(monkeypatch):
    """Thin guardrail passes clarification follow-ups when TurnDecision says execute."""

    result = guardrail_module.intent_guardrail_node(
        {
            "session_id": "europe-session",
            "progress_id": None,
            "user_input": "suggest",
            "user_context": {},
            "flight_query": None,
            "clarification": {
                "needed_fields": ["destination_choice"],
                "question": (
                    "For Europe, would you like to choose specific cities, "
                    "or should I suggest 3-5 popular or lower-price cities?"
                ),
                "partial_flight_query": {
                    "from_airport": "SIN",
                    "destination_scope": "Europe",
                    "departure_date": "2026-05-02",
                    "trip": "one_way",
                },
                "can_search": False,
            },
            "flight_preference": None,
            "flight_choices": None,
            "error_message": None,
            "history": [],
            "travel_intent": {"wants_flights": True},
            "turn_decision": {
                "in_scope": True,
                "act": "execute",
                "task_relation": "answer_clarification",
                "business_ops": ["flight_search"],
                "language": "en",
            },
        }
    )

    assert result.get("error_message") is None


def test_guardrail_accepts_duration_answer_to_pending_clarification(monkeypatch):
    """A duration-only reply should not be blocked when TurnDecision says execute."""

    result = guardrail_module.intent_guardrail_node(
        {
            "session_id": "europe-duration-session",
            "progress_id": None,
            "user_input": "7 days",
            "user_context": {},
            "flight_query": None,
            "clarification": {
                "needed_fields": ["departure_date", "return_date_or_duration"],
                "question": (
                    "Sure, I need to confirm roughly when you want to depart, "
                    "how many days you will stay or when you will return."
                ),
                "partial_flight_query": {
                    "destination_scope": "Europe",
                    "trip": "round_trip",
                    "passengers": 1,
                    "seat_classes": "economy",
                },
                "can_search": False,
            },
            "flight_preference": None,
            "flight_choices": None,
            "error_message": None,
            "history": [],
            "travel_intent": {"wants_flights": True},
            "turn_decision": {
                "in_scope": True,
                "act": "execute",
                "task_relation": "answer_clarification",
                "business_ops": ["flight_search"],
                "language": "en",
            },
        }
    )

    assert result.get("error_message") is None


def test_extract_query_turns_suggest_followup_into_europe_destinations(monkeypatch):
    """Suggesting cities for a broad region should produce searchable destinations."""

    captured_messages = None

    class FakeCompletions:
        def parse(self, model, messages, response_format):
            nonlocal captured_messages
            captured_messages = messages
            parsed = response_format(
                trip="one_way",
                from_airport="SIN",
                from_airport_source="previous",
                to_airports=["LON", "PAR", "ROM", "AMS", "BCN"],
                destination_scope="Europe",
                destination_source="previous",
                departure_date="2026-05-02",
                departure_date_source="previous",
                return_date=None,
                return_date_source="not_applicable",
                seat_classes="economy",
                passengers=1,
                is_multi_destination=True,
                holiday_duration_intent=False,
                description_of_recommendation="popular European city options",
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])

    class FakeOpenAIClient:
        def __init__(self, api_key):
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=FakeCompletions())
            )

    monkeypatch.setattr(extract_query_module.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(extract_query_module, "get_llm_client", lambda: FakeOpenAIClient(api_key="test-key"))

    result = extract_query_module.extract_query_node(
        {
            "session_id": "europe-session",
            "progress_id": None,
            "user_input": "suggest",
            "user_context": {},
            "flight_query": None,
            "clarification": {
                "needed_fields": ["destination_choice"],
                "partial_flight_query": {
                    "from_airport": "SIN",
                    "destination_scope": "Europe",
                    "departure_date": "2026-05-02",
                    "trip": "one_way",
                },
                "can_search": False,
            },
            "flight_preference": None,
            "flight_choices": None,
            "error_message": None,
            "history": [],
        }
    )

    assert result["error_message"] is None
    assert result["clarification"] is None
    assert result["flight_query"]["to_airports"] == ["LON", "PAR", "ROM", "AMS", "BCN"]
    assert result["flight_query"]["is_multi_destination"] is True
    assert captured_messages is not None
    prompt = captured_messages[0]["content"]
    assert "Current pending clarification" in prompt
    assert "partial_flight_query" in prompt
    assert "destination_scope" in prompt
    assert "stay for 7 days" in prompt


def test_extract_query_asks_for_choice_for_broad_europe_destination(monkeypatch):
    """Broad Europe requests should ask before expanding into destination codes."""

    class FakeCompletions:
        def parse(self, model, messages, response_format):
            parsed = response_format(
                trip="one_way",
                from_airport="SIN",
                from_airport_source="explicit",
                to_airports=None,
                destination_scope="Europe",
                destination_source="broad",
                departure_date="2026-06-01",
                departure_date_source="explicit",
                return_date=None,
                return_date_source="not_applicable",
                seat_classes="economy",
                passengers=1,
                is_multi_destination=True,
                holiday_duration_intent=False,
                description_of_recommendation="popular European city options",
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])

    class FakeOpenAIClient:
        def __init__(self, api_key):
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=FakeCompletions())
            )

    monkeypatch.setattr(extract_query_module.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(extract_query_module, "get_llm_client", lambda: FakeOpenAIClient(api_key="test-key"))

    result = extract_query_module.extract_query_node(
        {
            "session_id": "europe-anywhere-session",
            "progress_id": None,
            "user_input": "from Singapore to anywhere in Europe in June",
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
    assert result["flight_query"] is None
    assert result["clarification"]["needed_fields"] == ["destination_choice"]
    assert result["clarification"]["partial_flight_query"]["destination_scope"] == "Europe"
    assert "specific cities" in result["clarification"]["question"]


def test_extract_query_resolves_city_without_destination_choice(monkeypatch):
    """A city destination should resolve to airport codes without asking for cities."""

    class FakeCompletions:
        def parse(self, model, messages, response_format):
            parsed = response_format(
                trip="one_way",
                from_airport="SIN",
                from_airport_source="explicit",
                to_airports=["CDG", "ORY"],
                destination_scope=None,
                destination_source="explicit",
                departure_date="2026-06-01",
                departure_date_source="explicit",
                return_date=None,
                return_date_source="not_applicable",
                seat_classes="economy",
                passengers=1,
                is_multi_destination=True,
                holiday_duration_intent=False,
                description_of_recommendation="Paris airport options",
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])

    class FakeOpenAIClient:
        def __init__(self, api_key):
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=FakeCompletions())
            )

    monkeypatch.setattr(extract_query_module.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(extract_query_module, "get_llm_client", lambda: FakeOpenAIClient(api_key="test-key"))

    result = extract_query_module.extract_query_node(
        {
            "session_id": "paris-city-session",
            "progress_id": None,
            "user_input": "from Singapore to Paris in June",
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
    assert result["clarification"] is None
    assert result["flight_query"]["to_airports"] == ["CDG", "ORY"]


def test_extract_query_asks_for_choice_when_llm_returns_too_many_destinations(monkeypatch):
    """Over-broad destination expansions should not search more than five airport codes."""

    class FakeCompletions:
        def parse(self, model, messages, response_format):
            parsed = response_format(
                trip="one_way",
                from_airport="SIN",
                from_airport_source="explicit",
                to_airports=["CDG", "ORY", "BVA", "LYS", "MRS", "NCE"],
                destination_scope="France",
                destination_source="broad",
                departure_date="2026-06-01",
                departure_date_source="explicit",
                return_date=None,
                return_date_source="not_applicable",
                seat_classes="economy",
                passengers=1,
                is_multi_destination=True,
                holiday_duration_intent=False,
                description_of_recommendation="French city options",
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])

    class FakeOpenAIClient:
        def __init__(self, api_key):
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=FakeCompletions())
            )

    monkeypatch.setattr(extract_query_module.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(extract_query_module, "get_llm_client", lambda: FakeOpenAIClient(api_key="test-key"))

    result = extract_query_module.extract_query_node(
        {
            "session_id": "france-too-broad-session",
            "progress_id": None,
            "user_input": "from Singapore to France in June",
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
    assert result["flight_query"] is None
    assert result["clarification"]["needed_fields"] == ["destination_choice"]
    assert result["clarification"]["partial_flight_query"]["destination_scope"] == "France"
    assert "to_airports" not in result["clarification"]["partial_flight_query"]


def _mock_chat_request_sync(monkeypatch, response: chat_router.ChatResponse) -> None:
    """Stub the synchronous chat pipeline for HTTP-layer unit tests."""

    def fake_run_chat_request_sync(message, user_context, session_id, progress_id=None, on_event=None):
        if on_event:
            on_event({"type": "completed", "data": response})
        return response

    monkeypatch.setattr(chat_router, "_run_chat_request_sync", fake_run_chat_request_sync)


def test_health_check():
    """Health endpoint returns ok."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_chat_returns_intent(monkeypatch):
    """Chat endpoint returns the mocked parsed intent payload."""
    _mock_chat_request_sync(
        monkeypatch,
        chat_router.ChatResponse(
            reply="Found 1 flight option(s) from SIN to TYO. See details below.",
            flights=None,
            description_of_recommendation="Mocked summary",
            intent={
                "flight_query": {
                    "from_airport": "SIN",
                    "to_airports": ["TYO"],
                    "trip": "one_way",
                },
                "flight_preference": {},
                "error_message": None,
            },
        ),
    )

    resp = client.post("/api/chat", json={"message": "Singapore to Tokyo"})
    assert resp.status_code == 200
    data = resp.json()
    assert "reply" in data
    assert data["intent"]["flight_query"]["from_airport"] == "SIN"
    assert any(airport in data["intent"]["flight_query"]["to_airports"] for airport in ["TYO", "HND", "NRT"])


def test_chat_round_trip(monkeypatch):
    """Chat endpoint returns a mocked round-trip intent."""
    _mock_chat_request_sync(
        monkeypatch,
        chat_router.ChatResponse(
            reply="Found 2 flight option(s) from SIN to LON on 2026-04-22 (returning 2026-04-29). See details below.",
            flights=None,
            description_of_recommendation="Mocked summary",
            intent={
                "flight_query": {
                    "from_airport": "SIN",
                    "to_airports": ["LON"],
                    "trip": "round_trip",
                    "return_date": "2026-04-29",
                },
                "flight_preference": {},
                "error_message": None,
            },
        ),
    )

    resp = client.post("/api/chat", json={"message": "Round trip from Singapore to London next week"})
    assert resp.status_code == 200
    data = resp.json()
    query = data["intent"].get("flight_query", {})
    assert query.get("trip") == "round_trip"
    assert query.get("from_airport") == "SIN"
    assert any(airport in query.get("to_airports", []) for airport in ["LHR", "LGW", "LON", "STN"])
    assert query.get("return_date") == "2026-04-29"


def test_chat_with_context(monkeypatch):
    """Chat endpoint uses a mocked response for context-based inference."""
    _mock_chat_request_sync(
        monkeypatch,
        chat_router.ChatResponse(
            reply="Found 1 flight option(s) from SIN to TYO. See details below.",
            flights=None,
            description_of_recommendation="Mocked summary",
            intent={
                "flight_query": {
                    "from_airport": "SIN",
                    "to_airports": ["TYO"],
                    "trip": "one_way",
                },
                "flight_preference": {},
                "error_message": None,
            },
        ),
    )

    resp = client.post(
        "/api/chat", 
        json={
            "message": "I want to go to Tokyo",
            "context": {
                "location": "Singapore, Singapore",
                "timeZone": "Asia/Singapore"
            }
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    query = data["intent"].get("flight_query", {})
    # Should infer SIN from context
    assert query.get("from_airport") == "SIN"
    assert any(airport in query.get("to_airports", []) for airport in ["TYO", "HND", "NRT"])


def test_chat_same_origin_destination(monkeypatch):
    """Chat endpoint returns a mocked validation error for invalid routes."""
    _mock_chat_request_sync(
        monkeypatch,
        chat_router.ChatResponse(
            reply="Your origin and destination both seem to be SIN. Please specify a different destination.",
            flights=None,
            description_of_recommendation=None,
            intent={
                "flight_query": None,
                "flight_preference": {},
                "error_message": "Your origin and destination both seem to be SIN. Please specify a different destination.",
            },
        ),
    )

    resp = client.post(
        "/api/chat", 
        json={
            "message": "Flight from Singapore to Singapore",
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    # Expect an error message and no flight query
    assert data["intent"].get("flight_query") is None
    assert data["intent"].get("error_message") is not None
    assert "different destination" in data["intent"].get("error_message").lower()


def test_chat_returns_clarification_without_error(monkeypatch):
    """Clarification turns should be normal assistant replies, not errors."""

    def fake_run_flight_search(message, user_context, session_id, progress_id=None):
        return {
            "flight_query": None,
            "clarification": {
                "needed_fields": ["origin", "departure_date"],
                "question": "Sure, I need to confirm where you will depart from, roughly when you want to depart.",
                "partial_flight_query": {"to_airports": ["TYO"]},
                "can_search": False,
            },
            "flight_preference": {},
            "alert_request": None,
            "error_message": None,
            "flight_choices": None,
        }

    monkeypatch.setattr(chat_router, "run_flight_search", fake_run_flight_search)

    resp = client.post("/api/chat", json={"message": "I want to go to Tokyo"})

    assert resp.status_code == 200
    data = resp.json()
    assert data["reply"].startswith("Sure, I need to confirm")
    assert data["flights"] is None
    assert data["intent"]["error_message"] is None
    assert data["intent"]["clarification"]["can_search"] is False


def test_chat_stream_emits_progress_and_completed(monkeypatch):
    """Streaming chat endpoint emits progress updates and a final payload."""

    def fake_run_chat_request_sync(message, user_context, session_id, progress_id=None, on_event=None):
        response = chat_router.ChatResponse(
            reply="Done",
            flights=None,
            description_of_recommendation=None,
            intent={"flight_query": {"from_airport": "SIN"}},
        )
        if on_event:
            on_event(
                {
                    "type": "progress",
                    "stage": "searching_flights",
                    "message": "Searching flights...",
                }
            )
            on_event({"type": "completed", "data": response})
        return response

    monkeypatch.setattr(chat_router, "_run_chat_request_sync", fake_run_chat_request_sync)

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "stream test", "session_id": "stream-test"},
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    events = []
    for chunk in body.strip().split("\n\n"):
        if not chunk.startswith("data: "):
            continue
        events.append(json.loads(chunk[6:]))

    assert any(event.get("type") == "progress" for event in events)
    assert any(event.get("type") == "completed" for event in events)
    completed_event = next(event for event in events if event.get("type") == "completed")
    assert completed_event["data"]["reply"] == "Done"


def test_chat_request_generates_unique_session_ids_by_default():
    """Chat request defaults should not share the same session id."""
    req_a = chat_router.ChatRequest(message="hello")
    req_b = chat_router.ChatRequest(message="hello")

    assert req_a.session_id != req_b.session_id
    assert req_a.session_id.startswith("chat-")
    assert req_b.session_id.startswith("chat-")


def test_stream_requests_generate_unique_progress_ids_per_session(monkeypatch):
    """Streaming requests should isolate progress channels even within one chat session."""
    registered_ids: list[str] = []
    original_register = chat_router.register_progress_queue

    def tracking_register(progress_id: str):
        registered_ids.append(progress_id)
        return original_register(progress_id)

    def fake_run_chat_request_sync(message, user_context, session_id, progress_id=None, on_event=None):
        response = chat_router.ChatResponse(
            reply=f"Done: {message}",
            flights=None,
            description_of_recommendation=None,
            intent={"flight_query": {"from_airport": "SIN"}},
        )
        if on_event:
            on_event({"type": "completed", "data": response})
        return response

    monkeypatch.setattr(chat_router, "register_progress_queue", tracking_register)
    monkeypatch.setattr(chat_router, "_run_chat_request_sync", fake_run_chat_request_sync)

    for message in ("first", "second"):
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"message": message, "session_id": "shared-session"},
        ) as response:
            assert response.status_code == 200
            _ = "".join(response.iter_text())

    assert len(registered_ids) == 2
    assert registered_ids[0] != registered_ids[1]
    assert all(progress_id.startswith("shared-session:stream:") for progress_id in registered_ids)


def test_run_flight_search_generates_unique_default_session_ids(monkeypatch):
    """NLU service should not fall back to a shared session id."""
    captured_ids: list[str] = []

    def fake_invoke(input_state, config=None):
        captured_ids.append(config["configurable"]["thread_id"])
        return {
            "user_input": input_state["user_input"],
            "flight_query": None,
            "flight_preference": None,
            "error_message": None,
            "flight_choices": None,
        }

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    nlu_service.run_flight_search("first")
    nlu_service.run_flight_search("second")

    assert len(captured_ids) == 2
    assert captured_ids[0] != captured_ids[1]
    assert all(session_id.startswith("chat-") for session_id in captured_ids)


def test_run_flight_search_fallback_clarifies_missing_core_fields(monkeypatch):
    """Fallback parsing should ask for missing required search fields instead of defaulting them."""

    def fake_invoke(input_state, config=None):
        raise RuntimeError("synthetic llm failure")

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search("demo flight to tokyo")

    assert result["error_message"] is None
    assert result["flight_query"] is None
    assert result["clarification"]["can_search"] is False
    assert "origin" in result["clarification"]["needed_fields"]
    assert "departure_date" in result["clarification"]["needed_fields"]
    assert result["clarification"]["partial_flight_query"]["to_airports"] == ["TYO"]


def test_run_flight_search_fallback_explicit_route_excludes_origin_from_destinations(monkeypatch):
    """Fallback parsing should keep explicit route details but still ask for missing date."""

    def fake_invoke(input_state, config=None):
        raise RuntimeError("synthetic llm failure")

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search("Singapore to Tokyo")

    assert result["error_message"] is None
    assert result["flight_query"] is None
    assert result["clarification"]["partial_flight_query"]["from_airport"] == "SIN"
    assert result["clarification"]["partial_flight_query"]["to_airports"] == ["TYO"]
    assert "departure_date" in result["clarification"]["needed_fields"]


def test_run_flight_search_fallback_same_origin_returns_validation_error(monkeypatch):
    """Same city as origin+destination must not become a searchable query."""

    def fake_invoke(input_state, config=None):
        raise RuntimeError("synthetic llm failure")

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search("Flight from Singapore to Singapore")

    assert result["flight_query"] is None
    # Either an explicit same-origin error, or clarification that still needs a real destination.
    if result.get("error_message"):
        assert "different destination" in result["error_message"].lower()
    else:
        assert result["clarification"] is not None
        assert "destination" in (result["clarification"].get("needed_fields") or [])
        assert result["clarification"].get("can_search") is False


def test_run_flight_search_fallback_uses_context_and_previous_state(monkeypatch):
    """Fallback parsing should reuse prior state and user context when available."""

    def fake_get_state(config):
        assert config["configurable"]["thread_id"] == "shared-session"
        return SimpleNamespace(
            values={
                "flight_query": {
                    "to_airports": ["TYO"],
                    "trip": "one_way",
                    "passengers": 2,
                    "seat_classes": "business",
                },
                "flight_preference": {
                    "preferred_airlines": ["SQ"],
                },
            }
        )

    def fake_invoke(input_state, config=None):
        raise RuntimeError("synthetic llm failure")

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "get_state", fake_get_state)
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search(
        "keep it direct under 500",
        user_context={"location": "Singapore, Singapore", "timeZone": "Asia/Singapore"},
        session_id="shared-session",
    )

    assert result["error_message"] is None
    assert result["flight_query"] is None
    assert result["clarification"]["partial_flight_query"]["from_airport"] == "SIN"
    assert result["clarification"]["partial_flight_query"]["to_airports"] == ["TYO"]
    assert result["clarification"]["partial_flight_query"]["passengers"] == 2
    assert result["clarification"]["partial_flight_query"]["seat_classes"] == "business"
    assert "departure_date" in result["clarification"]["needed_fields"]
    assert result["flight_preference"]["preferred_airlines"] == ["SQ"]
    assert result["flight_preference"]["direct_only"] is True
    assert result["flight_preference"]["max_price"] == 500.0


def test_run_flight_search_fallback_europe_trip_clarifies(monkeypatch):
    """Broad holiday requests should ask for origin, date details, and duration."""

    def fake_invoke(input_state, config=None):
        raise RuntimeError("synthetic llm failure")

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search("I want to go to Europe in June for a few days, not too expensive.")

    assert result["error_message"] is None
    assert result["flight_query"] is None
    clarification = result["clarification"]
    assert clarification["can_search"] is False
    assert "origin" in clarification["needed_fields"]
    assert "destination_choice" not in clarification["needed_fields"]
    assert "departure_date" in clarification["needed_fields"]
    assert "return_date_or_duration" in clarification["needed_fields"]
    assert clarification["partial_flight_query"]["destination_scope"] == "Europe"
    assert clarification["partial_flight_query"]["to_airports"] == ["LON", "PAR", "ROM", "AMS", "BCN"]


def test_run_flight_search_fallback_tokyo_with_context_asks_for_date(monkeypatch):
    """Reliable location context can fill origin, but missing dates still require clarification."""

    def fake_invoke(input_state, config=None):
        raise RuntimeError("synthetic llm failure")

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search(
        "I want to go to Tokyo",
        user_context={"location": "Singapore, Singapore", "timeZone": "Asia/Singapore"},
    )

    assert result["error_message"] is None
    assert result["flight_query"] is None
    assert result["clarification"]["partial_flight_query"]["from_airport"] == "SIN"
    assert result["clarification"]["partial_flight_query"]["to_airports"] == ["TYO"]
    assert result["clarification"]["needed_fields"] == ["departure_date"]


def test_run_flight_search_fallback_june_tokyo_without_context_asks_for_origin(monkeypatch):
    """A month-only date is incomplete and should not cause a SIN default."""

    def fake_invoke(input_state, config=None):
        raise RuntimeError("synthetic llm failure")

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search("June to Tokyo")

    assert result["error_message"] is None
    assert result["flight_query"] is None
    assert "origin" in result["clarification"]["needed_fields"]
    assert "departure_date" in result["clarification"]["needed_fields"]
    assert "from_airport" not in result["clarification"]["partial_flight_query"]


def test_run_flight_search_fallback_one_way_does_not_ask_return(monkeypatch):
    """One-way flight language should not require a return date."""

    def fake_invoke(input_state, config=None):
        raise RuntimeError("synthetic llm failure")

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search(
        "one way from Singapore to Tokyo June 12",
        session_id="one-way-session",
    )

    assert result["error_message"] is None
    assert result["flight_query"]["from_airport"] == "SIN"
    assert result["flight_query"]["to_airports"] == ["TYO"]
    assert result["flight_query"]["departure_date"] == "2026-06-12"
    assert result["flight_query"]["return_date"] is None


def test_run_flight_search_fallback_completes_previous_clarification(monkeypatch):
    """A short follow-up should merge with pending clarification partial query."""

    def fake_get_state(config):
        return SimpleNamespace(
            values={
                "clarification": {
                    "needed_fields": ["origin", "departure_date", "return_date_or_duration"],
                    "question": (
                        "Sure, I need to confirm where you will depart from, "
                        "roughly when you want to depart, how many days you will stay or when you will return."
                    ),
                    "partial_flight_query": {
                        "destination_scope": "Europe",
                        "to_airports": ["LON"],
                        "trip": "round_trip",
                        "passengers": 1,
                        "seat_classes": "economy",
                    },
                    "can_search": False,
                }
            }
        )

    def fake_invoke(input_state, config=None):
        raise RuntimeError("synthetic llm failure")

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "get_state", fake_get_state)
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search("From Singapore, June 12 to 18", session_id="clarify-session")

    assert result["error_message"] is None
    assert result["clarification"] is None
    assert result["flight_query"]["from_airport"] == "SIN"
    assert result["flight_query"]["to_airports"] == ["LON"]
    assert result["flight_query"]["departure_date"] == "2026-06-12"
    assert result["flight_query"]["return_date"] == "2026-06-18"


def test_run_flight_search_fallback_persists_clarification_for_followup(monkeypatch):
    """Fallback clarification state should be available to the next same-session turn."""

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", None)
    monkeypatch.setattr(nlu_service.settings, "DEEPSEEK_API_KEY", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    session_id = "fallback-memory-session"
    first = nlu_service.run_flight_search("I want to go to Tokyo", session_id=session_id)
    second = nlu_service.run_flight_search("From Singapore, June 12", session_id=session_id)

    assert first["error_message"] is None
    assert first["flight_query"] is None
    assert first["clarification"]["partial_flight_query"]["to_airports"] == ["TYO"]
    assert second["error_message"] is None
    assert second["clarification"] is None
    assert second["flight_query"]["from_airport"] == "SIN"
    assert second["flight_query"]["to_airports"] == ["TYO"]
    assert second["flight_query"]["departure_date"] == "2026-06-12"


def test_run_flight_search_seeds_graph_with_checkpointed_memory(monkeypatch):
    """Successful graph invocations should receive prior query and preference state."""

    previous_state = {
        "flight_query": {
            "from_airport": "SIN",
            "to_airports": ["TYO"],
            "trip": "one_way",
            "departure_date": "2026-05-01",
            "return_date": None,
            "seat_classes": "economy",
            "passengers": 1,
            "is_multi_destination": False,
            "description_of_recommendation": None,
        },
        "flight_preference": {
            "preferred_airlines": ["SQ"],
            "direct_only": True,
        },
        "flight_choices": [{"to_airport": "TYO"}],
        "error_message": "old error",
    }

    captured_input_state: dict | None = None

    def fake_get_state(config):
        assert config["configurable"]["thread_id"] == "memory-session"
        return SimpleNamespace(values=previous_state)

    def fake_invoke(input_state, config=None):
        nonlocal captured_input_state
        captured_input_state = input_state
        return {
            "user_input": input_state["user_input"],
            "flight_query": input_state["flight_query"],
            "flight_preference": input_state["flight_preference"],
            "error_message": input_state["error_message"],
            "flight_choices": input_state["flight_choices"],
        }

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "get_state", fake_get_state)
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search(
        "also keep it under 500",
        user_context={"location": "Singapore, Singapore"},
        session_id="memory-session",
        progress_id="progress-1",
    )

    assert captured_input_state is not None
    assert captured_input_state["flight_query"] == previous_state["flight_query"]
    assert captured_input_state["flight_preference"] == previous_state["flight_preference"]
    assert captured_input_state["flight_choices"] is None
    assert captured_input_state["error_message"] is None
    assert result["flight_query"] == previous_state["flight_query"]
    assert result["flight_preference"] == previous_state["flight_preference"]


def test_run_flight_search_fallback_survives_state_lookup_failure(monkeypatch):
    """Fallback should still work when previous-state lookup fails."""

    def fake_get_state(config):
        raise RuntimeError("state lookup failed")

    def fake_invoke(input_state, config=None):
        raise RuntimeError("synthetic llm failure")

    monkeypatch.setattr(nlu_service.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(nlu_service.graph, "get_state", fake_get_state)
    monkeypatch.setattr(nlu_service.graph, "invoke", fake_invoke)

    result = nlu_service.run_flight_search("Singapore to Tokyo", session_id="state-failure-session")

    assert result["error_message"] is None
    assert result["flight_query"] is None
    assert result["clarification"]["partial_flight_query"]["from_airport"] == "SIN"
    assert result["clarification"]["partial_flight_query"]["to_airports"] == ["TYO"]
    assert "departure_date" in result["clarification"]["needed_fields"]


def test_chat_demo_uses_fallback_query_without_short_circuit(monkeypatch):
    """Chat formatting should still return demo flights for a fallback result."""

    def fake_run_flight_search(message, user_context=None, session_id=None, progress_id=None):
        return {
            "user_input": message,
            "flight_query": {
                "from_airport": "SIN",
                "to_airports": ["TYO"],
                "departure_date": "2026-04-15",
                "return_date": None,
                "passengers": 1,
                "seat_classes": "economy",
                "trip": "one_way",
            },
            "flight_preference": {},
            "error_message": None,
            "flight_choices": None,
        }

    monkeypatch.setattr(chat_router, "run_flight_search", fake_run_flight_search)

    resp = client.post("/api/chat", json={"message": "demo"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["reply"].startswith("Found ") or data["reply"].startswith("Demo mode:")
    assert data["flights"]


def test_chat_live_results_include_google_flights_search_urls(monkeypatch):
    """Live results should include a dated Google Flights search link (hotel-style)."""

    def fake_run_flight_search(message, user_context=None, session_id=None, progress_id=None):
        return {
            "user_input": message,
            "flight_query": {
                "from_airport": "SIN",
                "to_airports": ["TYO"],
                "departure_date": "2026-04-15",
                "return_date": None,
                "passengers": 1,
                "seat_classes": "economy",
                "trip": "one_way",
            },
            "flight_preference": {},
            "error_message": None,
            "flight_choices": [
                {
                    "trip": "one_way",
                    "from_airport": "SIN",
                    "to_airport": "TYO",
                    "departure_date": "2026-04-15",
                    "return_date": None,
                    "booking_url": None,
                    "tfu_token": None,
                    "is_direct": True,
                    "airlines": ["SQ"],
                    "price": 420.0,
                    "duration": 430,
                    "flights": [
                        SimpleNamespace(
                            from_airport=SimpleNamespace(code="SIN"),
                            to_airport=SimpleNamespace(code="TYO"),
                            departure=SimpleNamespace(date=(2026, 4, 15), time=(8, 0)),
                            arrival=SimpleNamespace(date=(2026, 4, 15), time=(16, 0)),
                            duration=430,
                            flight_number="SQ12",
                            flight_number_airline_code="SQ",
                        )
                    ],
                    "is_direct_2": None,
                    "airlines_2": None,
                    "price_2": None,
                    "duration_2": None,
                    "flights_2": None,
                }
            ],
        }

    monkeypatch.setattr(chat_router, "run_flight_search", fake_run_flight_search)

    resp = client.post("/api/chat", json={"message": "Singapore to Tokyo", "session_id": "live-no-booking"})

    assert resp.status_code == 200
    data = resp.json()
    assert data["flights"][0]["id"] == "result-1"
    booking_url = data["flights"][0]["bookingUrl"]
    assert booking_url.startswith("https://www.google.com/travel/flights")
    assert "tfs=" in booking_url
    assert "curr=SGD" in booking_url


def test_booking_url_endpoint_returns_lazy_booking_url(monkeypatch):
    """The booking-url endpoint should return the resolved URL for a valid session and flight."""

    monkeypatch.setattr(
        chat_router,
        "resolve_booking_url",
        lambda session_id, result_set_id, flight_id, expected_price=None: {
            "bookingUrl": "https://booking.example/flight",
            "verified": True,
            "currentPrice": 120.0,
        },
    )

    resp = client.post(
        "/api/chat/booking-url",
        json={
            "session_id": "booking-session",
            "result_set_id": "result-set-1",
            "flight_id": "result-1",
            "expected_price": 120,
        },
    )

    assert resp.status_code == 200
    assert resp.json()["bookingUrl"] == "https://booking.example/flight"
    assert resp.json()["verified"] is True


def test_booking_url_endpoint_propagates_not_found(monkeypatch):
    """Unknown sessions or flights should surface as normal HTTP errors."""

    def fake_resolve_booking_url(session_id, result_set_id, flight_id, expected_price=None):
        raise HTTPException(status_code=404, detail="Flight not found in this response.")

    monkeypatch.setattr(chat_router, "resolve_booking_url", fake_resolve_booking_url)

    resp = client.post(
        "/api/chat/booking-url",
        json={
            "session_id": "missing-session",
            "result_set_id": "result-set-404",
            "flight_id": "result-99",
        },
    )

    assert resp.status_code == 404
    assert resp.json()["detail"] == "Flight not found in this response."


def test_resolve_booking_url_maps_flight_id_within_saved_result_set(monkeypatch):
    """Flight ids should resolve against the specific saved response payload after a live recheck."""

    captured: dict | None = None

    def fake_fetch_booking_url_for_choice(choice, flight_query):
        nonlocal captured
        captured = {"choice": choice, "flight_query": flight_query}
        return "https://booking.example/selected"

    def fake_research(flight_query):
        return [
            {"from_airport": "SIN", "to_airport": "LON", "trip": "one_way", "price": 200, "airlines": ["BA"]},
            {"from_airport": "SIN", "to_airport": "TYO", "trip": "one_way", "price": 150, "airlines": ["SQ"]},
        ]

    monkeypatch.setattr(booking_service, "fetch_booking_url_for_choice", fake_fetch_booking_url_for_choice)
    monkeypatch.setattr(booking_service, "_research_choices", fake_research)
    booking_service.store_result_set(
        "mapping-session",
        "result-set-1",
        {
            "trip": "one_way",
            "from_airport": "SIN",
            "to_airports": ["TYO"],
            "departure_date": "2026-05-01",
            "return_date": None,
            "seat_classes": "economy",
            "passengers": 1,
            "is_multi_destination": False,
            "description_of_recommendation": None,
        },
        flight_choices=[
            {"from_airport": "SIN", "to_airport": "LON", "trip": "one_way", "price": 200, "airlines": ["BA"]},
            {"from_airport": "SIN", "to_airport": "TYO", "trip": "one_way", "price": 150, "airlines": ["SQ"]},
        ],
    )

    payload = booking_service.resolve_booking_url("mapping-session", "result-set-1", "result-2")

    assert payload["bookingUrl"] == "https://booking.example/selected"
    assert payload["verified"] is True
    assert captured is not None
    assert captured["choice"]["to_airport"] == "TYO"
    assert captured["flight_query"]["from_airport"] == "SIN"


def test_resolve_booking_url_keeps_older_result_sets_addressable(monkeypatch):
    """Older chat messages should continue resolving against their own saved result set."""

    seen_destinations: list[str] = []

    def fake_fetch_booking_url_for_choice(choice, flight_query):
        seen_destinations.append(choice["to_airport"])
        return f"https://booking.example/{choice['to_airport'].lower()}"

    monkeypatch.setattr(booking_service, "fetch_booking_url_for_choice", fake_fetch_booking_url_for_choice)
    monkeypatch.setattr(
        booking_service,
        "_research_choices",
        lambda flight_query: [
            {
                "from_airport": "SIN",
                "to_airport": flight_query["to_airports"][0],
                "trip": "one_way",
                "price": 100,
                "airlines": ["SQ"],
            }
        ],
    )

    booking_service.store_result_set(
        "history-session",
        "older-results",
        {"from_airport": "SIN", "to_airports": ["TYO"], "trip": "one_way"},
        flight_choices=[{"from_airport": "SIN", "to_airport": "TYO", "trip": "one_way", "price": 100, "airlines": ["SQ"]}],
    )
    booking_service.store_result_set(
        "history-session",
        "newer-results",
        {"from_airport": "SIN", "to_airports": ["LON"], "trip": "one_way"},
        flight_choices=[{"from_airport": "SIN", "to_airport": "LON", "trip": "one_way", "price": 100, "airlines": ["SQ"]}],
    )

    older = booking_service.resolve_booking_url("history-session", "older-results", "result-1")
    newer = booking_service.resolve_booking_url("history-session", "newer-results", "result-1")

    assert older["bookingUrl"] == "https://booking.example/tyo"
    assert newer["bookingUrl"] == "https://booking.example/lon"
    assert seen_destinations == ["TYO", "LON"]


def test_resolve_booking_url_loads_saved_result_set_after_memory_loss(monkeypatch):
    """Saved result sets should survive backend reloads that clear process memory."""

    def fake_fetch_booking_url_for_choice(choice, flight_query):
        return f"https://booking.example/{choice['to_airport'].lower()}"

    cache_root = Path(".cache/test_result_sets")
    monkeypatch.setattr(booking_service, "_RESULT_SET_STORE_ROOT", cache_root)
    monkeypatch.setattr(booking_service, "fetch_booking_url_for_choice", fake_fetch_booking_url_for_choice)
    monkeypatch.setattr(
        booking_service,
        "_research_choices",
        lambda flight_query: [
            {"from_airport": "SIN", "to_airport": "JHB", "trip": "one_way", "price": 80, "airlines": ["TR"]}
        ],
    )

    booking_service.store_result_set(
        "reload-session",
        "reload-results",
        {"from_airport": "SIN", "to_airports": ["JHB"], "trip": "one_way"},
        flight_choices=[{"from_airport": "SIN", "to_airport": "JHB", "trip": "one_way", "price": 80, "airlines": ["TR"]}],
    )
    booking_service._result_sets_by_session.clear()

    payload = booking_service.resolve_booking_url("reload-session", "reload-results", "result-1")

    assert payload["bookingUrl"] == "https://booking.example/jhb"
    booking_service.clear_session_results("reload-session")


def test_resolve_booking_url_stops_when_price_changes(monkeypatch):
    """Book Now must stop when the rechecked price no longer matches."""

    monkeypatch.setattr(
        booking_service,
        "_research_choices",
        lambda flight_query: [
            {"from_airport": "SIN", "to_airport": "TYO", "trip": "one_way", "price": 220, "airlines": ["SQ"]}
        ],
    )
    monkeypatch.setattr(
        booking_service,
        "fetch_booking_url_for_choice",
        lambda choice, flight_query: "https://booking.example/should-not-open",
    )

    booking_service.store_result_set(
        "price-change-session",
        "price-change-results",
        {"from_airport": "SIN", "to_airports": ["TYO"], "trip": "one_way"},
        flight_choices=[
            {"from_airport": "SIN", "to_airport": "TYO", "trip": "one_way", "price": 150, "airlines": ["SQ"]}
        ],
    )

    with pytest.raises(HTTPException) as exc:
        booking_service.resolve_booking_url("price-change-session", "price-change-results", "result-1")

    assert exc.value.status_code == 409
    assert "重新选择" in str(exc.value.detail) or "reselect" in str(exc.value.detail).lower()


def test_resolve_booking_url_stops_when_flight_unavailable(monkeypatch):
    """Book Now must stop when the selected itinerary is gone from live results."""

    monkeypatch.setattr(booking_service, "_research_choices", lambda flight_query: [])
    booking_service.store_result_set(
        "gone-session",
        "gone-results",
        {"from_airport": "SIN", "to_airports": ["TYO"], "trip": "one_way"},
        flight_choices=[
            {"from_airport": "SIN", "to_airport": "TYO", "trip": "one_way", "price": 150, "airlines": ["SQ"]}
        ],
    )

    with pytest.raises(HTTPException) as exc:
        booking_service.resolve_booking_url("gone-session", "gone-results", "result-1")

    assert exc.value.status_code == 409


def test_fetch_booking_url_for_choice_returns_google_flights_search():
    """Book Now should open a dated Google Flights search page, not airline checkout."""
    booking_url = filter_flights_module.fetch_booking_url_for_choice(
        {
            "trip": "round_trip",
            "from_airport": "CAN",
            "to_airport": "CDG",
            "departure_date": "2026-12-15",
            "return_date": "2026-12-19",
            "booking_url": None,
            "outbound_selection_handle": None,
            "selected_leg": None,
            "selected_itinerary": None,
            "is_direct": True,
            "airlines": ["CX"],
            "price": 575.0,
            "duration": 935,
            "flights": [],
            "is_direct_2": True,
            "airlines_2": ["CX"],
            "price_2": 520.0,
            "duration_2": 800,
            "flights_2": [],
        },
        {
            "trip": "round_trip",
            "from_airport": "CAN",
            "to_airports": ["CDG"],
            "departure_date": "2026-12-15",
            "return_date": "2026-12-19",
            "seat_classes": "economy",
            "passengers": 1,
            "is_multi_destination": False,
            "description_of_recommendation": None,
        },
    )
    assert booking_url is not None
    assert booking_url.startswith("https://www.google.com/travel/flights")
    assert "tfs=" in booking_url
    assert "curr=SGD" in booking_url


def test_extract_preference_merges_with_existing_state(monkeypatch):
    """Preference extraction should preserve prior values that were not updated this turn."""

    class FakeCompletions:
        @staticmethod
        def parse(*args, **kwargs):
            parsed = extract_preference_module.FlightPreferenceExtraction(
                direct_only=None,
                preferred_airlines=None,
                max_price=500.0,
                min_price=None,
                max_duration=None,
                min_duration=None,
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))]
            )

    class FakeOpenAIClient:
        def __init__(self, *args, **kwargs):
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=FakeCompletions())
            )

    monkeypatch.setattr(extract_preference_module.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(extract_preference_module, "get_llm_client", lambda: FakeOpenAIClient(api_key="test-key"))

    result = extract_preference_module.extract_preference_node(
        {
            "session_id": "chat-session",
            "progress_id": None,
            "user_input": "also keep it under 500",
            "user_context": {},
            "flight_query": None,
            "flight_preference": {
                "preferred_airlines": ["SQ"],
                "direct_only": True,
            },
            "flight_choices": None,
            "error_message": None,
        }
    )

    assert result["flight_preference"]["preferred_airlines"] == ["SQ"]
    assert result["flight_preference"]["direct_only"] is True
    assert result["flight_preference"]["max_price"] == 500.0


def test_extract_preference_applies_structured_ui_filters(monkeypatch):
    """Structured frontend filters should update preference memory without polluting user text."""

    class FakeCompletions:
        @staticmethod
        def parse(*args, **kwargs):
            parsed = extract_preference_module.FlightPreferenceExtraction(
                direct_only=None,
                max_stops=None,
                min_stops=None,
                preferred_airlines=None,
                max_price=None,
                min_price=None,
                max_duration=None,
                min_duration=None,
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))]
            )

    class FakeOpenAIClient:
        def __init__(self, *args, **kwargs):
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=FakeCompletions())
            )

    monkeypatch.setattr(extract_preference_module.settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(extract_preference_module, "get_llm_client", lambda: FakeOpenAIClient(api_key="test-key"))

    result = extract_preference_module.extract_preference_node(
        {
            "session_id": "chat-session",
            "progress_id": None,
            "user_input": "return after 1 week",
            "user_context": {
                "filters": [
                    {"id": "stops", "label": "Max 1 stop"},
                    {"id": "airline-SQ", "label": "Singapore Airlines"},
                ]
            },
            "flight_query": None,
            "flight_preference": {},
            "flight_choices": None,
            "error_message": None,
        }
    )

    assert result["flight_preference"]["direct_only"] is False
    assert result["flight_preference"]["max_stops"] == 1
    assert result["flight_preference"]["min_stops"] is None
    assert result["flight_preference"]["preferred_airlines"] == ["SQ"]


def test_filter_flights_clears_stale_choices_when_search_returns_none():
    """Empty search results should clear any checkpointed flight choices."""

    result = filter_flights_module.filter_flights_node(
        {
            "session_id": "chat-session",
            "progress_id": None,
            "user_input": "Tokyo please",
            "user_context": {},
            "flight_query": {
                "trip": "one_way",
                "from_airport": "SIN",
                "to_airports": ["TYO"],
                "departure_date": "2026-05-01",
                "return_date": None,
                "seat_classes": "economy",
                "passengers": 1,
                "is_multi_destination": False,
                "description_of_recommendation": None,
            },
            "flight_preference": {},
            "flight_choices": None,
            "error_message": None,
        }
    )

    assert result["flight_choices"] == []
    assert result["error_message"] is None


def test_filter_flights_honors_max_stops_preference():
    """Stop-count preferences from UI filters should participate in hard filtering."""

    one_stop_segments = [
        SimpleNamespace(
            from_airport=SimpleNamespace(code="SIN"),
            to_airport=SimpleNamespace(code="HKG"),
            departure=SimpleNamespace(date=(2026, 5, 1), time=(8, 0)),
            arrival=SimpleNamespace(date=(2026, 5, 1), time=(12, 0)),
            duration=240,
            flight_number="SQ001",
        ),
        SimpleNamespace(
            from_airport=SimpleNamespace(code="HKG"),
            to_airport=SimpleNamespace(code="TYO"),
            departure=SimpleNamespace(date=(2026, 5, 1), time=(13, 30)),
            arrival=SimpleNamespace(date=(2026, 5, 1), time=(19, 10)),
            duration=340,
            flight_number="SQ002",
        ),
    ]

    two_stop_segments = [
        SimpleNamespace(
            from_airport=SimpleNamespace(code="SIN"),
            to_airport=SimpleNamespace(code="HKG"),
            departure=SimpleNamespace(date=(2026, 5, 1), time=(7, 0)),
            arrival=SimpleNamespace(date=(2026, 5, 1), time=(11, 0)),
            duration=240,
            flight_number="CX101",
        ),
        SimpleNamespace(
            from_airport=SimpleNamespace(code="HKG"),
            to_airport=SimpleNamespace(code="TPE"),
            departure=SimpleNamespace(date=(2026, 5, 1), time=(12, 0)),
            arrival=SimpleNamespace(date=(2026, 5, 1), time=(14, 0)),
            duration=120,
            flight_number="CX102",
        ),
        SimpleNamespace(
            from_airport=SimpleNamespace(code="TPE"),
            to_airport=SimpleNamespace(code="TYO"),
            departure=SimpleNamespace(date=(2026, 5, 1), time=(15, 0)),
            arrival=SimpleNamespace(date=(2026, 5, 1), time=(19, 0)),
            duration=240,
            flight_number="CX103",
        ),
    ]

    result = filter_flights_module.filter_flights_node(
        {
            "session_id": "chat-session",
            "progress_id": None,
            "user_input": "return after 1 week",
            "user_context": {},
            "flight_query": {
                "trip": "one_way",
                "from_airport": "SIN",
                "to_airports": ["TYO"],
                "departure_date": "2026-05-01",
                "return_date": None,
                "seat_classes": "economy",
                "passengers": 1,
                "is_multi_destination": False,
                "description_of_recommendation": None,
            },
            "flight_preference": {
                "max_stops": 1,
            },
            "flight_choices": [
                {
                    "trip": "one_way",
                    "from_airport": "SIN",
                    "to_airport": "TYO",
                    "departure_date": "2026-05-01",
                    "return_date": None,
                    "booking_url": None,
                    "tfu_token": None,
                    "is_direct": False,
                    "airlines": ["SQ"],
                    "price": 420.0,
                    "duration": 430,
                    "flights": one_stop_segments,
                    "is_direct_2": None,
                    "airlines_2": None,
                    "price_2": None,
                    "duration_2": None,
                    "flights_2": None,
                },
                {
                    "trip": "one_way",
                    "from_airport": "SIN",
                    "to_airport": "TYO",
                    "departure_date": "2026-05-01",
                    "return_date": None,
                    "booking_url": None,
                    "tfu_token": None,
                    "is_direct": False,
                    "airlines": ["CX"],
                    "price": 380.0,
                    "duration": 600,
                    "flights": two_stop_segments,
                    "is_direct_2": None,
                    "airlines_2": None,
                    "price_2": None,
                    "duration_2": None,
                    "flights_2": None,
                },
            ],
            "error_message": None,
        }
    )

    assert len(result["flight_choices"]) == 1
    assert result["flight_choices"][0]["airlines"] == ["SQ"]


def test_extract_query_skips_openai_when_progress_cancelled(monkeypatch):
    """Cancelled analysis should stop before issuing a new OpenAI request."""
    progress_id = "cancel-before-analysis"
    progress_service.register_progress_queue(progress_id)
    progress_service.cancel_progress(progress_id)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("OpenAI should not be called after cancellation")

    monkeypatch.setattr(extract_query_module, "get_llm_client", fail_if_called)

    try:
        with pytest.raises(progress_service.ProgressCancelledError):
            extract_query_module.extract_query_node(
                {
                    "session_id": "chat-session",
                    "progress_id": progress_id,
                    "user_input": "Singapore to Tokyo",
                    "user_context": {},
                    "flight_query": None,
                    "flight_preference": None,
                    "flight_choices": None,
                    "error_message": None,
                }
            )
    finally:
        progress_service.unregister_progress_queue(progress_id)


def test_progress_helpers_stop_emitting_after_cancellation():
    """Progress helpers should not enqueue new events after cancellation."""
    session_id = "cancel-test-session"
    queue = progress_service.register_progress_queue(session_id)
    try:
        progress_service.cancel_progress(session_id)
        progress_service.emit_progress(session_id, "searching_flights", "Searching...")
        progress_service.emit_completed(session_id, {"reply": "Done"})
        progress_service.emit_error(session_id, "Boom")
        assert queue.empty()
    finally:
        progress_service.unregister_progress_queue(session_id)

def test_format_graph_flight_preserves_stop_airports():
    """Graph flight formatting should keep layover airports in the response."""
    outbound_segments = [
        SimpleNamespace(
            from_airport=SimpleNamespace(code="SIN"),
            to_airport=SimpleNamespace(code="HKG"),
            departure=SimpleNamespace(date=(2026, 3, 14), time=(8, 0)),
            arrival=SimpleNamespace(date=(2026, 3, 14), time=(12, 0)),
            duration=240,
            flight_number="CX700",
            flight_number_airline_code="CX",
        ),
        SimpleNamespace(
            from_airport=SimpleNamespace(code="HKG"),
            to_airport=SimpleNamespace(code="NRT"),
            departure=SimpleNamespace(date=(2026, 3, 14), time=(13, 30)),
            arrival=SimpleNamespace(date=(2026, 3, 14), time=(18, 10)),
            duration=280,
            flight_number="CX520",
            flight_number_airline_code="CX",
        ),
    ]

    formatted = format_graph_flight(
        {
            "trip": "one_way",
            "price": 385.0,
            "duration": 520,
            "airlines": ["CX"],
            "flights": outbound_segments,
        },
        1,
    )

    leg = formatted["legs"][0]
    assert leg["stops"] == "1 stop (HKG)"
    assert leg["stopCount"] == 1
    assert leg["stopAirports"] == ["HKG"]


def test_format_demo_flight_derives_structured_stop_fields():
    """Demo flights should expose the same structured stop data as live results."""
    formatted = format_demo_flight(
        {
            "id": "demo-2",
            "price": 385.0,
            "legs": [
                {
                    "airlineCode": "CX",
                    "departure": "SIN 14:20",
                    "arrival": "NRT 21:45",
                    "duration": "6h 25m",
                    "duration_minutes": 385,
                    "stops": "1 stop (HKG)",
                }
            ],
        }
    )

    leg = formatted["legs"][0]
    assert leg["stopCount"] == 1
    assert leg["stopAirports"] == ["HKG"]
    assert leg["stops"] == "1 stop (HKG)"

def test_format_demo_flight_prefers_structured_stop_fields_over_legacy_label():
    """Demo leg normalization should not keep conflicting legacy and structured stop data."""
    formatted = format_demo_flight(
        {
            "id": "demo-conflict",
            "price": 500.0,
            "legs": [
                {
                    "airlineCode": "CX",
                    "departure": "SIN 14:20",
                    "arrival": "NRT 21:45",
                    "duration": "9h 40m",
                    "duration_minutes": 580,
                    "stops": "1 stop (HKG)",
                    "stopCount": 2,
                    "stopAirports": ["KUL", "BKK"],
                }
            ],
        }
    )

    leg = formatted["legs"][0]
    assert leg["stopCount"] == 2
    assert leg["stopAirports"] == ["KUL", "BKK"]
    assert leg["stops"] == "2 stops (KUL, BKK)"



def test_chat_creates_alert_when_no_match_and_email_provided(monkeypatch):
    """Chat should create an email alert when user asks for notification and no flights are found."""
    alert_service.clear_all_alerts()

    def fake_run_flight_search(message, user_context=None, session_id=None, progress_id=None):
        return {
            "flight_query": {
                "trip": "one_way",
                "from_airport": "SIN",
                "to_airports": ["NRT"],
                "departure_date": "2026-05-14",
                "return_date": None,
                "seat_classes": "economy",
                "passengers": 1,
                "is_multi_destination": False,
                "description_of_recommendation": None,
            },
            "flight_preference": {"max_price": 300.0},
            "alert_request": {"enabled": True, "email": "me@example.com"},
            "flight_choices": [],
            "error_message": None,
        }

    monkeypatch.setattr(chat_router, "run_flight_search", fake_run_flight_search)
    monkeypatch.setattr(chat_router, "get_flights", lambda intent, use_demo=False: [])

    resp = client.post(
        "/api/chat",
        json={"message": "Notify me at me@example.com when under 300 SGD", "session_id": "alert-session"},
    )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["flights"] is None
    assert payload["alertId"] is not None
    assert payload["alertStatus"] == "active"
    assert "me@example.com" in payload["reply"]

    saved = alert_service.get_alert(payload["alertId"])
    assert saved is not None
    assert saved.email == "me@example.com"
    assert saved.status == "active"


def test_chat_does_not_create_alert_without_flight_query(monkeypatch):
    """Chat should not create alert when notify intent exists but flight query is empty."""
    alert_service.clear_all_alerts()

    def fake_run_flight_search(message, user_context=None, session_id=None, progress_id=None):
        return {
            "flight_query": {},
            "flight_preference": {"max_price": 79.0},
            "alert_request": {"enabled": True, "email": "me@example.com"},
            "flight_choices": [],
            "error_message": None,
        }

    monkeypatch.setattr(chat_router, "run_flight_search", fake_run_flight_search)
    monkeypatch.setattr(chat_router, "get_flights", lambda intent, use_demo=False: [])

    resp = client.post(
        "/api/chat",
        json={"message": "notify me@example.com when available", "session_id": "alert-session-no-query"},
    )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["flights"] is None
    assert payload["alertId"] is None
    assert payload["alertStatus"] is None
    assert payload["reply"] == "No matching live flights were found for your request."


def test_chat_creates_alert_from_previous_session_query(monkeypatch):
    """A notify-only follow-up should reuse prior session query to create alert."""
    alert_service.clear_all_alerts()
    calls = {"count": 0}

    def fake_run_flight_search(message, user_context=None, session_id=None, progress_id=None):
        calls["count"] += 1
        if calls["count"] == 1:
            return {
                "flight_query": {
                    "trip": "one_way",
                    "from_airport": "SIN",
                    "to_airports": ["NRT"],
                    "departure_date": "2026-05-14",
                    "return_date": None,
                    "seat_classes": "economy",
                    "passengers": 1,
                    "is_multi_destination": False,
                    "description_of_recommendation": None,
                },
                "flight_preference": {"max_price": 79.0},
                "alert_request": None,
                "flight_choices": [],
                "error_message": None,
            }
        return {
            "flight_query": {},
            "flight_preference": {},
            "alert_request": {"enabled": True, "email": "me@example.com"},
            "flight_choices": [],
            "error_message": None,
        }

    monkeypatch.setattr(chat_router, "run_flight_search", fake_run_flight_search)
    monkeypatch.setattr(chat_router, "get_flights", lambda intent, use_demo=False: [])

    first = client.post(
        "/api/chat",
        json={"message": "SIN to NRT under 79 SGD", "session_id": "alert-follow-up-session"},
    )
    assert first.status_code == 200
    assert first.json()["alertId"] is None

    second = client.post(
        "/api/chat",
        json={"message": "notify me@example.com when available", "session_id": "alert-follow-up-session"},
    )
    assert second.status_code == 200
    payload = second.json()
    assert payload["flights"] is None
    assert payload["alertId"] is not None
    assert payload["alertStatus"] == "active"
    assert "me@example.com" in payload["reply"]

    saved = alert_service.get_alert(payload["alertId"])
    assert saved is not None
    assert saved.email == "me@example.com"
    assert saved.flight_query["from_airport"] == "SIN"
    assert saved.flight_query["to_airports"] == ["NRT"]
    assert saved.flight_preference["max_price"] == 79.0


def test_chat_creates_alert_from_previous_query_even_when_second_turn_has_error(monkeypatch):
    """Notify-only follow-up should still create alert when second turn returns error_message."""
    alert_service.clear_all_alerts()
    calls = {"count": 0}

    def fake_run_flight_search(message, user_context=None, session_id=None, progress_id=None):
        calls["count"] += 1
        if calls["count"] == 1:
            return {
                "flight_query": {
                    "trip": "one_way",
                    "from_airport": "SIN",
                    "to_airports": ["NRT"],
                    "departure_date": "2026-05-14",
                    "return_date": None,
                    "seat_classes": "economy",
                    "passengers": 1,
                    "is_multi_destination": False,
                    "description_of_recommendation": None,
                },
                "flight_preference": {"max_price": 310.0},
                "alert_request": None,
                "flight_choices": [],
                "error_message": None,
            }
        return {
            "flight_query": None,
            "flight_preference": {},
            "alert_request": {"enabled": True, "email": "me@example.com"},
            "flight_choices": [],
            "error_message": "I'm your personal flight assistant; currently, I can only help you search for and book flights. Do you have any travel plans?",
        }

    monkeypatch.setattr(chat_router, "run_flight_search", fake_run_flight_search)
    monkeypatch.setattr(chat_router, "get_flights", lambda intent, use_demo=False: [])

    first = client.post(
        "/api/chat",
        json={"message": "budget 310 sgd from SIN to NRT", "session_id": "alert-follow-up-error-session"},
    )
    assert first.status_code == 200
    assert first.json()["alertId"] is None

    second = client.post(
        "/api/chat",
        json={"message": "notify me@example.com when available", "session_id": "alert-follow-up-error-session"},
    )
    assert second.status_code == 200
    payload = second.json()
    assert payload["alertId"] is not None
    assert payload["alertStatus"] == "active"
    assert "I will notify me@example.com" in payload["reply"]


def test_chat_creates_alert_when_error_turn_has_notify_only_in_message(monkeypatch):
    """Router should fallback-parse notify+email from raw message when alert_request is absent."""
    alert_service.clear_all_alerts()
    calls = {"count": 0}

    def fake_run_flight_search(message, user_context=None, session_id=None, progress_id=None):
        calls["count"] += 1
        if calls["count"] == 1:
            return {
                "flight_query": {
                    "trip": "one_way",
                    "from_airport": "SIN",
                    "to_airports": ["NRT"],
                    "departure_date": "2026-05-14",
                    "return_date": None,
                    "seat_classes": "economy",
                    "passengers": 1,
                    "is_multi_destination": False,
                    "description_of_recommendation": None,
                },
                "flight_preference": {"max_price": 477.0},
                "alert_request": None,
                "flight_choices": [],
                "error_message": None,
            }
        return {
            "flight_query": None,
            "flight_preference": {},
            "alert_request": None,
            "flight_choices": [],
            "error_message": "I'm your personal flight assistant; currently, I can only help you search for and book flights. Do you have any travel plans?",
        }

    monkeypatch.setattr(chat_router, "run_flight_search", fake_run_flight_search)
    monkeypatch.setattr(chat_router, "get_flights", lambda intent, use_demo=False: [])

    first = client.post(
        "/api/chat",
        json={"message": "budget 477 SGD from SIN to NRT", "session_id": "alert-follow-up-guardrail-session"},
    )
    assert first.status_code == 200
    assert first.json()["alertId"] is None

    second = client.post(
        "/api/chat",
        json={"message": "notify eongenma@gmail.com when available", "session_id": "alert-follow-up-guardrail-session"},
    )
    assert second.status_code == 200
    payload = second.json()
    assert payload["alertId"] is not None
    assert payload["alertStatus"] == "active"
    assert "I will notify eongenma@gmail.com" in payload["reply"]
    assert payload["intent"]["alert_detection"]["source"] == "regex_fallback"


def test_email_test_endpoint_uses_request_recipient(monkeypatch):
    """Email test endpoint should send to explicit request recipient."""
    captured: dict[str, str] = {}

    def fake_send_test_email(recipient: str):
        captured["recipient"] = recipient

    monkeypatch.setattr(chat_router, "send_test_email", fake_send_test_email)
    monkeypatch.setattr(chat_router.settings, "ENABLE_EMAIL_TEST_ENDPOINT", True)

    resp = client.post("/api/email/test", json={"to_email": "dest@example.com"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "sent"
    assert resp.json()["recipient"] == "dest@example.com"
    assert captured["recipient"] == "dest@example.com"


def test_email_test_endpoint_falls_back_to_smtp_from_email(monkeypatch):
    """Email test endpoint should default to SMTP_FROM_EMAIL when to_email is omitted."""
    captured: dict[str, str] = {}

    def fake_send_test_email(recipient: str):
        captured["recipient"] = recipient

    monkeypatch.setattr(chat_router, "send_test_email", fake_send_test_email)
    monkeypatch.setattr(chat_router.settings, "ENABLE_EMAIL_TEST_ENDPOINT", True)
    monkeypatch.setattr(chat_router.settings, "SMTP_FROM_EMAIL", "from@example.com")

    resp = client.post("/api/email/test", json={})
    assert resp.status_code == 200
    assert resp.json()["recipient"] == "from@example.com"
    assert captured["recipient"] == "from@example.com"


def test_email_test_endpoint_requires_recipient(monkeypatch):
    """Email test endpoint should return 400 when no recipient is available."""
    monkeypatch.setattr(chat_router.settings, "ENABLE_EMAIL_TEST_ENDPOINT", True)
    monkeypatch.setattr(chat_router.settings, "SMTP_FROM_EMAIL", "")

    resp = client.post("/api/email/test", json={})
    assert resp.status_code == 400
    assert "No recipient provided" in resp.json()["detail"]


def test_email_test_endpoint_uses_querystring_recipient(monkeypatch):
    """Email test endpoint should prefer querystring to_email over request body."""
    captured: dict[str, str] = {}

    def fake_send_test_email(recipient: str):
        captured["recipient"] = recipient

    monkeypatch.setattr(chat_router, "send_test_email", fake_send_test_email)
    monkeypatch.setattr(chat_router.settings, "ENABLE_EMAIL_TEST_ENDPOINT", True)

    resp = client.post("/api/email/test?to_email=query@example.com", json={"to_email": "body@example.com"})
    assert resp.status_code == 200
    assert resp.json()["recipient"] == "query@example.com"
    assert captured["recipient"] == "query@example.com"


def test_email_test_endpoint_returns_404_when_disabled(monkeypatch):
    """Email test endpoint should be unavailable unless explicitly enabled."""
    monkeypatch.setattr(chat_router.settings, "ENABLE_EMAIL_TEST_ENDPOINT", False)

    resp = client.post("/api/email/test", json={"to_email": "dest@example.com"})
    assert resp.status_code == 404
    assert "disabled" in resp.json()["detail"].lower()


def test_chat_cancel_alerts_from_follow_up_message(monkeypatch):
    """Cancel intent should cancel existing active alerts for the session/email."""
    alert_service.clear_all_alerts()
    alert = alert_service.create_alert(
        session_id="cancel-alert-session",
        email="dest@example.com",
        flight_query={"from_airport": "SIN", "to_airports": ["NRT"]},
        flight_preference={"max_price": 500.0},
    )
    assert alert.status == "active"

    monkeypatch.setattr(
        chat_router,
        "run_flight_search",
        lambda *_args, **_kwargs: {
            "flight_query": None,
            "flight_preference": None,
            "alert_request": {"intent": "cancel", "enabled": False, "email": "dest@example.com"},
            "flight_choices": [],
            "error_message": "I'm your personal flight assistant; currently, I can only help you search for and book flights. Do you have any travel plans?",
        },
    )
    monkeypatch.setattr(chat_router, "get_flights", lambda intent, use_demo=False: [])

    resp = client.post(
        "/api/chat",
        json={"message": "don't notify dest@example.com anymore", "session_id": "cancel-alert-session"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["alertStatus"] == "cancelled"
    assert "cancelled" in payload["reply"].lower()

    saved = alert_service.get_alert(alert.id)
    assert saved is not None
    assert saved.status == "cancelled"


def test_alerts_list_endpoint_filters_by_session_id():
    alert_service.clear_all_alerts()
    keep = alert_service.create_alert(
        session_id="session-a",
        email="a@example.com",
        flight_query={"from_airport": "SIN", "to_airports": ["NRT"]},
        flight_preference={"max_price": 500.0},
        metadata={"source": "chat"},
    )
    alert_service.create_alert(
        session_id="session-b",
        email="b@example.com",
        flight_query={"from_airport": "SIN", "to_airports": ["HND"]},
        flight_preference={"max_price": 400.0},
        metadata={"source": "chat"},
    )

    resp = client.get("/api/alerts?session_id=session-a")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["id"] == keep.id
    assert data[0]["session_id"] == "session-a"
    assert data[0]["email"] == "a@example.com"


def test_alerts_list_endpoint_requires_session_id():
    alert_service.clear_all_alerts()
    resp = client.get("/api/alerts")
    assert resp.status_code == 422


def test_alert_detail_endpoint_returns_alert():
    alert_service.clear_all_alerts()
    alert = alert_service.create_alert(
        session_id="session-a",
        email="a@example.com",
        flight_query={"from_airport": "SIN", "to_airports": ["NRT"]},
        flight_preference={"max_price": 500.0},
        metadata={"source": "chat"},
    )

    resp = client.get(f"/api/alerts/{alert.id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == alert.id
    assert data["status"] == "active"
    assert data["flight_query"]["from_airport"] == "SIN"


def test_alert_detail_endpoint_returns_404_when_missing():
    alert_service.clear_all_alerts()
    resp = client.get("/api/alerts/missing-alert-id")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_alert_service_returns_defensive_copy():
    alert_service.clear_all_alerts()
    created = alert_service.create_alert(
        session_id="session-copy",
        email="copy@example.com",
        flight_query={"from_airport": "SIN", "to_airports": ["NRT"]},
        flight_preference={"max_price": 500.0},
        metadata={"source": "chat"},
    )

    fetched = alert_service.get_alert(created.id)
    assert fetched is not None
    fetched.flight_query["from_airport"] = "XXX"
    fetched.flight_preference["max_price"] = 1.0
    fetched.metadata["source"] = "tampered"

    refetched = alert_service.get_alert(created.id)
    assert refetched is not None
    assert refetched.flight_query["from_airport"] == "SIN"
    assert refetched.flight_preference["max_price"] == 500.0
    assert refetched.metadata["source"] == "chat"
