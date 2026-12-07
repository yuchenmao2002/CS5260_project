"""Focused tests for local Google Flights search (fast_flights) and MCP helpers."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from smartflight.agent import search_flights as search_flights_module
from smartflight.deprecated.services import flights_mcp


def test_search_one_way_adapts_fast_flights_shape(monkeypatch):
    """One-way fast_flights results should normalize into flight_choices."""

    fake_leg = SimpleNamespace(
        duration=480,
        from_airport=SimpleNamespace(code="SIN", name="Singapore"),
        to_airport=SimpleNamespace(code="TYO", name="Tokyo"),
        departure=SimpleNamespace(date=(2026, 5, 1), time=(8, 0)),
        arrival=SimpleNamespace(date=(2026, 5, 1), time=(16, 0)),
        flight_number="SQ638",
        flight_number_airline_code="SQ",
        flight_number_numeric="638",
    )
    fake_result = SimpleNamespace(
        airlines=["Singapore Airlines"],
        price=420,
        flights=[fake_leg],
        tfu_token=None,
    )

    monkeypatch.setattr(search_flights_module, "get_flights", lambda query: [fake_result])

    result = search_flights_module.search_one_way(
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
        }
    )

    assert len(result) == 1
    choice = result[0]
    assert choice["trip"] == "one_way"
    assert choice["flights"][0].flight_number == "SQ638"
    assert choice["duration"] == 480
    assert choice["price"] == 420.0


def test_search_round_trip_combines_outbound_and_return(monkeypatch):
    """Round-trip search should pair outbound + return options."""

    outbound_leg = SimpleNamespace(
        duration=480,
        from_airport=SimpleNamespace(code="SIN", name="Singapore"),
        to_airport=SimpleNamespace(code="TYO", name="Tokyo"),
        departure=SimpleNamespace(date=(2026, 5, 1), time=(8, 0)),
        arrival=SimpleNamespace(date=(2026, 5, 1), time=(16, 0)),
        flight_number="SQ638",
        flight_number_airline_code="SQ",
        flight_number_numeric="638",
    )
    inbound_leg = SimpleNamespace(
        duration=390,
        from_airport=SimpleNamespace(code="TYO", name="Tokyo"),
        to_airport=SimpleNamespace(code="SIN", name="Singapore"),
        departure=SimpleNamespace(date=(2026, 5, 8), time=(10, 0)),
        arrival=SimpleNamespace(date=(2026, 5, 8), time=(16, 30)),
        flight_number="SQ639",
        flight_number_airline_code="SQ",
        flight_number_numeric="639",
    )
    outbound = SimpleNamespace(
        airlines=["Singapore Airlines"],
        price=500,
        flights=[outbound_leg],
        tfu_token="opaque-token",
    )
    inbound = SimpleNamespace(
        airlines=["Singapore Airlines"],
        price=450,
        flights=[inbound_leg],
        tfu_token=None,
    )

    calls = {"n": 0}

    def fake_get_flights(query):
        calls["n"] += 1
        if getattr(query, "tfu", None):
            assert query.selected_outbound_flight
            return [inbound]
        return [outbound]

    monkeypatch.setattr(search_flights_module, "get_flights", fake_get_flights)

    result = search_flights_module.search_round_trip(
        {
            "trip": "round_trip",
            "from_airport": "SIN",
            "to_airports": ["TYO"],
            "departure_date": "2026-05-01",
            "return_date": "2026-05-08",
            "seat_classes": "economy",
            "passengers": 1,
            "is_multi_destination": False,
            "description_of_recommendation": None,
        }
    )

    assert calls["n"] == 2
    assert len(result) == 1
    choice = result[0]
    assert choice["trip"] == "round_trip"
    assert choice["flights_2"][0].flight_number == "SQ639"
    # Step-2 price is the full round-trip total — do not add outbound list price.
    assert choice["price"] == 450.0
    assert choice["price_2"] is None
    assert (choice.get("evidence") or {}).get("outbound_list_price") == 500
    assert (choice.get("evidence") or {}).get("round_trip_total_price") == 450


def test_call_tool_rejects_missing_local_repo(monkeypatch):
    """The MCP wrapper should fail fast with a clear local-path error."""

    monkeypatch.setattr(flights_mcp.settings, "FLIGHTS_SEARCH_REPO", Path("missing-repo"))
    monkeypatch.setattr(flights_mcp.settings, "FLIGHTS_SEARCH_SRC", Path("missing-repo/src"))

    with pytest.raises(flights_mcp.FlightsMcpError) as exc:
        flights_mcp.call_tool("server_info", {})

    assert exc.value.code == "mcp_server_missing"
