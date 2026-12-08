"""P0/P1 persistence: checkpointer, profiles, conversations, isolation, trace."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from smartflight.agent.runtime import build_graph, close_sqlite_graph, delete_thread, init_sqlite_graph
from smartflight.services import app_store, trace as trace_svc
from smartflight.services.thread_lock import lock_for


@pytest.fixture()
def tmp_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("SMARTFLIGHT_DATA_DIR", str(data))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(data / "checkpoints.sqlite"))
    monkeypatch.setenv("APP_DB_PATH", str(data / "app.sqlite"))
    # Reload settings paths used by app_store helpers.
    from smartflight.config import settings

    settings.DATA_DIR = data
    settings.CHECKPOINT_DB_PATH = str(data / "checkpoints.sqlite")
    settings.APP_DB_PATH = str(data / "app.sqlite")
    app_store.close_app_store()
    close_sqlite_graph()
    app_store.init_app_store()
    init_sqlite_graph(str(data / "checkpoints.sqlite"))
    yield data
    close_sqlite_graph()
    app_store.close_app_store()


def test_profiles_crud_and_validation(tmp_data: Path):
    profile = app_store.create_profile("Alice", {"homeCity": "Singapore", "hotelBudgetPerNight": 800})
    assert profile["nickname"] == "Alice"
    assert profile["preferences"]["home_city"] == "Singapore"
    assert profile["preferences"]["hotel_budget_per_night"] == 800

    with pytest.raises(ValueError):
        app_store.create_profile("  ")
    with pytest.raises(ValueError):
        app_store.create_profile("alice")  # case-insensitive duplicate
    with pytest.raises(ValueError):
        app_store.create_profile("Bob", {"hotelBudgetPerNight": 0})
    with pytest.raises(ValueError):
        app_store.create_profile("Carol", {"hotelBudgetPerNight": -3})

    updated = app_store.update_profile(profile["id"], {"preferences": {"hotelBudgetPerNight": None, "directOnly": True}})
    assert updated is not None
    assert "hotel_budget_per_night" not in updated["preferences"] or updated["preferences"].get("hotel_budget_per_night") in (None,)
    assert updated["preferences"].get("direct_only") is True

    # Import is idempotent and does not overwrite.
    result = app_store.import_profiles(
        [
            {"id": profile["id"], "nickname": "Alice", "preferences": {"homeCity": "Tokyo"}},
            {"id": "user-new", "nickname": "Dave", "preferences": {}},
        ]
    )
    assert result["created"] == 1
    assert result["skipped"] >= 1
    assert app_store.get_profile(profile["id"])["preferences"].get("home_city") == "Singapore"

    conv = app_store.create_conversation(profile["id"], title="trip")
    assert app_store.delete_profile(profile["id"], archive_conversations=True) is True
    archived = app_store.get_conversation(conv["id"])
    assert archived is not None
    assert archived["archivedAt"]


def test_sqlite_checkpointer_survives_reopen(tmp_data: Path):
    graph = init_sqlite_graph(str(tmp_data / "checkpoints.sqlite"))
    thread = "thread-persist-1"
    config = {"configurable": {"thread_id": thread}}
    graph.update_state(
        config,
        {
            "messages": [{"role": "user", "content": "去东京玩五天"}],
            "trip_context": {"destination": "Tokyo", "duration_days": 5},
            "user_preferences": {"hotel_budget_per_night": 900},
            "preference_overrides": {"max_stops": 0},
            "result_store": {"flights": [{"id": "f1", "price": 100}]},
            "tool_rounds": 2,
            "executed_calls": ["search_flights:1"],
        },
    )
    close_sqlite_graph()
    graph2 = init_sqlite_graph(str(tmp_data / "checkpoints.sqlite"))
    values = graph2.get_state(config).values
    assert values["trip_context"]["destination"] == "Tokyo"
    assert values["user_preferences"]["hotel_budget_per_night"] == 900
    assert values["preference_overrides"]["max_stops"] == 0
    assert values["result_store"]["flights"][0]["id"] == "f1"
    assert len(values["messages"]) == 1


def test_memory_saver_still_injectable():
    graph = build_graph()  # MemorySaver default for unit tests
    config = {"configurable": {"thread_id": "mem-1"}}
    graph.update_state(config, {"messages": [{"role": "user", "content": "hi"}]})
    assert graph.get_state(config).values["messages"][0]["content"] == "hi"


def test_conversation_delete_cleans_trace_and_checkpoint(tmp_data: Path):
    profile = app_store.create_profile("Eve", {})
    conv = app_store.create_conversation(profile["id"], thread_id="thread-del-1", title="bye")
    graph = init_sqlite_graph(str(tmp_data / "checkpoints.sqlite"))
    graph.update_state(
        {"configurable": {"thread_id": "thread-del-1"}},
        {"messages": [{"role": "user", "content": "hello"}]},
    )
    trace_svc.start_turn(conversation_id=conv["id"], thread_id="thread-del-1")
    trace_svc.emit("llm_completed", status="success", scope="top", model="test")
    trace_svc.finish_turn(status="success")
    assert app_store.list_trace_events(conversation_id=conv["id"])

    deleted = app_store.delete_conversation(conv["id"])
    assert deleted is not None
    delete_thread("thread-del-1")
    assert app_store.get_conversation(conv["id"]) is None
    assert app_store.list_trace_events(conversation_id=conv["id"]) == []


def test_profile_isolation_on_conversations(tmp_data: Path):
    a = app_store.create_profile("UserA", {})
    b = app_store.create_profile("UserB", {})
    ca = app_store.create_conversation(a["id"], title="A trip")
    cb = app_store.create_conversation(b["id"], title="B trip")
    only_a = app_store.list_conversations(a["id"])
    only_b = app_store.list_conversations(b["id"])
    assert [c["id"] for c in only_a] == [ca["id"]]
    assert [c["id"] for c in only_b] == [cb["id"]]


def test_thread_lock_is_per_thread():
    la = lock_for("t1")
    lb = lock_for("t1")
    lc = lock_for("t2")
    assert la is lb
    assert la is not lc


def test_trace_scrub_and_nonfatal_persist(tmp_data: Path, monkeypatch: pytest.MonkeyPatch):
    bag = trace_svc.start_turn(conversation_id="c1", thread_id="t1")
    assert bag["turn_id"]
    trace_svc.emit("tool_completed", status="ok", api_key="secret-key", cookie="abc", tool_name="search_flights")
    summary = trace_svc.finish_turn(status="success")
    assert summary is not None
    event = summary["events"][-2]  # tool event before turn_completed
    assert event.get("api_key") == "[redacted]"
    assert event.get("cookie") == "[redacted]"

    def boom(_events):
        raise RuntimeError("db down")

    monkeypatch.setattr(app_store, "insert_trace_events", boom)
    trace_svc.start_turn(conversation_id="c2", thread_id="t2")
    # Must not raise even if persist fails.
    assert trace_svc.finish_turn(status="success") is not None


def test_graph_still_two_nodes():
    from smartflight.agent.agent import builder

    nodes = set(builder.nodes)
    assert "reason" in nodes
    assert "tools" in nodes
    assert len([n for n in nodes if n not in {"__start__", "__end__"}]) == 2
