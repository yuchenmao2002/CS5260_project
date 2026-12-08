"""Verify per-turn fields reset while durable state survives checkpointer restore."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from smartflight.agent.agent import reason_node
from smartflight.agent.runtime import close_sqlite_graph, init_sqlite_graph
from smartflight.config import settings
from smartflight.services import app_store


@pytest.fixture()
def graph_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("SMARTFLIGHT_DATA_DIR", str(data))
    settings.DATA_DIR = data
    settings.CHECKPOINT_DB_PATH = str(data / "checkpoints.sqlite")
    settings.APP_DB_PATH = str(data / "app.sqlite")
    app_store.close_app_store()
    close_sqlite_graph()
    app_store.init_app_store()
    graph = init_sqlite_graph(str(data / "checkpoints.sqlite"))
    yield graph, data
    close_sqlite_graph()
    app_store.close_app_store()


def test_reason_resets_turn_scoped_fields(graph_env, monkeypatch: pytest.MonkeyPatch):
    graph, _data = graph_env
    thread = "thread-turn-reset"
    config = {"configurable": {"thread_id": thread}}
    graph.update_state(
        config,
        {
            "messages": [
                {"role": "user", "content": "去东京玩五天"},
                {"role": "assistant", "content": "好的，已记下。"},
            ],
            "trip_context": {"destination": "Tokyo", "duration_days": 5, "origin": "Singapore"},
            "user_preferences": {"hotel_budget_per_night": 900, "max_stops": 1},
            "preference_overrides": {"max_stops": 0},
            "result_store": {
                "flights": [{"id": "old-flight"}],
                "this_turn": {"calls": [{"tool": "search_flights"}]},
            },
            "tool_rounds": 3,
            "executed_calls": ["search_flights:abc"],
            "time_context": {
                "current_date": "2020-01-01",
                "current_datetime": "2020-01-01T00:00:00+00:00",
            },
            "history_migrated": True,
        },
    )

    # Stub LLM so reason_node can finish without network.
    fake_message = MagicMock()
    fake_message.content = "收到，东京五天行程仍在。"
    fake_message.tool_calls = None
    fake_choice = MagicMock()
    fake_choice.message = fake_message
    fake_response = MagicMock()
    fake_response.choices = [fake_choice]
    fake_response.usage = None
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = fake_response
    monkeypatch.setattr("smartflight.agent.agent.get_llm_client", lambda: fake_client)
    monkeypatch.setattr(
        "smartflight.config.Settings.llm_enabled",
        property(lambda self: True),
    )

    prior = graph.get_state(config).values
    updates = reason_node(
        {
            **prior,
            "user_input": "推迟一个月重新查询",
            "user_context": {},
            "progress_id": None,
        }
    )

    assert updates["tool_rounds"] == 0
    assert updates["executed_calls"] == []
    assert updates["result_store"]["this_turn"] == {}
    assert updates["result_store"]["flights"][0]["id"] == "old-flight"
    assert updates["trip_context"]["destination"] == "Tokyo"
    assert updates["trip_context"]["duration_days"] == 5
    assert updates["user_preferences"]["hotel_budget_per_night"] == 900
    assert updates["preference_overrides"]["max_stops"] == 0
    assert updates["time_context"]["current_date"] != "2020-01-01"
    user_texts = [m.get("content") for m in updates["messages"] if m.get("role") == "user"]
    assert user_texts[-1] == "推迟一个月重新查询"
    assert updates["messages"][-1]["role"] == "assistant"
    # Prior turns remain; only the new user message is appended once.
    assert updates["messages"][0]["content"] == "去东京玩五天"
    assert user_texts.count("推迟一个月重新查询") == 1
