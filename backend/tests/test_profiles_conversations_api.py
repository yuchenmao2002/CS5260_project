"""API-level profiles / conversations / chat binding tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from smartflight.agent.runtime import close_sqlite_graph, init_sqlite_graph
from smartflight.config import settings
from smartflight.main import app
from smartflight.services import app_store


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("SMARTFLIGHT_DATA_DIR", str(data))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(data / "checkpoints.sqlite"))
    monkeypatch.setenv("APP_DB_PATH", str(data / "app.sqlite"))
    settings.DATA_DIR = data
    settings.CHECKPOINT_DB_PATH = str(data / "checkpoints.sqlite")
    settings.APP_DB_PATH = str(data / "app.sqlite")
    app_store.close_app_store()
    close_sqlite_graph()
    with TestClient(app) as client:
        yield client
    close_sqlite_graph()
    app_store.close_app_store()


def test_profiles_api_crud(api_client: TestClient):
    empty = api_client.post("/api/profiles", json={"nickname": "  "})
    assert empty.status_code == 400

    created = api_client.post("/api/profiles", json={"nickname": "Neo", "preferences": {}})
    assert created.status_code == 200
    profile = created.json()["profile"]
    assert profile["nickname"] == "Neo"

    dup = api_client.post("/api/profiles", json={"nickname": "neo"})
    assert dup.status_code == 400

    bad_budget = api_client.post(
        "/api/profiles",
        json={"nickname": "Trinity", "preferences": {"hotelBudgetPerNight": 0}},
    )
    assert bad_budget.status_code == 400

    listed = api_client.get("/api/profiles")
    assert any(item["id"] == profile["id"] for item in listed.json()["profiles"])

    patched = api_client.patch(
        f"/api/profiles/{profile['id']}",
        json={"preferences": {"homeCity": "Singapore", "hotelBudgetPerNight": 700}},
    )
    assert patched.status_code == 200
    assert patched.json()["profile"]["preferences"]["home_city"] == "Singapore"

    deleted = api_client.delete(f"/api/profiles/{profile['id']}")
    assert deleted.status_code == 200


def test_conversations_api_and_isolation(api_client: TestClient):
    a = api_client.post("/api/profiles", json={"nickname": "Alpha"}).json()["profile"]
    b = api_client.post("/api/profiles", json={"nickname": "Beta"}).json()["profile"]
    ca = api_client.post("/api/conversations", json={"profileId": a["id"], "title": "A"}).json()["conversation"]
    cb = api_client.post("/api/conversations", json={"profileId": b["id"], "title": "B"}).json()["conversation"]

    only_a = api_client.get("/api/conversations", params={"profileId": a["id"]}).json()["conversations"]
    assert [c["id"] for c in only_a] == [ca["id"]]

    detail = api_client.get(f"/api/conversations/{ca['id']}")
    assert detail.status_code == 200
    assert "messages" in detail.json()

    renamed = api_client.patch(f"/api/conversations/{ca['id']}", json={"title": "Alpha trip"})
    assert renamed.json()["conversation"]["title"] == "Alpha trip"

    removed = api_client.delete(f"/api/conversations/{cb['id']}")
    assert removed.status_code == 200
    assert api_client.get(f"/api/conversations/{cb['id']}").status_code == 404


def test_import_profiles_idempotent(api_client: TestClient):
    payload = {
        "profiles": [
            {"id": "user-local-1", "nickname": "LocalOne", "preferences": {"homeCity": "SIN"}},
            {"id": "user-local-1", "nickname": "LocalOne", "preferences": {"homeCity": "TYO"}},
        ]
    }
    first = api_client.post("/api/profiles/import", json=payload)
    assert first.status_code == 200
    assert first.json()["created"] == 1
    second = api_client.post("/api/profiles/import", json=payload)
    assert second.json()["created"] == 0
    profile = api_client.get("/api/profiles").json()["profiles"]
    match = next(item for item in profile if item["id"] == "user-local-1")
    assert match["preferences"].get("home_city") == "SIN"
    status = api_client.get("/api/profiles/migration-status")
    assert status.json()["migrated"] is True


def test_chat_rejects_cross_profile_conversation(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    a = api_client.post("/api/profiles", json={"nickname": "OwnerA"}).json()["profile"]
    b = api_client.post("/api/profiles", json={"nickname": "OwnerB"}).json()["profile"]
    conv = api_client.post(
        "/api/conversations",
        json={"profileId": a["id"], "threadId": "thread-owner-a"},
    ).json()["conversation"]

    def fake_run(*_args, **_kwargs):
        return {"messages": [{"role": "assistant", "content": "ok"}], "result_store": {"this_turn": {}}}

    monkeypatch.setattr("smartflight.routers.chat.run_flight_search", fake_run)
    monkeypatch.setattr(
        "smartflight.routers.chat._iter_response_events",
        lambda *_a, **_k: iter(
            [
                {
                    "type": "completed",
                    "data": __import__("smartflight.routers.chat", fromlist=["ChatResponse"]).ChatResponse(
                        reply="ok"
                    ),
                }
            ]
        ),
    )

    denied = api_client.post(
        "/api/chat",
        json={
            "message": "hi",
            "session_id": conv["threadId"],
            "context": {"userId": b["id"], "conversationId": conv["id"]},
        },
    )
    assert denied.status_code == 403

    allowed = api_client.post(
        "/api/chat",
        json={
            "message": "hi",
            "session_id": conv["threadId"],
            "context": {"userId": a["id"], "conversationId": conv["id"]},
        },
    )
    assert allowed.status_code == 200
    assert allowed.json()["conversationId"] == conv["id"]
    assert "executionTrace" in allowed.json()
