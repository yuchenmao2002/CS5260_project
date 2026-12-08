"""Lightweight SQLite store for profiles, conversations, and trace events.

Application-layer isolation only — not production account authentication.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Iterator

from smartflight.config import settings
from smartflight.services.preferences import normalize_profile_preferences

logger = logging.getLogger(__name__)

_LOCK = Lock()
_CONN: sqlite3.Connection | None = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id TEXT PRIMARY KEY,
    nickname TEXT NOT NULL,
    preferences_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_profiles_nickname_ci
    ON profiles (lower(trim(nickname)));

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    thread_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    archived_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_conversations_profile
    ON conversations(profile_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    conversation_id TEXT,
    turn_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    duration_ms REAL,
    status TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS ix_trace_turn ON trace_events(turn_id, id);
CREATE INDEX IF NOT EXISTS ix_trace_conversation ON trace_events(conversation_id, id);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _data_dir() -> Path:
    override = getattr(settings, "DATA_DIR", None)
    if override:
        return Path(override)
    return Path(settings.PROJECT_ROOT) / "backend" / "data"


def app_db_path() -> Path:
    override = getattr(settings, "APP_DB_PATH", None)
    if override:
        return Path(override)
    return _data_dir() / "app.sqlite"


def checkpoint_db_path() -> Path:
    override = getattr(settings, "CHECKPOINT_DB_PATH", None)
    if override:
        return Path(override)
    return _data_dir() / "checkpoints.sqlite"


def connect_app_db(path: Path | None = None) -> sqlite3.Connection:
    db = path or app_db_path()
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_app_store(conn: sqlite3.Connection | None = None) -> sqlite3.Connection:
    global _CONN
    with _LOCK:
        if conn is None:
            if _CONN is not None:
                return _CONN
            _CONN = connect_app_db()
            target = _CONN
        else:
            target = conn
        target.executescript(_SCHEMA)
        target.commit()
        return target


def close_app_store() -> None:
    global _CONN
    with _LOCK:
        if _CONN is not None:
            try:
                _CONN.close()
            finally:
                _CONN = None


@contextmanager
def app_cursor() -> Iterator[sqlite3.Cursor]:
    conn = init_app_store()
    with _LOCK:
        cur = conn.cursor()
        try:
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def get_meta(key: str) -> str | None:
    with app_cursor() as cur:
        row = cur.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return None if row is None else str(row["value"])


def set_meta(key: str, value: str) -> None:
    with app_cursor() as cur:
        cur.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def _prefs_json(preferences: dict | None) -> str:
    normalized = normalize_profile_preferences(preferences or {})
    return json.dumps(normalized, ensure_ascii=False)


def _row_profile(row: sqlite3.Row) -> dict:
    prefs = {}
    try:
        prefs = json.loads(row["preferences_json"] or "{}")
    except json.JSONDecodeError:
        prefs = {}
    return {
        "id": row["id"],
        "nickname": row["nickname"],
        "preferences": prefs if isinstance(prefs, dict) else {},
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def list_profiles() -> list[dict]:
    with app_cursor() as cur:
        rows = cur.execute("SELECT * FROM profiles ORDER BY created_at ASC").fetchall()
    return [_row_profile(row) for row in rows]


def get_profile(profile_id: str) -> dict | None:
    with app_cursor() as cur:
        row = cur.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
    return None if row is None else _row_profile(row)


def _reject_invalid_budget(raw_preferences: dict | None) -> None:
    """Reject 0 / negative / non-integer budgets before normalize drops them."""
    if not isinstance(raw_preferences, dict):
        return
    for key in ("hotelBudgetPerNight", "hotel_budget_per_night"):
        if key not in raw_preferences:
            continue
        value = raw_preferences[key]
        if value in (None, ""):
            return
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("预算须为正整数元，或留空表示不限") from exc
        if number != int(number) or int(number) <= 0:
            raise ValueError("预算须为正整数元，或留空表示不限")
        return


def create_profile(nickname: str, preferences: dict | None = None, profile_id: str | None = None) -> dict:
    trimmed = (nickname or "").strip()
    if not trimmed:
        raise ValueError("昵称不能为空")
    _reject_invalid_budget(preferences)
    prefs = normalize_profile_preferences(preferences or {})
    budget = prefs.get("hotel_budget_per_night")
    if budget is not None:
        try:
            if int(budget) != float(budget) or int(budget) <= 0:
                raise ValueError("预算须为正整数元，或留空表示不限")
        except (TypeError, ValueError) as exc:
            raise ValueError("预算须为正整数元，或留空表示不限") from exc
    pid = profile_id or f"user-{uuid.uuid4().hex[:12]}"
    now = _now()
    with app_cursor() as cur:
        existing = cur.execute(
            "SELECT id FROM profiles WHERE lower(trim(nickname)) = lower(?)",
            (trimmed,),
        ).fetchone()
        if existing:
            raise ValueError("昵称已存在")
        cur.execute(
            "INSERT INTO profiles(id, nickname, preferences_json, created_at, updated_at) VALUES(?,?,?,?,?)",
            (pid, trimmed, json.dumps(prefs, ensure_ascii=False), now, now),
        )
    return get_profile(pid) or {"id": pid, "nickname": trimmed, "preferences": prefs, "createdAt": now, "updatedAt": now}


def update_profile(profile_id: str, patch: dict) -> dict | None:
    current = get_profile(profile_id)
    if current is None:
        return None
    nickname = current["nickname"]
    if "nickname" in patch and patch["nickname"] is not None:
        nickname = str(patch["nickname"]).strip()
        if not nickname:
            raise ValueError("昵称不能为空")
    prefs = dict(current.get("preferences") or {})
    if "preferences" in patch and isinstance(patch["preferences"], dict):
        incoming = patch["preferences"]
        _reject_invalid_budget(incoming)
        # None / empty means clear that long-term preference (unlimited / unset).
        clearable = {
            "hotelBudgetPerNight": "hotel_budget_per_night",
            "hotel_budget_per_night": "hotel_budget_per_night",
            "hotelStars": "hotel_min_stars",
            "hotel_min_stars": "hotel_min_stars",
            "homeCity": "home_city",
            "home_city": "home_city",
            "interests": "interests",
            "pace": "pace",
        }
        for src, dest in clearable.items():
            if src in incoming and incoming[src] in (None, ""):
                prefs.pop(dest, None)
        merged = {**prefs, **{k: v for k, v in incoming.items() if v not in (None, "")}}
        prefs = normalize_profile_preferences(merged)
        budget = prefs.get("hotel_budget_per_night")
        if budget is not None:
            try:
                if int(budget) != float(budget) or int(budget) <= 0:
                    raise ValueError("预算须为正整数元，或留空表示不限")
            except (TypeError, ValueError) as exc:
                raise ValueError("预算须为正整数元，或留空表示不限") from exc
    now = _now()
    with app_cursor() as cur:
        clash = cur.execute(
            "SELECT id FROM profiles WHERE lower(trim(nickname)) = lower(?) AND id != ?",
            (nickname, profile_id),
        ).fetchone()
        if clash:
            raise ValueError("昵称已存在")
        cur.execute(
            "UPDATE profiles SET nickname = ?, preferences_json = ?, updated_at = ? WHERE id = ?",
            (nickname, json.dumps(prefs, ensure_ascii=False), now, profile_id),
        )
    return get_profile(profile_id)


def delete_profile(profile_id: str, *, archive_conversations: bool = True) -> bool:
    now = _now()
    with app_cursor() as cur:
        row = cur.execute("SELECT id FROM profiles WHERE id = ?", (profile_id,)).fetchone()
        if row is None:
            return False
        if archive_conversations:
            cur.execute(
                "UPDATE conversations SET archived_at = COALESCE(archived_at, ?) WHERE profile_id = ?",
                (now, profile_id),
            )
        cur.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
    return True


def import_profiles(profiles: list[dict]) -> dict:
    """Idempotent import. Skips ids/nicknames that already exist. Does not overwrite."""
    created = 0
    skipped = 0
    errors: list[str] = []
    for item in profiles:
        if not isinstance(item, dict):
            skipped += 1
            continue
        pid = str(item.get("id") or "").strip() or None
        nickname = str(item.get("nickname") or "").strip()
        if not nickname:
            skipped += 1
            continue
        if pid and get_profile(pid):
            skipped += 1
            continue
        try:
            create_profile(nickname, item.get("preferences") or {}, profile_id=pid)
            created += 1
        except ValueError as exc:
            skipped += 1
            errors.append(f"{nickname}: {exc}")
    return {"created": created, "skipped": skipped, "errors": errors}


def _row_conversation(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "profileId": row["profile_id"],
        "threadId": row["thread_id"],
        "title": row["title"] or "",
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
        "archivedAt": row["archived_at"],
    }


def list_conversations(profile_id: str | None = None, *, include_archived: bool = False) -> list[dict]:
    clauses = []
    params: list[Any] = []
    if profile_id:
        clauses.append("profile_id = ?")
        params.append(profile_id)
    if not include_archived:
        clauses.append("archived_at IS NULL")
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with app_cursor() as cur:
        rows = cur.execute(
            f"SELECT * FROM conversations{where} ORDER BY updated_at DESC",
            params,
        ).fetchall()
    return [_row_conversation(row) for row in rows]


def get_conversation(conversation_id: str) -> dict | None:
    with app_cursor() as cur:
        row = cur.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    return None if row is None else _row_conversation(row)


def get_conversation_by_thread(thread_id: str) -> dict | None:
    with app_cursor() as cur:
        row = cur.execute("SELECT * FROM conversations WHERE thread_id = ?", (thread_id,)).fetchone()
    return None if row is None else _row_conversation(row)


def create_conversation(profile_id: str, *, title: str = "", thread_id: str | None = None, conversation_id: str | None = None) -> dict:
    # Guest may have no profiles row; application-layer isolation only.
    if profile_id != "guest" and not get_profile(profile_id):
        raise ValueError("档案不存在")
    cid = conversation_id or f"conv-{uuid.uuid4().hex[:12]}"
    tid = thread_id or f"thread-{uuid.uuid4().hex[:12]}"
    now = _now()
    with app_cursor() as cur:
        cur.execute(
            "INSERT INTO conversations(id, profile_id, thread_id, title, created_at, updated_at, archived_at) VALUES(?,?,?,?,?,?,NULL)",
            (cid, profile_id, tid, (title or "")[:80], now, now),
        )
    return get_conversation(cid) or {
        "id": cid,
        "profileId": profile_id,
        "threadId": tid,
        "title": (title or "")[:80],
        "createdAt": now,
        "updatedAt": now,
        "archivedAt": None,
    }


def touch_conversation(conversation_id: str, *, title: str | None = None) -> dict | None:
    current = get_conversation(conversation_id)
    if current is None:
        return None
    now = _now()
    next_title = current["title"]
    if title is not None and not next_title:
        next_title = title[:80]
    with app_cursor() as cur:
        cur.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (next_title, now, conversation_id),
        )
    return get_conversation(conversation_id)


def update_conversation(conversation_id: str, *, title: str | None = None, archived: bool | None = None) -> dict | None:
    current = get_conversation(conversation_id)
    if current is None:
        return None
    now = _now()
    next_title = current["title"] if title is None else title[:80]
    archived_at = current["archivedAt"]
    if archived is True:
        archived_at = archived_at or now
    elif archived is False:
        archived_at = None
    with app_cursor() as cur:
        cur.execute(
            "UPDATE conversations SET title = ?, updated_at = ?, archived_at = ? WHERE id = ?",
            (next_title, now, archived_at, conversation_id),
        )
    return get_conversation(conversation_id)


def delete_conversation(conversation_id: str) -> dict | None:
    current = get_conversation(conversation_id)
    if current is None:
        return None
    with app_cursor() as cur:
        cur.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        cur.execute("DELETE FROM trace_events WHERE conversation_id = ?", (conversation_id,))
    return current


def insert_trace_events(events: list[dict]) -> None:
    if not events:
        return
    try:
        with app_cursor() as cur:
            cur.executemany(
                """
                INSERT INTO trace_events(
                    trace_id, conversation_id, turn_id, event_type, timestamp, duration_ms, status, payload_json
                ) VALUES(?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        str(event.get("trace_id") or ""),
                        event.get("conversation_id"),
                        str(event.get("turn_id") or ""),
                        str(event.get("event_type") or ""),
                        str(event.get("timestamp") or _now()),
                        event.get("duration_ms"),
                        event.get("status"),
                        json.dumps(
                            {k: v for k, v in event.items() if k not in {
                                "trace_id", "conversation_id", "turn_id", "event_type", "timestamp", "duration_ms", "status"
                            }},
                            ensure_ascii=False,
                            default=str,
                        )[:8000],
                    )
                    for event in events
                    if isinstance(event, dict)
                ],
            )
    except Exception:
        logger.exception("Trace persistence failed")


def list_trace_events(*, conversation_id: str | None = None, turn_id: str | None = None, limit: int = 200) -> list[dict]:
    clauses = []
    params: list[Any] = []
    if conversation_id:
        clauses.append("conversation_id = ?")
        params.append(conversation_id)
    if turn_id:
        clauses.append("turn_id = ?")
        params.append(turn_id)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(max(1, min(int(limit), 1000)))
    with app_cursor() as cur:
        rows = cur.execute(
            f"SELECT * FROM trace_events{where} ORDER BY id ASC LIMIT ?",
            params,
        ).fetchall()
    out = []
    for row in rows:
        payload = {}
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except json.JSONDecodeError:
            payload = {}
        item = {
            "trace_id": row["trace_id"],
            "conversation_id": row["conversation_id"],
            "turn_id": row["turn_id"],
            "event_type": row["event_type"],
            "timestamp": row["timestamp"],
            "duration_ms": row["duration_ms"],
            "status": row["status"],
        }
        if isinstance(payload, dict):
            item.update(payload)
        out.append(item)
    return out
