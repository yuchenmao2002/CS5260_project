"""Verified live quote persistence (SQLite). No LLM / fixture / preset prices."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from smartflight.config import settings

logger = logging.getLogger(__name__)

_LOCK = Lock()


def _db_path() -> Path:
    override = getattr(settings, "QUOTE_DB_PATH", None)
    if override:
        return Path(override)
    return settings.PROJECT_ROOT / "backend" / ".cache" / "verified_quotes.sqlite3"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS flight_quotes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    query_json TEXT NOT NULL,
    travel_date TEXT,
    return_date TEXT,
    origin TEXT NOT NULL,
    destination TEXT NOT NULL,
    trip_type TEXT NOT NULL,
    seat_class TEXT,
    passengers INTEGER,
    price REAL NOT NULL,
    currency TEXT NOT NULL,
    price_basis TEXT NOT NULL,
    entity_id TEXT,
    evidence_json TEXT NOT NULL,
    is_test INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS hotel_quotes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    query_json TEXT NOT NULL,
    check_in TEXT,
    check_out TEXT,
    destination TEXT NOT NULL,
    hotel_name TEXT NOT NULL,
    entity_id TEXT,
    stars REAL,
    price_per_night REAL NOT NULL,
    currency TEXT NOT NULL,
    price_basis TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    is_test INTEGER NOT NULL DEFAULT 0
);
"""


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> Path:
    with _LOCK:
        conn = _connect()
        try:
            conn.executescript(_SCHEMA)
            conn.commit()
        finally:
            conn.close()
    return _db_path()


def save_flight_quote(
    *,
    source: str,
    query: dict,
    origin: str,
    destination: str,
    trip_type: str,
    price: float,
    currency: str,
    price_basis: str,
    evidence: dict,
    travel_date: str | None = None,
    return_date: str | None = None,
    seat_class: str | None = None,
    passengers: int | None = None,
    entity_id: str | None = None,
    is_test: bool = False,
) -> int | None:
    """Persist a validated flight quote. Returns row id or None if rejected."""
    if is_test:
        return None
    if price is None or price <= 0 or not currency or not origin or not destination:
        return None
    if not evidence:
        return None
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _LOCK:
        conn = _connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO flight_quotes (
                    source, collected_at, query_json, travel_date, return_date,
                    origin, destination, trip_type, seat_class, passengers,
                    price, currency, price_basis, entity_id, evidence_json, is_test
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    source,
                    now,
                    json.dumps(query, ensure_ascii=False, default=str),
                    travel_date,
                    return_date,
                    origin.upper(),
                    destination.upper(),
                    trip_type,
                    seat_class,
                    passengers,
                    float(price),
                    str(currency).upper(),
                    price_basis,
                    entity_id,
                    json.dumps(evidence, ensure_ascii=False, default=str),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)
        except Exception:
            logger.warning("Failed to save flight quote", exc_info=True)
            return None
        finally:
            conn.close()


def save_hotel_quote(
    *,
    source: str,
    query: dict,
    destination: str,
    hotel_name: str,
    price_per_night: float,
    currency: str,
    price_basis: str,
    evidence: dict,
    check_in: str | None = None,
    check_out: str | None = None,
    stars: float | None = None,
    entity_id: str | None = None,
    is_test: bool = False,
) -> int | None:
    """Persist hotel quote. `price_per_night` stores the listed card rate amount.

    When `price_basis` is not explicitly per_night, evidence must record the unit.
    """
    if is_test:
        return None
    if (
        price_per_night is None
        or price_per_night <= 0
        or not currency
        or not destination
        or not hotel_name
        or hotel_name.lower() in {"unknown", "unnamed", "hotel"}
    ):
        return None
    if not evidence:
        return None
    if not price_basis:
        return None
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _LOCK:
        conn = _connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO hotel_quotes (
                    source, collected_at, query_json, check_in, check_out,
                    destination, hotel_name, entity_id, stars,
                    price_per_night, currency, price_basis, evidence_json, is_test
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    source,
                    now,
                    json.dumps(query, ensure_ascii=False, default=str),
                    check_in,
                    check_out,
                    destination,
                    hotel_name,
                    entity_id,
                    stars,
                    float(price_per_night),
                    str(currency).upper(),
                    price_basis,
                    json.dumps(evidence, ensure_ascii=False, default=str),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)
        except Exception:
            logger.warning("Failed to save hotel quote", exc_info=True)
            return None
        finally:
            conn.close()


def find_flight_history(
    *,
    origin: str,
    destination: str,
    trip_type: str,
    seat_class: str | None = None,
    currency: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    init_db()
    with _LOCK:
        conn = _connect()
        try:
            sql = """
                SELECT * FROM flight_quotes
                WHERE origin = ? AND destination = ? AND trip_type = ? AND is_test = 0
            """
            params: list[Any] = [origin.upper(), destination.upper(), trip_type]
            if seat_class:
                sql += " AND (seat_class IS NULL OR seat_class = ?)"
                params.append(seat_class)
            if currency:
                sql += " AND currency = ?"
                params.append(currency.upper())
            sql += " ORDER BY collected_at DESC LIMIT ?"
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def find_hotel_history(
    *,
    destination: str,
    stars: float | None = None,
    currency: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    init_db()
    dest_key = (destination or "").strip().lower()
    with _LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM hotel_quotes
                WHERE is_test = 0 AND lower(destination) LIKE ?
                ORDER BY collected_at DESC LIMIT ?
                """,
                (f"%{dest_key}%", limit * 3),
            ).fetchall()
            out = []
            for row in rows:
                item = dict(row)
                if currency and str(item.get("currency") or "").upper() != currency.upper():
                    continue
                if stars is not None and item.get("stars") is not None:
                    if abs(float(item["stars"]) - float(stars)) > 0.6:
                        continue
                out.append(item)
                if len(out) >= limit:
                    break
            return out
        finally:
            conn.close()


def summarize_prices(samples: list[float]) -> dict[str, float | int] | None:
    """Aggregate comparable prices. Single sample → point, not invented band."""
    vals = sorted(float(v) for v in samples if v is not None and float(v) > 0)
    if not vals:
        return None
    if len(vals) == 1:
        return {"count": 1, "low": vals[0], "high": vals[0], "median": vals[0]}
    mid = vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2
    return {"count": len(vals), "low": vals[0], "high": vals[-1], "median": mid}


def count_quotes() -> dict[str, int]:
    init_db()
    with _LOCK:
        conn = _connect()
        try:
            f = conn.execute("SELECT COUNT(*) FROM flight_quotes WHERE is_test = 0").fetchone()[0]
            h = conn.execute("SELECT COUNT(*) FROM hotel_quotes WHERE is_test = 0").fetchone()[0]
            return {"flights": int(f), "hotels": int(h)}
        finally:
            conn.close()
