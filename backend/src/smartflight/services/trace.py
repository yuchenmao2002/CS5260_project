"""Lightweight structured execution traces. Observability only — not routing state."""

from __future__ import annotations

import logging
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from smartflight.services import app_store

logger = logging.getLogger(__name__)

_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "password",
    "secret",
    "token",
    "html",
    "raw_html",
    "page_html",
}

_current: ContextVar[dict | None] = ContextVar("smartflight_trace", default=None)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_USAGE_KEYS = {
    "input_tokens",
    "output_tokens",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "tool_call_count",
}


def _sensitive_key(key: str) -> bool:
    low = str(key).lower()
    if low in _USAGE_KEYS:
        return False
    return any(part in low for part in _SENSITIVE_KEYS)


def _scrub(value: Any, *, depth: int = 0) -> Any:
    if depth > 4:
        return "[truncated]"
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if _sensitive_key(str(key)):
                out[key] = "[redacted]"
            else:
                out[key] = _scrub(item, depth=depth + 1)
        return out
    if isinstance(value, list):
        return [_scrub(item, depth=depth + 1) for item in value[:40]]
    if isinstance(value, str) and len(value) > 1200:
        return value[:1200] + "…"
    return value


def start_turn(*, conversation_id: str | None, thread_id: str, turn_id: str | None = None) -> dict:
    bag = {
        "trace_id": f"trace-{uuid.uuid4().hex[:12]}",
        "conversation_id": conversation_id,
        "thread_id": thread_id,
        "turn_id": turn_id or f"turn-{uuid.uuid4().hex[:12]}",
        "started_at": time.perf_counter(),
        "events": [],
        "llm_calls": 0,
        "internal_llm_calls": 0,
        "tool_calls": 0,
        "tool_batches": 0,
    }
    _current.set(bag)
    emit("turn_started", status="running")
    return bag


def current_trace() -> dict | None:
    return _current.get()


def emit(event_type: str, *, status: str | None = None, duration_ms: float | None = None, **payload: Any) -> None:
    bag = _current.get()
    if not bag:
        return
    event = {
        "trace_id": bag["trace_id"],
        "conversation_id": bag.get("conversation_id"),
        "turn_id": bag["turn_id"],
        "event_type": event_type,
        "timestamp": _now(),
        "duration_ms": duration_ms,
        "status": status,
        **_scrub(payload),
    }
    bag["events"].append(event)
    if event_type == "llm_completed":
        if payload.get("scope") == "internal":
            bag["internal_llm_calls"] = int(bag.get("internal_llm_calls") or 0) + 1
        else:
            bag["llm_calls"] = int(bag.get("llm_calls") or 0) + 1
    if event_type == "tool_completed" or event_type == "tool_failed":
        bag["tool_calls"] = int(bag.get("tool_calls") or 0) + 1
    if event_type == "tool_batch_started":
        bag["tool_batches"] = int(bag.get("tool_batches") or 0) + 1


def finish_turn(*, status: str = "success") -> dict | None:
    bag = _current.get()
    if not bag:
        return None
    duration_ms = round((time.perf_counter() - float(bag["started_at"])) * 1000, 1)
    emit(
        "turn_completed" if status != "failed" else "turn_failed",
        status=status,
        duration_ms=duration_ms,
        llm_calls=bag.get("llm_calls"),
        internal_llm_calls=bag.get("internal_llm_calls"),
        tool_calls=bag.get("tool_calls"),
        tool_batches=bag.get("tool_batches"),
    )
    events = list(bag.get("events") or [])
    try:
        app_store.insert_trace_events(events)
    except Exception:
        logger.exception("Failed to persist turn trace")
    summary = {
        "trace_id": bag["trace_id"],
        "turn_id": bag["turn_id"],
        "conversation_id": bag.get("conversation_id"),
        "status": status,
        "duration_ms": duration_ms,
        "llm_calls": bag.get("llm_calls") or 0,
        "internal_llm_calls": bag.get("internal_llm_calls") or 0,
        "tool_calls": bag.get("tool_calls") or 0,
        "tool_batches": bag.get("tool_batches") or 0,
        "events": events,
    }
    _current.set(None)
    return summary


def clear_turn() -> None:
    _current.set(None)
