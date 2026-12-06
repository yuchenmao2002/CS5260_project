"""Per-source circuit breaker + short-TTL result cache for Browser Quote Service."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from smartflight.config import settings

logger = logging.getLogger(__name__)

SourceName = Literal["google_flights", "google_hotels"]
BreakerState = Literal["closed", "open", "half_open"]

BLOCKING_FAILURES = frozenset({"access_blocked", "access_restricted", "consent_required"})


@dataclass
class SourceHealth:
    state: BreakerState = "closed"
    consecutive_failures: int = 0
    opened_at: float | None = None
    last_failure: str | None = None
    last_success_at: float | None = None


@dataclass
class _CacheEntry:
    expires_at: float
    payload: dict[str, Any]


_LOCK = threading.Lock()
_HEALTH: dict[str, SourceHealth] = {
    "google_flights": SourceHealth(),
    "google_hotels": SourceHealth(),
}
_CACHE: dict[str, _CacheEntry] = {}
_INFLIGHT: dict[str, threading.Event] = {}
_INFLIGHT_RESULT: dict[str, dict[str, Any]] = {}


def _failure_threshold() -> int:
    return max(1, int(getattr(settings, "BROWSER_QUOTE_BREAKER_FAILURES", 2)))


def _cooldown_s() -> float:
    return float(getattr(settings, "BROWSER_QUOTE_BREAKER_COOLDOWN_S", 180.0))


def _cache_ttl_s() -> float:
    return float(getattr(settings, "BROWSER_QUOTE_CACHE_TTL_S", 120.0))


def normalize_failure(failure: str | None) -> str | None:
    if not failure:
        return None
    if failure in {"access_restricted", "access_blocked"}:
        return "access_blocked"
    if failure == "consent":
        return "consent_required"
    return failure


def cache_key(kind: str, params: dict[str, Any]) -> str:
    blob = json.dumps({"kind": kind, **params}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def get_cached(key: str) -> dict[str, Any] | None:
    with _LOCK:
        entry = _CACHE.get(key)
        if not entry:
            return None
        if entry.expires_at < time.time():
            _CACHE.pop(key, None)
            return None
        return dict(entry.payload)


def set_cached(key: str, payload: dict[str, Any]) -> None:
    ttl = _cache_ttl_s()
    if ttl <= 0:
        return
    with _LOCK:
        _CACHE[key] = _CacheEntry(expires_at=time.time() + ttl, payload=dict(payload))


def begin_inflight(key: str) -> bool:
    """Return True if this caller should perform the fetch; False if waiting on another."""
    with _LOCK:
        if key in _INFLIGHT:
            return False
        _INFLIGHT[key] = threading.Event()
        return True


def wait_inflight(key: str, timeout: float = 60.0) -> dict[str, Any] | None:
    event: threading.Event | None
    with _LOCK:
        event = _INFLIGHT.get(key)
    if event is None:
        return get_cached(key)
    event.wait(timeout=timeout)
    with _LOCK:
        return dict(_INFLIGHT_RESULT.get(key) or {}) or get_cached(key)


def complete_inflight(key: str, payload: dict[str, Any] | None) -> None:
    with _LOCK:
        if payload is not None:
            _INFLIGHT_RESULT[key] = dict(payload)
        event = _INFLIGHT.pop(key, None)
        if event is not None:
            event.set()
        _INFLIGHT_RESULT.pop(key, None)


def allow_request(source: SourceName) -> tuple[bool, str | None]:
    """Whether a live call may proceed. Returns (allowed, reason_if_blocked)."""
    with _LOCK:
        health = _HEALTH[source]
        now = time.time()
        if health.state == "closed":
            return True, None
        if health.state == "open":
            opened = health.opened_at or now
            if now - opened >= _cooldown_s():
                health.state = "half_open"
                logger.info("Circuit half-open for %s after cooldown", source)
                return True, None
            return False, f"circuit_open:{health.last_failure or 'unknown'}"
        # half_open: allow one probe
        return True, None


def record_success(source: SourceName) -> None:
    with _LOCK:
        health = _HEALTH[source]
        health.state = "closed"
        health.consecutive_failures = 0
        health.opened_at = None
        health.last_failure = None
        health.last_success_at = time.time()


def record_failure(source: SourceName, failure: str | None) -> None:
    failure = normalize_failure(failure) or "browser_error"
    with _LOCK:
        health = _HEALTH[source]
        health.last_failure = failure
        # Access blocks trip the breaker immediately.
        if failure in BLOCKING_FAILURES:
            health.consecutive_failures = _failure_threshold()
            health.state = "open"
            health.opened_at = time.time()
            logger.warning("Circuit OPEN for %s due to %s", source, failure)
            return
        health.consecutive_failures += 1
        if health.state == "half_open" or health.consecutive_failures >= _failure_threshold():
            health.state = "open"
            health.opened_at = time.time()
            logger.warning(
                "Circuit OPEN for %s after %s failures (%s)",
                source,
                health.consecutive_failures,
                failure,
            )


def snapshot() -> dict[str, Any]:
    with _LOCK:
        return {
            name: {
                "state": h.state,
                "consecutive_failures": h.consecutive_failures,
                "last_failure": h.last_failure,
                "opened_at": h.opened_at,
                "last_success_at": h.last_success_at,
            }
            for name, h in _HEALTH.items()
        }


def reset_for_tests() -> None:
    with _LOCK:
        for name in _HEALTH:
            _HEALTH[name] = SourceHealth()
        _CACHE.clear()
        _INFLIGHT.clear()
        _INFLIGHT_RESULT.clear()
