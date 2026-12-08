"""Process-local per-thread_id locks for serializing one conversation turn."""

from __future__ import annotations

from threading import Lock
from typing import Dict

_META = Lock()
_LOCKS: Dict[str, Lock] = {}


def lock_for(thread_id: str) -> Lock:
    key = (thread_id or "").strip() or "anonymous"
    with _META:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = Lock()
            _LOCKS[key] = lock
        return lock
