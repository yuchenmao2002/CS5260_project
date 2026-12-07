"""Injectable clock for deterministic date tests. Does not invent travel quotes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol
from zoneinfo import ZoneInfo


class Clock(Protocol):
    def now(self, tz: ZoneInfo | timezone) -> datetime: ...


class SystemClock:
    def now(self, tz: ZoneInfo | timezone) -> datetime:
        return datetime.now(tz)


class FixedClock:
    """Freeze 'now' for reproducible temporal tests."""

    def __init__(self, instant: datetime):
        if instant.tzinfo is None:
            raise ValueError("FixedClock requires a timezone-aware datetime")
        self._instant = instant

    def now(self, tz: ZoneInfo | timezone) -> datetime:
        return self._instant.astimezone(tz)


_clock: Clock = SystemClock()


def get_clock() -> Clock:
    return _clock


def set_clock(clock: Clock) -> Clock:
    global _clock
    previous = _clock
    _clock = clock
    return previous


def reset_clock() -> None:
    global _clock
    _clock = SystemClock()
