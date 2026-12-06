"""Visible server-side retries for live lookups (acceptance T63–T65)."""

from __future__ import annotations

import logging
from time import sleep
from typing import Callable, TypeVar

from smartflight.services.progress import emit_progress

logger = logging.getLogger(__name__)

T = TypeVar("T")


def run_with_visible_retries(
    fn: Callable[[], T],
    *,
    progress_id: str | None,
    stage: str,
    label: str,
    max_retries: int = 3,
    delay: float = 1.0,
) -> tuple[T | None, Exception | None, int]:
    """Run ``fn`` up to ``max_retries`` times. Emits progress for each attempt.

    Returns (result, error, attempts_used). On success error is None.
    Parameter errors / empty matches should not call this helper.
    """
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        emit_progress(
            progress_id,
            stage,
            f"{label}：自动重试 {attempt}/{max_retries}…",
        )
        try:
            return fn(), None, attempt
        except Exception as exc:  # noqa: BLE001 — surface to caller for user-facing ask
            last_error = exc
            logger.warning(
                "%s failed on attempt %s/%s: %s",
                label,
                attempt,
                max_retries,
                exc,
            )
            if attempt < max_retries:
                sleep(delay * attempt)
    emit_progress(
        progress_id,
        stage,
        f"{label}：已重试 {max_retries} 次仍失败。",
    )
    return None, last_error, max_retries


def retry_offer_zh(kind: str) -> str:
    mapping = {
        "flights": "航班查询暂时无法确认有票（接口异常，不是“无匹配”）。是否按原航线、日期和人数再查一轮？回复「好的，按原条件重试」或「不用重试了」。",
        "hotels": "酒店实时报价暂时不可用。是否保留原城市、日期和预算再查一轮？回复「好的，按原条件重试」或「不用重试了」。",
        "attractions": "附近普通景点查询失败。官方名录若已返回会保留。是否只重试附近景点？回复「只重试附近景点」或「不用重试了」。",
    }
    return mapping.get(kind, "查询暂时失败。是否按原条件重试？")
