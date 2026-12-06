"""Cookie consent handling — prefer reject non-essential; never bypass CAPTCHA."""

from __future__ import annotations

import logging
import re

from playwright.async_api import Page

logger = logging.getLogger(__name__)

# Prefer rejecting non-essential cookies when the UI offers it.
_REJECT_SELECTORS = (
    'button:has-text("Reject all")',
    'button:has-text("Reject All")',
    'button:has-text("Reject non-essential")',
    'button:has-text("Reject nonessential")',
    'button:has-text("Only essential")',
    'button:has-text("Essential only")',
    'button:has-text("必要Cookieのみ")',
    'button:has-text("拒绝所有")',
    'button:has-text("拒绝非必要")',
    'form[action*="consent"] button[aria-label*="Reject" i]',
)

_ACCEPT_SELECTORS = (
    'button:has-text("Accept all")',
    'button:has-text("Accept All")',
    'button:has-text("I agree")',
    'button:has-text("Agree")',
    'button:has-text("接受全部")',
)

_CAPTCHA_HINT = re.compile(
    r"unusual traffic from your computer network|"
    r"our systems have detected unusual traffic|"
    r"\bcaptcha\b|not a robot|are you a robot|verify you.?re human",
    re.I,
)


async def page_looks_restricted(page: Page) -> bool:
    try:
        text = await page.inner_text("body", timeout=3000)
    except Exception:
        return False
    return bool(_CAPTCHA_HINT.search(text or ""))


async def handle_consent(page: Page, *, timeout_ms: int = 3500) -> str:
    """
    Attempt consent UX without solving challenges.
    Returns: rejected_nonessential | accepted_all | none | failed
    """
    if await page_looks_restricted(page):
        return "failed"

    for sel in _REJECT_SELECTORS:
        if await _try_click(page, sel, timeout_ms=timeout_ms):
            logger.info("Consent: rejected non-essential via %s", sel)
            await page.wait_for_timeout(800)
            return "rejected_nonessential"

    for sel in _ACCEPT_SELECTORS:
        if await _try_click(page, sel, timeout_ms=timeout_ms):
            logger.info("Consent: accepted all via %s (reject not offered)", sel)
            await page.wait_for_timeout(800)
            return "accepted_all"

    # Already past consent / no banner.
    return "none"


async def _try_click(page: Page, selector: str, *, timeout_ms: int) -> bool:
    try:
        loc = page.locator(selector).first
        if await loc.count() == 0:
            return False
        if not await loc.is_visible():
            return False
        await loc.click(timeout=timeout_ms)
        return True
    except Exception:
        return False
