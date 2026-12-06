"""Scrape the first Google Flights search page for reference prices + deep link.

Does not call the protobuf / travel RPC API — only downloads the public search URL.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from urllib.parse import urlencode

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)
DEFAULT_CONSENT_COOKIES = {
    "CONSENT": "YES+",
    "SOCS": "CAESHAgBEhJnd3NfMjAyMzA4MTAtMF9SQzIaAmVuIAEaBgiA_LyaBg",
}

_CURRENCY_AMOUNT_RE = re.compile(
    r"(?:(?P<sym>US\$|S\$|\$|€|£|¥|￥)|(?P<code>USD|SGD|EUR|GBP|CNY|JPY|HKD|AUD)\s*)"
    r"(?P<amount>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)",
    re.I,
)
_JSON_PRICE_RE = re.compile(
    r'"(?:price|formattedPrice|displayPrice|bestPrice)"\s*:\s*"?(?P<raw>[^",}]{1,24})"?',
    re.I,
)
_BARE_MONEY_RE = re.compile(r"\b(?P<code>USD|SGD|EUR|GBP|CNY|JPY|HKD|AUD)\s*(?P<amount>\d{2,6})\b", re.I)


def google_flights_search_url(
    *,
    from_airport: str,
    to_airport: str,
    departure_date: str | None,
    return_date: str | None = None,
    passengers: int = 1,
    seat: str = "economy",
    currency: str = "SGD",
) -> str:
    """Build a dated Google Flights search URL (public page, not RPC)."""
    from smartflight.agent.filter_flights import google_flights_explore_url

    return google_flights_explore_url(
        from_airport=from_airport,
        to_airport=to_airport,
        departure_date=departure_date,
        return_date=return_date,
        passengers=passengers,
        seat=seat,
        currency=currency,
    )


def fetch_google_flights_page(
    *,
    from_airport: str,
    to_airport: str,
    departure_date: str | None,
    return_date: str | None = None,
    passengers: int = 1,
    seat: str = "economy",
    currency: str = "SGD",
    limit: int = 8,
) -> dict:
    """Download the first search page and extract reference fares."""
    retrieved_at = datetime.now(timezone.utc).isoformat()
    search_url = google_flights_search_url(
        from_airport=from_airport,
        to_airport=to_airport,
        departure_date=departure_date,
        return_date=return_date,
        passengers=passengers,
        seat=seat,
        currency=currency,
    )
    html = ""
    try:
        html = _download_html(search_url)
    except Exception:
        logger.warning("Google Flights page download failed", exc_info=True)
    prices = _parse_reference_prices(html, preferred_currency=currency) if html else []
    return {
        "retrieved_at": retrieved_at,
        "search_url": search_url,
        "prices": prices[:limit],
        "html_bytes": len(html or ""),
    }


def _download_html(url: str) -> str:
    try:
        from primp import Client

        client = Client(cookie_store=True, impersonate="chrome_124", follow_redirects=True, timeout=25)
        for name, value in DEFAULT_CONSENT_COOKIES.items():
            try:
                client.set_cookie(name, value, "https://www.google.com")
            except Exception:
                pass
        response = client.get(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"})
        text = getattr(response, "text", None) or str(response)
        if text and len(text) > 500:
            return text
    except Exception:
        logger.info("primp Google Flights download unavailable; trying httpx", exc_info=True)

    import httpx

    with httpx.Client(
        timeout=20.0,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        cookies=DEFAULT_CONSENT_COOKIES,
    ) as client:
        response = client.get(url)
        response.raise_for_status()
        return response.text


def _parse_reference_prices(html: str, *, preferred_currency: str = "SGD") -> list[dict]:
    found: list[dict] = []
    seen: set[tuple[str, float]] = set()

    def add(amount: float, currency: str | None, raw: str) -> None:
        currency = (currency or preferred_currency or "USD").upper()
        if amount < 15 or amount > 20000:
            return
        key = (currency, round(amount, 2))
        if key in seen:
            return
        seen.add(key)
        found.append(
            {
                "price": round(amount, 2),
                "currency": currency,
                "raw": raw[:40],
            }
        )

    for match in _CURRENCY_AMOUNT_RE.finditer(html[:800_000]):
        amount = _to_float(match.group("amount"))
        if amount is None:
            continue
        sym = match.group("sym") or ""
        code = match.group("code")
        currency = code or _symbol_to_currency(sym) or preferred_currency
        add(amount, currency, match.group(0))

    for match in _JSON_PRICE_RE.finditer(html[:800_000]):
        raw = match.group("raw")
        amount = _to_float(raw)
        if amount is None:
            continue
        code_match = re.search(r"(USD|SGD|EUR|GBP|CNY|JPY|HKD|AUD)", raw, re.I)
        add(amount, code_match.group(1) if code_match else preferred_currency, raw)

    for match in _BARE_MONEY_RE.finditer(html[:800_000]):
        amount = _to_float(match.group("amount"))
        if amount is None:
            continue
        add(amount, match.group("code"), match.group(0))

    # Prefer the preferred currency, then ascending price.
    preferred = preferred_currency.upper()
    found.sort(key=lambda row: (0 if row["currency"] == preferred else 1, row["price"]))
    return found


def _symbol_to_currency(symbol: str) -> str | None:
    mapping = {
        "US$": "USD",
        "$": "USD",
        "S$": "SGD",
        "€": "EUR",
        "£": "GBP",
        "¥": "JPY",
        "￥": "CNY",
    }
    return mapping.get(symbol)


def _to_float(value: str | None) -> float | None:
    if not value:
        return None
    cleaned = re.sub(r"[^\d.]", "", value.replace(",", ""))
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def q_fallback_url(
    *,
    from_airport: str,
    to_airport: str,
    departure_date: str | None,
    return_date: str | None,
    currency: str = "SGD",
) -> str:
    if return_date:
        text = (
            f"Flights from {from_airport} to {to_airport} "
            f"on {departure_date or ''} returning {return_date}"
        )
    else:
        text = f"Flights from {from_airport} to {to_airport} on {departure_date or ''}"
    return "https://www.google.com/travel/flights?" + urlencode(
        {"q": text.strip(), "hl": "en", "curr": currency}
    )
