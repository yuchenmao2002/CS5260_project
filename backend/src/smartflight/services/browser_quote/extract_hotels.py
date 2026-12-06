"""DOM/visible-text hotel quote extraction — entity-bound prices only."""

from __future__ import annotations

import re

from playwright.async_api import Page

from smartflight.services.browser_quote.models import HotelQuote

_PRICE_LINE_RE = re.compile(
    r"^(?:€|£|¥|￥|US\$|S\$|A\$|HK\$|CN¥)\s*([\d,]+(?:\.\d+)?)$"
    r"|^(?:CNY|USD|SGD|EUR|GBP|JPY|HKD)\s*([\d,]+(?:\.\d+)?)$"
    r"|^([\d,]+(?:\.\d+)?)\s*(?:€|£|CNY|USD|SGD)$",
    re.I,
)
_CURRENCY_FROM_LINE = re.compile(
    r"(€|£|¥|￥|US\$|S\$|A\$|HK\$|CN¥|CNY|USD|SGD|EUR|GBP|JPY|HKD)",
    re.I,
)
_STAR_RE = re.compile(r"(\d(?:\.\d)?)\s*[-–]?\s*star", re.I)
_RATING_RE = re.compile(r"^(\d(?:\.\d)?)\s*/\s*5$")
_PLATFORM_RE = re.compile(
    r"^(Booking\.com|Agoda|Trip\.com|Hotels\.com|Expedia|Kayak|MakeMyTrip)$",
    re.I,
)
_FILTER_OR_UI = re.compile(
    r"^(?:\d+|filters?|all filters|sort by|results?|map|price|under\b|when to visit|"
    r"what you.?ll pay|sponsored|explore|flights|hotels|vacation rentals|sign in|"
    r"view prices|view details|great deal|deal|next weekend|change dates|"
    r"set your dates|prices shown|amenities for|property type|offers|guest rating|"
    r"hotel class|amenities|brands|eco-certified|pool|spa|where to stay|"
    r"4\+ rating|4- or 5-star|free cancellation|free wi-?fi|free parking|"
    r"free breakfast|skip to main|accessibility|loading)\b",
    re.I,
)
_NAME_OK = re.compile(r"[\u4e00-\u9fffA-Za-z]")


async def wait_for_hotel_results(page: Page, *, timeout_ms: int = 45000) -> bool:
    try:
        await page.wait_for_function(
            """() => {
              const t = document.body ? document.body.innerText : '';
              if (/unusual traffic|captcha/i.test(t)) return true;
              // Real cards usually include an OTA brand near a price.
              return /(Booking\\.com|Agoda|Trip\\.com)[\\s\\S]{0,80}(?:€|£|¥|CN¥|US\\$)/i.test(t)
                || /(?:€|£|¥|CN¥|US\\$)\\s*[\\d,]+[\\s\\S]{0,80}(Booking\\.com|Agoda|Trip\\.com)/i.test(t);
            }""",
            timeout=timeout_ms,
        )
        return True
    except Exception:
        return False


async def extract_hotel_quotes(
    page: Page,
    *,
    check_in: str | None,
    check_out: str | None,
    adults: int,
    rooms: int = 1,
    limit: int = 8,
) -> tuple[list[HotelQuote], str]:
    visible = await page.inner_text("body")
    quotes = _parse_visible_hotel_cards(
        visible,
        check_in=check_in,
        check_out=check_out,
        adults=adults,
        rooms=rooms,
        limit=limit,
    )
    return quotes, visible[:2500]


def _parse_visible_hotel_cards(
    visible: str,
    *,
    check_in: str | None,
    check_out: str | None,
    adults: int,
    rooms: int,
    limit: int,
) -> list[HotelQuote]:
    lines = [ln.strip() for ln in (visible or "").splitlines() if ln.strip()]
    quotes: list[HotelQuote] = []
    used: set[str] = set()
    i = 0
    while i < len(lines) and len(quotes) < limit:
        name = lines[i]
        if not _looks_like_hotel_name(name):
            i += 1
            continue
        window = lines[i : i + 10]
        price_idx = None
        price = None
        currency = None
        for j, ln in enumerate(window[1:], start=1):
            parsed = _parse_price_line(ln)
            if parsed:
                price, currency = parsed
                price_idx = j
                break
        if price is None or currency is None or price_idx is None:
            i += 1
            continue

        # Only inspect lines belonging to this card (around the price), not the next hotel.
        end = price_idx + 1
        while end < len(window):
            cand = window[end]
            if _looks_like_hotel_name(cand) and end > price_idx:
                break
            if _PRICE_LINE_RE.match(cand) and end > price_idx:
                break
            end += 1
            if end >= price_idx + 8:
                break
        rest = window[1:end]
        platform = None
        guest = None
        stars = None
        for ln in rest:
            if platform is None and _PLATFORM_RE.match(ln.strip()):
                platform = ln.strip()
            mr = _RATING_RE.match(ln.strip())
            if mr and guest is None:
                try:
                    guest = float(mr.group(1))
                except ValueError:
                    pass
            ms = _STAR_RE.search(ln)
            if ms and stars is None:
                try:
                    stars = float(ms.group(1))
                except ValueError:
                    pass

        # Require OTA brand or guest rating or explicit star class — avoids filter chips.
        if platform is None and guest is None and stars is None:
            i += 1
            continue

        key = name.lower()
        if key in used:
            i += 1
            continue
        used.add(key)

        price_unit = None
        tax_included = None
        blob = "\n".join(window)
        low = blob.lower()
        if "per night" in low or "/night" in low or "每晚" in blob:
            price_unit = "per_night"
        elif re.search(r"\btotal\b", low) and "night" not in low:
            price_unit = "stay_total"
        if "taxes included" in low or "incl. tax" in low:
            tax_included = True
        elif "excl" in low and "tax" in low:
            tax_included = False

        quotes.append(
            HotelQuote(
                name=name[:160],
                entity_id=None,
                stars=stars,
                guest_rating=guest,
                area=None,
                price=price,
                currency=currency,
                price_unit=price_unit,
                tax_included=tax_included,
                check_in=check_in,
                check_out=check_out,
                adults=adults,
                rooms=rooms,
                offer_platform=platform,
                detail_url=None,
                evidence={
                    "snippet": blob[:320],
                    "price_text": window[price_idx],
                },
            )
        )
        i += max(price_idx, 2)
    return quotes


def _looks_like_hotel_name(name: str) -> bool:
    if not name or len(name) < 3 or len(name) > 120:
        return False
    if not _NAME_OK.search(name):
        return False
    if _FILTER_OR_UI.match(name):
        return False
    if _PRICE_LINE_RE.match(name):
        return False
    if _PLATFORM_RE.match(name):
        return False
    if _RATING_RE.match(name):
        return False
    if _STAR_RE.search(name) and len(name) < 24:
        return False
    if name.startswith("Under ") or name.startswith("(") or name.startswith("·"):
        return False
    return True


def _parse_price_line(line: str) -> tuple[float, str] | None:
    m = _PRICE_LINE_RE.match(line.strip())
    if not m:
        return None
    raw = m.group(1) or m.group(2) or m.group(3)
    try:
        price = float(raw.replace(",", ""))
    except ValueError:
        return None
    if price <= 0 or price > 500_000:
        return None
    cur_m = _CURRENCY_FROM_LINE.search(line)
    if not cur_m:
        return None
    token = cur_m.group(1)
    currency = _map_currency(token, line)
    if not currency:
        return None
    return price, currency


def _map_currency(token: str, line: str) -> str | None:
    t = token.upper()
    table = {
        "€": "EUR",
        "£": "GBP",
        "US$": "USD",
        "S$": "SGD",
        "A$": "AUD",
        "HK$": "HKD",
        "CN¥": "CNY",
        "CNY": "CNY",
        "USD": "USD",
        "SGD": "SGD",
        "EUR": "EUR",
        "GBP": "GBP",
        "JPY": "JPY",
        "HKD": "HKD",
    }
    if token in table:
        return table[token]
    if t in table:
        return table[t]
    if token in {"¥", "￥"}:
        if "CNY" in line.upper() or "CN¥" in line:
            return "CNY"
        if "JPY" in line.upper():
            return "JPY"
        return None
    return None
