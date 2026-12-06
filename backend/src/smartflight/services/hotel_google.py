"""Fetch dated Google Hotels listings (name, nightly rate, stars, guest rating)."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from urllib.parse import quote

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

DEFAULT_CONSENT_COOKIES = {
    "CONSENT": "YES+",
    "SOCS": "CAESHAgBEhJnd3NfMjAyMzA4MTAtMF9SQzIaAmVuIAEaBgiA_LyaBg",
}

# Hotel-like objects embedded in Google Travel HTML / JSON blobs.
_NAME_PRICE_RE = re.compile(
    r'"([^"]{3,80})"\s*,\s*(?:null|"[^"]*")\s*,\s*(?:null|\d+)\s*,\s*'
    r'(?:null|\[.*?\])\s*,\s*(?:null|"[^"]*")\s*,\s*'
    r'(?:null|(\d+(?:\.\d+)?))\s*,\s*(?:null|(\d+(?:\.\d+)?))',
    re.S,
)
_PRICE_BLOCK_RE = re.compile(
    r'"([^"\\]{3,100})"[\s\S]{0,400}?"(?:price|rate|displayPrice)"'
    r'[\s\S]{0,120}?(\d{2,6}(?:\.\d{1,2})?)',
    re.I,
)
_STAR_RE = re.compile(r'(\d(?:\.\d)?)\s*[-–]?\s*star', re.I)
_RATING_RE = re.compile(r'(?:rated|rating|score)[^\d]{0,12}(\d(?:\.\d)?)', re.I)
_CURRENCY_RE = re.compile(r'\b(USD|SGD|EUR|GBP|CNY|JPY|HKD|AUD|CAD)\b', re.I)
_HOTEL_LINK_RE = re.compile(
    r'https://www\.google\.com/travel/hotels/entity/[^"\s\\]+',
    re.I,
)


def google_hotels_search_url(
    destination: str,
    check_in: str | None,
    check_out: str | None,
    adults: int,
) -> str:
    dates = ""
    if check_in and check_out:
        dates = f"&dates={check_in},{check_out}"
    return (
        f"https://www.google.com/travel/hotels/{quote(destination)}"
        f"?q={quote('hotels in ' + destination)}{dates}&adults={max(int(adults or 1), 1)}"
        f"&hl=en&gl=us"
    )


def fetch_google_hotels(
    destination: str,
    *,
    check_in: str | None = None,
    check_out: str | None = None,
    adults: int = 1,
    limit: int = 12,
    reference_only: bool = True,
) -> dict:
    """Fetch the Google Hotels search page and parse first-page reference rows."""
    retrieved_at = datetime.now(timezone.utc).isoformat()
    search_url = google_hotels_search_url(destination, check_in, check_out, adults)
    html = _download_html(search_url)
    hotels = _parse_hotels_html(
        html,
        search_url=search_url,
        limit=limit,
        reference_only=reference_only,
    )
    return {
        "retrieved_at": retrieved_at,
        "search_url": search_url,
        "hotels": hotels,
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
        logger.info("primp Google Hotels download unavailable; trying httpx", exc_info=True)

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


def _parse_hotels_html(
    html: str,
    *,
    search_url: str,
    limit: int,
    reference_only: bool = True,
) -> list[dict]:
    hotels: list[dict] = []
    seen: set[str] = set()

    # Prefer structured JSON blobs inside script tags.
    for blob in _iter_jsonish_blobs(html):
        for row in _walk_hotel_candidates(blob):
            validated = _validate_hotel_candidate(
                row,
                search_url=search_url,
                reference_only=reference_only,
            )
            if not validated:
                continue
            key = validated["name"].lower()
            if key in seen:
                continue
            seen.add(key)
            hotels.append(validated)
            if len(hotels) >= limit:
                return hotels

    # Regex fallback over the raw HTML — only accept entity-linked quotes.
    currency = "USD"
    curr_match = _CURRENCY_RE.search(html)
    if curr_match:
        currency = curr_match.group(1).upper()

    for match in _PRICE_BLOCK_RE.finditer(html):
        name = match.group(1).strip()
        if not _looks_like_hotel_name(name) or name.lower() in seen:
            continue
        try:
            price = float(match.group(2))
        except ValueError:
            continue
        window = html[max(0, match.start() - 80) : match.end() + 220]
        stars = _first_float(_STAR_RE, window)
        rating = _first_float(_RATING_RE, window)
        link = None
        link_match = _HOTEL_LINK_RE.search(window)
        if link_match:
            link = link_match.group(0)
        validated = _validate_hotel_candidate(
            {
                "name": name[:120],
                "pricePerNight": price,
                "currency": currency,
                "stars": stars,
                "guestRating": rating,
                "detailUrl": link,
                "summary": None,
            },
            search_url=search_url,
            reference_only=reference_only,
        )
        if not validated:
            continue
        seen.add(validated["name"].lower())
        hotels.append(validated)
        if len(hotels) >= limit:
            break

    return hotels


def _iter_jsonish_blobs(html: str) -> list[object]:
    blobs: list[object] = []
    for match in re.finditer(r"AF_initDataCallback\((\{.*?\})\);", html, re.S):
        raw = match.group(1)
        # Convert JS object-ish to JSON-ish: only try the data: field when present.
        data_match = re.search(r"data\s*:\s*(\[.*\])\s*(?:,\s*sideChannel|$)", raw, re.S)
        if not data_match:
            continue
        try:
            blobs.append(json.loads(data_match.group(1)))
        except json.JSONDecodeError:
            continue
    # Also harvest any large JSON arrays that look hotel-related.
    for match in re.finditer(r"(\[\s*\[\s*\"[^\"]{3,80}\"[^\]]{20,800}\])", html):
        try:
            blobs.append(json.loads(match.group(1)))
        except json.JSONDecodeError:
            continue
        if len(blobs) >= 40:
            break
    return blobs


def _walk_hotel_candidates(node: object, depth: int = 0) -> list[dict]:
    if depth > 8:
        return []
    found: list[dict] = []
    if isinstance(node, dict):
        name = node.get("name") or node.get("title")
        # Prefer explicit nightly fields; never silently treat total stay price as nightly.
        price = (
            node.get("pricePerNight")
            or node.get("nightlyPrice")
            or node.get("rate")
            or _nested_nightly_price(node)
        )
        if isinstance(name, str) and _looks_like_hotel_name(name):
            price_val = _as_float(price)
            currency = node.get("currency") or node.get("currencyCode")
            if price_val is not None or node.get("hotelClass") or node.get("guestRating"):
                found.append(
                    {
                        "name": name,
                        "pricePerNight": price_val,
                        "currency": currency,
                        "stars": _as_float(node.get("hotelClass") or node.get("stars")),
                        # Prefer guestRating; bare "score"/"rating" are often review counts or UI ranks.
                        "guestRating": _as_float(node.get("guestRating")),
                        "detailUrl": node.get("url") or node.get("link") or node.get("detailUrl"),
                        "summary": node.get("description") or node.get("snippet"),
                    }
                )
        for value in node.values():
            found.extend(_walk_hotel_candidates(value, depth + 1))
    elif isinstance(node, list):
        # Bare positional lists are ambiguous (guest count vs rating vs index).
        # Only accept when an explicit hotel-entity URL is adjacent; never invent ratings.
        if len(node) >= 3 and isinstance(node[0], str) and _looks_like_hotel_name(node[0]):
            link = next(
                (
                    item
                    for item in node
                    if isinstance(item, str)
                    and item.startswith("http")
                    and "/travel/hotels/entity/" in item
                ),
                None,
            )
            nums = [_as_float(item) for item in node[1:8]]
            nums = [n for n in nums if n is not None]
            price_val = next((n for n in nums if 20 <= n <= 5000), None)
            if link and price_val is not None:
                found.append(
                    {
                        "name": node[0],
                        "pricePerNight": price_val,
                        # No currency evidence in bare arrays — validator must not invent USD.
                        "currency": None,
                        "stars": None,
                        "guestRating": None,
                        "detailUrl": link,
                        "summary": None,
                    }
                )
        for item in node:
            found.extend(_walk_hotel_candidates(item, depth + 1))
    return found


def _nested_nightly_price(node: dict) -> object:
    """Only nightly/display rate fields — never totalPrice / stay totals."""
    for key in ("displayedPrice", "nightlyPrice", "priceDetails"):
        value = node.get(key)
        if isinstance(value, dict):
            # Skip objects that look like stay totals.
            label = " ".join(
                str(value.get(k) or "") for k in ("label", "type", "priceType", "kind")
            ).lower()
            if "total" in label and "night" not in label:
                continue
            return value.get("amount") or value.get("value") or value.get("price")
        if value is not None:
            return value
    return None


def _looks_like_hotel_name(name: str) -> bool:
    raw = (name or "").strip()
    lowered = raw.lower()
    if len(lowered) < 3 or len(lowered) > 100:
        return False
    if lowered.startswith(("http", "www.", "javascript")):
        return False
    # Require real letters (Latin or CJK); reject opaque tokens / encodings.
    letters = re.findall(r"[A-Za-z\u4e00-\u9fff]", raw)
    if len(letters) < 3:
        return False
    if re.fullmatch(r"[A-Za-z0-9+/=_\-]{2,24}", raw) and (
        "=" in raw or (raw.isupper() and len(raw) <= 12)
    ):
        return False
    junk = (
        "best hotels",
        "hotels in",
        "things to do",
        "average price",
        "see all",
        "filter",
        "sort by",
        "sign in",
        "cookie",
    )
    if any(token in lowered for token in junk):
        return False
    if re.fullmatch(r"[\d\W_]+", lowered):
        return False
    return True


def _hotel_entity_url(url: str | None) -> bool:
    if not url:
        return False
    return bool(re.search(r"/travel/hotels/entity/", url, re.I))


def _validate_hotel_candidate(
    row: dict,
    *,
    search_url: str,
    reference_only: bool = True,
) -> dict | None:
    """Accept first-page hotel rows as reference prices (or stricter verified quotes)."""
    name = (row.get("name") or "").strip()
    if not _looks_like_hotel_name(name):
        return None
    price = _as_float(row.get("pricePerNight"))
    raw_currency = row.get("currency")
    currency = None
    if isinstance(raw_currency, str) and re.fullmatch(r"[A-Za-z]{3}", raw_currency.strip()):
        currency = raw_currency.strip().upper()
    detail = row.get("detailUrl")
    entity = _hotel_entity_url(detail if isinstance(detail, str) else None)
    stars = _as_float(row.get("stars"))
    if stars is not None and not (1 <= stars <= 5):
        stars = None
    rating = _as_float(row.get("guestRating"))
    if rating is not None and (rating < 2.0 or rating > 5.0):
        rating = None
    if rating is not None and float(rating).is_integer() and rating <= 2 and stars is None:
        rating = None

    if price is not None and not (15 <= price <= 8000):
        return None

    if reference_only:
        # First-page scrape: keep named hotels with a plausible nightly price.
        if price is None:
            return None
        return {
            "name": name[:120],
            "pricePerNight": price,
            "currency": currency or "USD",
            "stars": stars,
            "guestRating": rating,
            "detailUrl": detail if isinstance(detail, str) else search_url,
            "summary": row.get("summary"),
            "quoteStatus": "estimated",
        }

    # Strict mode: require entity URL + currency for a "quoted" card.
    if price is not None and not entity:
        return None
    if price is not None and currency is None:
        return None
    if price is None and not entity:
        return None
    quoted = price is not None and entity and currency is not None
    return {
        "name": name[:120],
        "pricePerNight": price if quoted else None,
        "currency": currency if quoted else None,
        "stars": stars,
        "guestRating": rating,
        "detailUrl": detail if entity else None,
        "summary": row.get("summary"),
        "quoteStatus": "quoted" if quoted else "search_entry",
    }


def _as_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = re.sub(r"[^\d.]", "", value)
        if not cleaned:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _first_float(pattern: re.Pattern[str], text: str) -> float | None:
    match = pattern.search(text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except (TypeError, ValueError):
        return None
