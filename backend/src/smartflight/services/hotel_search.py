"""Hotel search that always reads a fresh web result set."""

from __future__ import annotations

import re
from urllib.parse import quote, urlencode

from smartflight.services.live_search import search_web

HOTEL_HINT_RE = re.compile(
    r"\b(hotel|hotels|ryokan|hostel|inn|resort|suite|lodging|accommodation|motel|宾馆|酒店|旅馆|民宿)\b",
    re.I,
)
JUNK_HIT_RE = re.compile(
    r"(词典|字典|百度百科|翻译|dictionary|wiktionary|cambridge\.org|iciba|"
    r"bing\.com/dict|英语单词|什么意思|释义|pronunciation|"
    r"\b(?:10|top)\s+best\b|\bthe\s+\d+\s+best\b|best\s+hotels\s+in|"
    r"average\s+price|hotels?\s+in\s+.+\s+from|"
    r"tokyo-to|city/jp/|/region/jp/|"
    r"tripadvisor\.com/Hotels-|"
    r"booking\.com/(?:city|region)/)",
    re.I,
)
PROPERTY_URL_RE = re.compile(
    r"booking\.com/hotel/|hotels\.com/ho[^/]*/|agoda\.com/.+/hotel|"
    r"tripadvisor\.com/Hotel_Review|google\.com/travel/hotels/",
    re.I,
)


def search_hotels(brief: dict) -> list[dict]:
    """Search hotels for this reply only. Previous prices are not an input.

    Nightly rates are never inferred from SEO snippets (those numbers are wrong).
    Dated Booking.com / Google Hotels links are the price source of truth.
    """
    destination = brief.get("destination") or ""
    check_in = brief.get("start_date")
    check_out = brief.get("end_date")
    travelers = int(brief.get("travelers") or 1)
    area = brief.get("hotel_area")
    if area and "hotel_area" in (brief.get("delegated") or []):
        area = None
    budget = brief.get("hotel_budget_per_night")
    currency = brief.get("hotel_budget_currency")

    query_parts = [
        f"{destination} hotels",
        area or "",
        "booking",
        check_in or "",
        check_out or "",
    ]
    if budget is not None and "hotel_budget" not in (brief.get("delegated") or []):
        query_parts.append(f"{currency or ''}{budget} night".strip())
    query = " ".join(part for part in query_parts if part).strip()
    bundle = search_web(query, limit=8)
    retrieved_at = bundle["retrieved_at"]
    booking_url = _booking_url(destination, check_in, check_out, travelers)
    google_url = _google_hotels_url(destination, check_in, check_out, travelers)

    hotels: list[dict] = []
    for index, hit in enumerate(bundle["hits"], start=1):
        if not _looks_like_hotel(hit, destination):
            continue
        title = _clean_title(hit.get("title") or "")
        if not title:
            continue
        hotels.append(
            {
                "id": f"hotel-{index}",
                "name": title,
                # Do not scrape "From US$39" / average rates from listicles.
                "pricePerNight": None,
                "currency": None,
                "stars": None,
                "bookingUrl": booking_url,
                "sourceUrl": hit.get("url") or google_url,
                "summary": (
                    (hit.get("snippet") or "Live listing found.")
                    + " Open Booking.com / Google Hotels for dated nightly rates "
                    "(search snippets are not trusted as prices)."
                ),
                "searchedAt": retrieved_at,
            }
        )
        if len(hotels) >= 3:
            break

    hotels.append(
        {
            "id": "hotel-booking-search",
            "name": f"Booking.com · {destination}" + (f" · {area}" if area else ""),
            "area": area,
            "pricePerNight": None,
            "currency": None,
            "stars": None,
            "bookingUrl": booking_url,
            "sourceUrl": booking_url,
            "summary": (
                f"Dated live hotel search for {travelers} guest(s)"
                + (f", {check_in} → {check_out}" if check_in and check_out else "")
                + ". Open for current availability and nightly rates. No price was estimated."
            ),
            "searchedAt": retrieved_at,
        }
    )
    hotels.append(
        {
            "id": "hotel-google-search",
            "name": f"Google Hotels · {destination}" + (f" · {area}" if area else ""),
            "area": area,
            "pricePerNight": None,
            "currency": None,
            "stars": None,
            "bookingUrl": google_url,
            "sourceUrl": google_url,
            "summary": (
                "Compare live hotel rates on Google Hotels for these dates. "
                "No price was estimated from memory."
            ),
            "searchedAt": retrieved_at,
        }
    )
    return hotels


def _looks_like_hotel(hit: dict, destination: str) -> bool:
    title = str(hit.get("title") or "")
    snippet = str(hit.get("snippet") or "")
    url = str(hit.get("url") or "")
    blob = f"{title} {snippet} {url}"
    if JUNK_HIT_RE.search(blob):
        return False
    if PROPERTY_URL_RE.search(url):
        return True
    if re.search(r"booking\.com/(?:searchresults|city|region)/", url, re.I):
        return False
    if not HOTEL_HINT_RE.search(title):
        return False
    dest = (destination or "").lower()
    if dest and dest not in title.lower() and dest not in snippet.lower():
        return False
    if re.search(
        r"\b(visit|guide|things to do|attractions|official website|旅游官方|"
        r"best hotels|top hotels|average|deals from)\b",
        title,
        re.I,
    ):
        return False
    return True


def _clean_title(title: str) -> str:
    return re.sub(r"\s+[-|–].*$", "", title).strip() or title


def _booking_url(destination: str, check_in: str | None, check_out: str | None, adults: int) -> str:
    params = {"ss": destination, "group_adults": adults, "no_rooms": 1}
    if check_in:
        params["checkin"] = check_in
    if check_out:
        params["checkout"] = check_out
    return f"https://www.booking.com/searchresults.html?{urlencode(params)}"


def _google_hotels_url(destination: str, check_in: str | None, check_out: str | None, adults: int) -> str:
    dates = ""
    if check_in and check_out:
        dates = f"&dates={check_in},{check_out}"
    return (
        f"https://www.google.com/travel/hotels/{quote(destination)}"
        f"?q={quote('hotels in ' + destination)}{dates}&adults={adults}"
    )
