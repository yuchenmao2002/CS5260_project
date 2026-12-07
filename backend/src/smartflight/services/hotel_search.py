"""Hotel quotes: Playwright live → HTML live → historical store → unavailable + links."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from urllib.parse import urlencode

from smartflight.config import settings
from smartflight.services.price_estimate import hotel_reference_card
from smartflight.services.quote_store import save_hotel_quote
from smartflight.services.trip_context import sync_trip_dates

logger = logging.getLogger(__name__)


def search_hotels(brief: dict) -> list[dict]:
    """One accommodation card. Never invent prices via LLM or city preset tables."""
    sync_trip_dates(brief)
    from smartflight.services.quote_source import failure_hotel_card, get_quote_provider

    provider = get_quote_provider()
    if provider.name != "live":
        page = provider.fetch_hotels(brief)
        if page.failure:
            return [failure_hotel_card(page.query, provider.name, page.failure)]
        if page.hotels:
            return page.hotels
        return [failure_hotel_card(page.query, provider.name, "empty")]
    if getattr(settings, "BROWSER_QUOTE_ENABLED", True) and getattr(
        settings, "BROWSER_QUOTE_HOTELS_ENABLED", True
    ):
        live_pw = _try_playwright_hotel_quote(brief)
        if live_pw:
            _record_hotel_replay(brief, live_pw)
            return [live_pw]
    live = _try_live_hotel_quote(brief)
    if live:
        _record_hotel_replay(brief, live)
        return [live]
    card = hotel_reference_card(brief)
    card.setdefault("searchedAt", datetime.now(timezone.utc).isoformat())
    return [card]


def _record_hotel_replay(brief: dict, card: dict) -> None:
    if not getattr(settings, "QUOTE_REPLAY_RECORD", False):
        return
    if card.get("quoteStatus") not in {"live_quote", "quoted"}:
        return
    from smartflight.services.quote_source import _hotel_query, record_replay

    record_replay(
        "hotels",
        _hotel_query(brief),
        {"hotels": [card]},
        card.get("searchedAt") or datetime.now(timezone.utc).isoformat(),
    )


def _brief_query(brief: dict) -> dict:
    destination = (brief.get("destination") or "").strip()
    check_in = brief.get("check_in") or brief.get("start_date")
    check_out = brief.get("check_out") or brief.get("end_date")
    travelers = int(brief.get("travelers") or 1)
    rooms = int(brief.get("hotel_rooms") or 1)
    area = brief.get("hotel_area")
    if area and "hotel_area" in (brief.get("delegated") or []):
        area = None
    return {
        "destination": destination,
        "check_in": check_in,
        "check_out": check_out,
        "travelers": travelers,
        "rooms": rooms,
        "area": area,
        "min_stars": brief.get("hotel_min_stars"),
        "chinese": (brief.get("language") or "") == "zh",
        "nights": int(brief.get("nights") or 1),
    }


def _booking_links(q: dict) -> tuple[str, str]:
    from smartflight.services.hotel_google import google_hotels_search_url

    query_destination = (
        f"{q['destination']} {q['area']}".strip() if q.get("area") else q["destination"]
    )
    google_url = google_hotels_search_url(
        query_destination, q.get("check_in"), q.get("check_out"), q["travelers"]
    )
    booking_url = (
        "https://www.booking.com/searchresults.html?"
        + urlencode(
            {
                "ss": q["destination"],
                "group_adults": q["travelers"],
                "no_rooms": q["rooms"],
                **({"checkin": q["check_in"]} if q.get("check_in") else {}),
                **({"checkout": q["check_out"]} if q.get("check_out") else {}),
            }
        )
    )
    return google_url, booking_url


def _try_playwright_hotel_quote(brief: dict) -> dict | None:
    q = _brief_query(brief)
    if not q["destination"]:
        return None
    try:
        from smartflight.services.browser_quote import (
            fetch_hotels_sync,
            persist_hotel_quotes_from_result,
        )
    except Exception:
        logger.info("Browser quote import failed", exc_info=True)
        return None

    query_destination = (
        f"{q['destination']} {q['area']}".strip() if q.get("area") else q["destination"]
    )
    try:
        result = fetch_hotels_sync(
            destination=query_destination,
            check_in=q.get("check_in"),
            check_out=q.get("check_out"),
            adults=q["travelers"],
            rooms=q["rooms"],
            limit=8,
        )
    except Exception:
        logger.info("Playwright hotel fetch failed", exc_info=True)
        return None

    if not result.get("ok"):
        failure = result.get("failure")
        logger.info(
            "Playwright hotel quote unsuccessful: failure=%s message=%s",
            failure,
            result.get("message"),
        )
        # access_blocked / circuit_open / timeout → degrade; never invent "no hotels".
        return None

    picked = None
    min_stars = q.get("min_stars")
    for row in result.get("quotes") or []:
        if row.get("price") is None or not row.get("currency") or not row.get("name"):
            continue
        if min_stars is not None and row.get("stars") is not None:
            try:
                if float(row["stars"]) + 0.01 < float(min_stars):
                    continue
            except (TypeError, ValueError):
                pass
        picked = row
        break
    if not picked:
        return None

    persist_hotel_quotes_from_result(result)
    google_url, booking_url = _booking_links(q)
    price = float(picked["price"])
    currency = str(picked["currency"]).upper()
    nights = q["nights"]
    rooms = q["rooms"]
    unit = picked.get("price_unit")
    chinese = q["chinese"]
    unit_note = ""
    if unit == "per_night":
        stay_low = round(price * nights * rooms, 2)
        stay_high = stay_low
        if chinese:
            summary = f"本轮 Playwright 核实报价：{picked['name']}，每晚 {currency} {price:g}。"
        else:
            summary = (
                f"Playwright live quote: {picked['name']} at {currency} {price:g}/night."
            )
    elif unit == "stay_total":
        stay_low = price
        stay_high = price
        if chinese:
            summary = f"本轮 Playwright 核实报价：{picked['name']}，住宿总价 {currency} {price:g}。"
        else:
            summary = (
                f"Playwright live quote: {picked['name']} stay total {currency} {price:g}."
            )
    else:
        stay_low = None
        stay_high = None
        unit_note = "计价单位未在卡片中明示；所示金额为页面列出价格。"
        if chinese:
            summary = (
                f"本轮 Playwright 核实报价：{picked['name']}，页面标价 {currency} {price:g}。"
                f"{unit_note}"
            )
        else:
            summary = (
                f"Playwright live quote: {picked['name']} listed {currency} {price:g}. "
                "Price unit not explicit on card."
            )

    evidence = {
        "source": "playwright_google_hotels",
        "search_url": result.get("url"),
        "consent": result.get("consent"),
        "snippet": (picked.get("evidence") or {}).get("snippet"),
        "price_text": (picked.get("evidence") or {}).get("price_text"),
        "elapsed_s": result.get("elapsed_s"),
    }
    return {
        "id": "hotel-live-playwright",
        "name": picked["name"],
        "area": q.get("area"),
        "pricePerNight": price if unit in {None, "per_night", "listed_card_rate"} else None,
        "listedPrice": price,
        "priceUnit": unit,
        "priceLow": price,
        "priceHigh": price,
        "stayTotalLow": stay_low,
        "stayTotalHigh": stay_high,
        "taxIncluded": picked.get("tax_included"),
        "nights": nights,
        "rooms": rooms,
        "currency": currency,
        "stars": picked.get("stars"),
        "starsSource": "live_listing" if picked.get("stars") is not None else None,
        "guestRating": picked.get("guest_rating"),
        "offerPlatform": picked.get("offer_platform"),
        "bookingUrl": picked.get("detail_url") or google_url,
        "googleHotelsUrl": google_url,
        "bookingComUrl": booking_url,
        "sourceUrl": result.get("url") or google_url,
        "quoteStatus": "live_quote",
        "priceSource": "live_quote",
        "dataMode": "live_hotel_quote",
        "summary": summary,
        "checkIn": q.get("check_in"),
        "checkOut": q.get("check_out"),
        "travelers": q["travelers"],
        "searchedAt": datetime.now(timezone.utc).isoformat(),
        "sampleCount": 1,
        "evidence": evidence,
    }


def _try_live_hotel_quote(brief: dict) -> dict | None:
    """Cold-start: attempt one verified Google Hotels HTML parse; persist if valid."""
    q = _brief_query(brief)
    if not q["destination"]:
        return None

    try:
        from smartflight.services.hotel_google import fetch_google_hotels, google_hotels_search_url
    except Exception:
        return None

    query_destination = (
        f"{q['destination']} {q['area']}".strip() if q.get("area") else q["destination"]
    )
    try:
        bundle = fetch_google_hotels(
            query_destination,
            check_in=q.get("check_in"),
            check_out=q.get("check_out"),
            adults=q["travelers"],
            limit=8,
            reference_only=True,
        )
    except Exception:
        logger.info("Hotel live fetch failed", exc_info=True)
        return None

    hotels = bundle.get("hotels") or []
    picked = None
    min_stars = q.get("min_stars")
    for row in hotels:
        name = str(row.get("name") or "").strip()
        price = row.get("pricePerNight")
        currency = row.get("currency")
        if not name or price is None:
            continue
        try:
            price_f = float(price)
        except (TypeError, ValueError):
            continue
        if price_f <= 0 or not currency:
            continue
        if min_stars is not None and row.get("stars") is not None:
            try:
                if float(row["stars"]) + 0.01 < float(min_stars):
                    continue
            except (TypeError, ValueError):
                pass
        picked = row
        break

    if not picked:
        return None

    evidence = {
        "source": "google_hotels_html",
        "search_url": bundle.get("search_url"),
        "retrieved_at": bundle.get("retrieved_at"),
        "raw": {
            "name": picked.get("name"),
            "pricePerNight": picked.get("pricePerNight"),
            "currency": picked.get("currency"),
            "stars": picked.get("stars"),
            "detailUrl": picked.get("detailUrl"),
        },
    }
    save_hotel_quote(
        source="google_hotels_html",
        query={
            "destination": q["destination"],
            "check_in": q.get("check_in"),
            "check_out": q.get("check_out"),
            "travelers": q["travelers"],
            "min_stars": min_stars,
            "area": q.get("area"),
        },
        destination=q["destination"],
        hotel_name=str(picked["name"]),
        price_per_night=float(picked["pricePerNight"]),
        currency=str(picked["currency"]).upper(),
        price_basis="per_room_night",
        evidence=evidence,
        check_in=q.get("check_in"),
        check_out=q.get("check_out"),
        stars=float(picked["stars"]) if picked.get("stars") is not None else None,
        entity_id=str(picked.get("detailUrl") or picked.get("name")),
    )

    google_url, booking_url = _booking_links(q)
    nights = q["nights"]
    price = float(picked["pricePerNight"])
    currency = str(picked["currency"]).upper()
    chinese = q["chinese"]
    summary = (
        f"本轮核实报价：{picked['name']}，每晚 {currency} {price:g}。"
        if chinese
        else f"Live verified quote: {picked['name']} at {currency} {price:g}/night."
    )
    return {
        "id": "hotel-live",
        "name": picked["name"],
        "area": q.get("area"),
        "pricePerNight": price,
        "priceLow": price,
        "priceHigh": price,
        "stayTotalLow": round(price * nights * q["rooms"], 2),
        "stayTotalHigh": round(price * nights * q["rooms"], 2),
        "nights": nights,
        "rooms": q["rooms"],
        "currency": currency,
        "stars": picked.get("stars"),
        "starsSource": "live_listing" if picked.get("stars") is not None else None,
        "guestRating": picked.get("guestRating"),
        "bookingUrl": picked.get("detailUrl") or google_url,
        "googleHotelsUrl": google_url,
        "bookingComUrl": booking_url,
        "sourceUrl": bundle.get("search_url") or google_url,
        "quoteStatus": "live_quote",
        "priceSource": "live_quote",
        "dataMode": "live_hotel_quote",
        "summary": summary,
        "checkIn": q.get("check_in"),
        "checkOut": q.get("check_out"),
        "travelers": q["travelers"],
        "searchedAt": datetime.now(timezone.utc).isoformat(),
        "sampleCount": 1,
        "evidence": evidence,
    }


# Back-compat shim for older tests.
def search_web(*args, **kwargs):  # pragma: no cover
    from smartflight.services.live_search import search_web as _search_web

    return _search_web(*args, **kwargs)
