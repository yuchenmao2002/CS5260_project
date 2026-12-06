"""Price cards from verified live / historical quotes only — never LLM or presets."""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from urllib.parse import urlencode

from smartflight.services.quote_store import (
    find_flight_history,
    find_hotel_history,
    summarize_prices,
)

logger = logging.getLogger(__name__)

CN_DEST_HINT = re.compile(
    r"[\u4e00-\u9fff]|china|beijing|shanghai|guangzhou|shenzhen|chengdu|chongqing|"
    r"hangzhou|xian|xi'an|nanjing|wuhan|xiamen|kunming|guilin|lijiang|zhangjiajie|"
    r"suzhou|qingdao|dalian|harbin|sanya|huangshan|jiuzhaigou",
    re.I,
)


def hotel_reference_card(brief: dict) -> dict:
    """Single accommodation card: historical sample(s) or unavailable + booking links."""
    destination = (brief.get("destination") or "").strip()
    check_in = brief.get("check_in") or brief.get("start_date")
    check_out = brief.get("check_out") or brief.get("end_date")
    travelers = int(brief.get("travelers") or 1)
    rooms = int(brief.get("hotel_rooms") or 1)
    area = brief.get("hotel_area")
    if area and "hotel_area" in (brief.get("delegated") or []):
        area = None
    min_stars = brief.get("hotel_min_stars")
    display_stars = float(min_stars) if min_stars is not None else 3.0
    stars_source = "user" if min_stars is not None else "default_budget_baseline"
    currency_hint = brief.get("hotel_budget_currency")
    chinese = (brief.get("language") or "") == "zh" or bool(re.search(r"[\u4e00-\u9fff]", destination))
    nights = _nights(brief)

    from smartflight.services.hotel_google import google_hotels_search_url

    query_destination = f"{destination} {area}".strip() if area else destination
    if min_stars:
        query_destination = f"{int(min_stars)}-star {query_destination}"
    google_url = google_hotels_search_url(query_destination, check_in, check_out, travelers)
    booking_url = (
        "https://www.booking.com/searchresults.html?"
        + urlencode(
            {
                "ss": destination,
                "group_adults": travelers,
                "no_rooms": rooms,
                **({"checkin": check_in} if check_in else {}),
                **({"checkout": check_out} if check_out else {}),
            }
        )
    )

    currency = _preferred_currency(destination, currency_hint)
    samples = find_hotel_history(
        destination=destination,
        stars=display_stars if min_stars is not None else None,
        currency=currency,
    )
    # If currency filter empty, allow same-destination samples of any currency but do not mix.
    if not samples:
        samples = find_hotel_history(destination=destination, stars=display_stars if min_stars is not None else None)
        currencies = {str(s.get("currency") or "").upper() for s in samples}
        if len(currencies) > 1:
            # Prefer destination currency; else most common.
            prefer = currency
            filtered = [s for s in samples if str(s.get("currency") or "").upper() == prefer]
            if filtered:
                samples = filtered
            else:
                top = max(currencies, key=lambda c: sum(1 for s in samples if str(s.get("currency")).upper() == c))
                samples = [s for s in samples if str(s.get("currency") or "").upper() == top]
        if samples:
            currency = str(samples[0].get("currency") or currency).upper()

    agg = summarize_prices([float(s["price_per_night"]) for s in samples])
    base = {
        "id": "hotel-quote",
        "area": area,
        "nights": nights,
        "rooms": rooms,
        "currency": currency,
        "stars": display_stars,
        "starsSource": stars_source,
        "guestRating": None,
        "bookingUrl": google_url,
        "googleHotelsUrl": google_url,
        "bookingComUrl": booking_url,
        "sourceUrl": google_url,
        "checkIn": check_in,
        "checkOut": check_out,
        "travelers": travelers,
    }

    if not agg:
        name = f"{destination}住宿" if chinese else f"{destination} stay"
        summary = (
            "暂无经核实的历史酒店报价样本；请通过下方入口查看实时价格。"
            if chinese
            else "No verified historical hotel quotes on file. Use the links below for live prices."
        )
        return {
            **base,
            "name": name,
            "pricePerNight": None,
            "priceLow": None,
            "priceHigh": None,
            "stayTotalLow": None,
            "stayTotalHigh": None,
            "quoteStatus": "unavailable",
            "priceSource": "unavailable",
            "dataMode": "hotel_unavailable",
            "sampleCount": 0,
            "summary": summary,
        }

    low = float(agg["low"])
    high = float(agg["high"])
    mid = float(agg["median"])
    stay_low = round(low * nights * rooms, 2) if nights else None
    stay_high = round(high * nights * rooms, 2) if nights else None
    collected = [str(s.get("collected_at") or "")[:19] for s in samples[:5] if s.get("collected_at")]
    travel_dates = sorted(
        {
            f"{s.get('check_in') or '?'}→{s.get('check_out') or '?'}"
            for s in samples
            if s.get("check_in") or s.get("check_out")
        }
    )
    staleness = _staleness_note(samples[0].get("collected_at"), chinese=chinese)
    if chinese:
        if agg["count"] == 1:
            name = f"{samples[0].get('hotel_name') or destination}（历史报价）"
            summary = (
                f"历史核实报价每晚 {currency} {low:g}"
                + (f"；样本采集 {collected[0]}" if collected else "")
                + (f"；对应入住 {travel_dates[0]}" if travel_dates else "")
                + f"；样本数 1。非本轮实时报价。{staleness}"
            )
        else:
            name = f"{destination}住宿历史参考（{int(display_stars)}★）"
            summary = (
                f"基于 {agg['count']} 条可比较历史报价：每晚 {currency} {low:g}–{high:g}"
                + (f"（中位 {mid:g}）" if low != high else "")
                + (f"；最近采集 {collected[0]}" if collected else "")
                + f"。非本轮实时报价。{staleness}"
            )
    else:
        if agg["count"] == 1:
            name = f"{samples[0].get('hotel_name') or destination} (historical quote)"
            summary = (
                f"Verified historical quote {currency} {low:g}/night"
                + (f"; collected {collected[0]}" if collected else "")
                + (f"; stay {travel_dates[0]}" if travel_dates else "")
                + f"; n=1. Not a live quote. {staleness}"
            )
        else:
            name = f"{destination} stay historical reference ({int(display_stars)}★)"
            summary = (
                f"Based on {agg['count']} comparable verified quotes: "
                f"{currency} {low:g}–{high:g}/night"
                + (f" (median {mid:g})" if low != high else "")
                + (f"; latest collected {collected[0]}" if collected else "")
                + f". Not a live quote. {staleness}"
            )

    return {
        **base,
        "name": name,
        "pricePerNight": mid,
        "priceLow": low,
        "priceHigh": high,
        "stayTotalLow": stay_low,
        "stayTotalHigh": stay_high,
        "quoteStatus": "historical_reference",
        "priceSource": "historical_reference",
        "dataMode": "hotel_historical_reference",
        "sampleCount": int(agg["count"]),
        "historicalSamples": [
            {
                "hotelName": s.get("hotel_name"),
                "pricePerNight": s.get("price_per_night"),
                "currency": s.get("currency"),
                "collectedAt": s.get("collected_at"),
                "checkIn": s.get("check_in"),
                "checkOut": s.get("check_out"),
                "source": s.get("source"),
            }
            for s in samples[:8]
        ],
        "summary": summary.strip(),
    }


def flight_reference_card(flight_query: dict, *, language: str = "en") -> dict:
    """Historical flight reference or unavailable — never LLM/preset bands."""
    origin = str(flight_query.get("from_airport") or "").upper()
    destinations = list(flight_query.get("to_airports") or [])
    destination = str(destinations[0] if destinations else "").upper()
    trip = flight_query.get("trip") or "one_way"
    passengers = int(flight_query.get("passengers") or 1)
    seat = flight_query.get("seat_class") or flight_query.get("seat_classes") or "economy"
    departure = flight_query.get("departure_date")
    return_date = flight_query.get("return_date") if trip == "round_trip" else None
    chinese = language == "zh"
    currency = "CNY" if _looks_china_route(origin, destination) else "SGD"

    samples = find_flight_history(
        origin=origin,
        destination=destination,
        trip_type=trip,
        seat_class=str(seat),
        currency=currency,
    )
    if not samples:
        samples = find_flight_history(
            origin=origin,
            destination=destination,
            trip_type=trip,
            seat_class=str(seat),
        )
        currencies = {str(s.get("currency") or "").upper() for s in samples}
        if len(currencies) > 1:
            samples = [s for s in samples if str(s.get("currency") or "").upper() == currency] or samples[:0]
        elif samples:
            currency = str(samples[0].get("currency") or currency).upper()

    agg = summarize_prices([float(s["price"]) for s in samples])
    trip_label = "往返" if trip == "round_trip" and chinese else (
        "round-trip" if trip == "round_trip" else ("单程" if chinese else "one-way")
    )
    base = {
        "fromAirport": origin,
        "toAirport": destination,
        "departureDate": departure,
        "returnDate": return_date,
        "tripType": trip,
        "passengers": passengers,
        "seatClass": seat,
        "priceBasis": "per_person",
        "currency": currency,
    }
    if not agg:
        summary = (
            f"暂无 {origin}→{destination} 的可核实历史机票报价；已提供 Google Flights 查询入口。"
            if chinese
            else f"No verified historical airfare for {origin}→{destination}; Google Flights entry provided."
        )
        return {
            **base,
            "priceLow": None,
            "priceHigh": None,
            "pricePerPerson": None,
            "totalLow": None,
            "totalHigh": None,
            "priceSource": "unavailable",
            "quoteStatus": "unavailable",
            "dataMode": "flight_unavailable",
            "sampleCount": 0,
            "summary": summary,
        }

    low = float(agg["low"])
    high = float(agg["high"])
    mid = float(agg["median"])
    collected = [str(s.get("collected_at") or "")[:19] for s in samples[:5] if s.get("collected_at")]
    travel = [str(s.get("travel_date") or "") for s in samples if s.get("travel_date")]
    staleness = _staleness_note(samples[0].get("collected_at"), chinese=chinese)
    date_gap = _travel_date_gap_note(departure, travel, chinese=chinese)
    if chinese:
        if agg["count"] == 1:
            summary = (
                f"{trip_label}历史核实报价约 {currency} {low:g}/人"
                + (f"；采集 {collected[0]}" if collected else "")
                + (f"；样本旅行日 {travel[0]}" if travel else "")
                + f"；样本数 1。非本轮实时报价。{staleness}{date_gap}"
            )
        else:
            summary = (
                f"{trip_label}历史参考（{agg['count']} 条可比较样本）："
                f"{currency} {low:g}–{high:g}/人"
                + (f"；最近采集 {collected[0]}" if collected else "")
                + f"。非本轮实时报价。{staleness}{date_gap}"
            )
    else:
        if agg["count"] == 1:
            summary = (
                f"{trip_label.capitalize()} verified historical fare {currency} {low:g}/person"
                + (f"; collected {collected[0]}" if collected else "")
                + (f"; sample travel date {travel[0]}" if travel else "")
                + f"; n=1. Not a live quote. {staleness}{date_gap}"
            )
        else:
            summary = (
                f"{trip_label.capitalize()} historical reference from {agg['count']} samples: "
                f"{currency} {low:g}–{high:g}/person"
                + (f"; latest collected {collected[0]}" if collected else "")
                + f". Not a live quote. {staleness}{date_gap}"
            )

    return {
        **base,
        "priceLow": low,
        "priceHigh": high,
        "pricePerPerson": mid,
        "totalLow": round(low * passengers, 2),
        "totalHigh": round(high * passengers, 2),
        "priceSource": "historical_reference",
        "quoteStatus": "historical_reference",
        "dataMode": "flight_historical_reference",
        "sampleCount": int(agg["count"]),
        "summary": summary.strip(),
    }


# Back-compat names used by older imports/tests — redirected to verified-only cards.
def hotel_reference_estimate(brief: dict) -> dict:
    return hotel_reference_card(brief)


def flight_reference_estimate(flight_query: dict, *, language: str = "en") -> dict:
    return flight_reference_card(flight_query, language=language)


def _nights(brief: dict) -> int:
    from smartflight.services.trip_context import sync_trip_dates

    sync_trip_dates(brief)
    if brief.get("nights") is not None:
        try:
            return max(int(brief["nights"]), 1)
        except (TypeError, ValueError):
            pass
    return 1


def _preferred_currency(destination: str, hint: str | None) -> str:
    if hint:
        return str(hint).upper()
    if CN_DEST_HINT.search(destination or ""):
        return "CNY"
    return "SGD"


def _looks_china_route(origin: str, destination: str) -> bool:
    # Domestic China airport codes commonly used in this project.
    cn = {
        "PEK", "PKX", "PVG", "SHA", "CAN", "SZX", "CTU", "TFU", "CKG", "HGH",
        "XIY", "NKG", "WUH", "KMG", "KWL", "XMN", "SYX", "DYG", "TNA", "CGO",
    }
    return origin in cn and destination in cn


def _staleness_note(collected_at: object, *, chinese: bool) -> str:
    if not collected_at:
        return ""
    try:
        raw = str(collected_at).replace("Z", "+00:00")
        dt = datetime.fromisoformat(raw[:25])
        age = (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).days
    except Exception:
        return ""
    if age <= 14:
        return ""
    if chinese:
        return f"样本采集已过去约 {age} 天，仅供粗略参考。"
    return f"Sample collected ~{age} days ago; treat as rough reference only."


def _travel_date_gap_note(requested: object, sample_dates: list[str], *, chinese: bool) -> str:
    if not requested or not sample_dates:
        return ""
    try:
        req = date.fromisoformat(str(requested)[:10])
        sample = date.fromisoformat(str(sample_dates[0])[:10])
        gap = abs((req - sample).days)
    except Exception:
        return ""
    if gap < 30:
        return ""
    if chinese:
        return f" 历史样本旅行日与本次相差约 {gap} 天，不能代表本次远期价格。"
    return f" Sample travel date differs by ~{gap} days from this request."


# Avoid circular import for timezone in staleness
from datetime import timezone  # noqa: E402
