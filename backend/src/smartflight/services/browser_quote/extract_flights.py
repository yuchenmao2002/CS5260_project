"""Visible-text flight quote extraction — card-bounded, no nested array recursion."""

from __future__ import annotations

import re

from playwright.async_api import Page

from smartflight.services.browser_quote.models import FlightQuote

_TIME_LINE_RE = re.compile(
    r"^(\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?)\s*[–—-]\s*(\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?)(\+\d+)?$"
)
_DURATION_RE = re.compile(r"^(\d+)\s*hr(?:\s*(\d+)\s*min)?$", re.I)
_ROUTE_RE = re.compile(r"^([A-Z]{3})\s*[–—-]\s*([A-Z]{3})$")
_STOPS_RE = re.compile(r"^(\d+)\s*stop[s]?$", re.I)
_NONSTOP_RE = re.compile(r"^nonstop$", re.I)
_LAYOVER_RE = re.compile(r"^(?:\d+\s*hr(?:\s*\d+\s*min)?)\s+([A-Z]{3})$", re.I)
_PRICE_RE = re.compile(
    r"^(?:CN¥|¥|￥|US\$|S\$|€|£)\s*([\d,]+(?:\.\d+)?)$"
    r"|^(?:CNY|USD|SGD|EUR|GBP)\s*([\d,]+(?:\.\d+)?)$"
    r"|^([\d,]+(?:\.\d+)?)\s*(?:CNY|USD|SGD|EUR)$",
    re.I,
)
_FLIGHT_NO_RE = re.compile(r"\b([A-Z]{2})\s?(\d{2,4})\b")
_SKIP_AIRLINE = re.compile(
    r"^(top departing|best departing|other departing|sorted by|ranked based|"
    r"prices include|search results|filters?|round trip|one way|loading|"
    r"price insights|view more|emissions|best|cheapest|from)\b",
    re.I,
)


async def wait_for_flight_results(page: Page, *, timeout_ms: int = 45000) -> str:
    try:
        state = await page.wait_for_function(
            """() => {
              const t = document.body ? document.body.innerText : '';
              if (/unusual traffic|captcha|not a robot/i.test(t)) return 'restricted';
              if (/no results returned|couldn.?t find any flights|oops,? something went wrong/i.test(t))
                return 'no_results';
              if (/[A-Z]{3}\\s*[–—-]\\s*[A-Z]{3}/.test(t)
                  && /(?:CN¥|US\\$|€|£|SGD|USD|CNY|price unavailable)/i.test(t)
                  && /(?:hr|nonstop|\\d+\\s*stop)/i.test(t))
                return 'ready';
              return null;
            }""",
            timeout=timeout_ms,
        )
        return str(state) if state else "timeout"
    except Exception:
        try:
            text = await page.inner_text("body")
        except Exception:
            return "timeout"
        low = text.lower()
        if "unusual traffic" in low or "captcha" in low:
            return "restricted"
        if "no results" in low:
            return "no_results"
        if re.search(r"[A-Z]{3}\s*[–—-]\s*[A-Z]{3}", text) and (
            "cn¥" in low or "price unavailable" in low or "sgd" in low
        ):
            return "ready"
        return "timeout"


async def extract_flight_quotes(
    page: Page,
    *,
    origin: str,
    destination: str,
    depart_date: str | None,
    return_date: str | None,
    seat_class: str,
    trip: str,
    limit: int = 8,
) -> tuple[list[FlightQuote], str, str | None]:
    visible = await page.inner_text("body")
    low = visible.lower()
    if "unusual traffic" in low or "captcha" in low:
        return [], visible[:2500], "access_restricted"
    if "no results" in low:
        return [], visible[:2500], "no_results"

    looking_at_outbound_rt = bool(
        return_date
        or re.search(r"top departing|best departing|departing flights", visible, re.I)
    )
    quotes = _parse_visible_flight_cards(
        visible,
        origin=origin.upper(),
        destination=destination.upper(),
        depart_date=depart_date,
        seat_class=seat_class,
        trip=trip,
        looking_at_outbound_rt=looking_at_outbound_rt,
        limit=limit,
    )
    failure = None
    if not quotes and "price unavailable" in low:
        failure = "price_unavailable"
    return quotes, visible[:2500], failure


def _parse_visible_flight_cards(
    visible: str,
    *,
    origin: str,
    destination: str,
    depart_date: str | None,
    seat_class: str,
    trip: str,
    looking_at_outbound_rt: bool,
    limit: int,
) -> list[FlightQuote]:
    # Normalize narrow no-break spaces from Google UI.
    text = (visible or "").replace("\u202f", " ").replace("\xa0", " ")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    quotes: list[FlightQuote] = []
    seen: set[str] = set()
    i = 0
    while i < len(lines) and len(quotes) < limit:
        tm = _TIME_LINE_RE.match(lines[i].replace("–", "–"))
        # Also accept times split across lines: "8:15 PM" / "–" / "9:50 AM+1"
        if not tm and re.match(r"^\d{1,2}:\d{2}", lines[i]):
            merged = lines[i]
            if i + 2 < len(lines) and lines[i + 1] in {"–", "-", "—"}:
                merged = f"{lines[i]} – {lines[i + 2]}"
                tm = _TIME_LINE_RE.match(merged)
                if tm:
                    window_start = i
                    card_lines = [merged] + lines[i + 3 : i + 14]
                    q = _card_from_lines(
                        card_lines,
                        origin=origin,
                        destination=destination,
                        depart_date=depart_date,
                        seat_class=seat_class,
                        trip=trip,
                        looking_at_outbound_rt=looking_at_outbound_rt,
                    )
                    if q:
                        key = f"{q.airline}|{q.depart_time}|{q.arrive_time}|{q.price}|{q.duration_minutes}|{q.stops}"
                        if key not in seen:
                            seen.add(key)
                            quotes.append(q)
                    i = window_start + 3
                    continue
            i += 1
            continue
        if not tm:
            i += 1
            continue

        card_lines = [lines[i]] + lines[i + 1 : i + 12]
        q = _card_from_lines(
            card_lines,
            origin=origin,
            destination=destination,
            depart_date=depart_date,
            seat_class=seat_class,
            trip=trip,
            looking_at_outbound_rt=looking_at_outbound_rt,
        )
        if q:
            key = f"{q.airline}|{q.depart_time}|{q.arrive_time}|{q.price}|{q.duration_minutes}|{q.stops}"
            if key not in seen:
                seen.add(key)
                quotes.append(q)
        i += 1
    return quotes


def _card_from_lines(
    card_lines: list[str],
    *,
    origin: str,
    destination: str,
    depart_date: str | None,
    seat_class: str,
    trip: str,
    looking_at_outbound_rt: bool,
) -> FlightQuote | None:
    if not card_lines:
        return None
    tm = _TIME_LINE_RE.match(card_lines[0])
    if not tm:
        return None
    depart_time = tm.group(1).strip()
    arrive_time = tm.group(2).strip()
    day_offset = 0
    if tm.group(3):
        try:
            day_offset = int(tm.group(3).replace("+", ""))
        except ValueError:
            day_offset = 0

    airline = None
    duration_min = None
    route_o = route_d = None
    stops = None
    stop_airports: list[str] = []
    price = None
    currency = None
    price_covers = None
    flight_numbers: list[str] = []

    for ln in card_lines[1:]:
        # Stop at the next flight card time header to avoid price bleed.
        if _TIME_LINE_RE.match(ln) or (
            re.match(r"^\d{1,2}:\d{2}", ln) and "–" not in ln and "-" not in ln
        ):
            break

        if airline is None and not _SKIP_AIRLINE.match(ln) and not _DURATION_RE.match(ln):
            if (
                not _ROUTE_RE.match(ln)
                and not _STOPS_RE.match(ln)
                and not _NONSTOP_RE.match(ln)
                and not _PRICE_RE.match(ln)
                and not _LAYOVER_RE.match(ln)
                and ln.lower() not in {"round trip", "one way", "price unavailable"}
                and not re.search(r"emissions|co2|kg\b", ln, re.I)
                and re.search(r"[A-Za-z\u4e00-\u9fff]", ln)
            ):
                airline = ln[:80]

        dm = _DURATION_RE.match(ln)
        if dm and duration_min is None:
            duration_min = int(dm.group(1)) * 60 + int(dm.group(2) or 0)

        rm = _ROUTE_RE.match(ln)
        if rm:
            route_o, route_d = rm.group(1), rm.group(2)

        if _NONSTOP_RE.match(ln):
            stops = 0
        sm = _STOPS_RE.match(ln)
        if sm:
            stops = int(sm.group(1))

        lm = _LAYOVER_RE.match(ln)
        if lm and lm.group(1) not in {origin, destination}:
            stop_airports.append(lm.group(1))

        if ln.lower() == "price unavailable":
            price = None
            currency = None
        else:
            pm = _PRICE_RE.match(re.sub(r"\s+", " ", ln))
            if pm and price is None:
                raw = pm.group(1) or pm.group(2) or pm.group(3)
                try:
                    price = float(raw.replace(",", ""))
                except ValueError:
                    price = None
                currency = _currency_from_line(ln)

        if ln.lower() == "round trip":
            price_covers = "round_trip_estimate"

        for a, n in _FLIGHT_NO_RE.findall(ln):
            flight_numbers.append(f"{a}{n}")

    if route_o != origin or route_d != destination:
        return None
    if duration_min is None or stops is None:
        return None

    if trip == "one_way" and price is not None and price_covers is None:
        price_covers = "one_way"

    role = "one_way"
    complete = True
    if trip == "round_trip" and looking_at_outbound_rt:
        role = "outbound_candidate"
        complete = False

    return FlightQuote(
        airline=airline,
        flight_numbers=flight_numbers,
        origin=route_o,
        destination=route_d,
        depart_date=depart_date,
        arrive_date=None,
        depart_time=depart_time,
        arrive_time=arrive_time,
        arrive_day_offset=day_offset,
        stops=stops,
        stop_airports=stop_airports,
        duration_minutes=duration_min,
        seat_class=seat_class,
        price=price,
        currency=currency,
        price_unit="per_person" if price is not None else None,
        itinerary_role=role,
        price_covers=price_covers,
        round_trip_complete=complete,
        evidence={"snippet": " | ".join(card_lines[:10])[:400]},
    )


def _currency_from_line(line: str) -> str | None:
    if "CN¥" in line or "CNY" in line.upper():
        return "CNY"
    if "US$" in line or "USD" in line.upper():
        return "USD"
    if "S$" in line or "SGD" in line.upper():
        return "SGD"
    if "€" in line or "EUR" in line.upper():
        return "EUR"
    if "£" in line or "GBP" in line.upper():
        return "GBP"
    return None
