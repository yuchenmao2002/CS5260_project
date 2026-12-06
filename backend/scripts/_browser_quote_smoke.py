"""Focused real smoke after parser fix."""
from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta

from smartflight.services.browser_quote.service import BrowserQuoteService
from smartflight.services.browser_quote.sync_api import (
    persist_flight_quotes_from_result,
    persist_hotel_quotes_from_result,
)
from smartflight.services.quote_store import count_quotes


async def main():
    today = date.today()
    svc = BrowserQuoteService(headless=True, max_retries=1)
    await svc.start()
    rows = []
    try:
        for city, adults in [("Guilin", 1), ("Tokyo", 1), ("Bangkok", 2)]:
            r = await svc.fetch_hotels(
                destination=city,
                check_in=(today + timedelta(days=7)).isoformat(),
                check_out=(today + timedelta(days=9)).isoformat(),
                adults=adults,
                limit=5,
            )
            if r.ok:
                persist_hotel_quotes_from_result(r)
            rows.append(
                {
                    "label": f"hotel_{city}",
                    "ok": r.ok,
                    "failure": r.failure,
                    "consent": r.consent,
                    "elapsed": r.elapsed_s,
                    "n": len(r.quotes),
                    "quotes": r.quotes[:3],
                    "excerpt": (r.visible_excerpt or "")[:400],
                }
            )
            print(json.dumps(rows[-1], ensure_ascii=False)[:1500])

        for days, o, d, cur in [
            (3, "TFU", "KWL", "CNY"),
            (7, "TFU", "KWL", "CNY"),
            (15, "PVG", "CAN", "CNY"),
            (15, "SIN", "NRT", "SGD"),
            (60, "TFU", "KWL", "CNY"),
            (90, "SIN", "NRT", "SGD"),
        ]:
            dep = today + timedelta(days=days)
            ret = dep + timedelta(days=2)
            r = await svc.fetch_flights(
                origin=o,
                destination=d,
                departure_date=dep.isoformat(),
                return_date=ret.isoformat(),
                currency=cur,
                limit=5,
            )
            if r.ok:
                persist_flight_quotes_from_result(r)
            rows.append(
                {
                    "label": f"flight_{o}_{d}_d{days}",
                    "ok": r.ok,
                    "failure": r.failure,
                    "elapsed": r.elapsed_s,
                    "n": len(r.quotes),
                    "quotes": r.quotes[:3],
                    "message": r.message,
                }
            )
            print(json.dumps(rows[-1], ensure_ascii=False)[:1500])
    finally:
        await svc.stop()

    print("SQLITE", count_quotes())
    ok = sum(1 for x in rows if x["ok"])
    print(f"SMOKE ok={ok}/{len(rows)}")


if __name__ == "__main__":
    asyncio.run(main())
