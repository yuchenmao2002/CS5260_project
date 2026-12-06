"""Real Browser Quote Service stability run (no mocks). Prints summary to stdout."""

from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smartflight.services.browser_quote.service import BrowserQuoteService
from smartflight.services.browser_quote.sync_api import (
    persist_flight_quotes_from_result,
    persist_hotel_quotes_from_result,
)
from smartflight.services.quote_store import count_quotes


async def run_case(svc: BrowserQuoteService, label: str, kind: str, **kwargs):
    t0 = time.perf_counter()
    if kind == "hotels":
        result = await svc.fetch_hotels(**kwargs)
        if result.ok:
            persist_hotel_quotes_from_result(result)
    else:
        result = await svc.fetch_flights(**kwargs)
        if result.ok:
            persist_flight_quotes_from_result(result)
    elapsed = time.perf_counter() - t0
    row = {
        "label": label,
        "kind": kind,
        "ok": result.ok,
        "failure": result.failure,
        "consent": result.consent,
        "elapsed_s": round(elapsed, 2),
        "service_elapsed_s": result.elapsed_s,
        "quote_count": len(result.quotes),
        "headless": result.headless,
        "url": result.url,
        "message": result.message,
        "sample_quotes": result.quotes[:3],
        "visible_excerpt": (result.visible_excerpt or "")[:500],
    }
    print(json.dumps(row, ensure_ascii=False)[:1800])
    print("---")
    return row


async def main():
    today = date.today()
    horizons = [3, 7, 15, 30, 60, 90]
    flight_routes = [
        ("TFU", "KWL", "CNY"),
        ("PVG", "CAN", "CNY"),
        ("SIN", "NRT", "SGD"),
        ("SIN", "BKK", "SGD"),
    ]
    hotel_cities = [
        ("Guilin", 1),
        ("Shanghai", 2),
        ("Tokyo", 1),
        ("Bangkok", 2),
    ]

    results = []

    # Prefer reject-nonessential; headless first (stable in CI/agent), then one headed smoke.
    for headless in (True, False):
        mode = "headless" if headless else "headed"
        print(f"\n===== MODE {mode} =====")
        svc = BrowserQuoteService(headless=headless, max_retries=1)
        try:
            try:
                await svc.start()
            except Exception as exc:
                print(json.dumps({"mode": mode, "start_error": str(exc)}, ensure_ascii=False))
                continue

            # Hotels smoke across cities (near dates).
            for city, adults in hotel_cities:
                cin = (today + timedelta(days=7)).isoformat()
                cout = (today + timedelta(days=9)).isoformat()
                results.append(
                    await run_case(
                        svc,
                        f"hotel_{city}_{mode}",
                        "hotels",
                        destination=city,
                        check_in=cin,
                        check_out=cout,
                        adults=adults,
                        rooms=1,
                        limit=5,
                    )
                )

            # Flight horizons on multiple routes (subset matrix to keep wall time sane:
            # every horizon on first domestic + first international; 15/60 on others).
            for origin, dest, curr in flight_routes:
                use_horizons = horizons if (origin, dest) in {("TFU", "KWL"), ("SIN", "NRT")} else [15, 60]
                for days in use_horizons:
                    dep = today + timedelta(days=days)
                    ret = dep + timedelta(days=2)
                    results.append(
                        await run_case(
                            svc,
                            f"flight_{origin}_{dest}_d{days}_{mode}",
                            "flights",
                            origin=origin,
                            destination=dest,
                            departure_date=dep.isoformat(),
                            return_date=ret.isoformat(),
                            currency=curr,
                            seat="economy",
                            passengers=1,
                            limit=5,
                        )
                    )
        finally:
            await svc.stop()

        # Only run full headed suite if headless had some success; else one smoke.
        if headless:
            ok_n = sum(1 for r in results if r["ok"])
            if ok_n == 0:
                print("Headless produced zero ok results; skipping headed full matrix.")
                break

    # Summary
    print("\n===== SUMMARY =====")
    by_fail: dict[str, int] = {}
    for r in results:
        key = "ok" if r["ok"] else (r["failure"] or "unknown")
        by_fail[key] = by_fail.get(key, 0) + 1
    print("counts:", json.dumps(by_fail, ensure_ascii=False))

    flight_rows = [r for r in results if r["kind"] == "flights"]
    for days in horizons:
        subset = [r for r in flight_rows if f"_d{days}_" in r["label"]]
        if not subset:
            continue
        ok = sum(1 for r in subset if r["ok"])
        avg = sum(r["elapsed_s"] for r in subset) / len(subset)
        print(f"horizon_d{days}: n={len(subset)} ok={ok} ok_rate={ok/len(subset):.0%} avg_s={avg:.1f}")

    hotel_rows = [r for r in results if r["kind"] == "hotels"]
    if hotel_rows:
        ok = sum(1 for r in hotel_rows if r["ok"])
        avg = sum(r["elapsed_s"] for r in hotel_rows) / len(hotel_rows)
        print(f"hotels: n={len(hotel_rows)} ok={ok} ok_rate={ok/len(hotel_rows):.0%} avg_s={avg:.1f}")

    print("sqlite_counts:", count_quotes())

    # Print a few concrete evidence samples
    print("\n===== EVIDENCE SAMPLES =====")
    for r in results:
        if r["ok"] and r["sample_quotes"]:
            print(r["label"], json.dumps(r["sample_quotes"][0], ensure_ascii=False)[:600])


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
