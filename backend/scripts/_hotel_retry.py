import asyncio
import json
from datetime import date, timedelta
from pathlib import Path

from smartflight.services.browser_quote.service import BrowserQuoteService, _state_path
from smartflight.services.browser_quote.sync_api import persist_hotel_quotes_from_result


async def main():
    path = _state_path()
    if path.exists():
        path.unlink()
        print("cleared", path)

    today = date.today()
    svc = BrowserQuoteService(headless=True, max_retries=1)
    await svc.start()
    try:
        for city in ["Guilin", "Shanghai", "Tokyo"]:
            r = await svc.fetch_hotels(
                destination=city,
                check_in=(today + timedelta(days=8)).isoformat(),
                check_out=(today + timedelta(days=10)).isoformat(),
                adults=1,
                limit=5,
            )
            if r.ok:
                persist_hotel_quotes_from_result(r)
            print(
                json.dumps(
                    {
                        "city": city,
                        "ok": r.ok,
                        "failure": r.failure,
                        "consent": r.consent,
                        "elapsed": r.elapsed_s,
                        "n": len(r.quotes),
                        "quotes": r.quotes[:3],
                        "excerpt": (r.visible_excerpt or "")[:500],
                        "msg": r.message,
                        "url": r.url,
                    },
                    ensure_ascii=False,
                )[:1800]
            )
    finally:
        await svc.stop()


if __name__ == "__main__":
    asyncio.run(main())
