import asyncio
from datetime import date, timedelta

from smartflight.services.browser_quote.consent import handle_consent, page_looks_restricted
from smartflight.services.browser_quote.service import BrowserQuoteService
from smartflight.services.hotel_google import google_hotels_search_url


async def main():
    today = date.today()
    url = google_hotels_search_url(
        "Guilin",
        (today + timedelta(days=8)).isoformat(),
        (today + timedelta(days=10)).isoformat(),
        1,
    )
    svc = BrowserQuoteService(headless=True, max_retries=0)
    await svc.start()
    page = await svc._context.new_page()
    try:
        await page.goto(url, wait_until="domcontentloaded")
        print("url_after_goto", page.url)
        text1 = await page.inner_text("body")
        print("TEXT1_LEN", len(text1))
        print("TEXT1", text1[:1200])
        print("restricted1", await page_looks_restricted(page))
        consent = await handle_consent(page)
        print("consent", consent)
        await page.wait_for_timeout(3000)
        text2 = await page.inner_text("body")
        print("TEXT2_LEN", len(text2))
        print("TEXT2", text2[:1500])
        print("restricted2", await page_looks_restricted(page))
        print("url_final", page.url)
    finally:
        await page.close()
        await svc.stop()


if __name__ == "__main__":
    asyncio.run(main())
