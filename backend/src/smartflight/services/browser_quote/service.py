"""Reusable async Playwright Browser Quote Service.

Reuses one Chromium process + BrowserContext (storage_state). Does not bypass CAPTCHA.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright

from smartflight.config import settings
from smartflight.services.browser_quote.consent import handle_consent, page_looks_restricted
from smartflight.services.browser_quote.extract_flights import (
    extract_flight_quotes,
    wait_for_flight_results,
)
from smartflight.services.browser_quote.extract_hotels import (
    extract_hotel_quotes,
    wait_for_hotel_results,
)
from smartflight.services.browser_quote import health as quote_health
from smartflight.services.browser_quote.models import QuoteFetchResult
from smartflight.services.hotel_google import google_hotels_search_url

logger = logging.getLogger(__name__)

_SERVICE: BrowserQuoteService | None = None
_SERVICE_LOCK = asyncio.Lock()


def _state_path() -> Path:
    raw = getattr(settings, "BROWSER_QUOTE_STORAGE_STATE", None)
    if raw:
        return Path(raw)
    return settings.PROJECT_ROOT / "backend" / ".cache" / "browser_quote_storage.json"


class BrowserQuoteService:
    def __init__(
        self,
        *,
        headless: bool | None = None,
        max_concurrency: int | None = None,
        navigation_timeout_ms: int | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.headless = (
            settings.BROWSER_QUOTE_HEADLESS if headless is None else bool(headless)
        )
        self.max_concurrency = max(
            1,
            int(
                settings.BROWSER_QUOTE_MAX_CONCURRENCY
                if max_concurrency is None
                else max_concurrency
            ),
        )
        self.navigation_timeout_ms = int(
            settings.BROWSER_QUOTE_TIMEOUT_MS
            if navigation_timeout_ms is None
            else navigation_timeout_ms
        )
        self.max_retries = max(
            0,
            int(settings.BROWSER_QUOTE_MAX_RETRIES if max_retries is None else max_retries),
        )
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._sem = asyncio.Semaphore(self.max_concurrency)
        self._start_lock = asyncio.Lock()

    async def start(self) -> None:
        async with self._start_lock:
            if self._browser and self._context:
                return
            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(headless=self.headless)
            state = _state_path()
            state.parent.mkdir(parents=True, exist_ok=True)
            kwargs: dict[str, Any] = {
                "locale": "en-US",
                "user_agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/122.0.0.0 Safari/537.36"
                ),
                "viewport": {"width": 1400, "height": 900},
            }
            if state.exists():
                kwargs["storage_state"] = str(state)
            self._context = await self._browser.new_context(**kwargs)
            self._context.set_default_timeout(self.navigation_timeout_ms)

    async def stop(self) -> None:
        async with self._start_lock:
            try:
                if self._context:
                    await self._persist_storage()
            except Exception:
                logger.info("Failed persisting browser storage_state", exc_info=True)
            try:
                if self._context:
                    await self._context.close()
            except Exception:
                pass
            try:
                if self._browser:
                    await self._browser.close()
            except Exception:
                pass
            try:
                if self._pw:
                    await self._pw.stop()
            except Exception:
                pass
            self._context = None
            self._browser = None
            self._pw = None

    async def _persist_storage(self) -> None:
        if not self._context:
            return
        path = _state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        await self._context.storage_state(path=str(path))

    async def fetch_hotels(
        self,
        *,
        destination: str,
        check_in: str | None,
        check_out: str | None,
        adults: int = 1,
        rooms: int = 1,
        limit: int = 8,
        bypass_cache: bool = False,
    ) -> QuoteFetchResult:
        url = google_hotels_search_url(destination, check_in, check_out, adults)
        params = {
            "destination": destination,
            "check_in": check_in,
            "check_out": check_out,
            "adults": adults,
            "rooms": rooms,
            "limit": limit,
        }
        return await self._guarded_fetch(
            source="google_hotels",
            kind="hotels",
            url=url,
            cache_params=params,
            bypass_cache=bypass_cache,
            runner=lambda page: self._run_hotels(
                page,
                url=url,
                destination=destination,
                check_in=check_in,
                check_out=check_out,
                adults=adults,
                rooms=rooms,
                limit=limit,
            ),
        )

    async def fetch_flights(
        self,
        *,
        origin: str,
        destination: str,
        departure_date: str | None,
        return_date: str | None = None,
        currency: str = "CNY",
        seat: str = "economy",
        passengers: int = 1,
        limit: int = 8,
        bypass_cache: bool = False,
    ) -> QuoteFetchResult:
        from smartflight.agent.filter_flights import google_flights_explore_url

        url = google_flights_explore_url(
            from_airport=origin,
            to_airport=destination,
            departure_date=departure_date,
            return_date=return_date,
            currency=currency,
            seat=seat,
            passengers=passengers,
        )
        trip = "round_trip" if return_date else "one_way"
        params = {
            "origin": origin,
            "destination": destination,
            "departure_date": departure_date,
            "return_date": return_date,
            "currency": currency,
            "seat": seat,
            "passengers": passengers,
            "limit": limit,
        }
        return await self._guarded_fetch(
            source="google_flights",
            kind="flights",
            url=url,
            cache_params=params,
            bypass_cache=bypass_cache,
            runner=lambda page: self._run_flights(
                page,
                url=url,
                origin=origin,
                destination=destination,
                departure_date=departure_date,
                return_date=return_date,
                seat=seat,
                trip=trip,
                limit=limit,
            ),
        )

    async def _guarded_fetch(
        self,
        *,
        source: quote_health.SourceName,
        kind: str,
        url: str,
        cache_params: dict[str, Any],
        bypass_cache: bool,
        runner,
    ) -> QuoteFetchResult:
        allowed, reason = quote_health.allow_request(source)
        if not allowed:
            return QuoteFetchResult(
                ok=False,
                kind=kind,
                url=url,
                elapsed_s=0.0,
                headless=self.headless,
                failure="circuit_open",
                message=reason,
                meta={"source": source, "health": quote_health.snapshot().get(source)},
            )

        key = quote_health.cache_key(kind, cache_params)

        def _from_payload(raw: dict[str, Any]) -> QuoteFetchResult:
            fields = QuoteFetchResult.__dataclass_fields__
            return QuoteFetchResult(**{k: raw[k] for k in fields if k in raw})

        if not bypass_cache:
            cached = quote_health.get_cached(key)
            if cached:
                cached = dict(cached)
                cached["meta"] = {**(cached.get("meta") or {}), "cache_hit": True}
                return _from_payload(cached)

            if not quote_health.begin_inflight(key):
                waited = await asyncio.to_thread(quote_health.wait_inflight, key)
                if waited:
                    return _from_payload(waited)

        result: QuoteFetchResult | None = None
        try:
            result = await self._with_retries(kind=kind, url=url, runner=runner, source=source)
            payload = result.to_dict()
            if result.ok:
                quote_health.record_success(source)
                if not bypass_cache:
                    quote_health.set_cached(key, payload)
            else:
                failure = quote_health.normalize_failure(result.failure)
                if failure in quote_health.BLOCKING_FAILURES:
                    result.failure = "access_blocked"
                quote_health.record_failure(source, failure)
            return result
        finally:
            if not bypass_cache:
                quote_health.complete_inflight(key, result.to_dict() if result else None)

    async def _with_retries(
        self,
        *,
        kind: str,
        url: str,
        runner,
        source: quote_health.SourceName | None = None,
    ) -> QuoteFetchResult:
        last: QuoteFetchResult | None = None
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            async with self._sem:
                t0 = time.perf_counter()
                try:
                    await self.start()
                    assert self._context is not None
                    page = await self._context.new_page()
                    try:
                        result = await runner(page)
                        result.elapsed_s = round(time.perf_counter() - t0, 2)
                        result.headless = self.headless
                        # Normalize access failures; stop retries immediately.
                        if result.failure in {"access_restricted", "access_blocked", "consent", "consent_required"}:
                            if result.failure in {"access_restricted", "consent"}:
                                result.failure = (
                                    "access_blocked"
                                    if result.failure == "access_restricted"
                                    else "consent_required"
                                )
                            await self._persist_storage()
                            return result
                        if result.ok or result.failure in {
                            "no_results",
                            "price_unavailable",
                            "incomplete_round_trip",
                        }:
                            await self._persist_storage()
                            return result
                        last = result
                    finally:
                        await page.close()
                except Exception as exc:
                    last = QuoteFetchResult(
                        ok=False,
                        kind=kind,
                        url=url,
                        elapsed_s=round(time.perf_counter() - t0, 2),
                        headless=self.headless,
                        failure="browser_error",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                    logger.info("Browser quote attempt failed: %s", last.message)
            if attempt + 1 < attempts:
                await asyncio.sleep(1.2 * (attempt + 1))
        return last or QuoteFetchResult(
            ok=False,
            kind=kind,
            url=url,
            elapsed_s=0.0,
            headless=self.headless,
            failure="browser_error",
            message="unknown",
        )

    async def _run_hotels(
        self,
        page: Page,
        *,
        url: str,
        destination: str,
        check_in: str | None,
        check_out: str | None,
        adults: int,
        rooms: int,
        limit: int,
    ) -> QuoteFetchResult:
        await page.goto(url, wait_until="domcontentloaded")
        consent = await handle_consent(page)
        if await page_looks_restricted(page):
            return QuoteFetchResult(
                ok=False,
                kind="hotels",
                url=url,
                elapsed_s=0.0,
                headless=self.headless,
                consent=consent,
                failure="access_restricted",
                message="Bot interstitial / captcha text detected",
            )
        ready = await wait_for_hotel_results(page, timeout_ms=self.navigation_timeout_ms)
        if not ready:
            excerpt = ""
            try:
                excerpt = (await page.inner_text("body"))[:1500]
            except Exception:
                pass
            return QuoteFetchResult(
                ok=False,
                kind="hotels",
                url=url,
                elapsed_s=0.0,
                headless=self.headless,
                consent=consent,
                failure="timeout",
                message="Timed out waiting for hotel prices",
                visible_excerpt=excerpt,
            )
        quotes, excerpt = await extract_hotel_quotes(
            page,
            check_in=check_in,
            check_out=check_out,
            adults=adults,
            rooms=rooms,
            limit=limit,
        )
        # Bind query conditions onto every quote.
        bound = []
        for q in quotes:
            q.check_in = check_in
            q.check_out = check_out
            q.adults = adults
            q.rooms = rooms
            q.evidence = {
                **(q.evidence or {}),
                "query": {
                    "destination": destination,
                    "check_in": check_in,
                    "check_out": check_out,
                    "adults": adults,
                    "rooms": rooms,
                },
                "page_url": page.url,
            }
            if q.price is not None and q.currency and q.name:
                bound.append(q.to_dict())
        if not bound:
            failure = "no_results"
            if "unusual traffic" in (excerpt or "").lower():
                failure = "access_restricted"
            return QuoteFetchResult(
                ok=False,
                kind="hotels",
                url=page.url,
                elapsed_s=0.0,
                headless=self.headless,
                consent=consent,
                failure=failure,  # type: ignore[arg-type]
                message="No entity-bound hotel prices extracted",
                visible_excerpt=excerpt,
            )
        return QuoteFetchResult(
            ok=True,
            kind="hotels",
            url=page.url,
            elapsed_s=0.0,
            headless=self.headless,
            consent=consent,
            quotes=bound,
            visible_excerpt=excerpt,
            meta={"destination": destination},
        )

    async def _run_flights(
        self,
        page: Page,
        *,
        url: str,
        origin: str,
        destination: str,
        departure_date: str | None,
        return_date: str | None,
        seat: str,
        trip: str,
        limit: int,
    ) -> QuoteFetchResult:
        await page.goto(url, wait_until="domcontentloaded")
        consent = await handle_consent(page)
        if await page_looks_restricted(page):
            return QuoteFetchResult(
                ok=False,
                kind="flights",
                url=url,
                elapsed_s=0.0,
                headless=self.headless,
                consent=consent,
                failure="access_restricted",
            )
        state = await wait_for_flight_results(page, timeout_ms=self.navigation_timeout_ms)
        if state == "restricted":
            return QuoteFetchResult(
                ok=False,
                kind="flights",
                url=page.url,
                elapsed_s=0.0,
                headless=self.headless,
                consent=consent,
                failure="access_restricted",
            )
        if state == "no_results":
            excerpt = (await page.inner_text("body"))[:1500]
            return QuoteFetchResult(
                ok=False,
                kind="flights",
                url=page.url,
                elapsed_s=0.0,
                headless=self.headless,
                consent=consent,
                failure="no_results",
                visible_excerpt=excerpt,
            )
        if state == "timeout":
            excerpt = ""
            try:
                excerpt = (await page.inner_text("body"))[:1500]
            except Exception:
                pass
            return QuoteFetchResult(
                ok=False,
                kind="flights",
                url=page.url,
                elapsed_s=0.0,
                headless=self.headless,
                consent=consent,
                failure="timeout",
                visible_excerpt=excerpt,
            )

        quotes, excerpt, parse_failure = await extract_flight_quotes(
            page,
            origin=origin,
            destination=destination,
            depart_date=departure_date,
            return_date=return_date,
            seat_class=seat,
            trip=trip,
            limit=limit,
        )
        bound = []
        for q in quotes:
            q.evidence = {
                **(q.evidence or {}),
                "query": {
                    "origin": origin,
                    "destination": destination,
                    "departure_date": departure_date,
                    "return_date": return_date,
                    "seat": seat,
                    "trip": trip,
                },
                "page_url": page.url,
            }
            # Persist only priced rows with duration; RT outbound estimates kept but flagged.
            if q.duration_minutes is None:
                continue
            if q.origin != origin.upper() or q.destination != destination.upper():
                # Keep only outbound matching requested direction for primary quotes.
                continue
            bound.append(q.to_dict())

        if not bound:
            return QuoteFetchResult(
                ok=False,
                kind="flights",
                url=page.url,
                elapsed_s=0.0,
                headless=self.headless,
                consent=consent,
                failure=parse_failure or "parse_error",  # type: ignore[arg-type]
                message="No flight cards extracted",
                visible_excerpt=excerpt,
            )

        # Round-trip pages that only list departing flights: ok for observation,
        # but mark incomplete so callers do not treat as confirmed RT booking fare.
        incomplete = trip == "round_trip" and any(
            not q.get("round_trip_complete") for q in bound
        )
        return QuoteFetchResult(
            ok=True,
            kind="flights",
            url=page.url,
            elapsed_s=0.0,
            headless=self.headless,
            consent=consent,
            quotes=bound,
            failure="incomplete_round_trip" if incomplete else None,
            message=(
                "Outbound candidates with estimated round-trip prices; return leg not selected"
                if incomplete
                else None
            ),
            visible_excerpt=excerpt,
            meta={"origin": origin, "destination": destination, "trip": trip},
        )


async def get_shared_service() -> BrowserQuoteService:
    global _SERVICE
    async with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = BrowserQuoteService()
            await _SERVICE.start()
        return _SERVICE


async def shutdown_shared_service() -> None:
    global _SERVICE
    async with _SERVICE_LOCK:
        if _SERVICE is not None:
            await _SERVICE.stop()
            _SERVICE = None
