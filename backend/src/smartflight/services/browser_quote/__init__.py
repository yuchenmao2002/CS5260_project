"""Browser Quote Service — Playwright-backed live hotel/flight quotes."""

from smartflight.services.browser_quote.service import (
    BrowserQuoteService,
    get_shared_service,
    shutdown_shared_service,
)
from smartflight.services.browser_quote.sync_api import (
    fetch_flights_sync,
    fetch_hotels_sync,
    persist_flight_quotes_from_result,
    persist_hotel_quotes_from_result,
    shutdown_browser_quote_sync,
)

__all__ = [
    "BrowserQuoteService",
    "get_shared_service",
    "shutdown_shared_service",
    "fetch_hotels_sync",
    "fetch_flights_sync",
    "persist_hotel_quotes_from_result",
    "persist_flight_quotes_from_result",
    "shutdown_browser_quote_sync",
]
