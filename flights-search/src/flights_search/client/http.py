"""HTTP retrieval helpers for Google Flights search and booking pages."""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import parse_qs, unquote, urlparse
import time

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

DEFAULT_SEARCH_URL = "https://www.google.com/travel/flights/search"
DEFAULT_BOOKING_URL = "https://www.google.com/travel/flights/booking"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_RETRY_BACKOFF_SECONDS = 1.0
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/135.0.0.0 Safari/537.36"
)

# EU/EEA consent wall otherwise returns consent.google.com HTML with no flight payload.
DEFAULT_CONSENT_COOKIES = {
    "CONSENT": "YES+",
    "SOCS": "CAESHAgBEhJnd3NfMjAyMzA4MTAtMF9SQzIaAmVuIAEaBgiA_LyaBg",
}


def _looks_like_consent_wall(html: str) -> bool:
    head = html[:800].lower()
    return (
        "consent.google.com" in head
        or "<title>before you continue</title>" in html[:4000].lower()
    )


def _looks_like_flights_payload(html: str) -> bool:
    """True when the HTML embeds the ds:1 Google Flights results script."""

    return 'class="ds:1"' in html or "class='ds:1'" in html or "class=ds:1" in html


def _unwrap_sgsync_target(url: str) -> str | None:
    """Extract the real Flights URL from a Google /sgsync bounce page."""

    parsed = urlparse(url)
    if "sgsync" not in parsed.path:
        return None
    values = parse_qs(parsed.query).get("url") or []
    if not values:
        return None
    target = unquote(values[0]).strip()
    return target or None


@dataclass
class SearchHttpClient:
    """Minimal HTTP client for retrieving Google Flights pages."""

    timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS
    headers: dict[str, str] = field(
        default_factory=lambda: {
            "accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "image/avif,image/webp,*/*;q=0.8"
            ),
            "accept-language": "en-US,en;q=0.9",
            "cache-control": "no-cache",
            "pragma": "no-cache",
            "user-agent": DEFAULT_USER_AGENT,
        }
    )
    cookies: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_CONSENT_COOKIES)
    )

    def fetch_search_html(self, params: dict[str, str]) -> str:
        """Fetch Google Flights search HTML for the encoded params."""

        return self._fetch_html(DEFAULT_SEARCH_URL, params)

    def fetch_booking_html(self, params: dict[str, str]) -> str:
        """Fetch Google Flights booking HTML for the encoded params."""

        return self._fetch_html(DEFAULT_BOOKING_URL, params)

    def _fetch_html(self, url: str, params: dict[str, str]) -> str:
        """Fetch a Google Flights HTML page for the encoded params."""

        import httpx

        attempts = self.max_retries + 1
        last_error: Exception | None = None
        request_url = url
        request_params: dict[str, str] | None = params

        for attempt in range(attempts):
            # Always keep consent cookies; response Set-Cookie may overwrite SOCS.
            request_cookies = {**DEFAULT_CONSENT_COOKIES, **self.cookies}
            with httpx.Client(
                headers=self.headers,
                timeout=self.timeout,
                follow_redirects=True,
                cookies=request_cookies,
            ) as client:
                try:
                    response = client.get(request_url, params=request_params)
                    if (
                        response.status_code in RETRYABLE_STATUS_CODES
                        and attempt < self.max_retries
                    ):
                        self._sleep_before_retry(attempt)
                        continue
                    response.raise_for_status()
                except httpx.RequestError as exc:
                    last_error = exc
                    if attempt >= self.max_retries:
                        raise
                    self._sleep_before_retry(attempt)
                    continue

            self.cookies.update(response.cookies.items())
            html = response.text

            # /sgsync is an interstitial; hop to its embedded Flights URL.
            sgsync_target = _unwrap_sgsync_target(str(response.url))
            if sgsync_target and not _looks_like_flights_payload(html):
                request_url = sgsync_target
                request_params = None
                self.cookies.update(DEFAULT_CONSENT_COOKIES)
                continue

            if _looks_like_consent_wall(html):
                if attempt >= self.max_retries:
                    raise ValueError(
                        "Google Flights returned a consent wall instead of search results. "
                        "Retry later or update DEFAULT_CONSENT_COOKIES."
                    )
                self.cookies.update(DEFAULT_CONSENT_COOKIES)
                request_url = url
                request_params = params
                self._sleep_before_retry(attempt)
                continue

            if not _looks_like_flights_payload(html):
                if attempt >= self.max_retries:
                    raise ValueError(
                        "Google Flights HTML did not include an embedded results payload."
                    )
                self.cookies.update(DEFAULT_CONSENT_COOKIES)
                request_url = url
                request_params = params
                self._sleep_before_retry(attempt)
                continue
            return html

        if last_error is not None:
            raise last_error
        raise RuntimeError("HTTP retrieval failed without returning a response.")

    def _sleep_before_retry(self, attempt: int) -> None:
        if self.retry_backoff_seconds <= 0:
            return
        time.sleep(self.retry_backoff_seconds * (2**attempt))


def fetch_search_html(params: dict[str, str]) -> str:
    """Fetch Google Flights search HTML using the default client settings."""

    return SearchHttpClient().fetch_search_html(params)


def fetch_booking_html(params: dict[str, str]) -> str:
    """Fetch Google Flights booking HTML using the default client settings."""

    return SearchHttpClient().fetch_booking_html(params)
