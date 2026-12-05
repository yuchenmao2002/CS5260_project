"""Live web search.

Results are not cached. Callers must search again for every reply that
states a price, availability, opening hours, event, or forecast.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from selectolax.parser import HTMLParser

logger = logging.getLogger(__name__)

DDG_URL = "https://html.duckduckgo.com/html/"
BING_URL = "https://www.bing.com/search"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)


def search_web(query: str, *, limit: int = 6) -> dict:
    """Run a new web search. This function does not store results."""
    retrieved_at = datetime.now(timezone.utc).isoformat()
    headers = {
        "User-Agent": USER_AGENT,
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
        "Accept-Language": "en-US,en;q=0.9",
    }
    hits: list[dict] = []
    try:
        with httpx.Client(timeout=12.0, follow_redirects=True, headers=headers) as client:
            hits = _search_duckduckgo(client, query, limit=limit)
            if len(hits) < max(2, limit // 2):
                bing_hits = _search_bing(client, query, limit=limit)
                hits = _merge_hits(hits, bing_hits, limit=limit)
            if len(hits) < max(2, limit // 2):
                wiki_hits = _search_wikipedia(client, query, limit=limit)
                hits = _merge_hits(hits, wiki_hits, limit=limit)
    except Exception:
        logger.warning("Live web search failed", extra={"query": query}, exc_info=True)
        hits = []

    return {
        "query": query,
        "retrieved_at": retrieved_at,
        "hits": hits,
    }


def _merge_hits(primary: list[dict], secondary: list[dict], *, limit: int) -> list[dict]:
    seen = {(hit.get("url") or "").rstrip("/") for hit in primary}
    merged = list(primary)
    for hit in secondary:
        key = (hit.get("url") or "").rstrip("/")
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        merged.append(hit)
        if len(merged) >= limit:
            break
    return merged[:limit]


def _search_duckduckgo(client: httpx.Client, query: str, *, limit: int) -> list[dict]:
    try:
        response = client.post(
            DDG_URL,
            data={"q": query, "kl": "wt-wt"},
            headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
        )
        response.raise_for_status()
        return _parse_duckduckgo(response.text, limit=limit)
    except Exception:
        logger.info("DuckDuckGo search unavailable; trying fallbacks", extra={"query": query})
        return []


def _search_bing(client: httpx.Client, query: str, *, limit: int) -> list[dict]:
    try:
        response = client.get(BING_URL, params={"q": query})
        response.raise_for_status()
        return _parse_bing(response.text, limit=limit)
    except Exception:
        logger.info("Bing search unavailable", extra={"query": query})
        return []


def _search_wikipedia(client: httpx.Client, query: str, *, limit: int) -> list[dict]:
    """Use Wikipedia open search as a live fallback when HTML search engines fail."""
    try:
        response = client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "opensearch",
                "search": query,
                "limit": limit,
                "namespace": 0,
                "format": "json",
            },
        )
        response.raise_for_status()
        payload = response.json()
        titles = payload[1] if len(payload) > 1 else []
        descriptions = payload[2] if len(payload) > 2 else []
        urls = payload[3] if len(payload) > 3 else []
        hits: list[dict] = []
        for index, title in enumerate(titles):
            hits.append(
                {
                    "title": title,
                    "url": urls[index] if index < len(urls) else None,
                    "snippet": descriptions[index] if index < len(descriptions) else "",
                }
            )
        return hits[:limit]
    except Exception:
        logger.info("Wikipedia search unavailable", extra={"query": query})
        return []


def _parse_duckduckgo(html: str, *, limit: int) -> list[dict]:
    tree = HTMLParser(html)
    hits: list[dict] = []
    anchors = tree.css("a.result__a") or tree.css("a.result-link")
    snippets = tree.css(".result__snippet") or tree.css("td.result-snippet")
    for index, anchor in enumerate(anchors):
        if len(hits) >= limit:
            break
        title = anchor.text(separator=" ", strip=True)
        href = _clean_url(anchor.attributes.get("href"))
        if not title or not href:
            continue
        snippet = ""
        if index < len(snippets):
            snippet = snippets[index].text(separator=" ", strip=True)
        hits.append({"title": title, "url": href, "snippet": snippet})
    return hits


def _parse_bing(html: str, *, limit: int) -> list[dict]:
    tree = HTMLParser(html)
    hits: list[dict] = []
    for item in tree.css("li.b_algo"):
        if len(hits) >= limit:
            break
        anchor = item.css_first("h2 a")
        if not anchor:
            continue
        title = anchor.text(separator=" ", strip=True)
        href = _clean_url(anchor.attributes.get("href"))
        if not title or not href:
            continue
        caption = item.css_first(".b_caption p") or item.css_first("p")
        snippet = caption.text(separator=" ", strip=True) if caption else ""
        hits.append({"title": title, "url": href, "snippet": snippet})
    return hits


def _clean_url(href: str | None) -> str | None:
    if not href:
        return None
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [None])[0]
        if target:
            return unquote(target)
    if href.startswith("http://") or href.startswith("https://"):
        return href
    return None
