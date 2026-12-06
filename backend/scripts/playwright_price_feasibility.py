"""Standalone Playwright vs HTTP feasibility probe (not wired into SmartFlight)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

from playwright.sync_api import sync_playwright

from smartflight.agent.filter_flights import google_flights_explore_url
from smartflight.services.hotel_google import (
    _download_html,
    _parse_hotels_html,
    google_hotels_search_url,
)


@dataclass
class ProbeResult:
    label: str
    url: str
    mode: str
    ok: bool
    elapsed_s: float
    initial_html_len: int = 0
    rendered_html_len: int = 0
    visible_text_len: int = 0
    network_json_with_priceish: int = 0
    network_interesting: list[str] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str | None = None


PRICEISH = re.compile(
    r"(?:CNY|SGD|USD|EUR|HKD|JPY|￥|¥|S\$|US\$)\s*[\d,]+|[\d,]+\s*(?:CNY|SGD|USD)",
    re.I,
)
FLIGHT_NO = re.compile(r"\b([A-Z]{2})\s?(\d{2,4})\b")


def _http_probe(label: str, url: str) -> ProbeResult:
    t0 = time.perf_counter()
    try:
        html = _download_html(url)
        elapsed = time.perf_counter() - t0
        text_hits = PRICEISH.findall(html[:500_000])
        hotels = _parse_hotels_html(html, search_url=url, limit=8) if "hotels" in url else []
        notes = [
            f"priceish_in_html={len(text_hits)}",
            f"sample_priceish={text_hits[:5]}",
            f"AF_initData_count={html.count('AF_initData')}",
        ]
        entities = []
        if hotels:
            entities = [
                {
                    "name": h.get("name"),
                    "price": h.get("pricePerNight"),
                    "currency": h.get("currency"),
                    "stars": h.get("stars"),
                }
                for h in hotels[:5]
            ]
        elif "flights" in url:
            notes.append("HTTP path uses existing fast_flights protobuf/HTML parser separately; raw page parse only here.")
        return ProbeResult(
            label=label,
            url=url,
            mode="http_primp",
            ok=bool(html) and len(html) > 500,
            elapsed_s=round(elapsed, 2),
            initial_html_len=len(html or ""),
            rendered_html_len=len(html or ""),
            entities=entities,
            notes=notes,
        )
    except Exception as exc:
        return ProbeResult(
            label=label,
            url=url,
            mode="http_primp",
            ok=False,
            elapsed_s=round(time.perf_counter() - t0, 2),
            error=f"{type(exc).__name__}: {exc}",
        )


def _playwright_probe(label: str, url: str, *, headless: bool, kind: str) -> ProbeResult:
    t0 = time.perf_counter()
    notes: list[str] = []
    interesting: list[str] = []
    priceish_responses = 0
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=headless)
            context = browser.new_context(
                locale="en-US",
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/122.0.0.0 Safari/537.36"
                ),
            )
            page = context.new_page()
            initial_html = {"len": 0}

            def on_response(resp):
                nonlocal priceish_responses
                try:
                    ctype = (resp.headers.get("content-type") or "").lower()
                    u = resp.url
                    if any(x in u for x in ("travel", "flights", "hotels", "_/Travel", "batchexecute")):
                        interesting.append(f"{resp.status} {u[:140]}")
                    if "json" in ctype or "javascript" in ctype or "text/plain" in ctype:
                        if len(interesting) < 40:
                            body = resp.text()[:8000]
                            if PRICEISH.search(body) or '"price"' in body.lower():
                                priceish_responses += 1
                                interesting.append(f"PRICEISH_BODY {u[:120]}")
                except Exception:
                    pass

            page.on("response", on_response)
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
            try:
                initial_html["len"] = len(page.content())
            except Exception:
                pass
            # Wait for results UI without bypassing challenges.
            try:
                page.wait_for_timeout(8000)
            except Exception:
                pass
            # Consent / continue if a simple button exists (do not solve captchas).
            for sel in (
                'button:has-text("Accept all")',
                'button:has-text("I agree")',
                'button:has-text("Accept")',
                'form[action*="consent"] button',
            ):
                try:
                    btn = page.locator(sel).first
                    if btn.count() and btn.is_visible():
                        btn.click(timeout=2000)
                        page.wait_for_timeout(3000)
                        notes.append(f"clicked_consent={sel}")
                        break
                except Exception:
                    continue

            # Extra settle for async travel results.
            try:
                page.wait_for_timeout(10000)
            except Exception:
                pass

            rendered = page.content()
            visible = page.inner_text("body")
            entities: list[dict[str, Any]] = []

            if kind == "hotels":
                entities = _extract_hotels_from_page(page, visible)
            else:
                entities = _extract_flights_from_page(page, visible)

            # Where do prices live?
            init_hits = len(PRICEISH.findall(rendered[:2000]))  # weak
            rendered_hits = PRICEISH.findall(rendered)
            visible_hits = PRICEISH.findall(visible)
            notes.append(f"priceish_in_rendered_html={len(rendered_hits)} sample={rendered_hits[:8]}")
            notes.append(f"priceish_in_visible_text={len(visible_hits)} sample={visible_hits[:8]}")
            notes.append(f"network_priceish_bodies={priceish_responses}")
            if "captcha" in visible.lower() or "unusual traffic" in visible.lower():
                notes.append("possible_bot_interstitial_or_captcha_text")

            elapsed = time.perf_counter() - t0
            browser.close()
            return ProbeResult(
                label=label,
                url=url,
                mode=f"playwright_{'headless' if headless else 'headed'}",
                ok=True,
                elapsed_s=round(elapsed, 2),
                initial_html_len=initial_html["len"],
                rendered_html_len=len(rendered),
                visible_text_len=len(visible),
                network_json_with_priceish=priceish_responses,
                network_interesting=interesting[:25],
                entities=entities,
                notes=notes,
            )
    except Exception as exc:
        return ProbeResult(
            label=label,
            url=url,
            mode=f"playwright_{'headless' if headless else 'headed'}",
            ok=False,
            elapsed_s=round(time.perf_counter() - t0, 2),
            error=f"{type(exc).__name__}: {exc}",
            notes=notes,
            network_interesting=interesting[:15],
        )


def _extract_hotels_from_page(page, visible: str) -> list[dict[str, Any]]:
    """Bind prices to hotel-like cards via DOM roles/text — no orphan number scrape."""
    out: list[dict[str, Any]] = []
    # Prefer aria/listitem style cards when present.
    candidates = page.locator('[role="listitem"], c-wiz div').all()[:80]
    for node in candidates:
        try:
            text = node.inner_text(timeout=500).strip()
        except Exception:
            continue
        if len(text) < 20 or len(text) > 800:
            continue
        # Must look like a hotel card: name-ish line + money.
        money = PRICEISH.search(text)
        if not money:
            continue
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            continue
        name = lines[0]
        if name.lower() in {"filters", "results", "map", "sort by"}:
            continue
        stars = None
        mstar = re.search(r"(\d(?:\.\d)?)\s*(?:star|★)", text, re.I)
        if mstar:
            stars = float(mstar.group(1))
        href = None
        try:
            link = node.locator("a").first
            if link.count():
                href = link.get_attribute("href")
        except Exception:
            pass
        out.append(
            {
                "name": name[:120],
                "price_text": money.group(0),
                "stars": stars,
                "link": href,
                "snippet": text[:220],
            }
        )
        if len(out) >= 5:
            break
    if not out:
        # Fallback: visible text blocks with hotel + price co-occurrence.
        for block in re.split(r"\n{2,}", visible):
            if PRICEISH.search(block) and re.search(r"hotel|inn|resort|suites", block, re.I):
                money = PRICEISH.search(block)
                out.append(
                    {
                        "name": block.strip().splitlines()[0][:120],
                        "price_text": money.group(0) if money else None,
                        "stars": None,
                        "link": None,
                        "snippet": block.strip()[:220],
                    }
                )
            if len(out) >= 5:
                break
    return out


def _extract_flights_from_page(page, visible: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # Flight result rows often expose flight numbers + duration + price nearby.
    rows = page.locator("li, [role='listitem'], div").all()[:120]
    for node in rows:
        try:
            text = node.inner_text(timeout=400).strip()
        except Exception:
            continue
        if len(text) < 30 or len(text) > 1000:
            continue
        money = PRICEISH.search(text)
        fno = FLIGHT_NO.search(text)
        if not money or not fno:
            continue
        if not re.search(r"\d+\s*hr|\d+\s*h\b|nonstop|stop", text, re.I):
            continue
        out.append(
            {
                "flight": f"{fno.group(1)}{fno.group(2)}",
                "price_text": money.group(0),
                "snippet": " | ".join(ln.strip() for ln in text.splitlines() if ln.strip())[:260],
            }
        )
        if len(out) >= 5:
            break
    return out


def main() -> None:
    today = date.today()
    near_out = (today + timedelta(days=9)).isoformat()
    near_ret = (today + timedelta(days=11)).isoformat()
    far_out = (today + timedelta(days=45)).isoformat()
    far_ret = (today + timedelta(days=47)).isoformat()

    cases = [
        (
            "hotels_near",
            "hotels",
            google_hotels_search_url("Guilin", near_out, near_ret, 1),
        ),
        (
            "hotels_far",
            "hotels",
            google_hotels_search_url("Guilin", far_out, far_ret, 1),
        ),
        (
            "flights_near",
            "flights",
            google_flights_explore_url(
                from_airport="TFU",
                to_airport="KWL",
                departure_date=near_out,
                return_date=near_ret,
                currency="CNY",
                passengers=1,
            ),
        ),
        (
            "flights_far",
            "flights",
            google_flights_explore_url(
                from_airport="TFU",
                to_airport="KWL",
                departure_date=far_out,
                return_date=far_ret,
                currency="CNY",
                passengers=1,
            ),
        ),
    ]

    results: list[ProbeResult] = []
    print("=== URLs ===")
    for label, kind, url in cases:
        print(label, url)

    # 1) HTTP baseline
    for label, kind, url in cases:
        print(f"\n--- HTTP {label} ---")
        r = _http_probe(label, url)
        results.append(r)
        print(json.dumps(asdict(r), ensure_ascii=False)[:1200])

    # 2) Playwright headed first (may fail without display)
    for label, kind, url in cases:
        print(f"\n--- Playwright HEADED {label} ---")
        r = _playwright_probe(label, url, headless=False, kind=kind)
        results.append(r)
        print(json.dumps(asdict(r), ensure_ascii=False)[:1500])

    # 3) Playwright headless
    for label, kind, url in cases:
        print(f"\n--- Playwright HEADLESS {label} ---")
        r = _playwright_probe(label, url, headless=True, kind=kind)
        results.append(r)
        print(json.dumps(asdict(r), ensure_ascii=False)[:1500])

    print("\n=== SUMMARY ===")
    for r in results:
        print(
            f"{r.mode:22} {r.label:12} ok={r.ok} {r.elapsed_s:>6}s "
            f"entities={len(r.entities)} net_priceish={r.network_json_with_priceish} "
            f"err={r.error}"
        )


if __name__ == "__main__":
    main()
