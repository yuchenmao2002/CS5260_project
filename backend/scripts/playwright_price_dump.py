"""Deeper dump: visible text + priceish network bodies (standalone)."""

from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta

from playwright.sync_api import sync_playwright

from smartflight.agent.filter_flights import google_flights_explore_url
from smartflight.services.hotel_google import google_hotels_search_url

PRICEISH = re.compile(
    r"(?:CNY|SGD|USD|EUR|HKD|JPY|￥|¥|S\$|US\$)\s*[\d,]+|"
    r"[\d,]+\s*(?:CNY|SGD|USD)|"
    r"\$\s*[\d,]+|"
    r"from\s+[\d,$]+",
    re.I,
)


def dump(label: str, url: str, kind: str) -> None:
    print(f"\n======== {label} ========")
    print(url)
    bodies: list[dict] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_context(locale="en-US").new_page()

        def on_response(resp):
            try:
                ctype = (resp.headers.get("content-type") or "").lower()
                u = resp.url
                if not any(x in u for x in ("Travel", "travel", "batchexecute", "flights", "hotels")):
                    return
                if resp.status != 200:
                    return
                text = resp.text()
                if not text or len(text) < 50:
                    return
                hits = PRICEISH.findall(text[:100_000])
                if hits or '"price"' in text.lower() or "CNY" in text or "¥" in text:
                    bodies.append(
                        {
                            "url": u[:200],
                            "ctype": ctype[:80],
                            "len": len(text),
                            "hits": hits[:20],
                            "snippet": text[:400].replace("\n", " ")[:400],
                        }
                    )
            except Exception:
                pass

        page.on("response", on_response)
        t0 = time.perf_counter()
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        for sel in (
            'button:has-text("Accept all")',
            'button:has-text("I agree")',
            'button:has-text("Accept")',
        ):
            try:
                btn = page.locator(sel).first
                if btn.count() and btn.is_visible():
                    btn.click(timeout=2000)
                    page.wait_for_timeout(2000)
                    print("clicked", sel)
                    break
            except Exception:
                continue
        page.wait_for_timeout(15000)
        elapsed = time.perf_counter() - t0
        rendered = page.content()
        visible = page.inner_text("body")
        print(f"elapsed={elapsed:.1f}s rendered={len(rendered)} visible={len(visible)}")
        print("--- visible (first 2500 chars) ---")
        print(visible[:2500])
        print("--- priceish in visible ---")
        print(PRICEISH.findall(visible)[:30])
        print("--- priceish in rendered html (sample) ---")
        print(PRICEISH.findall(rendered)[:30])
        print(f"--- network priceish bodies: {len(bodies)} ---")
        for b in bodies[:8]:
            print(json.dumps(b, ensure_ascii=False)[:500])

        # DOM candidate cards
        print("--- DOM listitems sample ---")
        items = page.locator('[role="listitem"]').all()
        print(f"listitem_count={len(items)}")
        for i, node in enumerate(items[:8]):
            try:
                t = node.inner_text(timeout=500).strip().replace("\n", " | ")
                print(f"[{i}] {t[:300]}")
            except Exception as e:
                print(f"[{i}] err={e}")

        # Hotels: look for data attributes / aria labels with prices
        if kind == "hotels":
            priced = page.locator("text=/\\$|¥|CNY|SGD|USD/").all()
            print(f"text_nodes_with_currency_symbolish={len(priced)}")
            for i, node in enumerate(priced[:10]):
                try:
                    print(f"  currency_node[{i}]={node.inner_text(timeout=300)[:80]!r}")
                except Exception:
                    pass
        browser.close()


def main() -> None:
    today = date.today()
    near_out = (today + timedelta(days=9)).isoformat()
    near_ret = (today + timedelta(days=11)).isoformat()
    far_out = (today + timedelta(days=45)).isoformat()
    far_ret = (today + timedelta(days=47)).isoformat()

    dump(
        "hotels_near_headless",
        google_hotels_search_url("Guilin", near_out, near_ret, 1),
        "hotels",
    )
    dump(
        "hotels_far_headless",
        google_hotels_search_url("Guilin", far_out, far_ret, 1),
        "hotels",
    )
    dump(
        "flights_near_headless",
        google_flights_explore_url(
            from_airport="TFU",
            to_airport="KWL",
            departure_date=near_out,
            return_date=near_ret,
            currency="CNY",
        ),
        "flights",
    )
    dump(
        "flights_far_headless",
        google_flights_explore_url(
            from_airport="TFU",
            to_airport="KWL",
            departure_date=far_out,
            return_date=far_ret,
            currency="CNY",
        ),
        "flights",
    )


if __name__ == "__main__":
    main()
