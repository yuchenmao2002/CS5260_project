from smartflight.services.hotel_google import fetch_google_hotels
from smartflight.services.hotel_search import search_hotels
from smartflight.services.quote_store import count_quotes, init_db

init_db()
print("DB", count_quotes())
try:
    raw = fetch_google_hotels(
        "桂林 3-star",
        check_in="2026-12-15",
        check_out="2026-12-17",
        adults=1,
        limit=8,
    )
    print("raw hotels", len(raw.get("hotels") or []), "url", raw.get("search_url"))
    for h in (raw.get("hotels") or [])[:5]:
        print(" ", h.get("name"), h.get("pricePerNight"), h.get("currency"), h.get("stars"))
except Exception as exc:
    print("fetch failed", type(exc).__name__, exc)

card = search_hotels(
    {
        "destination": "桂林",
        "start_date": "2026-12-15",
        "end_date": "2026-12-17",
        "days": 3,
        "travelers": 1,
        "hotel_min_stars": 3,
        "language": "zh",
    }
)[0]
print(
    "card",
    card.get("quoteStatus"),
    card.get("name"),
    card.get("pricePerNight"),
    card.get("currency"),
    (card.get("summary") or "")[:200],
)
print("DB after", count_quotes())
