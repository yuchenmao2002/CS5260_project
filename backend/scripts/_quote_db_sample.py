import json
from smartflight.services.quote_store import init_db, _connect, _LOCK, count_quotes

init_db()
print("counts", count_quotes())
with _LOCK:
    c = _connect()
    print("\nFLIGHT samples (playwright):")
    rows = c.execute(
        """
        SELECT origin, destination, travel_date, price, currency, price_basis, collected_at, evidence_json
        FROM flight_quotes
        WHERE source='playwright_google_flights'
        ORDER BY id DESC LIMIT 8
        """
    ).fetchall()
    for r in rows:
        ev = json.loads(r["evidence_json"] or "{}")
        print(
            {
                "route": f"{r['origin']}->{r['destination']}",
                "date": r["travel_date"],
                "price": r["price"],
                "currency": r["currency"],
                "basis": r["price_basis"],
                "airline": ev.get("airline"),
                "duration_min": ev.get("duration_minutes"),
                "stops": ev.get("stops"),
                "snippet": (ev.get("snippet") or "")[:120],
            }
        )
    print("\nHOTEL samples:")
    rows = c.execute(
        """
        SELECT hotel_name, destination, price_per_night, currency, price_basis, source, collected_at
        FROM hotel_quotes ORDER BY id DESC LIMIT 10
        """
    ).fetchall()
    for r in rows:
        print(dict(r))
    c.close()
