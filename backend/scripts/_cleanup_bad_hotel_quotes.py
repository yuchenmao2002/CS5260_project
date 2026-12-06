from smartflight.services.quote_store import init_db, _connect, _LOCK

init_db()
with _LOCK:
    c = _connect()
    rows = c.execute(
        "SELECT id, hotel_name FROM hotel_quotes WHERE source='playwright_google_hotels'"
    ).fetchall()
    bad = []
    for r in rows:
        n = (r["hotel_name"] or "").strip().lower()
        if (
            n in {"2", "4+ rating", "all filters", "price", "spa", "pool"}
            or n.startswith("under ")
            or len(n) <= 2
        ):
            bad.append((r["id"],))
    if bad:
        c.executemany("DELETE FROM hotel_quotes WHERE id=?", bad)
        c.commit()
    print("deleted_bad_hotels", len(bad))
    print("remaining_hotels", c.execute("SELECT COUNT(*) FROM hotel_quotes").fetchone()[0])
    print("remaining_flights", c.execute("SELECT COUNT(*) FROM flight_quotes").fetchone()[0])
    c.close()
