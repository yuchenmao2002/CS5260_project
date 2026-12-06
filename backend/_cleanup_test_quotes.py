import sqlite3
from pathlib import Path

p = Path(__file__).resolve().parent / ".cache" / "verified_quotes.sqlite3"
print("db", p, "exists", p.exists())
if not p.exists():
    raise SystemExit(0)
conn = sqlite3.connect(str(p))
print("hotels before", list(conn.execute("select id, hotel_name, price_per_night, source from hotel_quotes")))
conn.execute("delete from hotel_quotes where hotel_name like ?", ("%测试%",))
conn.commit()
print("hotels after", list(conn.execute("select id, hotel_name, price_per_night from hotel_quotes")))
print("flights", conn.execute("select count(*) from flight_quotes").fetchone()[0])
conn.close()
