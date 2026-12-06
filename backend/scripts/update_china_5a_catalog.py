#!/usr/bin/env python3
"""Fetch MCT national 5A catalog and atomically replace the local JSON snapshot.

Keeps the previous file on failure. Optional --enrich fills Wikipedia/coords for
entries missing geo (slow; use sparingly).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smartflight.services.scenic_5a import (  # noqa: E402
    CATALOG_PATH,
    _detail_url,
    _fetch_all_pages,
    _normalize_year,
)


def build_payload(items: list[dict], *, previous: dict | None) -> dict:
    prev_by_id = {}
    for row in (previous or {}).get("items") or []:
        key = row.get("mctContentId") or row.get("entityId") or row.get("name")
        if key:
            prev_by_id[str(key)] = row

    rows: list[dict] = []
    for item in items:
        content_id = item.get("id") or item.get("contentId") or item.get("directoryContentId")
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        key = str(content_id) if content_id else name
        prior = prev_by_id.get(key) or prev_by_id.get(f"mct:{content_id}") or {}
        province = str(item.get("provinceName") or item.get("region") or "").strip() or None
        city = str(item.get("cityName") or "").strip() or None
        aliases = list(prior.get("aliases") or [])
        en = str(item.get("englishName") or "").strip()
        if en and en not in aliases:
            aliases.append(en)
        rows.append(
            {
                "entityId": f"mct:{content_id}" if content_id else prior.get("entityId"),
                "mctContentId": str(content_id) if content_id else None,
                "name": name,
                "province": province,
                "city": city,
                "region": province,
                "designationYear": _normalize_year(item.get("year")),
                "grade": str(item.get("gradesName") or "5A"),
                "aliases": aliases,
                "officialUrl": _detail_url(item, name),
                "wikiUrl": prior.get("wikiUrl"),
                "wikipediaTitle": prior.get("wikipediaTitle"),
                "latitude": prior.get("latitude"),
                "longitude": prior.get("longitude"),
                "coordinateRole": prior.get("coordinateRole"),
                "mapUrl": prior.get("mapUrl"),
                "source": "mct_national_5a",
            }
        )
    return {
        "schema_version": 1,
        "source": "Ministry of Culture and Tourism of the PRC national 5A catalog",
        "source_portal": "https://sjfw.mct.gov.cn/site/dataservice/rural?type=10",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "item_count": len(rows),
        "items": rows,
    }


def enrich_missing(payload: dict, *, limit: int) -> dict:
    from smartflight.services.wikipedia_entity import resolve_wikipedia_entity

    filled = 0
    for row in payload.get("items") or []:
        if filled >= limit:
            break
        if row.get("wikiUrl") and row.get("latitude") is not None:
            continue
        try:
            match = resolve_wikipedia_entity(
                row.get("name") or "",
                region=row.get("province") or row.get("city"),
                allow_llm=False,
            )
        except Exception:
            continue
        if match.wiki_url and not row.get("wikiUrl"):
            row["wikiUrl"] = match.wiki_url
            row["wikipediaTitle"] = match.wikipedia_title
        if match.has_coordinates and row.get("latitude") is None:
            row["latitude"] = match.lat
            row["longitude"] = match.lon
            row["coordinateRole"] = "representative"
            if match.lat is not None and match.lon is not None:
                row["mapUrl"] = f"https://www.openstreetmap.org/?mlat={match.lat}&mlon={match.lon}#map=15/{match.lat}/{match.lon}"
            filled += 1
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enrich", type=int, default=0, help="Enrich up to N rows missing wiki/coords")
    parser.add_argument("--out", type=Path, default=CATALOG_PATH)
    args = parser.parse_args()

    previous = None
    if args.out.exists():
        try:
            previous = json.loads(args.out.read_text(encoding="utf-8"))
        except Exception:
            previous = None

    items = _fetch_all_pages()
    if not items:
        print("Fetch failed; keeping previous catalog.", file=sys.stderr)
        return 1

    payload = build_payload(items, previous=previous)
    if args.enrich > 0:
        payload = enrich_missing(payload, limit=args.enrich)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(args.out)
    print(f"Updated {args.out} with {payload['item_count']} items at {payload['updated_at']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
