"""Nearby attractions via geocoding + Wikipedia GeoSearch (~10 km)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from urllib.parse import quote

import httpx

from smartflight.services.geo_resolver import (
    apply_resolution_to_card,
    haversine_km,
    osm_map_url,
    record_resolution,
    resolve_destination,
    resolve_place,
)

logger = logging.getLogger(__name__)

USER_AGENT = "SmartFlight/1.0 (course project; attractions; contact=local)"
RADIUS_M = 10_000
WIKI_API = "https://en.wikipedia.org/w/api.php"


def search_attractions(brief: dict, *, limit: int = 12) -> list[dict]:
    """Return attractions within ~10 km of the destination center."""
    destination = (brief.get("destination") or "").strip()
    if not destination:
        return []

    retrieved_at = datetime.now(timezone.utc).isoformat()
    center_place = resolve_destination(destination)
    record_resolution(center_place)
    if center_place.resolution_status != "resolved" or center_place.lat is None or center_place.lon is None:
        raise RuntimeError(f"Attraction geocode failed for {destination}")

    lat, lon = center_place.lat, center_place.lon
    pages = _wikipedia_geosearch(lat, lon, radius_m=RADIUS_M, limit=limit)
    attractions: list[dict] = []
    for index, page in enumerate(pages, start=1):
        page_lat = page.get("lat")
        page_lon = page.get("lon")
        distance = None
        if page_lat is not None and page_lon is not None:
            distance = round(haversine_km(lat, lon, float(page_lat), float(page_lon)), 2)
            if distance > 10.5:
                continue
        title = page.get("title") or f"Attraction {index}"
        wiki_url = page.get("url") or f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
        page_id = page.get("pageid")
        card = {
            "id": f"attraction-{index}",
            "name": title,
            "summary": page.get("extract") or page.get("description") or "",
            "latitude": page_lat,
            "longitude": page_lon,
            "distanceKm": distance,
            "wikiUrl": wiki_url,
            "mapUrl": None,
            "is5A": False,
            "region": None,
            "designationYear": None,
            "officialUrl": None,
            "searchedAt": retrieved_at,
            "wikiPageId": str(page_id) if page_id else None,
            "externalId": f"wiki:{page_id}" if page_id else None,
            "visitDurationMinutes": 90,
            "placeKind": "poi",
            "geoStatus": "resolved" if page_lat is not None else "unresolved",
            "mapLinkKind": "coordinate" if page_lat is not None else "none",
            "coordinateRole": "representative" if page_lat is not None else "unknown",
            "wikipediaTitle": title,
            "wikipediaPageId": str(page_id) if page_id else None,
            "entityRelation": "exact",
            "coordinateSource": "wikipedia" if page_lat is not None else "none",
            "usedNominatim": False,
        }
        if page_lat is not None and page_lon is not None:
            from smartflight.services.geo_resolver import GeoPoint, ResolvedPlace

            place = ResolvedPlace(
                resolution_status="resolved",
                map_link_kind="coordinate",
                query_used=title,
                display_name=title,
                representative_point=GeoPoint(lat=float(page_lat), lon=float(page_lon)),
                coordinate_role="representative",
                source="wikipedia",
                external_ids={"wikipedia": str(page_id)} if page_id else {},
            )
            card = apply_resolution_to_card(card, place)
            card["wikiUrl"] = wiki_url
            card["wikipediaTitle"] = title
            card["entityRelation"] = "exact"
            card["coordinateSource"] = "wikipedia"
            card["usedNominatim"] = False
        else:
            place = resolve_place(
                [title, f"{title} {destination}"],
                anchor_queries=[destination],
                admin_hints=[destination],
                expect="attraction",
            )
            record_resolution(place)
            card = apply_resolution_to_card(card, place)
            card["wikiUrl"] = wiki_url
            card["wikipediaTitle"] = title
            if place.resolution_status == "resolved":
                card["usedNominatim"] = True
                card["coordinateSource"] = "nominatim"
            else:
                card["usedNominatim"] = False
                card["mapUrl"] = None
                card["mapLinkKind"] = "none"
        attractions.append(card)
        if len(attractions) >= limit:
            break

    attractions.sort(key=lambda item: (item.get("distanceKm") is None, item.get("distanceKm") or 0))
    return attractions


def geocode_destination(destination: str) -> dict | None:
    """Compatibility wrapper returning {lat, lon} or None."""
    place = resolve_destination(destination)
    if place.resolution_status != "resolved" or place.lat is None or place.lon is None:
        return None
    return {"lat": place.lat, "lon": place.lon}


def geocode_candidates(destination: str, *, limit: int = 5) -> list[dict]:
    """Compatibility wrapper used by older call sites/tests."""
    from smartflight.services import geo_resolver as gr

    response = gr._nominatim_search(destination, limit=limit)
    rows = response.rows if hasattr(response, "rows") else []
    out: list[dict] = []
    for row in rows:
        try:
            out.append(
                {
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "display_name": str(row.get("display_name") or ""),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _wikipedia_geosearch(lat: float, lon: float, *, radius_m: int, limit: int) -> list[dict]:
    try:
        with httpx.Client(timeout=15.0, headers={"User-Agent": USER_AGENT}) as client:
            geo = client.get(
                WIKI_API,
                params={
                    "action": "query",
                    "list": "geosearch",
                    "gscoord": f"{lat}|{lon}",
                    "gsradius": radius_m,
                    "gslimit": max(limit * 2, 20),
                    "format": "json",
                },
            )
            geo.raise_for_status()
            geo_rows = (geo.json().get("query") or {}).get("geosearch") or []
            if not geo_rows:
                return []

            page_ids = [str(row["pageid"]) for row in geo_rows[: limit * 2] if row.get("pageid")]
            extracts = client.get(
                WIKI_API,
                params={
                    "action": "query",
                    "prop": "extracts|info|coordinates",
                    "exintro": 1,
                    "explaintext": 1,
                    "exlimit": len(page_ids),
                    "inprop": "url",
                    "pageids": "|".join(page_ids),
                    "format": "json",
                },
            )
            extracts.raise_for_status()
            pages = (extracts.json().get("query") or {}).get("pages") or {}
            by_id = {int(pid): page for pid, page in pages.items() if str(pid).isdigit()}

            results: list[dict] = []
            for row in geo_rows:
                page = by_id.get(int(row["pageid"])) or {}
                extract = (page.get("extract") or "").strip()
                if len(extract) < 40:
                    continue
                title = page.get("title") or row.get("title") or ""
                if title.lower().startswith(("list of", "index of", "outline of")):
                    continue
                coords = (page.get("coordinates") or [{}])[0]
                results.append(
                    {
                        "title": title,
                        "extract": extract[:400],
                        "description": extract[:160],
                        "url": page.get("fullurl"),
                        "lat": coords.get("lat", row.get("lat")),
                        "lon": coords.get("lon", row.get("lon")),
                        "pageid": row.get("pageid"),
                    }
                )
                if len(results) >= limit:
                    break
            return results
    except Exception as exc:
        logger.warning("Wikipedia geosearch failed", extra={"lat": lat, "lon": lon}, exc_info=True)
        raise RuntimeError(f"Wikipedia geosearch failed: {exc}") from exc


def _osm_map_url(lat: object, lon: object, title: str) -> str | None:
    from smartflight.services.geo_resolver import GeoPoint, ResolvedPlace

    if lat is None or lon is None:
        return None
    try:
        place = ResolvedPlace(
            resolution_status="resolved",
            map_link_kind="coordinate",
            query_used=title,
            representative_point=GeoPoint(lat=float(lat), lon=float(lon)),
            coordinate_role="representative",
        )
        return osm_map_url(place)
    except (TypeError, ValueError):
        return None
