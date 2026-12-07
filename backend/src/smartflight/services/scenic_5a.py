"""National 5A scenic spots — local catalog first (MCT snapshot).

Live MCT HTTP is only used by the offline update script, not per-query search.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

MCT_LIST_URL = "https://www.mct.gov.cn/tourism/api/content/getContentListByDirId"
MCT_DIRECTORY_ID = "4"
MCT_PORTAL = "https://sjfw.mct.gov.cn/site/dataservice/rural?type=10"
MCT_QUERY_APP = "https://app.gjzwfw.gov.cn/jmopen/webapp/html5/scenicspot/index.html"
USER_AGENT = "SmartFlight/1.0 (course project; scenic-5a)"

CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "china_5a_catalog.json"
GEO_SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "china_5a_geo_seed.json"

_cache_lock = Lock()
_local_cache: dict = {"loaded_at": 0.0, "payload": None}


def _is_concrete_scenic_name(name: str) -> bool:
    """Concrete spot name for exact match — not list-query fragments like 级旅游景区."""
    q = (name or "").strip(" ，,。.?？!！吗嘛的")
    if len(q) < 2:
        return False
    return not bool(
        re.fullmatch(
            r"(?:级)?(?:旅游)?景区|景点|名录|附近|普通|国家|地方|哪些|什么|旅游|五A|5\s*A",
            q,
            re.I,
        )
    )


def catalog_meta() -> dict:
    """Return local catalog version metadata for API/frontend."""
    payload = _load_local_payload()
    if not payload:
        return {"available": False, "updated_at": None, "item_count": 0, "source": None}
    return {
        "available": True,
        "updated_at": payload.get("updated_at"),
        "item_count": payload.get("item_count") or len(payload.get("items") or []),
        "source": payload.get("source"),
        "source_portal": payload.get("source_portal") or MCT_PORTAL,
        "data_mode": "local_catalog",
    }


def search_scenic_5a(brief: dict, *, limit: int = 20) -> list[dict]:
    """Query national 5A list from the local snapshot (no live MCT call)."""
    from smartflight.services.rating_scheme import classify_5a_search_outcome

    destination = (brief.get("destination") or "").strip()
    region_hint = (brief.get("scenic_region") or "").strip()
    raw_scenic = (brief.get("scenic_query") or "").strip()
    scenic_for_query = raw_scenic if _is_concrete_scenic_name(raw_scenic) else ""
    query = (
        scenic_for_query or region_hint or brief.get("hotel_area") or destination or ""
    ).strip()
    only_5a = bool(brief.get("scenic_5a_only"))
    national = bool(brief.get("scenic_national"))
    queried_at = datetime.now(timezone.utc).isoformat()
    chinese = (brief.get("language") or "en") == "zh"

    payload = _load_local_payload()
    catalog = list((payload or {}).get("items") or [])
    catalog_updated = (payload or {}).get("updated_at")
    if not catalog:
        outcome = classify_5a_search_outcome(
            catalog=None,
            matches=[],
            destination=destination or region_hint,
            query=query,
            fetch_failed=True,
            searched=True,
        )
        return [
            _outcome_card(
                outcome,
                retrieved_at=queried_at,
                chinese=chinese,
                catalog_updated_at=catalog_updated,
            )
        ]

    place = destination or region_hint
    if national and not query:
        matched = list(catalog)
    else:
        matched = _filter_catalog(catalog, query=query, destination=place)
        if not matched and place:
            for needle in _place_needles(place):
                matched = _filter_catalog(catalog, query=needle, destination="")
                if matched:
                    break
            if not matched:
                matched = _filter_catalog(
                    catalog,
                    query=_region_token(place),
                    destination="",
                )
        if only_5a and not matched and query:
            matched = _filter_catalog(catalog, query=query, destination="")

    if scenic_for_query and matched:
        exact = [
            item
            for item in matched
            if scenic_for_query in str(item.get("name") or "")
            or str(item.get("name") or "") in scenic_for_query
            or any(scenic_for_query in str(a) for a in (item.get("aliases") or []))
        ]
        matched = exact

    if not matched:
        # Adapt local rows to rating_scheme helpers that expect provinceName.
        scheme_catalog = [
            {
                "name": r.get("name"),
                "provinceName": r.get("province") or r.get("region"),
                "cityName": r.get("city"),
                "region": r.get("region") or r.get("province"),
            }
            for r in catalog
        ]
        outcome = classify_5a_search_outcome(
            catalog=scheme_catalog,
            matches=[],
            destination=destination or region_hint,
            query=scenic_for_query or query,
            fetch_failed=False,
            searched=True,
        )
        if scenic_for_query:
            msg = (
                f"「{scenic_for_query}」在本地国家5A名录中未找到完全匹配项；"
                "不能据此认定其为独立国家5A景区。"
                if chinese
                else (
                    f"\"{scenic_for_query}\" has no exact match in the local national 5A catalog; "
                    "it cannot be treated as an independent national 5A site."
                )
            )
            outcome = dict(outcome)
            outcome["kind"] = "zero_matches"
            outcome["message_zh"] = msg
            outcome["message_en"] = msg
        return [
            _outcome_card(
                outcome,
                retrieved_at=queried_at,
                chinese=chinese,
                query_name=scenic_for_query,
                catalog_updated_at=catalog_updated,
            )
        ]

    cards: list[dict] = []
    for index, item in enumerate(matched[:limit], start=1):
        name = item.get("name") or ""
        region = item.get("province") or item.get("region") or item.get("city") or ""
        year = item.get("designationYear") or _normalize_year(item.get("year"))
        content_id = item.get("mctContentId") or item.get("id")
        lat = item.get("latitude")
        lon = item.get("longitude")
        cards.append(
            {
                "id": f"scenic5a-{index}",
                "name": name,
                "summary": (
                    f"国家5A级旅游景区 · {region}"
                    + (f" · 评定 {year}" if year else "")
                    + " · 来源：本地名录"
                ),
                "latitude": lat,
                "longitude": lon,
                "distanceKm": None,
                "wikiUrl": item.get("wikiUrl"),
                "mapUrl": item.get("mapUrl"),
                "is5A": True,
                "region": region or None,
                "designationYear": year,
                "officialUrl": item.get("officialUrl"),
                "searchedAt": queried_at,
                "catalogUpdatedAt": catalog_updated,
                "dataMode": "local_catalog",
                "mctContentId": str(content_id) if content_id else None,
                "externalId": item.get("entityId") or (f"mct:{content_id}" if content_id else None),
                "entityId": (
                    f"ext:{item.get('entityId')}"
                    if item.get("entityId")
                    else (f"ext:mct:{content_id}" if content_id else None)
                ),
                "visitDurationMinutes": 180,
                "placeKind": "scenic_area",
                "geoStatus": "resolved" if lat is not None and lon is not None else "unresolved",
                "mapLinkKind": (
                    "coordinate"
                    if lat is not None and lon is not None
                    else ("place_search" if item.get("mapUrl") else "none")
                ),
                "coordinateRole": item.get("coordinateRole"),
                "wikipediaTitle": item.get("wikipediaTitle"),
                "searchOutcome": {
                    "kind": "matches",
                    "match_count": len(matched),
                    "queried_at": queried_at,
                    "catalog_updated_at": catalog_updated,
                    "data_mode": "local_catalog",
                },
            }
        )
    # Prefer local geo seed. Live Wikipedia is only for small result sets (1–3 sites);
    # province / national lists would otherwise fire dozens of sequential wiki HTTP calls.
    _apply_local_geo(cards)
    _enrich_cards_with_wikipedia(cards, max_live=0 if len(cards) > 3 else 3)
    _apply_local_geo(cards)
    _attach_search_map_fallbacks(cards)
    return cards


def _load_local_payload() -> dict | None:
    with _cache_lock:
        if _local_cache["payload"] is not None:
            return _local_cache["payload"]
    if not CATALOG_PATH.exists():
        logger.warning("Local 5A catalog missing: %s", CATALOG_PATH)
        return None
    try:
        payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("Failed to read local 5A catalog", exc_info=True)
        return None
    payload = _merge_geo_seed(payload)
    with _cache_lock:
        _local_cache["payload"] = payload
        _local_cache["loaded_at"] = time.time()
    return payload


def _merge_geo_seed(payload: dict) -> dict:
    """Fill missing wiki/coords from curated seed without inventing new sites."""
    if not GEO_SEED_PATH.exists():
        return payload
    try:
        seed = json.loads(GEO_SEED_PATH.read_text(encoding="utf-8"))
    except Exception:
        return payload
    rules = seed.get("by_name_contains") or {}
    if not rules:
        return payload
    items = list(payload.get("items") or [])
    for item in items:
        name = str(item.get("name") or "")
        for needle, fields in rules.items():
            if needle not in name:
                continue
            for key in (
                "wikiUrl",
                "wikipediaTitle",
                "latitude",
                "longitude",
                "coordinateRole",
                "mapUrl",
            ):
                if item.get(key) in (None, "", []):
                    if fields.get(key) is not None:
                        item[key] = fields[key]
            break
    payload = dict(payload)
    payload["items"] = items
    return payload


def _load_catalog() -> list[dict]:
    """Compatibility helper for rating_scheme / plan_trip — local rows as catalog dicts."""
    payload = _load_local_payload()
    rows = []
    for item in (payload or {}).get("items") or []:
        rows.append(
            {
                "name": item.get("name"),
                "provinceName": item.get("province") or item.get("region"),
                "cityName": item.get("city"),
                "region": item.get("region") or item.get("province"),
                "year": item.get("designationYear"),
                "id": item.get("mctContentId"),
                "gradesName": item.get("grade") or "5A",
                "englishName": (item.get("aliases") or [None])[0],
            }
        )
    return rows


def _apply_local_geo(cards: list[dict]) -> None:
    """Normalize map links from coordinates already present on the card."""
    for card in cards:
        if card.get("latitude") is not None and card.get("longitude") is not None and not card.get("mapUrl"):
            lat, lon = card["latitude"], card["longitude"]
            card["mapUrl"] = (
                f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=15/{lat}/{lon}"
            )
            card["mapLinkKind"] = "coordinate"
            card["geoStatus"] = "resolved"


def _enrich_cards_with_wikipedia(cards: list[dict], *, max_live: int = 3) -> None:
    """Optionally fill missing wikiUrl / coordinates via Wikipedia.

    ``max_live=0`` skips the network path entirely (province / national list queries).
    """
    if max_live <= 0 or not cards:
        return
    try:
        from smartflight.services.wikipedia_entity import (
            apply_wiki_entity_to_card,
            resolve_wikipedia_entity,
        )
    except Exception:
        logger.warning("Wikipedia enrich unavailable", exc_info=True)
        return

    live_used = 0
    for index, card in enumerate(cards):
        if live_used >= max_live:
            break
        if card.get("wikiUrl") and card.get("latitude") is not None and card.get("longitude") is not None:
            continue
        name = str(card.get("name") or "").strip()
        if not name:
            continue
        try:
            # allow_llm=False: list/detail enrich must not chain DeepSeek per scenic row.
            match = resolve_wikipedia_entity(
                name,
                region=card.get("region"),
                allow_llm=False,
            )
            cards[index] = apply_wiki_entity_to_card(card, match)
            live_used += 1
        except Exception:
            logger.info("Wikipedia enrich failed for %s", name, exc_info=True)


def _attach_search_map_fallbacks(cards: list[dict]) -> None:
    """Cheap OSM search links when coords are still missing (no Wikipedia crawl)."""
    from urllib.parse import quote

    for card in cards:
        if card.get("mapUrl") or card.get("searchMapUrl"):
            continue
        if card.get("latitude") is not None and card.get("longitude") is not None:
            continue
        name = str(card.get("name") or "").strip()
        if not name:
            continue
        card["searchMapUrl"] = f"https://www.openstreetmap.org/search?query={quote(name)}"
        if not card.get("mapLinkKind") or card.get("mapLinkKind") == "none":
            card["mapLinkKind"] = "place_search"


def _outcome_card(
    outcome: dict,
    *,
    retrieved_at: str,
    chinese: bool,
    query_name: str | None = None,
    catalog_updated_at: str | None = None,
) -> dict:
    scheme = outcome.get("scheme") or {}
    message = outcome.get("message_zh") if chinese else outcome.get("message_en")
    title = query_name or (scheme.get("grade") if chinese else scheme.get("grade_en")) or "5A"
    outcome = dict(outcome)
    outcome["catalog_updated_at"] = catalog_updated_at
    outcome["data_mode"] = "local_catalog"
    return {
        "id": "scenic5a-outcome",
        "name": title if query_name else (scheme.get("grade") or "国家5A名录"),
        "summary": message,
        "latitude": None,
        "longitude": None,
        "distanceKm": None,
        "wikiUrl": None,
        "mapUrl": None,
        "is5A": False,
        "region": outcome.get("place"),
        "designationYear": None,
        "officialUrl": scheme.get("portal"),
        "searchedAt": retrieved_at,
        "catalogUpdatedAt": catalog_updated_at,
        "dataMode": "local_catalog",
        "geoStatus": "unresolved",
        "mapLinkKind": "none",
        "placeKind": "search_outcome",
        "searchOutcome": outcome,
        "informational": True,
    }


def _fetch_all_pages() -> list[dict]:
    """Used only by the update script — not by interactive search."""
    items: list[dict] = []
    try:
        with httpx.Client(timeout=30.0, headers={"User-Agent": USER_AGENT}) as client:
            page = 1
            total_pages = 1
            while page <= total_pages and page <= 10:
                response = client.post(
                    MCT_LIST_URL,
                    json={
                        "directoryId": MCT_DIRECTORY_ID,
                        "searchList": [],
                        "size": 100,
                        "page": page,
                    },
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
                payload = response.json()
                content_list = ((payload.get("data") or {}).get("contentList")) or {}
                total_pages = int(content_list.get("totalPages") or 1)
                batch = content_list.get("content") or []
                for row in batch:
                    if not isinstance(row, dict):
                        continue
                    grade = str(row.get("gradesName") or row.get("grade") or "")
                    if grade and "5A" not in grade.upper() and "5a" not in grade:
                        continue
                    items.append(row)
                page += 1
                if page <= total_pages:
                    time.sleep(0.35)
    except Exception:
        logger.warning("MCT 5A catalog fetch failed", exc_info=True)
        return []
    logger.info("Fetched MCT 5A catalog for local update", extra={"count": len(items)})
    return items


def _place_needles(place: str) -> list[str]:
    place = (place or "").strip()
    if not place:
        return []
    needles: list[str] = [place]
    try:
        from smartflight.services.trip_discussion import CITY_ALIASES
    except Exception:
        return needles
    canonical = None
    lowered = place.lower()
    for alias, canon in CITY_ALIASES:
        if alias.lower() == lowered or canon.lower() == lowered:
            canonical = canon
            break
    if not canonical:
        return needles
    for alias, canon in CITY_ALIASES:
        if canon == canonical:
            if alias not in needles:
                needles.append(alias)
            if canon not in needles:
                needles.append(canon)
    return needles


def _filter_catalog(catalog: list[dict], *, query: str, destination: str) -> list[dict]:
    raw: list[str] = []
    for token in (query, destination):
        raw.extend(_place_needles(token))
    needles = []
    seen: set[str] = set()
    for token in raw:
        norm = _normalize(token)
        if norm and norm not in seen:
            seen.add(norm)
            needles.append(norm)
    if not needles:
        return list(catalog)

    scored: list[tuple[int, dict]] = []
    for item in catalog:
        name = _normalize(item.get("name"))
        region = _normalize(
            item.get("province")
            or item.get("provinceName")
            or item.get("city")
            or item.get("cityName")
            or item.get("region")
        )
        aliases = " ".join(_normalize(a) for a in (item.get("aliases") or []))
        blob = f"{name} {region} {aliases}"
        score = 0
        for needle in needles:
            if not needle:
                continue
            if needle in name:
                score += 5
            elif needle in region:
                score += 3
            elif needle in aliases:
                score += 4
            elif needle in blob:
                score += 1
            if len(needle) >= 2 and (needle[:2] in region or needle[:2] in name):
                score += 2
        if score:
            scored.append((score, item))
    scored.sort(key=lambda pair: (-pair[0], pair[1].get("name") or ""))
    return [item for _, item in scored]


def _normalize(value: object) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("省", "").replace("市", "").replace("自治区", "").replace("壮族", "")
    text = text.replace("维吾尔", "").replace("回族", "").replace("特别行政区", "")
    return re.sub(r"\s+", "", text)


def _region_token(destination: str) -> str:
    text = destination.strip()
    match = re.match(r"^([\u4e00-\u9fff]{2,8})", text)
    if match:
        return match.group(1)
    return text.split(",")[0].split(" ")[0]


def _normalize_year(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    years = re.findall(r"20\d{2}|19\d{2}", text)
    if years:
        return years[-1]
    return text


def _detail_url(item: dict, name: str) -> str:
    for key in ("url", "link", "detailUrl", "pcUrl", "contentUrl", "officialUrl"):
        value = item.get(key)
        if isinstance(value, str) and value.startswith("http"):
            return value
    content_id = item.get("id") or item.get("contentId") or item.get("directoryContentId") or item.get("mctContentId")
    if content_id:
        return f"https://www.mct.gov.cn/tourism/#/detail/{quote(str(content_id))}"
    if name:
        return f"{MCT_QUERY_APP}?name={quote(name)}"
    return MCT_PORTAL
