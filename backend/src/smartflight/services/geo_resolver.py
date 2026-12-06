"""Unified multi-source place resolution.

Architecture notes:
- Hard eligibility filters run before scoring and cannot be offset by score.
- Candidates are deduplicated by external entity id before margin/disambiguation.
- Nominatim HTTP failures are NOT cached as \"entity missing\".
- Wikipedia/Wikidata is a fallback recall source when Nominatim is unavailable or empty.
- Process-local rate limiting / single-flight only — not cross-worker global.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal, Sequence
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

NOMINATIM_URL = os.getenv("NOMINATIM_URL", "https://nominatim.openstreetmap.org/search").strip()
WIKI_API_EN = "https://en.wikipedia.org/w/api.php"
WIKI_API_ZH = "https://zh.wikipedia.org/w/api.php"
_MIN_INTERVAL_S = 1.05
_CACHE_MAX = 256
_ERROR_TTL_S = 30.0  # transient provider failures
_OK_TTL_S = 6 * 60 * 60
_ABS_SCORE_FLOOR = 0.35
_MARGIN_FLOOR = 0.08
# Identity evidence: name similarity must clear this separately from total score.
_NAME_EVIDENCE_FLOOR = 0.22

CoordinateRole = Literal["representative", "entrance", "centroid", "unknown"]
ResolutionStatus = Literal["resolved", "ambiguous", "unresolved"]
MapLinkKind = Literal["coordinate", "bbox", "search", "none"]
ExtentKind = Literal["point", "area", "compound"]
ProviderStatus = Literal["ok", "empty", "http_error", "timeout", "exception"]

_ATTRACTION_CLASSES = {
    ("tourism", "attraction"),
    ("tourism", "museum"),
    ("tourism", "gallery"),
    ("tourism", "zoo"),
    ("tourism", "theme_park"),
    ("tourism", "viewpoint"),
    ("tourism", "yes"),
    ("leisure", "park"),
    ("leisure", "garden"),
    ("leisure", "nature_reserve"),
    ("historic", "monument"),
    ("historic", "castle"),
    ("historic", "ruins"),
    ("natural", "peak"),
    ("natural", "water"),
    ("natural", "wood"),
    ("waterway", "river"),
    ("waterway", "stream"),
    ("waterway", "canal"),
    ("boundary", "protected_area"),
    ("place", "locality"),
}
_REJECT_CLASSES = {
    ("highway",),
    ("railway",),
    ("aeroway",),
    ("office",),
    ("shop",),
    ("amenity", "parking"),
    ("amenity", "toilets"),
    ("place", "country"),
    ("place", "state"),
    ("place", "region"),
    ("boundary", "administrative"),
}


@dataclass
class GeoPoint:
    lat: float
    lon: float


@dataclass
class ResolvedPlace:
    resolution_status: ResolutionStatus
    map_link_kind: MapLinkKind
    query_used: str
    display_name: str | None = None
    representative_point: GeoPoint | None = None
    bounding_box: tuple[float, float, float, float] | None = None
    entrance_points: list[GeoPoint] = field(default_factory=list)
    coordinate_role: CoordinateRole = "unknown"
    extent: ExtentKind = "point"
    source: str = "nominatim"
    external_ids: dict[str, str] = field(default_factory=dict)
    score: float | None = None  # matching score, not calibrated probability
    score_margin: float | None = None
    admin_tokens: list[str] = field(default_factory=list)
    osm_class: str | None = None
    osm_type: str | None = None
    fallback_query: str | None = None
    identity_status: str = "unverified"
    coordinate_status: str = "unverified"
    failure_stage: str | None = None
    provider_statuses: dict[str, str] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def lat(self) -> float | None:
        return self.representative_point.lat if self.representative_point else None

    @property
    def lon(self) -> float | None:
        return self.representative_point.lon if self.representative_point else None


@dataclass
class ProviderResponse:
    status: ProviderStatus
    rows: list[dict] = field(default_factory=list)
    http_status: int | None = None
    detail: str | None = None
    cached: bool = False


@dataclass
class _CacheEntry:
    expires_at: float
    response: ProviderResponse


class _ProcessRateLimiter:
    """Process-local spacing between outbound geo calls (not cross-worker)."""

    def __init__(self, min_interval_s: float = _MIN_INTERVAL_S) -> None:
        self._min_interval = min_interval_s
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._min_interval - (now - self._last)
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


_limiter = _ProcessRateLimiter()
_cache_lock = threading.Lock()
_cache: dict[str, _CacheEntry] = {}
_inflight_lock = threading.Lock()
_inflight: dict[str, threading.Event] = {}
_inflight_results: dict[str, ProviderResponse] = {}
_client_lock = threading.Lock()
_client: httpx.Client | None = None

GEO_METRICS = {
    "resolved": 0,
    "ambiguous": 0,
    "unresolved": 0,
    "nominatim_calls": 0,
    "nominatim_http_error": 0,
    "wikipedia_calls": 0,
    "cache_hit": 0,
}


def _user_agent() -> str:
    contact = (os.getenv("NOMINATIM_CONTACT") or "").strip()
    if not contact or "example.com" in contact.lower():
        # OSM policy requires a valid contact; example.com is rejected in practice (403).
        contact = "cs5260-smartflight@nus.edu.sg"
    return f"SmartFlight/1.0 (NUS CS5260 course project; contact={contact})"


def _get_client() -> httpx.Client:
    global _client
    with _client_lock:
        if _client is None or _client.headers.get("User-Agent") != _user_agent():
            if _client is not None:
                try:
                    _client.close()
                except Exception:
                    pass
            _client = httpx.Client(timeout=12.0, headers={"User-Agent": _user_agent()})
        return _client


def normalize_query(text: str) -> str:
    value = (text or "").strip()
    value = value.replace("\u3000", " ").replace("•", " ").replace("·", " ")
    value = re.sub(r"\s+", " ", value)
    return value


def resolve_place(
    queries: Sequence[str],
    *,
    anchor_queries: Sequence[str] = (),
    admin_hints: Sequence[str] = (),
    expect: Literal["attraction", "destination"] = "attraction",
    limit_per_query: int = 5,
    collect_trace: bool = False,
) -> ResolvedPlace:
    cleaned = [normalize_query(q) for q in queries if normalize_query(q)]
    trace: dict[str, Any] = {
        "queries": cleaned,
        "anchor_queries": [normalize_query(q) for q in anchor_queries if normalize_query(q)],
        "admin_hints": [normalize_query(h) for h in admin_hints if normalize_query(h)],
        "providers": {},
        "candidates": [],
        "deduped": [],
        "filters": [],
        "scores": [],
    }
    if not cleaned:
        return ResolvedPlace(
            resolution_status="unresolved",
            map_link_kind="none",
            query_used="",
            failure_stage="no_query",
            trace=trace if collect_trace else {},
        )

    hints = [normalize_query(h) for h in admin_hints if normalize_query(h)]
    provider_statuses: dict[str, str] = {}

    anchor = None
    anchor_source = None
    for aq in trace["anchor_queries"]:
        resp = _nominatim_search(aq, limit=1)
        provider_statuses["nominatim_anchor"] = resp.status
        if collect_trace:
            trace["providers"][f"nominatim_anchor:{aq}"] = {
                "status": resp.status,
                "http_status": resp.http_status,
                "detail": resp.detail,
                "cached": resp.cached,
                "count": len(resp.rows),
            }
        if resp.status == "ok" and resp.rows:
            try:
                anchor = GeoPoint(lat=float(resp.rows[0]["lat"]), lon=float(resp.rows[0]["lon"]))
                anchor_source = f"nominatim:{aq}"
                break
            except (KeyError, TypeError, ValueError):
                continue
        if resp.status == "ok" and not resp.rows:
            # try wikipedia for destination-like anchors
            wiki = _wikipedia_search(aq, limit=1)
            provider_statuses["wikipedia_anchor"] = wiki.status
            if wiki.status == "ok" and wiki.rows:
                try:
                    anchor = GeoPoint(lat=float(wiki.rows[0]["lat"]), lon=float(wiki.rows[0]["lon"]))
                    anchor_source = f"wikipedia:{aq}"
                    break
                except (KeyError, TypeError, ValueError):
                    continue

    if collect_trace:
        trace["anchor"] = {
            "point": {"lat": anchor.lat, "lon": anchor.lon} if anchor else None,
            "source": anchor_source,
        }

    raw_candidates: list[dict] = []
    nominatim_ok = False
    nominatim_http_blocked = False
    for query in cleaned:
        resp = _nominatim_search(query, limit=limit_per_query)
        provider_statuses["nominatim"] = resp.status
        if collect_trace:
            trace["providers"][f"nominatim:{query}"] = {
                "status": resp.status,
                "http_status": resp.http_status,
                "detail": resp.detail,
                "cached": resp.cached,
                "count": len(resp.rows),
            }
        if resp.status == "http_error":
            nominatim_http_blocked = True
        if resp.status == "ok":
            nominatim_ok = True
            for row in resp.rows:
                cand = _normalize_nominatim_row(row, query=query)
                raw_candidates.append(cand)
                if collect_trace:
                    trace["candidates"].append({**cand, "stage": "nominatim_raw"})

    def _append_wikipedia(stage: str) -> None:
        for query in cleaned[:3]:
            wiki = _wikipedia_search(query, limit=3)
            provider_statuses["wikipedia"] = wiki.status
            if collect_trace:
                trace["providers"][f"wikipedia:{stage}:{query}"] = {
                    "status": wiki.status,
                    "http_status": wiki.http_status,
                    "detail": wiki.detail,
                    "cached": wiki.cached,
                    "count": len(wiki.rows),
                }
            for row in wiki.rows:
                cand = _normalize_wikipedia_row(row, query=query)
                if expect == "attraction" and _is_admin_only_title(cand, hints):
                    if collect_trace:
                        trace["filters"].append(
                            {
                                "entity_id": cand.get("entity_id"),
                                "pass": False,
                                "reason": "wikipedia_admin_only_title",
                            }
                        )
                    continue
                raw_candidates.append(cand)
                if collect_trace:
                    trace["candidates"].append({**cand, "stage": f"wikipedia_{stage}"})

    # Progressive fallback: Wikipedia when Nominatim unavailable or yields no rows.
    if not raw_candidates:
        _append_wikipedia("recall")

    if not raw_candidates:
        stage = "provider_unavailable" if nominatim_http_blocked and not nominatim_ok else "recall_empty"
        return ResolvedPlace(
            resolution_status="unresolved",
            map_link_kind="none",
            query_used=cleaned[0],
            fallback_query=cleaned[0],
            failure_stage=stage,
            provider_statuses=provider_statuses,
            trace=trace if collect_trace else {},
        )

    def _select_survivors(cands: list[dict]) -> list[tuple[float, float, dict, str]]:
        deduped = _dedupe_candidates(cands)
        if collect_trace:
            trace["deduped"] = [
                {
                    "entity_id": c.get("entity_id"),
                    "display_name": c.get("display_name"),
                    "sources": c.get("sources"),
                }
                for c in deduped
            ]
        selected: list[tuple[float, float, dict, str]] = []
        for cand in deduped:
            ok, reason = _hard_filter_reason(cand, admin_hints=hints, expect=expect, anchor=anchor)
            if collect_trace:
                trace["filters"].append({"entity_id": cand.get("entity_id"), "pass": ok, "reason": reason})
            if not ok:
                continue
            total, parts = _score_parts(cand, admin_hints=hints, anchor=anchor, expect=expect)
            if collect_trace:
                trace["scores"].append({"entity_id": cand.get("entity_id"), "total": total, **parts})
            # Identity gate: insufficient name evidence cannot be rescued by distance/admin alone.
            if parts["name_score"] < _NAME_EVIDENCE_FLOOR and not parts.get("token_hit"):
                if collect_trace:
                    trace["filters"].append(
                        {
                            "entity_id": cand.get("entity_id"),
                            "pass": False,
                            "reason": "insufficient_name_evidence",
                        }
                    )
                continue
            if expect == "attraction" and not _non_admin_identity_hit(
                str(cand.get("query_used") or cleaned[0]),
                str(cand.get("display_name") or ""),
                list(hints) + list(trace.get("anchor_queries") or []),
            ):
                if collect_trace:
                    trace["filters"].append(
                        {
                            "entity_id": cand.get("entity_id"),
                            "pass": False,
                            "reason": "admin_only_identity",
                        }
                    )
                continue
            selected.append((total, parts["name_score"], cand, str(cand.get("query_used") or cleaned[0])))
        return selected

    survivors = _select_survivors(raw_candidates)
    # If Nominatim rows existed but none survived identity/filters, try Wikipedia before giving up.
    if not survivors and nominatim_ok:
        before = len(raw_candidates)
        _append_wikipedia("after_filter")
        if len(raw_candidates) > before:
            survivors = _select_survivors(raw_candidates)

    if not survivors:
        return ResolvedPlace(
            resolution_status="unresolved",
            map_link_kind="none",
            query_used=cleaned[0],
            fallback_query=cleaned[0],
            failure_stage="filtered_or_weak_identity",
            provider_statuses=provider_statuses,
            trace=trace if collect_trace else {},
        )

    survivors.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_total, best_name, best_cand, best_query = survivors[0]
    best_core = str(best_cand.get("display_name") or "").split(",")[0].strip().lower()
    # Same short feature name with different OSM fragments is not a competing identity.
    rival = next(
        (
            item
            for item in survivors[1:]
            if str(item[2].get("display_name") or "").split(",")[0].strip().lower() != best_core
        ),
        None,
    )
    second_total = rival[0] if rival else None
    margin = None if second_total is None else best_total - second_total

    # Single candidate still requires absolute evidence; do not accept on emptiness of competition alone.
    weak = best_total < _ABS_SCORE_FLOOR or (
        best_name < _NAME_EVIDENCE_FLOOR and not _token_overlap(best_query, str(best_cand.get("display_name") or ""))
    )
    # Competing identities only: close scores with distinct cores. Subfeatures of one
    # scenic query still pick the stronger name match instead of forcing search fallback.
    ambiguous = (
        not weak
        and rival is not None
        and second_total is not None
        and second_total >= _ABS_SCORE_FLOOR
        and margin is not None
        and margin < _MARGIN_FLOOR
        and _looks_distinct_identity(best_cand, rival[2], best_query)
    )
    if weak or ambiguous:
        return ResolvedPlace(
            resolution_status="ambiguous" if not weak else "unresolved",
            map_link_kind="none",
            query_used=best_query,
            display_name=str(best_cand.get("display_name") or ""),
            score=best_total,
            score_margin=margin,
            fallback_query=best_query,
            source=str(best_cand.get("source") or "unknown"),
            external_ids=dict(best_cand.get("external_ids") or {}),
            identity_status="ambiguous" if ambiguous else "weak",
            coordinate_status="unverified",
            failure_stage="ambiguous_margin" if ambiguous else "weak_score",
            provider_statuses=provider_statuses,
            admin_tokens=list(best_cand.get("admin_tokens") or []),
            osm_class=best_cand.get("osm_class"),
            osm_type=best_cand.get("osm_type"),
            trace=trace if collect_trace else {},
        )

    return _candidate_to_resolved(
        best_cand,
        query=best_query,
        score=best_total,
        margin=margin,
        provider_statuses=provider_statuses,
        trace=trace if collect_trace else {},
    )


def resolve_destination(query: str) -> ResolvedPlace:
    return resolve_place([query], expect="destination", limit_per_query=3)


def osm_map_url(place: ResolvedPlace | None, *, fallback_query: str | None = None) -> str | None:
    """Coordinate/bbox map URL only. Unresolved places return None (no fake OSM search success)."""
    if place is None:
        return None
    if place.map_link_kind == "coordinate" and place.representative_point:
        lat, lon = place.representative_point.lat, place.representative_point.lon
        return f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=15/{lat}/{lon}"
    if place.map_link_kind == "bbox" and place.bounding_box:
        south, north, west, east = place.bounding_box
        return (
            "https://www.openstreetmap.org/export/embed.html?"
            f"bbox={west}%2C{south}%2C{east}%2C{north}&layer=mapnik"
        )
    return None


def osm_search_url(query: str | None) -> str | None:
    """Optional separate search affordance — never treated as successful positioning."""
    q = (query or "").strip()
    return f"https://www.openstreetmap.org/search?query={quote(q)}" if q else None


def apply_resolution_to_card(card: dict, place: ResolvedPlace) -> dict:
    out = dict(card)
    out["geoStatus"] = place.resolution_status
    out["geoSource"] = place.source
    out["mapLinkKind"] = place.map_link_kind
    out["coordinateRole"] = place.coordinate_role
    out["geoScore"] = place.score
    out["geoScoreMargin"] = place.score_margin
    out["identityStatus"] = place.identity_status
    out["coordinateStatus"] = place.coordinate_status
    out["geoFailureStage"] = place.failure_stage
    if place.external_ids.get("osm"):
        out["osmId"] = place.external_ids["osm"]
        out["externalId"] = out.get("externalId") or place.external_ids["osm"]
    if place.external_ids.get("wikidata"):
        out["wikidataId"] = place.external_ids["wikidata"]
        out["externalId"] = out.get("externalId") or place.external_ids["wikidata"]
    if place.external_ids.get("wikipedia"):
        out["wikiPageId"] = place.external_ids["wikipedia"].split(":")[-1]
        out["wikipediaPageId"] = out.get("wikipediaPageId") or out["wikiPageId"]
    if place.resolution_status == "resolved" and place.representative_point:
        out["latitude"] = place.representative_point.lat
        out["longitude"] = place.representative_point.lon
        if place.bounding_box:
            out["boundingBox"] = list(place.bounding_box)
        out["mapUrl"] = osm_map_url(place)
        out["searchMapUrl"] = None
    elif place.resolution_status in {"ambiguous", "unresolved"}:
        out["latitude"] = None
        out["longitude"] = None
        out["mapUrl"] = None
        out["mapLinkKind"] = "none"
        out["searchMapUrl"] = osm_search_url(
            place.display_name or place.fallback_query or place.query_used or out.get("name")
        )
    else:
        out["mapUrl"] = osm_map_url(place)
    # Keep provenance even when coordinates are absent.
    if place.display_name:
        out["resolvedDisplayName"] = place.display_name
        out["wikipediaTitle"] = out.get("wikipediaTitle") or (
            place.display_name if place.source == "wikipedia" else out.get("wikipediaTitle")
        )
    return out


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def record_resolution(place: ResolvedPlace) -> None:
    key = place.resolution_status
    if key in GEO_METRICS:
        GEO_METRICS[key] += 1


def clear_geo_caches() -> None:
    with _cache_lock:
        _cache.clear()
    with _inflight_lock:
        _inflight.clear()
        _inflight_results.clear()


# --- providers -----------------------------------------------------------------


def _cache_get(key: str) -> ProviderResponse | None:
    with _cache_lock:
        entry = _cache.get(key)
        if not entry:
            return None
        if entry.expires_at < time.monotonic():
            _cache.pop(key, None)
            return None
        GEO_METRICS["cache_hit"] += 1
        cached = ProviderResponse(
            status=entry.response.status,
            rows=list(entry.response.rows),
            http_status=entry.response.http_status,
            detail=entry.response.detail,
            cached=True,
        )
        return cached


def _cache_put(key: str, response: ProviderResponse) -> None:
    ttl = _OK_TTL_S if response.status in {"ok", "empty"} else _ERROR_TTL_S
    # Never treat transport/policy failures as long-lived \"not found\".
    if response.status in {"http_error", "timeout", "exception"}:
        ttl = _ERROR_TTL_S
    with _cache_lock:
        if len(_cache) >= _CACHE_MAX:
            _cache.pop(next(iter(_cache)))
        _cache[key] = _CacheEntry(expires_at=time.monotonic() + ttl, response=response)


def _single_flight(key: str, producer) -> ProviderResponse:
    cached = _cache_get(key)
    if cached is not None:
        return cached

    leader = False
    event: threading.Event
    with _inflight_lock:
        if key in _inflight:
            event = _inflight[key]
        else:
            event = threading.Event()
            _inflight[key] = event
            leader = True

    if not leader:
        event.wait(timeout=20.0)
        with _inflight_lock:
            return _inflight_results.get(key) or ProviderResponse(status="empty", rows=[])

    try:
        response = producer()
        _cache_put(key, response)
        with _inflight_lock:
            _inflight_results[key] = response
        return response
    finally:
        with _inflight_lock:
            _inflight.pop(key, None)
            event.set()


def _nominatim_search(query: str, *, limit: int) -> ProviderResponse:
    key = f"nominatim|{query}|{limit}"

    def produce() -> ProviderResponse:
        GEO_METRICS["nominatim_calls"] += 1
        try:
            _limiter.wait()
            client = _get_client()
            response = client.get(
                NOMINATIM_URL,
                params={
                    "q": query,
                    "format": "json",
                    "limit": max(limit, 1),
                    "addressdetails": 1,
                },
            )
            if response.status_code == 403:
                GEO_METRICS["nominatim_http_error"] += 1
                return ProviderResponse(
                    status="http_error",
                    http_status=403,
                    detail="nominatim_access_denied",
                    rows=[],
                )
            if response.status_code >= 400:
                GEO_METRICS["nominatim_http_error"] += 1
                return ProviderResponse(
                    status="http_error",
                    http_status=response.status_code,
                    detail=response.text[:200],
                    rows=[],
                )
            payload = response.json() or []
            rows = [row for row in payload if isinstance(row, dict)]
            return ProviderResponse(status="ok" if rows else "empty", http_status=200, rows=rows)
        except httpx.TimeoutException as exc:
            return ProviderResponse(status="timeout", detail=str(exc), rows=[])
        except Exception as exc:
            logger.warning("Nominatim search failed", extra={"query": query}, exc_info=True)
            return ProviderResponse(status="exception", detail=f"{type(exc).__name__}: {exc}", rows=[])

    return _single_flight(key, produce)


def _wikipedia_search(query: str, *, limit: int = 3) -> ProviderResponse:
    key = f"wikipedia|{query}|{limit}"

    def produce() -> ProviderResponse:
        GEO_METRICS["wikipedia_calls"] += 1
        rows: list[dict] = []
        try:
            client = _get_client()
            for api in (WIKI_API_ZH, WIKI_API_EN):
                search = client.get(
                    api,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": max(limit, 1),
                        "format": "json",
                    },
                )
                if search.status_code >= 400:
                    continue
                hits = (search.json().get("query") or {}).get("search") or []
                if not hits:
                    continue
                pageids = "|".join(str(h["pageid"]) for h in hits[:limit] if h.get("pageid"))
                if not pageids:
                    continue
                detail = client.get(
                    api,
                    params={
                        "action": "query",
                        "prop": "coordinates|info|pageprops|extracts",
                        "exintro": 1,
                        "explaintext": 1,
                        "exlimit": limit,
                        "pageids": pageids,
                        "inprop": "url",
                        "format": "json",
                    },
                )
                if detail.status_code >= 400:
                    continue
                pages = (detail.json().get("query") or {}).get("pages") or {}
                for page in pages.values():
                    coords = (page.get("coordinates") or [{}])[0]
                    lat, lon = coords.get("lat"), coords.get("lon")
                    if lat is None or lon is None:
                        continue
                    title = page.get("title") or ""
                    if title.lower().startswith(("list of", "index of", "disambiguation")):
                        continue
                    if "disambiguation" in (page.get("pageprops") or {}):
                        continue
                    rows.append(
                        {
                            "pageid": page.get("pageid"),
                            "title": title,
                            "lat": lat,
                            "lon": lon,
                            "url": page.get("fullurl"),
                            "wikidata": (page.get("pageprops") or {}).get("wikibase_item"),
                            "extract": (page.get("extract") or "")[:240],
                            "api": api,
                        }
                    )
                if rows:
                    break
            return ProviderResponse(status="ok" if rows else "empty", http_status=200, rows=rows)
        except httpx.TimeoutException as exc:
            return ProviderResponse(status="timeout", detail=str(exc), rows=[])
        except Exception as exc:
            logger.warning("Wikipedia search failed", extra={"query": query}, exc_info=True)
            return ProviderResponse(status="exception", detail=f"{type(exc).__name__}: {exc}", rows=[])

    return _single_flight(key, produce)


# --- candidate normalize / dedupe / score --------------------------------------


def _normalize_nominatim_row(row: dict, *, query: str) -> dict:
    osm_type = str(row.get("osm_type") or "")
    osm_id = str(row.get("osm_id") or "")
    entity_id = f"osm:{osm_type}/{osm_id}" if osm_id else f"nominatim:{row.get('place_id')}"
    return {
        "entity_id": entity_id,
        "display_name": str(row.get("display_name") or ""),
        "lat": row.get("lat"),
        "lon": row.get("lon"),
        "bbox": row.get("boundingbox"),
        "osm_class": str(row.get("class") or "") or None,
        "osm_type": str(row.get("type") or "") or None,
        "admin_tokens": _admin_tokens(row),
        "address": row.get("address") if isinstance(row.get("address"), dict) else {},
        "source": "nominatim",
        "sources": ["nominatim"],
        "external_ids": {"osm": f"{osm_type}/{osm_id}"} if osm_id else {},
        "query_used": query,
        "raw_names": [str(row.get("display_name") or "").split(",")[0].strip()],
    }


def _normalize_wikipedia_row(row: dict, *, query: str) -> dict:
    pageid = row.get("pageid")
    wikidata = row.get("wikidata")
    entity_id = f"wikidata:{wikidata}" if wikidata else f"wikipedia:{pageid}"
    external = {}
    if wikidata:
        external["wikidata"] = str(wikidata)
    if pageid:
        external["wikipedia"] = f"page:{pageid}"
    return {
        "entity_id": entity_id,
        "display_name": str(row.get("title") or ""),
        "lat": row.get("lat"),
        "lon": row.get("lon"),
        "bbox": None,
        "osm_class": None,
        "osm_type": None,
        "admin_tokens": [],
        "address": {},
        "source": "wikipedia",
        "sources": ["wikipedia"],
        "external_ids": external,
        "query_used": query,
        "raw_names": [str(row.get("title") or "")],
        "extract": row.get("extract"),
        "url": row.get("url"),
    }


def _dedupe_candidates(rows: list[dict]) -> list[dict]:
    """Merge hits that share a reliable external id; do not merge on name alone."""
    by_id: dict[str, dict] = {}
    order: list[str] = []
    for row in rows:
        entity_id = str(row.get("entity_id") or "")
        if not entity_id:
            # Fallback synthetic id per lat/lon to avoid inventing merges.
            entity_id = f"coord:{row.get('lat')}:{row.get('lon')}:{row.get('display_name')}"
            row = dict(row)
            row["entity_id"] = entity_id
        if entity_id not in by_id:
            by_id[entity_id] = dict(row)
            by_id[entity_id]["sources"] = list(row.get("sources") or [])
            by_id[entity_id]["raw_names"] = list(row.get("raw_names") or [])
            by_id[entity_id]["queries"] = [row.get("query_used")]
            order.append(entity_id)
            continue
        existing = by_id[entity_id]
        for src in row.get("sources") or []:
            if src not in existing["sources"]:
                existing["sources"].append(src)
        for name in row.get("raw_names") or []:
            if name and name not in existing["raw_names"]:
                existing["raw_names"].append(name)
        existing["queries"] = list(existing.get("queries") or []) + [row.get("query_used")]
        # Prefer nominatim geometry when both present.
        if existing.get("source") != "nominatim" and row.get("source") == "nominatim":
            for key in ("lat", "lon", "bbox", "osm_class", "osm_type", "admin_tokens", "address"):
                if row.get(key) is not None:
                    existing[key] = row.get(key)
            existing["source"] = "nominatim"
            existing["external_ids"] = {**existing.get("external_ids", {}), **(row.get("external_ids") or {})}
        else:
            existing["external_ids"] = {**existing.get("external_ids", {}), **(row.get("external_ids") or {})}
    return [by_id[eid] for eid in order]


def _hard_filter_reason(
    cand: dict,
    *,
    admin_hints: Sequence[str],
    expect: str,
    anchor: GeoPoint | None,
) -> tuple[bool, str]:
    osm_class = str(cand.get("osm_class") or "").lower()
    osm_type = str(cand.get("osm_type") or "").lower()
    if expect == "attraction":
        for rejected in _REJECT_CLASSES:
            if len(rejected) == 1 and osm_class == rejected[0]:
                if osm_class == "boundary" and osm_type in {"protected_area", "national_park"}:
                    continue
                if osm_class == "boundary" and osm_type == "administrative":
                    return False, "reject_administrative_boundary"
                if osm_class != "boundary":
                    return False, f"reject_class:{osm_class}"
            if len(rejected) == 2 and osm_class == rejected[0] and osm_type == rejected[1]:
                return False, f"reject_type:{osm_class}/{osm_type}"

    if admin_hints:
        conflict = _admin_conflict_from_tokens(list(cand.get("admin_tokens") or []), admin_hints)
        if conflict is True:
            if _looks_area_candidate(cand) and anchor is not None:
                try:
                    lat, lon = float(cand["lat"]), float(cand["lon"])
                    # Soft geometric compatibility only for known areas; not a universal truth radius.
                    if haversine_km(anchor.lat, anchor.lon, lat, lon) <= 250:
                        return True, "admin_conflict_but_area_near_anchor"
                except (KeyError, TypeError, ValueError):
                    return False, "admin_conflict"
            if _looks_area_candidate(cand) and not anchor:
                return True, "admin_conflict_but_area_no_anchor"
            # Wikipedia often lacks admin tokens — treat missing separately.
            if not cand.get("admin_tokens"):
                return True, "admin_unknown"
            return False, "admin_conflict"
    return True, "ok"


def _admin_conflict_from_tokens(tokens: list[str], hints: Sequence[str]) -> bool | None:
    blob = " ".join(tokens).lower()
    if not blob.strip():
        return None
    for hint in hints:
        token = hint.lower().strip()
        if not token:
            continue
        compact_hint = re.sub(r"(省|市|自治区|壮族|维吾尔|回族|特别行政区)", "", token)
        if token in blob or (compact_hint and compact_hint in blob):
            return False
    return True


def _admin_tokens(row: dict) -> list[str]:
    address = row.get("address") if isinstance(row.get("address"), dict) else {}
    keys = ("city", "town", "municipality", "county", "state", "province", "region", "country")
    tokens = [str(address.get(k)) for k in keys if address.get(k)]
    if not tokens:
        return []
    display = str(row.get("display_name") or "")
    if display:
        tokens.extend(part.strip() for part in display.split(",") if part.strip())
    return tokens


def _looks_area_candidate(cand: dict) -> bool:
    osm_type = str(cand.get("osm_type") or "").lower()
    osm_class = str(cand.get("osm_class") or "").lower()
    if osm_class in {"natural", "leisure", "boundary"}:
        return True
    if osm_type in {"protected_area", "national_park", "park", "nature_reserve", "river", "water"}:
        return True
    bbox = cand.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            south, north, west, east = map(float, bbox)
            if abs(north - south) > 0.05 or abs(east - west) > 0.05:
                return True
        except (TypeError, ValueError):
            return False
    return False


def _score_parts(
    cand: dict,
    *,
    admin_hints: Sequence[str],
    anchor: GeoPoint | None,
    expect: str,
) -> tuple[float, dict]:
    query = str(cand.get("query_used") or "")
    names = list(cand.get("raw_names") or []) or [str(cand.get("display_name") or "")]
    name_score = max(SequenceMatcher(None, query.lower(), name.lower()).ratio() for name in names)
    token_hit = any(
        _token_overlap(query, name) for name in names
    )
    score = 0.55 * name_score
    if token_hit:
        score += 0.08

    osm_class = str(cand.get("osm_class") or "").lower()
    osm_type = str(cand.get("osm_type") or "").lower()
    type_bonus = 0.0
    if expect == "attraction" and (osm_class, osm_type) in _ATTRACTION_CLASSES:
        type_bonus = 0.2
    elif expect == "destination" and osm_class in {"place", "boundary"}:
        type_bonus = 0.2
    score += type_bonus

    admin_bonus = 0.0
    conflict = _admin_conflict_from_tokens(list(cand.get("admin_tokens") or []), admin_hints) if admin_hints else None
    if conflict is False:
        admin_bonus = 0.15
        score += admin_bonus

    dist_bonus = 0.0
    if anchor is not None:
        try:
            lat, lon = float(cand["lat"]), float(cand["lon"])
            dist = haversine_km(anchor.lat, anchor.lon, lat, lon)
            if dist <= 30:
                dist_bonus = 0.15
            elif dist <= 120:
                dist_bonus = 0.08
            elif dist <= 250:
                dist_bonus = 0.02
            else:
                dist_bonus = -0.2
            score += dist_bonus
        except (KeyError, TypeError, ValueError):
            pass

    total = max(0.0, min(score, 1.0))
    return total, {
        "name_score": name_score,
        "token_hit": token_hit,
        "type_bonus": type_bonus,
        "admin_bonus": admin_bonus,
        "dist_bonus": dist_bonus,
    }


def _token_overlap(query: str, name: str) -> bool:
    q_raw = (query or "").lower().strip()
    n_raw = (name or "").lower().strip()
    name_core = n_raw.split(",")[0].strip()
    # Contiguous core containment (handles CN official titles vs short map names).
    if len(name_core) >= 2 and (name_core in q_raw or q_raw in name_core):
        return True
    latin = re.findall(r"[a-z0-9]{3,}", q_raw)
    if any(token in n_raw for token in latin):
        return True
    # Chinese bigrams from the query that appear in the candidate core name.
    cn = re.findall(r"[\u4e00-\u9fff]{2,}", q_raw)
    for block in cn:
        for i in range(len(block) - 1):
            bigram = block[i : i + 2]
            if bigram in name_core:
                return True
    return False


def _is_admin_only_title(cand: dict, hints: Sequence[str]) -> bool:
    """Reject Wikipedia hits that are only the destination city/region page."""
    title = str(cand.get("display_name") or "").strip()
    if not title:
        return False
    compact_title = re.sub(r"(省|市|自治区|壮族|维吾尔|回族|特别行政区)", "", title)
    title_l = title.lower()
    for hint in hints:
        token = (hint or "").strip()
        if not token:
            continue
        compact_hint = re.sub(r"(省|市|自治区|壮族|维吾尔|回族|特别行政区)", "", token)
        if title == token or compact_title == compact_hint or title_l == token.lower():
            return True
        # English destination page vs Chinese hint (Guilin ↔ 桂林)
        if len(compact_hint) >= 2 and compact_hint.lower() in title_l:
            if title_l in {compact_hint.lower(), token.lower()}:
                return True
    return False


def _looks_distinct_identity(best: dict, rival: dict, query: str) -> bool:
    """True when rival appears to be a different place, not an alias/subfeature of best."""
    best_core = str(best.get("display_name") or "").split(",")[0].strip().lower()
    rival_core = str(rival.get("display_name") or "").split(",")[0].strip().lower()
    if not best_core or not rival_core or best_core == rival_core:
        return False
    if best_core in rival_core or rival_core in best_core:
        return False
    q = (query or "").lower()
    if best_core in q and rival_core in q:
        return False
    # Compound official titles often join components with spaces/bullets; matching different
    # segments of one query is not a competing alternate destination.
    segments = [s for s in re.split(r"[\s•·,，]+", q) if len(s) >= 2]
    best_hit = any(_token_overlap(seg, best_core) or best_core in seg for seg in segments)
    rival_hit = any(_token_overlap(seg, rival_core) or rival_core in seg for seg in segments)
    if best_hit and rival_hit:
        return False
    return True


def _non_admin_identity_hit(query: str, name: str, hints: Sequence[str]) -> bool:
    """Attraction identity must match a non-admin fragment of the query."""
    q = (query or "").strip()
    name_core = (name or "").split(",")[0].strip()
    if not q or not name_core:
        return False
    admin_bits: set[str] = set()
    for hint in hints:
        token = (hint or "").strip()
        if not token:
            continue
        admin_bits.add(token)
        admin_bits.add(re.sub(r"(省|市|自治区|壮族|维吾尔|回族|特别行政区)", "", token))
        admin_bits.add(token.lower())
        # Common English destination tokens derived from Latin letters in hints/anchors.
        for latin in re.findall(r"[A-Za-z]{3,}", token):
            admin_bits.add(latin.lower())
    # Expand known EN↔CN destination aliases without per-scenic branching.
    try:
        from smartflight.services.trip_discussion import CITY_ALIASES

        lowered = {b.lower() for b in admin_bits}
        for alias, canon in CITY_ALIASES:
            if alias.lower() in lowered or canon.lower() in lowered:
                admin_bits.add(alias)
                admin_bits.add(canon)
                admin_bits.add(alias.lower())
                admin_bits.add(canon.lower())
    except Exception:
        pass

    name_l = name_core.lower()
    if name_l in {b.lower() for b in admin_bits if b}:
        return False

    # Remove admin phrases from query for evidence.
    evidence = q
    for bit in sorted((b for b in admin_bits if b), key=len, reverse=True):
        evidence = re.sub(re.escape(bit), " ", evidence, flags=re.I)
    evidence = re.sub(r"\s+", " ", evidence).strip(" ,，")
    if len(evidence) < 2:
        # Query was only admin text — allow ordinary token overlap.
        return _token_overlap(q, name_core)
    if _token_overlap(evidence, name_core):
        return True
    for token in re.findall(r"[A-Za-z]{3,}", evidence):
        if token.lower() in name_l:
            return True
    return False


def _candidate_to_resolved(
    cand: dict,
    *,
    query: str,
    score: float,
    margin: float | None,
    provider_statuses: dict[str, str],
    trace: dict,
) -> ResolvedPlace:
    try:
        point = GeoPoint(lat=float(cand["lat"]), lon=float(cand["lon"]))
    except (KeyError, TypeError, ValueError):
        return ResolvedPlace(
            resolution_status="unresolved",
            map_link_kind="none",
            query_used=query,
            fallback_query=query,
            score=score,
            score_margin=margin,
            failure_stage="missing_coordinates",
            provider_statuses=provider_statuses,
            source=str(cand.get("source") or "unknown"),
            external_ids=dict(cand.get("external_ids") or {}),
            identity_status="matched_without_coords",
            coordinate_status="missing",
            trace=trace,
        )

    bbox = None
    raw_bbox = cand.get("bbox")
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        try:
            south, north, west, east = map(float, raw_bbox)
            bbox = (south, north, west, east)
        except (TypeError, ValueError):
            bbox = None

    extent: ExtentKind = "area" if _looks_area_candidate(cand) else "point"
    map_kind: MapLinkKind = "bbox" if extent == "area" and bbox else "coordinate"
    return ResolvedPlace(
        resolution_status="resolved",
        map_link_kind=map_kind,
        query_used=query,
        display_name=str(cand.get("display_name") or ""),
        representative_point=point,
        bounding_box=bbox,
        entrance_points=[],
        coordinate_role="representative",
        extent=extent,
        source=str(cand.get("source") or "unknown"),
        external_ids=dict(cand.get("external_ids") or {}),
        score=score,
        score_margin=margin,
        admin_tokens=list(cand.get("admin_tokens") or []),
        osm_class=cand.get("osm_class"),
        osm_type=cand.get("osm_type"),
        fallback_query=query,
        identity_status="verified",
        coordinate_status="verified_representative",
        provider_statuses=provider_statuses,
        trace=trace,
    )
