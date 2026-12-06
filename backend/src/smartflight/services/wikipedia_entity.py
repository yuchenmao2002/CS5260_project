"""Wikipedia-first entity resolution for scenic / attraction cards.

Responsibilities:
- Search Wikipedia (zh/en) for article candidates.
- Match official catalog names to real candidates (not first-hit only).
- Prefer MediaWiki prop=coordinates, then Wikidata P625.
- Produce one entity that drives both wikiUrl and mapUrl.
- Nominatim is intentionally out of scope here (caller may fall back).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from threading import Lock
from typing import Any, Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

WIKI_API_ZH = "https://zh.wikipedia.org/w/api.php"
WIKI_API_EN = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "SmartFlight/1.0 (NUS CS5260 course project; contact=cs5260-smartflight@nus.edu.sg)"

EntityRelation = Literal["exact", "component", "related", "unresolved"]
CoordSource = Literal["wikipedia", "wikidata", "none"]

_client_lock = Lock()
_client: httpx.Client | None = None
_cache_lock = Lock()
_search_cache: dict[str, tuple[float, list[dict]]] = {}
_page_cache: dict[str, tuple[float, dict]] = {}
_wd_cache: dict[str, tuple[float, list[tuple[float, float]]]] = {}
_CACHE_TTL_S = 6 * 60 * 60

WIKI_METRICS = {
    "search_calls": 0,
    "page_calls": 0,
    "wikidata_calls": 0,
    "resolved_wikipedia_coords": 0,
    "resolved_wikidata_coords": 0,
    "component_fallback": 0,
    "unresolved": 0,
    "llm_match_calls": 0,
    "nominatim_skipped": 0,
}


@dataclass
class WikiCandidate:
    page_id: int
    title: str
    lang: str
    url: str | None = None
    extract: str = ""
    wikidata_id: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    score: float = 0.0
    relation_hint: EntityRelation = "related"


@dataclass
class WikiEntityMatch:
    relation: EntityRelation
    official_name: str
    wikipedia_title: str | None = None
    wikipedia_page_id: int | None = None
    wikipedia_lang: str | None = None
    wiki_url: str | None = None
    wikidata_id: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    coordinate_source: CoordSource = "none"
    coordinate_role: str = "unknown"
    map_target_label: str | None = None
    map_target_title: str | None = None
    extract: str = ""
    candidates: list[WikiCandidate] = field(default_factory=list)
    used_nominatim: bool = False
    failure_reason: str | None = None

    @property
    def has_coordinates(self) -> bool:
        return self.latitude is not None and self.longitude is not None


class _LLMWikiPick(BaseModel):
    page_id: int | None = None
    relation: EntityRelation = "unresolved"
    reason: str = ""
    map_target_page_id: int | None = Field(
        default=None,
        description="Optional component page id when the scenic area itself has no article coords",
    )


def _get_client() -> httpx.Client:
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client(timeout=15.0, headers={"User-Agent": USER_AGENT})
        return _client


def clear_wikipedia_caches() -> None:
    with _cache_lock:
        _search_cache.clear()
        _page_cache.clear()
        _wd_cache.clear()


def split_official_name(name: str) -> list[str]:
    """Split compound official scenic titles into searchable segments."""
    text = (name or "").strip()
    text = re.sub(r"\s*5A\s*$", "", text, flags=re.I)
    text = re.sub(r"国家5A级旅游景区", "", text)
    parts = re.split(r"[•·/／、,，]+", text)
    segments: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        segments.append(part)
        # Drop leading admin prefix: 桂林市两江四湖 → 两江四湖
        stripped = re.sub(
            r"^[\u4e00-\u9fff]{2,10}(?:市|地区|自治州|盟|县|区)",
            "",
            part,
        ).strip()
        if stripped and stripped != part:
            segments.append(stripped)
        # Soften trailing designation words for recall only.
        soft = re.sub(r"(风景区|景区|名胜区|旅游区)$", "", stripped or part).strip()
        if soft and soft not in segments and len(soft) >= 2:
            segments.append(soft)
    # Deduplicate preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for seg in segments:
        if seg not in seen:
            seen.add(seg)
            out.append(seg)
    return out


def resolve_wikipedia_entity(
    official_name: str,
    *,
    region: str | None = None,
    admin_hints: list[str] | None = None,
    allow_llm: bool = True,
) -> WikiEntityMatch:
    """Resolve one official scenic / attraction name to a Wikipedia entity + coords."""
    name = (official_name or "").strip()
    if not name:
        WIKI_METRICS["unresolved"] += 1
        return WikiEntityMatch(relation="unresolved", official_name="", failure_reason="empty_name")

    hints = [h for h in (admin_hints or []) if h]
    if region and region not in hints:
        hints.append(region)
    city = _city_prefix(name)
    if city and city not in hints:
        hints.append(city)

    queries = _search_queries(name, region=region)
    raw_candidates = _collect_candidates(queries, limit_per_query=5)
    if not raw_candidates:
        WIKI_METRICS["unresolved"] += 1
        return WikiEntityMatch(
            relation="unresolved",
            official_name=name,
            failure_reason="no_wikipedia_hits",
            used_nominatim=False,
        )

    scored = [_score_candidate(c, official_name=name, hints=hints) for c in raw_candidates]
    scored.sort(key=lambda c: c.score, reverse=True)
    # Drop obvious admin / list pages unless they are the only hits.
    filtered = [c for c in scored if not _is_noise_title(c.title, hints)]
    pool = filtered or scored

    primary = _pick_primary(pool, official_name=name, hints=hints, allow_llm=allow_llm)
    if primary is None:
        WIKI_METRICS["unresolved"] += 1
        return WikiEntityMatch(
            relation="unresolved",
            official_name=name,
            failure_reason="no_confident_match",
            candidates=pool[:8],
        )

    # Enrich chosen page details (coords / qid / extract) if sparse.
    primary = _hydrate_candidate(primary)
    relation = primary.relation_hint
    lat, lon, coord_source = _coords_for_candidate(primary)

    map_target = primary
    map_label = None
    if lat is None:
        component = _best_component_with_coords(pool, official_name=name, hints=hints, primary=primary)
        if component is not None:
            component = _hydrate_candidate(component)
            clat, clon, csrc = _coords_for_candidate(component)
            if clat is not None:
                lat, lon, coord_source = clat, clon, csrc
                map_target = component
                relation = "component"
                map_label = f"地图定位：{component.title}"
                WIKI_METRICS["component_fallback"] += 1

    match = WikiEntityMatch(
        relation=relation if lat is not None or relation != "unresolved" else "related",
        official_name=name,
        wikipedia_title=primary.title,
        wikipedia_page_id=primary.page_id,
        wikipedia_lang=primary.lang,
        wiki_url=primary.url or _canonical_wiki_url(primary.lang, primary.title),
        wikidata_id=primary.wikidata_id or map_target.wikidata_id,
        latitude=lat,
        longitude=lon,
        coordinate_source=coord_source,
        coordinate_role="representative" if relation != "component" else "representative",
        map_target_label=map_label,
        map_target_title=map_target.title if relation == "component" else primary.title,
        extract=(primary.extract or map_target.extract or "")[:400],
        candidates=pool[:8],
        used_nominatim=False,
    )
    if match.has_coordinates:
        if coord_source == "wikipedia":
            WIKI_METRICS["resolved_wikipedia_coords"] += 1
        elif coord_source == "wikidata":
            WIKI_METRICS["resolved_wikidata_coords"] += 1
        if relation == "component" and not match.map_target_label:
            match.map_target_label = f"地图定位：{match.map_target_title}"
    else:
        # Entity matched but no reliable coordinates — do not invent Nominatim here.
        WIKI_METRICS["unresolved"] += 1
        match.failure_reason = "matched_without_coordinates"
        WIKI_METRICS["nominatim_skipped"] += 1
    return match


def apply_wiki_entity_to_card(card: dict, match: WikiEntityMatch) -> dict:
    """Write unified wiki + map fields onto an attraction card."""
    out = dict(card)
    out["entityRelation"] = match.relation
    out["wikipediaTitle"] = match.wikipedia_title
    out["wikipediaPageId"] = str(match.wikipedia_page_id) if match.wikipedia_page_id else None
    out["wikiPageId"] = out["wikipediaPageId"]
    out["wikidataId"] = match.wikidata_id
    out["mapTargetLabel"] = match.map_target_label
    out["mapTargetTitle"] = match.map_target_title
    out["coordinateSource"] = match.coordinate_source
    out["usedNominatim"] = False

    # Durable aliases for selection binding — prefer Wikipedia titles over string surgery.
    alias_rows: list[str] = []
    for value in (
        out.get("name"),
        match.official_name,
        match.wikipedia_title,
        match.map_target_title,
        match.map_target_label,
    ):
        if isinstance(value, str) and value.strip():
            alias_rows.append(value.strip())
    for value in out.get("aliases") or out.get("nameAliases") or []:
        if isinstance(value, str) and value.strip():
            alias_rows.append(value.strip())
    # Search segments are stored as aliases at ingest time (not re-derived at bind time).
    for seg in split_official_name(str(out.get("name") or match.official_name or "")):
        if seg:
            alias_rows.append(seg)
    seen_alias: set[str] = set()
    aliases: list[str] = []
    for row in alias_rows:
        key = row.strip().lower()
        if not key or key in seen_alias:
            continue
        seen_alias.add(key)
        aliases.append(row.strip())
    out["aliases"] = aliases
    out["nameAliases"] = aliases

    if match.wiki_url:
        out["wikiUrl"] = match.wiki_url
    if match.extract and not (out.get("summary") or "").strip():
        out["summary"] = match.extract
    elif match.extract and out.get("is5A"):
        # Keep official 5A summary; append short wiki blurb only when empty extract path above misses.
        pass

    if match.wikidata_id:
        out["externalId"] = out.get("externalId") or f"wikidata:{match.wikidata_id}"
    elif match.wikipedia_page_id:
        out["externalId"] = out.get("externalId") or f"wikipedia:{match.wikipedia_page_id}"

    if match.has_coordinates:
        out["latitude"] = match.latitude
        out["longitude"] = match.longitude
        out["geoStatus"] = "resolved"
        out["geoSource"] = match.coordinate_source
        out["mapLinkKind"] = "coordinate"
        out["coordinateRole"] = (
            "representative" if match.relation != "component" else "representative"
        )
        if match.relation == "component":
            out["coordinateRole"] = "representative"
            out["extentKind"] = "compound"
        out["mapUrl"] = (
            f"https://www.openstreetmap.org/?mlat={match.latitude}&mlon={match.longitude}"
            f"#map=15/{match.latitude}/{match.longitude}"
        )
        out["searchMapUrl"] = None
    else:
        out["latitude"] = None
        out["longitude"] = None
        out["geoStatus"] = "unresolved" if match.relation == "unresolved" else "ambiguous"
        out["geoSource"] = "wikipedia" if match.wikipedia_page_id else None
        out["mapLinkKind"] = "none"
        out["coordinateRole"] = "unknown"
        out["mapUrl"] = None
        # Optional separate search affordance — never treated as successful positioning.
        q = match.wikipedia_title or match.official_name
        out["searchMapUrl"] = (
            f"https://www.openstreetmap.org/search?query={quote(q)}" if q else None
        )
    return out


def coordinate_map_url(lat: float, lon: float) -> str:
    return f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=15/{lat}/{lon}"


# --- internals -----------------------------------------------------------------


def _search_queries(name: str, *, region: str | None) -> list[str]:
    queries: list[str] = []
    for seg in split_official_name(name):
        if seg not in queries:
            queries.append(seg)
        if region:
            combo = f"{seg} {region}"
            if combo not in queries:
                queries.append(combo)
    # Cap recall budget.
    return queries[:6]


def _collect_candidates(queries: list[str], *, limit_per_query: int) -> list[WikiCandidate]:
    by_key: dict[str, WikiCandidate] = {}
    for query in queries:
        for api, lang in ((WIKI_API_ZH, "zh"), (WIKI_API_EN, "en")):
            rows = _wikipedia_search(api, lang, query, limit=limit_per_query)
            for row in rows:
                key = f"{lang}:{row.page_id}"
                existing = by_key.get(key)
                if existing is None:
                    by_key[key] = row
                else:
                    # Prefer row that already has coordinates / richer extract.
                    if existing.latitude is None and row.latitude is not None:
                        by_key[key] = row
                    elif len(row.extract or "") > len(existing.extract or ""):
                        existing.extract = row.extract
                        if row.wikidata_id and not existing.wikidata_id:
                            existing.wikidata_id = row.wikidata_id
                        if row.url and not existing.url:
                            existing.url = row.url
    return list(by_key.values())


def _wikipedia_search(api: str, lang: str, query: str, *, limit: int) -> list[WikiCandidate]:
    cache_key = f"search|{lang}|{query}|{limit}"
    with _cache_lock:
        hit = _search_cache.get(cache_key)
        if hit and hit[0] > time.monotonic():
            return [WikiCandidate(**c) for c in hit[1]]

    WIKI_METRICS["search_calls"] += 1
    client = _get_client()
    try:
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
            return []
        hits = (search.json().get("query") or {}).get("search") or []
        if not hits:
            return []
        pageids = [str(h["pageid"]) for h in hits[:limit] if h.get("pageid")]
        pages = _fetch_pages(api, lang, pageids)
        out = list(pages.values())
        with _cache_lock:
            # Store as dicts for cache simplicity.
            _search_cache[cache_key] = (
                time.monotonic() + _CACHE_TTL_S,
                [c.__dict__.copy() for c in out],
            )
        return out
    except Exception:
        logger.warning("Wikipedia search failed", extra={"query": query, "lang": lang}, exc_info=True)
        return []


def _fetch_pages(api: str, lang: str, pageids: list[str]) -> dict[int, WikiCandidate]:
    if not pageids:
        return {}
    missing: list[str] = []
    result: dict[int, WikiCandidate] = {}
    with _cache_lock:
        for pid in pageids:
            key = f"page|{lang}|{pid}"
            hit = _page_cache.get(key)
            if hit and hit[0] > time.monotonic():
                data = hit[1]
                result[int(pid)] = WikiCandidate(**data)
            else:
                missing.append(pid)
    if not missing:
        return result

    WIKI_METRICS["page_calls"] += 1
    client = _get_client()
    try:
        detail = client.get(
            api,
            params={
                "action": "query",
                "prop": "coordinates|info|pageprops|extracts",
                "exintro": 1,
                "explaintext": 1,
                "exlimit": len(missing),
                "pageids": "|".join(missing),
                "inprop": "url",
                "format": "json",
            },
        )
        if detail.status_code >= 400:
            return result
        pages = (detail.json().get("query") or {}).get("pages") or {}
        for page in pages.values():
            if page.get("missing") is not None:
                continue
            page_id = page.get("pageid")
            if not page_id:
                continue
            props = page.get("pageprops") or {}
            if "disambiguation" in props:
                continue
            title = page.get("title") or ""
            if title.lower().startswith(("list of", "index of")) or title.endswith("列表"):
                continue
            coords = (page.get("coordinates") or [{}])[0]
            lat = coords.get("lat")
            lon = coords.get("lon")
            cand = WikiCandidate(
                page_id=int(page_id),
                title=title,
                lang=lang,
                url=page.get("fullurl") or _canonical_wiki_url(lang, title),
                extract=(page.get("extract") or "")[:400],
                wikidata_id=props.get("wikibase_item"),
                latitude=float(lat) if lat is not None else None,
                longitude=float(lon) if lon is not None else None,
            )
            result[int(page_id)] = cand
            with _cache_lock:
                _page_cache[f"page|{lang}|{page_id}"] = (
                    time.monotonic() + _CACHE_TTL_S,
                    cand.__dict__.copy(),
                )
    except Exception:
        logger.warning("Wikipedia page fetch failed", extra={"lang": lang}, exc_info=True)
    return result


def _hydrate_candidate(cand: WikiCandidate) -> WikiCandidate:
    api = WIKI_API_ZH if cand.lang == "zh" else WIKI_API_EN
    pages = _fetch_pages(api, cand.lang, [str(cand.page_id)])
    fresh = pages.get(cand.page_id)
    if fresh is None:
        return cand
    # Preserve match scoring / relation from the already-scored candidate.
    fresh.score = cand.score
    fresh.relation_hint = cand.relation_hint
    if not fresh.extract and cand.extract:
        fresh.extract = cand.extract
    return fresh


def _wikidata_coordinates(qid: str) -> list[tuple[float, float]]:
    if not qid:
        return []
    with _cache_lock:
        hit = _wd_cache.get(qid)
        if hit and hit[0] > time.monotonic():
            return list(hit[1])

    WIKI_METRICS["wikidata_calls"] += 1
    client = _get_client()
    try:
        response = client.get(
            WIKIDATA_API,
            params={
                "action": "wbgetentities",
                "ids": qid,
                "props": "claims",
                "format": "json",
            },
        )
        if response.status_code >= 400:
            return []
        entity = ((response.json().get("entities") or {}).get(qid)) or {}
        claims = (entity.get("claims") or {}).get("P625") or []
        coords: list[tuple[float, float]] = []
        for claim in claims:
            mainsnak = claim.get("mainsnak") or {}
            value = (mainsnak.get("datavalue") or {}).get("value") or {}
            if "latitude" in value and "longitude" in value:
                coords.append((float(value["latitude"]), float(value["longitude"])))
        with _cache_lock:
            _wd_cache[qid] = (time.monotonic() + _CACHE_TTL_S, coords)
        return coords
    except Exception:
        logger.warning("Wikidata P625 fetch failed", extra={"qid": qid}, exc_info=True)
        return []


def _coords_for_candidate(cand: WikiCandidate) -> tuple[float | None, float | None, CoordSource]:
    if cand.latitude is not None and cand.longitude is not None:
        return cand.latitude, cand.longitude, "wikipedia"
    if cand.wikidata_id:
        coords = _wikidata_coordinates(cand.wikidata_id)
        if coords:
            # Prefer first listed primary coordinate.
            return coords[0][0], coords[0][1], "wikidata"
    return None, None, "none"


def _score_candidate(
    cand: WikiCandidate,
    *,
    official_name: str,
    hints: list[str],
) -> WikiCandidate:
    segments = split_official_name(official_name)
    title = cand.title
    title_l = title.lower()
    name_l = official_name.lower()

    score = 0.0
    # Exact / containment against official segments.
    for seg in segments:
        seg_l = seg.lower()
        if not seg_l:
            continue
        if title == seg or title_l == seg_l:
            score += 0.55
        elif seg_l in title_l or title_l in seg_l:
            score += 0.35
        else:
            score += 0.25 * SequenceMatcher(None, seg_l, title_l).ratio()
        # Soft designation stripping
        soft = re.sub(r"(风景区|景区|名胜区|旅游区)$", "", seg).strip()
        if soft and soft != seg and (soft in title or title in soft):
            score += 0.12

    # Full-name similarity (penalize pure admin pages elsewhere).
    score += 0.2 * SequenceMatcher(None, name_l, title_l).ratio()

    for hint in hints:
        token = (hint or "").strip()
        if not token:
            continue
        compact = re.sub(r"(省|市|自治区|壮族|维吾尔|回族|特别行政区)", "", token)
        if token in (cand.extract or "") or compact in (cand.extract or ""):
            score += 0.08
        if token.lower() in title_l or compact.lower() in title_l:
            score += 0.04

    # Prefer pages that already have coordinates or a Wikidata id.
    if cand.latitude is not None:
        score += 0.05
    if cand.wikidata_id:
        score += 0.03

    # Relation hint from score shape.
    relation: EntityRelation = "related"
    soft_segments = [
        re.sub(r"(风景区|景区|名胜区|旅游区)$", "", seg).strip() for seg in segments
    ]
    compound = ("•" in official_name) or ("·" in official_name)
    if any(title == seg or title_l == seg.lower() for seg in segments):
        relation = "exact"
    elif any(title == soft or title_l == soft.lower() for soft in soft_segments if soft):
        relation = "exact"
    elif any(seg in title or title in seg for seg in segments if len(seg) >= 2):
        relation = "component" if compound else "exact"
    elif any(soft and soft in title for soft in soft_segments):
        relation = "component" if compound else "related"

    # Admin-only pages get crushed.
    if _is_admin_only(title, hints):
        score -= 0.5
        relation = "related"

    cand.score = max(0.0, min(score, 1.5))
    cand.relation_hint = relation
    return cand


def _pick_primary(
    pool: list[WikiCandidate],
    *,
    official_name: str,
    hints: list[str],
    allow_llm: bool,
) -> WikiCandidate | None:
    if not pool:
        return None
    best = pool[0]
    # High-confidence deterministic accept.
    if best.score >= 0.55 and (
        best.relation_hint in {"exact", "component"}
        or any(seg in best.title or best.title in seg for seg in split_official_name(official_name))
    ):
        # Ambiguity: rival close and distinct.
        if len(pool) > 1 and pool[1].score >= best.score - 0.08:
            if allow_llm:
                picked = _llm_pick(official_name, hints, pool[:6])
                if picked is not None:
                    return picked
        return best

    if allow_llm and best.score >= 0.35:
        picked = _llm_pick(official_name, hints, pool[:6])
        if picked is not None:
            return picked

    if best.score >= 0.45:
        return best
    return None


def _llm_pick(
    official_name: str,
    hints: list[str],
    pool: list[WikiCandidate],
) -> WikiCandidate | None:
    if not pool:
        return None
    try:
        from smartflight.services.llm import chat_model, get_llm_client
    except Exception:
        return None
    try:
        client = get_llm_client()
    except Exception:
        return None

    WIKI_METRICS["llm_match_calls"] += 1
    catalog = [
        {
            "page_id": c.page_id,
            "title": c.title,
            "lang": c.lang,
            "extract": (c.extract or "")[:180],
            "wikidata_id": c.wikidata_id,
            "has_coordinates": c.latitude is not None,
        }
        for c in pool
    ]
    try:
        response = client.beta.chat.completions.parse(
            model=chat_model(),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Pick the Wikipedia candidate that best matches the official scenic-area name. "
                        "You may ONLY choose page_id values from the provided candidates. "
                        "Never invent page ids, QIDs, or coordinates. "
                        "Use relation=exact when the article is the scenic area, component when it is a "
                        "well-known part of a compound scenic area, related otherwise, unresolved if none fit. "
                        "If the scenic area itself lacks a good article but a component candidate is clearly "
                        "inside it, set map_target_page_id to that component page_id."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Official name: {official_name}\n"
                        f"Admin hints: {', '.join(hints)}\n"
                        f"Candidates: {catalog}"
                    ),
                },
            ],
            response_format=_LLMWikiPick,
            temperature=0,
        )
        parsed = response.choices[0].message.parsed
        if not isinstance(parsed, _LLMWikiPick) or parsed.page_id is None:
            return None
        by_id = {c.page_id: c for c in pool}
        if parsed.page_id not in by_id:
            return None
        chosen = by_id[parsed.page_id]
        if parsed.relation in {"exact", "component", "related", "unresolved"}:
            chosen.relation_hint = parsed.relation
        # Stash map target preference on score metadata via extract prefix if needed.
        if parsed.map_target_page_id and parsed.map_target_page_id in by_id:
            # Encode preference by boosting the component into second place for later stage.
            target = by_id[parsed.map_target_page_id]
            target.score = max(target.score, chosen.score)
            # Force component path by clearing primary coords when LLM says so.
            if parsed.relation == "component" or parsed.map_target_page_id != parsed.page_id:
                # Prefer returning the scenic article as primary identity; component used later.
                pass
        if parsed.relation == "unresolved":
            return None
        return chosen
    except Exception:
        logger.info("Wikipedia LLM match unavailable", exc_info=True)
        return None


def _best_component_with_coords(
    pool: list[WikiCandidate],
    *,
    official_name: str,
    hints: list[str],
    primary: WikiCandidate,
) -> WikiCandidate | None:
    segments = split_official_name(official_name)
    ranked: list[WikiCandidate] = []
    for cand in pool:
        if cand.page_id == primary.page_id and cand.lang == primary.lang:
            continue
        if _is_admin_only(cand.title, hints) or _is_noise_title(cand.title, hints):
            continue
        # Must overlap a non-admin segment.
        if not any(
            seg in cand.title or cand.title in seg or _tokenish_overlap(seg, cand.title)
            for seg in segments
            if len(seg) >= 2 and not _is_admin_only(seg, hints)
        ):
            # Also accept if extract mentions a segment and title looks like a landmark.
            if not any(seg in (cand.extract or "") for seg in segments if len(seg) >= 2):
                continue
        hydrated = cand
        lat, lon, _src = _coords_for_candidate(hydrated)
        if lat is None:
            # Try hydrate + wikidata.
            hydrated = _hydrate_candidate(cand)
            lat, lon, _src = _coords_for_candidate(hydrated)
        if lat is None:
            continue
        hydrated.latitude = lat
        hydrated.longitude = lon
        ranked.append(hydrated)
    if not ranked:
        return None
    ranked.sort(key=lambda c: c.score, reverse=True)
    return ranked[0]


def _tokenish_overlap(a: str, b: str) -> bool:
    a_l, b_l = a.lower(), b.lower()
    if len(a_l) >= 2 and (a_l in b_l or b_l in a_l):
        return True
    for i in range(len(a) - 1):
        if a[i : i + 2] in b:
            return True
    return False


def _is_noise_title(title: str, hints: list[str]) -> bool:
    t = (title or "").strip()
    if not t:
        return True
    lower = t.lower()
    if lower.startswith(("list of", "index of", "outline of")):
        return True
    if t.endswith(("列表", "消歧义")) or "disambiguation" in lower:
        return True
    if t in {"国家5A级旅游景区", "5A级旅游景区"}:
        return True
    return _is_admin_only(t, hints)


def _is_admin_only(title: str, hints: list[str]) -> bool:
    compact_title = re.sub(r"(省|市|自治区|壮族|维吾尔|回族|特别行政区)", "", title or "")
    for hint in hints:
        token = (hint or "").strip()
        if not token:
            continue
        compact_hint = re.sub(r"(省|市|自治区|壮族|维吾尔|回族|特别行政区)", "", token)
        if title == token or compact_title == compact_hint:
            return True
        if compact_hint and compact_title == compact_hint:
            return True
    # Bare city pages.
    if re.fullmatch(r"[\u4e00-\u9fff]{2,10}(?:市|地区|自治州|盟)?", title or ""):
        for hint in hints:
            if hint and (hint in title or title in hint):
                return True
    return False


def _city_prefix(name: str) -> str | None:
    match = re.match(r"^([\u4e00-\u9fff]{2,10}(?:市|地区|自治州|盟))", name or "")
    return match.group(1) if match else None


def _canonical_wiki_url(lang: str, title: str) -> str:
    host = "zh.wikipedia.org" if lang == "zh" else "en.wikipedia.org"
    return f"https://{host}/wiki/{quote(title.replace(' ', '_'))}"
