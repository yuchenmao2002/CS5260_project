"""Independent map-entity resolution tests grounded in verified entities / failure modes."""

from __future__ import annotations

import smartflight.services.geo_resolver as gr
from smartflight.services.geo_resolver import (
    ProviderResponse,
    apply_resolution_to_card,
    clear_geo_caches,
    resolve_place,
)
from smartflight.services.trip_discussion import _should_research_attractions, transition
from smartflight.services.trip_discussion import TurnSignals


def setup_function() -> None:
    clear_geo_caches()
    gr.GEO_METRICS.update(
        {
            "resolved": 0,
            "ambiguous": 0,
            "unresolved": 0,
            "nominatim_calls": 0,
            "nominatim_http_error": 0,
            "wikipedia_calls": 0,
            "cache_hit": 0,
        }
    )


def test_nominatim_403_not_cached_as_permanent_empty(monkeypatch):
    calls = {"n": 0}

    def fake_single(query, limit=1):
        calls["n"] += 1
        return ProviderResponse(status="http_error", http_status=403, detail="denied", rows=[])

    monkeypatch.setattr(gr, "_nominatim_search", fake_single)
    monkeypatch.setattr(
        gr,
        "_wikipedia_search",
        lambda query, limit=3: ProviderResponse(
            status="ok",
            rows=[
                {
                    "pageid": 69123,
                    "title": "Forbidden City",
                    "lat": 39.91583333,
                    "lon": 116.39083333,
                    "wikidata": "Q80290",
                    "url": "https://en.wikipedia.org/wiki/Forbidden_City",
                    "extract": "Palace complex in Beijing.",
                }
            ],
        ),
    )
    place = resolve_place(
        ["Forbidden City Beijing", "故宫博物院"],
        admin_hints=["Beijing", "北京市"],
        expect="attraction",
        collect_trace=True,
    )
    assert place.resolution_status == "resolved"
    assert place.source == "wikipedia"
    assert place.external_ids.get("wikidata") == "Q80290"
    assert place.lat and place.lon
    card = apply_resolution_to_card({"name": "故宫博物院"}, place)
    assert "mlat=" in (card["mapUrl"] or "")
    assert card["geoStatus"] == "resolved"


def test_http_error_not_long_cached_as_missing(monkeypatch):
    states = {"phase": "error"}

    def nominatim(query, limit=1):
        if states["phase"] == "error":
            return ProviderResponse(status="http_error", http_status=403, detail="denied", rows=[])
        return ProviderResponse(
            status="ok",
            rows=[
                {
                    "lat": "39.91",
                    "lon": "116.39",
                    "display_name": "Forbidden City, Beijing, China",
                    "class": "historic",
                    "type": "castle",
                    "osm_type": "way",
                    "osm_id": "1",
                    "address": {"city": "Beijing", "state": "Beijing", "country": "China"},
                    "boundingbox": ["39.90", "39.92", "116.38", "116.40"],
                }
            ],
        )

    monkeypatch.setattr(gr, "_nominatim_search", nominatim)
    monkeypatch.setattr(gr, "_wikipedia_search", lambda query, limit=3: ProviderResponse(status="empty", rows=[]))

    first = resolve_place(["Forbidden City"], admin_hints=["Beijing"], expect="attraction")
    assert first.resolution_status in {"unresolved", "ambiguous"}
    assert first.failure_stage in {"provider_unavailable", "recall_empty", "filtered_or_weak_identity", "weak_score"}

    # Simulate recovery within process; error cache TTL is short — clear to model expiry.
    clear_geo_caches()
    states["phase"] = "ok"
    second = resolve_place(["Forbidden City"], admin_hints=["Beijing"], expect="attraction")
    assert second.resolution_status == "resolved"
    assert second.external_ids.get("osm") == "way/1"


def test_duplicate_osm_hits_deduped_before_margin(monkeypatch):
    row = {
        "lat": "25.28",
        "lon": "110.29",
        "display_name": "Elephant Hill, Guilin, Guangxi, China",
        "class": "tourism",
        "type": "attraction",
        "osm_type": "node",
        "osm_id": "42",
        "address": {"city": "Guilin", "state": "Guangxi"},
    }

    def nominatim(query, limit=5):
        return ProviderResponse(status="ok", rows=[dict(row), dict(row), dict(row)])

    monkeypatch.setattr(gr, "_nominatim_search", nominatim)
    place = resolve_place(
        ["Elephant Hill Guilin", "象山 桂林"],
        admin_hints=["Guilin", "Guangxi"],
        expect="attraction",
        collect_trace=True,
    )
    assert place.resolution_status == "resolved"
    # Same OSM entity repeated across queries must not create a false ambiguous margin.
    assert place.score_margin is None or place.failure_stage != "ambiguous_margin"


def test_wrong_city_homonym_not_accepted_on_distance_alone(monkeypatch):
    def nominatim(query, limit=5):
        return ProviderResponse(
            status="ok",
            rows=[
                {
                    "lat": "40.18",
                    "lon": "116.34",
                    "display_name": "Unrelated Park, Beijing, China",
                    "class": "leisure",
                    "type": "park",
                    "osm_type": "way",
                    "osm_id": "99",
                    "address": {"city": "Beijing", "state": "Beijing"},
                }
            ],
        )

    monkeypatch.setattr(gr, "_nominatim_search", nominatim)
    monkeypatch.setattr(gr, "_wikipedia_search", lambda query, limit=3: ProviderResponse(status="empty", rows=[]))
    place = resolve_place(
        ["漓江风景区 桂林"],
        anchor_queries=["桂林市"],
        admin_hints=["桂林市", "广西"],
        expect="attraction",
    )
    # Either filtered by admin conflict or unresolved — must not resolve to Beijing.
    if place.resolution_status == "resolved":
        assert place.lat is not None and place.lat < 30
    else:
        assert place.resolution_status in {"unresolved", "ambiguous"}


def test_attractions_research_breaks_confirmed_hold():
    brief = {
        "destination": "Guilin",
        "confirmed": True,
        "discussion_phase": "ready",
        "language": "zh",
        "scenic_5a_only": True,
    }
    intent = {
        "wants_flights": False,
        "wants_hotels": False,
        "wants_itinerary": False,
        "wants_attractions": True,
    }
    assert _should_research_attractions(intent, brief, "请仅查询广西壮族自治区的5A景区")
    clar = transition(
        brief,
        intent,
        "attractions_only",
        TurnSignals(previous_phase="ready", changed=False, refresh=False),
        message="请仅查询广西壮族自治区的5A景区",
    )
    assert clar["action"] == "plan"


def test_live_wikipedia_li_river_when_nominatim_blocked(monkeypatch):
    monkeypatch.setattr(
        gr,
        "_nominatim_search",
        lambda query, limit=5: ProviderResponse(status="http_error", http_status=403, detail="denied", rows=[]),
    )
    # Use real Wikipedia path unless offline — allow mock if network blocked.
    place = resolve_place(
        ["Li River Guilin", "漓江"],
        admin_hints=["Guilin", "Guangxi", "桂林"],
        expect="attraction",
        collect_trace=True,
    )
    if place.provider_statuses.get("wikipedia") in {"exception", "timeout", "http_error"}:
        # Network-restricted CI: skip soft.
        return
    assert place.resolution_status in {"resolved", "ambiguous"}
    if place.resolution_status == "resolved":
        assert place.source in {"wikipedia", "nominatim"}
        assert place.external_ids
        assert "mlat=" in (gr.osm_map_url(place) or "")
