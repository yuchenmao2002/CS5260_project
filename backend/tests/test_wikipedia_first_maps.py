"""Wikipedia-first map positioning tests (deterministic + optional live)."""

from __future__ import annotations

import os

import pytest

from smartflight.services.geo_resolver import ResolvedPlace, apply_resolution_to_card, osm_map_url
from smartflight.services.wikipedia_entity import (
    WikiEntityMatch,
    apply_wiki_entity_to_card,
    split_official_name,
)


def test_split_compound_official_name():
    parts = split_official_name("桂林市两江四湖•象山景区")
    assert "两江四湖" in parts
    assert "象山景区" in parts
    assert "象山" in parts


def test_apply_wiki_entity_sets_coordinate_map_not_search():
    match = WikiEntityMatch(
        relation="exact",
        official_name="独秀峰",
        wikipedia_title="独秀峰",
        wikipedia_page_id=141084,
        wikipedia_lang="zh",
        wiki_url="https://zh.wikipedia.org/wiki/%E7%8B%AC%E7%A7%80%E5%B3%B0",
        wikidata_id="Q15925072",
        latitude=25.28611111,
        longitude=110.295,
        coordinate_source="wikipedia",
        coordinate_role="representative",
    )
    card = apply_wiki_entity_to_card({"name": "桂林市独秀峰•靖江王城景区", "is5A": True}, match)
    assert card["geoStatus"] == "resolved"
    assert card["mapLinkKind"] == "coordinate"
    assert "mlat=25.28611111" in card["mapUrl"]
    assert "search?query=" not in (card["mapUrl"] or "")
    assert card["wikiUrl"].startswith("https://zh.wikipedia.org/wiki/")
    assert "Special:Search" not in card["wikiUrl"]
    assert card["wikipediaPageId"] == "141084"
    assert card["wikidataId"] == "Q15925072"


def test_component_match_labels_map_target():
    match = WikiEntityMatch(
        relation="component",
        official_name="桂林市两江四湖•象山景区",
        wikipedia_title="象山景区",
        wikipedia_page_id=135964,
        wikipedia_lang="zh",
        wiki_url="https://zh.wikipedia.org/wiki/x",
        latitude=25.27,
        longitude=110.29,
        coordinate_source="wikipedia",
        map_target_label="地图定位：象鼻山",
        map_target_title="象鼻山",
    )
    card = apply_wiki_entity_to_card({"name": match.official_name}, match)
    assert card["entityRelation"] == "component"
    assert card["mapTargetLabel"] == "地图定位：象鼻山"
    assert "mlat=" in card["mapUrl"]


def test_unresolved_has_no_primary_map_url():
    match = WikiEntityMatch(
        relation="unresolved",
        official_name="未知景区XYZ",
        failure_reason="no_wikipedia_hits",
    )
    card = apply_wiki_entity_to_card({"name": "未知景区XYZ"}, match)
    assert card["mapUrl"] is None
    assert card["mapLinkKind"] == "none"
    assert card.get("searchMapUrl")


def test_nominatim_unresolved_no_longer_exports_search_as_mapurl():
    place = ResolvedPlace(
        resolution_status="unresolved",
        map_link_kind="none",
        query_used="Unknown",
        fallback_query="Unknown",
    )
    card = apply_resolution_to_card({"name": "Unknown"}, place)
    assert card["mapUrl"] is None
    assert osm_map_url(place) is None
    assert "search?query=" in (card.get("searchMapUrl") or "")


@pytest.mark.skipif(os.getenv("SMARTFLIGHT_LIVE_WIKI") != "1", reason="set SMARTFLIGHT_LIVE_WIKI=1")
def test_live_guilin_wikipedia_coords():
    from smartflight.services.wikipedia_entity import clear_wikipedia_caches, resolve_wikipedia_entity

    clear_wikipedia_caches()
    match = resolve_wikipedia_entity(
        "桂林市漓江风景区",
        region="广西壮族自治区",
        admin_hints=["广西壮族自治区", "桂林市"],
        allow_llm=False,
    )
    assert match.wikipedia_title == "漓江"
    assert match.has_coordinates
    assert match.coordinate_source in {"wikipedia", "wikidata"}
    assert match.used_nominatim is False
