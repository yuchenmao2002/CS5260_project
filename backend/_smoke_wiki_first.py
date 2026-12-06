"""Live Wikipedia-first verification for scenic map positioning."""

from __future__ import annotations

from smartflight.services.wikipedia_entity import (
    WIKI_METRICS,
    clear_wikipedia_caches,
    resolve_wikipedia_entity,
)
from smartflight.services.scenic_5a import search_scenic_5a
from smartflight.services.geo_resolver import clear_geo_caches


CASES = [
    "桂林市两江四湖•象山景区",
    "桂林市漓江风景区",
    "桂林市独秀峰•靖江王城景区",
    "北京故宫博物院",
    "西安市秦始皇帝陵博物院（秦始皇兵马俑）",
]


def main() -> None:
    clear_wikipedia_caches()
    clear_geo_caches()
    print("=== Direct Wikipedia entity resolution ===")
    for name in CASES:
        region = "广西壮族自治区" if "桂林" in name else ("北京市" if "北京" in name else "陕西省")
        match = resolve_wikipedia_entity(name, region=region, admin_hints=[region], allow_llm=False)
        print("---")
        print("official:", name)
        print("wiki_title:", match.wikipedia_title)
        print("pageid:", match.wikipedia_page_id)
        print("qid:", match.wikidata_id)
        print("relation:", match.relation)
        print("lat/lon:", match.latitude, match.longitude)
        print("coord_source:", match.coordinate_source)
        print("wikiUrl:", match.wiki_url)
        print("map:", None if not match.has_coordinates else f"https://www.openstreetmap.org/?mlat={match.latitude}&mlon={match.longitude}#map=15/{match.latitude}/{match.longitude}")
        print("map_target:", match.map_target_label)
        print("used_nominatim:", match.used_nominatim)
        print("failure:", match.failure_reason)

    print("\n=== scenic_5a Guilin path ===")
    clear_wikipedia_caches()
    rows = search_scenic_5a({"destination": "Guilin", "scenic_5a_only": True}, limit=3)
    for r in rows:
        print("---")
        print(r.get("name"))
        print("geoStatus:", r.get("geoStatus"), "mapLinkKind:", r.get("mapLinkKind"))
        print("wiki:", r.get("wikiUrl"))
        print("map:", r.get("mapUrl"))
        print("searchMap:", r.get("searchMapUrl"))
        print("title/page/qid:", r.get("wikipediaTitle"), r.get("wikipediaPageId"), r.get("wikidataId"))
        print("relation:", r.get("entityRelation"), "coordSource:", r.get("coordinateSource"))
        print("mapTarget:", r.get("mapTargetLabel"), "nominatim:", r.get("usedNominatim"))
        print("lat/lon:", r.get("latitude"), r.get("longitude"))

    print("\nMETRICS", dict(WIKI_METRICS))


if __name__ == "__main__":
    main()
