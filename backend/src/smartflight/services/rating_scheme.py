"""Official rating schemes as business data (authority, geography, grades)."""

from __future__ import annotations

import re
from typing import Any, Literal

OutcomeKind = Literal[
    "matches",
    "zero_matches",
    "scheme_inapplicable",
    "service_failed",
    "destination_ambiguous",
    "not_searched",
]

# Ministry of Culture and Tourism national 5A scenic areas — PRC only.
CHINA_MCT_5A = {
    "id": "china_mct_national_5a",
    "authority": "中华人民共和国文化和旅游部",
    "authority_en": "Ministry of Culture and Tourism of the PRC",
    "applies_to": "PRC",
    "grade": "国家5A级旅游景区",
    "grade_en": "National 5A Tourist Attraction",
    "portal": "https://sjfw.mct.gov.cn/site/dataservice/rural?type=10",
}


def normalize_place_token(value: object) -> str:
    text = str(value or "").strip().lower()
    for token in ("市", "省", "自治区", "特别行政区", "壮族", "维吾尔", "回族", " ", "-", "'"):
        text = text.replace(token.lower() if isinstance(token, str) else token, "")
    return text


def china_admin_tokens_from_catalog(catalog: list[dict]) -> set[str]:
    """Derive PRC admin tokens from the official catalog itself (no city hardcoding)."""
    tokens: set[str] = set()
    for item in catalog or []:
        for key in ("provinceName", "cityName", "region", "name"):
            raw = str(item.get(key) or "")
            if not raw:
                continue
            tokens.add(normalize_place_token(raw))
            # Leading admin chunk: 云南省 / 丽江市…
            match = re.match(r"^([\u4e00-\u9fff]{2,12}(?:省|市|自治区|地区|州|盟))", raw)
            if match:
                tokens.add(normalize_place_token(match.group(1)))
            # Compact city inside official scenic titles.
            city = re.match(r"^([\u4e00-\u9fff]{2,10}市)", raw)
            if city:
                tokens.add(normalize_place_token(city.group(1)))
    return {t for t in tokens if len(t) >= 2}


def place_needles(place: str) -> list[str]:
    place = (place or "").strip()
    if not place:
        return []
    needles = [place]
    try:
        from smartflight.services.trip_discussion import CITY_ALIASES
    except Exception:
        return [normalize_place_token(place)]
    lowered = place.lower()
    canon = None
    for alias, name in CITY_ALIASES:
        if alias.lower() == lowered or name.lower() == lowered:
            canon = name
            break
    if canon:
        for alias, name in CITY_ALIASES:
            if name == canon:
                needles.append(alias)
                needles.append(name)
    return [normalize_place_token(n) for n in needles if normalize_place_token(n)]


def scheme_covers_place(place: str, catalog: list[dict]) -> bool | None:
    """True if place is in PRC 5A scope, False if clearly outside, None if unknown.

    Uses catalog admin tokens + geo country evidence. Does not assume every CJK
    string is inside the PRC (e.g. neighbouring countries' CJK exonyms).
    """
    place = (place or "").strip()
    if not place:
        return None
    admin = china_admin_tokens_from_catalog(catalog)
    needles = place_needles(place)
    for needle in needles:
        if not needle:
            continue
        for token in admin:
            if needle in token or token in needle:
                return True
    country = _prc_country_hint(place)
    if country is False:
        return False
    if country is True:
        return True
    # Latin-only place with a loaded catalog and no admin overlap → outside scheme.
    if place.isascii() and admin:
        return False
    return None


def _prc_country_hint(place: str) -> bool | None:
    """True=PRC, False=non-PRC, None=unknown — from geo country_code/display when available."""
    try:
        from smartflight.services.geo_resolver import resolve_place

        resolved = resolve_place(
            [place],
            expect="city",
            limit_per_query=3,
        )
    except Exception:
        return None
    if resolved is None:
        return None
    code = str(getattr(resolved, "country_code", None) or getattr(resolved, "countryCode", None) or "").upper()
    if code == "CN":
        return True
    if code:
        return False
    display = " ".join(
        str(getattr(resolved, key, None) or "")
        for key in ("display_name", "displayName", "country", "name")
    ).lower()
    if not display.strip():
        return None
    if "china" in display or "中国" in display or "people's republic of china" in display:
        return True
    # Non-PRC country names appearing in geocoder display (scheme geography, not city branches).
    non_prc = (
        "japan",
        "日本",
        "korea",
        "한국",
        "thailand",
        "singapore",
        "malaysia",
        "united states",
        "france",
        "italy",
        "germany",
        "australia",
        "united kingdom",
        "india",
        "indonesia",
        "philippines",
        "russia",
        "vietnam",
        "カナダ",
        "canada",
    )
    if any(token in display for token in non_prc):
        return False
    return None


def classify_5a_search_outcome(
    *,
    catalog: list[dict] | None,
    matches: list[dict],
    destination: str | None,
    query: str | None,
    fetch_failed: bool = False,
    searched: bool = True,
) -> dict[str, Any]:
    """Structured empty/success classification for national 5A lookups."""
    scheme = dict(CHINA_MCT_5A)
    if not searched:
        return {
            "kind": "not_searched",
            "scheme": scheme,
            "message_zh": "本轮未执行国家5A名录检索。",
            "message_en": "National 5A catalog search was not run this turn.",
            "match_count": 0,
        }
    if fetch_failed or catalog is None:
        return {
            "kind": "service_failed",
            "scheme": scheme,
            "message_zh": (
                f"暂时无法访问{scheme['authority']}国家5A名录服务，请稍后重试。"
            ),
            "message_en": (
                f"The {scheme['authority_en']} national 5A catalog is temporarily unavailable."
            ),
            "match_count": 0,
        }
    if matches:
        return {
            "kind": "matches",
            "scheme": scheme,
            "message_zh": f"共匹配 {len(matches)} 处{scheme['grade']}。",
            "message_en": f"Matched {len(matches)} {scheme['grade_en']} site(s).",
            "match_count": len(matches),
        }

    place = (destination or query or "").strip()
    covered = scheme_covers_place(place, catalog or [])
    if covered is False:
        return {
            "kind": "scheme_inapplicable",
            "scheme": scheme,
            "message_zh": (
                f"「{place}」不在{scheme['authority']}国家5A评定体系适用地域"
                f"（{scheme['applies_to']}）内。未匹配不等于当地没有景点；"
                "如需当地景点，请改查普通景点/地图。"
            ),
            "message_en": (
                f"\"{place}\" is outside the geographic scope of the "
                f"{scheme['authority_en']} national 5A scheme ({scheme['applies_to']}). "
                "No match does not mean the place has no attractions; ask for general attractions instead."
            ),
            "match_count": 0,
            "place": place,
        }
    return {
        "kind": "zero_matches",
        "scheme": scheme,
        "message_zh": (
            f"已查询{scheme['authority']}国家5A名录，在「{place or '当前范围'}」下没有匹配条目。"
            "这不等于当地没有其他景点。"
        ),
        "message_en": (
            f"Searched the {scheme['authority_en']} national 5A catalog; "
            f"no entries matched \"{place or 'the current scope'}\". "
            "This does not mean there are no other attractions."
        ),
        "match_count": 0,
        "place": place,
    }
