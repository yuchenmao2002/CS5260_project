"""Canonical trip themes: robust parsing, aliases, and stop ranking.

Surface forms (museum/museums/galleries, 美食/food/restaurants, …) all collapse to
the same theme ids used on destination-guide stops. Ranking expands related
themes so a museums request also prefers art galleries without brittle exact
string equality.
"""

from __future__ import annotations

import re
from typing import Iterable

# Canonical theme ids used on guide stops and in the trip brief.
CANONICAL_THEMES: tuple[str, ...] = (
    "museums",
    "art",
    "history",
    "food",
    "nature",
    "shopping",
    "nightlife",
    "sightseeing",
    "family",
)

# Related themes boost ranking (user said museums → also prefer art / history).
RELATED_THEMES: dict[str, frozenset[str]] = {
    "museums": frozenset({"museums", "art", "history"}),
    "art": frozenset({"art", "museums"}),
    "history": frozenset({"history", "museums", "sightseeing"}),
    "food": frozenset({"food", "nightlife", "shopping"}),
    "nature": frozenset({"nature", "sightseeing", "family"}),
    "shopping": frozenset({"shopping", "sightseeing", "nightlife"}),
    "nightlife": frozenset({"nightlife", "food", "shopping"}),
    "sightseeing": frozenset({"sightseeing", "history", "family"}),
    "family": frozenset({"family", "sightseeing", "nature"}),
}

# Surface aliases → canonical id. English keys are stored as stems where useful.
_ALIAS_TO_THEME: dict[str, str] = {
    # museums / art
    "museum": "museums",
    "museums": "museums",
    "gallery": "museums",
    "galleries": "museums",
    "展览": "museums",
    "博物馆": "museums",
    "美术馆": "museums",
    "art": "art",
    "arts": "art",
    "艺术": "art",
    "fineart": "art",
    # history
    "history": "history",
    "historic": "history",
    "historical": "history",
    "heritage": "history",
    "temple": "history",
    "temples": "history",
    "shrine": "history",
    "shrines": "history",
    "castle": "history",
    "castles": "history",
    "palace": "history",
    "palaces": "history",
    "monument": "history",
    "monuments": "history",
    "历史": "history",
    "神社": "history",
    "寺庙": "history",
    "古迹": "history",
    # food
    "food": "food",
    "foods": "food",
    "cuisine": "food",
    "culinary": "food",
    "restaurant": "food",
    "restaurants": "food",
    "dining": "food",
    "eats": "food",
    "美食": "food",
    "吃饭": "food",
    "餐厅": "food",
    # nature
    "nature": "nature",
    "park": "nature",
    "parks": "nature",
    "garden": "nature",
    "gardens": "nature",
    "outdoor": "nature",
    "outdoors": "nature",
    "hiking": "nature",
    "自然": "nature",
    "公园": "nature",
    "徒步": "nature",
    # shopping
    "shopping": "shopping",
    "shop": "shopping",
    "shops": "shopping",
    "market": "shopping",
    "markets": "shopping",
    "mall": "shopping",
    "malls": "shopping",
    "boutiques": "shopping",
    "购物": "shopping",
    # nightlife
    "nightlife": "nightlife",
    "bar": "nightlife",
    "bars": "nightlife",
    "club": "nightlife",
    "clubs": "nightlife",
    "夜生活": "nightlife",
    "酒吧": "nightlife",
    # sightseeing
    "sightseeing": "sightseeing",
    "sightsee": "sightseeing",
    "attraction": "sightseeing",
    "attractions": "sightseeing",
    "landmark": "sightseeing",
    "landmarks": "sightseeing",
    "tour": "sightseeing",
    "tours": "sightseeing",
    "景点": "sightseeing",
    "观光": "sightseeing",
    # family
    "family": "family",
    "kids": "family",
    "kid": "family",
    "children": "family",
    "child": "family",
    "亲子": "family",
    "带娃": "family",
}

# Longer phrases checked before token matching (order: longer first).
_PHRASE_ALIASES: tuple[tuple[str, str], ...] = (
    ("tourist attraction", "sightseeing"),
    ("tourist attractions", "sightseeing"),
    ("fine art", "art"),
    ("fine arts", "art"),
    ("night life", "nightlife"),
    ("art museum", "museums"),
    ("art museums", "museums"),
    ("street food", "food"),
)


def _stem_en(token: str) -> str:
    """Cheap English plural/variant stem so museum/museums share a key."""
    word = token.lower().strip(".,!?;:\"'`")
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "ches", "shes")):
        return word[:-2]
    if word.endswith(("xes", "zes", "oes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and not word.endswith("us"):
        return word[:-1]
    return word


def normalize_theme(value: str | None) -> str | None:
    """Map any surface label to a canonical theme id, or None if unknown."""
    if not value or not str(value).strip():
        return None
    raw = str(value).strip().lower()
    if raw in CANONICAL_THEMES:
        return raw
    if raw in _ALIAS_TO_THEME:
        return _ALIAS_TO_THEME[raw]
    stemmed = _stem_en(raw)
    if stemmed in CANONICAL_THEMES:
        return stemmed
    if stemmed in _ALIAS_TO_THEME:
        return _ALIAS_TO_THEME[stemmed]
    # Chinese / compact aliases without spaces
    for alias, theme in _ALIAS_TO_THEME.items():
        if re.search(r"[\u4e00-\u9fff]", alias) and alias in raw:
            return theme
    return None


def normalize_themes(values: Iterable[str] | None) -> list[str]:
    """Deduplicate and canonicalize a list of theme labels."""
    found: list[str] = []
    for value in values or []:
        theme = normalize_theme(value)
        if theme and theme not in found:
            found.append(theme)
    return found


def expand_themes(themes: Iterable[str] | None) -> set[str]:
    """Expand user themes with related themes for soft ranking."""
    expanded: set[str] = set()
    for theme in normalize_themes(themes):
        expanded |= RELATED_THEMES.get(theme, frozenset({theme}))
    return expanded


def extract_themes_from_text(text: str | None) -> list[str]:
    """Pull canonical themes from free text without brittle singular-only regexes.

    Tokenizes English words, stems plurals, and matches alias / phrase tables.
    Chinese aliases match as substrings. 'depart' never becomes 'art'.
    """
    if not text:
        return []
    lowered = text.lower()
    found: list[str] = []

    def _add(theme: str) -> None:
        if theme not in found:
            found.append(theme)

    for phrase, theme in sorted(_PHRASE_ALIASES, key=lambda item: len(item[0]), reverse=True):
        if phrase in lowered:
            _add(theme)

    for alias, theme in _ALIAS_TO_THEME.items():
        if re.search(r"[\u4e00-\u9fff]", alias):
            if alias in text:
                _add(theme)

    # English tokens: stem then look up (museum/museums/MUSEUMS → museums).
    for token in re.findall(r"[a-zA-Z]+", text):
        stemmed = _stem_en(token)
        theme = _ALIAS_TO_THEME.get(stemmed) or _ALIAS_TO_THEME.get(token.lower())
        if theme:
            _add(theme)
        elif stemmed in CANONICAL_THEMES:
            _add(stemmed)

    return found


def theme_match_score(stop_themes: Iterable[str] | None, interests: Iterable[str] | None) -> int:
    """Score how well a stop matches user interests (exact > related)."""
    interests_list = normalize_themes(interests)
    if not interests_list:
        return 1
    stop_set = set(normalize_themes(stop_themes))
    if not stop_set:
        return 0
    exact = sum(1 for interest in interests_list if interest in stop_set)
    related = expand_themes(interests_list)
    soft = sum(1 for theme in stop_set if theme in related and theme not in interests_list)
    return exact * 3 + soft
