"""Open-ended destination recommendations — LLM primary, tiny offline fallback."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any

from pydantic import BaseModel, Field

from smartflight.config import settings

logger = logging.getLogger(__name__)

CRITERIA_TAGS = ("warm", "cold", "beach", "nature", "city", "budget")

# Offline emergency only (LLM down). Not the primary recommendation path.
_FALLBACK_CATALOG: tuple[dict[str, Any], ...] = (
    {"city": "Bangkok", "airports": ("BKK",), "tags": ("warm", "city", "budget"), "reason": "Warm in winter; food and city sights."},
    {"city": "Bali", "airports": ("DPS",), "tags": ("warm", "beach", "nature"), "reason": "Tropical beaches and relaxed pace."},
    {"city": "Singapore", "airports": ("SIN",), "tags": ("warm", "city"), "reason": "Year-round warmth; compact city trip."},
    {"city": "Sydney", "airports": ("SYD",), "tags": ("warm", "beach", "city"), "reason": "Southern-hemisphere summer in northern winter."},
    {"city": "Dubai", "airports": ("DXB",), "tags": ("warm", "city"), "reason": "Mild winter days and skyline."},
    {"city": "Sapporo", "airports": ("CTS",), "tags": ("cold", "nature"), "reason": "Snow and winter food."},
    {"city": "Seoul", "airports": ("ICN", "GMP"), "tags": ("cold", "city"), "reason": "Crisp winters; markets and museums."},
    {"city": "Tokyo", "airports": ("NRT", "HND"), "tags": ("cold", "city"), "reason": "Cool winter city trip."},
    {"city": "New York", "airports": ("JFK", "EWR", "LGA"), "tags": ("cold", "city"), "reason": "Cold-weather city lights."},
)

_WARM_RE = re.compile(r"\b(?:warm|hot|sunny|tropical)\b|暖和|温暖|炎热|热带|避寒", re.I)
_COLD_RE = re.compile(r"\b(?:cold(?:er)?|cool(?:er)?|snow(?:y)?|ski(?:ing)?)\b|冷|寒冷|更冷|下雪|滑雪", re.I)
_BEACH_RE = re.compile(r"\b(?:beach(?:y|es)?|seaside|coast(?:al)?)\b|海滩|海边|海岛", re.I)
_NATURE_RE = re.compile(r"\b(?:nature|outdoors?|hiking)\b|自然|户外|登山", re.I)
_CITY_RE = re.compile(r"\b(?:city\s+break|urban|nightlife)\b|都市|城市游", re.I)
_BUDGET_RE = re.compile(r"\b(?:budget|cheap(?:er)?|affordable)\b|便宜|穷游|性价比", re.I)
_OPEN_PLACE_RE = re.compile(
    r"\bsomewhere\b|\banywhere\b|"
    r"(?:you\s+should\s+)?recommend(?:\s+\w+){0,3}\s*(?:place|destination|city|where)|"
    r"suggest(?:\s+\w+){0,3}\s*(?:place|destination|city)|"
    r"surprise\s+me|where\s+(?:should|can)\s+i\s+go|"
    r"找个地方|去哪|去哪儿|哪里好玩|推荐(?:个)?(?:地方|目的地)|随便去哪",
    re.I,
)
_VACATION_RE = re.compile(
    r"\bvacation\b|\bholiday\b|\bwinter\s+(?:break|holiday|vacation)\b|"
    r"\bsummer\s+(?:break|holiday|vacation)\b|寒假|暑假|春假|假期|度假|旅行|旅游",
    re.I,
)
_WINTER_RE = re.compile(r"\bwinter\b|冬天|冬季|寒假|这个冬天|今冬", re.I)
_SUMMER_RE = re.compile(r"\bsummer\b|夏天|夏季|暑假", re.I)
_SPRING_RE = re.compile(r"\bspring\b|春天|春季|春假", re.I)
_AUTUMN_RE = re.compile(r"\b(?:autumn|fall)\b|秋天|秋季", re.I)


class _LLMOption(BaseModel):
    city: str
    reason: str
    iata_airports: list[str] = Field(default_factory=list)


class _LLMRecommendation(BaseModel):
    options: list[_LLMOption] = Field(default_factory=list)


def normalize_criteria(values: list[str] | tuple[str, ...] | None) -> list[str]:
    found: list[str] = []
    for value in values or []:
        tag = str(value or "").strip().lower()
        if tag in CRITERIA_TAGS and tag not in found:
            found.append(tag)
    return found


def infer_destination_criteria(text: str | None, today: date | None = None) -> dict[str, Any]:
    """Light heuristic criteria for offline / pre-LLM trip discussion.

    Primary criteria should come from the extract_trip LLM patch when available.
    """
    del today
    text = text or ""
    tags: list[str] = []
    if _WARM_RE.search(text):
        tags.append("warm")
    if _COLD_RE.search(text):
        tags.append("cold")
    if _BEACH_RE.search(text):
        tags.append("beach")
    if _NATURE_RE.search(text):
        tags.append("nature")
    if _CITY_RE.search(text):
        tags.append("city")
    if _BUDGET_RE.search(text):
        tags.append("budget")

    season_hint = None
    if _WINTER_RE.search(text):
        season_hint = "winter"
    elif _SUMMER_RE.search(text):
        season_hint = "summer"
    elif _SPRING_RE.search(text):
        season_hint = "spring"
    elif _AUTUMN_RE.search(text):
        season_hint = "autumn"

    framed = bool(
        _OPEN_PLACE_RE.search(text)
        or _VACATION_RE.search(text)
        or re.search(r"\binstead\b|换个|改为", text, re.I)
    )
    if not tags:
        return {"tags": [], "season_hint": season_hint if framed else None}
    if not framed and not (_WARM_RE.search(text) or _COLD_RE.search(text) or _BEACH_RE.search(text)):
        return {"tags": [], "season_hint": None}
    return {"tags": normalize_criteria(tags), "season_hint": season_hint}


def recommend_destinations(
    criteria: dict[str, Any] | list[str] | None,
    *,
    limit: int = 5,
    language: str = "en",
    user_message: str | None = None,
) -> list[dict[str, Any]]:
    """Recommend concrete cities. LLM first; catalog only if the model is unavailable."""
    if isinstance(criteria, dict):
        tags = normalize_criteria(criteria.get("tags"))
        season_hint = criteria.get("season_hint")
    else:
        tags = normalize_criteria(criteria)
        season_hint = None

    llm_options = _llm_recommend(
        tags=tags,
        season_hint=season_hint,
        limit=limit,
        language=language,
        user_message=user_message,
    )
    if llm_options:
        return llm_options
    return _fallback_recommend(tags=tags, season_hint=season_hint, limit=limit, language=language)


def _llm_recommend(
    *,
    tags: list[str],
    season_hint: str | None,
    limit: int,
    language: str,
    user_message: str | None,
) -> list[dict[str, Any]]:
    if not settings.openai_enabled:
        return []
    try:
        from smartflight.services.llm import chat_model, get_llm_client

        client = get_llm_client()
        lang_note = "Write reasons in Chinese." if language == "zh" else "Write reasons in English."
        response = client.beta.chat.completions.parse(
            model=chat_model(),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You recommend concrete trip destinations for open-ended travel requests. "
                        f"Return {limit} diverse real cities (not countries). "
                        "Match climate/mood/season. Give a one-sentence reason each. "
                        "Include primary IATA airport codes when known. "
                        "Do not invent live prices or weather. "
                        f"{lang_note}"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"User message: {user_message or '(none)'}\n"
                        f"Criteria tags: {tags or ['unspecified']}\n"
                        f"Season hint: {season_hint or 'unspecified'}\n"
                        f"How many options: {limit}"
                    ),
                },
            ],
            response_format=_LLMRecommendation,
        )
        parsed = response.choices[0].message.parsed
        if parsed is None or not parsed.options:
            return []
        results: list[dict[str, Any]] = []
        for option in parsed.options[:limit]:
            city = (option.city or "").strip()
            if not city:
                continue
            airports = [code.strip().upper() for code in (option.iata_airports or []) if code and len(code.strip()) == 3]
            results.append(
                {
                    "city": city,
                    "reason": (option.reason or "").strip()[:200],
                    "airports": airports,
                    "tags": list(tags),
                }
            )
        return results
    except Exception:
        logger.info("LLM destination recommend unavailable; using offline fallback", exc_info=True)
        return []


def _fallback_recommend(
    *,
    tags: list[str],
    season_hint: str | None,
    limit: int,
    language: str,
) -> list[dict[str, Any]]:
    del language, season_hint
    tag_set = set(tags or ["warm"])
    if "warm" in tag_set and "cold" in tag_set:
        tag_set.discard("warm" if tags.index("cold") > tags.index("warm") else "cold")
    scored: list[tuple[int, dict[str, Any]]] = []
    for entry in _FALLBACK_CATALOG:
        overlap = len(tag_set & set(entry.get("tags") or ()))
        if tag_set & {"warm", "cold", "beach"} and overlap == 0:
            continue
        scored.append((overlap, entry))
    scored.sort(key=lambda item: item[0], reverse=True)
    results = []
    for _score, entry in scored[:limit]:
        results.append(
            {
                "city": entry["city"],
                "reason": entry.get("reason") or "",
                "airports": list(entry.get("airports") or []),
                "tags": list(entry.get("tags") or []),
            }
        )
    return results


def format_destination_options(options: list[dict[str, Any]], language: str = "en") -> str:
    if not options:
        return ""
    lines = []
    for index, option in enumerate(options, start=1):
        city = option.get("city")
        reason = option.get("reason") or ""
        lines.append(f"{index}. {city} — {reason}" if reason else f"{index}. {city}")
    return "\n".join(lines)
