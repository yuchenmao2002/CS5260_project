"""Multi-turn discussion that settles a trip brief before any live search.

Prices, availability, opening hours, and weather are intentionally absent.
Those facts are searched again on the turn that presents them.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal

logger = logging.getLogger(__name__)

from smartflight.services.destination_recommend import (
    format_destination_options,
    infer_destination_criteria,
    normalize_criteria,
    recommend_destinations,
)
from smartflight.services.themes import extract_themes_from_text, normalize_themes

ProductMode = Literal[
    "attractions_only",
    "itinerary_only",
    "hotel_only",
    "flights_only",
    "quotes_only",
    "flights_trip",
    "full",
]

# Mode → hard requirements / confirm policy. Prefs lists that are empty mean
# soft fields never block (auto-delegate). Non-empty lists are filled from intent.
MODE_REQUIREMENTS: dict[str, dict[str, Any]] = {
    "attractions_only": {
        "hard": ("place",),
        "prefs": (),
        "confirm": False,
        "default_travelers": None,
        "reconfirm_on_edit": False,
        "date_policy": "none",
    },
    "itinerary_only": {
        "hard": ("destination", "duration"),
        "prefs": (),
        "confirm": False,
        "default_travelers": None,
        "reconfirm_on_edit": False,
        "date_policy": "duration_ok",
    },
    "hotel_only": {
        "hard": ("destination", "stay_dates"),
        "prefs": (),
        "confirm": False,
        "default_travelers": 1,
        "reconfirm_on_edit": False,
        "date_policy": "stay",
    },
    "flights_only": {
        "hard": ("destination", "dates", "travelers", "departure_city"),
        "prefs": (),
        "confirm": False,
        "default_travelers": None,
        "reconfirm_on_edit": False,
        "date_policy": "full",
    },
    "quotes_only": {
        # Flight + hotel quotes without itinerary planning this turn.
        "hard": ("destination", "dates", "travelers", "departure_city"),
        "prefs": (),
        "confirm": False,
        "default_travelers": None,
        "reconfirm_on_edit": False,
        "date_policy": "full",
    },
    "flights_trip": {
        "hard": ("destination", "dates", "travelers", "departure_city"),
        "prefs": "from_intent",
        "confirm": True,
        "default_travelers": None,
        "reconfirm_on_edit": False,
        "date_policy": "full",
    },
    "full": {
        "hard": ("destination", "dates", "travelers"),
        "prefs": "from_intent",
        "confirm": True,
        "default_travelers": None,
        "reconfirm_on_edit": False,
        "date_policy": "full",
    },
}


@dataclass
class TurnSignals:
    """Parse-layer outcomes consumed by the phase transition (no raw regex there)."""

    confirm: bool = False
    go_ahead: bool = False
    refresh: bool = False
    changed: bool = False
    delegate_prefs: bool = False
    retry_accept: bool = False
    retry_decline: bool = False
    retry_nearby_only: bool = False
    product_mention: bool = False
    previous_phase: str | None = None
    task_op: str | None = None


def resolve_product_mode(intent: dict) -> ProductMode:
    """Derive discussion mode from product flags.

    Prefer THIS-turn execution flags (ops-derived) when callers pass them via
    ``intent`` / ``execution_intent``. Sticky historical affinity must not force
    itinerary preference / confirm gates during quote-only turns.
    """
    wants_flights = bool(intent.get("wants_flights"))
    wants_hotels = bool(intent.get("wants_hotels"))
    wants_itinerary = bool(intent.get("wants_itinerary"))
    wants_attractions = bool(intent.get("wants_attractions"))
    if wants_attractions and not wants_flights and not wants_hotels and not wants_itinerary:
        return "attractions_only"
    if wants_itinerary and not wants_flights and not wants_hotels:
        return "itinerary_only"
    if wants_hotels and not wants_flights and not wants_itinerary and not wants_attractions:
        return "hotel_only"
    if wants_flights and wants_hotels and not wants_itinerary and not wants_attractions:
        return "quotes_only"
    if wants_flights and not wants_hotels and not wants_itinerary and not wants_attractions:
        return "flights_only"
    if wants_flights and wants_itinerary:
        return "flights_trip"
    if wants_flights:
        return "flights_trip"
    return "full"


def collect_turn_signals(
    message: str,
    *,
    patch: dict | None = None,
    previous_phase: str | None = None,
    changed: bool = False,
) -> TurnSignals:
    """Parse control intents from the user turn + LLM patch into typed signals."""
    patch = patch or {}
    text = message or ""
    stripped = text.strip()
    retry_decline = bool(
        re.search(r"不用重试|不要重试|别重试|停止重试|don'?t\s*retry|no\s*retry", text, re.I)
    )
    # Soft decline while awaiting retry ("不用了" / "算了") — not a global cancel phrase.
    if previous_phase == "await_retry" and re.search(
        r"不用了|不要了|算了|别了|no\s*thanks|never\s*mind", text, re.I
    ):
        retry_decline = True
    retry_nearby = bool(re.search(r"只重试附近|重试附近景点|nearby\s+only", text, re.I))
    retry_accept = bool(
        retry_nearby
        or re.search(r"按原条件重试|再试一次|重新试|retry\s*(again|same)|yes.*retry", text, re.I)
        or (bool(CONFIRM_RE.fullmatch(stripped)) and previous_phase in {"await_retry", "ready"})
    )
    return TurnSignals(
        confirm=bool(patch.get("confirm")) or bool(CONFIRM_RE.fullmatch(stripped)),
        go_ahead=bool(GO_AHEAD_RE.search(text)),
        refresh=bool(REFRESH_RE.search(text)),
        changed=changed,
        delegate_prefs=bool(patch.get("delegate_remaining"))
        or bool(DELEGATE_RE.search(text))
        or bool(re.search(r"(?:只|仅)查(?:询)?(?:酒店|住宿)|直接查|预算.{0,6}不限|偏好不限|不设限", text))
        # Resolving date blockers is not a prefs turn — keep soft fields from blocking.
        or bool(
            re.search(
                r"只改出发|只改入住|仅(?:调整|改)|仍然.{0,6}回|返程(?:不变|仍)|"
                r"整体平移|以.{0,6}为准|按天|按晚|天数为准|晚数为准",
                text,
            )
        ),
        retry_accept=retry_accept and not retry_decline,
        retry_decline=retry_decline,
        retry_nearby_only=retry_nearby,
        product_mention=bool(
            mentions_itinerary(text) or mentions_hotels(text) or mentions_attractions(text)
        ),
        previous_phase=previous_phase,
        task_op=(str(patch.get("task_op")).strip() if patch.get("task_op") else None),
    )


CITY_ALIASES: tuple[tuple[str, str], ...] = (
    ("新加坡", "Singapore"),
    ("singapore", "Singapore"),
    ("东京", "Tokyo"),
    ("tokyo", "Tokyo"),
    ("大阪", "Osaka"),
    ("osaka", "Osaka"),
    ("京都", "Kyoto"),
    ("kyoto", "Kyoto"),
    ("札幌", "Sapporo"),
    ("sapporo", "Sapporo"),
    ("福冈", "Fukuoka"),
    ("fukuoka", "Fukuoka"),
    ("巴黎", "Paris"),
    ("paris", "Paris"),
    ("伦敦", "London"),
    ("london", "London"),
    ("罗马", "Rome"),
    ("rome", "Rome"),
    ("巴塞罗那", "Barcelona"),
    ("barcelona", "Barcelona"),
    ("曼谷", "Bangkok"),
    ("bangkok", "Bangkok"),
    ("首尔", "Seoul"),
    ("seoul", "Seoul"),
    ("香港", "Hong Kong"),
    ("hong kong", "Hong Kong"),
    ("台北", "Taipei"),
    ("taipei", "Taipei"),
    ("巴厘岛", "Bali"),
    ("bali", "Bali"),
    ("上海", "Shanghai"),
    ("shanghai", "Shanghai"),
    ("北京", "Beijing"),
    ("beijing", "Beijing"),
    ("悉尼", "Sydney"),
    ("sydney", "Sydney"),
    ("纽约", "New York"),
    ("new york", "New York"),
    ("迪拜", "Dubai"),
    ("dubai", "Dubai"),
    ("成都", "Chengdu"),
    ("chengdu", "Chengdu"),
    ("重庆", "Chongqing"),
    ("chongqing", "Chongqing"),
    ("广州", "Guangzhou"),
    ("guangzhou", "Guangzhou"),
    ("深圳", "Shenzhen"),
    ("shenzhen", "Shenzhen"),
    ("杭州", "Hangzhou"),
    ("hangzhou", "Hangzhou"),
    ("西安", "Xi'an"),
    ("xian", "Xi'an"),
    ("xi'an", "Xi'an"),
    ("南京", "Nanjing"),
    ("nanjing", "Nanjing"),
    ("武汉", "Wuhan"),
    ("wuhan", "Wuhan"),
    ("昆明", "Kunming"),
    ("kunming", "Kunming"),
    ("丽江", "Lijiang"),
    ("lijiang", "Lijiang"),
    ("大理", "Dali"),
    ("dali", "Dali"),
    ("厦门", "Xiamen"),
    ("xiamen", "Xiamen"),
    ("三亚", "Sanya"),
    ("sanya", "Sanya"),
    ("桂林", "Guilin"),
    ("guilin", "Guilin"),
    ("青岛", "Qingdao"),
    ("qingdao", "Qingdao"),
    ("绵阳", "Mianyang"),
    ("mianyang", "Mianyang"),
    ("宜昌", "Yichang"),
    ("yichang", "Yichang"),
)

ITINERARY_RE = re.compile(
    r"itinerar|day-by-day|things to do|what to do|plan (?:my|a|the) .{0,40}?trip|"
    r"\bvacation\b|\bholiday\b|\bwinter\s+(?:break|holiday|vacation)\b|"
    r"\bsummer\s+(?:break|holiday|vacation)\b|"
    r"行程|攻略|旅游计划|安排.{0,8}(?:行程|游览)|步行游|游览建议|寒假|暑假|度假|假期出游|"
    r"规划.{0,8}(?:出行|旅行|旅游|行程)|一次出行|(?:两|三|四|五|[1-9]\d*)\s*日游|"
    r"游玩|玩\s*[一两二三四五六七八九十\d]+\s*天|计划到|"
    r"排\s*[一两二三四五六七八九十\d]+\s*天",
    re.I,
)
HOTEL_RE = re.compile(
    r"\bhotels?\b|accommodation|check-?in|订房|酒店|住宿|查房|客房|入住者|"
    r"(?:查询|查|订)(?:一下)?(?:酒店|住宿)|每晚.{0,12}(?:元|块|CNY|RMB|人民币)",
    re.I,
)
ATTRACTIONS_RE = re.compile(
    r"5\s*A|五A|景区|景点|名录|文旅部|官方等级|附近(?:的)?(?:普通)?景点|"
    r"wikipedia|维基百科|地图",
    re.I,
)
ATTRACTIONS_ONLY_RE = re.compile(
    r"(?:只|仅)查(?:询)?(?:景点|景区|5\s*A|五A|名录)|只(?:看|要)(?:景点|景区|5\s*A)|"
    r"(?:只|仅)查(?:询)?.{0,16}(?:5\s*A|五A|景区|景点|名录)|"
    r"请仅查(?:询)?.{0,20}(?:5\s*A|五A|景区|景点|名录)|"
    r"(?:有哪些|哪些).{0,12}(?:5\s*A|五A|景区)|国家\s*5\s*A|全国.{0,8}5\s*A|"
    r"官方\s*5\s*A|官方等级|附近(?:的)?(?:普通)?景点(?:和地图)?|"
    r"是独立的国家\s*5\s*A|查.{0,8}市名录|不要机票酒店|不查机酒",
    re.I,
)
EXCLUDE_FLIGHTS_HOTELS_RE = re.compile(
    r"不查(?:询)?(?:机票|酒店|航班|住宿|机酒)|不要(?:机票|酒店|航班|机酒)|"
    r"不查询(?:机票|酒店|航班|住宿|机酒)|(?:只|仅)查(?:询)?景点|只安排|"
    r"步行游览|步行游",
    re.I,
)
FLIGHT_RE = re.compile(
    r"\bflights?\b|flight\s+tickets?|book(?:ing)?\s+(?:the\s+|a\s+)?(?:flight\s+)?tickets?\b|"
    r"book(?:ing)?\s+(?:a\s+)?flight|airfare|\btickets?\s+and\s+(?:a\s+)?hotel|"
    r"\bwill\s+(?:depart|fly|leave)\b|\bdepart(?:ing|ure)?\s+from\b|\bfly\s+(?:from|to)\b|"
    r"\bflying\s+(?:from|to)\b|"
    # Bare 出发 often means trip start date ("6月1日出发"), not a flight search.
    r"机票|航班|订票|出发地|飞往|飞去|往返(?:机票|航班)?|单程(?:机票|航班)?|"
    r"(?:查询|查)(?:一下)?(?:机票|航班)",
    re.I,
)
UNRELATED_RE = re.compile(r"\b(python|javascript|joke|homework)\b|写(一个)?(代码|脚本)|讲个笑话", re.I)
DELEGATE_RE = re.compile(
    r"you decide|you decice|up to you|no preference|don't mind|anything is fine|"
    r"decide everything(?:\s+else)?(?:\s+for me)?|decide the (?:else|rest)|"
    r"everything else|the rest(?:\s+is up to you)?|"
    r"you choose|rest is up to you|"
    r"随便|你决定|你来定|你看着|无所谓|都可以|交给你|其余.*你定|其他.*你定|"
    r"不设限|不限|偏好不限|筛选条件.{0,6}不",
    re.I,
)
ORIGIN_CITY_RE = re.compile(
    r"(?:depart(?:ing|ure)?\s+from|leaving\s+from|fly(?:ing)?\s+from|start(?:ing)?\s+from|from|"
    r"出发地?(?:是|为|:)?|从)\s*",
    re.I,
)
DESTINATION_CITY_RE = re.compile(
    r"(?:trip(?:\s+will\s+be)?(?:\s+in)?|stay(?:ing)?(?:\s+in)?|visit(?:ing)?|"
    r"destination(?:\s+is)?|going\s+to|head(?:ing)?\s+to|"
    r"(?:will\s+be|be)\s+in|in|to|去|到|前往|玩)\s*",
    re.I,
)
# Prefix must END with the cue so "plan to depart from Guangzhou" is origin
# (not destination via the stray "to" in "plan to").
_ORIGIN_PREFIX_END_RE = re.compile(
    r"(?:depart(?:ing|ure)?\s+from|leaving\s+from|fly(?:ing)?\s+from|start(?:ing)?\s+from|"
    r"(?<![A-Za-z])from|出发地?(?:是|为|:)?|从)\s*$",
    re.I,
)
_DESTINATION_PREFIX_END_RE = re.compile(
    r"(?:trip(?:\s+will\s+be)?(?:\s+in)?|stay(?:ing)?(?:\s+in)?|visit(?:ing)?|"
    r"destination(?:\s+is)?|going\s+to|head(?:ing)?\s+to|"
    r"(?:will\s+be|be)\s+in|(?<![A-Za-z])(?:in|to)|去|到|前往|玩)\s*$",
    re.I,
)
_ASK_DESTINATION_RECOMMEND_RE = re.compile(
    r"(?:you\s+should\s+)?recommend(?:\s+\w+){0,3}\s*(?:destination|place|city|where)|"
    r"suggest(?:\s+\w+){0,3}\s*(?:destination|place|city)|"
    r"(?:please\s+)?(?:recommend|suggest)\s+(?:one|a\s+place|where)|"
    r"where\s+should\s+i\s+(?:go|visit|travel)|"
    r"pick\s+(?:a|the|my)\s+destination|"
    r"推荐(?:一下)?(?:目的地|地方|城市|去处)|帮我选(?:个)?(?:目的地|地方)",
    re.I,
)
_SOLO_TRAVELER_RE = re.compile(
    r"\b(?:alone|solo|by\s+myself|just\s+me|only\s+me|on\s+my\s+own|"
    r"traveling\s+solo|travelling\s+solo|myself\s+only)\b|"
    r"一个人|独自(?:一人|去|旅行|旅游)?|自己一人",
    re.I,
)
CONFIRM_RE = re.compile(
    r"\s*(yes|yeah|yep|ok|okay|sure|go ahead|sounds good|looks good|confirm|confirmed|可以|好的|好|行|确认|就这样|没问题|嗯|对|是的)\s*[.!?！。]?\s*",
    re.I,
)
GO_AHEAD_RE = re.compile(
    r"直接安排|直接查|不用确认|不用再问|开始搜|帮我订|"
    r"go ahead|just (?:book|search|plan)|search now",
    re.I,
)
REFRESH_RE = re.compile(
    r"再搜|重新搜|重新查|再查|重查|换一家|其他酒店|other hotels|search again|refresh|look\s*again",
    re.I,
)

MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
CN_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
    "一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6,
}
LABELS = {
    "zh": {
        "destination": "目的地",
        "dates": "出发日期（有几天行程时默认住天数减一晚）",
        "nights": "住几晚",
        "duration": "行程几天，或离开日期",
        "date_conflict": "天数和晚数对不上：回复「按晚数」「按天数」，或明确「5天5晚都要」",
        "date_order": "退房日不能早于入住日，请更正日期",
        "date_change_ambiguous": "你说的新日期是改出发/入住、改返程，还是整体平移？请说明一下",
        "travelers": "几位旅客",
        "departure_city": "机票出发城市",
        "interests": "行程偏好，例如博物馆、美食或自然",
        "pace": "每天的节奏：轻松、适中或紧凑",
        "hotel_budget": "酒店每晚预算",
        "hotel_area": "想住的区域",
    },
    "en": {
        "destination": "the destination",
        "dates": "the travel dates, or a start date (an N-day trip defaults to N-1 nights)",
        "nights": "how many nights to book",
        "duration": "how many days this trip lasts, or the date you leave",
        "date_conflict": "which to follow: reply \"nights\", \"days\", or \"keep both 5 days and 5 nights\"",
        "date_order": "checkout cannot be before check-in — please correct the dates",
        "date_change_ambiguous": "should the new date change departure/check-in, return, or shift the whole trip?",
        "travelers": "how many travelers",
        "departure_city": "which city you will fly from",
        "interests": "what you want to spend time on, such as museums, food, or nature",
        "pace": "the daily pace: relaxed, moderate, or packed",
        "hotel_budget": "the nightly hotel budget",
        "hotel_area": "which area you want to stay in",
    },
}


def empty_brief() -> dict[str, Any]:
    return {
        "destination": None,
        "destination_label": None,
        "destination_criteria": None,
        "destination_options": None,
        "destination_season_hint": None,
        "start_date": None,
        "end_date": None,
        "days": None,
        "nights": None,
        "travelers": None,
        "travelers_source": None,  # "explicit" | "mode_default" | None
        "departure_city": None,
        "interests": None,
        "pace": None,
        "hotel_budget_per_night": None,
        "hotel_budget_currency": None,
        "hotel_area": None,
        "scenic_5a_only": False,
        "scenic_query": None,
        "scenic_national": False,
        "scenic_region": None,
        "hotel_min_stars": None,
        "date_change_ambiguous": None,
        "pending_retry": None,
        "pending_clarification": None,
        "last_executed_planning_version": None,
        "discussed": [],
        "delegated": [],
        "confirmed": False,
        "nights_explicit": False,
        "date_conflict_accepted": False,
        "discussion_phase": None,
        "language": "en",
    }


def mentions_itinerary(text: str) -> bool:
    return bool(ITINERARY_RE.search(text or ""))


def mentions_hotels(text: str) -> bool:
    return bool(HOTEL_RE.search(text or ""))


def mentions_flights(text: str) -> bool:
    return bool(FLIGHT_RE.search(text or ""))


def mentions_attractions(text: str) -> bool:
    return bool(ATTRACTIONS_RE.search(text or "")) or looks_like_live_attraction_query(text)


def looks_like_live_attraction_query(text: str) -> bool:
    """Ticket/hours/cable status about a place — not a flight product ask."""
    return bool(
        re.search(
            r"(?:还有几张票|余票|索道|门票|票价|开放时间|一定开|还能买票|营业吗|"
            r"tickets?\s+left|cable\s*car|opening\s+hours)",
            text or "",
            re.I,
        )
    )


def is_attractions_only_request(text: str) -> bool:
    return bool(ATTRACTIONS_ONLY_RE.search(text or ""))


def excludes_flights_and_hotels(text: str) -> bool:
    return bool(EXCLUDE_FLIGHTS_HOTELS_RE.search(text or ""))


def is_unrelated_switch(text: str) -> bool:
    return bool(UNRELATED_RE.search(text or ""))


def detect_trip_flags(text: str) -> dict[str, bool]:
    """Emergency intent hints when the LLM did not run. Prefer guardrail/extract_trip LLM."""
    attractions = mentions_attractions(text) or is_attractions_only_request(text)
    hotels = mentions_hotels(text)
    itinerary = mentions_itinerary(text)
    flights = mentions_flights(text)
    exclude = excludes_flights_and_hotels(text)
    # Live scenic ticket/hours questions are attraction fact lookups, not flights.
    if looks_like_live_attraction_query(text) and not re.search(
        r"机票|航班|airport|flight", text or "", re.I
    ):
        attractions = True
        flights = False
        hotels = False
    if exclude:
        hotels = False
        flights = False
    # 「玩3天，查住宿」is a stay-length cue for hotels, not a day-by-day itinerary ask.
    if hotels and itinerary and not flights and not re.search(
        r"行程|安排|规划|攻略|步行|日游|游览建议|一次出行",
        text or "",
    ):
        itinerary = False
    if is_attractions_only_request(text) or (attractions and exclude and not itinerary):
        return {
            "wants_attractions": True,
            "wants_itinerary": False,
            "wants_hotels": False,
            "wants_flights": False,
        }
    if exclude and itinerary:
        return {
            "wants_attractions": bool(attractions),
            "wants_itinerary": True,
            "wants_hotels": False,
            "wants_flights": False,
        }
    if hotels and not flights and not itinerary:
        return {
            "wants_attractions": False,
            "wants_itinerary": False,
            "wants_hotels": True,
            "wants_flights": False,
        }
    return {
        "wants_attractions": bool(attractions),
        "wants_itinerary": itinerary,
        "wants_hotels": hotels,
        "wants_flights": flights,
    }


def seed_brief_from_preferences(brief: dict, intent: dict, preferences: dict | None) -> None:
    """Apply durable profile prefs once, without overriding explicit turn facts."""
    if not preferences:
        return
    mode = resolve_product_mode(intent)
    home = (preferences.get("homeCity") or "").strip()
    if home and intent.get("wants_flights") and not brief.get("departure_city"):
        brief["departure_city"] = home
    if mode == "attractions_only":
        return
    stars = preferences.get("hotelStars")
    if stars and intent.get("wants_hotels") and brief.get("hotel_min_stars") is None:
        try:
            brief["hotel_min_stars"] = int(stars)
        except (TypeError, ValueError):
            pass
    budget = preferences.get("hotelBudgetPerNight")
    if (
        budget is not None
        and intent.get("wants_hotels")
        and brief.get("hotel_budget_per_night") is None
        and "hotel_budget" not in (brief.get("delegated") or [])
    ):
        try:
            brief["hotel_budget_per_night"] = float(budget)
            brief["hotel_budget_currency"] = preferences.get("hotelBudgetCurrency") or "CNY"
            _mark_discussed(brief, "hotel_budget")
        except (TypeError, ValueError):
            pass
    interests_raw = (preferences.get("interests") or "").strip()
    if interests_raw and intent.get("wants_itinerary") and not brief.get("interests"):
        parsed = _find_interests(interests_raw) or [
            part.strip() for part in re.split(r"[,，、/]", interests_raw) if part.strip()
        ]
        if parsed:
            brief["interests"] = parsed
            _mark_discussed(brief, "interests")
    pace_raw = (preferences.get("pace") or "").strip()
    if pace_raw and intent.get("wants_itinerary") and not brief.get("pace"):
        pace = _find_pace(pace_raw) or (
            "relaxed" if re.search(r"轻松|慢|leisure|relax", pace_raw, re.I) else pace_raw
        )
        brief["pace"] = pace
        _mark_discussed(brief, "pace")


def advance_trip_discussion(
    previous: dict | None,
    message: str,
    intent: dict,
    llm_patch: dict | None = None,
    today: date | None = None,
    history: list[dict] | None = None,
    *,
    use_text_heuristics: bool = True,
    user_preferences: dict | None = None,
    attraction_selection: dict | None = None,
    attraction_result_sets: list[dict] | None = None,
    pending_clarification: dict | None = None,
    execution_intent: dict | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge one user turn into the brief and decide whether it is ready to search.

    Agent path: pass an LLM patch and ``use_text_heuristics=False`` so semantics
    come only from the model. Text heuristics are emergency-only when the LLM is down.
    Deterministic policy always runs: N-day→N-1 nights, theme normalize, phases.
    """
    from smartflight.services.attraction_selection import match_entities_from_user_text
    from smartflight.services.pending_clarification import (
        is_open,
        planning_inputs_fingerprint,
        should_cancel_pending,
    )

    today = today or date.today()
    previous = previous or {}
    brief = empty_brief()
    brief.update(previous)
    brief["discussed"] = list(brief.get("discussed") or [])
    brief["delegated"] = list(brief.get("delegated") or [])
    if brief.get("interests") is not None:
        brief["interests"] = list(brief["interests"])
    if brief.get("destination_criteria") is not None:
        brief["destination_criteria"] = list(brief["destination_criteria"])
    if brief.get("destination_options") is not None:
        brief["destination_options"] = [dict(item) for item in brief["destination_options"]]

    # Prefer explicit pending arg, else brief-carried pending.
    if pending_clarification is not None:
        brief["pending_clarification"] = pending_clarification
    selection = dict(attraction_selection or {})
    result_sets = list(attraction_result_sets or [])

    previous_phase = previous.get("discussion_phase")
    brief["language"] = _language(message, previous)
    seed_brief_from_preferences(brief, intent, user_preferences)
    before = _material(brief)
    # Fingerprint after empty_brief defaults merge; derived nights are ignored unless explicit.
    before_fp = planning_inputs_fingerprint(brief, selection, intent)

    patch = dict(llm_patch or {})
    turn_intents = {str(item) for item in (patch.get("turn_intents") or [])}
    early_signals = collect_turn_signals(
        message or "",
        patch=patch,
        previous_phase=previous_phase,
    )

    # Incremental merge: this turn's asserted facts overwrite.
    _apply_patch(brief, patch, today, overwrite=True)
    # TurnDecision / extract_trip may clear a prior fact-check scenic_query on a new task.
    # Same-turn scenic_query / scenic_spot_name always wins over clear_scenic_query.
    if patch.get("scenic_query") or patch.get("scenic_spot_name"):
        brief["scenic_query"] = patch.get("scenic_query") or patch.get("scenic_spot_name")
    elif patch.get("clear_scenic_query") or (
        patch.get("new_task")
        and not patch.get("scenic_query")
        and not patch.get("scenic_spot_name")
    ):
        brief["scenic_query"] = None
    text_touched: set[str] = set()
    if use_text_heuristics:
        text_touched = _apply_text(
            brief,
            message or "",
            today,
            skip_destination=early_signals.refresh,
        )
        _fill_gaps_from_history(brief, history, today)

    if not early_signals.refresh:
        _resolve_open_destination(
            brief,
            message or "",
            patch,
            previous_phase=previous_phase,
            today=today,
            use_text_heuristics=use_text_heuristics,
        )

    # Structural follow-up: bare "3" while constraints ask for travelers.
    if (
        not brief.get("travelers")
        and previous_phase == "constraints"
        and brief.get("destination")
    ):
        bare = re.fullmatch(r"\s*(\d{1,2})\s*[.!！。]?\s*", message or "")
        if bare and 1 <= int(bare.group(1)) <= 20:
            _set_travelers(brief, int(bare.group(1)), source="explicit")

    date_keys = {"start_date", "end_date", "days", "nights"}
    patch_date_touched = {key for key in date_keys if patch.get(key) is not None}
    date_touched = patch_date_touched | (text_touched & date_keys)
    _recompute_dates_after_turn(brief, date_touched)

    # Gate prefs / confirm on THIS-turn execution products when provided.
    gate_intent = execution_intent if isinstance(execution_intent, dict) else intent
    mode = resolve_product_mode(gate_intent)
    _invalidate_mode_defaults(brief, mode)
    _apply_control_signals(
        brief,
        gate_intent,
        message or "",
        patch,
        use_text_heuristics=use_text_heuristics,
        mode=mode,
        signals=early_signals,
    )
    _resolve_date_conflict(
        brief,
        message or "",
        previous_phase=previous_phase,
        resolution=patch.get("date_conflict_resolution"),
        use_text_heuristics=use_text_heuristics,
    )
    _normalize_dates(brief)
    _fill_itinerary_end(brief, intent)

    material_changed = _material(brief) != before
    # Selection mentions against retained catalogs also invalidate a prior plan.
    selection_delta = False
    if result_sets and (message or "").strip():
        named = match_entities_from_user_text(message, result_sets)
        mentioned = list(named.get("entity_ids") or [])
        if named.get("ordinals"):
            selection_delta = True
        if mentioned and set(mentioned) != set(selection.get("selected_ids") or []):
            selection_delta = True
    after_fp = planning_inputs_fingerprint(brief, selection, intent)
    planning_changed = after_fp != before_fp or selection_delta
    changed = material_changed or planning_changed
    if changed and previous.get("confirmed"):
        brief["confirmed"] = False

    task_op = str(patch.get("task_op") or "").strip() or None
    cancel_requested = bool(
        patch.get("cancel_pending")
        or "cancel_pending" in turn_intents
        or task_op == "cancel_task"
    )
    # Structured task lifecycle only — never keyword kill-switches.
    new_task_requested = bool(
        task_op == "new_task"
        or "request_destination_suggestions" in turn_intents
        or "clear_destination" in turn_intents
        or patch.get("new_task")
    )
    # Assist / discuss_results / answer_clarification must keep an open pending task.
    preserve_pending = task_op in {
        "assist",
        "discuss_results",
        "answer_clarification",
        "continue_task",
        "modify_task",
    }
    if (not preserve_pending) and should_cancel_pending(
        brief.get("pending_clarification"),
        intent=intent,
        brief=brief,
        signals_changed=material_changed,
        cancel_requested=cancel_requested,
        new_task_requested=new_task_requested,
        task_op=task_op,
    ):
        from smartflight.services.pending_clarification import cancel_pending

        brief["pending_clarification"] = cancel_pending(brief.get("pending_clarification"))
        brief["pending_clarification"] = None

    signals = collect_turn_signals(
        message or "",
        patch=patch,
        previous_phase=previous_phase,
        changed=changed,
    )
    if early_signals.delegate_prefs:
        signals.delegate_prefs = True

    clarification = transition(
        brief,
        gate_intent,
        mode,
        signals,
        message=message or "",
        attraction_selection=selection,
    )
    brief["discussion_phase"] = clarification["phase"]
    brief["confirmed"] = bool(clarification["can_plan"] or clarification["action"] == "hold")
    return brief, clarification


def _apply_control_signals(
    brief: dict,
    intent: dict,
    message: str,
    patch: dict,
    *,
    use_text_heuristics: bool,
    mode: ProductMode | None = None,
    signals: TurnSignals | None = None,
) -> None:
    # Prefer LLM flag / TurnSignals; message phrase only on emergency heuristic path.
    # Destination pick already handled "you decide" as choosing the top city.
    if not brief.get("destination") and (brief.get("destination_options") or brief.get("destination_criteria")):
        return
    mode = mode or resolve_product_mode(intent)
    req = MODE_REQUIREMENTS[mode]
    delegate = bool(signals.delegate_prefs) if signals else bool(patch.get("delegate_remaining"))
    if use_text_heuristics and not delegate:
        delegate = _is_delegate(message)
    # Modes with empty prefs always auto-delegate soft fields.
    if req.get("prefs") == ():
        delegate = True
    if not delegate:
        return
    for field_name in _unresolved_preferences(brief, intent, mode=mode):
        if field_name not in brief["delegated"]:
            brief["delegated"].append(field_name)
        if field_name not in brief["discussed"]:
            brief["discussed"].append(field_name)


def _language(message: str, previous: dict) -> str:
    stripped = (message or "").strip()
    if stripped and CONFIRM_RE.fullmatch(stripped) and previous.get("language"):
        return previous["language"]
    if re.search(r"[\u4e00-\u9fff]", message or ""):
        return "zh"
    if re.search(r"[A-Za-z]", message or ""):
        return "en"
    return previous.get("language") or "en"


def _material(brief: dict) -> tuple:
    interests = brief.get("interests")
    # Policy-derived nights (from N-day → N-1) are not a user edit.
    nights = brief.get("nights") if brief.get("nights_explicit") else None
    return (
        brief.get("destination"),
        tuple(brief.get("destination_criteria") or []),
        brief.get("destination_season_hint"),
        brief.get("start_date"),
        brief.get("end_date"),
        brief.get("days"),
        nights,
        tuple(interests or []),
        brief.get("pace"),
        brief.get("hotel_budget_per_night"),
        brief.get("hotel_budget_currency"),
        brief.get("hotel_area"),
        brief.get("travelers"),
        brief.get("departure_city"),
        bool(brief.get("nights_explicit")),
        bool(brief.get("date_conflict_accepted")),
        tuple(brief.get("delegated") or []),
    )


def _apply_text(
    brief: dict,
    message: str,
    today: date,
    *,
    skip_destination: bool = False,
) -> set[str]:
    """Apply facts found in the current message. Every extracted field overwrites.

    Returns the set of brief keys this turn touched (for date recomputation).
    """
    touched: set[str] = set()
    if not (message or "").strip():
        return touched

    if not skip_destination:
        destination, label = _find_destination(message)
        if destination:
            brief["destination"] = destination
            brief["destination_label"] = label or destination
            touched.add("destination")

    travelers = _find_travelers(message)
    if travelers:
        _set_travelers(brief, travelers, source="explicit")
        touched.add("travelers")

    departure_city = find_departure_city(message)
    if departure_city:
        brief["departure_city"] = departure_city
        touched.add("departure_city")

    # Ambiguous single-date rewrite while a range is already known (T61).
    if (
        brief.get("start_date")
        and brief.get("end_date")
        and re.search(r"改到|改成|改为|改去", message or "")
        and not re.search(r"出发|入住|返程|返回|退房|整体|平移", message or "")
    ):
        ambiguous_date = _find_dates(message, today)
        if ambiguous_date.get("start_date") and not ambiguous_date.get("end_date"):
            brief["date_change_ambiguous"] = ambiguous_date["start_date"]
            touched.add("date_change_ambiguous")
            return touched

    if brief.get("date_change_ambiguous") and re.search(
        r"只改出发|只改入住|仅(?:调整|改).{0,8}(?:出发|入住)|仍然.{0,6}回|"
        r"返程(?:不变|仍)|整体平移|改两端",
        message or "",
    ):
        target = brief.get("date_change_ambiguous")
        if re.search(
            r"只改出发|只改入住|仅(?:调整|改).{0,8}(?:出发|入住)|仍然.{0,6}回|返程(?:不变|仍)",
            message or "",
        ):
            brief["start_date"] = target
            # keep end_date
        elif re.search(r"整体平移|改两端", message or ""):
            if brief.get("start_date") and brief.get("end_date") and target:
                span = (
                    date.fromisoformat(brief["end_date"]) - date.fromisoformat(brief["start_date"])
                ).days
                brief["start_date"] = target
                brief["end_date"] = (
                    date.fromisoformat(target) + timedelta(days=span)
                ).isoformat()
        brief["date_change_ambiguous"] = None
        brief["nights"] = None
        touched.add("start_date")
        touched.add("end_date")

    parsed_dates = _find_dates(message, today)
    for key in ("start_date", "end_date", "days", "nights"):
        if parsed_dates.get(key) is not None and not brief.get("date_change_ambiguous"):
            brief[key] = parsed_dates[key]
            touched.add(key)
    if parsed_dates.get("nights") is not None or parsed_dates.get("end_date"):
        brief["nights_explicit"] = True
        touched.add("nights_explicit")
    if touched & {"start_date", "days", "nights", "end_date"}:
        brief["date_conflict_accepted"] = False

    interests = _find_interests(message)
    if interests:
        brief["interests"] = interests
        _mark_discussed(brief, "interests")
        _undelegate(brief, "interests")
        touched.add("interests")

    pace = _find_pace(message)
    if pace:
        brief["pace"] = pace
        _mark_discussed(brief, "pace")
        _undelegate(brief, "pace")
        touched.add("pace")

    budget, currency = _find_budget(message)
    if budget is not None:
        brief["hotel_budget_per_night"] = budget
        brief["hotel_budget_currency"] = currency
        _mark_discussed(brief, "hotel_budget")
        _undelegate(brief, "hotel_budget")
        touched.add("hotel_budget_per_night")

    area = _find_area(message)
    if area:
        brief["hotel_area"] = area
        _mark_discussed(brief, "hotel_area")
        _undelegate(brief, "hotel_area")
        touched.add("hotel_area")

    if _mentions_5a_only(message):
        brief["scenic_5a_only"] = True
        touched.add("scenic_5a_only")
    scenic_query = _find_scenic_query(message)
    if scenic_query and _is_specific_scenic_name(scenic_query):
        brief["scenic_query"] = scenic_query
        touched.add("scenic_query")
    elif brief.get("scenic_query") and not _is_specific_scenic_name(str(brief.get("scenic_query"))):
        # Drop list-query leftovers that would zero out the 5A catalog filter.
        brief["scenic_query"] = None
        touched.add("scenic_query")
    if re.search(r"全国.{0,8}(?:5\s*A|五A|名录)|国家\s*5\s*A.{0,6}名录", message or "", re.I):
        brief["scenic_national"] = True
        brief["scenic_5a_only"] = True
        touched.add("scenic_national")
    region = _find_scenic_region(message)
    if region:
        brief["scenic_region"] = region
        if not brief.get("destination"):
            brief["destination"] = region
            brief["destination_label"] = region
            touched.add("destination")
        touched.add("scenic_region")

    stars = _find_hotel_stars(message)
    if stars is not None:
        brief["hotel_min_stars"] = stars
        touched.add("hotel_min_stars")

    # "1人1间" / bare guest count for hotel-only.
    if not brief.get("travelers"):
        room = re.search(r"(\d+)\s*人(?:\s*\d+\s*间)?|(\d+)\s*间", message or "")
        if room:
            _set_travelers(brief, int(room.group(1) or room.group(2) or 1), source="explicit")
            touched.add("travelers")

    return touched


def _set_travelers(brief: dict, value: int, *, source: str) -> None:
    brief["travelers"] = int(value)
    brief["travelers_source"] = source


def _invalidate_mode_defaults(brief: dict, mode: ProductMode) -> None:
    """Drop values that were only filled as another mode's convenience default."""
    hard = set(MODE_REQUIREMENTS[mode]["hard"])
    if "travelers" in hard and brief.get("travelers_source") == "mode_default":
        brief["travelers"] = None
        brief["travelers_source"] = None


def _recompute_dates_after_turn(brief: dict, date_touched: set[str]) -> None:
    """Invalidate derived checkout when start/days/nights change this turn."""
    if not date_touched:
        return
    if date_touched & {"start_date", "days", "nights"} and "end_date" not in date_touched:
        brief["end_date"] = None
    if date_touched & {"start_date", "days", "nights", "end_date"}:
        brief["date_conflict_accepted"] = False
    if "days" in date_touched and "nights" not in date_touched:
        # Keep an explicit checkout/nights so day↔night conflicts can be clarified (T36).
        if not (brief.get("nights_explicit") and brief.get("nights") is not None):
            brief["nights"] = None
            brief["nights_explicit"] = False


def _resolve_open_destination(
    brief: dict,
    message: str,
    patch: dict,
    *,
    previous_phase: str | None,
    today: date,
    use_text_heuristics: bool = True,
) -> None:
    """Refresh destination shortlist / accept a pick. Patch is authority on agent path."""
    language = brief.get("language") or "en"
    previous_criteria = list(brief.get("destination_criteria") or [])
    previous_season = brief.get("destination_season_hint")

    patch_tags = normalize_criteria(patch.get("destination_criteria"))
    inferred_tags: list[str] = []
    season = None
    if use_text_heuristics:
        inferred = infer_destination_criteria(message, today)
        inferred_tags = list(inferred.get("tags") or [])
        season = inferred.get("season_hint")
    if isinstance(patch.get("destination_season_hint"), str) and patch["destination_season_hint"].strip():
        season = patch["destination_season_hint"].strip().lower()

    new_tags: list[str] | None = None
    if patch_tags:
        new_tags = patch_tags
    elif use_text_heuristics and inferred_tags:
        new_tags = inferred_tags

    turn_intents = {str(item) for item in (patch.get("turn_intents") or [])}
    clear_destination = bool(patch.get("clear_destination")) or (
        "clear_destination" in turn_intents
        or "request_destination_suggestions" in turn_intents
    )
    wants_suggestions = bool(patch.get("wants_destination_suggestions")) or clear_destination
    if use_text_heuristics:
        wants_suggestions = wants_suggestions or bool(inferred_tags) or bool(
            _ASK_DESTINATION_RECOMMEND_RE.search(message or "")
        )

    criteria_changed = False
    if new_tags is not None:
        if new_tags != previous_criteria or (season is not None and season != previous_season):
            criteria_changed = True
        brief["destination_criteria"] = new_tags
        if season is not None:
            brief["destination_season_hint"] = season

    named_destination: str | None = None
    named_label: str | None = None
    if use_text_heuristics:
        named_destination, named_label = _find_destination(message)
    elif isinstance(patch.get("destination"), str) and patch["destination"].strip():
        named_destination = patch["destination"].strip()
        named_label = named_destination

    if clear_destination:
        brief["destination"] = None
        brief["destination_label"] = None
        brief["destination_options"] = None
        if not brief.get("destination_criteria"):
            brief["destination_criteria"] = previous_criteria or inferred_tags or ["warm"]
    if criteria_changed and brief.get("destination") and not named_destination:
        brief["destination"] = None
        brief["destination_label"] = None

    # Safety: origin must not double as destination when suggestions were requested.
    dep = (brief.get("departure_city") or "").strip().lower()
    dest = (brief.get("destination") or "").strip().lower()
    if (
        dest
        and dep
        and dest == dep
        and (brief.get("destination_criteria") or wants_suggestions or clear_destination)
        and not named_destination
    ):
        brief["destination"] = None
        brief["destination_label"] = None

    bare_pick = re.fullmatch(r"\s*(\d{1,2})\s*[.!！。]?\s*", message or "")
    if (
        brief.get("destination")
        and bare_pick
        and previous_phase == "destination_pick"
        and brief.get("destination_options")
    ):
        # Numbered shortlist answers must beat an LLM free-form destination this turn.
        brief["destination"] = None
        brief["destination_label"] = None

    if brief.get("destination"):
        return

    picking_from_existing = bool(
        bare_pick and previous_phase == "destination_pick" and brief.get("destination_options")
    )
    need_options = bool(brief.get("destination_criteria")) and not picking_from_existing and (
        criteria_changed
        or wants_suggestions
        or clear_destination
        or not brief.get("destination_options")
    )
    if need_options and brief.get("destination_criteria"):
        brief["destination_options"] = recommend_destinations(
            {
                "tags": brief["destination_criteria"],
                "season_hint": brief.get("destination_season_hint"),
            },
            limit=5,
            language=language,
            user_message=message,
        )

    picked = _select_destination_from_options(
        brief,
        message,
        previous_phase,
        patch,
        use_text_heuristics=use_text_heuristics,
    )
    if picked:
        brief["destination"] = picked
        brief["destination_label"] = named_label or picked


def _select_destination_from_options(
    brief: dict,
    message: str,
    previous_phase: str | None,
    patch: dict,
    *,
    use_text_heuristics: bool = True,
) -> str | None:
    options = brief.get("destination_options") or []

    # Numbered shortlist replies beat free-form LLM destinations for this turn.
    bare = re.fullmatch(r"\s*(\d{1,2})\s*[.!！。]?\s*", message or "")
    if options and bare and (
        previous_phase == "destination_pick"
        or (brief.get("destination_criteria") and not brief.get("destination"))
    ):
        index = int(bare.group(1)) - 1
        if 0 <= index < len(options):
            return options[index]["city"]

    patch_dest = patch.get("destination")
    if isinstance(patch_dest, str) and patch_dest.strip():
        chosen = patch_dest.strip()
        if not options:
            return chosen
        for option in options:
            if option["city"].lower() == chosen.lower():
                return option["city"]
        return chosen

    if not options:
        if use_text_heuristics:
            destination, _label = _find_destination(message)
            return destination
        return None

    if use_text_heuristics:
        destination, _label = _find_destination(message)
        if destination:
            for option in options:
                if option["city"].lower() == destination.lower():
                    return option["city"]
            return destination
        lowered = (message or "").lower()
        for option in options:
            city = option["city"]
            if city.lower() in lowered:
                return city

    if previous_phase == "destination_pick" and (
        _is_delegate(message) or bool(patch.get("delegate_remaining"))
    ):
        return options[0]["city"]
    return None


def _fill_gaps_from_history(brief: dict, history: list[dict] | None, today: date) -> None:
    """Read earlier user messages for facts this turn did not repeat."""
    for turn in reversed(history or []):
        text = str((turn or {}).get("user_input") or "")
        if not text:
            continue
        if not brief.get("destination"):
            destination, label = _find_destination(text)
            if destination:
                brief["destination"] = destination
                brief["destination_label"] = label or destination
        if not brief.get("travelers"):
            travelers = _find_travelers(text)
            if travelers:
                _set_travelers(brief, travelers, source="explicit")
        if not brief.get("departure_city"):
            departure_city = find_departure_city(text)
            if departure_city:
                brief["departure_city"] = departure_city
        if brief.get("interests") is None:
            interests = _find_interests(text)
            if interests:
                brief["interests"] = interests
                _mark_discussed(brief, "interests")
        parsed = _find_dates(text, today)
        for key in ("start_date", "end_date", "days", "nights"):
            if brief.get(key) is None and parsed.get(key) is not None:
                brief[key] = parsed[key]
        if not brief.get("nights_explicit") and (
            (parsed.get("nights") is not None and brief.get("nights") == parsed.get("nights"))
            or (parsed.get("end_date") and brief.get("end_date") == parsed.get("end_date"))
        ):
            brief["nights_explicit"] = True


def _apply_patch(brief: dict, patch: dict, today: date, *, overwrite: bool = False) -> None:
    """Merge structured LLM fields. With overwrite=True, this turn's values win."""
    if not patch:
        return
    del today

    def _absent(key: str) -> bool:
        return overwrite or brief.get(key) in (None, [], "")

    turn_intents = {str(item) for item in (patch.get("turn_intents") or [])}
    if patch.get("clear_destination") or "clear_destination" in turn_intents or (
        "request_destination_suggestions" in turn_intents
    ):
        brief["destination"] = None
        brief["destination_label"] = None
        brief["destination_options"] = None

    destination = patch.get("destination")
    if isinstance(destination, str) and destination.strip() and _absent("destination"):
        candidate = destination.strip()
        # Structural place gate — never accept product-scope / verbal fragments as cities.
        if _is_plausible_place_token(candidate):
            brief["destination"] = candidate
            brief["destination_label"] = candidate
        else:
            logger.info(
                "Rejected non-place destination token from patch",
                extra={"token": candidate[:40]},
            )

    if patch.get("destination_criteria") is not None and (
        overwrite or brief.get("destination_criteria") in (None, [], "")
    ):
        tags = normalize_criteria(patch.get("destination_criteria"))
        if tags:
            brief["destination_criteria"] = tags

    if isinstance(patch.get("destination_season_hint"), str) and patch["destination_season_hint"].strip():
        if overwrite or not brief.get("destination_season_hint"):
            brief["destination_season_hint"] = patch["destination_season_hint"].strip().lower()

    departure = patch.get("departure_city")
    if isinstance(departure, str) and departure.strip() and _absent("departure_city"):
        brief["departure_city"] = departure.strip()

    if patch.get("travelers") is not None and _absent("travelers"):
        try:
            _set_travelers(brief, int(patch["travelers"]), source="explicit")
        except (TypeError, ValueError):
            pass

    for key in ("start_date", "end_date"):
        value = patch.get(key)
        if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) and _absent(key):
            brief[key] = value

    for key in ("days", "nights"):
        if patch.get(key) is not None and _absent(key):
            try:
                brief[key] = int(patch[key])
            except (TypeError, ValueError):
                pass

    if patch.get("interests") is not None and (overwrite or brief.get("interests") is None):
        themes = normalize_themes(patch["interests"])
        if themes:
            brief["interests"] = themes
            _mark_discussed(brief, "interests")
            _undelegate(brief, "interests")

    if patch.get("pace") and _absent("pace"):
        brief["pace"] = str(patch["pace"]).strip().lower()
        _mark_discussed(brief, "pace")
        _undelegate(brief, "pace")

    if patch.get("hotel_budget_per_night") is not None and _absent("hotel_budget_per_night"):
        try:
            brief["hotel_budget_per_night"] = float(patch["hotel_budget_per_night"])
            _mark_discussed(brief, "hotel_budget")
            _undelegate(brief, "hotel_budget")
        except (TypeError, ValueError):
            pass

    if patch.get("hotel_area") and _absent("hotel_area"):
        brief["hotel_area"] = str(patch["hotel_area"]).strip()
        _mark_discussed(brief, "hotel_area")
        _undelegate(brief, "hotel_area")

    # Scenic slots from extract_trip (validated upstream); never accept category fragments.
    from smartflight.services.intent_validate import apply_scenic_patch_to_brief, is_concrete_scenic_name

    apply_scenic_patch_to_brief(brief, patch)
    if patch.get("scenic_5a_only") is True or patch.get("scenic_grade_filter"):
        brief["scenic_5a_only"] = True
    if patch.get("scenic_national") is True:
        brief["scenic_national"] = True
        brief["scenic_5a_only"] = True
    if isinstance(patch.get("scenic_query"), str) and is_concrete_scenic_name(patch["scenic_query"]):
        brief["scenic_query"] = patch["scenic_query"].strip()

    if patch.get("nights_explicit") is True:
        brief["nights_explicit"] = True
    elif patch.get("nights_explicit") is False:
        brief["nights_explicit"] = False
    elif overwrite and (patch.get("end_date") or patch.get("nights") is not None):
        # Stated nights/checkout from the model without an explicit flag.
        if patch.get("nights_explicit") is None and (
            patch.get("end_date") or "nights" in patch
        ):
            # Default nights from days alone → not explicit; explicit only if model said so
            # or user-facing nights were the source (nights without days-only derivation).
            if patch.get("nights") is not None and patch.get("days") is None:
                brief["nights_explicit"] = True
            elif patch.get("end_date"):
                brief["nights_explicit"] = True

    if overwrite and any(key in patch for key in ("days", "nights", "end_date", "start_date")):
        brief["date_conflict_accepted"] = False


def _has_day_night_conflict(brief: dict) -> bool:
    days = brief.get("days")
    nights = brief.get("nights")
    return bool(
        days is not None
        and nights is not None
        and brief.get("nights_explicit")
        and not brief.get("date_conflict_accepted")
        and int(days) != int(nights) + 1
    )


def _resolve_date_conflict(
    brief: dict,
    message: str,
    *,
    previous_phase: str | None,
    resolution: str | None = None,
    use_text_heuristics: bool = True,
) -> None:
    """Unstick day/night mismatches when the user picks a side or keeps both."""
    if not _has_day_night_conflict(brief) and previous_phase != "constraints":
        return
    if not _has_day_night_conflict(brief):
        return

    days = brief.get("days")
    nights = brief.get("nights")

    if resolution == "nights" and nights is not None:
        brief["days"] = int(nights) + 1
        brief["date_conflict_accepted"] = False
        brief["end_date"] = None
        return
    if resolution == "days" and days is not None:
        brief["nights"] = max(int(days) - 1, 1)
        brief["nights_explicit"] = True
        brief["date_conflict_accepted"] = False
        brief["end_date"] = None
        return
    if resolution == "keep_both":
        brief["date_conflict_accepted"] = True
        brief["end_date"] = None
        return

    if not use_text_heuristics:
        return

    text = message or ""
    lowered = text.lower()
    mentions_days = bool(re.search(r"\b\d+\s*-?\s*days?\b|[一两二三四五六七八九十\d]+\s*天", text, re.I))
    mentions_nights = bool(re.search(r"\b\d+\s*-?\s*nights?\b|[一两二三四五六七八九十\d]+\s*晚", text, re.I))

    stripped = lowered.strip().strip(".!！。")
    prefer_nights = stripped in {"nights", "night", "晚", "按晚", "按晚数", "住晚"} or bool(
        re.search(r"\b(use|follow|keep|by)\s+nights?\b|\bnights?\s+only\b|按晚|住晚|晚数为准", lowered)
    )
    prefer_days = stripped in {"days", "day", "天", "按天", "按天数"} or bool(
        re.search(
            r"\b(use|follow|keep|by)\s+days?\b|\bdays?\s+only\b|按天|天数为准|以.{0,8}天为准",
            lowered,
        )
    )
    keep_both = bool(
        re.search(
            r"\bkeep both\b|\bboth\b|都要|都按|都行|就这样|"
            r"(?:\d+\s*-?\s*days?\s*(?:and|&|/)?\s*\d+\s*-?\s*nights?)|"
            r"(?:\d+\s*-?\s*nights?\s*(?:and|&|/)?\s*\d+\s*-?\s*days?)|"
            r"(?:[一两二三四五六七八九十\d]+\s*天\s*[和与及]?\s*[一两二三四五六七八九十\d]+\s*晚)|"
            r"(?:[一两二三四五六七八九十\d]+\s*晚\s*[和与及]?\s*[一两二三四五六七八九十\d]+\s*天)",
            lowered,
        )
    )

    if prefer_nights and nights is not None and not prefer_days:
        brief["days"] = int(nights) + 1
        brief["date_conflict_accepted"] = False
        brief["end_date"] = None
        return
    if prefer_days and days is not None and not prefer_nights:
        brief["nights"] = max(int(days) - 1, 1)
        brief["nights_explicit"] = True
        brief["date_conflict_accepted"] = False
        brief["end_date"] = None
        return
    if keep_both or (mentions_days and mentions_nights):
        # Hotel checkout follows nights; itinerary keeps the stated day count.
        brief["date_conflict_accepted"] = True
        brief["end_date"] = None
        return


def _normalize_dates(brief: dict) -> None:
    """Fill missing nights/end from the usual N-day ⇒ N-1-night hotel stay."""
    from smartflight.services.trip_context import sync_trip_dates

    sync_trip_dates(brief)


def _fill_itinerary_end(brief: dict, intent: dict) -> None:
    """Ensure checkout/end date exists once start + days/nights are known."""
    del intent
    if brief.get("start_date") and brief.get("days") and not brief.get("end_date"):
        start = date.fromisoformat(brief["start_date"])
        brief["end_date"] = (start + timedelta(days=max(int(brief["days"]) - 1, 0))).isoformat()
    if brief.get("start_date") and brief.get("nights") is not None and not brief.get("end_date"):
        start = date.fromisoformat(brief["start_date"])
        brief["end_date"] = (start + timedelta(days=int(brief["nights"]))).isoformat()


def transition(
    brief: dict,
    intent: dict,
    mode: ProductMode,
    signals: TurnSignals,
    *,
    message: str = "",
    attraction_selection: dict | None = None,
) -> dict[str, Any]:
    """Phase transition table. Reads brief + mode + signals + pending clarification."""
    from smartflight.services.pending_clarification import (
        is_open,
        planning_inputs_fingerprint,
    )

    language = brief.get("language") or "en"
    req = MODE_REQUIREMENTS[mode]
    previous_phase = signals.previous_phase
    selection = attraction_selection or {}

    # --- open PendingClarification: attempt resume via plan_trip (may re-clarify) ---
    pending = brief.get("pending_clarification")
    if is_open(pending):
        question = pending.get("question") or ""
        fields = list(pending.get("unresolved_fields") or ["clarification"])
        # Side questions keep the pending task; do not route into the resolver yet.
        if signals.task_op in {"assist", "discuss_results"}:
            return _clarification(
                fields,
                question,
                "pending_clarification",
                can_plan=False,
                action="discuss",
            )
        # action=plan routes to the resolver; unresolved answers come back as discuss.
        return _clarification(
            fields,
            question,
            "pending_clarification",
            can_plan=True,
            action="plan",
        )

    # --- pending_retry (await_retry) ---
    # History task, not current intent: accept retries; decline/new facts release and continue.
    released_pending = False
    if brief.get("pending_retry"):
        if signals.retry_accept and not signals.retry_decline:
            kinds = list((brief.get("pending_retry") or {}).get("kinds") or [])
            if signals.retry_nearby_only:
                kinds = ["attractions"]
            brief["pending_retry"] = {"kinds": kinds or ["flights", "hotels", "attractions"]}
            return _ready(brief)
        task_switch = bool(
            signals.changed or signals.refresh or signals.go_ahead or signals.product_mention
        )
        if signals.retry_decline or task_switch:
            brief["pending_retry"] = None
            released_pending = True
            # Pure decline (no new facts / product ask): acknowledge and hold.
            if signals.retry_decline and not task_switch:
                return _clarification(
                    [],
                    "好的，已停止重试。需要时再说一声即可。"
                    if language == "zh"
                    else "Okay, I will not retry. Say when you want to try again.",
                    "ready",
                    can_plan=False,
                    action="hold",
                )
            # Decline+new task or material switch: fall through with pending cleared.
        else:
            question = (
                "自动重试已结束。是否按原条件再查一轮？回复「好的，按原条件重试」或「不用重试了」。"
                if language == "zh"
                else "Automatic retries finished. Retry with the same conditions? Reply yes to retry, or say no."
            )
            return _clarification(
                ["retry"],
                question,
                "await_retry",
                can_plan=False,
                action="discuss",
            )

    # --- destination shortlist ---
    if not brief.get("destination") and (
        brief.get("destination_criteria") or brief.get("destination_options")
    ):
        if not brief.get("destination_options") and brief.get("destination_criteria"):
            brief["destination_options"] = recommend_destinations(
                {
                    "tags": brief["destination_criteria"],
                    "season_hint": brief.get("destination_season_hint"),
                },
                limit=5,
                language=language,
                user_message=message,
            )
        question = _destination_pick_question(brief, language)
        return _clarification(
            ["destination_choice"],
            question,
            "destination_pick",
            can_plan=False,
            action="discuss",
        )

    # --- hard constraints / blockers ---
    needed = _missing_constraints(brief, intent, mode=mode)
    if needed:
        question = _constraint_question(
            needed,
            language,
            delegated=signals.delegate_prefs,
            brief=brief,
        )
        return _clarification(needed, question, "constraints", can_plan=False, action="discuss")

    # --- soft preferences ---
    if signals.delegate_prefs or req.get("prefs") == ():
        _delegate_open_prefs(brief, intent, mode)
    preferences = _unresolved_preferences(brief, intent, mode=mode)
    if preferences:
        question = _preference_question(preferences, language)
        return _clarification(preferences, question, "preferences", can_plan=False, action="discuss")

    # --- confirm / ready ---
    if signals.go_ahead:
        return _ready(brief)
    if signals.confirm and previous_phase == "confirm":
        return _ready(brief)

    current_fp = planning_inputs_fingerprint(brief, selection, intent)
    last_fp = brief.get("last_executed_planning_version")
    # No executed marker yet: treat as unchanged so confirmed idle turns still hold.
    # When a marker exists, drift vs that marker forces replan.
    inputs_match_last = (not last_fp) or (last_fp == current_fp)

    if previous_phase == "ready" and brief.get("confirmed") and not signals.changed:
        if signals.refresh:
            return _ready(brief)
        if _should_research_attractions(intent, brief, message, task_op=signals.task_op):
            return _ready(brief)
        if inputs_match_last:
            return _clarification([], "", "ready", can_plan=True, action="hold")
        # Selection / constraint fingerprint drifted since last execution → replan.
        return _ready(brief)

    if not req.get("confirm"):
        if (
            req.get("reconfirm_on_edit")
            and signals.changed
            and not released_pending
            and previous_phase in ("ready", "confirm", "await_retry", "pending_clarification")
        ):
            question = _confirm_question(brief, intent)
            return _clarification(
                ["confirmation"], question, "confirm", can_plan=False, action="discuss"
            )
        return _ready(brief)

    question = _confirm_question(brief, intent)
    return _clarification(["confirmation"], question, "confirm", can_plan=False, action="discuss")


def _delegate_open_prefs(brief: dict, intent: dict, mode: ProductMode) -> None:
    for field_name in _unresolved_preferences(brief, intent, mode=mode):
        if field_name not in (brief.get("delegated") or []):
            brief.setdefault("delegated", []).append(field_name)
        if field_name not in (brief.get("discussed") or []):
            brief.setdefault("discussed", []).append(field_name)


def _ready(brief: dict) -> dict[str, Any]:
    # Neutral ready copy — product-specific wording is owned by response_synth / cards.
    if brief.get("language") == "zh":
        question = "参数已齐，开始查询。"
    else:
        question = "Requirements are ready. Running the requested lookups."
    return _clarification([], question, "ready", can_plan=True, action="plan")


def _clarification(
    needed: list[str],
    question: str,
    phase: str,
    *,
    can_plan: bool,
    action: str,
) -> dict[str, Any]:
    return {
        "needed_fields": needed,
        "question": question,
        "phase": phase,
        "can_plan": can_plan,
        "action": action,
    }


def _is_attractions_lookup(intent: dict) -> bool:
    return resolve_product_mode(intent) == "attractions_only"


def _should_research_attractions(
    intent: dict,
    brief: dict,
    message: str,
    *,
    task_op: str | None = None,
) -> bool:
    """True when this turn asks for a scenic/attraction listing, not history reuse."""
    del message  # message text is not a product router
    if task_op in {"discuss_results", "assist", "answer_clarification", "continue_task"}:
        return False
    if task_op == "refresh":
        return True
    mode = resolve_product_mode(intent)
    if mode == "attractions_only":
        return True
    if intent.get("wants_attractions") and not intent.get("wants_itinerary") and not intent.get("wants_hotels"):
        return True
    # Scenic filters alone do not force research while itinerary remains the product focus.
    return False


def _is_trip_without_flights(intent: dict) -> bool:
    return not intent.get("wants_flights") and (
        intent.get("wants_itinerary") or intent.get("wants_hotels") or intent.get("wants_attractions")
    )


def _missing_constraints(
    brief: dict,
    intent: dict,
    *,
    mode: ProductMode | None = None,
) -> list[str]:
    mode = mode or resolve_product_mode(intent)
    req = MODE_REQUIREMENTS[mode]
    needed: list[str] = []

    if brief.get("date_change_ambiguous"):
        needed.append("date_change_ambiguous")
    if (
        brief.get("start_date")
        and brief.get("end_date")
        and brief["start_date"] > brief["end_date"]
    ):
        needed.append("date_order")

    hard = set(req["hard"])
    if "place" in hard:
        if not (
            brief.get("destination")
            or brief.get("scenic_query")
            or brief.get("scenic_national")
            or brief.get("scenic_region")
        ):
            needed.append("destination")
        return needed

    if "destination" in hard and not brief.get("destination"):
        needed.append("destination")

    date_status = _date_status(brief, mode=mode)
    if "dates" in hard or "stay_dates" in hard or "duration" in hard:
        if date_status == "missing":
            needed.append("dates")
        elif date_status == "nights":
            needed.append("nights")
        elif date_status == "duration":
            needed.append("duration")
        elif date_status == "conflict":
            needed.append("date_conflict")

    if "travelers" in hard and not brief.get("travelers"):
        default = req.get("default_travelers")
        if default is not None:
            _set_travelers(brief, int(default), source="mode_default")
        else:
            needed.append("travelers")
    elif "stay_dates" in hard and not brief.get("travelers"):
        default = req.get("default_travelers")
        if default is not None:
            _set_travelers(brief, int(default), source="mode_default")

    if "departure_city" in hard and not brief.get("departure_city"):
        needed.append("departure_city")
    return needed


def _date_status(brief: dict, *, mode: ProductMode | None = None, intent: dict | None = None) -> str:
    mode = mode or (resolve_product_mode(intent) if intent else "full")
    policy = MODE_REQUIREMENTS[mode]["date_policy"]
    if policy == "none":
        return "ok"
    if not brief.get("start_date"):
        if policy == "duration_ok":
            if brief.get("days"):
                return "ok"
            return "duration"
        return "missing"
    if _has_day_night_conflict(brief):
        return "conflict"
    if brief.get("days") or brief.get("nights") is not None or brief.get("end_date"):
        return "ok"
    if policy == "stay":
        return "nights"
    return "duration"


def preference_fields(intent: dict, *, mode: ProductMode | None = None) -> list[str]:
    mode = mode or resolve_product_mode(intent)
    req = MODE_REQUIREMENTS[mode]
    if req.get("prefs") == ():
        return []
    fields: list[str] = []
    # Interests / pace only when THIS turn executes itinerary planning.
    if intent.get("wants_itinerary"):
        fields.extend(["interests", "pace"])
    # Hotel budget / area are optional filters — never block execution.
    return fields


def _unresolved_preferences(
    brief: dict,
    intent: dict,
    *,
    mode: ProductMode | None = None,
) -> list[str]:
    unresolved: list[str] = []
    for field_name in preference_fields(intent, mode=mode):
        if field_name in (brief.get("delegated") or []):
            continue
        if field_name == "interests" and brief.get("interests") is not None:
            continue
        if field_name == "pace" and brief.get("pace"):
            continue
        if field_name == "hotel_budget" and brief.get("hotel_budget_per_night") is not None:
            continue
        if field_name == "hotel_area" and brief.get("hotel_area"):
            continue
        unresolved.append(field_name)
    return unresolved


def _destination_pick_question(brief: dict, language: str) -> str:
    options = brief.get("destination_options") or []
    listing = format_destination_options(options, language)
    criteria = brief.get("destination_criteria") or []
    season = brief.get("destination_season_hint")
    if language == "zh":
        mood = "、".join(criteria) if criteria else "你的偏好"
        if season:
            mood = f"{season}、{mood}"
        question = (
            f"还没有具体城市。按「{mood}」，我推荐：\n{listing}\n"
            "回复序号或城市名即可；也可以说「你来定」。"
        )
        return question
    mood = ", ".join(criteria) if criteria else "your preferences"
    if season:
        mood = f"{season}, {mood}"
    return (
        f"I don't have a specific city yet. Based on {mood}, here are options:\n"
        f"{listing}\n"
        'Reply with a number or city name, or say "you decide".'
    )


def _constraint_question(needed: list[str], language: str, *, delegated: bool, brief: dict) -> str:
    if needed == ["date_conflict"] or "date_conflict" in needed:
        days = brief.get("days")
        nights = brief.get("nights")
        if language == "zh":
            question = (
                f"目前是 {days} 天行程、住 {nights} 晚，对不上（通常 N 天对应 N-1 晚）。"
                "请回复「按晚数」「按天数」，或「都要」保留两者"
                f"（酒店按 {nights} 晚退房，行程按 {days} 天排）。"
            )
        else:
            question = (
                f"I have a {days}-day itinerary and {nights} nights booked, which do not match "
                f"(a {days}-day trip is usually {max(int(days) - 1, 0)} nights). "
                "Reply \"nights\", \"days\", or \"keep both\" "
                f"(hotel checkout follows {nights} nights; the plan keeps {days} days)."
            )
        return question + _remembered_note(brief, language)

    if "date_order" in needed:
        if language == "zh":
            return (
                f"退房日（{brief.get('end_date')}）早于入住日（{brief.get('start_date')}），"
                "请更正日期后再查。"
            ) + _remembered_note(brief, language)
        return (
            f"Checkout ({brief.get('end_date')}) is before check-in ({brief.get('start_date')}). "
            "Please correct the dates."
        ) + _remembered_note(brief, language)

    if "date_change_ambiguous" in needed:
        return LABELS[language]["date_change_ambiguous"] + _remembered_note(brief, language)

    labels = [LABELS[language][field] for field in needed if field in LABELS[language]]
    if language == "zh":
        question = "这些还没确定，我先不查价格和开放时间：" + "、".join(labels) + "。"
        if delegated:
            question += "目的地、日期和人数需要你来定，我不会替你猜。"
        return question + _remembered_note(brief, language)
    question = "I still need " + ", ".join(labels) + " before I search live prices or opening hours."
    if delegated:
        question += " I won't guess the destination, dates, or number of travelers."
    return question + _remembered_note(brief, language)


def _remembered_note(brief: dict, language: str) -> str:
    start = brief.get("start_date")
    days = brief.get("days")
    if not start and not days:
        return ""
    if language == "zh":
        parts = []
        if start:
            parts.append(f"出发日是 {start}")
        if days:
            parts.append(f"行程 {days} 天")
        return "已从对话里记下：" + "，".join(parts) + "。"
    parts = []
    if start:
        parts.append(f"start date {start}")
    if days:
        parts.append(f"a {days}-day trip")
    return " From the conversation so far I have " + " and ".join(parts) + "."


def _preference_question(needed: list[str], language: str) -> str:
    labels = [LABELS[language][field] for field in needed]
    if language == "zh":
        return (
            "硬性条件齐了。继续定这几项偏好，定完我再去查实时信息："
            + "、".join(labels)
            + "。还不想定的话，回复「你来定」。"
        )
    return (
        "The fixed details are set. Before I search live information, tell me "
        + ", ".join(labels)
        + ". Reply \"you decide\" for any of these you want me to choose."
    )


def _confirm_question(brief: dict, intent: dict) -> str:
    summary = _summary_lines(brief, intent)
    if brief.get("language") == "zh":
        return (
            "按下面的需求来安排。确认后我会重新搜索酒店价格、景点开放时间和天气，不会沿用以前查到的结果。\n"
            + "\n".join(f"- {line}" for line in summary)
            + "\n就按这个安排吗？可以回复「好的」，也可以直接改其中任何一项。"
        )
    return (
        "I will plan from this brief. After you confirm, I will search hotel prices, "
        "opening hours, and weather again instead of reusing earlier results.\n"
        + "\n".join(f"- {line}" for line in summary)
        + "\nDoes this match what you want? Reply \"yes\", or change any item."
    )


def _summary_lines(brief: dict, intent: dict) -> list[str]:
    chinese = brief.get("language") == "zh"
    lines: list[str] = []
    destination = brief.get("destination_label") or brief.get("destination")
    if destination:
        lines.append(f"目的地：{destination}" if chinese else f"Destination: {destination}")
    if intent.get("wants_flights") and brief.get("departure_city"):
        lines.append(
            f"出发城市：{brief['departure_city']}"
            if chinese
            else f"Fly from: {brief['departure_city']}"
        )
    if brief.get("start_date") or brief.get("end_date"):
        lines.append(_stay_text(brief, chinese, intent))
    if brief.get("travelers"):
        count = brief["travelers"]
        lines.append(f"旅客：{count} 位" if chinese else f"Travelers: {count}")
    if intent.get("wants_itinerary"):
        if "interests" in brief.get("delegated", []):
            lines.append("行程偏好：由我来定" if chinese else "Interests: I'll choose")
        elif brief.get("interests"):
            joined = "、".join(brief["interests"]) if chinese else ", ".join(brief["interests"])
            lines.append(f"行程偏好：{joined}" if chinese else f"Interests: {joined}")
        if "pace" in brief.get("delegated", []):
            lines.append("节奏：由我来定" if chinese else "Pace: I'll choose")
        elif brief.get("pace"):
            lines.append(f"节奏：{brief['pace']}" if chinese else f"Pace: {brief['pace']}")
    if intent.get("wants_hotels"):
        if "hotel_budget" in brief.get("delegated", []):
            lines.append("酒店预算：由我来定" if chinese else "Hotel budget: I'll choose")
        elif brief.get("hotel_budget_per_night") is not None:
            currency = brief.get("hotel_budget_currency") or ""
            amount = brief["hotel_budget_per_night"]
            lines.append(
                f"酒店预算：每晚 {amount:g} {currency}".strip()
                if chinese
                else f"Hotel budget: {amount:g} {currency} per night".strip()
            )
        if "hotel_area" in brief.get("delegated", []):
            lines.append("住宿区域：由我来定" if chinese else "Area: I'll choose")
        elif brief.get("hotel_area"):
            lines.append(f"住宿区域：{brief['hotel_area']}" if chinese else f"Area: {brief['hotel_area']}")
    return lines


def _stay_text(brief: dict, chinese: bool, intent: dict) -> str:
    start = brief.get("start_date") or "?"
    end = brief.get("end_date") or "?"
    nights = brief.get("nights")
    days = brief.get("days")
    hotel_stay = bool(
        intent.get("wants_hotels")
        and brief.get("start_date")
        and (brief.get("end_date") or brief.get("nights") is not None)
    )
    if chinese:
        if hotel_stay:
            text = f"日期：{start} 入住，{end} 离开"
            if nights is not None:
                text += f"，{nights} 晚"
            if days is not None:
                text += f"，行程 {days} 天"
            return text
        text = f"行程日期：{start} 到 {end}"
        if days is not None:
            text += f"，共 {days} 天"
        return text
    if hotel_stay:
        text = f"Dates: check in {start}, check out {end}"
        if nights is not None:
            text += f", {nights} nights"
        if days is not None:
            text += f", {days} days"
        return text
    text = f"Trip dates: {start} to {end}"
    if days is not None:
        text += f", {days} days"
    return text


def _mark_discussed(brief: dict, field: str) -> None:
    if field not in brief["discussed"]:
        brief["discussed"].append(field)


def _undelegate(brief: dict, field: str) -> None:
    brief["delegated"] = [item for item in brief["delegated"] if item != field]


def _is_delegate(message: str) -> bool:
    return bool(DELEGATE_RE.search(message or ""))


def _city_mentions(text: str) -> list[tuple[int, int, str, str]]:
    """Return (start, end, canonical name, matched alias) for every known city mention."""
    lowered = text.lower()
    mentions: list[tuple[int, int, str, str]] = []
    for alias, name in sorted(CITY_ALIASES, key=lambda item: len(item[0]), reverse=True):
        alias_lower = alias.lower()
        start = 0
        while True:
            index = lowered.find(alias_lower, start)
            if index < 0:
                index = text.find(alias, start)
                if index < 0:
                    break
                span = len(alias)
            else:
                span = len(alias_lower)
            end = index + span
            if any(index < existing_end and end > existing_start for existing_start, existing_end, _, _ in mentions):
                start = end
                continue
            mentions.append((index, end, name, alias))
            start = end
    mentions.sort(key=lambda item: item[0])
    return mentions


def _looks_like_origin_only(text: str, start: int) -> bool:
    # Look at the immediate cue before the city, not any earlier "to"/"in".
    prefix = text[max(0, start - 40):start]
    return bool(_ORIGIN_PREFIX_END_RE.search(prefix))


def _looks_like_destination(text: str, start: int) -> bool:
    prefix = text[max(0, start - 40):start]
    if _ORIGIN_PREFIX_END_RE.search(prefix):
        return False
    return bool(_DESTINATION_PREFIX_END_RE.search(prefix))


def _is_plausible_place_token(token: str) -> bool:
    """Structural place-name gate — not a phrase blacklist.

    Rejects verbal / product-scope fragments that the hotel/scenic cue regex may capture
    (e.g. '，不查机票酒店' must not yield destination='不查机票').
    """
    candidate = (token or "").strip()
    if len(candidate) < 2:
        return False
    # Verbal / discourse openings are not toponyms.
    if re.match(
        r"^(?:不|别|勿|没|非|未|请|帮|再|另|只|仅|都|也|还|又|很|更|最|已|先|后)",
        candidate,
    ):
        return False
    if re.match(r"^(?:查|询|搜|找|订|排|围|绕|改|换|开|关|看|说|问|答)", candidate):
        return False
    # Product / trip nouns are not destinations by themselves.
    if re.fullmatch(
        r"(?:机票|酒店|航班|住宿|行程|景点|景区|名录|两天|两日|三日|几天|核心|地方)",
        candidate,
    ):
        return False
    # Known city aliases are always acceptable.
    lowered = candidate.lower()
    for alias, canon in CITY_ALIASES:
        if candidate == alias or candidate == canon or lowered == alias.lower() or lowered == canon.lower():
            return True
    # Toponymic endings.
    if re.search(r"(?:市|县|州|盟|旗|镇|区|岛|山|湖|江|河|港|湾)$", candidate):
        return True
    # Weak bare Chinese place (丽江/桂林): only 2–3 chars, no digits/latin, no verb stem.
    if re.fullmatch(r"[\u4e00-\u9fff]{2,3}", candidate):
        return True
    if re.fullmatch(r"[A-Za-z][A-Za-z\s\-]{1,40}", candidate):
        return True
    return False


def _find_destination(text: str) -> tuple[str | None, str | None]:
    """Trip destination only. 'From Shanghai' is an origin, not the place to visit."""
    # Refresh / re-search turns never rename the destination.
    if REFRESH_RE.search(text or ""):
        return None, None
    mentions = _city_mentions(text or "")
    if not mentions:
        match = re.search(r"\b(?:in|to)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)", text or "")
        if match and not _looks_like_origin_only(text or "", match.start()):
            candidate = match.group(1)
            if _is_plausible_place_token(candidate):
                return candidate, candidate
        # Avoid mid-compound 到 (提到/达到); keep 去/规划/订 and real trip 到.
        match = re.search(
            r"(?:(?<![提达得受迎赶])(?:去|到)|规划|订|前往)"
            r"([\u4e00-\u9fff]{2,8}?)(?:行程|旅游|旅行|酒店|住宿|玩|附近|的|有|\d|$)",
            text or "",
        )
        if match:
            candidate = match.group(1)
            if _is_plausible_place_token(candidate):
                return candidate, candidate
        # 「丽江有哪些…」「北京五星酒店」— place token must pass structural gate.
        match = re.search(
            r"(^|[\s，。、])([\u4e00-\u9fff]{2,4})(?:有哪些|附近|的国家|五星|酒店|景区|5\s*A|五A)",
            text or "",
            re.I,
        )
        if match:
            candidate = match.group(2)
            if _is_plausible_place_token(candidate):
                return candidate, candidate
        return None, None

    for start, _end, name, alias in mentions:
        if _looks_like_destination(text or "", start):
            return name, alias

    non_origin = [
        (name, alias)
        for start, _end, name, alias in mentions
        if not _looks_like_origin_only(text or "", start)
    ]
    if len(non_origin) == 1:
        return non_origin[0]
    if len(mentions) == 1 and not _looks_like_origin_only(text or "", mentions[0][0]):
        return mentions[0][2], mentions[0][3]
    return None, None


def find_departure_city(text: str) -> str | None:
    """Flight/trip origin city from phrases like 'from Shanghai' or 'depart from Shanghai'."""
    for start, _end, name, _alias in _city_mentions(text or ""):
        if _looks_like_origin_only(text or "", start):
            return name
    # 「北京去丽江」「上海出发」「广州飞往东京」「5月1日北京去丽江」
    for alias, name in sorted(CITY_ALIASES, key=lambda item: len(item[0]), reverse=True):
        if re.search(
            rf"{re.escape(alias)}\s*(?:出发|飞往|飞去|飞|去|到)",
            text or "",
        ):
            # Avoid treating the destination in 「去北京」「到上海」 as origin.
            idx = (text or "").find(alias)
            if idx >= 0:
                before = (text or "")[max(0, idx - 1) : idx]
                if before in {"去", "到", "往"}:
                    continue
            return name
    match = ORIGIN_CITY_RE.search(text or "")
    if not match:
        # "I will fly from Chengdu" / "fly from Chengdu"
        match = re.search(
            r"(?:fly|flying|depart(?:ing)?|leave|leaving)\s+from\s+",
            text or "",
            re.I,
        )
        if not match:
            return None
    trailing = (text or "")[match.end(): match.end() + 40].strip()
    # 「出发和入住日期」— 出发 is a verb, not an origin cue.
    if re.match(r"(?:和|与|及|、|入住|返程|返回|日期|时间)", trailing):
        return None
    for alias, name in sorted(CITY_ALIASES, key=lambda item: len(item[0]), reverse=True):
        if trailing.lower().startswith(alias.lower()) or trailing.startswith(alias):
            return name
    # Unknown city still accepted after from / fly from (e.g. Chengdu before alias list grew).
    free = re.match(
        r"([A-Za-z][A-Za-z]*(?:\s+[A-Za-z][A-Za-z]*)?|[\u4e00-\u9fff]{2,8})",
        trailing,
    )
    if free:
        raw = free.group(1).strip(" .,!")
        if re.search(r"[\u4e00-\u9fff]", raw):
            if raw.startswith(("和", "与", "入住", "返程", "日期")):
                return None
            return raw
        return raw.title()
    return None


def _find_travelers(text: str) -> int | None:
    if _SOLO_TRAVELER_RE.search(text or ""):
        return 1
    match = re.search(
        r"(\d+)\s*(?:个人|人|位|guests?|people|adults?|travelers?|travels|tourists?|"
        r"visitors?|persons?|pax|family\s+members?)",
        text,
        re.I,
    )
    if match:
        return int(match.group(1))
    match = re.search(
        r"\b(?:there\s+will\s+be|there'll\s+be|there\s+are)\s+(\d+)\s*"
        r"(?:tourists?|travelers?|travels|guests?|people|persons?|visitors?|adults?)?\b",
        text,
        re.I,
    )
    if match:
        return int(match.group(1))
    match = re.search(r"\b(?:family|party|group)\s+of\s+(\d+)\b", text, re.I)
    if match:
        return int(match.group(1))
    # "There are 3 of us" / "3 of us"
    match = re.search(r"\b(?:there\s+are\s+)?(\d+)\s+of\s+us\b", text, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(?:we\s+are|we're)\s+(\d+)\b", text, re.I)
    if match:
        return int(match.group(1))
    # "3 will depart ..." / "3 will fly from Beijing"
    match = re.search(
        r"\b(\d+)\s+(?:people\s+|travelers?\s+|tourists?\s+|guests?\s+|persons?\s+)?"
        r"will\s+(?:depart|fly|leave|travel)\b",
        text,
        re.I,
    )
    if match:
        return int(match.group(1))
    match = re.search(
        r"\b(\d+)\s+(?:people|travelers?|tourists?|guests?|persons?)?\s*"
        r"(?:depart(?:ing)?|flying|leaving|traveling)\b",
        text,
        re.I,
    )
    if match:
        return int(match.group(1))
    match = re.search(r"([一两二三四五六七八九十])\s*(?:个人|人|位|家人|游客)", text)
    if match:
        return CN_NUM.get(match.group(1))
    return None


def _normalize_numeric_date(raw: str) -> str | None:
    """Accept 2026-12-30, 2026/12/30, and 2026.12.30 as YYYY-MM-DD."""
    match = re.fullmatch(r"(20\d{2})([./-])(\d{1,2})\2(\d{1,2})", (raw or "").strip())
    if not match:
        return None
    year = int(match.group(1))
    month = int(match.group(3))
    day = int(match.group(4))
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _find_dates(text: str, today: date) -> dict[str, Any]:
    found: dict[str, Any] = {}
    numeric_dates = [
        normalized
        for raw in re.findall(r"\b(20\d{2}[./-]\d{1,2}[./-]\d{1,2})\b", text or "")
        if (normalized := _normalize_numeric_date(raw))
    ]
    if len(numeric_dates) >= 2:
        found["start_date"] = numeric_dates[0]
        found["end_date"] = numeric_dates[1]
    elif len(numeric_dates) == 1:
        found["start_date"] = numeric_dates[0]

    # 2027年1月15日入住，17日退房 / 2027年1月15日至18日
    cn_year_check = re.search(
        r"(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(?:入住|入住日|出发)?"
        r".{0,24}?(?:(\d{1,2})\s*月\s*)?(\d{1,2})\s*日\s*(?:退房|离开|返回|返程)?",
        text or "",
    )
    if cn_year_check and ("入住" in (text or "") or "退房" in (text or "") or "至" in (text or "") or "到" in (text or "")):
        year = int(cn_year_check.group(1))
        start_month = int(cn_year_check.group(2))
        start_day = int(cn_year_check.group(3))
        end_month = int(cn_year_check.group(4) or start_month)
        end_day = int(cn_year_check.group(5))
        try:
            found["start_date"] = date(year, start_month, start_day).isoformat()
            found["end_date"] = date(year, end_month, end_day).isoformat()
        except ValueError:
            pass

    if "start_date" not in found:
        cn_year_single = re.search(
            r"(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日",
            text or "",
        )
        if cn_year_single:
            try:
                found["start_date"] = date(
                    int(cn_year_single.group(1)),
                    int(cn_year_single.group(2)),
                    int(cn_year_single.group(3)),
                ).isoformat()
            except ValueError:
                pass

    range_match = re.search(
        r"(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(?:到|至|-|~|－)\s*(?:(\d{1,2})\s*月\s*)?(\d{1,2})\s*日",
        text,
    )
    if range_match and "start_date" not in found:
        start_month = int(range_match.group(1))
        start_day = int(range_match.group(2))
        end_month = int(range_match.group(3) or start_month)
        end_day = int(range_match.group(4))
        found["start_date"] = _resolve_date(start_month, start_day, today).isoformat()
        end = _resolve_date(end_month, end_day, today)
        start = date.fromisoformat(found["start_date"])
        if end < start:
            end = _resolve_date(end_month, end_day, start)
        found["end_date"] = end.isoformat()

    # Same-month checkout day alone: "1月15日入住，17日退房"
    if "start_date" in found and "end_date" not in found:
        checkout = re.search(
            r"(?:退房|离开|返回|返程)\s*(?:日)?\s*(?:是|为|到)?\s*(?:(\d{1,2})\s*月\s*)?(\d{1,2})\s*日|"
            r"(?:(\d{1,2})\s*月\s*)?(\d{1,2})\s*日\s*(?:退房|离开|返回|返程)",
            text or "",
        )
        if checkout:
            start = date.fromisoformat(found["start_date"])
            month = int(checkout.group(1) or checkout.group(3) or start.month)
            day = int(checkout.group(2) or checkout.group(4))
            try:
                end = date(start.year, month, day)
                found["end_date"] = end.isoformat()
            except ValueError:
                pass

    if "start_date" not in found:
        single = re.search(r"(\d{1,2})\s*月\s*(\d{1,2})\s*日", text)
        if single:
            found["start_date"] = _resolve_date(int(single.group(1)), int(single.group(2)), today).isoformat()

    if "start_date" not in found:
        english = re.search(
            r"\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)\s+(\d{1,2})"
            r"(?:\s*(?:to|-|until)\s*(?:(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)\s+)?(\d{1,2}))?",
            text,
            re.I,
        )
        if english:
            start_month = MONTHS[english.group(1).lower()]
            found["start_date"] = _resolve_date(start_month, int(english.group(2)), today).isoformat()
            if english.group(4):
                end_month = MONTHS[(english.group(3) or english.group(1)).lower()]
                end = _resolve_date(end_month, int(english.group(4)), today)
                start = date.fromisoformat(found["start_date"])
                if end <= start:
                    end = date(start.year + 1, end.month, end.day) if end_month < start.month else end
                found["end_date"] = end.isoformat()

    if "start_date" not in found:
        relative = infer_relative_start(text, today)
        if relative:
            found["start_date"] = relative.isoformat()

    if "start_date" not in found:
        weekday = re.search(
            r"(?:下周|下个?星期|next\s+)([一二三四五六日天]|monday|mon|tuesday|tue|wednesday|wed|thursday|thu|friday|fri|saturday|sat|sunday|sun)",
            text,
            re.I,
        )
        if weekday:
            target = WEEKDAYS[weekday.group(1).lower()]
            delta = (target - today.weekday()) % 7
            if delta == 0:
                delta = 7
            found["start_date"] = (today + timedelta(days=delta)).isoformat()

    nights = re.search(r"(\d+)\s*(?:晚|nights?)", text, re.I)
    if nights:
        found["nights"] = int(nights.group(1))
    else:
        cn_nights = re.search(r"([一两二三四五六七八九十])\s*晚", text)
        if cn_nights:
            found["nights"] = CN_NUM[cn_nights.group(1)]

    days = _find_duration_days(text)
    if days is not None:
        found["days"] = days
    return found


_RELATIVE_COUNTS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "couple": 2,
    "a couple of": 2,
}
_RELATIVE_COUNT = (
    r"(?:a\s+couple\s+of|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple|\d+)"
)
_RELATIVE_UNIT = r"(day|days|week|weeks|month|months|fortnight|fortnights)"


def _duration_is_start_offset(text: str, start: int, end: int) -> bool:
    """True when the span is a relative start ('after 1 week'), not trip length."""
    prefix = text[max(0, start - 16):start]
    suffix = text[end:end + 16]
    if re.search(r"(?:after|in|过了?)\s*$", prefix, re.I):
        return True
    if re.match(r"\s*(?:from now|later|after today|后|以后|之后)", suffix, re.I):
        return True
    return False


def _find_duration_days(text: str) -> int | None:
    """Trip length such as '5-day', '1 week'. 'After two weeks' is a start date, not a length."""
    text = text or ""
    for match in re.finditer(r"(\d+)\s*-?\s*(?:天(?!后|以后|之后)|days?\b)", text, re.I):
        if _duration_is_start_offset(text, match.start(), match.end()):
            continue
        return int(match.group(1))
    words = "|".join(_RELATIVE_COUNTS)
    for match in re.finditer(rf"\b({words})\s*-?\s*days?\b", text, re.I):
        if _duration_is_start_offset(text, match.start(), match.end()):
            continue
        return _RELATIVE_COUNTS[" ".join(match.group(1).lower().split())]

    # "1 week" / "2 weeks" / "a week" / "one week" → days (7 per week).
    for match in re.finditer(r"(\d+)\s*-?\s*weeks?\b", text, re.I):
        if _duration_is_start_offset(text, match.start(), match.end()):
            continue
        return int(match.group(1)) * 7
    for match in re.finditer(rf"\b({words})\s*-?\s*weeks?\b", text, re.I):
        if _duration_is_start_offset(text, match.start(), match.end()):
            continue
        return _RELATIVE_COUNTS[" ".join(match.group(1).lower().split())] * 7
    for match in re.finditer(r"\b(\d+|one|a|an)\s*-?\s*fortnights?\b", text, re.I):
        if _duration_is_start_offset(text, match.start(), match.end()):
            continue
        token = match.group(1).lower()
        count = int(token) if token.isdigit() else _RELATIVE_COUNTS.get(token, 1)
        return count * 14

    chinese = re.search(r"([一两二三四五六七八九十])\s*天(?!后|以后|之后)", text)
    if chinese:
        return CN_NUM[chinese.group(1)]
    # 「两日游」「3日游」
    riyou = re.search(r"([一两二三四五六七八九十]|\d+)\s*日游", text or "")
    if riyou:
        raw = riyou.group(1)
        return int(raw) if raw.isdigit() else CN_NUM.get(raw)
    cn_week = re.search(r"([一两二三四五六七八九十]|\d+)\s*个?(?:周|星期|礼拜)(?!后|以后|之后)", text)
    if cn_week:
        raw = cn_week.group(1)
        count = int(raw) if raw.isdigit() else CN_NUM.get(raw, 1)
        return count * 7
    return None


def infer_relative_start(text: str, today: date) -> date | None:
    """Turn phrases like 'after two weeks' into a calendar date. Two weeks is 14 days."""
    patterns = (
        rf"\b(?:after|in)\s+({_RELATIVE_COUNT})\s+({_RELATIVE_UNIT})\b",
        rf"\b({_RELATIVE_COUNT})\s+({_RELATIVE_UNIT})\s+(?:from now|later|after today)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text or "", re.I)
        if match:
            return _shift_date(today, _relative_count(match.group(1)), match.group(2))

    chinese = re.search(
        r"([一两二三四五六七八九十]|\d+)\s*个?\s*(天|周|星期|礼拜|个月)\s*(?:后|以后|之后|过后)",
        text or "",
    )
    if not chinese:
        return None
    count = int(chinese.group(1)) if chinese.group(1).isdigit() else CN_NUM[chinese.group(1)]
    unit = chinese.group(2)
    if unit == "天":
        return today + timedelta(days=count)
    if unit in {"周", "星期", "礼拜"}:
        return today + timedelta(days=count * 7)
    return _add_months(today, count)


def _relative_count(token: str) -> int:
    normalized = " ".join(token.lower().split())
    if normalized.isdigit():
        return int(normalized)
    return _RELATIVE_COUNTS[normalized]


def _shift_date(today: date, count: int, unit: str) -> date:
    normalized = unit.lower()
    if normalized.startswith("day"):
        return today + timedelta(days=count)
    if normalized.startswith("week"):
        return today + timedelta(days=count * 7)
    if normalized.startswith("fortnight"):
        return today + timedelta(days=count * 14)
    return _add_months(today, count)


def _add_months(today: date, months: int) -> date:
    month_index = today.month - 1 + months
    year = today.year + month_index // 12
    month = month_index % 12 + 1
    if month == 12:
        month_end = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        month_end = date(year, month + 1, 1) - timedelta(days=1)
    return date(year, month, min(today.day, month_end.day))


def _resolve_date(month: int, day: int, today: date) -> date:
    candidate = date(today.year, month, day)
    if candidate < today:
        return date(today.year + 1, month, day)
    return candidate


def _parse_iso(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _find_interests(text: str) -> list[str]:
    """Canonical themes from free text (museum/museums/galleries → museums)."""
    return extract_themes_from_text(text)


def _find_pace(text: str) -> str | None:
    lowered = text.lower()
    if "轻松" in text or "relaxed" in lowered:
        return "relaxed"
    if "紧凑" in text or "packed" in lowered or "intensive" in lowered:
        return "packed"
    if "适中" in text or "moderate" in lowered:
        return "moderate"
    return None


def _find_budget(text: str) -> tuple[float | None, str | None]:
    match = re.search(
        r"(?:每晚|每夜|一晚|per night|a night|/night).{0,16}?(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:新币|新元|sgd|usd|cny|jpy|日元|元|欧|eur)?\s*(?:每晚|一晚|per night|a night|/night)",
        text,
        re.I,
    )
    if not match:
        match = re.search(r"(?:budget|预算).{0,16}?(\d+(?:\.\d+)?)", text, re.I)
    if not match:
        return None, None
    amount = next(group for group in match.groups() if group and re.fullmatch(r"\d+(?:\.\d+)?", group))
    currency = _currency(text)
    return float(amount), currency


def _currency(text: str) -> str | None:
    lowered = text.lower()
    if "新币" in text or "新元" in text or "sgd" in lowered:
        return "SGD"
    if "日元" in text or "jpy" in lowered:
        return "JPY"
    if "usd" in lowered or "$" in text:
        return "USD"
    if "eur" in lowered or "欧元" in text:
        return "EUR"
    if "£" in text or "gbp" in lowered or "pound" in lowered:
        return "GBP"
    if "元" in text or "cny" in lowered or "rmb" in lowered:
        return "CNY"
    return None


def _find_area(text: str) -> str | None:
    match = re.search(r"(?:住在|stay in|near|靠近)\s*([A-Za-z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff\s]{1,20})", text, re.I)
    if match:
        return match.group(1).strip(" ,，。.")
    match = re.search(r"住(?!\d)(?![一两二三四五六七八九十]晚)([\u4e00-\u9fffA-Za-z]{2,12})", text)
    if match and not match.group(1).endswith("晚"):
        return match.group(1)
    return None


def _mentions_5a_only(text: str) -> bool:
    return bool(
        re.search(
            r"只要\s*5\s*A|仅\s*5\s*A|只看\s*5\s*A|国家\s*5\s*A|only\s*5\s*A|5\s*A\s*only|national\s*5\s*A",
            text or "",
            re.I,
        )
    )


def _is_specific_scenic_name(name: str | None) -> bool:
    """True only for a concrete spot name — not list-query leftovers like 级旅游景区."""
    from smartflight.services.intent_validate import is_concrete_scenic_name

    q = (name or "").strip(" ，,。.?？!！吗嘛的")
    if not is_concrete_scenic_name(q):
        return False
    # City / region alone belongs in destination / scenic_region, not scenic_query.
    for alias, _canonical in CITY_ALIASES:
        if alias.lower() == q.lower() or alias == q:
            return False
    if re.search(r"(?:省|市|自治区)$", q) and len(q) <= 8:
        return False
    return True


def _find_scenic_query(text: str) -> str | None:
    """Extract a specific scenic spot name. City-wide 5A list asks must return None."""
    text = text or ""

    # Membership / independence questions first (T03): 东西巷是独立的国家5A吗
    match = re.search(
        r"([\u4e00-\u9fffA-Za-z0-9·\-]{2,20}?)\s*"
        r"(?:是独立的国家\s*5\s*A|是不是(?:国家)?\s*5\s*A|是否(?:国家)?\s*5\s*A|"
        r"是(?:国家)?\s*5\s*A)",
        text,
        re.I,
    )
    if match:
        name = re.sub(r"^(?:请)?(?:只|仅)?(?:查询|搜|查一下|查)", "", match.group(1)).strip()
        if _is_specific_scenic_name(name):
            return name

    # Explicit naming only — do not allow empty 叫/名为 (avoids 5A级旅游景区 → 级旅游景区).
    match = re.search(
        r"(?:5\s*A|五A|景区)\s*(?:叫|名为|name[d]?|叫作)\s*[「\"']?([\u4e00-\u9fffA-Za-z0-9·\-]{2,30})",
        text,
        re.I,
    )
    if match:
        name = match.group(1).strip(" ，,。.?？")
        if _is_specific_scenic_name(name):
            return name

    # 查询玉龙雪山是不是5A / 查一下束河古镇5A
    match = re.search(
        r"(?:查询|搜|查一下)\s*([\u4e00-\u9fffA-Za-z0-9·\-]{2,20}?)\s*"
        r"(?:是不是|是否|是)?\s*(?:国家)?\s*(?:5\s*A|五A)",
        text,
        re.I,
    )
    if match:
        name = match.group(1).strip(" 的")
        if _is_specific_scenic_name(name) and "哪些" not in text:
            return name

    # Live ticket/hours ask: 「玉龙雪山明天还有几张票」
    if looks_like_live_attraction_query(text):
        match = re.search(
            r"^([\u4e00-\u9fffA-Za-z0-9·\-]{2,20}?)(?:明天|今天|后天|目前|现在|的)?(?:还有|门票|余票|索道|开放|票价)",
            text,
        )
        if match:
            name = match.group(1).strip(" 的")
            if _is_specific_scenic_name(name):
                return name

    return None


def _find_scenic_region(text: str) -> str | None:
    match = re.search(
        r"(?:(?:只|仅)?查(?:询)?|请仅查(?:询)?)\s*"
        r"([\u4e00-\u9fff]{2,12}(?:省|市|自治区|壮族自治区|回族自治区|维吾尔自治区))\s*"
        r"的?\s*(?:国家)?\s*5\s*A|"
        r"([\u4e00-\u9fff]{2,12}(?:省|市|自治区|壮族自治区|回族自治区|维吾尔自治区))"
        r"\s*的\s*(?:国家)?\s*5\s*A",
        text or "",
        re.I,
    )
    if not match:
        return None
    region = (match.group(1) or match.group(2) or "").strip()
    region = re.sub(r"^(?:请)?(?:只|仅)?查(?:询)?", "", region)
    return region or None


def _find_hotel_stars(text: str) -> int | None:
    match = re.search(r"([1-5]|[一二三四五])\s*星|五星|四星|三星|二星|一星", text or "")
    if not match:
        return None
    raw = match.group(0)
    mapping = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5}
    if "五星" in raw or raw.startswith("五"):
        return 5
    if "四星" in raw or raw.startswith("四"):
        return 4
    if "三星" in raw or raw.startswith("三"):
        return 3
    if "二星" in raw or raw.startswith("二"):
        return 2
    if "一星" in raw or raw.startswith("一"):
        return 1
    digit = re.search(r"[1-5]", raw)
    return int(digit.group(0)) if digit else mapping.get(raw[0])
