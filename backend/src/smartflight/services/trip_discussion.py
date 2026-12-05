"""Multi-turn discussion that settles a trip brief before any live search.

Prices, availability, opening hours, and weather are intentionally absent.
Those facts are searched again on the turn that presents them.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from smartflight.services.destination_recommend import (
    format_destination_options,
    infer_destination_criteria,
    normalize_criteria,
    recommend_destinations,
)
from smartflight.services.themes import extract_themes_from_text, normalize_themes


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
)

ITINERARY_RE = re.compile(
    r"itinerar|day-by-day|things to do|what to do|plan (?:my|a|the) .{0,40}?trip|"
    r"\bvacation\b|\bholiday\b|\bwinter\s+(?:break|holiday|vacation)\b|"
    r"\bsummer\s+(?:break|holiday|vacation)\b|"
    r"行程|攻略|旅游计划|安排.{0,8}行程|寒假|暑假|度假|假期出游",
    re.I,
)
HOTEL_RE = re.compile(r"\bhotels?\b|accommodation|check-?in|订房|酒店|住宿", re.I)
FLIGHT_RE = re.compile(
    r"\bflights?\b|flight\s+tickets?|book(?:ing)?\s+(?:the\s+|a\s+)?(?:flight\s+)?tickets?\b|"
    r"book(?:ing)?\s+(?:a\s+)?flight|airfare|\btickets?\s+and\s+(?:a\s+)?hotel|"
    r"\bwill\s+(?:depart|fly|leave)\b|\bdepart(?:ing|ure)?\s+from\b|\bfly\s+(?:from|to)\b|"
    r"\bflying\s+(?:from|to)\b|"
    # Bare 出发 often means trip start date ("6月1日出发"), not a flight search.
    r"机票|航班|订票|出发地|飞往|飞去",
    re.I,
)
UNRELATED_RE = re.compile(r"\b(python|javascript|joke|homework)\b|写(一个)?(代码|脚本)|讲个笑话", re.I)
DELEGATE_RE = re.compile(
    r"you decide|you decice|up to you|no preference|don't mind|anything is fine|"
    r"decide everything(?:\s+else)?(?:\s+for me)?|decide the (?:else|rest)|"
    r"everything else|the rest(?:\s+is up to you)?|"
    r"you choose|rest is up to you|"
    r"随便|你决定|你来定|你看着|无所谓|都可以|交给你|其余.*你定|其他.*你定",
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
    r"直接安排|不用确认|不用再问|开始搜|帮我订|go ahead|just (?:book|search|plan)|search now",
    re.I,
)
REFRESH_RE = re.compile(r"再搜|重新搜|再查|换一家|其他酒店|other hotels|search again|refresh", re.I)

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
        "departure_city": None,
        "interests": None,
        "pace": None,
        "hotel_budget_per_night": None,
        "hotel_budget_currency": None,
        "hotel_area": None,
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


def is_unrelated_switch(text: str) -> bool:
    return bool(UNRELATED_RE.search(text or ""))


def detect_trip_flags(text: str) -> dict[str, bool]:
    """Emergency intent hints when the LLM did not run. Prefer guardrail/extract_trip LLM."""
    return {
        "wants_itinerary": mentions_itinerary(text),
        "wants_hotels": mentions_hotels(text),
        "wants_flights": mentions_flights(text),
    }


def advance_trip_discussion(
    previous: dict | None,
    message: str,
    intent: dict,
    llm_patch: dict | None = None,
    today: date | None = None,
    history: list[dict] | None = None,
    *,
    use_text_heuristics: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge one user turn into the brief and decide whether it is ready to search.

    Agent path: pass an LLM patch and ``use_text_heuristics=False`` so semantics
    come only from the model. Text heuristics are emergency-only when the LLM is down.
    Deterministic policy always runs: N-day→N-1 nights, theme normalize, phases.
    """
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

    previous_phase = previous.get("discussion_phase")
    before = _material(brief)
    brief["language"] = _language(message, previous)
    patch = dict(llm_patch or {})

    # Incremental merge: this turn's asserted facts overwrite.
    _apply_patch(brief, patch, today, overwrite=True)
    text_touched: set[str] = set()
    if use_text_heuristics:
        text_touched = _apply_text(brief, message or "", today)
        _fill_gaps_from_history(brief, history, today)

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
            brief["travelers"] = int(bare.group(1))

    date_keys = {"start_date", "end_date", "days", "nights"}
    patch_date_touched = {key for key in date_keys if patch.get(key) is not None}
    date_touched = patch_date_touched | (text_touched & date_keys)
    _recompute_dates_after_turn(brief, date_touched)

    _apply_control_signals(brief, intent, message or "", patch, use_text_heuristics=use_text_heuristics)
    _resolve_date_conflict(
        brief,
        message or "",
        previous_phase=previous_phase,
        resolution=patch.get("date_conflict_resolution"),
        use_text_heuristics=use_text_heuristics,
    )
    _normalize_dates(brief)
    _fill_itinerary_end(brief, intent)

    changed = _material(brief) != before
    if changed and previous.get("confirmed"):
        brief["confirmed"] = False

    clarification = _assess(
        brief,
        message or "",
        intent,
        previous_phase=previous_phase,
        changed=changed,
        confirm_signal=bool(patch.get("confirm")),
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
) -> None:
    # Prefer LLM flag; message phrase only on emergency heuristic path.
    # Destination pick already handled "you decide" as choosing the top city.
    if not brief.get("destination") and (brief.get("destination_options") or brief.get("destination_criteria")):
        return
    delegate = bool(patch.get("delegate_remaining"))
    if use_text_heuristics:
        delegate = delegate or _is_delegate(message)
    if not delegate:
        return
    for field in _unresolved_preferences(brief, intent):
        if field not in brief["delegated"]:
            brief["delegated"].append(field)
        if field not in brief["discussed"]:
            brief["discussed"].append(field)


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
    return (
        brief.get("destination"),
        tuple(brief.get("destination_criteria") or []),
        brief.get("destination_season_hint"),
        brief.get("start_date"),
        brief.get("end_date"),
        brief.get("days"),
        brief.get("nights"),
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


def _apply_text(brief: dict, message: str, today: date) -> set[str]:
    """Apply facts found in the current message. Every extracted field overwrites.

    Returns the set of brief keys this turn touched (for date recomputation).
    """
    touched: set[str] = set()
    if not (message or "").strip():
        return touched

    destination, label = _find_destination(message)
    if destination:
        brief["destination"] = destination
        brief["destination_label"] = label or destination
        touched.add("destination")

    travelers = _find_travelers(message)
    if travelers:
        brief["travelers"] = travelers
        touched.add("travelers")

    departure_city = find_departure_city(message)
    if departure_city:
        brief["departure_city"] = departure_city
        touched.add("departure_city")

    parsed_dates = _find_dates(message, today)
    for key in ("start_date", "end_date", "days", "nights"):
        if parsed_dates.get(key) is not None:
            brief[key] = parsed_dates[key]
            touched.add(key)
    if parsed_dates.get("nights") is not None or parsed_dates.get("end_date"):
        brief["nights_explicit"] = True
        touched.add("nights_explicit")
    if touched & {"days", "nights", "end_date"}:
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

    return touched


def _recompute_dates_after_turn(brief: dict, date_touched: set[str]) -> None:
    """Invalidate derived checkout when start/days/nights change this turn."""
    if not date_touched:
        return
    if date_touched & {"start_date", "days", "nights"} and "end_date" not in date_touched:
        brief["end_date"] = None
    if "days" in date_touched and "nights" not in date_touched:
        # N-day trip defaults to N-1 nights unless nights were stated this turn.
        brief["nights"] = None
        brief["nights_explicit"] = False
        brief["date_conflict_accepted"] = False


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

    if brief.get("destination"):
        return

    need_options = bool(brief.get("destination_criteria")) and (
        criteria_changed
        or wants_suggestions
        or clear_destination
        or not brief.get("destination_options")
        or previous_phase == "destination_pick"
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

    # Structural pick: numbered shortlist reply.
    bare = re.fullmatch(r"\s*(\d{1,2})\s*[.!！。]?\s*", message or "")
    if bare and (
        previous_phase == "destination_pick"
        or (brief.get("destination_criteria") and not brief.get("destination"))
    ):
        index = int(bare.group(1)) - 1
        if 0 <= index < len(options):
            return options[index]["city"]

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
                brief["travelers"] = travelers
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
        brief["destination"] = destination.strip()
        brief["destination_label"] = destination.strip()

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
            brief["travelers"] = int(patch["travelers"])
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
        re.search(r"\b(use|follow|keep|by)\s+days?\b|\bdays?\s+only\b|按天|天数为准", lowered)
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
    start = _parse_iso(brief.get("start_date"))
    end = _parse_iso(brief.get("end_date"))
    nights = brief.get("nights")
    days = brief.get("days")

    # 5-day trip ⇒ 4 nights by default; do not ask again unless the user contradicts it.
    if days is not None and nights is None:
        brief["nights"] = max(int(days) - 1, 1)
        nights = brief["nights"]
    if nights is not None and days is None and not brief.get("date_conflict_accepted"):
        brief["days"] = int(nights) + 1
        days = brief["days"]

    if start and nights is not None and not end:
        end = start + timedelta(days=int(nights))
        brief["end_date"] = end.isoformat()
    if start and end and brief.get("nights") is None:
        brief["nights"] = (end - start).days
    if start and end and brief.get("days") is None:
        brief["days"] = (end - start).days + 1


def _fill_itinerary_end(brief: dict, intent: dict) -> None:
    """Ensure checkout/end date exists once start + days/nights are known."""
    del intent
    if brief.get("start_date") and brief.get("days") and not brief.get("end_date"):
        start = date.fromisoformat(brief["start_date"])
        brief["end_date"] = (start + timedelta(days=max(int(brief["days"]) - 1, 0))).isoformat()
    if brief.get("start_date") and brief.get("nights") is not None and not brief.get("end_date"):
        start = date.fromisoformat(brief["start_date"])
        brief["end_date"] = (start + timedelta(days=int(brief["nights"]))).isoformat()


def _assess(
    brief: dict,
    message: str,
    intent: dict,
    *,
    previous_phase: str | None,
    changed: bool,
    confirm_signal: bool = False,
) -> dict[str, Any]:
    language = brief.get("language") or "en"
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

    needed = _missing_constraints(brief, intent)
    if needed:
        question = _constraint_question(needed, language, delegated=_is_delegate(message), brief=brief)
        return _clarification(needed, question, "constraints", can_plan=False, action="discuss")

    preferences = _unresolved_preferences(brief, intent)
    if preferences:
        question = _preference_question(preferences, language)
        return _clarification(preferences, question, "preferences", can_plan=False, action="discuss")

    pure_confirm = confirm_signal or bool(CONFIRM_RE.fullmatch(message.strip()))
    go_ahead = bool(GO_AHEAD_RE.search(message))
    if pure_confirm and previous_phase == "confirm":
        return _ready(brief)
    if go_ahead:
        return _ready(brief)
    if previous_phase == "ready" and brief.get("confirmed") and not changed:
        if REFRESH_RE.search(message) or mentions_itinerary(message) or mentions_hotels(message):
            return _ready(brief)
        return _clarification([], "", "ready", can_plan=True, action="hold")

    question = _confirm_question(brief, intent)
    return _clarification(["confirmation"], question, "confirm", can_plan=False, action="discuss")


def _ready(brief: dict) -> dict[str, Any]:
    if brief.get("language") == "zh":
        question = "需求已经确认。我现在重新搜索酒店、开放时间和天气。"
    else:
        question = "The brief is confirmed. I am searching hotels, opening hours, and weather again now."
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


def _missing_constraints(brief: dict, intent: dict) -> list[str]:
    needed: list[str] = []
    if not brief.get("destination"):
        needed.append("destination")
    date_status = _date_status(brief, intent)
    if date_status == "missing":
        needed.append("dates")
    elif date_status == "nights":
        needed.append("nights")
    elif date_status == "duration":
        needed.append("duration")
    elif date_status == "conflict":
        needed.append("date_conflict")
    if not brief.get("travelers"):
        needed.append("travelers")
    if intent.get("wants_flights") and not brief.get("departure_city"):
        needed.append("departure_city")
    return needed


def _date_status(brief: dict, intent: dict) -> str:
    if not brief.get("start_date"):
        return "missing"
    days = brief.get("days")
    nights = brief.get("nights")
    if _has_day_night_conflict(brief):
        return "conflict"
    # Days alone are enough: nights default to days-1 in _normalize_dates.
    if days or nights or brief.get("end_date"):
        return "ok"
    if intent.get("wants_hotels"):
        return "nights"
    return "duration"


def preference_fields(intent: dict) -> list[str]:
    fields: list[str] = []
    if intent.get("wants_itinerary"):
        fields.extend(["interests", "pace"])
    if intent.get("wants_hotels"):
        fields.extend(["hotel_budget", "hotel_area"])
    return fields


def _unresolved_preferences(brief: dict, intent: dict) -> list[str]:
    unresolved: list[str] = []
    for field in preference_fields(intent):
        if field in (brief.get("delegated") or []):
            continue
        if field == "interests" and brief.get("interests") is not None:
            continue
        if field == "pace" and brief.get("pace"):
            continue
        if field == "hotel_budget" and brief.get("hotel_budget_per_night") is not None:
            continue
        if field == "hotel_area" and brief.get("hotel_area"):
            continue
        unresolved.append(field)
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

    labels = [LABELS[language][field] for field in needed]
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


def _find_destination(text: str) -> tuple[str | None, str | None]:
    """Trip destination only. 'From Shanghai' is an origin, not the place to visit."""
    mentions = _city_mentions(text or "")
    if not mentions:
        match = re.search(r"\b(?:in|to)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)", text or "")
        if match and not _looks_like_origin_only(text or "", match.start()):
            return match.group(1), match.group(1)
        match = re.search(r"(?:去|到|规划)([\u4e00-\u9fff]{2,8}?)(?:行程|旅游|旅行|酒店|住宿|\d)", text or "")
        if match:
            return match.group(1), match.group(1)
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

    range_match = re.search(
        r"(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(?:到|至|-|~|－)\s*(?:(\d{1,2})\s*月\s*)?(\d{1,2})\s*日",
        text,
    )
    if range_match:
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
    for match in re.finditer(r"(\d+)\s*-?\s*(?:天|days?)\b", text, re.I):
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
