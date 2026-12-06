"""Smoke the homogeneously rewritten acceptance phrasings (no case-specific branches)."""

from datetime import date

from smartflight.services.trip_discussion import advance_trip_discussion, detect_trip_flags

TODAY = date(2026, 12, 6)


def step(brief, msg, intent=None):
    from smartflight.services.trip_discussion import excludes_flights_and_hotels

    flags = detect_trip_flags(msg)
    if intent is None:
        intent = dict(flags)
    else:
        # sticky-OR like guardrail; this-turn exclude / attractions-only clears machine+hotels.
        merged = {
            key: bool(intent.get(key) or flags.get(key))
            for key in ("wants_flights", "wants_hotels", "wants_itinerary", "wants_attractions")
        }
        if excludes_flights_and_hotels(msg):
            merged["wants_flights"] = False
            merged["wants_hotels"] = False
        if flags.get("wants_itinerary"):
            merged["wants_itinerary"] = True
        if flags.get("wants_attractions") and not flags.get("wants_flights") and not flags.get("wants_hotels"):
            if not flags.get("wants_itinerary"):
                merged["wants_itinerary"] = False
        intent = merged
    brief, clar = advance_trip_discussion(
        brief, msg, intent, today=TODAY, use_text_heuristics=True
    )
    return brief, clar, intent


def show(tag, brief, clar):
    print(
        tag,
        clar.get("phase"),
        clar.get("action"),
        clar.get("needed_fields"),
        "dest=",
        brief.get("destination"),
        "dep=",
        brief.get("departure_city"),
        "dates=",
        brief.get("start_date"),
        brief.get("end_date"),
        "days=",
        brief.get("days"),
        "nights=",
        brief.get("nights"),
        "trav=",
        brief.get("travelers"),
        "budget=",
        brief.get("hotel_budget_per_night"),
    )


checks = []

brief, clar, intent = step(None, "桂林有哪些国家5A级旅游景区？请仅查询景点。")
show("T01", brief, clar)
checks.append(clar["action"] == "plan" and brief.get("destination") == "Guilin")

brief, clar, intent = step(None, "请仅查询桂林的国家5A景区。")
brief, clar, intent = step(
    brief, "以刚才提到的两处5A景区为核心规划两日游，不查询航班酒店。", intent
)
show("T02", brief, clar)
checks.append(
    brief.get("destination") == "Guilin"
    and brief.get("days") == 2
    and clar["action"] == "plan"
    and not intent.get("wants_flights")
    and not intent.get("wants_hotels")
)

brief, clar, intent = step(None, "请仅查询广西壮族自治区的5A景区。")
show("T04", brief, clar)
checks.append(clar["action"] == "plan" and "广西" in (brief.get("destination") or brief.get("scenic_region") or ""))

brief, clar, intent = step(None, "全国有哪些国家5A级旅游景区？请仅查询名录。")
show("T10", brief, clar)
checks.append(clar["action"] == "plan" and brief.get("scenic_national"))

brief, clar, intent = step(None, "桂林玩3天，请替我查询住宿。")
show("T12a", brief, clar)
brief, clar, intent = step(brief, "2027年2月10日入住。", intent)
show("T12b", brief, clar)
checks.append(
    brief.get("destination") == "Guilin"
    and brief.get("start_date") == "2027-02-10"
    and brief.get("end_date") == "2027-02-12"
    and clar["action"] == "plan"
)

brief, clar, intent = step(
    None,
    "请仅查询大阪2027年2月10日至13日，1位入住者、预订1间客房，每晚800元人民币以内。",
)
show("T21", brief, clar)
checks.append(
    brief.get("destination") == "Osaka"
    and brief.get("hotel_budget_per_night") == 800
    and clar["action"] == "plan"
)

brief, clar, intent = step(None, "安排桂林3天步行游览建议，不查询住宿和机票。")
show("T26", brief, clar)
checks.append(brief.get("days") == 3 and clar["action"] == "plan" and not intent.get("wants_hotels"))

brief, clar, intent = step(
    None,
    "请仅查询成都酒店，2027年6月12日入住，6月14日退房，1位入住者、单人预订1间客房。",
)
show("T32", brief, clar)
checks.append(brief.get("destination") == "Chengdu" and clar["action"] == "plan")

brief, clar, intent = step(None, "请为我规划一次出行。")
show("T34a", brief, clar)
checks.append(clar["phase"] == "constraints")

brief, clar, intent = step(None, "成都出发，计划到桂林游玩三天。")
show("T11a", brief, clar)
checks.append(brief.get("departure_city") == "Chengdu" and brief.get("destination") == "Guilin")

intent = {
    "wants_flights": True,
    "wants_hotels": True,
    "wants_itinerary": False,
    "wants_attractions": False,
}
brief, clar, intent = step(
    None,
    "查询2027年6月12日成都去桂林、6月15日返回的机票和酒店，1人。",
    intent,
)
brief, clar, intent = step(brief, "改到6月14日。", intent)
brief, clar, intent = step(brief, "仅调整出发和入住日期，返程仍定在15日。", intent)
show("T61", brief, clar)
checks.append(
    brief.get("start_date") == "2027-06-14"
    and brief.get("end_date") == "2027-06-15"
    and "date_change_ambiguous" not in clar["needed_fields"]
)

brief, clar, intent = step(
    None,
    "成都到桂林，2027年6月12日去、14日回，1人，查往返和住宿。价格和其他筛选条件均不设限，直接查。",
)
show("T62", brief, clar)
checks.append(clar["action"] == "plan" and brief.get("departure_city") == "Chengdu")

brief, clar = None, None
brief = {
    "destination": "Osaka",
    "start_date": "2027-06-12",
    "end_date": "2027-06-14",
    "travelers": 1,
    "language": "zh",
    "pending_retry": {"kinds": ["hotels"]},
    "discussed": [],
    "delegated": [],
    "confirmed": True,
    "discussion_phase": "await_retry",
}
from smartflight.services.trip_discussion import collect_turn_signals, transition

clar = transition(
    brief,
    {"wants_hotels": True, "wants_flights": False, "wants_itinerary": False, "wants_attractions": False},
    "hotel_only",
    collect_turn_signals("不用重试了", previous_phase="await_retry"),
)
print("T64", clar.get("action"), brief.get("pending_retry"))
checks.append(clar["action"] == "hold" and brief.get("pending_retry") is None)

failed = [i for i, ok in enumerate(checks) if not ok]
print("PASS" if not failed else f"FAIL indexes {failed}", f"{sum(checks)}/{len(checks)}")
