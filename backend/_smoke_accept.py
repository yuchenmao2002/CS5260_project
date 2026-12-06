from datetime import date

from smartflight.services.trip_discussion import advance_trip_discussion, detect_trip_flags, seed_brief_from_preferences

TODAY = date(2026, 12, 6)

flags = detect_trip_flags("丽江有哪些国家5A景区？只查景点。")
print("flags", flags)
brief, clar = advance_trip_discussion(
    None, "丽江有哪些国家5A景区？只查景点。", flags, today=TODAY, use_text_heuristics=True
)
print("T01", brief.get("destination"), clar.get("action"), clar.get("needed_fields"), clar.get("phase"))

flags = detect_trip_flags("丽江玩3天，帮我查住宿。")
brief, clar = advance_trip_discussion(
    None,
    "丽江玩3天，帮我查住宿。",
    {"wants_hotels": True, "wants_flights": False, "wants_itinerary": False, "wants_attractions": False},
    today=TODAY,
    use_text_heuristics=True,
)
print("T12a", brief.get("destination"), brief.get("days"), clar.get("needed_fields"), clar.get("phase"))
brief2, clar2 = advance_trip_discussion(
    brief,
    "2027年1月15日入住。",
    {"wants_hotels": True, "wants_flights": False, "wants_itinerary": False, "wants_attractions": False},
    today=TODAY,
    use_text_heuristics=True,
)
print("T12b", brief2.get("start_date"), brief2.get("end_date"), brief2.get("nights"), clar2.get("action"), clar2.get("needed_fields"))

flags = detect_trip_flags("安排丽江3天步行游览建议，不查酒店和机票。")
print("T26 flags", flags)
brief, clar = advance_trip_discussion(None, "安排丽江3天步行游览建议，不查酒店和机票。", flags, today=TODAY, use_text_heuristics=True)
print("T26", brief.get("destination"), brief.get("days"), clar.get("action"), clar.get("needed_fields"))

flags = {"wants_hotels": True, "wants_flights": False, "wants_itinerary": False, "wants_attractions": False}
brief, clar = advance_trip_discussion(
    None, "只查北京酒店，2027年5月1日入住，5月3日退房，1人1间。", flags, today=TODAY, use_text_heuristics=True
)
print(
    "T32",
    brief.get("destination"),
    brief.get("start_date"),
    brief.get("end_date"),
    brief.get("travelers"),
    clar.get("action"),
    clar.get("phase"),
    clar.get("needed_fields"),
)

brief, clar = advance_trip_discussion(
    None, "只查丽江酒店，2027年1月18日入住，15日退房。", flags, today=TODAY, use_text_heuristics=True
)
print("T22", brief.get("start_date"), brief.get("end_date"), clar.get("needed_fields"))

brief, clar = advance_trip_discussion(
    None, "查北京酒店，2027年1月15日入住，17日退房。", flags, today=TODAY, use_text_heuristics=True
)
print("T36a", brief.get("start_date"), brief.get("end_date"), brief.get("nights"), brief.get("nights_explicit"), clar.get("needed_fields"))
brief2, clar2 = advance_trip_discussion(brief, "改成五天。", flags, today=TODAY, use_text_heuristics=True)
print("T36b", brief2.get("days"), brief2.get("nights"), clar2.get("needed_fields"))
brief3, clar3 = advance_trip_discussion(brief2, "以五天为准。", flags, today=TODAY, use_text_heuristics=True)
print("T36c", brief3.get("days"), brief3.get("nights"), brief3.get("end_date"), clar3.get("action"), clar3.get("needed_fields"))

# T61 ambiguous date change
full = {"wants_hotels": True, "wants_flights": True, "wants_itinerary": False, "wants_attractions": False}
brief, clar = advance_trip_discussion(
    None,
    "查2027年5月1日北京去丽江、5月4日返回的机票和酒店，1人。",
    full,
    today=TODAY,
    use_text_heuristics=True,
)
print("T61a", brief.get("start_date"), brief.get("end_date"), brief.get("departure_city"), clar.get("phase"), clar.get("needed_fields"))
brief2, clar2 = advance_trip_discussion(brief, "改到5月3日。", full, today=TODAY, use_text_heuristics=True)
print("T61b", brief2.get("date_change_ambiguous"), clar2.get("needed_fields"), clar2.get("question")[:40] if clar2.get("question") else None)
brief3, clar3 = advance_trip_discussion(brief2, "只改出发和入住，仍然4日回。", full, today=TODAY, use_text_heuristics=True)
print("T61c", brief3.get("start_date"), brief3.get("end_date"), clar3.get("needed_fields"), clar3.get("action"))

# Prefs seed: home city for flights, ignored for attractions-only
intent_flight = {"wants_flights": True, "wants_hotels": False, "wants_itinerary": False, "wants_attractions": False}
brief, clar = advance_trip_discussion(
    None,
    "帮我安排一个旅行计划。",
    {"wants_flights": True, "wants_hotels": True, "wants_itinerary": True, "wants_attractions": False},
    today=TODAY,
    use_text_heuristics=True,
    user_preferences={"homeCity": "北京", "hotelStars": 5, "hotelBudgetPerNight": 900, "directOnly": True},
)
print("T41", brief.get("departure_city"), clar.get("needed_fields"))

flags = detect_trip_flags("只查丽江官方5A景区，不要机票酒店。")
brief, clar = advance_trip_discussion(
    None,
    "只查丽江官方5A景区，不要机票酒店。",
    flags,
    today=TODAY,
    use_text_heuristics=True,
    user_preferences={"homeCity": "北京", "hotelStars": 5, "hotelBudgetPerNight": 900, "directOnly": True},
)
print("T56", flags, brief.get("destination"), brief.get("departure_city"), clar.get("action"), clar.get("needed_fields"))

# Retry confirm
brief = {
    **brief,
    "pending_retry": {"kinds": ["hotels"]},
    "destination": "Tokyo",
    "start_date": "2027-05-01",
    "end_date": "2027-05-03",
    "travelers": 1,
}
brief2, clar2 = advance_trip_discussion(
    brief,
    "好的，按原条件重试。",
    {"wants_hotels": True, "wants_flights": False, "wants_itinerary": False, "wants_attractions": False},
    today=TODAY,
    use_text_heuristics=True,
)
print("T63", clar2.get("action"), clar2.get("phase"), brief2.get("pending_retry"))
