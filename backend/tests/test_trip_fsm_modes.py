"""Table-driven ProductMode FSM coverage for trip discussion."""

from datetime import date

from smartflight.services.trip_discussion import (
    MODE_REQUIREMENTS,
    advance_trip_discussion,
    collect_turn_signals,
    resolve_product_mode,
    transition,
)

TODAY = date(2026, 12, 6)


def _intent(**flags):
    base = {
        "wants_flights": False,
        "wants_itinerary": False,
        "wants_hotels": False,
        "wants_attractions": False,
    }
    base.update(flags)
    return base


def test_resolve_product_mode_table():
    assert resolve_product_mode(_intent(wants_attractions=True)) == "attractions_only"
    assert resolve_product_mode(_intent(wants_itinerary=True)) == "itinerary_only"
    assert resolve_product_mode(_intent(wants_hotels=True)) == "hotel_only"
    assert resolve_product_mode(_intent(wants_flights=True, wants_hotels=True)) == "quotes_only"
    assert resolve_product_mode(_intent(wants_flights=True)) == "flights_only"
    assert resolve_product_mode(_intent(wants_flights=True, wants_itinerary=True)) == "flights_trip"
    assert resolve_product_mode(_intent(wants_hotels=True, wants_itinerary=True)) == "full"


def test_mode_requirements_confirm_and_prefs():
    assert MODE_REQUIREMENTS["attractions_only"]["confirm"] is False
    assert MODE_REQUIREMENTS["attractions_only"]["prefs"] == ()
    assert MODE_REQUIREMENTS["hotel_only"]["confirm"] is False
    assert MODE_REQUIREMENTS["hotel_only"]["reconfirm_on_edit"] is False
    assert MODE_REQUIREMENTS["quotes_only"]["confirm"] is False
    assert MODE_REQUIREMENTS["flights_only"]["confirm"] is False
    assert MODE_REQUIREMENTS["itinerary_only"]["confirm"] is False
    assert MODE_REQUIREMENTS["flights_trip"]["confirm"] is True
    assert MODE_REQUIREMENTS["full"]["confirm"] is True


def test_attractions_only_place_then_ready():
    intent = _intent(wants_attractions=True)
    brief, clar = advance_trip_discussion(
        None,
        "丽江有哪些国家5A景区？只查景点。",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["destination"] == "Lijiang"
    assert clar["phase"] == "ready"
    assert clar["action"] == "plan"
    assert clar["needed_fields"] == []


def test_hotel_only_skips_prefs_and_confirm():
    intent = _intent(wants_hotels=True)
    brief, clar = advance_trip_discussion(
        None,
        "只查北京酒店，2027年5月1日入住，5月3日退房，1人1间。",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["destination"] == "Beijing"
    assert brief["travelers"] == 1
    assert clar["phase"] == "ready"
    assert clar["action"] == "plan"


def test_hotel_only_reconfirm_after_edit():
    """Hotel budget edits update TripContext and re-query without forced confirm."""
    intent = _intent(wants_hotels=True)
    brief, clar = advance_trip_discussion(
        None,
        "Book a hotel in Paris from June 1 to June 5 for 2 adults, 200 SGD a night, stay in Le Marais, just book",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert clar["action"] == "plan"
    brief, clar = advance_trip_discussion(
        brief,
        "Change the budget to 150 SGD per night",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["hotel_budget_per_night"] == 150
    assert clar["action"] == "plan"
    assert clar["can_plan"] is True


def test_itinerary_only_ready_with_days():
    intent = _intent(wants_itinerary=True)
    brief, clar = advance_trip_discussion(
        None,
        "安排丽江3天步行游览建议，不查酒店和机票。",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["destination"] == "Lijiang"
    assert brief["days"] == 3
    assert clar["phase"] == "ready"
    assert clar["action"] == "plan"
    assert "departure_city" not in clar["needed_fields"]


def test_full_trip_asks_constraints_then_prefs_then_confirm():
    intent = _intent(wants_itinerary=True, wants_hotels=True)
    brief, clar = advance_trip_discussion(
        None,
        "帮我规划东京行程并订酒店",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert clar["phase"] == "constraints"
    assert "dates" in clar["needed_fields"]
    assert "travelers" in clar["needed_fields"]

    brief, clar = advance_trip_discussion(
        brief,
        "2个人，6月1日出发，住4晚",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert clar["phase"] == "preferences"

    brief, clar = advance_trip_discussion(brief, "你来定", intent, today=TODAY, use_text_heuristics=True)
    assert clar["phase"] == "confirm"

    brief, clar = advance_trip_discussion(brief, "好的", intent, today=TODAY, use_text_heuristics=True)
    assert clar["phase"] == "ready"
    assert clar["action"] == "plan"


def test_refresh_does_not_rename_destination():
    intent = _intent(wants_hotels=True, wants_itinerary=True)
    brief, clar = advance_trip_discussion(
        None,
        "帮我规划东京行程并订酒店",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    brief, clar = advance_trip_discussion(
        brief,
        "2个人，6月1日出发，住4晚",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    brief, clar = advance_trip_discussion(brief, "你来定", intent, today=TODAY, use_text_heuristics=True)
    brief, clar = advance_trip_discussion(brief, "好的", intent, today=TODAY, use_text_heuristics=True)
    assert clar["action"] == "plan"
    assert brief["destination"] == "Tokyo"

    brief, clar = advance_trip_discussion(
        brief,
        "重新搜酒店",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["destination"] == "Tokyo"
    assert clar["action"] == "plan"


def test_pending_retry_signals_drive_transition():
    intent = _intent(wants_hotels=True)
    brief = {
        "destination": "Tokyo",
        "start_date": "2027-05-01",
        "end_date": "2027-05-03",
        "travelers": 1,
        "language": "zh",
        "pending_retry": {"kinds": ["hotels"]},
        "discussed": [],
        "delegated": [],
        "confirmed": True,
        "discussion_phase": "await_retry",
    }
    decline = collect_turn_signals("不用重试了", previous_phase="await_retry")
    clar = transition(brief, intent, "hotel_only", decline)
    assert clar["action"] == "hold"
    assert brief.get("pending_retry") is None

    brief["pending_retry"] = {"kinds": ["hotels"]}
    accept = collect_turn_signals("好的，按原条件重试。", previous_phase="await_retry")
    clar = transition(brief, intent, "hotel_only", accept)
    assert clar["phase"] == "ready"
    assert clar["action"] == "plan"


def test_flights_trip_requires_departure_city():
    intent = _intent(wants_flights=True, wants_hotels=True)
    brief, clar = advance_trip_discussion(
        None,
        "查2027年5月1日北京去丽江、5月4日返回的机票和酒店，1人。",
        intent,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["departure_city"] == "Beijing"
    assert brief["destination"] == "Lijiang"
    assert "departure_city" not in clar["needed_fields"]


def test_pending_retry_yields_to_new_hotel_task():
    from smartflight.services.trip_discussion import detect_trip_flags, empty_brief

    brief = empty_brief()
    brief.update(
        {
            "destination": "Osaka",
            "departure_city": "Chengdu",
            "start_date": "2027-05-01",
            "end_date": "2027-05-04",
            "travelers": 1,
            "travelers_source": "explicit",
            "pending_retry": {"kinds": ["flights"]},
            "discussion_phase": "await_retry",
            "confirmed": True,
            "language": "zh",
        }
    )
    msg = "不用了，帮我查桂林酒店，2027年6月1日入住两晚。"
    flags = detect_trip_flags(msg)
    brief, clar = advance_trip_discussion(
        brief, msg, flags, today=TODAY, use_text_heuristics=True
    )
    assert brief.get("pending_retry") is None
    assert brief["destination"] == "Guilin"
    assert clar["phase"] != "await_retry"
    assert clar["action"] == "plan"

    brief = empty_brief()
    brief.update(
        {
            "destination": "Osaka",
            "pending_retry": {"kinds": ["flights"]},
            "discussion_phase": "await_retry",
            "start_date": "2027-05-01",
            "end_date": "2027-05-04",
            "travelers": 1,
            "language": "zh",
        }
    )
    msg = "帮我查桂林酒店，2027年6月1日入住两晚。"
    flags = detect_trip_flags(msg)
    brief, clar = advance_trip_discussion(
        brief, msg, flags, today=TODAY, use_text_heuristics=True
    )
    assert brief.get("pending_retry") is None
    assert brief["destination"] == "Guilin"
    assert clar["action"] == "plan"


def test_ready_product_mention_does_not_plan_without_refresh():
    from smartflight.services.trip_discussion import empty_brief

    brief = empty_brief()
    brief.update(
        {
            "destination": "Guilin",
            "start_date": "2027-02-10",
            "end_date": "2027-02-12",
            "nights": 2,
            "days": 3,
            "nights_explicit": True,
            "travelers": 1,
            "travelers_source": "explicit",
            "discussion_phase": "ready",
            "confirmed": True,
            "language": "zh",
        }
    )
    intent = _intent(wants_hotels=True)
    brief, clar = advance_trip_discussion(
        brief,
        "刚才查过的酒店结果是什么？",
        intent,
        llm_patch={},
        today=TODAY,
        use_text_heuristics=False,
    )
    assert clar["action"] == "hold"
    assert clar["phase"] == "ready"

    brief["discussion_phase"] = "ready"
    brief["confirmed"] = True
    brief, clar = advance_trip_discussion(
        brief,
        "重新查一下酒店",
        intent,
        llm_patch={},
        today=TODAY,
        use_text_heuristics=False,
    )
    assert clar["action"] == "plan"


def test_hotel_only_default_travelers_invalid_on_flights_upgrade():
    from smartflight.services.trip_discussion import detect_trip_flags

    h_flags = detect_trip_flags("查大阪酒店，2027年2月10日入住两晚")
    brief, clar = advance_trip_discussion(
        None, "查大阪酒店，2027年2月10日入住两晚", h_flags, today=TODAY, use_text_heuristics=True
    )
    assert clar["action"] == "plan"
    assert brief["travelers"] == 1
    assert brief["travelers_source"] == "mode_default"

    f_intent = _intent(wants_flights=True, wants_hotels=True)
    brief, clar = advance_trip_discussion(
        brief, "再帮我查往返机票。", f_intent, today=TODAY, use_text_heuristics=True
    )
    assert resolve_product_mode(f_intent) == "quotes_only"
    assert "travelers" in clar["needed_fields"]
    assert brief.get("travelers") is None


def test_date_conflict_accepted_clears_on_start_change():
    from smartflight.services.trip_discussion import empty_brief

    brief = empty_brief()
    brief.update(
        {
            "destination": "Osaka",
            "start_date": "2027-05-01",
            "days": 5,
            "nights": 2,
            "nights_explicit": True,
            "date_conflict_accepted": True,
            "travelers": 1,
            "travelers_source": "explicit",
            "discussion_phase": "ready",
            "confirmed": True,
            "language": "zh",
        }
    )
    intent = _intent(wants_hotels=True, wants_itinerary=True)
    brief, clar = advance_trip_discussion(
        brief, "改成6月1日出发。", intent, today=TODAY, use_text_heuristics=True
    )
    assert brief["start_date"] == "2027-06-01"
    assert brief["date_conflict_accepted"] is False
    assert "date_conflict" in clar["needed_fields"]


def test_homog_paraphrases_share_mode_behavior():
    """Synonym phrasing (仅查询/不查询/客房/日游) should hit the same modes."""
    from smartflight.services.trip_discussion import detect_trip_flags

    flags = detect_trip_flags(
        "请仅查询大阪2027年2月10日至13日，1位入住者、预订1间客房，每晚800元人民币以内。"
    )
    assert flags["wants_hotels"] is True
    brief, clar = advance_trip_discussion(
        None,
        "请仅查询大阪2027年2月10日至13日，1位入住者、预订1间客房，每晚800元人民币以内。",
        flags,
        today=TODAY,
        use_text_heuristics=True,
    )
    assert resolve_product_mode(flags) == "hotel_only"
    assert clar["action"] == "plan"
    assert brief["destination"] == "Osaka"
    assert brief["hotel_budget_per_night"] == 800

    flags = detect_trip_flags("安排桂林3天步行游览建议，不查询住宿和机票。")
    assert flags["wants_itinerary"] is True
    assert flags["wants_hotels"] is False
    assert flags["wants_flights"] is False

    first_flags = detect_trip_flags("请仅查询桂林的国家5A景区。")
    brief, _ = advance_trip_discussion(
        None, "请仅查询桂林的国家5A景区。", first_flags, today=TODAY, use_text_heuristics=True
    )
    second = "以刚才提到的两处5A景区为核心规划两日游，不查询航班酒店。"
    second_flags = detect_trip_flags(second)
    assert second_flags["wants_itinerary"] is True
    assert second_flags["wants_hotels"] is False
    brief, clar = advance_trip_discussion(
        brief,
        second,
        {
            "wants_attractions": True,
            "wants_itinerary": True,
            "wants_hotels": False,
            "wants_flights": False,
        },
        today=TODAY,
        use_text_heuristics=True,
    )
    assert brief["destination"] == "Guilin"
    assert brief["days"] == 2
    assert clar["action"] == "plan"

    flags = detect_trip_flags("桂林玩3天，请替我查询住宿。")
    assert resolve_product_mode(flags) == "hotel_only"
    brief, clar = advance_trip_discussion(
        None, "桂林玩3天，请替我查询住宿。", flags, today=TODAY, use_text_heuristics=True
    )
    brief, clar = advance_trip_discussion(
        brief, "2027年2月10日入住。", flags, today=TODAY, use_text_heuristics=True
    )
    assert brief["start_date"] == "2027-02-10"
    assert brief["end_date"] == "2027-02-12"
    assert clar["action"] == "plan"


def test_open_pending_clarification_routes_to_plan_resolver():
    from smartflight.services.pending_clarification import make_pending

    intent = _intent(wants_itinerary=True, wants_attractions=True)
    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question="选哪两处？",
        resume_action="plan_itinerary",
        resume_intent=intent,
        reference_context={"destination": "Guilin", "expected_count": 2},
    )
    brief = {
        "destination": "Guilin",
        "days": 2,
        "language": "zh",
        "confirmed": False,
        "discussion_phase": "pending_clarification",
        "pending_clarification": pending,
        "delegated": [],
        "discussed": [],
    }
    brief, clar = advance_trip_discussion(
        brief,
        "桂林市两江四湖•象山景区、桂林市漓江风景区",
        intent,
        today=TODAY,
        use_text_heuristics=True,
        pending_clarification=pending,
    )
    # Open pending → attempt resolver (plan), not unconditional ready/hold.
    assert clar["action"] == "plan"
    assert clar["phase"] == "pending_clarification"
    assert brief.get("pending_clarification")


def test_ready_hold_when_planning_inputs_unchanged():
    from smartflight.services.pending_clarification import planning_inputs_fingerprint
    from smartflight.services.trip_discussion import empty_brief

    intent = _intent(wants_itinerary=True, wants_attractions=True)
    selection = {"selected_ids": ["e1", "e2"], "policy": "explicit"}
    seeded = empty_brief()
    seeded.update(
        {
            "destination": "Guilin",
            "days": 2,
            "language": "zh",
            "confirmed": True,
            "discussion_phase": "ready",
            "delegated": ["pace", "interests"],
            "discussed": ["pace", "interests"],
        }
    )
    fp = planning_inputs_fingerprint(seeded, selection, intent)
    seeded["last_executed_planning_version"] = fp
    brief, clar = advance_trip_discussion(
        seeded,
        "嗯",
        intent,
        today=TODAY,
        use_text_heuristics=True,
        attraction_selection=selection,
    )
    assert clar["action"] == "hold"
