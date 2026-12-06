"""ProductOp merge, scenic validation, and T01/T02-style generalization — no case hardcoding in prod."""

from datetime import date
from unittest.mock import patch

from smartflight.services.intent_validate import (
    apply_product_op,
    flags_to_ops,
    is_concrete_scenic_name,
    merge_bool_patch,
    merge_product_ops,
    sanitize_scenic_fields,
    validate_travel_intent,
)
from smartflight.services.trip_discussion import (
    advance_trip_discussion,
    detect_trip_flags,
    resolve_product_mode,
    _find_scenic_query,
)

TODAY = date(2026, 12, 6)


def test_apply_product_op_table():
    assert apply_product_op(False, "enable") is True
    assert apply_product_op(True, "disable") is False
    assert apply_product_op(True, "keep") is True
    assert apply_product_op(False, "keep") is False
    assert apply_product_op(True, None) is True


def test_merge_replaces_sticky_or_for_disable():
    previous = {
        "wants_flights": True,
        "wants_hotels": True,
        "wants_itinerary": True,
        "wants_attractions": True,
    }
    ops = {
        "flights_op": "disable",
        "hotels_op": "disable",
        "itinerary_op": "enable",
        "attractions_op": "keep",
    }
    intent = merge_product_ops(previous, ops, intent_source="llm")
    assert intent["wants_flights"] is False
    assert intent["wants_hotels"] is False
    assert intent["wants_itinerary"] is True
    assert intent["wants_attractions"] is True
    assert resolve_product_mode(intent) == "itinerary_only"


def test_merge_attractions_only_first_turn():
    ops = {
        "flights_op": "disable",
        "hotels_op": "disable",
        "itinerary_op": "disable",
        "attractions_op": "enable",
    }
    intent = merge_product_ops({}, ops, intent_source="llm")
    assert resolve_product_mode(intent) == "attractions_only"


def test_merge_bool_patch_can_disable_and_set_attractions():
    intent = {
        "wants_flights": True,
        "wants_hotels": True,
        "wants_itinerary": False,
        "wants_attractions": False,
    }
    merge_bool_patch(
        intent,
        {"wants_flights": False, "wants_hotels": False, "wants_attractions": True},
    )
    assert intent["wants_flights"] is False
    assert intent["wants_hotels"] is False
    assert intent["wants_attractions"] is True


def test_scenic_category_phrases_rejected():
    assert is_concrete_scenic_name("级旅游景区") is False
    assert is_concrete_scenic_name("景区") is False
    assert is_concrete_scenic_name("束河古镇") is True
    assert is_concrete_scenic_name("东西巷") is True
    clean = sanitize_scenic_fields({"scenic_spot_name": "级旅游景区", "scenic_grade_filter": "national_5a"})
    assert "scenic_query" not in clean or clean.get("scenic_query") in (None, "")
    assert clean.get("scenic_5a_only") is True


def test_find_scenic_query_list_asks_return_none():
    assert _find_scenic_query("桂林有哪些国家5A级旅游景区？请仅查询景点。") is None
    assert _find_scenic_query("丽江有哪些国家5A景区？只查景点。") is None
    assert _find_scenic_query("东西巷是独立的国家5A景区吗？请查桂林市名录。") == "东西巷"


def test_fallback_flags_to_ops_not_sticky_or():
    previous = {"wants_flights": True, "wants_hotels": True}
    msg = "安排两日游，不查询航班酒店。"
    flags = detect_trip_flags(msg)
    ops = flags_to_ops(flags, previous, message=msg)
    intent = merge_product_ops(previous, ops, intent_source="fallback")
    assert intent["wants_flights"] is False
    assert intent["wants_hotels"] is False
    assert intent["wants_itinerary"] is True


def test_fallback_unmentioned_products_keep_previous():
    previous = {
        "wants_flights": False,
        "wants_hotels": True,
        "wants_itinerary": True,
        "wants_attractions": False,
    }
    msg = "2个人，6月1日出发，住4晚"
    flags = detect_trip_flags(msg)
    ops = flags_to_ops(flags, previous, message=msg)
    intent = merge_product_ops(previous, ops, intent_source="fallback")
    assert intent["wants_hotels"] is True
    assert intent["wants_itinerary"] is True


def test_t01_homog_and_original_attractions_ready():
    for msg in (
        "桂林有哪些国家5A级旅游景区？请仅查询景点。",
        "丽江有哪些国家5A景区？只查景点。",
    ):
        flags = detect_trip_flags(msg)
        ops = flags_to_ops(flags, {}, message=msg)
        intent = validate_travel_intent(merge_product_ops({}, ops, intent_source="fallback"))
        assert resolve_product_mode(intent) == "attractions_only"
        brief, clar = advance_trip_discussion(
            None, msg, intent, today=TODAY, use_text_heuristics=True
        )
        assert clar["action"] == "plan"
        assert clar["phase"] == "ready"
        assert brief.get("scenic_query") in (None, "")
        assert brief.get("destination") in {"Guilin", "Lijiang"}
        assert "departure_city" not in clar["needed_fields"]
        assert "dates" not in clar["needed_fields"]


def test_t02_followup_itinerary_excludes_flights_hotels():
    first = "请仅查询桂林的国家5A景区。"
    flags1 = detect_trip_flags(first)
    intent = validate_travel_intent(
        merge_product_ops({}, flags_to_ops(flags1, {}, message=first), intent_source="fallback")
    )
    brief, clar = advance_trip_discussion(
        None, first, intent, today=TODAY, use_text_heuristics=True
    )
    assert clar["action"] == "plan"
    assert brief["destination"] == "Guilin"

    second = "以刚才提到的两处5A景区为核心规划两日游，不查询航班酒店。"
    flags2 = detect_trip_flags(second)
    intent = validate_travel_intent(
        merge_product_ops(
            intent, flags_to_ops(flags2, intent, message=second), intent_source="fallback"
        )
    )
    assert intent["wants_itinerary"] is True
    assert intent["wants_flights"] is False
    assert intent["wants_hotels"] is False
    assert resolve_product_mode(intent) == "itinerary_only"
    brief, clar = advance_trip_discussion(
        brief, second, intent, today=TODAY, use_text_heuristics=True
    )
    assert brief["destination"] == "Guilin"
    assert brief["days"] == 2
    assert clar["action"] == "plan"


def test_t01_scenic_search_hits_with_en_destination():
    from smartflight.services.scenic_5a import search_scenic_5a

    brief = {
        "destination": "Guilin",
        "scenic_5a_only": True,
        "scenic_query": None,
    }
    rows = search_scenic_5a(brief, limit=10)
    assert len(rows) >= 2
    names = " ".join(r["name"] for r in rows)
    assert "漓江" in names or "独秀峰" in names or "象山" in names


def test_paraphrase_cancel_hotels_via_ops():
    previous = {
        "wants_flights": False,
        "wants_hotels": True,
        "wants_itinerary": False,
        "wants_attractions": True,
    }
    # Semantic cancel: disable hotels, keep attractions
    intent = merge_product_ops(
        previous,
        {
            "flights_op": "keep",
            "hotels_op": "disable",
            "itinerary_op": "keep",
            "attractions_op": "keep",
        },
        intent_source="llm",
    )
    assert intent["wants_hotels"] is False
    assert intent["wants_attractions"] is True
    assert resolve_product_mode(intent) == "attractions_only"


def test_turn_decision_apply_uses_ops_not_keyword_override():
    """Product intent comes from TurnDecision ops, not message keywords."""
    from smartflight.services.turn_decision import (
        ConstraintPatch,
        TurnDecision,
        apply_turn_decision,
    )

    state = {
        "travel_intent": {
            "wants_flights": True,
            "wants_hotels": True,
            "wants_itinerary": False,
            "wants_attractions": False,
        },
        "user_input": "whatever phrasing",
        "trip_brief": {},
    }
    decision = TurnDecision(
        in_scope=True,
        act="execute",
        task_relation="modify_task",
        business_ops=["attractions_search"],
        flights_op="disable",
        hotels_op="disable",
        itinerary_op="keep",
        attractions_op="enable",
        constraints=ConstraintPatch(),
        language="en",
    )
    updates = apply_turn_decision(state, decision)
    intent = updates["travel_intent"]
    assert intent["wants_flights"] is False
    assert intent["wants_hotels"] is False
    assert intent["wants_attractions"] is True
