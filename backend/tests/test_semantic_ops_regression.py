"""Generalized semantic ops / validation regression (no city- or phrase-specific branches)."""

from __future__ import annotations

from datetime import date

from smartflight.services.attraction_memory import build_result_set
from smartflight.services.attraction_selection import (
    apply_selection_patch,
    extract_subset_count_constraint,
    infer_patch_without_llm,
)
from smartflight.services.intent_validate import merge_product_ops
from smartflight.services.itinerary_constraint import plan_constrained_days
from smartflight.services.itinerary_plan import build_itinerary
from smartflight.deprecated.services.itinerary_validate import validate_itinerary
from smartflight.services.pending_clarification import (
    is_open,
    make_pending,
    should_cancel_pending,
)
from smartflight.services.trip_discussion import (
    _apply_patch,
    _find_destination,
    _is_plausible_place_token,
    advance_trip_discussion,
    resolve_product_mode,
)


def _intent(**flags):
    base = {
        "wants_flights": False,
        "wants_itinerary": False,
        "wants_hotels": False,
        "wants_attractions": False,
    }
    base.update(flags)
    return base


def test_negation_does_not_corrupt_destination():
    """Negating flights/hotels must not rewrite destination (no blacklist of those phrases)."""
    assert _is_plausible_place_token("不查机票") is False
    assert _is_plausible_place_token("丽江") is True
    dest, label = _find_destination("丽江两天，不查机票酒店")
    assert dest == "Lijiang"
    assert label == "丽江"
    # LLM patch garbage must be rejected by structural gate.
    brief = {"destination": "丽江", "destination_label": "丽江"}
    _apply_patch(brief, {"destination": "不查机票"}, date.today(), overwrite=True)
    assert brief["destination"] == "丽江"
    brief2 = {"destination": None}
    _apply_patch(brief2, {"destination": "不查机票"}, date.today(), overwrite=True)
    assert brief2.get("destination") in (None, "")


def test_delegated_pick_one_does_not_clarify():
    rs = build_result_set(
        [
            {"name": "甲景区", "id": "a", "is5A": True, "placeKind": "scenic_area"},
            {"name": "乙景区", "id": "b", "is5A": True, "placeKind": "scenic_area"},
            {"name": "丙景区", "id": "c", "is5A": True, "placeKind": "scenic_area"},
        ],
        destination="CityX",
    )
    msg = "从这些里帮我选一个安排两日游"
    assert extract_subset_count_constraint(msg) == 1
    patch = infer_patch_without_llm(
        user_input=msg,
        intent=_intent(wants_itinerary=True, wants_attractions=True),
        brief={"destination": "CityX", "days": 2},
        result_sets=[rs],
        prior_selection=None,
    )
    assert patch.needs_clarify is False
    assert patch.selection_policy == "delegated"
    assert patch.total_count_constraint == 1
    selection = apply_selection_patch(
        patch, result_sets=[rs], brief={"destination": "CityX", "days": 2}
    )
    assert selection.get("_clarify") is not True
    assert len(selection.get("selected_ids") or []) == 1
    assert selection.get("total_count_constraint") == 1


def test_ambiguous_deixis_one_still_clarifies():
    rs = build_result_set(
        [
            {"name": "甲景区", "id": "a"},
            {"name": "乙景区", "id": "b"},
        ],
        destination="CityX",
    )
    msg = "只围绕刚才的一个景区排两天"
    patch = infer_patch_without_llm(
        user_input=msg,
        intent=_intent(wants_itinerary=True, wants_attractions=True),
        brief={"destination": "CityX", "days": 2},
        result_sets=[rs],
        prior_selection=None,
    )
    assert patch.needs_clarify is True
    assert patch.total_count_constraint == 1


def test_daily_count_constraint_extracted():
    from smartflight.services.attraction_selection import extract_daily_count_constraint

    assert extract_daily_count_constraint("每天安排一个景区") == 1
    assert extract_daily_count_constraint("每日2个景点") == 2


def test_validator_hard_fails_two_areas_when_cap_one():
    plan = {
        "destination": "CityX",
        "days": [
            {
                "day": 1,
                "morning_entity_id": "a",
                "afternoon_entity_id": None,
                "evening_entity_id": None,
            },
            {
                "day": 2,
                "morning_entity_id": "b",
                "afternoon_entity_id": None,
                "evening_entity_id": None,
            },
        ],
    }
    selection = {
        "selected_ids": ["a", "b"],
        "must_include_ids": [],
        "must_exclude_ids": [],
        "allow_new": False,
        "total_count_constraint": 1,
    }
    by_id = {
        "a": {"name": "甲", "placeKind": "scenic_area", "is5A": True},
        "b": {"name": "乙", "placeKind": "scenic_area", "is5A": True},
    }
    result = validate_itinerary(plan=plan, selection=selection, attractions_by_id=by_id)
    assert result.ok is False
    codes = {v.code for v in result.violations}
    assert "total_count_exceeded" in codes or "selection_count_exceeded" in codes


def test_build_itinerary_light_validate_keeps_days(monkeypatch):
    """Hard parent-count miss is recorded but days are not wiped (LLM-first path)."""
    from smartflight.services import itinerary_llm as ilm

    def fake_gen(**kwargs):
        return {
            "destination": "CityX",
            "summary": "两日游",
            "days": [
                {
                    "day": 1,
                    "title": "D1",
                    "morning": "甲景区核心游览",
                    "afternoon": "甲景区步行道",
                    "evening": "休息",
                    "morning_parent": "甲景区",
                    "afternoon_parent": "乙景区",
                    "evening_parent": None,
                },
                {
                    "day": 2,
                    "title": "D2",
                    "morning": "乙景区",
                    "afternoon": "乙景区夜景",
                    "evening": "休息",
                    "morning_parent": "乙景区",
                    "afternoon_parent": "乙景区",
                    "evening_parent": None,
                },
            ],
            "dataMode": "llm_suggestion",
            "searchedAt": "2026-01-01T00:00:00+00:00",
        }

    monkeypatch.setattr(ilm, "generate_llm_itinerary", fake_gen)
    monkeypatch.setattr(ilm, "regenerate_with_feedback", lambda **kwargs: None)
    attractions = [
        {"name": "甲景区", "entityId": "a", "is5A": True, "placeKind": "scenic_area"},
        {"name": "乙景区", "entityId": "b", "is5A": True, "placeKind": "scenic_area"},
    ]
    plan = build_itinerary(
        {"destination": "CityX", "days": 2, "language": "zh", "pace": "moderate"},
        attractions=attractions,
        selection={
            "selected_ids": ["a", "b"],
            "must_include_ids": [],
            "must_exclude_ids": [],
            "allow_new": False,
            "total_count_constraint": 1,
            "source_result_set_ids": [],
        },
    )
    assert plan.get("days") and len(plan["days"]) == 2
    assert plan.get("constraint_unsatisfied") is True
    assert (plan.get("validation") or {}).get("ok") is False


def test_one_scenic_multi_day_schedules_same_area():
    stops = [
        {
            "name": "甲景区",
            "entityId": "a",
            "placeKind": "scenic_area",
            "is5A": True,
            "latitude": 25.0,
            "longitude": 100.0,
        }
    ]
    days = plan_constrained_days(
        stops,
        day_count=2,
        selection={"selected_ids": ["a"], "total_count_constraint": 1, "must_include_ids": ["a"]},
        pace="moderate",
    )
    scheduled = []
    for day in days:
        scheduled.extend([s for s in day["slots"] if s])
    assert "a" in scheduled
    # Both days should reference the same scenic area (not invent a second id).
    assert set(scheduled) == {"a"}
    assert len(scheduled) >= 2


def test_pending_assist_does_not_cancel():
    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question="请选一个",
        resume_action="plan_itinerary",
        resume_intent=_intent(wants_itinerary=True, wants_attractions=True),
        reference_context={"destination": "CityX", "expected_count": 1},
    )
    assert (
        should_cancel_pending(
            pending,
            intent=_intent(wants_attractions=True),
            brief={"destination": "CityX"},
            signals_changed=False,
            task_op="assist",
        )
        is False
    )
    assert (
        should_cancel_pending(
            pending,
            intent=_intent(wants_attractions=True),
            brief={"destination": "CityY"},
            signals_changed=True,
            task_op="new_task",
        )
        is True
    )


def test_new_task_replaces_product_set():
    previous = _intent(wants_itinerary=True, wants_attractions=True, wants_hotels=True)
    ops = {
        "flights_op": "keep",
        "hotels_op": "keep",
        "itinerary_op": "keep",
        "attractions_op": "replace",
    }
    intent = merge_product_ops(previous, ops)
    assert intent["wants_attractions"] is True
    assert intent["wants_itinerary"] is False
    assert intent["wants_hotels"] is False
    assert resolve_product_mode(intent) == "attractions_only"


def test_advance_keeps_destination_on_negation_message():
    brief = {
        "destination": "Lijiang",
        "destination_label": "丽江",
        "days": 2,
        "language": "zh",
        "delegated": ["pace", "interests"],
        "discussed": ["pace", "interests"],
        "discussion_phase": "ready",
        "confirmed": True,
    }
    intent = _intent(wants_itinerary=True, wants_attractions=True)
    brief2, clar = advance_trip_discussion(
        brief,
        "不查机票酒店，继续安排两天",
        intent,
        llm_patch={"task_op": "continue_task", "wants_flights": False, "wants_hotels": False},
        use_text_heuristics=True,
    )
    assert brief2.get("destination") in {"Lijiang", "丽江"}
    assert "不查" not in str(brief2.get("destination") or "")


def test_visit_activity_counts_toward_parent_cap():
    plan = {
        "destination": "CityX",
        "days": [
            {"day": 1, "morning_entity_id": "visit:a:gate", "afternoon_entity_id": "visit:a:lake"},
            {"day": 2, "morning_entity_id": "visit:a:peak", "afternoon_entity_id": None},
        ],
    }
    selection = {
        "selected_ids": ["visit:a:gate", "visit:a:lake", "visit:a:peak"],
        "must_include_ids": [],
        "must_exclude_ids": [],
        "allow_new": False,
        "total_count_constraint": 1,
    }
    by_id = {
        "visit:a:gate": {"placeKind": "visit_activity", "parentScenicId": "a"},
        "visit:a:lake": {"placeKind": "visit_activity", "parentScenicId": "a"},
        "visit:a:peak": {"placeKind": "visit_activity", "parentScenicId": "a"},
    }
    result = validate_itinerary(plan=plan, selection=selection, attractions_by_id=by_id)
    assert result.ok is True
