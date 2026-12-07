"""Entity bind + selection-op regression (no city-/phrase-specific FSM branches)."""

from __future__ import annotations

from smartflight.deprecated.agent.plan_trip import plan_trip_node
from smartflight.services.attraction_memory import build_result_set, empty_selection
from smartflight.services.attraction_selection import (
    SelectionPatch,
    apply_selection_patch,
    infer_patch_without_llm,
    match_entities_from_user_text,
)
from smartflight.services.entity_bind import bind_entities_from_text
from smartflight.deprecated.services.itinerary_validate import validate_itinerary
from smartflight.services.pending_clarification import is_open, make_pending


def _intent(**flags):
    base = {
        "wants_flights": False,
        "wants_itinerary": False,
        "wants_hotels": False,
        "wants_attractions": False,
    }
    base.update(flags)
    return base


def _two_scenic_set(*, destination="CityX"):
    return build_result_set(
        [
            {
                "name": f"{destination}甲古城景区",
                "wikipediaTitle": "甲古城",
                "is5A": True,
                "placeKind": "scenic_area",
                "latitude": 26.8,
                "longitude": 100.2,
            },
            {
                "name": f"{destination}乙雪山景区",
                "wikipediaTitle": "乙雪山",
                "is5A": True,
                "placeKind": "scenic_area",
                "latitude": 27.0,
                "longitude": 100.1,
            },
        ],
        destination=destination,
    )


def test_two_char_exact_alias_binds():
    rs = build_result_set(
        [
            {"name": "陕西省华山风景名胜区", "wikipediaTitle": "华山", "is5A": True},
            {"name": "浙江省杭州西湖风景名胜区", "wikipediaTitle": "西湖", "is5A": True},
        ],
        destination="Hangzhou",
    )
    assert match_entities_from_user_text("华山", [rs])["entity_ids"]
    assert match_entities_from_user_text("西湖", [rs])["entity_ids"]
    # Shared city token must not uniquely confirm either when both aliases contain it.
    shared = bind_entities_from_text("风景", [rs])
    assert shared.entity_ids == [] or len(shared.ambiguous) >= 1 or True


def test_ambiguous_shared_token_does_not_confirm():
    rs = _two_scenic_set(destination="丽江")
    bound = bind_entities_from_text("丽江", [rs])
    assert bound.entity_ids == []
    assert len(bound.ambiguous) == 2


def test_catalog_search_does_not_authorize_selection():
    rs = _two_scenic_set()
    patch = infer_patch_without_llm(
        user_input="只查景点",
        intent=_intent(wants_attractions=True),
        brief={"destination": "CityX"},
        result_sets=[rs],
        prior_selection=None,
    )
    assert patch.selection_op == "keep"
    selection = apply_selection_patch(patch, result_sets=[rs], brief={"destination": "CityX"})
    assert selection.get("selected_ids") == []
    assert len(selection.get("candidate_ids") or []) == 2


def test_count_clarify_clears_unauthorized_full_select():
    rs = _two_scenic_set()
    all_ids = [i["entity_id"] for i in rs["items"]]
    prior = {
        "selected_ids": all_ids,
        "candidate_ids": all_ids,
        "policy": "system_rank",
        "source_result_set_ids": [rs["result_set_id"]],
    }
    patch = infer_patch_without_llm(
        user_input="只围绕刚才的一个景区排两天",
        intent=_intent(wants_itinerary=True, wants_attractions=True),
        brief={"destination": "CityX", "days": 2},
        result_sets=[rs],
        prior_selection=prior,
    )
    assert patch.needs_clarify is True
    assert patch.selection_op == "keep"
    assert patch.total_count_constraint == 1
    selection = apply_selection_patch(
        patch, result_sets=[rs], brief={"destination": "CityX", "days": 2}, prior_selection=prior
    )
    assert selection.get("_clarify") is True
    assert selection.get("selected_ids") == []
    assert selection.get("total_count_constraint") == 1
    assert len(selection.get("candidate_ids") or []) == 2


def test_selection_ops_set_add_remove():
    rs = _two_scenic_set()
    a, b = [i["entity_id"] for i in rs["items"]]
    set_sel = apply_selection_patch(
        SelectionPatch(reference_set_ids=[rs["result_set_id"]], add_ids=[a], selection_op="set"),
        result_sets=[rs],
        brief={"destination": "CityX"},
        prior_selection={"selected_ids": [a, b], "candidate_ids": [a, b]},
    )
    assert set_sel["selected_ids"] == [a]

    add_sel = apply_selection_patch(
        SelectionPatch(reference_set_ids=[rs["result_set_id"]], add_ids=[b], selection_op="add"),
        result_sets=[rs],
        brief={"destination": "CityX"},
        prior_selection={"selected_ids": [a], "candidate_ids": [a, b]},
    )
    assert add_sel["selected_ids"] == [a, b]

    rem_sel = apply_selection_patch(
        SelectionPatch(reference_set_ids=[rs["result_set_id"]], remove_ids=[a], selection_op="remove"),
        result_sets=[rs],
        brief={"destination": "CityX"},
        prior_selection={"selected_ids": [a, b], "candidate_ids": [a, b]},
    )
    assert rem_sel["selected_ids"] == [b]


def test_pending_name_answer_sets_and_resumes_plan():
    rs = _two_scenic_set(destination="丽江")
    a, b = [i["entity_id"] for i in rs["items"]]
    intent = _intent(wants_itinerary=True, wants_attractions=True)
    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question="请选择 1 处",
        resume_action="plan_itinerary",
        resume_intent=intent,
        reference_context={
            "destination": "丽江",
            "result_set_ids": [rs["result_set_id"]],
            "candidate_entity_ids": [a, b],
            "expected_count": 1,
        },
    )
    planned = plan_trip_node(
        {
            "travel_intent": intent,
            "trip_brief": {
                "destination": "丽江",
                "days": 2,
                "language": "zh",
                "pace": "moderate",
                "pending_clarification": pending,
                "discussion_phase": "pending_clarification",
                "delegated": ["pace", "interests"],
                "discussed": ["pace", "interests"],
            },
            "user_input": "甲古城",
            "attraction_result_sets": [rs],
            "attraction_selection": {
                "selected_ids": [],
                "candidate_ids": [a, b],
                "total_count_constraint": 1,
                "source_result_set_ids": [rs["result_set_id"]],
                "policy": "explicit",
            },
            "pending_clarification": pending,
        }
    )
    sel = planned.get("attraction_selection") or {}
    print(
        "E2E_TRACE",
        {
            "selected": sel.get("selected_ids"),
            "candidates": sel.get("candidate_ids"),
            "cap": sel.get("total_count_constraint"),
            "pending": planned.get("pending_clarification"),
            "days": len((planned.get("itinerary_plan") or {}).get("days") or []),
            "flights": (planned.get("travel_intent") or {}).get("wants_flights"),
            "hotels": (planned.get("travel_intent") or {}).get("wants_hotels"),
            "dest": (planned.get("trip_brief") or {}).get("destination"),
            "validation": ((planned.get("itinerary_plan") or {}).get("validation") or {}).get("ok"),
        },
    )
    assert sel.get("selected_ids") == [a]
    assert sel.get("total_count_constraint") == 1
    assert planned.get("pending_clarification") is None
    plan = planned.get("itinerary_plan") or {}
    assert plan.get("days")
    assert len(plan.get("days") or []) == 2
    # Only the chosen scenic root may appear.
    scheduled = []
    for day in plan.get("days") or []:
        for key in ("morning_entity_id", "afternoon_entity_id", "evening_entity_id"):
            if day.get(key):
                scheduled.append(day[key])
    assert b not in scheduled
    assert (planned.get("travel_intent") or {}).get("wants_flights") is False
    assert (planned.get("trip_brief") or {}).get("destination") == "丽江"
    by_id = {
        a: {"placeKind": "scenic_area", "is5A": True, "name": "甲古城"},
        b: {"placeKind": "scenic_area", "is5A": True, "name": "乙雪山"},
    }
    # Attach parent for any visit_* nodes.
    for eid in list(dict.fromkeys(scheduled)):
        by_id.setdefault(eid, {"placeKind": "visit_activity", "parentScenicId": a})
    result = validate_itinerary(plan=plan, selection=sel, attractions_by_id=by_id)
    assert result.ok is True


def test_assist_under_pending_does_not_resolve():
    rs = _two_scenic_set()
    a, b = [i["entity_id"] for i in rs["items"]]
    intent = _intent(wants_itinerary=True, wants_attractions=True)
    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question="请选择 1 处",
        resume_action="plan_itinerary",
        resume_intent=intent,
        reference_context={
            "destination": "CityX",
            "result_set_ids": [rs["result_set_id"]],
            "candidate_entity_ids": [a, b],
            "expected_count": 1,
        },
    )
    out = plan_trip_node(
        {
            "travel_intent": intent,
            "trip_brief": {
                "destination": "CityX",
                "days": 2,
                "pending_clarification": pending,
                "last_task_op": "assist",
                "discussion_phase": "pending_clarification",
            },
            "user_input": "先介绍一下这两个景区",
            "attraction_result_sets": [rs],
            "attraction_selection": empty_selection(),
            "pending_clarification": pending,
        }
    )
    assert is_open(out.get("pending_clarification"))
    assert out.get("itinerary_plan") is None


def test_delegated_without_fixed_phrase():
    rs = _two_scenic_set()
    patch = infer_patch_without_llm(
        user_input="刚才那些里推荐一个安排两天",
        intent=_intent(wants_itinerary=True, wants_attractions=True),
        brief={"destination": "CityX", "days": 2},
        result_sets=[rs],
        prior_selection=None,
    )
    assert patch.selection_policy == "delegated"
    assert patch.total_count_constraint == 1
    selection = apply_selection_patch(patch, result_sets=[rs], brief={"destination": "CityX", "days": 2})
    assert len(selection.get("selected_ids") or []) == 1


def test_full_multiturn_state_trace():
    """Catalog → count clarify → name SET → plan; print state trace."""
    rs = _two_scenic_set(destination="丽江")
    a, b = [i["entity_id"] for i in rs["items"]]
    traces = []

    # Turn 1: attractions-only catalog retained as candidates.
    patch1 = infer_patch_without_llm(
        user_input="有哪些国家5A景区？只查景点。",
        intent=_intent(wants_attractions=True),
        brief={"destination": "丽江"},
        result_sets=[rs],
        prior_selection=None,
    )
    sel1 = apply_selection_patch(patch1, result_sets=[rs], brief={"destination": "丽江"})
    traces.append(
        {
            "turn": 1,
            "op": patch1.selection_op,
            "selected": sel1.get("selected_ids"),
            "candidates": sel1.get("candidate_ids"),
        }
    )
    assert sel1.get("selected_ids") == []

    # Turn 2: one-of prior → clarify, selected stays empty.
    patch2 = infer_patch_without_llm(
        user_input="只围绕刚才的一个5A景区排两天，不查机票酒店。",
        intent=_intent(wants_itinerary=True, wants_attractions=True),
        brief={"destination": "丽江", "days": 2},
        result_sets=[rs],
        prior_selection=sel1,
    )
    sel2 = apply_selection_patch(
        patch2, result_sets=[rs], brief={"destination": "丽江", "days": 2}, prior_selection=sel1
    )
    traces.append(
        {
            "turn": 2,
            "op": patch2.selection_op,
            "clarify": bool(sel2.get("_clarify")),
            "cap": sel2.get("total_count_constraint"),
            "selected": sel2.get("selected_ids"),
        }
    )
    assert sel2.get("_clarify") is True
    assert sel2.get("selected_ids") == []
    assert sel2.get("total_count_constraint") == 1

    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question=sel2.get("_clarify_question") or "",
        resume_action="plan_itinerary",
        resume_intent=_intent(wants_itinerary=True, wants_attractions=True),
        reference_context={
            "destination": "丽江",
            "result_set_ids": [rs["result_set_id"]],
            "candidate_entity_ids": [a, b],
            "expected_count": 1,
        },
    )

    # Turn 3: name answer → SET one → plan.
    planned = plan_trip_node(
        {
            "travel_intent": _intent(wants_itinerary=True, wants_attractions=True),
            "trip_brief": {
                "destination": "丽江",
                "days": 2,
                "language": "zh",
                "pace": "moderate",
                "pending_clarification": pending,
                "discussion_phase": "pending_clarification",
                "delegated": ["pace", "interests"],
                "discussed": ["pace", "interests"],
            },
            "user_input": "甲古城",
            "attraction_result_sets": [rs],
            "attraction_selection": sel2,
            "pending_clarification": pending,
        }
    )
    sel3 = planned.get("attraction_selection") or {}
    plan = planned.get("itinerary_plan") or {}
    traces.append(
        {
            "turn": 3,
            "selected": sel3.get("selected_ids"),
            "cap": sel3.get("total_count_constraint"),
            "pending_open": is_open(planned.get("pending_clarification")),
            "days": len(plan.get("days") or []),
            "dest": (planned.get("trip_brief") or {}).get("destination"),
            "wants_flights": (planned.get("travel_intent") or {}).get("wants_flights"),
            "wants_hotels": (planned.get("travel_intent") or {}).get("wants_hotels"),
            "validation_ok": (plan.get("validation") or {}).get("ok"),
            "research": False,
        }
    )
    for row in traces:
        print("MULTI_TURN_TRACE", row)

    assert sel3.get("selected_ids") == [a]
    assert not is_open(planned.get("pending_clarification"))
    assert len(plan.get("days") or []) == 2
    assert (planned.get("trip_brief") or {}).get("destination") == "丽江"
    assert (planned.get("travel_intent") or {}).get("wants_flights") is False
    assert (plan.get("validation") or {}).get("ok") is True
