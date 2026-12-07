"""Generalized PendingClarification + planning-inputs resume tests."""

from __future__ import annotations

from smartflight.deprecated.agent.plan_trip import plan_trip_node
from smartflight.services.attraction_memory import build_result_set, empty_selection
from smartflight.services.attraction_selection import (
    apply_selection_patch,
    infer_patch_without_llm,
)
from smartflight.services.pending_clarification import (
    is_open,
    make_pending,
    merge_resume_intent,
    planning_inputs_fingerprint,
    should_cancel_pending,
)
from smartflight.services.trip_discussion import advance_trip_discussion


def _intent(**flags):
    base = {
        "wants_flights": False,
        "wants_itinerary": False,
        "wants_hotels": False,
        "wants_attractions": False,
    }
    base.update(flags)
    return base


def _guilin_set():
    return build_result_set(
        [
            {"name": "桂林市两江四湖•象山景区", "id": "a"},
            {"name": "桂林市漓江风景区", "id": "b"},
            {"name": "桂林市独秀峰•靖江王城景区", "id": "c"},
        ],
        destination="Guilin",
    )


def _trace(label: str, clar: dict, brief: dict, extra: dict | None = None) -> dict:
    row = {
        "label": label,
        "action": clar.get("action"),
        "phase": clar.get("phase"),
        "needed": clar.get("needed_fields"),
        "pending_open": is_open(brief.get("pending_clarification")),
        "pending_kind": (brief.get("pending_clarification") or {}).get("kind"),
        "confirmed": brief.get("confirmed"),
        "days": brief.get("days"),
        "last_fp": brief.get("last_executed_planning_version"),
    }
    if extra:
        row.update(extra)
    return row


def test_pending_lifecycle_auto_resume_itinerary():
    """Ambiguous subset → pending → named answer → auto resume plan_itinerary."""
    traces: list[dict] = []
    rs = _guilin_set()
    intent = _intent(wants_itinerary=True, wants_attractions=True)

    # Turn: ask for two without naming → selection clarifies → pending.
    patch = infer_patch_without_llm(
        user_input="以刚才提到的两处5A景区为核心规划两日游",
        intent=intent,
        brief={"destination": "Guilin", "days": 2},
        result_sets=[rs],
        prior_selection=None,
    )
    # Force explicit count ambiguity like production clarify path.
    patch.selection_policy = "explicit"
    patch.total_count_constraint = 2
    patch.add_ids = []
    patch.ordinals = []
    selection = apply_selection_patch(
        patch, result_sets=[rs], brief={"destination": "Guilin", "days": 2}
    )
    assert selection.get("_clarify") is True

    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question=selection.get("_clarify_question") or "选哪两处？",
        resume_action="plan_itinerary",
        resume_intent=intent,
        reference_context={
            "destination": "Guilin",
            "result_set_ids": [rs["result_set_id"]],
            "candidate_entity_ids": [i["entity_id"] for i in rs["items"]],
            "expected_count": 2,
        },
        task_id="task:demo",
    )
    brief = {
        "destination": "Guilin",
        "days": 2,
        "language": "zh",
        "discussion_phase": "pending_clarification",
        "confirmed": False,
        "pending_clarification": pending,
        "delegated": [],
        "discussed": [],
    }
    traces.append(
        _trace(
            "create_pending",
            {
                "action": "discuss",
                "phase": "pending_clarification",
                "needed_fields": ["attraction_selection"],
            },
            brief,
        )
    )

    # FSM: answering while pending → plan (resolver), not hold.
    brief2, clar2 = advance_trip_discussion(
        brief,
        "桂林市两江四湖•象山景区、桂林市漓江风景区",
        intent,
        use_text_heuristics=True,
        attraction_selection=empty_selection(),
        attraction_result_sets=[rs],
        pending_clarification=pending,
    )
    traces.append(_trace("answer_names_fsm", clar2, brief2))
    assert clar2["action"] == "plan"
    assert clar2["phase"] == "pending_clarification"
    assert is_open(brief2.get("pending_clarification"))

    # plan_trip resolves + resumes itinerary without requiring user to restate plan.
    planned = plan_trip_node(
        {
            "travel_intent": _intent(wants_attractions=True),  # itinerary dropped on purpose
            "trip_brief": brief2,
            "user_input": "桂林市两江四湖•象山景区、桂林市漓江风景区",
            "attraction_result_sets": [rs],
            "attraction_selection": empty_selection(),
            "pending_clarification": pending,
        }
    )
    traces.append(
        _trace(
            "resolve_and_resume",
            planned.get("trip_clarification") or {},
            planned.get("trip_brief") or brief2,
            {
                "itinerary_days": len((planned.get("itinerary_plan") or {}).get("days") or []),
                "selected": (planned.get("attraction_selection") or {}).get("selected_ids"),
                "intent_restored": (planned.get("travel_intent") or {}).get("wants_itinerary"),
            },
        )
    )
    assert planned.get("itinerary_plan")
    assert len((planned.get("attraction_selection") or {}).get("selected_ids") or []) == 2
    assert (planned.get("travel_intent") or {}).get("wants_itinerary") is True
    assert planned.get("pending_clarification") is None
    assert (planned.get("trip_brief") or {}).get("pending_clarification") is None
    assert (planned.get("trip_brief") or {}).get("last_executed_planning_version")

    # Unrelated ack after success → hold (inputs unchanged).
    sel = planned.get("attraction_selection") or {}
    brief3 = planned.get("trip_brief") or {}
    brief3, clar3 = advance_trip_discussion(
        brief3,
        "好的",
        planned.get("travel_intent") or intent,
        use_text_heuristics=True,
        attraction_selection=sel,
        attraction_result_sets=[rs],
    )
    traces.append(_trace("post_success_hold", clar3, brief3))
    assert clar3["action"] == "hold"

    # Print compact FSM trace for the final report.
    for row in traces:
        print("TRACE", row)


def test_partial_answer_keeps_pending():
    rs = _guilin_set()
    intent = _intent(wants_itinerary=True, wants_attractions=True)
    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question="选哪两处？",
        resume_action="plan_itinerary",
        resume_intent=intent,
        reference_context={
            "destination": "Guilin",
            "result_set_ids": [rs["result_set_id"]],
            "candidate_entity_ids": [i["entity_id"] for i in rs["items"]],
            "expected_count": 2,
        },
    )
    planned = plan_trip_node(
        {
            "travel_intent": intent,
            "trip_brief": {
                "destination": "Guilin",
                "days": 2,
                "language": "zh",
                "pending_clarification": pending,
                "discussion_phase": "pending_clarification",
            },
            "user_input": "桂林市漓江风景区",
            "attraction_result_sets": [rs],
            "attraction_selection": empty_selection(),
            "pending_clarification": pending,
        }
    )
    assert planned.get("itinerary_plan") is None
    assert is_open(planned.get("pending_clarification") or (planned.get("trip_brief") or {}).get("pending_clarification"))
    assert (planned.get("trip_clarification") or {}).get("action") == "discuss"


def test_ordinal_and_short_name_bind():
    rs = _guilin_set()
    patch = infer_patch_without_llm(
        user_input="①象山 ②漓江",
        intent=_intent(wants_itinerary=True),
        brief={"destination": "Guilin", "days": 2},
        result_sets=[rs],
        prior_selection=None,
    )
    selection = apply_selection_patch(patch, result_sets=[rs], brief={"destination": "Guilin"})
    assert not selection.get("_clarify")
    assert len(selection["selected_ids"]) == 2


def test_delegated_pick_from_pending_pool():
    rs = _guilin_set()
    from smartflight.services.attraction_selection import SelectionPatch

    patch = SelectionPatch(
        reference_set_ids=[rs["result_set_id"]],
        selection_policy="delegated",
        total_count_constraint=2,
        allow_new=False,
        sort_by="distance",
    )
    selection = apply_selection_patch(patch, result_sets=[rs], brief={"destination": "Guilin"})
    assert not selection.get("_clarify")
    assert len(selection["selected_ids"]) == 2


def test_cancel_pending_does_not_resume():
    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question="选哪两处？",
        resume_action="plan_itinerary",
        resume_intent=_intent(wants_itinerary=True),
        reference_context={"destination": "Guilin", "expected_count": 2},
    )
    assert should_cancel_pending(
        pending,
        intent=_intent(wants_attractions=True),
        brief={"destination": "Guilin"},
        signals_changed=False,
        cancel_requested=True,
    )
    brief, clar = advance_trip_discussion(
        {
            "destination": "Guilin",
            "days": 2,
            "language": "zh",
            "pending_clarification": pending,
            "discussion_phase": "pending_clarification",
            "confirmed": False,
            "delegated": ["pace", "interests"],
            "discussed": ["pace", "interests"],
            "last_executed_planning_version": planning_inputs_fingerprint(
                {"destination": "Guilin", "days": 2},
                {"selected_ids": ["x"]},
                _intent(wants_itinerary=True),
            ),
        },
        "算了不规划了",
        _intent(wants_itinerary=True, wants_attractions=True),
        llm_patch={"turn_intents": ["cancel_pending"]},
        use_text_heuristics=False,
        pending_clarification=pending,
        attraction_selection={"selected_ids": ["x"]},
    )
    assert not is_open(brief.get("pending_clarification"))


def test_merge_resume_intent_restores_itinerary_flag():
    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question="q",
        resume_action="plan_itinerary",
        resume_intent=_intent(wants_itinerary=True, wants_attractions=True),
    )
    merged = merge_resume_intent(_intent(wants_attractions=True), pending)
    assert merged["wants_itinerary"] is True


def test_unrelated_pending_answer_does_not_build_itinerary():
    rs = _guilin_set()
    intent = _intent(wants_itinerary=True, wants_attractions=True)
    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question="选哪两处？",
        resume_action="plan_itinerary",
        resume_intent=intent,
        reference_context={
            "destination": "Guilin",
            "expected_count": 2,
            "result_set_ids": [rs["result_set_id"]],
            "candidate_entity_ids": [i["entity_id"] for i in rs["items"]],
        },
    )
    planned = plan_trip_node(
        {
            "travel_intent": intent,
            "trip_brief": {
                "destination": "Guilin",
                "days": 2,
                "language": "zh",
                "pending_clarification": pending,
                "discussion_phase": "pending_clarification",
            },
            "user_input": "今天天气怎么样",
            "attraction_result_sets": [rs],
            "attraction_selection": empty_selection(),
            "pending_clarification": pending,
        }
    )
    assert planned.get("itinerary_plan") is None
    assert (planned.get("trip_clarification") or {}).get("action") == "discuss"
    assert is_open(
        planned.get("pending_clarification")
        or (planned.get("trip_brief") or {}).get("pending_clarification")
    )


def test_date_change_invalidates_executed_plan_fingerprint():
    intent = _intent(wants_itinerary=True)
    selection = {"selected_ids": ["e1"], "policy": "explicit"}
    brief = {"destination": "Guilin", "days": 2, "start_date": "2027-05-01"}
    fp1 = planning_inputs_fingerprint(brief, selection, intent)
    brief2 = dict(brief)
    brief2["start_date"] = "2027-06-01"
    fp2 = planning_inputs_fingerprint(brief2, selection, intent)
    assert fp1 != fp2


def test_ambiguous_one_of_prior_results_clarifies():
    from smartflight.services.attraction_selection import extract_subset_count_constraint

    rs = build_result_set(
        [
            {"name": "丽江市丽江古城景区", "id": "a"},
            {"name": "丽江市玉龙雪山景区", "id": "b"},
        ],
        destination="Lijiang",
    )
    msg = "只围绕刚才的一个5A景区排两天，不查机票酒店。"
    assert extract_subset_count_constraint(msg) == 1
    patch = infer_patch_without_llm(
        user_input=msg,
        intent=_intent(wants_itinerary=True, wants_attractions=True),
        brief={"destination": "Lijiang", "days": 2},
        result_sets=[rs],
        prior_selection=None,
    )
    assert patch.needs_clarify is True
    assert patch.total_count_constraint == 1
    assert patch.selection_policy == "explicit"
    selection = apply_selection_patch(
        patch, result_sets=[rs], brief={"destination": "Lijiang", "days": 2}
    )
    assert selection.get("_clarify") is True


def test_short_name_clarification_binds_one_via_set_op():
    """Wiki/alias exact bind + selection_op=set under pending — not OR-merge."""
    from smartflight.services.attraction_selection import match_entities_from_user_text
    from smartflight.services.pending_clarification import make_pending

    rs = build_result_set(
        [
            {
                "name": "丽江市丽江古城景区",
                "wikipediaTitle": "丽江古城",
                "id": "a",
                "is5A": True,
            },
            {
                "name": "丽江市玉龙雪山景区",
                "wikipediaTitle": "玉龙雪山",
                "id": "b",
                "is5A": True,
            },
        ],
        destination="Lijiang",
    )
    all_ids = [item["entity_id"] for item in rs["items"]]
    assert len(match_entities_from_user_text("丽江古城", [rs])["entity_ids"]) == 1
    assert match_entities_from_user_text("丽江", [rs])["entity_ids"] == []

    pending = make_pending(
        kind="attraction_selection",
        unresolved_fields=["attraction_selection"],
        question="请选择1处",
        resume_action="plan_itinerary",
        resume_intent=_intent(wants_itinerary=True),
        reference_context={
            "destination": "Lijiang",
            "result_set_ids": [rs["result_set_id"]],
            "candidate_entity_ids": all_ids,
            "expected_count": 1,
        },
    )
    prior = {
        "selected_ids": [],
        "candidate_ids": all_ids,
        "policy": "explicit",
        "total_count_constraint": 1,
        "source_result_set_ids": [rs["result_set_id"]],
    }
    patch = infer_patch_without_llm(
        user_input="丽江古城",
        intent=_intent(wants_itinerary=True, wants_attractions=True),
        brief={"destination": "Lijiang", "days": 2},
        result_sets=[rs],
        prior_selection=prior,
        pending=pending,
    )
    assert patch.selection_op == "set"
    assert len(patch.add_ids) == 1
    selection = apply_selection_patch(
        patch,
        result_sets=[rs],
        brief={"destination": "Lijiang", "days": 2},
        prior_selection=prior,
    )
    assert selection.get("_clarify") is not True
    assert selection.get("selected_ids") == patch.add_ids
    assert selection.get("total_count_constraint") == 1


def test_attractions_only_after_itinerary_plans_not_hold():
    intent = _intent(wants_itinerary=True, wants_attractions=True)
    selection = {"selected_ids": ["e1", "e2"], "policy": "system_rank"}
    fp = planning_inputs_fingerprint(
        {"destination": "Lijiang", "days": 2, "scenic_5a_only": True},
        selection,
        intent,
    )
    brief = {
        "destination": "Lijiang",
        "days": 2,
        "language": "zh",
        "confirmed": True,
        "discussion_phase": "ready",
        "scenic_5a_only": True,
        "last_executed_planning_version": fp,
        "delegated": ["pace", "interests"],
        "discussed": ["pace", "interests"],
    }
    # Sticky itinerary intent, but message is attractions catalog lookup.
    catalog_intent = _intent(wants_itinerary=True, wants_attractions=True)
    brief2, clar = advance_trip_discussion(
        brief,
        "仅查询桂林的国家5A景区",
        catalog_intent,
        use_text_heuristics=True,
        attraction_selection=selection,
    )
    assert clar["action"] == "plan"
    assert brief2.get("destination") == "Guilin"
