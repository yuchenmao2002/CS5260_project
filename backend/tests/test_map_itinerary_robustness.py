"""Phase-gated tests for map resolution, multi-set memory, selection, and constraints."""

from __future__ import annotations

from smartflight.deprecated.agent.plan_trip import plan_trip_node
from smartflight.services.attraction_memory import (
    append_result_set,
    build_result_set,
    empty_selection,
    first_set,
    latest_set,
)
from smartflight.services.attraction_selection import (
    SelectionPatch,
    UnresolvedReference,
    apply_selection_patch,
    infer_patch_without_llm,
)
from smartflight.services.geo_resolver import (
    GEO_METRICS,
    ResolvedPlace,
    _admin_conflict_from_tokens,
    _hard_filter_reason,
    _score_parts,
    apply_resolution_to_card,
    osm_map_url,
)
from smartflight.services.itinerary_constraint import plan_constrained_days
from smartflight.services.itinerary_plan import _span, build_itinerary
from smartflight.deprecated.services.itinerary_validate import validate_itinerary
from smartflight.services.nlu import _build_input_state
from smartflight.services.travel_time import HaversineTravelTimeEstimator


def test_phase1_input_state_keeps_result_sets():
    previous = {
        "travel_intent": {"wants_attractions": True},
        "trip_brief": {"destination": "Guilin"},
        "attraction_result_sets": [{"result_set_id": "rs:1", "items": []}],
        "attraction_selection": empty_selection(),
        "trip_brief_version": "bv:x",
        "attraction_choices": [{"id": "stale-card"}],
        "hotel_choices": [{"id": "stale-hotel"}],
        "itinerary_plan": {"summary": "old"},
    }
    state = _build_input_state("next", {}, "session", "progress", previous_state=previous)
    assert state["attraction_result_sets"][0]["result_set_id"] == "rs:1"
    assert state["attraction_selection"] is not None
    assert state["attraction_choices"] is None  # display only cleared
    assert state["hotel_choices"] is None
    assert state["itinerary_plan"] is None


def test_phase1_multi_result_sets_preserve_order():
    first = build_result_set(
        [{"name": "A", "id": "1"}, {"name": "B", "id": "2"}],
        destination="CityX",
        query_summary="batch1",
        turn_index=1,
    )
    second = build_result_set(
        [{"name": "C", "id": "3"}],
        destination="CityY",
        query_summary="batch2",
        turn_index=2,
    )
    sets = append_result_set(append_result_set([], first), second)
    assert first_set(sets)["result_set_id"] == first["result_set_id"]
    assert latest_set(sets)["result_set_id"] == second["result_set_id"]
    assert [item["display_index"] for item in first["items"]] == [1, 2]
    assert first["items"][0]["entity_id"].startswith(("ext:", "ent:"))


def test_phase2_hard_filter_not_offset_by_score():
    cand = {
        "lat": "39.9",
        "lon": "116.4",
        "osm_class": "highway",
        "osm_type": "primary",
        "display_name": "Perfect Name Match Scenic, Beijing",
        "admin_tokens": ["Beijing", "Beijing"],
        "query_used": "Perfect Name Match Scenic",
        "raw_names": ["Perfect Name Match Scenic"],
    }
    ok, reason = _hard_filter_reason(cand, admin_hints=["Beijing"], expect="attraction", anchor=None)
    assert ok is False
    assert "reject" in reason
    total, parts = _score_parts(cand, admin_hints=["Beijing"], anchor=None, expect="attraction")
    assert total >= 0
    assert parts["name_score"] >= 0


def test_phase2_admin_missing_vs_conflict():
    assert _admin_conflict_from_tokens([], ["Guangxi"]) is None
    assert _admin_conflict_from_tokens(["Beijing", "China"], ["Guangxi"]) is True
    assert _admin_conflict_from_tokens(["Guilin", "Guangxi"], ["Guangxi"]) is False


def test_phase2_unresolved_uses_search_link_not_fake_coords():
    place = ResolvedPlace(
        resolution_status="unresolved",
        map_link_kind="search",
        query_used="Unknown Spot",
        fallback_query="Unknown Spot",
    )
    card = apply_resolution_to_card({"name": "Unknown Spot", "latitude": 1.0, "longitude": 2.0}, place)
    assert card["latitude"] is None
    assert card["longitude"] is None
    # Primary mapUrl must not be a fake-success OSM text search.
    assert card["mapUrl"] is None
    assert card.get("mapLinkKind") == "none"
    assert "search?query=" in (card.get("searchMapUrl") or "")
    assert osm_map_url(place) is None


def test_phase2_metrics_keys_exist():
    assert set(GEO_METRICS) >= {"resolved", "ambiguous", "unresolved", "nominatim_calls"}


def test_phase3_delegated_count_picks_without_clarify():
    rs = build_result_set(
        [
            {"name": "One", "id": "a", "distanceKm": 3},
            {"name": "Two", "id": "b", "distanceKm": 1},
            {"name": "Three", "id": "c", "distanceKm": 2},
        ],
        destination="Z",
    )
    patch = SelectionPatch(
        reference_set_ids=[rs["result_set_id"]],
        selection_policy="delegated",
        total_count_constraint=2,
        allow_new=False,
        sort_by="distance",
    )
    selection = apply_selection_patch(patch, result_sets=[rs], brief={"destination": "Z"})
    assert not selection.get("_clarify")
    assert len(selection["selected_ids"]) == 2


def test_phase3_ambiguous_explicit_count_clarifies():
    rs = build_result_set(
        [{"name": "One", "id": "a"}, {"name": "Two", "id": "b"}, {"name": "Three", "id": "c"}],
        destination="Z",
    )
    # Reuse whole set then apply explicit count without identifying which — clarify.
    patch = SelectionPatch(
        reference_set_ids=[rs["result_set_id"]],
        selection_policy="explicit",
        total_count_constraint=2,
        allow_new=False,
    )
    selection = apply_selection_patch(patch, result_sets=[rs], brief={"destination": "Z"})
    assert selection.get("_clarify") is True
    assert selection.get("unresolved_references")


def test_phase3_destination_change_researches():
    rs = build_result_set([{"name": "Old", "id": "1"}], destination="OldCity")
    patch = infer_patch_without_llm(
        user_input="plan a trip",
        intent={"wants_itinerary": True, "wants_attractions": False},
        brief={"destination": "NewCity"},
        result_sets=[rs],
        prior_selection=None,
    )
    assert patch.research is True


def test_named_attraction_reply_selects_explicit_subset():
    from smartflight.services.attraction_selection import apply_selection_patch

    rs = build_result_set(
        [
            {"name": "桂林市两江四湖•象山景区", "id": "a"},
            {"name": "桂林市漓江风景区", "id": "b"},
            {"name": "桂林市独秀峰•靖江王城景区", "id": "c"},
        ],
        destination="Guilin",
    )
    patch = infer_patch_without_llm(
        user_input="桂林市两江四湖•象山景区、桂林市漓江风景区",
        intent={"wants_itinerary": True, "wants_attractions": True},
        brief={"destination": "Guilin", "days": 2},
        result_sets=[rs],
        prior_selection=None,
    )
    assert patch.selection_policy == "explicit"
    assert patch.research is False
    assert len(patch.add_ids) == 2
    selection = apply_selection_patch(patch, result_sets=[rs], brief={"destination": "Guilin"})
    assert not selection.get("_clarify")
    assert len(selection["selected_ids"]) == 2


def test_circled_ordinal_reply_selects_subset():
    rs = build_result_set(
        [
            {"name": "两江四湖•象山景区", "id": "a"},
            {"name": "漓江风景区", "id": "b"},
            {"name": "独秀峰•靖江王城景区", "id": "c"},
        ],
        destination="Guilin",
    )
    patch = infer_patch_without_llm(
        user_input="①两江四湖•象山景区 ②漓江风景区",
        intent={"wants_itinerary": True},
        brief={"destination": "Guilin", "days": 2},
        result_sets=[rs],
        prior_selection=None,
    )
    assert patch.ordinals == [1, 2] or len(patch.add_ids) == 2
    selection = apply_selection_patch(patch, result_sets=[rs], brief={"destination": "Guilin"})
    assert not selection.get("_clarify")
    assert len(selection["selected_ids"]) == 2


def test_phase4_relative_span_no_default_today():
    start, end, days, has_cal = _span({"days": 2, "destination": "X"})
    assert start is None and end is None
    assert days == 2
    assert has_cal is False


def test_phase4_travel_estimate_is_labeled():
    est = HaversineTravelTimeEstimator().estimate(25.0, 110.0, 25.1, 110.1, mode="transit")
    assert est.method == "haversine_estimate"
    assert est.is_road_distance is False
    assert est.uncertainty


def test_phase4_validator_does_not_drop_required(monkeypatch):
    plan = {
        "days": [
            {
                "day": 1,
                "morning_entity_id": "e1",
                "afternoon_entity_id": None,
                "evening_entity_id": None,
            }
        ]
    }
    selection = {
        "must_include_ids": ["e1", "e2"],
        "must_exclude_ids": [],
        "selected_ids": ["e1", "e2"],
        "allow_new": False,
    }
    result = validate_itinerary(
        plan=plan,
        selection=selection,
        attractions_by_id={"e1": {"name": "A"}, "e2": {"name": "B"}},
    )
    assert result.ok is False
    assert "e2" in result.unscheduled_required_ids
    assert any(r.kind == "extend_days_or_reduce_optional" for r in result.suggested_repairs)


def test_phase4_constraint_planner_allows_idle_slots():
    stops = [
        {
            "entityId": "e1",
            "name": "A",
            "latitude": 25.0,
            "longitude": 110.0,
            "placeKind": "scenic_area",
            "visitDurationMinutes": 120,
        },
        {
            "entityId": "e2",
            "name": "B",
            "latitude": 25.01,
            "longitude": 110.01,
            "placeKind": "poi",
            "visitDurationMinutes": 60,
        },
    ]
    days = plan_constrained_days(
        stops,
        day_count=2,
        selection={"selected_ids": ["e1", "e2"], "must_include_ids": ["e1", "e2"], "allow_new": False},
    )
    assert len(days) == 2
    # Idle slots remain None rather than inventing fillers.
    flat = [slot for day in days for slot in day["slots"]]
    assert None in flat
    assert "e1" in flat and "e2" in flat


def test_phase4_build_itinerary_relative_dates(monkeypatch):
    from smartflight.services import itinerary_llm as ilm

    def fake_gen(**kwargs):
        return {
            "destination": "X",
            "summary": "two days",
            "days": [
                {
                    "day": 1,
                    "date": None,
                    "title": "Day 1",
                    "morning": "Alpha morning walk",
                    "afternoon": "Alpha museum",
                    "evening": "Dinner near Alpha",
                },
                {
                    "day": 2,
                    "date": None,
                    "title": "Day 2",
                    "morning": "Beta gardens",
                    "afternoon": "Beta viewpoint",
                    "evening": "Rest",
                },
            ],
            "dataMode": "llm_suggestion",
            "searchedAt": "t",
        }

    monkeypatch.setattr(ilm, "generate_llm_itinerary", fake_gen)
    monkeypatch.setattr(ilm, "regenerate_with_feedback", lambda **kwargs: None)
    plan = build_itinerary(
        {"destination": "X", "days": 2, "language": "en", "pace": "moderate", "delegated": []},
        attractions=[
            {"entityId": "e1", "name": "Alpha", "summary": "a", "is5A": True},
            {"entityId": "e2", "name": "Beta", "summary": "b", "is5A": True},
        ],
        selection={
            "selected_ids": ["e1", "e2"],
            "must_include_ids": ["e1", "e2"],
            "must_exclude_ids": [],
            "allow_new": False,
            "source_result_set_ids": ["rs:test"],
        },
        task_id="task:t",
        source_result_set_ids=["rs:test"],
        brief_version="bv:test",
    )
    assert plan["days"][0]["date"] is None
    assert plan["task_id"] == "task:t"
    assert plan["source_result_set_ids"] == ["rs:test"]
    assert plan["selected_attraction_ids"] == ["e1", "e2"]
    assert plan.get("dataMode") == "llm_suggestion"


def test_phase5_nominatim_fault_inject_unresolved(monkeypatch):
    from smartflight.services import geo_resolver as gr
    from smartflight.services.geo_resolver import ProviderResponse

    monkeypatch.setattr(
        gr,
        "_nominatim_search",
        lambda query, limit=5: ProviderResponse(status="http_error", http_status=403, detail="denied", rows=[]),
    )
    monkeypatch.setattr(
        gr,
        "_wikipedia_search",
        lambda query, limit=3: ProviderResponse(status="empty", rows=[]),
    )
    place = gr.resolve_place(["Somewhere Park"], admin_hints=["Nowhere"], expect="attraction")
    assert place.resolution_status == "unresolved"
    assert place.map_link_kind == "none"
    assert place.representative_point is None
    assert place.failure_stage in {"provider_unavailable", "recall_empty"}


def test_phase5_response_contract_ids(monkeypatch):
    from smartflight.routers.chat import ChatResponse, _with_live_travel

    result = {
        "trip_task_id": "task:abc",
        "trip_brief_version": "bv:x",
        "attraction_choices": [],
        "itinerary_plan": {
            "destination": "X",
            "summary": "s",
            "days": [
                {
                    "day": 1,
                    "date": None,
                    "title": "Day 1",
                    "morning": "A",
                    "afternoon": "Free",
                    "evening": "Free",
                }
            ],
            "searchedAt": "t",
            "task_id": "task:abc",
            "itinerary_id": "itin:1",
            "source_result_set_ids": ["rs:1"],
            "selected_attraction_ids": ["e1"],
            "brief_version": "bv:x",
        },
    }
    response = _with_live_travel(ChatResponse(reply="ok", flights=None), result)
    assert response.taskId == "task:abc"
    assert response.briefVersion == "bv:x"
    assert response.itinerary is not None
    assert response.itinerary.task_id == "task:abc"
    assert response.itinerary.source_result_set_ids == ["rs:1"]
    assert response.attractions is None  # empty display list omitted


def test_phase1_plan_trip_reuses_sets_without_reclearing(monkeypatch):
    rs = build_result_set(
        [
            {"name": "Spot1", "id": "1", "summary": "s1", "searchedAt": "t"},
            {"name": "Spot2", "id": "2", "summary": "s2", "searchedAt": "t"},
        ],
        destination="Guilin",
    )

    def boom(*args, **kwargs):
        raise AssertionError("should not re-search attractions when reusing sets")

    monkeypatch.setattr("smartflight.deprecated.agent.plan_trip.search_scenic_5a", boom)
    monkeypatch.setattr(
        "smartflight.deprecated.agent.plan_trip.build_itinerary",
        lambda brief, attractions=None, **kwargs: {
            "destination": brief.get("destination"),
            "days": [],
            "searchedAt": "now",
            "selected_attraction_ids": [a.get("entityId") for a in (attractions or [])],
            "source_result_set_ids": kwargs.get("source_result_set_ids"),
            "task_id": kwargs.get("task_id"),
            "brief_version": kwargs.get("brief_version"),
        },
    )
    monkeypatch.setattr(
        "smartflight.deprecated.agent.plan_trip.extract_selection_patch_llm",
        lambda **kwargs: None,
    )

    result = plan_trip_node(
        {
            "progress_id": None,
            "user_input": "plan a two-day itinerary from the prior results, no flights or hotels",
            "travel_intent": {
                "wants_flights": False,
                "wants_hotels": False,
                "wants_itinerary": True,
                "wants_attractions": False,
            },
            "trip_brief": {"destination": "Guilin", "days": 2, "language": "zh"},
            "attraction_result_sets": [rs],
            "attraction_selection": empty_selection(),
        }
    )
    assert result["attraction_result_sets"]
    assert result["attraction_choices"] == []
    assert result["itinerary_plan"]["selected_attraction_ids"]
    assert result["attraction_selection"]["selected_ids"]
