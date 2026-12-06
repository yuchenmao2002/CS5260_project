"""Search hotels/attractions and build an itinerary with durable result-set memory."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

from smartflight.agent.state import AgentState
from smartflight.services.attraction_memory import (
    append_result_set,
    brief_version,
    build_result_set,
    empty_selection,
    entity_index,
    new_task_id,
)
from smartflight.services.attraction_selection import (
    apply_selection_patch,
    extract_selection_patch_llm,
    infer_patch_without_llm,
    materialize_selection,
)
from smartflight.services.itinerary_plan import build_itinerary
from smartflight.services.pending_clarification import (
    is_open,
    make_pending,
    planning_inputs_fingerprint,
)
from smartflight.services.progress import emit_progress, raise_if_progress_cancelled
from smartflight.services.retry_ops import retry_offer_zh, run_with_visible_retries
from smartflight.services.scenic_5a import search_scenic_5a

logger = logging.getLogger(__name__)


def plan_trip_node(state: AgentState) -> dict:
    """Plan attractions/itinerary (hotels fan out via search_hotels node)."""
    raise_if_progress_cancelled(state.get("progress_id"))
    intent = dict(state.get("travel_intent") or {})
    brief = dict(state.get("trip_brief") or {})
    from smartflight.services.trip_context import sync_trip_dates

    sync_trip_dates(brief)
    progress_id = state.get("progress_id")
    updates: dict = {}
    pending_kinds: list[str] = []
    notes: list[str] = []

    pending = state.get("pending_clarification")
    if pending is None:
        pending = brief.get("pending_clarification")
    if is_open(pending):
        from smartflight.services.pending_clarification import merge_resume_intent

        intent = merge_resume_intent(intent, pending)

    retry_kinds = set((brief.get("pending_retry") or {}).get("kinds") or [])
    user_input = (state.get("user_input") or "").strip()
    if brief.get("pending_retry") and _is_retry_decline(user_input):
        brief["pending_retry"] = None
        updates["trip_brief"] = brief
        updates["error_message"] = "好的，已停止重试。需要时再说一声即可。"
        return updates

    force_attractions = "attractions" in retry_kinds or not retry_kinds
    attractions_nearby_only = _is_nearby_only_retry(user_input)

    task_id = (pending or {}).get("task_id") if is_open(pending) else new_task_id()
    task_id = task_id or new_task_id()
    bv = brief_version(brief)
    updates["trip_task_id"] = task_id
    updates["trip_brief_version"] = bv
    updates["travel_intent"] = intent

    result_sets = list(state.get("attraction_result_sets") or [])
    prior_selection = state.get("attraction_selection") or empty_selection()

    # Hotels run on the parallel `search_hotels` graph node — do not block itinerary here.

    from smartflight.services.turn_decision import business_ops as decision_business_ops
    from smartflight.services.turn_decision import turn_wants_exact_scenic_query

    decision = state.get("turn_decision") if isinstance(state.get("turn_decision"), dict) else {}
    ops = decision_business_ops(state)
    # Quote-only turns must never enter attraction research / itinerary planning.
    quote_only = bool(ops & {"hotel_search", "flight_search"}) and not (
        ops
        & {
            "plan_itinerary",
            "attractions_search",
            "select_attractions",
            "rating_fact_check",
            "compare",
            "attraction_intro",
        }
    )
    if decision and quote_only:
        updates["attraction_choices"] = []
        # Do not touch itinerary_plan — leave historical ResultStore untouched.
        return updates

    task_op = brief.get("last_task_op")
    if decision:
        # TurnDecision is authoritative for this turn's business operation.
        if "rating_fact_check" in ops:
            task_op = "fact_check"
        elif "compare" in ops:
            task_op = "compare"
        elif "select_attractions" in ops:
            task_op = "select_attractions"
        elif "plan_itinerary" in ops:
            task_op = task_op or "plan_itinerary"
        elif decision.get("task_relation") == "answer_clarification":
            task_op = "answer_clarification"
        elif decision.get("task_relation") == "cancel_task":
            task_op = "cancel_task"
        brief["last_task_op"] = task_op
    # Assist / discuss / fact-check / cancel under pending: not a selection answer.
    if is_open(pending) and pending.get("kind") == "attraction_selection" and task_op in {
        "assist",
        "discuss_results",
        "fact_check",
        "compare",
        "cancel_task",
    }:
        if task_op == "cancel_task":
            brief["pending_clarification"] = None
            updates["pending_clarification"] = None
            updates["trip_brief"] = brief
            updates["error_message"] = "好的，已取消当前景点选择。"
            updates["attraction_choices"] = []
            return updates
        # Fact-check still runs a catalog lookup below when scenic_query is set;
        # keep pending open and do not treat this turn as resolving selection.
        if task_op in {"fact_check", "compare"}:
            # Fall through to research with scenic_query; pending stays open afterward.
            patch_force_research = True
        else:
            patch_force_research = False
        if not patch_force_research:
            updates["pending_clarification"] = pending
            updates["attraction_selection"] = prior_selection
            updates["attraction_result_sets"] = result_sets
            updates["trip_brief"] = brief
            updates["trip_clarification"] = {
                "needed_fields": ["attraction_selection"],
                "question": pending.get("question") or "",
                "phase": "pending_clarification",
                "can_plan": False,
                "action": "discuss",
                "pending_task_id": pending.get("task_id"),
                "pending_kind": pending.get("kind"),
                "resume_action": pending.get("resume_action"),
            }
            updates["attraction_choices"] = []
            return updates

    deterministic = infer_patch_without_llm(
        user_input=user_input,
        intent=intent,
        brief=brief,
        result_sets=result_sets,
        prior_selection=prior_selection,
        pending=pending if is_open(pending) else None,
    )
    llm_patch = extract_selection_patch_llm(
        user_input=user_input,
        intent=intent,
        brief=brief,
        result_sets=result_sets,
        prior_selection=prior_selection,
        pending=pending if is_open(pending) else None,
    )
    # History/discuss turns must not force a fresh catalog research.
    if task_op in {"discuss_results", "assist", "answer_clarification"}:
        if deterministic is not None:
            deterministic.research = False
        if llm_patch is not None:
            llm_patch.research = False
    elif task_op == "refresh":
        if deterministic is not None:
            deterministic.research = True
        if llm_patch is not None:
            llm_patch.research = True
    elif task_op in {"fact_check", "compare"}:
        if deterministic is not None:
            deterministic.research = True
            deterministic.selection_op = "keep"
            deterministic.needs_clarify = False
            deterministic.add_ids = []
            deterministic.ordinals = []
        if llm_patch is not None:
            llm_patch.research = True
            llm_patch.selection_op = "keep"
            llm_patch.needs_clarify = False
    # Prefer grounded deterministic binds / clarifies over vague LLM reuse.
    # Never let the LLM silently invent a subset pick for an unresolved count constraint.
    if llm_patch is None:
        patch = deterministic
    elif deterministic.answers_pending and (
        deterministic.add_ids
        or deterministic.ordinals
        or deterministic.selection_policy == "delegated"
        or deterministic.needs_clarify
    ):
        patch = deterministic
    elif deterministic.needs_clarify and deterministic.total_count_constraint:
        from smartflight.services.attraction_selection import looks_like_fact_check
        from smartflight.services.attraction_selection import _looks_like_delegated_pick

        # LLM may invent "delegated" without user authorization — only honor it when
        # the user (or deterministic patch) actually delegated the subset pick.
        llm_delegated = (
            llm_patch.selection_policy == "delegated"
            and (
                deterministic.selection_policy == "delegated"
                or _looks_like_delegated_pick(user_input)
            )
            and not looks_like_fact_check(user_input)
        )
        if llm_delegated:
            patch = llm_patch
            patch.total_count_constraint = deterministic.total_count_constraint
            patch.selection_op = "set"
        else:
            patch = deterministic
    elif (deterministic.add_ids or deterministic.ordinals) and (
        llm_patch.needs_clarify
        or llm_patch.unresolved_references
        or (not llm_patch.add_ids and not llm_patch.ordinals and not llm_patch.must_include_ids)
    ):
        patch = deterministic
    else:
        patch = llm_patch
        # Guard: LLM-invented subset IDs under an unresolved count constraint are not authorization.
        from smartflight.services.attraction_selection import _looks_like_delegated_pick

        if (
            deterministic.total_count_constraint
            and deterministic.needs_clarify
            and patch.selection_policy != "delegated"
            and not patch.add_ids
            and not patch.ordinals
        ):
            patch = deterministic
        elif (
            deterministic.total_count_constraint
            and not deterministic.add_ids
            and not deterministic.ordinals
            and deterministic.needs_clarify
            and patch.add_ids
            and patch.selection_policy != "delegated"
            and not _looks_like_delegated_pick(user_input)
        ):
            # Drop silent first-candidate invent; keep clarify.
            patch = deterministic

    # Open attraction-selection pending: bind → op → validate count.
    # Fact-check / compare never counts as answering the selection pending.
    if (
        is_open(pending)
        and pending.get("kind") == "attraction_selection"
        and task_op not in {"fact_check", "compare"}
    ):
        expected = (pending.get("reference_context") or {}).get("expected_count")
        ref_ctx = pending.get("reference_context") or {}
        ref_set_ids = [str(x) for x in (ref_ctx.get("result_set_ids") or []) if x]
        if ref_set_ids and not patch.reference_set_ids:
            patch.reference_set_ids = ref_set_ids
        if deterministic.answers_pending and (
            deterministic.add_ids or deterministic.ordinals or deterministic.selection_policy == "delegated"
        ):
            patch = deterministic
        if expected is not None:
            patch.total_count_constraint = int(expected)
        grounded = bool(patch.add_ids or patch.ordinals or patch.must_include_ids)
        delegated = patch.selection_policy == "delegated"
        if grounded or delegated:
            patch.needs_clarify = False
            patch.allow_new = False
            patch.research = False
            patch.selection_op = patch.selection_op or "set"
            patch.selection_policy = "delegated" if delegated else "explicit"
        else:
            patch.needs_clarify = True
            patch.selection_op = "keep"
            patch.clarify_question = pending.get("question") or patch.clarify_question
            patch.selection_policy = "explicit"

    researched: list[dict] = []
    emit_cards = False

    exact_scenic = turn_wants_exact_scenic_query(state) or task_op in {
        "fact_check",
        "compare",
    }
    # Stale scenic_query must not alone force research on a new itinerary task.
    wants_places = bool(
        intent.get("wants_attractions")
        or intent.get("wants_itinerary")
        or brief.get("scenic_national")
        or (brief.get("scenic_5a_only") and ("attractions_search" in ops or exact_scenic))
        or (brief.get("scenic_query") and exact_scenic)
        or bool(
            ops
            & {
                "attractions_search",
                "rating_fact_check",
                "plan_itinerary",
                "select_attractions",
            }
        )
    )
    attractions_only = bool(
        intent.get("wants_attractions")
        and not intent.get("wants_itinerary")
        and not intent.get("wants_hotels")
        and not intent.get("wants_flights")
    ) or ("attractions_search" in ops and "plan_itinerary" not in ops)

    # Prior conversation result sets are evidence, not a default search scope.
    # new_task without explicit refs must re-research for the current destination.
    decision_relation = (decision or {}).get("task_relation") if isinstance(decision, dict) else None
    refs = list((decision or {}).get("ref_result_set_ids") or []) if isinstance(decision, dict) else []
    force_fresh_research = bool(
        decision_relation == "new_task"
        and not refs
        and "select_attractions" not in ops
        and wants_places
    )
    if force_fresh_research:
        patch.research = True

    if patch.research or (wants_places and force_attractions and not result_sets) or (
        force_attractions and exact_scenic
    ) or force_fresh_research:
        if wants_places and force_attractions:
            emit_progress(
                progress_id,
                "planning_itinerary",
                "Searching nearby attractions and national 5A scenic spots...",
            )
            raise_if_progress_cancelled(progress_id)
            search_brief = dict(brief)
            if not exact_scenic:
                # Destination catalog / nearby path — do not exact-match an old fact-check target.
                search_brief["scenic_query"] = None
            researched, search_notes, search_pending = _search_places(
                search_brief,
                progress_id=progress_id,
                attractions_nearby_only=attractions_nearby_only,
                exact_scenic_query=exact_scenic,
            )
            notes.extend(search_notes)
            pending_kinds.extend(search_pending)
            if researched:
                new_set = build_result_set(
                    researched,
                    destination=brief.get("destination"),
                    query_summary=(brief.get("scenic_query") or brief.get("destination")),
                )
                result_sets = append_result_set(result_sets, new_set)
                # Fresh catalog is candidates only — never an authorized selection.
                patch.reference_set_ids = [new_set["result_set_id"]]
                patch.allow_new = True if patch.allow_new is None else patch.allow_new
                patch.selection_policy = patch.selection_policy or "system_rank"
                if attractions_only or not intent.get("wants_itinerary"):
                    # Catalog browse: candidates only — never auto-authorize selection.
                    patch.selection_op = "keep"
                elif patch.total_count_constraint is not None and not (
                    patch.add_ids or patch.ordinals or patch.selection_policy == "delegated"
                ):
                    # Counted subset without grounded/delegated pick → clarify, do not default.
                    patch.selection_op = "keep"
                    patch.needs_clarify = True
                elif not patch.add_ids and not patch.ordinals:
                    # Plain itinerary ask: system_rank authorizes the candidate pool for planning
                    # (explicit policy, not silent first-item pick under a count constraint).
                    patch.selection_op = patch.selection_op or "set"
                    patch.selection_policy = "system_rank"
                emit_cards = True

    updates["attraction_result_sets"] = result_sets

    # Catalog research must not inherit a stale unauthorized selected_ids list.
    apply_prior = prior_selection
    if patch.research and (attractions_only or patch.selection_op == "keep"):
        apply_prior = {
            **empty_selection(),
            "source_result_set_ids": list((prior_selection or {}).get("source_result_set_ids") or []),
            "total_count_constraint": (prior_selection or {}).get("total_count_constraint"),
            "daily_count_constraint": (prior_selection or {}).get("daily_count_constraint"),
        }

    selection = apply_selection_patch(
        patch,
        result_sets=result_sets,
        brief=brief,
        prior_selection=apply_prior if not (patch.research and attractions_only) else apply_prior,
    )
    updates["attraction_selection"] = {
        k: v for k, v in selection.items() if not str(k).startswith("_")
    }

    # Fact-check / compare: show research cards, never resolve selection pending / never plan.
    if task_op in {"fact_check", "compare"}:
        from smartflight.services.trip_discussion import looks_like_live_attraction_query

        cards = researched or []
        outcome_msg = None
        for card in cards:
            if card.get("informational") or (card.get("searchOutcome") or {}).get("kind") not in {
                None,
                "matches",
            }:
                outcome_msg = card.get("summary")
                break
        if looks_like_live_attraction_query(user_input):
            live_unknown = (
                "当前无法核实实时余票数量或索道是否一定开放：开放时间/票价仅在有明确证据时列出，"
                "余票与当日运营状态需以景区官方渠道为准；本轮不编造具体余票或保证开放。"
                if (brief.get("language") or "") == "zh"
                else (
                    "Live remaining-ticket counts and guaranteed cable-car operation cannot be verified "
                    "here. Hours/prices are stated only with evidence; inventory and day-of operations "
                    "must come from the official operator. No invented stock or open guarantees."
                )
            )
            outcome_msg = f"{outcome_msg}\n\n{live_unknown}".strip() if outcome_msg else live_unknown
        updates["attraction_choices"] = cards
        updates["attraction_selection"] = prior_selection or empty_selection()
        if is_open(pending):
            updates["pending_clarification"] = pending
            brief["pending_clarification"] = pending
            brief["discussion_phase"] = "pending_clarification"
        updates["trip_brief"] = brief
        updates["error_message"] = outcome_msg
        updates["trip_clarification"] = {
            "needed_fields": ["attraction_selection"] if is_open(pending) else [],
            "question": (pending or {}).get("question") or outcome_msg or "",
            "phase": "pending_clarification" if is_open(pending) else "ready",
            "can_plan": False,
            "action": "discuss" if is_open(pending) or outcome_msg else "plan",
        }
        return updates

    if selection.get("_clarify"):
        question = selection.get("_clarify_question") or "请进一步说明要选择的景点。"
        ref_ids = list(selection.get("source_result_set_ids") or [])
        if not ref_ids and result_sets:
            ref_ids = [result_sets[-1].get("result_set_id")]
        candidate_ids = [
            str(item.get("entity_id"))
            for rs in result_sets
            if not ref_ids or rs.get("result_set_id") in ref_ids
            for item in (rs.get("items") or [])
            if item.get("entity_id")
        ]
        pending = make_pending(
            kind="attraction_selection",
            unresolved_fields=["attraction_selection"],
            question=question,
            resume_action="plan_itinerary" if intent.get("wants_itinerary") else "search_attractions",
            resume_intent={
                "wants_flights": bool(intent.get("wants_flights")),
                "wants_itinerary": bool(intent.get("wants_itinerary")),
                "wants_hotels": bool(intent.get("wants_hotels")),
                "wants_attractions": bool(intent.get("wants_attractions")),
            },
            reference_context={
                "destination": brief.get("destination"),
                "result_set_ids": ref_ids,
                "candidate_entity_ids": candidate_ids,
                "expected_count": selection.get("total_count_constraint")
                or patch.total_count_constraint,
                "unresolved_references": selection.get("unresolved_references") or [],
            },
            task_id=task_id,
            planning_inputs_version=planning_inputs_fingerprint(brief, selection, intent),
        )
        brief["pending_clarification"] = pending
        brief["discussion_phase"] = "pending_clarification"
        brief["confirmed"] = False
        updates["trip_brief"] = brief
        updates["pending_clarification"] = pending
        updates["trip_clarification"] = {
            "needed_fields": ["attraction_selection"],
            "question": question,
            "phase": "pending_clarification",
            "can_plan": False,
            "action": "discuss",
            "pending_task_id": pending.get("task_id"),
            "pending_kind": pending.get("kind"),
            "resume_action": pending.get("resume_action"),
        }
        updates["error_message"] = question
        updates["attraction_choices"] = []
        return updates

    focus = materialize_selection(selection, result_sets)

    # Pending attraction selection resolved → clear and resume original task.
    saved_resume = None
    if is_open(pending) and pending.get("kind") == "attraction_selection":
        expected = (pending.get("reference_context") or {}).get("expected_count")
        selected_n = len(selection.get("selected_ids") or [])
        if expected and selected_n != int(expected):
            question = (
                f"还需要选定 {expected} 处，目前解析到 {selected_n} 处。"
                "请继续补充名称或展示序号。"
            )
            pending = dict(pending)
            pending["question"] = question
            brief["pending_clarification"] = pending
            brief["discussion_phase"] = "pending_clarification"
            brief["confirmed"] = False
            updates["trip_brief"] = brief
            updates["pending_clarification"] = pending
            updates["trip_clarification"] = {
                "needed_fields": ["attraction_selection"],
                "question": question,
                "phase": "pending_clarification",
                "can_plan": False,
                "action": "discuss",
                "pending_task_id": pending.get("task_id"),
                "pending_kind": pending.get("kind"),
                "resume_action": pending.get("resume_action"),
            }
            updates["error_message"] = question
            updates["attraction_choices"] = []
            return updates
        saved_resume = pending.get("resume_action")
        updates["pending_clarification"] = None
        brief["pending_clarification"] = None

    # Display contract: itinerary-only turns never dump internal candidates as attraction cards.
    show_attraction_cards = bool(
        task_op in {"fact_check", "compare"}
        or exact_scenic
        or (intent.get("wants_attractions") and not intent.get("wants_itinerary"))
        or ("attractions_search" in ops and "plan_itinerary" not in ops)
    )
    if show_attraction_cards and emit_cards:
        updates["attraction_choices"] = researched or focus
    elif show_attraction_cards and intent.get("wants_attractions") and not intent.get("wants_itinerary"):
        updates["attraction_choices"] = focus or researched
    else:
        updates["attraction_choices"] = []

    # Surface structured empty/inapplicable 5A outcomes instead of a generic blank reply.
    if emit_cards and researched:
        for card in researched:
            outcome = card.get("searchOutcome") or {}
            if card.get("informational") or outcome.get("kind") in {
                "zero_matches",
                "scheme_inapplicable",
                "service_failed",
            }:
                updates["error_message"] = card.get("summary") or updates.get("error_message")
                break

    # Itinerary planner only when THIS turn explicitly requests it (or pending resume).
    should_build_itinerary = False
    if saved_resume == "plan_itinerary":
        should_build_itinerary = True
    if decision:
        if "plan_itinerary" in ops and not attractions_nearby_only:
            should_build_itinerary = True
        elif "plan_itinerary" not in ops:
            should_build_itinerary = False
    elif intent.get("wants_itinerary") and not attractions_nearby_only:
        # No TurnDecision (legacy/tests): fall back to intent flag.
        should_build_itinerary = True

    if should_build_itinerary:
        emit_progress(
            progress_id,
            "planning_itinerary",
            "Building a day-by-day plan with the travel model...",
        )
        raise_if_progress_cancelled(progress_id)
        try:
            updates["itinerary_plan"] = build_itinerary(
                brief,
                attractions=focus,
                selection=selection,
                task_id=task_id,
                source_result_set_ids=selection.get("source_result_set_ids"),
                brief_version=bv,
                history=list(state.get("history") or []),
                user_input=user_input,
            )
        except Exception:
            logger.exception("Itinerary build failed; continuing hotel/attraction results")
            updates["itinerary_plan"] = None
            notes.append("行程生成暂时失败，航班/酒店结果仍可用。" if (brief.get("language") or "") == "zh" else "Itinerary generation failed; flight/hotel results still available.")
            pending_kinds.append("itinerary")
        else:
            logger.info(
                "LLM itinerary completed",
                extra={"day_count": len((updates.get("itinerary_plan") or {}).get("days") or [])},
            )
            plan = updates.get("itinerary_plan") or {}
            # Soft notes only — never wipe the plan or block hotels/flights on soft validation.
            if plan.get("constraint_unsatisfied"):
                explain = plan.get("note") or plan.get("summary")
                if explain:
                    updates["error_message"] = (
                        (updates.get("error_message") or "") + ("\n" if updates.get("error_message") else "") + explain
                    ).strip()

    # Mark planning inputs as executed so unchanged confirmed turns can hold safely.
    fp = planning_inputs_fingerprint(brief, selection, intent)
    brief["last_executed_planning_version"] = fp
    brief["discussion_phase"] = "ready"
    brief["confirmed"] = True
    if brief.get("pending_clarification") and not is_open(brief.get("pending_clarification")):
        brief["pending_clarification"] = None
    updates["trip_brief"] = brief
    updates["trip_clarification"] = {
        "needed_fields": [],
        "question": "",
        "phase": "ready",
        "can_plan": True,
        "action": "plan",
    }

    if pending_kinds:
        brief["pending_retry"] = {"kinds": pending_kinds}
        updates["trip_brief"] = brief
        updates["error_message"] = "\n".join(notes)
        has_payload = bool(
            updates.get("itinerary_plan")
            or updates.get("hotel_choices")
            or updates.get("attraction_choices")
        )
        if has_payload:
            # Soft note only — do not demote a successful plan/search to a retry wall.
            brief["discussion_phase"] = brief.get("discussion_phase") or "ready"
            updates["trip_brief"] = brief
        else:
            brief["discussion_phase"] = "await_retry"
            updates["trip_brief"] = brief
            updates["trip_clarification"] = {
                "needed_fields": ["retry"],
                "question": "\n".join(notes),
                "phase": "await_retry",
                "can_plan": False,
                "action": "discuss",
            }
    elif brief.get("pending_retry"):
        brief["pending_retry"] = None
        updates["trip_brief"] = brief

    return updates


def _search_places(
    brief: dict,
    *,
    progress_id: str | None,
    attractions_nearby_only: bool,
    exact_scenic_query: bool = False,
) -> tuple[list[dict], list[str], list[str]]:
    notes: list[str] = []
    pending: list[str] = []
    scenic: list[dict] = []
    nearby: list[dict] = []
    scenic_err = None
    nearby_err = None

    if not attractions_nearby_only:
        scenic, scenic_err, _ = run_with_visible_retries(
            lambda: search_scenic_5a(brief),
            progress_id=progress_id,
            stage="planning_itinerary",
            label="国家5A名录查询",
        )
        scenic = scenic or []

    # Exact scenic_query / 5A-only catalog path — never for stale query on new itinerary.
    if brief.get("scenic_national") or (
        exact_scenic_query and (brief.get("scenic_query") or brief.get("scenic_5a_only"))
    ) or (brief.get("scenic_5a_only") and not brief.get("scenic_query") and exact_scenic_query):
        attractions = scenic
        if not attractions and exact_scenic_query and brief.get("scenic_query"):
            from smartflight.services.rating_scheme import classify_5a_search_outcome
            from smartflight.services.scenic_5a import _load_catalog

            catalog = None
            fetch_failed = scenic_err is not None
            try:
                catalog = _load_catalog()
            except Exception:
                fetch_failed = True
            outcome = classify_5a_search_outcome(
                catalog=catalog,
                matches=[],
                destination=brief.get("destination") or brief.get("scenic_region"),
                query=brief.get("scenic_query"),
                fetch_failed=fetch_failed,
                searched=True,
            )
            chinese = (brief.get("language") or "") == "zh"
            attractions = [
                {
                    "id": "scenic5a-none",
                    "name": brief.get("scenic_query") or brief.get("destination") or "未匹配",
                    "summary": outcome.get("message_zh" if chinese else "message_en"),
                    "latitude": None,
                    "longitude": None,
                    "distanceKm": None,
                    "wikiUrl": None,
                    "mapUrl": None,
                    "is5A": False,
                    "region": brief.get("scenic_region") or brief.get("destination"),
                    "designationYear": None,
                    "officialUrl": None,
                    "searchedAt": datetime.now(timezone.utc).isoformat(),
                    "geoStatus": "unresolved",
                    "mapLinkKind": "none",
                    "informational": True,
                    "placeKind": "search_outcome",
                    "searchOutcome": outcome,
                }
            ]
        if scenic_err is not None and not attractions:
            pending.append("attractions")
            notes.append(retry_offer_zh("attractions"))
        return attractions, notes, pending
    # Destination-scoped 5A / ordinary itinerary planning: local catalog only.
    # Do NOT call Wikipedia GeoSearch / Nominatim to pad itinerary candidates.
    if scenic_err is not None and not scenic:
        notes.append("国家5A名录暂时不可用；已尽量保留其他可用结果。")
    return scenic or [], notes, pending


def _is_retry_decline(text: str) -> bool:
    return bool(
        re.search(
            r"不用重试|不要重试|别重试|停止重试|不用了|不要了|算了|别了|"
            r"no\s*retry|don'?t\s*retry|no\s*thanks|never\s*mind",
            text or "",
            re.I,
        )
    )


def _is_nearby_only_retry(text: str) -> bool:
    return bool(re.search(r"只重试附近|重试附近景点|nearby\s+only", text or "", re.I))


def _norm(value: object) -> str:
    return str(value or "").strip().lower().replace(" ", "")
